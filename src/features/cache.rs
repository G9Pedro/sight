//! Runtime-only copies of pixels and feature observations. An ingested packet is
//! one immutable input snapshot. Re-ingesting or cloning starts with cold caches.
//! Never hold the lock while decoding pixels or computing descriptors.
use super::{load_gray, FrameSamples, Gray};
use crate::auto_types::IngestedPacket;
use crate::image::Img;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Entry {
    path: PathBuf,
    rgb: Option<Arc<Img>>,
    gray: Option<Arc<Gray>>,
    focal_px: Option<crate::image::FocalHint>,
    samples: Option<Arc<FrameSamples>>,
}

/// Frame indices distinguish masks even when two entries point to one file.
#[derive(Default)]
pub struct FeatureCache(Mutex<HashMap<usize, Entry>>, HashMap<PathBuf, Source>);

#[derive(Clone)]
struct Source {
    rgb: Arc<Img>,
    luma: Option<Arc<Gray>>,
}

impl FeatureCache {
    /// Keep a small still-image packet hot from ingestion through stereo.
    /// Clones start cold so reusing a path cannot carry stale file contents.
    pub(crate) fn remember_still(
        &mut self,
        index: usize,
        path: PathBuf,
        rgb: Img,
        v: Vec<f32>,
        focal_px: Option<crate::image::FocalHint>,
    ) {
        let gray = Gray { w: rgb.w, h: rgb.h, v };
        self.0.get_mut().unwrap_or_else(|e| e.into_inner()).insert(
            index,
            Entry { path, rgb: Some(Arc::new(rgb)), gray: Some(Arc::new(gray)), focal_px, samples: None },
        );
    }

    // Video sources are immutable input, unlike the derived feature data.
    pub(crate) fn insert_source(&mut self, path: PathBuf, img: Img, luma: Option<Gray>) {
        self.1.insert(path, Source { rgb: Arc::new(img), luma: luma.map(Arc::new) });
    }
}

impl Clone for FeatureCache {
    fn clone(&self) -> Self {
        Self(Mutex::default(), self.1.clone())
    }
}

// Cache contents are derived state. Filling them must not change packet equality.
impl PartialEq for FeatureCache {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl std::fmt::Debug for FeatureCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FeatureCache").finish_non_exhaustive()
    }
}

impl IngestedPacket {
    fn with_entry<T>(&self, idx: usize, f: impl FnOnce(&mut Entry) -> T) -> T {
        let path = &self.frames[idx].path;
        let mut cache = self.feature_cache.0.lock().unwrap_or_else(|err| err.into_inner());
        let entry = cache.entry(idx).or_default();
        if &entry.path != path {
            *entry = Entry { path: path.clone(), ..Entry::default() };
        }
        f(entry)
    }

    pub(crate) fn source_image(&self, idx: usize) -> Option<Arc<Img>> {
        self.feature_cache
            .1
            .get(&self.frames.get(idx)?.path)
            .map(|s| s.rgb.clone())
            .or_else(|| self.with_entry(idx, |entry| entry.rgb.clone()))
    }

    pub(crate) fn frame_rgb(&self, idx: usize) -> Option<Arc<Img>> {
        self.source_image(idx)
            .or_else(|| crate::image::load(self.frames.get(idx)?.path.to_str()?).ok().map(Arc::new))
    }

    pub(super) fn video_gray(img: &Img) -> Gray {
        let v = img
            .px
            .chunks_exact(3)
            .map(|c| (0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32) / 255.0)
            .collect();
        Gray { w: img.w, h: img.h, v }
    }

    pub(crate) fn frame_gray(&self, idx: usize) -> Option<Arc<Gray>> {
        let frame = self.frames.get(idx)?;
        if let Some(g) = self.feature_cache.1.get(&frame.path).and_then(|s| s.luma.clone()) {
            return Some(g);
        }
        if let Some(g) = self.with_entry(idx, |entry| entry.gray.clone()) {
            return Some(g);
        }
        let g = match self.source_image(idx) {
            Some(img) => Self::video_gray(&img),
            None => load_gray(&frame.path).ok()?.1,
        };
        Some(self.with_entry(idx, |entry| entry.gray.get_or_insert_with(|| Arc::new(g)).clone()))
    }

    pub(crate) fn focal_hint(&self, idx: usize) -> Option<f64> {
        self.frames.get(idx)?;
        self.with_entry(idx, |entry| entry.focal_px.map(|hint| hint.pixels))
    }

    pub(crate) fn calibrated_focal(&self, idx: usize) -> Option<f64> {
        self.frames.get(idx)?;
        self.with_entry(idx, |entry| entry.focal_px.filter(|h| h.calibrated).map(|h| h.pixels))
    }

    pub(super) fn remember_gray(
        &self,
        idx: usize,
        gray: Gray,
        focal_px: Option<crate::image::FocalHint>,
    ) -> Arc<Gray> {
        let gray = Arc::new(gray);
        self.with_entry(idx, |entry| {
            entry.gray = Some(gray.clone());
            entry.focal_px = focal_px;
        });
        gray
    }

    pub(crate) fn cached_samples(&self, idx: usize) -> Option<Arc<FrameSamples>> {
        self.frames.get(idx)?;
        self.with_entry(idx, |entry| entry.samples.clone())
    }

    pub(crate) fn remember_samples(&self, idx: usize, samples: FrameSamples) -> Arc<FrameSamples> {
        let samples = Arc::new(samples);
        self.with_entry(idx, |entry| entry.samples = Some(samples.clone()));
        samples
    }
}

#[cfg(test)]
mod tests {
    use super::{Arc, FrameSamples, IngestedPacket};
    use crate::auto_types::FrameEntry;
    use crate::image::{save_png, Img};

    #[test]
    fn retained_pixels_preserve_sub_byte_luma_and_follow_the_source_path() {
        let path = std::path::PathBuf::from("memory-only-frame.jpg");
        let mut packet = IngestedPacket {
            frames: vec![FrameEntry { path: path.clone(), ..Default::default() }],
            ..Default::default()
        };
        packet.feature_cache.remember_still(
            0,
            path,
            Img::new(2, 2, [9, 10, 11]),
            vec![0.0387; 4],
            Some(crate::image::FocalHint { pixels: 72.5, calibrated: true }),
        );
        assert_eq!(packet.frame_gray(0).unwrap().v, [0.0387; 4]);
        assert_eq!(packet.focal_hint(0), Some(72.5));
        let rgb = packet.frame_rgb(0).unwrap();
        assert!(Arc::ptr_eq(&rgb, &packet.source_image(0).unwrap()));
        assert!(packet.clone().source_image(0).is_none());
        packet.frames[0].path = "changed.jpg".into();
        assert!(packet.source_image(0).is_none());
        assert!(packet.focal_hint(0).is_none());
    }

    #[test]
    fn same_path_is_reloaded_across_jobs_and_released_on_drop() {
        let path = std::env::temp_dir().join(format!("sight-frame-cache-{}.png", std::process::id()));
        let job = || IngestedPacket {
            frames: vec![FrameEntry { path: path.clone(), ..Default::default() }; 2],
            ..Default::default()
        };
        let write = |value| save_png(&Img::new(8, 8, [value; 3]), &path.to_string_lossy()).unwrap();
        write(0);
        let first = job();
        let old = first.frame_gray(0).unwrap();
        assert_eq!(old.v[0], 0.);
        first.remember_samples(0, FrameSamples { xy: vec![[1., 2.]], rgb: vec![[0; 3]] });
        assert!(first.cached_samples(1).is_none());
        assert_eq!(first.cached_samples(0).unwrap().xy[0], [1., 2.]);
        write(255);
        let second = job();
        assert!(second.frame_gray(0).unwrap().v[0] > 0.99);
        assert!(second.cached_samples(0).is_none());
        assert!(first.clone().frame_gray(0).unwrap().v[0] > 0.99);
        assert!(Arc::ptr_eq(&old, &first.frame_gray(0).unwrap()));
        let weak = Arc::downgrade(&old);
        drop(old);
        drop(first);
        assert!(weak.upgrade().is_none());
        std::fs::remove_file(path).unwrap();
    }
}
