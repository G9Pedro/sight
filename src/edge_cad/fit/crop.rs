//! Native-resolution crops around a target, from stills or video.
use super::camera::Projector;
use super::luma::{Encoding, Luma, Mask};
use crate::error::Result;
use crate::geom::V3;
use crate::video::{Movie, Yuv420};
use std::f64::consts::TAU;
use std::fs::File;
use std::io::{Read, Seek};
use std::path::Path;

/// Integer rectangle in full-frame pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CropRect {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}
crate::json::record!(both CropRect {
    x: "x" field always,
    y: "y" field always,
    width: "width" field always,
    height: "height" field always,
});

/// Extent of a sphere's projection along one image axis, clipped to `[lo, hi]`.
/// Working in angles handles spheres that cross the camera plane.
fn axis_extent(a: f64, z: f64, r: f64, lo: f64, hi: f64) -> Option<(f64, f64)> {
    let d = a.hypot(z);
    if d <= r {
        return Some((lo, hi));
    }
    let (mid, half) = (a.atan2(z), (r / d).asin());
    let (t0, t1) = (lo.atan(), hi.atan());
    [0.0, TAU, -TAU].into_iter().find_map(|shift| {
        let (s, e) = (mid - half + shift, mid + half + shift);
        (e >= t0 && s <= t1).then(|| (if s <= t0 { lo } else { s.tan() }, if e >= t1 { hi } else { e.tan() }))
    })
}

impl CropRect {
    /// The part of the frame showing a bounding sphere, widened by `margin` pixels.
    pub fn around(proj: &Projector, center: &V3, radius: f64, margin: f64) -> Option<CropRect> {
        let l = &proj.lens;
        let (w, h) = (l.width as f64, l.height as f64);
        let c = proj.to_camera(center);
        let mut lim = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for i in 0..=8 {
            let t = f64::from(i) / 8.0;
            let (x, y) = (-0.5 + t * w, -0.5 + t * h);
            for p in [[x, -0.5], [x, h - 0.5], [-0.5, y], [w - 0.5, y]] {
                let q = l.normalized(p);
                lim = [lim[0].min(q[0]), lim[1].min(q[1]), lim[2].max(q[0]), lim[3].max(q[1])];
            }
        }
        let (u0, u1) = axis_extent(c[0], c[2], radius, lim[0], lim[2])?;
        let (v0, v1) = axis_extent(c[1], c[2], radius, lim[1], lim[3])?;
        let mut px = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for i in 0..=4 {
            for j in 0..=4 {
                let q = l.pixel([u0 + (u1 - u0) * f64::from(i) / 4.0, v0 + (v1 - v0) * f64::from(j) / 4.0]);
                px = [px[0].min(q[0]), px[1].min(q[1]), px[2].max(q[0]), px[3].max(q[1])];
            }
        }
        let x0 = (px[0] - margin).floor().clamp(0.0, w) as usize;
        let y0 = (px[1] - margin).floor().clamp(0.0, h) as usize;
        let x1 = (px[2] + margin).ceil().clamp(0.0, w) as usize;
        let y1 = (px[3] + margin).ceil().clamp(0.0, h) as usize;
        (x1 > x0 && y1 > y0).then(|| CropRect { x: x0, y: y0, width: x1 - x0, height: y1 - y0 })
    }

    pub fn cells(&self) -> [usize; 4] {
        [self.x, self.y, self.width, self.height]
    }
}

/// Reads crops of single video frames at native resolution. Only the cropped
/// luma is converted and kept.
pub struct VideoCrops<T = File> {
    movie: Movie<T>,
    /// Seconds into the original video at which this file starts.
    offset_s: f64,
}

impl VideoCrops<File> {
    pub fn open(path: &Path, offset_s: f64) -> Result<Self> {
        let movie = Movie::open(path).map_err(|e| e.context(path.display().to_string()))?;
        Ok(VideoCrops { movie, offset_s })
    }
}

impl<T: Read + Seek> VideoCrops<T> {
    pub fn new(movie: Movie<T>, offset_s: f64) -> Self {
        VideoCrops { movie, offset_s }
    }

    /// Index of the frame on screen at `at` seconds of the original video.
    pub fn frame_at(&self, at: f64) -> Result<usize> {
        let t = at - self.offset_s;
        let samples = &self.movie.video.samples;
        let (Some(first), Some(last)) = (samples.first(), samples.last()) else {
            return Err("video has no frames".into());
        };
        // Timestamps rounded in transit may fall just before their frame.
        let tol = (0.25 * first.duration).clamp(1e-4, 0.01);
        if !(t >= first.pts - tol && t < last.pts + last.duration.max(tol)) {
            return Err(format!("time {at} s lies outside the video").into());
        }
        Ok(samples.partition_point(|s| s.pts <= t + tol).saturating_sub(1))
    }

    /// Crops frame `index`. `frame` is the display size the crop refers to.
    pub fn read(
        &mut self,
        index: usize,
        frame: [usize; 2],
        rect: CropRect,
        encoding: Encoding,
        masks: &[Mask],
    ) -> Result<Luma> {
        let check = |w: usize, h: usize| -> Result<()> {
            if [w, h] != frame {
                return Err(format!(
                    "video is {w}x{h} but its lens is {}x{}; crops need native resolution",
                    frame[0], frame[1]
                )
                .into());
            }
            if rect.x.saturating_add(rect.width) > w || rect.y.saturating_add(rect.height) > h {
                return Err("crop lies outside the video frame".into());
            }
            Ok(())
        };
        if matches!(&self.movie.video.codec, b"avc1" | b"avc3" | b"hvc1" | b"hev1" | b"mp4v") {
            let yuv = self.movie.decode_yuv(index)?;
            let rot = self.movie.video.rotation;
            let (w, h) = if rot % 180 == 0 { (yuv.width, yuv.height) } else { (yuv.height, yuv.width) };
            check(w, h)?;
            let data = crop_luma(&yuv, rot, rect, encoding);
            return Luma::new(rect.width, rect.height, data, [rect.x as f64, rect.y as f64], 1.0, masks);
        }
        let img = self.movie.decode(index, None)?;
        check(img.w, img.h)?;
        Luma::from_rgb(&img, rect.cells(), [0.0; 2], 1.0, encoding, masks)
    }
}

/// Linear luma of a display-oriented rectangle, straight from the Y plane.
fn crop_luma(yuv: &Yuv420, rot: u16, rect: CropRect, encoding: Encoding) -> Vec<f32> {
    let table = if yuv.full_range { encoding.table(0.0, 255.0) } else { encoding.table(16.0, 219.0) };
    let (w, h, y_plane) = (yuv.width, yuv.height, &yuv.planes[0]);
    let mut out = Vec::with_capacity(rect.width * rect.height);
    for y in rect.y..rect.y + rect.height {
        let xs = rect.x..rect.x + rect.width;
        let mut push = |i: usize| out.push(table[usize::from(y_plane[i])]);
        match rot {
            90 => xs.for_each(|x| push((h - 1 - x) * w + y)),
            180 => xs.for_each(|x| push((h - 1 - y) * w + (w - 1 - x))),
            270 => xs.for_each(|x| push(x * w + (w - 1 - y))),
            _ => xs.for_each(|x| push(y * w + x)),
        }
    }
    out
}
