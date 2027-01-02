//! Decode video candidates and winners with one decoder per group of pictures.
use super::frames::Raster;
use super::*;
use crate::video::Yuv420;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::File;
use std::sync::{Mutex, PoisonError};

type Displayed = (Img, Option<crate::features::Gray>);

fn planar(movie: &Movie<File>) -> bool {
    matches!(&movie.video.codec, b"avc1" | b"avc3") || crate::video::is_external(&movie.video.codec)
}

fn raster(picture: Yuv420, planar: bool, rotation: u16, height: u32) -> Raster {
    if planar {
        Raster::Planar(picture)
    } else {
        Raster::Packed(crate::video::display(picture.rgb(), rotation, Some(height)))
    }
}

/// Apply `f` to each requested raster, decoding independent groups in parallel.
fn each<O: Send>(
    movie: &mut Movie<File>,
    indices: &[usize],
    height: u32,
    f: impl Fn(usize, Raster) -> O + Sync,
) -> Result<Vec<O>, (usize, crate::Error)> {
    if movie.is_predictive() {
        let (planar, rotation) = (planar(movie), movie.video.rotation);
        return movie.decode_each(indices, |slot, p| Ok(f(slot, raster(p, planar, rotation, height))));
    }
    indices
        .iter()
        .enumerate()
        .map(|(k, &i)| Ok(f(k, Raster::read(movie, i, height).map_err(|e| (k, e))?)))
        .collect()
}

/// Rasters held within a byte budget. When full, the cheapest to decode
/// again is evicted, so the outcome does not depend on thread timing.
struct Retained {
    left: usize,
    held: BinaryHeap<Reverse<(usize, usize)>>,
    rasters: HashMap<usize, (Raster, usize)>,
}

impl Retained {
    fn offer(&mut self, key: (usize, usize), raster: Raster, bytes: usize) {
        let spare: usize = self
            .held
            .iter()
            .filter(|Reverse(k)| *k < key)
            .filter_map(|Reverse(k)| self.rasters.get(&k.1))
            .map(|(_, b)| b)
            .sum();
        if bytes > self.left + spare {
            return;
        }
        while bytes > self.left {
            let Some(Reverse((_, slot))) = self.held.pop() else { return };
            if let Some((_, b)) = self.rasters.remove(&slot) {
                self.left += b;
            }
        }
        self.left -= bytes;
        self.held.push(Reverse(key));
        self.rasters.insert(key.1, (raster, bytes));
    }
}

/// Score every candidate and keep the costliest rasters that fit the budget.
pub(super) fn candidates(
    movie: &mut Movie<File>,
    path: &Path,
    indices: &[usize],
    height: u32,
    budget: &mut usize,
) -> crate::error::Result<Vec<(Loaded, Option<Raster>)>> {
    let rotation = movie.video.rotation;
    let fail = |(k, e): (usize, crate::Error)| format!("{} sample {}: {e}", path.display(), indices[k]);
    let costs = if movie.is_predictive() {
        movie.decode_costs(indices).map_err(fail)?
    } else {
        vec![1; indices.len()]
    };
    let kept = Mutex::new(Retained { left: *budget, held: BinaryHeap::new(), rasters: HashMap::new() });
    let lock = || kept.lock().unwrap_or_else(PoisonError::into_inner);
    let scored = each(movie, indices, height, |slot, img| {
        let (loaded, bytes) = img.analyse(rotation, height);
        lock().offer((costs[slot], slot), img, bytes);
        loaded
    })
    .map_err(fail)?;
    let mut kept = kept.into_inner().unwrap_or_else(PoisonError::into_inner);
    *budget = kept.left;
    Ok(scored.into_iter().enumerate().map(|(k, l)| (l, kept.rasters.remove(&k).map(|(r, _)| r))).collect())
}

/// Produce display rasters for the chosen samples, decoding those not kept.
pub(super) fn winners(
    movie: &mut Movie<File>,
    chosen: Vec<(usize, Option<Raster>)>,
    height: u32,
) -> crate::error::Result<Vec<Displayed>> {
    let rotation = movie.video.rotation;
    let count = chosen.len();
    let (mut kept, mut missing) = (Vec::new(), Vec::new());
    for (slot, (sample, image)) in chosen.into_iter().enumerate() {
        match image {
            Some(img) => kept.push((slot, img)),
            None => missing.push((slot, sample)),
        }
    }
    let mut out: Vec<Option<Displayed>> = (0..count).map(|_| None).collect();
    let shown: Vec<_> =
        kept.into_par_iter().map(|(slot, img)| (slot, img.display(rotation, height))).collect();
    let indices: Vec<usize> = missing.iter().map(|&(_, s)| s).collect();
    let decoded =
        each(movie, &indices, height, |_, img| img.display(rotation, height)).map_err(|(_, e)| e)?;
    for (slot, d) in shown.into_iter().chain(missing.iter().map(|&(slot, _)| slot).zip(decoded)) {
        out[slot] = Some(d);
    }
    Ok(out.into_iter().flatten().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retention_prefers_costly_rasters_in_any_order() {
        let costs = [1, 5, 9, 2, 8, 3];
        for order in [[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0], [2, 0, 4, 1, 5, 3]] {
            let mut kept = Retained { left: 25, held: BinaryHeap::new(), rasters: HashMap::new() };
            for slot in order {
                kept.offer((costs[slot], slot), Raster::Packed(Img::new(1, 1, [0; 3])), 10);
            }
            let mut held: Vec<usize> = kept.rasters.keys().copied().collect();
            held.sort();
            assert_eq!((held, kept.left), (vec![2, 4], 5));
        }
    }
}
