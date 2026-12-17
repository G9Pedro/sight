//! Image, mask and ground-truth artifacts for repeatable benchmark inputs.
use super::{GtSample, Region, Scene};
use crate::image::Img;
use crate::scheduler::prelude::*;
use std::path::Path;

pub fn save_jpeg(img: &Img, path: &Path, quality: u8) -> crate::error::Result<()> {
    let bytes = crate::codec::encode_jpeg(img, quality)?;
    std::fs::write(path, bytes).map_err(|e| crate::Error::io(path, e))
}

fn save_mask(px: &[u8], w: usize, h: usize, path: &Path) -> crate::error::Result<()> {
    let bytes = crate::codec::encode_png(px, w, h, 1)?;
    std::fs::write(path, bytes).map_err(|e| crate::Error::io(path, e))
}

pub fn write_masks(scene: &Scene, dir: &Path, divisor: usize) -> crate::error::Result<()> {
    let (w, h) = (scene.intr.w / divisor, scene.intr.h / divisor);
    std::fs::create_dir_all(dir).map_err(|e| crate::Error::io(dir, e))?;
    (0..scene.cams.len()).into_par_iter().try_for_each(|i| {
        let full = scene.mask(i);
        let mut px = vec![0u8; w * h];
        for (k, v) in px.iter_mut().enumerate() {
            let (x, y) = (k % w * divisor, k / w * divisor);
            let covered = (0..divisor * divisor)
                .filter(|t| full[(y + t / divisor) * scene.intr.w + x + t % divisor] != 0)
                .count();
            *v = if 2 * covered >= divisor * divisor { 255 } else { 0 };
        }
        save_mask(&px, w, h, &dir.join(format!("{}.png", scene.cams[i].id)))
    })
}

pub fn shrink(img: &Img, n: usize) -> Img {
    let (w, h) = (img.w / n, img.h / n);
    let mut px = vec![0u8; w * h * 3];
    px.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mut acc = [0u32; 3];
            for dy in 0..n {
                for dx in 0..n {
                    let i = ((y * n + dy) * img.w + x * n + dx) * 3;
                    for (k, acceleration) in acc.iter_mut().enumerate() {
                        *acceleration += img.px[i + k] as u32;
                    }
                }
            }
            for k in 0..3 {
                row[x * 3 + k] = ((acc[k] + (n * n / 2) as u32) / (n * n) as u32) as u8;
            }
        }
    });
    Img { w, h, px }
}

pub fn write_samples_ply(path: &Path, samples: &[GtSample]) -> crate::error::Result<()> {
    let mut buf = format!("ply\nformat binary_little_endian 1.0\ncomment colour is the region: grey textured, green low texture, red thin, blue shadowed, yellow repeated\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n", samples.len()).into_bytes();
    for s in samples {
        for v in s.p.iter().chain(s.n.iter()) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&s.region.rgb());
    }
    std::fs::write(path, buf).map_err(|e| crate::Error::io(path, e))
}

pub fn read_samples_ply(path: &Path) -> Option<Vec<GtSample>> {
    let data = std::fs::read(path).ok()?;
    use crate::ply::{Header, Scalar};
    let header = Header::read(&data[..]).ok()?;
    let vertex = &header.elements[header.vi];
    // Cache records are an exact wire format. Regenerate stale layouts.
    if header.format != "binary_little_endian"
        || header.vi != 0
        || header.xyz != [0, 1, 2]
        || header.nrm != Some([3, 4, 5])
        || header.rgb != Some([6, 7, 8])
        || vertex.props.len() != 9
        || vertex.props[..6].iter().any(|p| p.kind != Scalar::F32)
        || vertex.props[6..].iter().any(|p| p.kind != Scalar::U8)
        || vertex.end_offset(header.body_start).ok()? != data.len()
    {
        return None;
    }
    let body = &data[header.body_start..];
    let f = |c: &[u8], k: usize| f32::from_le_bytes([c[4 * k], c[4 * k + 1], c[4 * k + 2], c[4 * k + 3]]);
    body.par_chunks(27)
        .map(|c| {
            let region = Region::ALL.into_iter().find(|r| r.rgb() == [c[24], c[25], c[26]])?;
            Some(GtSample { p: [f(c, 0), f(c, 1), f(c, 2)], n: [f(c, 3), f(c, 4), f(c, 5)], region })
        })
        .collect()
}

pub fn ensure_rendered(
    scene: &Scene,
    dir: &Path,
    samples: &[GtSample],
) -> crate::error::Result<std::path::PathBuf> {
    let frames = dir.join("frames");
    let done = dir.join("done");
    if done.is_file() {
        return Ok(frames);
    }
    std::fs::create_dir_all(&frames).map_err(|e| crate::Error::io(frames.as_path(), e))?;
    (0..scene.cams.len())
        .into_par_iter()
        .map(|i| save_jpeg(&scene.render(i), &frames.join(format!("{}.jpg", scene.cams[i].id)), 90))
        .collect::<crate::error::Result<Vec<()>>>()?;
    std::fs::write(dir.join("gt.json"), crate::json::to_string_pretty(&scene.ground_truth_json())?)
        .map_err(|e| format!("{}: {e}", dir.display()))?;
    write_samples_ply(&dir.join("gt_surface.ply"), samples)?;
    std::fs::write(&done, b"ok").map_err(|e| crate::Error::io(done.as_path(), e))?;
    Ok(frames)
}
