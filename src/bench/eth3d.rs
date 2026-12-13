//! Real ground truth for `sight bench`: scenes of the ETH3D high-resolution multi-view benchmark
//! (Schops et al., CVPR 2017; https://www.eth3d.net), which pairs DSLR photos with laser scans in
//! metres and reference camera poses. The data is CC BY-NC-SA 4.0: evaluation use only, never
//! redistributed, never committed. A scene directory is the two archives `<scene>_dslr_undistorted.7z`
//! and `<scene>_dslr_scan_eval.7z` unpacked side by side.

use super::metrics::{KdTree, PosedCam};
use crate::geom::{mv3, sub, tr3, M3, V3};
use rayon::prelude::*;
use std::path::{Path, PathBuf};

/// Laser-scan samples closer together than this are merged for the completeness count.
const VOXEL_M: f64 = 0.005;
/// Width of the panorama of scanned depths kept for each scanner position.
const PANO_W: usize = 2048;
/// The reference images are searched for occlusion at this fraction of their size.
const ZBUF_DIV: f64 = 8.0;

struct Pano {
    origin: V3,
    /// Nearest scanned range in each direction (equirectangular); infinite where nothing came back.
    range: Vec<f32>,
}

impl Pano {
    fn cell(d: &V3) -> (usize, f64) {
        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let az = d[1].atan2(d[0]) / std::f64::consts::TAU + 0.5;
        let el = (d[2] / r.max(1e-12)).clamp(-1.0, 1.0).asin() / std::f64::consts::PI + 0.5;
        let (h, w) = (PANO_W / 2, PANO_W);
        (((el * h as f64) as usize).min(h - 1) * w + ((az * w as f64) as usize).min(w - 1), r)
    }
    /// True when the point is certainly in space this scanner looked through: nearer than
    /// everything it measured in that direction, by a margin.
    fn sees_through(&self, p: &V3) -> bool {
        let (i, r) = Pano::cell(&sub(p, &self.origin));
        let limit = self.range[i] as f64;
        limit.is_finite() && r < limit - (0.05f64).max(0.02 * limit)
    }
}

pub struct Eth3dScene {
    pub name: String,
    pub images: Vec<PathBuf>,
    /// Reference poses, with the image file's stem as id (what the engine uses too).
    pub cams: Vec<PosedCam>,
    /// Pinhole intrinsics of the undistorted images: width, height, fx, fy, cx, cy with pixel
    /// centres at whole numbers (COLMAP's are half a pixel further). A scene shot in several
    /// sessions has one calibration per session, a few pixels apart: this is the size common to
    /// all of them (the photos are cropped to it at the right and bottom) and the mean of the rest.
    pub intr: [f64; 6],
    pub scan: KdTree,
    /// Scan points, one per 5 mm cell, that at least two reference images see unoccluded.
    pub samples: Vec<[f32; 3]>,
    panos: Vec<Pano>,
    pub scan_points: usize,
    /// Mean metres per pixel on the scanned surface at full image resolution.
    pub gsd_m: f64,
    pub files: Vec<String>,
}

fn read(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

pub(super) fn quat_to_rot(q: [f64; 4]) -> M3 {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt().max(1e-300);
    let (w, x, y, z) = (q[0] / n, q[1] / n, q[2] / n, q[3] / n);
    [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - z * w),
        2.0 * (x * z + y * w),
        2.0 * (x * y + z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - x * w),
        2.0 * (x * z - y * w),
        2.0 * (y * z + x * w),
        1.0 - 2.0 * (x * x + y * y),
    ]
}

/// The meshes of a MeshLab project and their 4x4 poses (row major).
pub fn parse_mlp(text: &str) -> Vec<(String, [f64; 16])> {
    let mut out = vec![];
    for part in text.split("<MLMesh").skip(1) {
        let name = part.split("filename=\"").nth(1).and_then(|s| s.split('"').next());
        let nums: Vec<f64> = part.split("<MLMatrix44>").nth(1).and_then(|s| s.split("</MLMatrix44>").next()).map(|s| s.split_whitespace().filter_map(|t| t.parse().ok()).collect()).unwrap_or_default();
        if let (Some(name), true) = (name, nums.len() == 16) {
            out.push((name.to_string(), std::array::from_fn(|i| nums[i])));
        }
    }
    out
}

/// Reference cameras from COLMAP's images.txt / cameras.txt: image name, centre, camera-to-world
/// rotation and that image's width, height, fx, fy, cx, cy (pixel centres at whole numbers).
pub fn parse_colmap(cameras: &str, images: &str) -> Result<Vec<(String, V3, M3, [f64; 6])>, String> {
    let mut intrs: std::collections::HashMap<&str, [f64; 6]> = Default::default();
    for cam in cameras.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let f: Vec<&str> = cam.split_whitespace().collect();
        if f.len() < 8 || f[1] != "PINHOLE" {
            return Err(format!("cameras.txt: expected PINHOLE cameras (the undistorted images), found {}", f.get(1).unwrap_or(&"nothing")));
        }
        let n = |s: &str| s.parse::<f64>().map_err(|_| format!("cameras.txt: \"{s}\" is not a number"));
        intrs.insert(f[0], [n(f[2])?, n(f[3])?, n(f[4])?, n(f[5])?, n(f[6])? - 0.5, n(f[7])? - 0.5]);
    }
    let mut out = vec![];
    let mut lines = images.lines().filter(|l| !l.trim_start().starts_with('#'));
    while let Some(l) = lines.next() {
        let t: Vec<&str> = l.split_whitespace().collect();
        if t.len() < 10 {
            continue;
        }
        let v: Vec<f64> = t[1..8].iter().filter_map(|s| s.parse().ok()).collect();
        if v.len() != 7 {
            return Err(format!("images.txt: bad pose line \"{l}\""));
        }
        let r = quat_to_rot([v[0], v[1], v[2], v[3]]);
        let c2w = tr3(&r);
        let center = mv3(&c2w, &[-v[4], -v[5], -v[6]]);
        let intr = *intrs.get(t[8]).ok_or_else(|| format!("images.txt: camera {} of {} is not in cameras.txt", t[8], t[9]))?;
        out.push((t[9].to_string(), center, c2w, intr));
        lines.next();
    }
    if out.is_empty() {
        return Err("images.txt lists no images".into());
    }
    Ok(out)
}

fn stem(name: &str) -> String {
    Path::new(name).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

impl Eth3dScene {
    /// Whether a point away from the scanned surface is somewhere a scanner looked through.
    pub fn observed(&self, p: &V3) -> bool {
        self.panos.iter().any(|s| s.sees_through(p))
    }

    /// The intrinsics file `sight auto --intrinsics` takes, for images shrunk by `divisor`.
    pub fn intrinsics_json(&self, divisor: usize) -> serde_json::Value {
        let d = divisor as f64;
        let [w, h, fx, fy, cx, cy] = self.intr;
        serde_json::json!({ "size": [(w / d).floor(), (h / d).floor()], "focal": 0.5 * (fx + fy) / d, "principal": [(cx + 0.5) / d - 0.5, (cy + 0.5) / d - 0.5] })
    }

    pub fn load(dir: &Path) -> Result<Eth3dScene, String> {
        let name = dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let calib = dir.join("dslr_calibration_undistorted");
        let poses = parse_colmap(&read(&calib.join("cameras.txt"))?, &read(&calib.join("images.txt"))?)?;
        let n = poses.len() as f64;
        let intr: [f64; 6] = std::array::from_fn(|k| if k < 2 { poses.iter().map(|p| p.3[k]).fold(f64::INFINITY, f64::min) } else { poses.iter().map(|p| p.3[k]).sum::<f64>() / n });
        let mut cams = vec![];
        let mut images = vec![];
        let mut world_to_cam: Vec<(V3, M3, [f64; 6])> = vec![];
        for (file, center, c2w, own) in poses {
            let path = dir.join("images").join(&file);
            if !path.is_file() {
                return Err(format!("{}: image listed in images.txt is missing", path.display()));
            }
            images.push(path);
            world_to_cam.push((center, tr3(&c2w), own));
            cams.push(PosedCam { id: stem(&file), center, r_c2w: Some(c2w) });
        }
        let scan_dir = dir.join("dslr_scan_eval");
        let meshes = parse_mlp(&read(&scan_dir.join("scan_alignment.mlp"))?);
        if meshes.is_empty() {
            return Err(format!("{}: no scans listed in scan_alignment.mlp", scan_dir.display()));
        }
        let mut all: Vec<[f32; 3]> = vec![];
        let mut panos = vec![];
        let mut files = vec![format!("{name}/dslr_calibration_undistorted/cameras.txt"), format!("{name}/dslr_calibration_undistorted/images.txt"), format!("{name}/images/dslr_images_undistorted/*.JPG ({} images)", images.len()), format!("{name}/dslr_scan_eval/scan_alignment.mlp")];
        for (file, m) in &meshes {
            let local = super::read_ply_xyz(&scan_dir.join(file))?;
            files.push(format!("{name}/dslr_scan_eval/{file} ({} points)", local.len()));
            let origin = [m[3], m[7], m[11]];
            let world: Vec<[f32; 3]> = local
                .par_iter()
                .map(|p| {
                    let q = [p[0] as f64, p[1] as f64, p[2] as f64];
                    std::array::from_fn(|r| (m[4 * r] * q[0] + m[4 * r + 1] * q[1] + m[4 * r + 2] * q[2] + m[4 * r + 3]) as f32)
                })
                .collect();
            let mut range = vec![f32::INFINITY; PANO_W * PANO_W / 2];
            for p in &world {
                let (i, r) = Pano::cell(&sub(&[p[0] as f64, p[1] as f64, p[2] as f64], &origin));
                range[i] = range[i].min(r as f32);
            }
            panos.push(Pano { origin, range });
            all.extend(world);
        }
        // One scan point per 5 mm cell, so dense and sparse parts of the scan weigh alike.
        let mut keyed: Vec<(u64, u32)> = all
            .par_iter()
            .enumerate()
            .map(|(i, p)| {
                let k = |v: f32| ((v as f64 / VOXEL_M).floor() as i64 + (1 << 20)).clamp(0, (1 << 21) - 1) as u64;
                (k(p[0]) << 42 | k(p[1]) << 21 | k(p[2]), i as u32)
            })
            .collect();
        keyed.par_sort_unstable();
        keyed.dedup_by_key(|k| k.0);
        let cells: Vec<[f32; 3]> = keyed.iter().map(|k| all[k.1 as usize]).collect();
        // Which of them do the photos see? Depth-buffer the whole scan into every reference image.
        let (fx, fy) = (intr[2], intr[3]);
        let (zw, zh) = ((intr[0] / ZBUF_DIV).ceil() as usize, (intr[1] / ZBUF_DIV).ceil() as usize);
        let project = |cam: &(V3, M3, [f64; 6]), p: &[f32; 3]| -> Option<(usize, f64)> {
            let [_, _, fx, fy, cx, cy] = cam.2;
            let (w, h) = (intr[0], intr[1]);
            let c = mv3(&cam.1, &sub(&[p[0] as f64, p[1] as f64, p[2] as f64], &cam.0));
            if c[2] <= 0.05 {
                return None;
            }
            let (u, v) = (fx * c[0] / c[2] + cx, fy * c[1] / c[2] + cy);
            if u < 0.0 || v < 0.0 || u > w - 1.0 || v > h - 1.0 {
                return None;
            }
            Some((((v / ZBUF_DIV) as usize).min(zh - 1) * zw + ((u / ZBUF_DIV) as usize).min(zw - 1), c[2]))
        };
        let zbufs: Vec<Vec<f32>> = world_to_cam
            .par_iter()
            .map(|cam| {
                let mut z = vec![f32::INFINITY; zw * zh];
                for p in &all {
                    if let Some((i, d)) = project(cam, p) {
                        z[i] = z[i].min(d as f32);
                    }
                }
                z
            })
            .collect();
        let seen: Vec<(u32, f64)> = cells
            .par_iter()
            .map(|p| {
                let (mut n, mut depth) = (0u32, 0.0);
                for (cam, z) in world_to_cam.iter().zip(&zbufs) {
                    if let Some((i, d)) = project(cam, p) {
                        if d <= z[i] as f64 * 1.015 + 0.02 {
                            n += 1;
                            depth += d;
                        }
                    }
                }
                (n, depth)
            })
            .collect();
        let samples: Vec<[f32; 3]> = cells.iter().zip(&seen).filter(|(_, s)| s.0 >= 2).map(|(p, _)| *p).collect();
        let (views, depth) = seen.iter().filter(|s| s.0 >= 2).fold((0.0, 0.0), |a, s| (a.0 + s.0 as f64, a.1 + s.1));
        if samples.len() < 1000 {
            return Err(format!("{name}: the reference images see almost none of the scan ({} of {} cells)", samples.len(), cells.len()));
        }
        let scan_points = all.len();
        Ok(Eth3dScene { name, images, cams, intr, scan: KdTree::new(&all), samples, panos, scan_points, gsd_m: depth / views / (0.5 * (fx + fy)), files })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_colmap_poses_and_meshlab_alignment() {
        let cameras = "# Camera list\n0 PINHOLE 6048 4032 3410.5 3409.5 3024.5 2016.5\n";
        // Identity rotation at (1, 2, 3); then a quarter turn about y, which puts the camera at (3, 0, -1) for t = (1, 0, 3).
        let images = "# Image list\n1 1 0 0 0 -1 -2 -3 0 dslr_images_undistorted/DSC_0001.JPG\n10 20 -1\n2 0.70710678 0 0.70710678 0 1 0 3 0 dslr_images_undistorted/DSC_0002.JPG\n\n";
        let poses = parse_colmap(cameras, images).unwrap();
        assert_eq!(poses[0].3, [6048.0, 4032.0, 3410.5, 3409.5, 3024.0, 2016.0]);
        assert!(parse_colmap("1 PINHOLE 10 10 1 1 1 1\n", images).is_err(), "an image whose camera is missing");
        assert_eq!(poses.len(), 2);
        assert_eq!(stem(&poses[0].0), "DSC_0001");
        for k in 0..3 {
            assert!((poses[0].1[k] - [1.0, 2.0, 3.0][k]).abs() < 1e-12);
            assert!((poses[1].1[k] - [3.0, 0.0, -1.0][k]).abs() < 1e-6, "{:?}", poses[1].1);
        }
        // That second camera looks along world -x... its forward axis is the third column of camera-to-world.
        let fwd = [poses[1].2[2], poses[1].2[5], poses[1].2[8]];
        assert!((fwd[0] + 1.0).abs() < 1e-6 && fwd[1].abs() < 1e-6 && fwd[2].abs() < 1e-6, "{fwd:?}");
        assert!(parse_colmap("0 THIN_PRISM_FISHEYE 10 10 1 1 1 1 0 0", images).is_err());
        let mlp = "<MeshLabProject><MeshGroup><MLMesh label=\"scan1.ply\" filename=\"scan1.ply\">\n<MLMatrix44>\n1 0 0 -0.04 \n0 1 0 0.1 \n0 0 1 0.09 \n0 0 0 1 \n</MLMatrix44></MLMesh></MeshGroup></MeshLabProject>";
        let m = parse_mlp(mlp);
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].0, "scan1.ply");
        assert_eq!([m[0].1[3], m[0].1[7], m[0].1[11]], [-0.04, 0.1, 0.09]);
    }

    #[test]
    fn scanner_panorama_separates_seen_through_space_from_space_behind_the_scan() {
        // A scanner at the origin facing a wall at x = 4.
        let origin = [0.0, 0.0, 0.0];
        let mut range = vec![f32::INFINITY; PANO_W * PANO_W / 2];
        for i in 0..400 {
            for j in 0..400 {
                let p = [4.0, -2.0 + 0.01 * i as f64, -2.0 + 0.01 * j as f64];
                let (c, r) = Pano::cell(&p);
                range[c] = range[c].min(r as f32);
            }
        }
        let pano = Pano { origin, range };
        assert!(pano.sees_through(&[2.0, 0.3, -0.2]));
        assert!(!pano.sees_through(&[4.5, 0.3, -0.2]), "behind the wall is unobserved");
        assert!(!pano.sees_through(&[3.98, 0.0, 0.0]), "within the margin of the surface is not free space");
        assert!(!pano.sees_through(&[-2.0, 0.0, 0.0]), "nothing was measured that way");
    }
}
