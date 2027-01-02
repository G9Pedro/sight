use sight::auto_types::{CameraPose, FrameEntry, IngestedPacket, SparseModel, Track3D};
use sight::dense::{read_evidence, reconstruct_dense_with_evidence, write_evidence, DenseQuality};
use sight::dense::{EvidenceCloud, SIGMA_FILE, SUPPORT_FILE};
use sight::geom::{cross, mv3, sub, tr3, unit, V3};
use sight::image::{save_png, Img};
use std::path::PathBuf;

const SIZE: (usize, usize) = (240, 180);
const FOCAL: f64 = 255.0;
const VIEWS: usize = 6;

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("sight-evidence-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A tilted plane with a raised block on its right half.
fn surface_z(x: f64, y: f64) -> f64 {
    let block = if x > 0.2 && y.abs() < 0.5 { 0.25 } else { 0.0 };
    3.0 + 0.15 * x - 0.1 * y - block
}

fn hit(center: V3, ray: V3) -> V3 {
    let at = |lift: f64| {
        let t = (3.0 - lift + 0.15 * center[0] - 0.1 * center[1] - center[2])
            / (ray[2] - 0.15 * ray[0] + 0.1 * ray[1]);
        std::array::from_fn::<f64, 3, _>(|k| center[k] + t * ray[k])
    };
    let near = at(0.25);
    if near[0] > 0.2 && near[1].abs() < 0.5 {
        near
    } else {
        at(0.0)
    }
}

fn texture([x, y, z]: V3) -> [u8; 3] {
    let value = 125.0
        + 24.0 * (51.0 * x + 12.0 * y + 48.0 * z).sin()
        + 30.0 * (17.0 * x - 34.0 * y + 32.0 * z).cos()
        + 23.0 * (38.0 * x - 56.0 * y + 28.0 * z).sin()
        + 22.0 * (19.0 * x + 11.0 * y - 13.0 * z).cos();
    [value.clamp(0.0, 255.0) as u8; 3]
}

fn camera(i: usize, spread: f64) -> CameraPose {
    let t = i as f64 / (VIEWS - 1) as f64 * 2.0 - 1.0;
    let center = [spread * t, 0.15 * spread * (3.0 * t).sin(), 0.0];
    let forward = unit(&sub(&[0.0, 0.0, 3.0], &center));
    let right = unit(&cross(&[0.0, 1.0, 0.0], &forward));
    let down = cross(&forward, &right);
    let r_w2c = std::array::from_fn(|k| [right, down, forward][k / 3][k % 3]);
    CameraPose {
        frame_idx: i,
        id: i.to_string(),
        r_w2c,
        t_w2c: mv3(&r_w2c, &center).map(|v| -v),
        focal: FOCAL,
        cx: (SIZE.0 - 1) as f64 * 0.5,
        cy: (SIZE.1 - 1) as f64 * 0.5,
        registered: true,
        ..CameraPose::default()
    }
}

fn render(root: &Scratch, spread: f64) -> (IngestedPacket, SparseModel) {
    let mut packet = IngestedPacket::default();
    let mut model = SparseModel::default();
    for i in 0..VIEWS {
        let cam = camera(i, spread);
        let inverse = tr3(&cam.r_w2c);
        let mut image = Img::new(SIZE.0, SIZE.1, [0, 0, 0]);
        for y in 0..SIZE.1 {
            for x in 0..SIZE.0 {
                let ray = [(x as f64 - cam.cx) / FOCAL, (y as f64 - cam.cy) / FOCAL, 1.0];
                image.set(x as i64, y as i64, texture(hit(cam.center(), mv3(&inverse, &ray))));
            }
        }
        let path = root.0.join(format!("{i}.png"));
        save_png(&image, path.to_str().unwrap()).unwrap();
        packet.frames.push(FrameEntry {
            id: cam.id.clone(),
            path,
            width: SIZE.0 as u32,
            height: SIZE.1 as u32,
            ..FrameEntry::default()
        });
        packet.masks.push(None);
        model.poses.push(cam);
    }
    for i in 0..12 {
        let (x, y) = (-0.8 + 0.14 * f64::from(i), 0.3 * (f64::from(i) * 1.7).sin());
        model.tracks.push(Track3D {
            xyz: [x, y, surface_z(x, y)],
            obs: (0..VIEWS).map(|v| (v, i as usize)).collect(),
            ..Track3D::default()
        });
    }
    (packet, model)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_unstable_by(f64::total_cmp);
    v[v.len() / 2]
}

fn median_sigma(c: &EvidenceCloud) -> f64 {
    median(c.evidence.iter().map(|e| f64::from(e.sigma)).collect())
}

fn depth_errors(c: &EvidenceCloud) -> Vec<f64> {
    c.cloud
        .points
        .iter()
        .map(|p| {
            let [x, y, z] = p.xyz.map(f64::from);
            (z - surface_z(x, y)).abs()
        })
        .collect()
}

#[test]
fn evidence_is_aligned_and_tracks_error() {
    let root = Scratch::new("wide");
    let (packet, mut model) = render(&root, 0.7);
    let clean = reconstruct_dense_with_evidence(&packet, &model, DenseQuality::Draft).unwrap();
    assert!(clean.cloud.points.len() > 1000, "{} points", clean.cloud.points.len());
    assert_eq!(clean.evidence.len(), clean.cloud.points.len());
    assert_eq!(clean.shared_sigma, None, "no pose residual was given");
    for e in &clean.evidence {
        assert!(e.sigma.is_finite() && e.sigma > 0.0);
        assert!((2..=VIEWS as u16).contains(&e.support), "support {}", e.support);
    }

    // The least certain fifth of the points is less accurate than the most certain fifth.
    let mut pairs: Vec<(f64, f64)> =
        clean.evidence.iter().map(|e| f64::from(e.sigma)).zip(depth_errors(&clean)).collect();
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let fifth = pairs.len() / 5;
    let mean = |s: &[(f64, f64)]| s.iter().map(|p| p.1).sum::<f64>() / s.len() as f64;
    let (low, high) = (mean(&pairs[..fifth]), mean(&pairs[pairs.len() - fifth..]));
    let covered = pairs.iter().filter(|(s, e)| e <= &(2.0 * s)).count() as f64 / pairs.len() as f64;
    eprintln!("median sigma {}, error low {low} high {high}, within 2 sigma {covered}", median_sigma(&clean));
    assert!(high > 1.5 * low, "low {low}, high {high}");
    assert!(covered > 0.8, "coverage {covered}");

    let written =
        write_evidence(&root.0, &clean.cloud.points, &clean.evidence, clean.shared_sigma).unwrap().unwrap();
    let back = read_evidence(&root.0.join(SIGMA_FILE), &root.0.join(SUPPORT_FILE), written.count).unwrap();
    assert_eq!(back, clean.evidence);

    // Pose error from the solve widens every sigma and is reported on its own.
    model.mean_reproj_px = 1.0;
    let posed = reconstruct_dense_with_evidence(&packet, &model, DenseQuality::Draft).unwrap();
    assert_eq!(posed.cloud, clean.cloud);
    let shared = posed.shared_sigma.unwrap();
    assert!(shared > 0.0 && shared < median_sigma(&posed));
    assert!(posed.evidence.iter().zip(&clean.evidence).all(|(p, c)| p.sigma >= c.sigma));

    // A narrower baseline leaves depth less certain.
    let narrow_root = Scratch::new("narrow");
    let (packet, model) = render(&narrow_root, 0.2);
    let narrow = reconstruct_dense_with_evidence(&packet, &model, DenseQuality::Draft).unwrap();
    assert!(narrow.cloud.points.len() > 500, "{} points", narrow.cloud.points.len());
    eprintln!("wide {}, narrow {}", median_sigma(&clean), median_sigma(&narrow));
    assert!(median_sigma(&narrow) > 1.5 * median_sigma(&clean));
}
