//! Synthetic cloud query integration tests.

use super::run;
use crate::auto_types::{write_ply, DensePoint};
use crate::json::IndexMap;
use crate::priors::Priors;

#[test]
fn stats_slice_measure_and_diff_work_on_unit_cube() {
    let dir = std::env::temp_dir().join(format!("sight-query-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ply_a = dir.join("a.ply");
    let ply_b = dir.join("b.ply");
    let mut pts_a = vec![];
    let mut pts_b = vec![];
    for i in 0..11 {
        for j in 0..11 {
            let x = i as f32 * 0.1;
            let y = j as f32 * 0.1;
            pts_a.push(DensePoint {
                xyz: [x, y, 0.0],
                normal: [0.0, 0.0, 1.0],
                rgb: [120, 180, 220],
                sigma_m: 0.001,
            });
            pts_a.push(DensePoint {
                xyz: [x, y, 1.0],
                normal: [0.0, 0.0, 1.0],
                rgb: [220, 180, 120],
                sigma_m: 0.001,
            });
            pts_b.push(DensePoint {
                xyz: [x, y, 0.01],
                normal: [0.0, 0.0, 1.0],
                rgb: [120, 180, 220],
                sigma_m: 0.001,
            });
            pts_b.push(DensePoint {
                xyz: [x, y, 1.01],
                normal: [0.0, 0.0, 1.0],
                rgb: [220, 180, 120],
                sigma_m: 0.001,
            });
        }
    }
    write_ply(&ply_a, &pts_a, &[]).unwrap();
    write_ply(&ply_b, &pts_b, &[]).unwrap();

    let priors = Priors::load(&[]).unwrap();
    let empty = IndexMap::new();
    let st = run(&["query".into(), ply_a.to_string_lossy().into(), "stats".into()], &empty, &priors).unwrap();
    assert_eq!(st["points"], 242);
    assert!((st["aabb"]["size"][0].as_f64().unwrap() - 1.0).abs() < 1e-4);

    let ms = run(
        &["query".into(), ply_a.to_string_lossy().into(), "measure".into(), "0,0,0".into(), "1,0,1".into()],
        &empty,
        &priors,
    )
    .unwrap();
    assert!((ms["distance"].as_f64().unwrap() - std::f64::consts::SQRT_2).abs() < 1e-4);

    let svg_p = dir.join("slice.svg");
    let mut sflags = IndexMap::new();
    sflags.insert("svg".into(), Some(svg_p.to_string_lossy().into()));
    let sl = run(
        &["query".into(), ply_a.to_string_lossy().into(), "slice".into(), "z=0.0".into()],
        &sflags,
        &priors,
    )
    .unwrap();
    assert_eq!(sl["points"], 121);
    assert!((sl["convexArea"].as_f64().unwrap() - 1.0).abs() < 1e-3);
    assert!(svg_p.is_file());

    let hm_p = dir.join("diff.ply");
    let mut dflags = IndexMap::new();
    dflags.insert("out-heatmap".into(), Some(hm_p.to_string_lossy().into()));
    let df = run(
        &["query".into(), ply_a.to_string_lossy().into(), "diff".into(), ply_b.to_string_lossy().into()],
        &dflags,
        &priors,
    )
    .unwrap();
    assert!((df["chamfer"].as_f64().unwrap() - 0.01).abs() < 1e-3);
    assert!(hm_p.is_file());
    dflags.insert("max-points".into(), Some("0".into()));
    let invalid = run(
        &["query".into(), ply_a.to_string_lossy().into(), "diff".into(), ply_b.to_string_lossy().into()],
        &dflags,
        &priors,
    );
    assert!(matches!(invalid, Err(e) if e.to_string().contains("--max-points")));
    for (command, argument) in [("nearest", "NaN,0,0"), ("slice", "n=0,0,0,1"), ("slice", "x=inf")] {
        assert!(run(
            &["query".into(), ply_a.to_string_lossy().into(), command.into(), argument.into()],
            &empty,
            &priors
        )
        .is_err());
    }

    let _ = std::fs::remove_dir_all(&dir);
}
