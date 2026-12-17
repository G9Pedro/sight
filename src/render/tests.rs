//! Synthetic render integration tests.

use super::{run, ColorMode, RenderArgs, ViewLayout};
use crate::auto_types::{write_ply, DensePoint};

#[test]
fn renders_sheet_and_modes_from_synthetic_ply() {
    let dir = std::env::temp_dir().join(format!("sight-render-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ply = dir.join("box.ply");
    let mut pts = vec![];
    for i in 0..20 {
        for j in 0..20 {
            let u = i as f32 / 19.0 - 0.5;
            let v = j as f32 / 19.0 - 0.5;
            pts.push(DensePoint {
                xyz: [u, v, 0.5],
                normal: [0.0, 0.0, 1.0],
                rgb: [90, 180, 240],
                sigma_m: 0.002,
            });
            pts.push(DensePoint {
                xyz: [u, 0.5, v],
                normal: [0.0, 1.0, 0.0],
                rgb: [230, 160, 80],
                sigma_m: 0.002,
            });
            pts.push(DensePoint {
                xyz: [0.5, u, v],
                normal: [1.0, 0.0, 0.0],
                rgb: [110, 220, 130],
                sigma_m: 0.002,
            });
        }
    }
    write_ply(&ply, &pts, &[]).unwrap();
    let out_sheet = dir.join("sheet.png");
    let args = RenderArgs {
        input: ply.clone(),
        out: out_sheet.clone(),
        layout: ViewLayout::Sheet,
        color: ColorMode::Shaded,
        width: 640,
        height: 460,
        az_deg: 35.0,
        el_deg: 25.0,
        zoom: 1.0,
        splat: Some(2),
        show_cameras: true,
        show_cad: true,
        show_grid: true,
        frames: 4,
        title: Some("test-cube".into()),
    };
    let res = run(&args).unwrap();
    assert_eq!(res["ok"], true);
    assert!(out_sheet.is_file());
    assert!(std::fs::metadata(&out_sheet).unwrap().len() > 2000);
    assert!(res["panels"][0]["coverage"].as_f64().unwrap() > 0.01);

    let out_modes = dir.join("modes.png");
    let mut args2 = args;
    args2.layout = ViewLayout::Modes;
    args2.out = out_modes.clone();
    let res2 = run(&args2).unwrap();
    assert_eq!(res2["ok"], true);
    assert!(out_modes.is_file());
    let _ = std::fs::remove_dir_all(&dir);
}
