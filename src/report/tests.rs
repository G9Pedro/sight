//! Self-contained report integration tests.

use super::{run, viewer, ReportArgs};
use crate::auto_types::{write_ply, DensePoint};

#[test]
fn data_cannot_rewrite_template_markers() -> crate::error::Result<()> {
    let html = viewer("@@PAYLOAD@@", r#"{"title":"@@TITLE@@"}"#)?;
    assert!(html.contains("// @@PAYLOAD@@</title>"));
    assert!(html.contains(r#"const D = {"title":"@@TITLE@@"};"#));
    Ok(())
}

#[test]
fn generates_self_contained_webgl2_report_html() {
    let dir = std::env::temp_dir().join(format!("sight-report-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ply = dir.join("sample.ply");
    let pts: Vec<DensePoint> = (0..100)
        .map(|i| {
            let a = i as f32 * 0.1;
            DensePoint {
                xyz: [a.cos(), a.sin(), i as f32 * 0.01],
                normal: [a.cos(), a.sin(), 0.0],
                rgb: [60, 190, 250],
                sigma_m: 0.001,
            }
        })
        .collect();
    write_ply(&ply, &pts, &[]).unwrap();
    let out = dir.join("report.html");
    let res =
        run(&ReportArgs { input: ply, out: out.clone(), max_points: 5000, title: Some("Helix".into()) })
            .unwrap();
    assert_eq!(res["ok"], true);
    let html = std::fs::read_to_string(&out).unwrap();
    assert!(html.contains("SIGHT 3D // "));
    assert!(html.contains("webgl2"));
    assert!(html.contains("\"embeddedPoints\":100"));
    assert!(!html.contains("unpkg.com"));
    let _ = std::fs::remove_dir_all(&dir);
}
