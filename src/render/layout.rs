//! Compose inspection sheets and diagnostic color panels.

use super::panel::{draw_panel, CamView};
use super::{ColorMode, RenderArgs, RenderScene};
use crate::geom::sub;
use crate::image::{line, rect_fill, text, text_width, Img};
use crate::json::{json, Value};
use crate::scheduler::prelude::*;

pub(super) fn blit(dst: &mut Img, src: &Img, ox: usize, oy: usize) {
    for y in 0..src.h {
        if oy + y >= dst.h {
            break;
        }
        let copy_w = src.w.min(dst.w.saturating_sub(ox));
        let d_off = ((oy + y) * dst.w + ox) * 3;
        let s_off = y * src.w * 3;
        dst.px[d_off..d_off + copy_w * 3].copy_from_slice(&src.px[s_off..s_off + copy_w * 3]);
    }
}

pub(super) fn draw_header(canvas: &mut Img, scene: &RenderScene, subtitle: &str) {
    let header_h = 56;
    rect_fill(canvas, 0, 0, canvas.w as i64 - 1, header_h - 1, [15, 23, 42], 1.0);
    line(
        canvas,
        [0.0, (header_h - 1) as f64],
        [(canvas.w - 1) as f64, (header_h - 1) as f64],
        [56, 189, 248],
        1.0,
    );
    let title = format!("SIGHT 3D  //  {}", scene.source_label.to_uppercase());
    text(canvas, 16, 12, &title, 2, [248, 250, 252], [15, 23, 42]);
    text(canvas, 16, 36, subtitle, 1, [148, 163, 184], [15, 23, 42]);

    let span = sub(&scene.bmax, &scene.bmin);
    let u = if scene.units == "m" { "m" } else { "u" };
    let mut stats = format!(
        "PTS: {}   CAMS: {}   SIZE: {:.2} x {:.2} x {:.2} {u}",
        scene.raw_point_count,
        scene.cameras.len(),
        span[0],
        span[2],
        span[1]
    );
    if !scene.cad.is_empty() {
        stats.push_str(&format!("   CAD: {}", scene.cad.len()));
    }
    if let Some(err) = scene.mean_reproj_px {
        stats.push_str(&format!("   REPROJ: {:.2}PX", err));
    }
    let sw = text_width(&stats, 1);
    let sx = (canvas.w as i64 - sw - 16).max(16);
    text(canvas, sx, 22, &stats, 1, [56, 189, 248], [15, 23, 42]);
}

pub(super) fn render_sheet(scene: &RenderScene, args: &RenderArgs) -> (Img, Vec<Value>) {
    let header_h = 56usize;
    let pw = args.width / 2;
    let ph = (args.height.saturating_sub(header_h)) / 2;
    let views = [
        (
            "PERSPECTIVE HERO",
            CamView::perspective(scene.focus, scene.radius, args.az_deg, args.el_deg, args.zoom, pw, ph),
            args.color,
            args.show_cameras,
            args.show_cad,
        ),
        (
            "TOP-DOWN PLAN (ORTHO)",
            CamView::orthographic(
                scene.focus,
                scene.radius,
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -1.0],
                args.zoom,
                pw,
                ph,
            ),
            args.color,
            args.show_cameras,
            args.show_cad,
        ),
        (
            "FRONT ELEVATION (ORTHO)",
            CamView::orthographic(
                scene.focus,
                scene.radius,
                [0.0, 0.0, -1.0],
                [0.0, 1.0, 0.0],
                args.zoom,
                pw,
                ph,
            ),
            args.color,
            false,
            args.show_cad,
        ),
        (
            "SIDE ELEVATION (ORTHO)",
            CamView::orthographic(
                scene.focus,
                scene.radius,
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                args.zoom,
                pw,
                ph,
            ),
            args.color,
            false,
            args.show_cad,
        ),
    ];
    let rendered: Vec<(Img, f64, &str)> = views
        .par_iter()
        .map(|(lbl, cam, col, cams, cad)| {
            let (im, cov) = draw_panel(
                scene,
                cam,
                *col,
                crate::render::panel::PanelLayers {
                    splat_override: args.splat,
                    show_cameras: *cams,
                    show_cad: *cad,
                    show_grid: args.show_grid,
                },
                lbl,
            );
            (im, cov, *lbl)
        })
        .collect();
    let mut canvas = Img::new(pw * 2, header_h + ph * 2, [11, 15, 23]);
    let sub = format!(
        "ENGINEERING CONTACT SHEET  |  FRAME: {}  |  COLOR: {}  |  QUALITY: {}",
        scene.frame_kind,
        args.color.as_str(),
        scene.quality.as_deref().unwrap_or("n/a")
    );
    draw_header(&mut canvas, scene, &sub);
    let coords = [(0, header_h), (pw, header_h), (0, header_h + ph), (pw, header_h + ph)];
    let mut panel_meta = vec![];
    for ((im, cov, lbl), (ox, oy)) in rendered.iter().zip(coords) {
        blit(&mut canvas, im, ox, oy);
        panel_meta.push(json!({ "panel": lbl, "coverage": (cov * 1000.0).round() / 1000.0 }));
    }
    (canvas, panel_meta)
}

pub(super) fn render_modes(scene: &RenderScene, args: &RenderArgs) -> (Img, Vec<Value>) {
    let header_h = 56usize;
    let pw = args.width / 2;
    let ph = (args.height.saturating_sub(header_h)) / 2;
    let cam = CamView::perspective(scene.focus, scene.radius, args.az_deg, args.el_deg, args.zoom, pw, ph);
    let specs = [
        ("SHADED RGB", ColorMode::Shaded, false, false),
        ("ELEVATION HEATMAP", ColorMode::Height, false, false),
        ("SURFACE NORMALS", ColorMode::Normal, false, false),
        ("CAD PRIMITIVES + CAMERAS", ColorMode::Cad, true, true),
    ];
    let rendered: Vec<(Img, f64, &str)> = specs
        .par_iter()
        .map(|(lbl, mode, cams, cad)| {
            let (im, cov) = draw_panel(
                scene,
                &cam,
                *mode,
                crate::render::panel::PanelLayers {
                    splat_override: args.splat,
                    show_cameras: *cams,
                    show_cad: *cad,
                    show_grid: args.show_grid,
                },
                lbl,
            );
            (im, cov, *lbl)
        })
        .collect();
    let mut canvas = Img::new(pw * 2, header_h + ph * 2, [11, 15, 23]);
    let sub = format!("4-MODE DIAGNOSTIC SUITE  |  AZ {:.0} DEG  EL {:.0} DEG", args.az_deg, args.el_deg);
    draw_header(&mut canvas, scene, &sub);
    let coords = [(0, header_h), (pw, header_h), (0, header_h + ph), (pw, header_h + ph)];
    let mut panel_meta = vec![];
    for ((im, cov, lbl), (ox, oy)) in rendered.iter().zip(coords) {
        blit(&mut canvas, im, ox, oy);
        panel_meta.push(json!({ "panel": lbl, "coverage": (cov * 1000.0).round() / 1000.0 }));
    }
    (canvas, panel_meta)
}
