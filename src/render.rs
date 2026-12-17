//! Render single views, inspection sheets and turntables.

mod args;
mod layout;
mod panel;
mod scene;
#[cfg(test)]
mod tests;
use crate::geom::sub;
use crate::image::{save_png, Img};
use crate::json::{json, Value};
use crate::scheduler::prelude::*;
pub use args::{parse_args, ColorMode, RenderArgs, ViewLayout};
use layout::{blit, draw_header, render_modes, render_sheet};
use panel::{draw_panel, CamView};
pub use scene::{load_render_scene, resolve_cloud_and_dir, CadOverlay, LoadedCamera, RenderScene};
pub(crate) use scene::{render_scene, SceneFiles};
use std::time::Instant;

use crate::error::Result as R;

pub fn run(args: &RenderArgs) -> R<Value> {
    if args.width == 0
        || args.height == 0
        || (matches!(args.layout, ViewLayout::Sheet | ViewLayout::Modes)
            && (args.width < 2 || args.height < 58))
    {
        return Err("render: layout requires nonempty panels".into());
    }
    if args.layout == ViewLayout::Turntable && args.frames == 0 {
        return Err("render: turntable frame count must be positive".into());
    }
    if ![args.az_deg, args.el_deg, args.zoom].iter().all(|v| v.is_finite()) {
        return Err("render: camera angles and zoom must be finite".into());
    }
    let t0 = Instant::now();
    let scene = load_render_scene(&args.input, args.title.as_deref())?;
    let mut outputs: Vec<String> = vec![];
    let panels: Vec<Value> = match args.layout {
        ViewLayout::Sheet | ViewLayout::Modes => {
            let (img, meta) = if args.layout == ViewLayout::Sheet {
                render_sheet(&scene, args)
            } else {
                render_modes(&scene, args)
            };
            let out_s = args.out.to_string_lossy().to_string();
            save_png(&img, &out_s)?;
            outputs.push(out_s);
            meta
        }
        ViewLayout::Turntable => {
            std::fs::create_dir_all(&args.out).map_err(|e| crate::Error::io(args.out.as_path(), e))?;
            let n = args.frames;
            let imgs: Vec<(usize, f64, Img, f64)> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let az = args.az_deg + 360.0 * i as f64 / n as f64;
                    let cam = CamView::perspective(
                        scene.focus,
                        scene.radius,
                        az,
                        args.el_deg,
                        args.zoom,
                        args.width,
                        args.height,
                    );
                    let lbl = format!("ORBIT {:02}/{:02}  AZ {:.0} DEG", i + 1, n, az % 360.0);
                    let (im, cov) = draw_panel(
                        &scene,
                        &cam,
                        args.color,
                        crate::render::panel::PanelLayers {
                            splat_override: args.splat,
                            show_cameras: args.show_cameras,
                            show_cad: args.show_cad,
                            show_grid: args.show_grid,
                        },
                        &lbl,
                    );
                    (i, az, im, cov)
                })
                .collect();
            let mut pmeta = vec![];
            for (i, az, im, cov) in &imgs {
                let fp = args.out.join(format!("frame-{i:02}.png"));
                let fs = fp.to_string_lossy().to_string();
                save_png(im, &fs)?;
                outputs.push(fs);
                pmeta.push(json!({ "frame": i, "azDeg": (az % 360.0).round(), "coverage": (cov * 1000.0).round() / 1000.0 }));
            }
            // Also compose a 4x2 (or cols x rows) contact sheet of the turntable
            let cols = (n as f64).sqrt().ceil() as usize;
            let rows = n.div_ceil(cols);
            let tw = 400usize;
            let th = (400 * args.height / args.width.max(1)).max(220);
            let header_h = 56usize;
            let mut sheet = Img::new(cols * tw, header_h + rows * th, [11, 15, 23]);
            draw_header(&mut sheet, &scene, &format!("TURNTABLE CONTACT SHEET  |  {n} ORBIT VIEWS"));
            for (idx, (_, _, im, _)) in imgs.iter().enumerate() {
                let c = idx % cols;
                let r = idx / cols;
                // Bilinear downsample into thumbnail cell
                let mut thumb = Img::new(tw, th, [11, 15, 23]);
                for y in 0..th {
                    let sy = y as f64 * (im.h - 1) as f64 / (th - 1).max(1) as f64;
                    for x in 0..tw {
                        let sx = x as f64 * (im.w - 1) as f64 / (tw - 1).max(1) as f64;
                        let px = im.sample(sx, sy);
                        let off = (y * tw + x) * 3;
                        thumb.px[off..off + 3].copy_from_slice(&px);
                    }
                }
                blit(&mut sheet, &thumb, c * tw, header_h + r * th);
            }
            let sheet_path = args.out.join("turntable-sheet.png").to_string_lossy().to_string();
            save_png(&sheet, &sheet_path)?;
            outputs.push(sheet_path);
            pmeta
        }
        single => {
            let (lbl, cam) = match single {
                ViewLayout::Hero => (
                    format!("PERSPECTIVE  AZ {:.0}  EL {:.0}", args.az_deg, args.el_deg),
                    CamView::perspective(
                        scene.focus,
                        scene.radius,
                        args.az_deg,
                        args.el_deg,
                        args.zoom,
                        args.width,
                        args.height,
                    ),
                ),
                ViewLayout::Top => (
                    "TOP-DOWN PLAN (ORTHO)".to_string(),
                    CamView::orthographic(
                        scene.focus,
                        scene.radius,
                        [0.0, -1.0, 0.0],
                        [0.0, 0.0, -1.0],
                        args.zoom,
                        args.width,
                        args.height,
                    ),
                ),
                ViewLayout::Front => (
                    "FRONT ELEVATION (ORTHO)".to_string(),
                    CamView::orthographic(
                        scene.focus,
                        scene.radius,
                        [0.0, 0.0, -1.0],
                        [0.0, 1.0, 0.0],
                        args.zoom,
                        args.width,
                        args.height,
                    ),
                ),
                ViewLayout::Side => (
                    "SIDE ELEVATION (ORTHO)".to_string(),
                    CamView::orthographic(
                        scene.focus,
                        scene.radius,
                        [-1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        args.zoom,
                        args.width,
                        args.height,
                    ),
                ),
                _ => {
                    return Err(crate::Error::InvalidInput(format!(
                        "render: {} requires a composite layout",
                        single.as_str()
                    )))
                }
            };
            let (im, cov) = draw_panel(
                &scene,
                &cam,
                args.color,
                crate::render::panel::PanelLayers {
                    splat_override: args.splat,
                    show_cameras: args.show_cameras,
                    show_cad: args.show_cad,
                    show_grid: args.show_grid,
                },
                &lbl,
            );
            let out_s = args.out.to_string_lossy().to_string();
            save_png(&im, &out_s)?;
            outputs.push(out_s);
            vec![json!({ "panel": lbl, "coverage": (cov * 1000.0).round() / 1000.0 })]
        }
    };

    let span = sub(&scene.bmax, &scene.bmin);
    let r4 = |x: f64| (x * 10000.0).round() / 10000.0;
    Ok(json!({
        "ok": true,
        "layout": args.layout.as_str(),
        "color": args.color.as_str(),
        "out": outputs.first(),
        "outputs": outputs,
        "points": scene.raw_point_count,
        "cameras": scene.cameras.len(),
        "cadOverlays": scene.cad.len(),
        "hasNormals": scene.has_normals,
        "frame": scene.frame_kind,
        "units": scene.units,
        "size": [r4(span[0]), r4(span[2]), r4(span[1])],
        "panels": panels,
        "seconds": (t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0,
    }))
}
