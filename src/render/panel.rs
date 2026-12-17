//! Camera projection, depth-buffered point shading and measurement overlays.

pub(super) struct PanelLayers {
    pub(super) splat_override: Option<i32>,
    pub(super) show_cameras: bool,
    pub(super) show_cad: bool,
    pub(super) show_grid: bool,
}

struct Stroke {
    col: [u8; 3],
    thick: bool,
    depth_test: bool,
}

use super::{CadOverlay, ColorMode, RenderScene};
use crate::auto_types::DensePoint;
use crate::geom::{add, cross, dot, norm, sub, unit, V3};
use crate::image::{line, rect_fill, text, text_width, thick_line, Img};
use std::f64::consts::PI;

#[derive(Clone, Copy)]
pub(super) struct CamView {
    ortho: bool,
    pos: V3,
    right: V3,
    up: V3,
    forward: V3,
    focal_px: f64,
    ortho_scale: f64,
    w: usize,
    h: usize,
}

impl CamView {
    pub(super) fn perspective(
        focus: V3,
        radius: f64,
        az_deg: f64,
        el_deg: f64,
        zoom: f64,
        w: usize,
        h: usize,
    ) -> Self {
        let az = az_deg.to_radians();
        let el = el_deg.clamp(-85.0, 85.0).to_radians();
        let dir = [el.cos() * az.sin(), el.sin(), el.cos() * az.cos()];
        let dist = (radius * 2.55) / zoom.max(0.1);
        let pos = add(&focus, &dir, dist);
        let forward = unit(&sub(&focus, &pos));
        let world_up = [0.0, 1.0, 0.0];
        let right = unit(&cross(&forward, &world_up));
        let up = unit(&cross(&right, &forward));
        let fov_rad = 44.0_f64.to_radians();
        let focal_px = 0.5 * (h as f64) / (0.5 * fov_rad).tan();
        Self { ortho: false, pos, right, up, forward, focal_px, ortho_scale: 1.0, w, h }
    }

    pub(super) fn orthographic(
        focus: V3,
        radius: f64,
        forward: V3,
        up_hint: V3,
        zoom: f64,
        w: usize,
        h: usize,
    ) -> Self {
        let fwd = unit(&forward);
        let right = unit(&cross(&fwd, &up_hint));
        let up = unit(&cross(&right, &fwd));
        let pos = add(&focus, &fwd, -radius * 4.0);
        let min_dim = w.min(h) as f64;
        let ortho_scale = (min_dim * 0.41 * zoom) / radius.max(1e-6);
        Self { ortho: true, pos, right, up, forward: fwd, focal_px: 1.0, ortho_scale, w, h }
    }

    #[inline]
    fn project(&self, p: V3) -> Option<(f64, f64, f64)> {
        let d = sub(&p, &self.pos);
        let z = dot(&d, &self.forward);
        let x = dot(&d, &self.right);
        let y = dot(&d, &self.up);
        let cx = 0.5 * self.w as f64;
        let cy = 0.5 * self.h as f64;
        if self.ortho {
            Some((cx + x * self.ortho_scale, cy - y * self.ortho_scale, z))
        } else {
            if z <= 1e-4 {
                return None;
            }
            let inv_z = self.focal_px / z;
            Some((cx + x * inv_z, cy - y * inv_z, z))
        }
    }
}

fn turbo_colormap(t: f64) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    // Smooth Viridis/Turbo-inspired high-contrast perceptual ramp
    let stops: [(f64, [f64; 3]); 6] = [
        (0.00, [48.0, 18.0, 59.0]),
        (0.20, [62.0, 108.0, 224.0]),
        (0.42, [33.0, 198.0, 186.0]),
        (0.64, [130.0, 224.0, 86.0]),
        (0.84, [249.0, 180.0, 45.0]),
        (1.00, [239.0, 68.0, 68.0]),
    ];
    for w in stops.windows(2) {
        if t <= w[1].0 {
            let f = (t - w[0].0) / (w[1].0 - w[0].0).max(1e-9);
            return [
                (w[0].1[0] + f * (w[1].1[0] - w[0].1[0])).round() as u8,
                (w[0].1[1] + f * (w[1].1[1] - w[0].1[1])).round() as u8,
                (w[0].1[2] + f * (w[1].1[2] - w[0].1[2])).round() as u8,
            ];
        }
    }
    [239, 68, 68]
}

fn shade_point(p: &DensePoint, mode: ColorMode, y_lo: f64, y_span: f64, view_dir: V3) -> [u8; 3] {
    let n = [p.normal[0] as f64, p.normal[1] as f64, p.normal[2] as f64];
    let nl = norm(&n);
    let has_n = nl > 1e-3;
    let nu = if has_n { [n[0] / nl, n[1] / nl, n[2] / nl] } else { [0.0, 1.0, 0.0] };
    match mode {
        ColorMode::Rgb => p.rgb,
        ColorMode::Height => {
            let t = ((p.xyz[1] as f64 - y_lo) / y_span.max(1e-6)).clamp(0.0, 1.0);
            let base = turbo_colormap(t);
            if has_n {
                let k = 0.68 + 0.32 * dot(&nu, &[0.45, 0.80, 0.38]).abs();
                [
                    (base[0] as f64 * k).min(255.0) as u8,
                    (base[1] as f64 * k).min(255.0) as u8,
                    (base[2] as f64 * k).min(255.0) as u8,
                ]
            } else {
                base
            }
        }
        ColorMode::Normal => {
            if !has_n {
                return [110, 120, 138];
            }
            [
                ((nu[0] * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                ((nu[1] * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                ((nu[2] * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
            ]
        }
        ColorMode::Shaded | ColorMode::Cad => {
            let mut base = [p.rgb[0] as f64, p.rgb[1] as f64, p.rgb[2] as f64];
            if mode == ColorMode::Cad {
                // Slightly desaturate cloud so bright cyan/gold CAD wireframes pop
                let luma = 0.299 * base[0] + 0.587 * base[1] + 0.114 * base[2];
                for c in &mut base {
                    *c = 0.52 * luma + 0.22 * *c;
                }
            }
            if !has_n {
                return [
                    base[0].clamp(0.0, 255.0) as u8,
                    base[1].clamp(0.0, 255.0) as u8,
                    base[2].clamp(0.0, 255.0) as u8,
                ];
            }
            // Flip normal toward camera if needed for consistent two-sided point shading
            let nn = if dot(&nu, &view_dir) > 0.0 { [-nu[0], -nu[1], -nu[2]] } else { nu };
            let key = dot(&nn, &[0.48, 0.78, 0.40]).max(0.0);
            let fill = dot(&nn, &[-0.60, 0.35, -0.72]).max(0.0);
            let hemi = 0.5 + 0.5 * nn[1];
            let lit = 0.36 + 0.20 * hemi + 0.48 * key + 0.16 * fill;
            [
                (base[0] * lit).clamp(0.0, 255.0) as u8,
                (base[1] * lit).clamp(0.0, 255.0) as u8,
                (base[2] * lit).clamp(0.0, 255.0) as u8,
            ]
        }
    }
}

fn draw_3d_seg(
    img: &mut Img,
    zbuf: &[f32],
    cam: &CamView,
    a: V3,
    b: V3,
    Stroke { col, thick, depth_test }: Stroke,
) {
    let (Some((x0, y0, z0)), Some((x1, y1, z1))) = (cam.project(a), cam.project(b)) else {
        return;
    };
    if !depth_test {
        if thick {
            thick_line(img, [x0, y0], [x1, y1], 1, col, 0.9);
        } else {
            line(img, [x0, y0], [x1, y1], col, 0.85);
        }
        return;
    }
    let steps = (x1 - x0).hypot(y1 - y0).ceil().max(1.0) as i64;
    if steps > 8000 {
        return;
    }
    let w = img.w as i64;
    let h = img.h as i64;
    for s in 0..=steps {
        let t = s as f64 / steps as f64;
        let x = (x0 + (x1 - x0) * t).round() as i64;
        let y = (y0 + (y1 - y0) * t).round() as i64;
        let z = (z0 + (z1 - z0) * t) as f32;
        if x < 0 || y < 0 || x >= w || y >= h {
            continue;
        }
        let zb = zbuf[y as usize * img.w + x as usize];
        let visible = !zb.is_finite() || z <= zb + 0.03 * z.abs().max(0.05);
        let alpha = if visible { 0.92 } else { 0.25 };
        if thick {
            for dy in -1i64..=1i64 {
                for dx in -1i64..=1i64 {
                    if dx.abs() + dy.abs() <= 1 {
                        img.blend(x + dx, y + dy, col, alpha);
                    }
                }
            }
        } else {
            img.blend(x, y, col, alpha);
        }
    }
}

fn nice_step(span: f64) -> f64 {
    let raw = (span / 6.0).max(1e-6);
    let p = 10.0_f64.powf(raw.log10().floor());
    for m in [1.0, 2.0, 5.0, 10.0] {
        if m * p >= raw {
            return m * p;
        }
    }
    10.0 * p
}

pub(super) fn draw_panel(
    scene: &RenderScene,
    cam: &CamView,
    mode: ColorMode,
    PanelLayers { splat_override, show_cameras, show_cad, show_grid }: PanelLayers,
    label: &str,
) -> (Img, f64) {
    let bg = [11, 15, 23];
    let mut img = Img::new(cam.w, cam.h, bg);
    let mut zbuf = vec![f32::INFINITY; cam.w * cam.h];

    // Subtle dark gradient backdrop
    for y in 0..cam.h {
        let f = y as f64 / cam.h.max(1) as f64;
        let c = [(10.0 + 7.0 * f) as u8, (14.0 + 9.0 * f) as u8, (22.0 + 13.0 * f) as u8];
        let row = y * cam.w * 3;
        for x in 0..cam.w {
            img.px[row + x * 3] = c[0];
            img.px[row + x * 3 + 1] = c[1];
            img.px[row + x * 3 + 2] = c[2];
        }
    }

    // Ground grid (behind geometry)
    if show_grid {
        let step = nice_step(scene.radius * 2.0);
        let half_n = ((scene.radius * 1.6) / step).ceil().clamp(2.0, 10.0) as i32;
        let gx0 = (scene.focus[0] / step).round() * step;
        let gz0 = (scene.focus[2] / step).round() * step;
        let gy = scene.ground_y;
        let grid_col = [28, 38, 54];
        let major_col = [42, 56, 78];
        for i in -half_n..=half_n {
            let col = if i == 0 { major_col } else { grid_col };
            let x = gx0 + i as f64 * step;
            let z = gz0 + i as f64 * step;
            draw_3d_seg(
                &mut img,
                &zbuf,
                cam,
                [x, gy, gz0 - half_n as f64 * step],
                [x, gy, gz0 + half_n as f64 * step],
                Stroke { col, thick: false, depth_test: false },
            );
            draw_3d_seg(
                &mut img,
                &zbuf,
                cam,
                [gx0 - half_n as f64 * step, gy, z],
                [gx0 + half_n as f64 * step, gy, z],
                Stroke { col, thick: false, depth_test: false },
            );
        }
    }

    // Adaptive splat radius based on point density and panel size
    let splat_r: i32 = splat_override.unwrap_or_else(|| {
        let density = scene.points.len() as f64 / ((cam.w * cam.h) as f64).max(1.0);
        if density > 0.45 {
            1
        } else if density > 0.08 {
            2
        } else {
            3
        }
    });

    let y_lo = scene.bmin[1];
    let y_span = (scene.bmax[1] - scene.bmin[1]).max(1e-4);
    let w_i = cam.w as i32;
    let h_i = cam.h as i32;

    for p in &scene.points {
        let pos = [p.xyz[0] as f64, p.xyz[1] as f64, p.xyz[2] as f64];
        let Some((sx, sy, sz)) = cam.project(pos) else { continue };
        let ix = sx.round() as i32;
        let iy = sy.round() as i32;
        if ix < -splat_r || iy < -splat_r || ix >= w_i + splat_r || iy >= h_i + splat_r {
            continue;
        }
        let zf = sz as f32;
        let col = shade_point(p, mode, y_lo, y_span, cam.forward);
        if splat_r == 0 {
            let idx = iy as usize * cam.w + ix as usize;
            if zf < zbuf[idx] {
                zbuf[idx] = zf;
                let off = idx * 3;
                img.px[off..off + 3].copy_from_slice(&col);
            }
        } else {
            let r2 = splat_r * splat_r + if splat_r >= 2 { 1 } else { 0 };
            for dy in -splat_r..=splat_r {
                let yy = iy + dy;
                if yy < 0 || yy >= h_i {
                    continue;
                }
                let row_idx = yy as usize * cam.w;
                for dx in -splat_r..=splat_r {
                    if dx * dx + dy * dy > r2 {
                        continue;
                    }
                    let xx = ix + dx;
                    if xx < 0 || xx >= w_i {
                        continue;
                    }
                    let idx = row_idx + xx as usize;
                    // Slight center bias keeps foreground sharp while filling gaps
                    let z_bias = zf + 0.0005 * (dx * dx + dy * dy) as f32;
                    if z_bias < zbuf[idx] {
                        zbuf[idx] = z_bias;
                        let off = idx * 3;
                        img.px[off..off + 3].copy_from_slice(&col);
                    }
                }
            }
        }
    }

    let covered = zbuf.iter().filter(|z| z.is_finite()).count();
    let coverage = covered as f64 / (cam.w * cam.h).max(1) as f64;

    // CAD wireframe overlay
    if show_cad && !scene.cad.is_empty() {
        for item in &scene.cad {
            match item {
                CadOverlay::Box { center, axes, size, color, .. } => {
                    let hx = 0.5 * size[0];
                    let hy = 0.5 * size[1];
                    let hz = 0.5 * size[2];
                    let mut c = [[0.0; 3]; 8];
                    for (idx, corner) in c[..8].iter_mut().enumerate() {
                        let sx = if idx & 1 != 0 { hx } else { -hx };
                        let sy = if idx & 2 != 0 { hy } else { -hy };
                        let sz = if idx & 4 != 0 { hz } else { -hz };
                        *corner = add(&add(&add(center, &axes[0], sx), &axes[1], sy), &axes[2], sz);
                    }
                    let edges = [
                        (0, 1),
                        (2, 3),
                        (4, 5),
                        (6, 7),
                        (0, 2),
                        (1, 3),
                        (4, 6),
                        (5, 7),
                        (0, 4),
                        (1, 5),
                        (2, 6),
                        (3, 7),
                    ];
                    for (a, b) in edges {
                        draw_3d_seg(
                            &mut img,
                            &zbuf,
                            cam,
                            c[a],
                            c[b],
                            Stroke { col: *color, thick: true, depth_test: true },
                        );
                    }
                }
                CadOverlay::Cylinder { base, top, axis, radius, color, .. } => {
                    let ref_v = if axis[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
                    let u = unit(&cross(axis, &ref_v));
                    let v = unit(&cross(axis, &u));
                    let segs = 28;
                    for s in 0..segs {
                        let a0 = 2.0 * PI * s as f64 / segs as f64;
                        let a1 = 2.0 * PI * ((s + 1) % segs) as f64 / segs as f64;
                        let off0 = add(&add(&[0.0; 3], &u, radius * a0.cos()), &v, radius * a0.sin());
                        let off1 = add(&add(&[0.0; 3], &u, radius * a1.cos()), &v, radius * a1.sin());
                        draw_3d_seg(
                            &mut img,
                            &zbuf,
                            cam,
                            add(base, &off0, 1.0),
                            add(base, &off1, 1.0),
                            Stroke { col: *color, thick: true, depth_test: true },
                        );
                        draw_3d_seg(
                            &mut img,
                            &zbuf,
                            cam,
                            add(top, &off0, 1.0),
                            add(top, &off1, 1.0),
                            Stroke { col: *color, thick: true, depth_test: true },
                        );
                        if s % 7 == 0 {
                            draw_3d_seg(
                                &mut img,
                                &zbuf,
                                cam,
                                add(base, &off0, 1.0),
                                add(top, &off0, 1.0),
                                Stroke { col: *color, thick: false, depth_test: true },
                            );
                        }
                    }
                }
                CadOverlay::Sphere { center, radius, color, .. } => {
                    let segs = 28;
                    let basis = [
                        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                        ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
                    ];
                    for (u, v) in basis {
                        for s in 0..segs {
                            let a0 = 2.0 * PI * s as f64 / segs as f64;
                            let a1 = 2.0 * PI * ((s + 1) % segs) as f64 / segs as f64;
                            let p0 = add(&add(center, &u, radius * a0.cos()), &v, radius * a0.sin());
                            let p1 = add(&add(center, &u, radius * a1.cos()), &v, radius * a1.sin());
                            draw_3d_seg(
                                &mut img,
                                &zbuf,
                                cam,
                                p0,
                                p1,
                                Stroke { col: *color, thick: false, depth_test: true },
                            );
                        }
                    }
                }
                CadOverlay::Plane { outer, color, .. } => {
                    for i in 0..outer.len() {
                        draw_3d_seg(
                            &mut img,
                            &zbuf,
                            cam,
                            outer[i],
                            outer[(i + 1) % outer.len()],
                            Stroke { col: *color, thick: false, depth_test: true },
                        );
                    }
                }
                CadOverlay::Dimension { label: dim_txt, a, b } => {
                    let dim_col = [253, 224, 71];
                    draw_3d_seg(
                        &mut img,
                        &zbuf,
                        cam,
                        *a,
                        *b,
                        Stroke { col: dim_col, thick: true, depth_test: false },
                    );
                    let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])];
                    if let Some((mx, my, _)) = cam.project(mid) {
                        let tw = text_width(dim_txt, 1);
                        let bx = (mx as i64 - tw / 2 - 4).clamp(6, cam.w as i64 - tw - 12);
                        let by = (my as i64 - 7).clamp(26, cam.h as i64 - 22);
                        rect_fill(&mut img, bx, by, bx + tw + 8, by + 13, [15, 23, 42], 0.85);
                        text(&mut img, bx + 4, by + 3, dim_txt, 1, dim_col, [15, 23, 42]);
                    }
                }
            }
        }
    }

    // Camera frustums and trajectory
    if show_cameras && !scene.cameras.is_empty() {
        let f_sz = (scene.radius * 0.085).max(0.01);
        let path_col = [245, 158, 11];
        let frust_col = [56, 189, 248];
        for w in scene.cameras.windows(2) {
            draw_3d_seg(
                &mut img,
                &zbuf,
                cam,
                w[0].center,
                w[1].center,
                Stroke { col: path_col, thick: false, depth_test: false },
            );
        }
        for c in &scene.cameras {
            let tip = add(&c.center, &c.forward, f_sz);
            let hw = f_sz * 0.62;
            let hh = f_sz * 0.44;
            let c0 = add(&add(&tip, &c.right, -hw), &c.up, -hh);
            let c1 = add(&add(&tip, &c.right, hw), &c.up, -hh);
            let c2 = add(&add(&tip, &c.right, hw), &c.up, hh);
            let c3 = add(&add(&tip, &c.right, -hw), &c.up, hh);
            for corner in [c0, c1, c2, c3] {
                draw_3d_seg(
                    &mut img,
                    &zbuf,
                    cam,
                    c.center,
                    corner,
                    Stroke { col: frust_col, thick: false, depth_test: false },
                );
            }
            for (p, q) in [(c0, c1), (c1, c2), (c2, c3), (c3, c0)] {
                draw_3d_seg(
                    &mut img,
                    &zbuf,
                    cam,
                    p,
                    q,
                    Stroke { col: frust_col, thick: false, depth_test: false },
                );
            }
        }
    }

    // Panel border & label pill
    let border = [38, 49, 68];
    line(&mut img, [0.0, 0.0], [(cam.w - 1) as f64, 0.0], border, 1.0);
    line(&mut img, [0.0, (cam.h - 1) as f64], [(cam.w - 1) as f64, (cam.h - 1) as f64], border, 1.0);
    line(&mut img, [0.0, 0.0], [0.0, (cam.h - 1) as f64], border, 1.0);
    line(&mut img, [(cam.w - 1) as f64, 0.0], [(cam.w - 1) as f64, (cam.h - 1) as f64], border, 1.0);

    let pill_w = text_width(label, 1) + 14;
    rect_fill(&mut img, 10, 10, 10 + pill_w, 29, [15, 23, 42], 0.88);
    text(&mut img, 17, 16, label, 1, [226, 232, 240], [15, 23, 42]);

    // 3D Axis triad in bottom-left
    let ox = 34.0;
    let oy = (cam.h as f64) - 32.0;
    let len = 20.0;
    for (axis, col, ch) in [
        ([1.0, 0.0, 0.0], [248, 113, 113], "X"),
        ([0.0, 1.0, 0.0], [74, 222, 128], "UP"),
        ([0.0, 0.0, 1.0], [96, 165, 250], "Z"),
    ] {
        let px = ox + dot(&axis, &cam.right) * len;
        let py = oy - dot(&axis, &cam.up) * len;
        thick_line(&mut img, [ox, oy], [px, py], 1, col, 0.95);
        text(&mut img, (px + 4.0) as i64, (py - 4.0) as i64, ch, 1, col, [11, 15, 23]);
    }

    // Scale bar on orthographic views
    if cam.ortho {
        let bar_world = nice_step(scene.radius * 1.1);
        let bar_px = (bar_world * cam.ortho_scale).clamp(24.0, (cam.w as f64) * 0.35);
        let actual_world = bar_px / cam.ortho_scale;
        let x1 = (cam.w as i64) - 18;
        let x0 = x1 - bar_px.round() as i64;
        let yb = (cam.h as i64) - 18;
        let u = if scene.units == "m" { "m" } else { "u" };
        let s_lbl = if actual_world >= 1.0 {
            format!("{:.2} {u}", actual_world)
        } else {
            format!("{:.0} mm", actual_world * 1000.0)
        };
        let tw = text_width(&s_lbl, 1);
        rect_fill(&mut img, x0 - 6, yb - 18, x1 + 6, yb + 6, [15, 23, 42], 0.80);
        thick_line(&mut img, [x0 as f64, yb as f64], [x1 as f64, yb as f64], 1, [241, 245, 249], 1.0);
        line(&mut img, [x0 as f64, (yb - 4) as f64], [x0 as f64, (yb + 4) as f64], [241, 245, 249], 1.0);
        line(&mut img, [x1 as f64, (yb - 4) as f64], [x1 as f64, (yb + 4) as f64], [241, 245, 249], 1.0);
        text(&mut img, (x0 + x1 - tw) / 2, yb - 13, &s_lbl, 1, [241, 245, 249], [15, 23, 42]);
    }

    // Color legend for height mode
    if mode == ColorMode::Height {
        let lx = (cam.w as i64) - 30;
        let ly = 40i64;
        let lh = ((cam.h as i64) - 96).clamp(60, 220);
        rect_fill(&mut img, lx - 54, ly - 8, lx + 18, ly + lh + 12, [15, 23, 42], 0.82);
        for i in 0..lh {
            let t = 1.0 - (i as f64 / (lh - 1).max(1) as f64);
            let c = turbo_colormap(t);
            for dx in 0..10 {
                img.set(lx + dx, ly + i, c);
            }
        }
        let u = if scene.units == "m" { "m" } else { "u" };
        text(
            &mut img,
            lx - 50,
            ly,
            &format!("{:.2}{u}", scene.bmax[1] - scene.bmin[1]),
            1,
            [226, 232, 240],
            [15, 23, 42],
        );
        text(&mut img, lx - 50, ly + lh - 7, &format!("0.00{u}"), 1, [226, 232, 240], [15, 23, 42]);
    }

    (img, coverage)
}
