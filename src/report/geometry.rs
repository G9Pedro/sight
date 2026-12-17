//! Pack quantized points and project CAD and camera wireframes.

use crate::geom::{add, cross, unit, V3};
use crate::json::{json, Value};
use crate::render::{CadOverlay, RenderScene};
use std::f64::consts::PI;

fn b64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { TABLE[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[(n & 63) as usize] as char } else { '=' });
    }
    out
}

pub(super) struct PackedPoints {
    pub(super) base64: String,
    pub(super) count: usize,
    pub(super) bmin: V3,
    pub(super) span: V3,
}

pub(super) fn pack_points(scene: &RenderScene, max_points: std::num::NonZeroUsize) -> PackedPoints {
    let n = scene.points.len();
    let step = (n / max_points).max(1);
    let bmin = scene.bmin;
    let span = [
        (scene.bmax[0] - bmin[0]).max(1e-6),
        (scene.bmax[1] - bmin[1]).max(1e-6),
        (scene.bmax[2] - bmin[2]).max(1e-6),
    ];
    let cap = n.div_ceil(step);
    // 12 bytes/point: 3x u16 quantized pos, 3x u8 rgb, 3x i8 normal
    let mut buf = Vec::with_capacity(cap * 12);
    let mut count = 0usize;
    for p in scene.points.iter().step_by(step) {
        for k in 0..3 {
            let t = ((p.xyz[k] as f64 - bmin[k]) / span[k]).clamp(0.0, 1.0);
            let q = (t * 65535.0).round() as u16;
            buf.extend_from_slice(&q.to_le_bytes());
        }
        buf.extend_from_slice(&p.rgb);
        for normal in p.normal {
            let nv = (normal.clamp(-1.0, 1.0) * 127.0).round() as i8;
            buf.push(nv as u8);
        }
        count += 1;
    }
    PackedPoints { base64: b64_encode(&buf), count, bmin, span }
}

pub(super) struct Wireframes {
    pub(super) cam_lines: Vec<[f64; 6]>,
    pub(super) cad_lines: Vec<[f64; 6]>,
    pub(super) dim_labels: Vec<Value>,
}

pub(super) fn build_wireframes(scene: &RenderScene) -> Wireframes {
    let mut cam_lines: Vec<[f64; 6]> = vec![];
    let f_sz = (scene.radius * 0.085).max(0.01);
    for w in scene.cameras.windows(2) {
        cam_lines.push([
            w[0].center[0],
            w[0].center[1],
            w[0].center[2],
            w[1].center[0],
            w[1].center[1],
            w[1].center[2],
        ]);
    }
    for c in &scene.cameras {
        let tip = add(&c.center, &c.forward, f_sz);
        let hw = f_sz * 0.62;
        let hh = f_sz * 0.44;
        let corners = [
            add(&add(&tip, &c.right, -hw), &c.up, -hh),
            add(&add(&tip, &c.right, hw), &c.up, -hh),
            add(&add(&tip, &c.right, hw), &c.up, hh),
            add(&add(&tip, &c.right, -hw), &c.up, hh),
        ];
        for q in corners {
            cam_lines.push([c.center[0], c.center[1], c.center[2], q[0], q[1], q[2]]);
        }
        for i in 0..4 {
            let a = corners[i];
            let b = corners[(i + 1) % 4];
            cam_lines.push([a[0], a[1], a[2], b[0], b[1], b[2]]);
        }
    }

    let mut cad_lines: Vec<[f64; 6]> = vec![];
    let mut dim_labels: Vec<Value> = vec![];
    let push_seg = |dst: &mut Vec<[f64; 6]>, a: V3, b: V3| {
        dst.push([a[0], a[1], a[2], b[0], b[1], b[2]]);
    };
    for item in &scene.cad {
        match item {
            CadOverlay::Box { center, axes, size, .. } => {
                let (hx, hy, hz) = (0.5 * size[0], 0.5 * size[1], 0.5 * size[2]);
                let mut c = [[0.0; 3]; 8];
                for (idx, corner) in c[..8].iter_mut().enumerate() {
                    let sx = if idx & 1 != 0 { hx } else { -hx };
                    let sy = if idx & 2 != 0 { hy } else { -hy };
                    let sz = if idx & 4 != 0 { hz } else { -hz };
                    *corner = add(&add(&add(center, &axes[0], sx), &axes[1], sy), &axes[2], sz);
                }
                for (a, b) in [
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
                ] {
                    push_seg(&mut cad_lines, c[a], c[b]);
                }
            }
            CadOverlay::Cylinder { base, top, axis, radius, .. } => {
                let ref_v = if axis[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
                let u = unit(&cross(axis, &ref_v));
                let v = unit(&cross(axis, &u));
                let segs = 24;
                for s in 0..segs {
                    let a0 = 2.0 * PI * s as f64 / segs as f64;
                    let a1 = 2.0 * PI * ((s + 1) % segs) as f64 / segs as f64;
                    let o0 = add(&add(&[0.0; 3], &u, radius * a0.cos()), &v, radius * a0.sin());
                    let o1 = add(&add(&[0.0; 3], &u, radius * a1.cos()), &v, radius * a1.sin());
                    push_seg(&mut cad_lines, add(base, &o0, 1.0), add(base, &o1, 1.0));
                    push_seg(&mut cad_lines, add(top, &o0, 1.0), add(top, &o1, 1.0));
                    if s % 6 == 0 {
                        push_seg(&mut cad_lines, add(base, &o0, 1.0), add(top, &o0, 1.0));
                    }
                }
            }
            CadOverlay::Sphere { center, radius, .. } => {
                let segs = 24;
                for (u, v) in [
                    ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                    ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                    ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
                ] {
                    for s in 0..segs {
                        let a0 = 2.0 * PI * s as f64 / segs as f64;
                        let a1 = 2.0 * PI * ((s + 1) % segs) as f64 / segs as f64;
                        push_seg(
                            &mut cad_lines,
                            add(&add(center, &u, radius * a0.cos()), &v, radius * a0.sin()),
                            add(&add(center, &u, radius * a1.cos()), &v, radius * a1.sin()),
                        );
                    }
                }
            }
            CadOverlay::Plane { outer, .. } => {
                for i in 0..outer.len() {
                    push_seg(&mut cad_lines, outer[i], outer[(i + 1) % outer.len()]);
                }
            }
            CadOverlay::Dimension { label, a, b } => {
                push_seg(&mut cad_lines, *a, *b);
                dim_labels.push(
                    json!({ "label": label, "mid": [0.5*(a[0]+b[0]), 0.5*(a[1]+b[1]), 0.5*(a[2]+b[2])] }),
                );
            }
        }
    }
    Wireframes { cam_lines, cad_lines, dim_labels }
}
