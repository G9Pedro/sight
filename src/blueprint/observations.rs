//! Distinguish hidden points from observations, then accumulate pick residuals for the legend.
use super::{f1, f2, in_view_margin, point_2d, point_3d, xml_escape, Drawing, PickStats};
use crate::geom::{dist2, V2};
use crate::json::Value;
use std::collections::HashSet;
use std::fmt::Write;
fn parse_xy(v: &Value) -> Option<V2> {
    let a = v.as_array()?;
    if a.len() < 2 {
        return None;
    }
    let (x, y) = (a[0].as_f64()?, a[1].as_f64()?);
    (x.is_finite() && y.is_finite()).then_some([x, y])
}

struct OccludedEntry {
    name: String,
    px: V2,
    ground_px: Option<V2>,
    partner: Option<String>,
}

fn collect_backprojections(solved: Option<&Value>, view: &str) -> Vec<OccludedEntry> {
    let mut out = vec![];
    let Some(bp) = solved.and_then(|v| v.get("backprojections")) else { return out };
    let parse_obj = |name_fallback: Option<&str>,
                     obj: &crate::json::Map<String, Value>|
     -> Option<OccludedEntry> {
        if let Some(v) = obj.get("view").and_then(|x| x.as_str()) {
            if v != view {
                return None;
            }
        }
        let name = obj
            .get("name")
            .or_else(|| obj.get("point"))
            .and_then(|x| x.as_str())
            .or(name_fallback)?
            .to_string();
        let px = obj
            .get("at")
            .or_else(|| obj.get("px"))
            .or_else(|| obj.get("pixel"))
            .or_else(|| obj.get("xy"))
            .and_then(parse_xy)?;
        let ground_px =
            obj.get("ground").or_else(|| obj.get("drop")).or_else(|| obj.get("partnerPx")).and_then(parse_xy);
        let partner =
            obj.get("partner").or_else(|| obj.get("groundPoint")).and_then(|x| x.as_str()).map(String::from);
        Some(OccludedEntry { name, px, ground_px, partner })
    };
    if let Some(arr) = bp.as_array() {
        for item in arr {
            if let Some(obj) = item.as_object() {
                if let Some(e) = parse_obj(None, obj) {
                    out.push(e);
                }
            }
        }
    } else if let Some(map) = bp.as_object() {
        if let Some(v_entry) = map.get(view) {
            if let Some(arr) = v_entry.as_array() {
                for item in arr {
                    if let Some(obj) = item.as_object() {
                        if let Some(e) = parse_obj(None, obj) {
                            out.push(e);
                        }
                    }
                }
            } else if let Some(vmap) = v_entry.as_object() {
                for (k, val) in vmap {
                    if let Some(px) = parse_xy(val) {
                        out.push(OccludedEntry { name: k.clone(), px, ground_px: None, partner: None });
                    } else if let Some(obj) = val.as_object() {
                        if let Some(e) = parse_obj(Some(k), obj) {
                            out.push(e);
                        }
                    }
                }
            }
        } else {
            for (k, val) in map {
                if let Some(px) = parse_xy(val) {
                    out.push(OccludedEntry { name: k.clone(), px, ground_px: None, partner: None });
                } else if let Some(obj) = val.as_object() {
                    if let Some(e) = parse_obj(Some(k), obj) {
                        out.push(e);
                    }
                }
            }
        }
    }
    out
}

impl Drawing<'_> {
    pub(super) fn occluded(&self, out: &mut String) -> usize {
        let Self {
            scene: sc,
            view,
            solved,
            camera: cam_opt,
            palette: ref pal,
            datum_z: dz,
            size: [fw, fh],
            ..
        } = *self;

        let _ = writeln!(out, "  <g id=\"occluded\">");
        let mut occ_seen: HashSet<String> = HashSet::new();
        let mut occ_items = collect_backprojections(solved, view);
        for e in &occ_items {
            occ_seen.insert(e.name.clone());
        }
        if let (Some(st), Some(cam)) = (&sc.state, cam_opt) {
            for (name, pos) in &st.positions {
                if sc.point_pixel(name, view).is_some()
                    || occ_seen.contains(name)
                    || name.ends_with(".center")
                    || sc.circles.contains_key(name)
                {
                    continue;
                }
                let (q, z) = cam.project(pos);
                if z > 0.0 && q[0] >= 0.0 && q[1] >= 0.0 && q[0] <= fw && q[1] <= fh {
                    occ_seen.insert(name.clone());
                    occ_items.push(OccludedEntry {
                        name: name.clone(),
                        px: q,
                        ground_px: None,
                        partner: None,
                    });
                }
            }
        }
        let occ_count = occ_items.len();
        for item in &occ_items {
            let q = item.px;
            let ground_px = item
                .ground_px
                .or_else(|| item.partner.as_deref().and_then(|p| point_2d(sc, view, cam_opt, p, false)))
                .or_else(|| {
                    for v in &sc.vertical {
                        let (a, b, _) = v.pair();
                        if a == &item.name {
                            if let Some(gp) = point_2d(sc, view, cam_opt, b, false) {
                                return Some(gp);
                            }
                        } else if b == &item.name {
                            if let Some(gp) = point_2d(sc, view, cam_opt, a, false) {
                                return Some(gp);
                            }
                        }
                    }
                    let cam = cam_opt?;
                    let p3 = point_3d(sc, &item.name)?;
                    if (p3[2] - dz).abs() > 0.05 {
                        let (gq, gz) = cam.project(&[p3[0], p3[1], dz]);
                        if gz > 0.0 && in_view_margin(gq, fw, fh, 40.0) && dist2(&q, &gq) > 2.0 {
                            return Some(gq);
                        }
                    }
                    None
                });
            if let Some(gq) = ground_px {
                let _ = writeln!(
                out,
                "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.2\" stroke-dasharray=\"4,3\" opacity=\"0.85\"/>",
                f2(q[0]), f2(q[1]), f2(gq[0]), f2(gq[1]), pal.occluded
            );
                let _ = writeln!(
                    out,
                    "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.3\"/>",
                    f2(gq[0] - 5.0),
                    f2(gq[1]),
                    f2(gq[0] + 5.0),
                    f2(gq[1]),
                    pal.occluded
                );
            }
            if let Some(sig) =
                sc.state.as_ref().and_then(|st| st.reproj_sigma_px.get(view)).and_then(|m| m.get(&item.name))
            {
                let rx = (2.0 * sig[0]).clamp(4.0, 80.0);
                let ry = (2.0 * sig[1]).clamp(4.0, 80.0);
                let _ = writeln!(
                out,
                "    <ellipse cx=\"{}\" cy=\"{}\" rx=\"{}\" ry=\"{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.0\" stroke-dasharray=\"3,3\" opacity=\"0.65\"/>",
                f2(q[0]), f2(q[1]), f2(rx), f2(ry), pal.occluded
            );
            }
            let _ = writeln!(
            out,
            "    <circle cx=\"{}\" cy=\"{}\" r=\"6.5\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.3\" stroke-dasharray=\"3,2\"/>",
            f2(q[0]), f2(q[1]), pal.occluded
        );
            let _ = writeln!(
            out,
            "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.2\" stroke-dasharray=\"3,2\"/>",
            f2(q[0] - 10.0), f2(q[1]), f2(q[0] + 10.0), f2(q[1]), pal.occluded
        );
            let _ = writeln!(
            out,
            "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.2\" stroke-dasharray=\"3,2\"/>",
            f2(q[0]), f2(q[1] - 10.0), f2(q[0]), f2(q[1] + 10.0), pal.occluded
        );
            let _ = writeln!(
                out,
                "    <text x=\"{}\" y=\"{}\" font-size=\"10.5\" font-style=\"italic\" fill=\"{}\">{}</text>",
                f2(q[0] + 10.0),
                f2(q[1] - 6.0),
                pal.occluded,
                xml_escape(&item.name)
            );
        }
        let _ = writeln!(out, "  </g>");

        occ_count
    }

    pub(super) fn picks(&self, out: &mut String) -> PickStats {
        let Self { scene: sc, view, options: opts, camera: cam_opt, palette: ref pal, .. } = *self;

        let _ = writeln!(out, "  <g id=\"picks\">");
        let mut pick_count = 0usize;
        let mut resid_sq = 0.0;
        let mut resid_n = 0usize;
        for (name, entry) in &sc.points {
            if !entry.contains_key(view) {
                continue;
            }
            let Some(q) = sc.point_pixel(name, view) else { continue };
            pick_count += 1;
            let mut col = pal.pick_base;
            let mut err_opt: Option<f64> = None;
            if let (Some(cam), Some(p3)) = (cam_opt, sc.state.as_ref().and_then(|st| st.positions.get(name)))
            {
                let (rp, z) = cam.project(p3);
                if z > 0.0 && rp[0].is_finite() && rp[1].is_finite() {
                    let err = dist2(&q, &rp);
                    err_opt = Some(err);
                    resid_sq += err * err;
                    resid_n += 1;
                    let (rc, marker_id) = if err <= 1.0 {
                        (pal.resid_low, "arr-low")
                    } else if err <= 3.0 {
                        (pal.resid_med, "arr-med")
                    } else {
                        (pal.resid_high, "arr-high")
                    };
                    col = rc;
                    let _ = writeln!(
                    out,
                    "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.2\" opacity=\"0.9\"/>",
                    f2(rp[0] - 5.0), f2(rp[1]), f2(rp[0] + 5.0), f2(rp[1]), pal.solved_mark
                );
                    let _ = writeln!(
                    out,
                    "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.2\" opacity=\"0.9\"/>",
                    f2(rp[0]), f2(rp[1] - 5.0), f2(rp[0]), f2(rp[1] + 5.0), pal.solved_mark
                );
                    if err * opts.vec_scale >= 1.5 {
                        let tip =
                            [q[0] + (rp[0] - q[0]) * opts.vec_scale, q[1] + (rp[1] - q[1]) * opts.vec_scale];
                        let _ = writeln!(
                        out,
                        "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.6\" marker-end=\"url(#{marker_id})\"/>",
                        f2(q[0]), f2(q[1]), f2(tip[0]), f2(tip[1]), rc
                    );
                    }
                }
            }
            let gap = 2.5;
            let arm = 9.5;
            let _ = writeln!(
                out,
                "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.5\"/>",
                f2(q[0] - arm),
                f2(q[1]),
                f2(q[0] - gap),
                f2(q[1]),
                col
            );
            let _ = writeln!(
                out,
                "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.5\"/>",
                f2(q[0] + gap),
                f2(q[1]),
                f2(q[0] + arm),
                f2(q[1]),
                col
            );
            let _ = writeln!(
                out,
                "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.5\"/>",
                f2(q[0]),
                f2(q[1] - arm),
                f2(q[0]),
                f2(q[1] - gap),
                col
            );
            let _ = writeln!(
                out,
                "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.5\"/>",
                f2(q[0]),
                f2(q[1] + gap),
                f2(q[0]),
                f2(q[1] + arm),
                col
            );
            let _ = writeln!(
                out,
                "    <circle cx=\"{}\" cy=\"{}\" r=\"1.3\" fill=\"{}\"/>",
                f2(q[0]),
                f2(q[1]),
                col
            );
            let tag = match err_opt {
                Some(err) if err > 1.0 => format!("{name} ({}px)", f1(err)),
                _ => name.clone(),
            };
            let _ = writeln!(
                out,
                "    <text x=\"{}\" y=\"{}\" font-size=\"10.5\" font-weight=\"600\" fill=\"{}\">{}</text>",
                f2(q[0] + 10.0),
                f2(q[1] + 4.0),
                col,
                xml_escape(&tag)
            );
        }
        let _ = writeln!(out, "  </g>");

        PickStats { count: pick_count, sum_squared_px: resid_sq, residual_count: resid_n }
    }
}
