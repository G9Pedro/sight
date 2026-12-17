//! Region selection and point export.

use super::{r4, CloudContext, R};
use crate::auto_types::{write_ply, DensePoint};
use crate::geom::{dot, V3};
use crate::json::{json, Value};
use std::path::Path;

pub(super) fn query_crop(
    ctx: &CloudContext,
    min_pt: Option<V3>,
    max_pt: Option<V3>,
    above: Option<f64>,
    below: Option<f64>,
    out_ply: Option<&Path>,
) -> R<Value> {
    let kept: Vec<DensePoint> = ctx
        .points
        .iter()
        .copied()
        .filter(|p| {
            let v = [p.xyz[0] as f64, p.xyz[1] as f64, p.xyz[2] as f64];
            if let Some(mn) = min_pt {
                if v[0] < mn[0] || v[1] < mn[1] || v[2] < mn[2] {
                    return false;
                }
            }
            if let Some(mx) = max_pt {
                if v[0] > mx[0] || v[1] > mx[1] || v[2] > mx[2] {
                    return false;
                }
            }
            let h = dot(&v, &ctx.up);
            if let Some(a) = above {
                if h < a {
                    return false;
                }
            }
            if let Some(b) = below {
                if h > b {
                    return false;
                }
            }
            true
        })
        .collect();
    if let Some(p) = out_ply {
        write_ply(p, &kept, &[])?;
    }
    Ok(json!({
        "ok": true,
        "query": "crop",
        "units": ctx.units,
        "inputPoints": ctx.points.len(),
        "keptPoints": kept.len(),
        "keptFraction": r4(kept.len() as f64 / ctx.points.len().max(1) as f64),
        "out": out_ply.map(|p| p.to_string_lossy().to_string()),
    }))
}
