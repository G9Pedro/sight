//! Robust weights and noise scales for one iteration.
use super::math::{mad_sigma, median};
use super::observe::ViewObs;

fn weight_edges(
    o: &mut ViewObs,
    c: f64,
    last: bool,
    px_unit: f64,
    means: &mut Vec<f64>,
    within: &mut Vec<f64>,
) {
    let n = o.edges.len();
    let (mut sum, mut wsum, mut raw) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for k in 0..o.r.len() {
        let (r, e) = (o.r[k], o.edge[k]);
        let t = r / c;
        let w = if last {
            let u = (1.0 - (t / 3.0) * (t / 3.0)).max(0.0);
            u * u
        } else {
            1.0 / (1.0 + t * t)
        };
        o.w[k] = w;
        sum[e] += w * r;
        wsum[e] += w;
        raw[e] += r;
    }
    for (i, e) in o.edges.iter_mut().enumerate() {
        let count = e.count as f64;
        e.mean = if wsum[i] > 0.0 { sum[i] / wsum[i] } else { raw[i] / count };
        e.weight = wsum[i];
        if last && (wsum[i] < 0.25 * count || (raw[i] / count).abs() > (2.5 * c).max(px_unit)) {
            e.weight = 0.0;
        }
        if e.weight > 0.0 {
            means.push(e.mean);
        }
    }
    for k in 0..o.r.len() {
        let e = &o.edges[o.edge[k]];
        if e.weight == 0.0 {
            o.w[k] = 0.0;
        } else {
            within.push(o.r[k] - e.mean);
        }
    }
}

/// Cauchy weights early, then Tukey weights with whole-edge rejection. Each
/// edge counts once; edges of very few samples count for less.
pub(super) fn weigh(obs: &mut [ViewObs], min_scale: f64, last: bool, px_unit: f64) {
    let mut r: Vec<f64> = obs.iter().flat_map(|o| o.r.iter().copied()).collect();
    let mad = if r.is_empty() {
        0.0
    } else {
        let m = median(&mut r);
        mad_sigma(&r, m)
    };
    let c = min_scale.max(if last { 1.5 } else { 1.0 } * mad);
    let (mut means, mut within) = (Vec::new(), Vec::new());
    for o in obs.iter_mut() {
        weight_edges(o, c, last, px_unit, &mut means, &mut within);
    }
    let inside = if within.is_empty() { 0.0 } else { mad_sigma(&within, 0.0) };
    let between = if last && means.len() >= 4 { mad_sigma(&means, 0.0) } else { 0.5 * px_unit };
    let sigma = (0.1 * px_unit).max(inside / 2.0).max(between);
    for e in obs.iter_mut().flat_map(|o| o.edges.iter_mut()) {
        e.scale =
            if e.weight > 0.0 { (e.count as f64 / 6.0).min(1.0) / (e.weight * sigma * sigma) } else { 0.0 };
    }
}
