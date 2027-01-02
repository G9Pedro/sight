//! Leave all proposed factors out of the reference solve. Only the independent
//! prediction can support a tolerance decision. Never feed a proposal its own covariance.
use crate::json::{json, Value};
use crate::{
    priors::Priors,
    problem::{Bar, Class, Obs, Problem},
    scene::Scene,
    solve::{self, Fit},
};
use std::collections::HashSet;

pub struct Request {
    scene: Scene,
    proposals: Vec<Proposal>,
    limits: Vec<Limit>,
    scale_bias_bound: Option<f64>,
    matches: Vec<DescriptorPair>,
}
crate::json::record!(strict Request {
    scene: "scene" field always,
    proposals: "proposals" optional always,
    limits: "limits" optional always,
    scale_bias_bound: "scaleBiasBound" optional always,
    matches: "matches" optional always,
});
struct Limit {
    measure: String,
    nominal_m: f64,
    tolerance_m: f64,
}
crate::json::record!(strict Limit {
    measure: "measure" field always,
    nominal_m: "nominalM" field always,
    tolerance_m: "toleranceM" field always,
});

enum Proposal {
    Length { id: String, source: String, a: String, b: String, length_m: f64, sigma_m: f64 },
    RightAngle { id: String, source: String, points: [String; 3], sigma_deg: f64 },
    Pixel { id: String, source: String, point: String, view: String, xy: [f64; 2], sigma_px: f64 },
}
impl crate::json::Decode for Proposal {
    fn decode(v: &Value) -> crate::json::Result<Self> {
        use crate::json::{check_keys, field, object};
        let m = object(v)?;
        match v["kind"].as_str() {
            Some("length") => {
                check_keys(m, &["kind", "id", "source", "a", "b", "lengthM", "sigmaM"])?;
                Ok(Self::Length {
                    id: field(m, "id")?,
                    source: field(m, "source")?,
                    a: field(m, "a")?,
                    b: field(m, "b")?,
                    length_m: field(m, "lengthM")?,
                    sigma_m: field(m, "sigmaM")?,
                })
            }
            Some("rightAngle") => {
                check_keys(m, &["kind", "id", "source", "points", "sigmaDeg"])?;
                Ok(Self::RightAngle {
                    id: field(m, "id")?,
                    source: field(m, "source")?,
                    points: field(m, "points")?,
                    sigma_deg: field(m, "sigmaDeg")?,
                })
            }
            Some("pixel") => {
                check_keys(m, &["kind", "id", "source", "point", "view", "xy", "sigmaPx"])?;
                Ok(Self::Pixel {
                    id: field(m, "id")?,
                    source: field(m, "source")?,
                    point: field(m, "point")?,
                    view: field(m, "view")?,
                    xy: field(m, "xy")?,
                    sigma_px: field(m, "sigmaPx")?,
                })
            }
            _ => Err("expected proposal kind length, rightAngle or pixel".into()),
        }
    }
}

/// Learned descriptors are supplied by the caller. Confidence scores are
/// deliberately not interpreted as geometric standard deviations.
struct DescriptorPair {
    source: String,
    view: String,
    sigma_px: f64,
    anchors: crate::json::IndexMap<String, Vec<f64>>,
    candidates: Vec<Candidate>,
}
crate::json::record!(strict DescriptorPair {
    source: "source" field always,
    view: "view" field always,
    sigma_px: "sigmaPx" field always,
    anchors: "anchors" field always,
    candidates: "candidates" field always,
});
struct Candidate {
    xy: [f64; 2],
    descriptor: Vec<f64>,
}
crate::json::record!(strict Candidate {
    xy: "xy" field always,
    descriptor: "descriptor" field always,
});

impl DescriptorPair {
    fn propose(
        mut self,
        scene: &Scene,
        out: &mut Vec<Proposal>,
        skipped: &mut Vec<Value>,
    ) -> crate::error::Result<()> {
        let dim = self.anchors.first().map_or(0, |(_, x)| x.len());
        if self.source.trim().is_empty()
            || !scene.views.contains_key(&self.view)
            || self.sigma_px <= 0.
            || !(2..=4096).contains(&dim)
            || self.anchors.len() < 2
            || self.candidates.len() < 2
            || self.anchors.len().saturating_mul(self.candidates.len()).saturating_mul(dim) > 64_000_000
        {
            return Err("invalid descriptor pair: supply source, view, sigmaPx, at least two anchors and candidates, <=64M comparisons".into());
        }
        for x in self.anchors.values_mut().chain(self.candidates.iter_mut().map(|c| &mut c.descriptor)) {
            let n = x.iter().map(|d| d * d).sum::<f64>().sqrt();
            if x.len() != dim || !n.is_finite() || n <= 1e-12 {
                return Err("invalid descriptor norm or dimension".into());
            }
            for d in x {
                *d /= n
            }
        }
        let mut best = vec![(f64::INFINITY, f64::INFINITY, 0); self.anchors.len()];
        let mut reverse = vec![(f64::INFINITY, f64::INFINITY, 0); self.candidates.len()];
        let update = |b: &mut (f64, f64, usize), d: f64, index: usize| {
            if d < b.0 {
                *b = (d, b.0, index)
            } else if d < b.1 {
                b.1 = d
            }
        };
        for (i, (name, x)) in self.anchors.iter().enumerate() {
            if !scene.points.contains_key(name) {
                return Err(crate::Error::InvalidInput(format!("unknown descriptor anchor {name}")));
            }
            for (j, c) in self.candidates.iter().enumerate() {
                let d = x.iter().zip(&c.descriptor).map(|(a, b)| (a - b).powi(2)).sum();
                update(&mut best[i], d, j);
                update(&mut reverse[j], d, i);
            }
        }
        for (i, point) in self.anchors.into_keys().enumerate() {
            let (d, next, j) = best[i];
            let (r, second, k) = reverse[j];
            if scene.points[&point].contains_key(&self.view) {
                continue;
            }
            if k != i || d >= 0.64 * next || r >= 0.64 * second {
                skipped.push(json!({"source":self.source,"point":point,"view":self.view,"reason":"ambiguous descriptor"}));
                continue;
            }
            out.push(Proposal::Pixel {
                id: format!("{}:{}:{}", self.source, self.view, point),
                source: self.source.clone(),
                view: self.view.clone(),
                point,
                xy: self.candidates[j].xy,
                sigma_px: self.sigma_px,
            })
        }
        Ok(())
    }
}

fn unavailable(reason: &str) -> Value {
    json!({"status":"unavailable","reason":reason,"measurements":[]})
}

fn quality(f: &Fit) -> crate::error::Result<()> {
    if f.catalog_only() {
        return Err("unverified catalog scale: supply an independent measured anchor".into());
    }
    if f.bound_conflict() {
        return Err("a bound disagrees with the evidence: check its limit and source".into());
    }
    if f.dof <= 0 || !f.verified_rank() || !f.prob.orphans.is_empty() || !f.prob.loose.is_empty() {
        return Err("unverified rank or weak geometry: add independent cross-view controls".into());
    }
    if !f.chi2.is_finite() || f.vf > 4. || f.has_gross_residual(4.) {
        return Err(
            "inconsistent reference observations: inspect residuals before proposing constraints".into()
        );
    }
    if f.c.obs.iter().any(|o| f.cam(o.v).project_visible(crate::geom::WorldPoint(f.at(o.r))).is_none()) {
        return Err("reference point behind a camera".into());
    }
    Ok(())
}

struct Factor<'a> {
    id: &'a str,
    source: &'a str,
    class: Class,
    ordinal: usize,
    count: usize,
    scale: f64,
}

fn attach<'a>(f: &mut Fit, p: &'a Proposal) -> crate::error::Result<Factor<'a>> {
    let c = &mut f.c;
    let index = |s: &String| c.ref_index.get(s).copied().ok_or_else(|| format!("unknown landmark {s}"));
    let factor = match p {
        Proposal::Length { id, source, a, b, length_m, sigma_m } => {
            if a == b || *length_m <= 0. || *sigma_m <= 0. {
                return Err("length needs distinct points and positive metres and sigma".into());
            }
            let ordinal = c.bars.len();
            c.bars.push(Bar {
                name: id.clone(),
                a: index(a)?,
                b: index(b)?,
                l: *length_m,
                sigma: *sigma_m,
                source: source.clone(),
            });
            Factor { id, source, class: Class::Scale, ordinal, count: 1, scale: 1. }
        }
        Proposal::RightAngle { id, source, points: [a, b, d], sigma_deg } => {
            let ids = [index(a)?, index(b)?, index(d)?];
            if !(0.0 < *sigma_deg && *sigma_deg < 90.)
                || [ids[0], ids[2]].iter().any(|&i| {
                    crate::geom::norm(&crate::geom::sub(&f.prob.at(&f.p, i), &f.prob.at(&f.p, ids[1]))) < 1e-8
                })
                || a == d
            {
                return Err("degenerate angle or invalid sigmaDeg".into());
            }
            let ordinal = c.angles.len() + c.angles_3d.len();
            c.angles_3d.push(ids);
            Factor {
                id,
                source,
                class: Class::Angle,
                ordinal,
                count: 1,
                scale: c.angle_sigma / sigma_deg.to_radians(),
            }
        }
        Proposal::Pixel { id, source, point, view, xy, sigma_px } => {
            let v = c.views.iter().position(|s| s == view).ok_or("unknown pixel view")?;
            let r = index(point)?;
            if *sigma_px <= 0.
                || (0..2).any(|i| xy[i] < 0. || xy[i] >= c.sizes[v][i])
                || c.obs.iter().any(|o| o.r == r && o.v == v)
            {
                return Err("pixel must be new, in bounds and have positive sigmaPx".into());
            }
            let ordinal = 2 * c.obs.len();
            c.obs.push(Obs { v, r, q: *xy, whitening: [[sigma_px.recip(), 0.], [0., sigma_px.recip()]] });
            Factor { id, source, class: Class::Click, ordinal, count: 2, scale: 1. }
        }
    };
    Ok(factor)
}

pub fn run(input: Value) -> crate::error::Result<Value> {
    solve_request(crate::json::from_value(input)?)
}

pub fn solve_request(request: Request) -> crate::error::Result<Value> {
    let Request { mut scene, mut proposals, limits, matches, scale_bias_bound } = request;
    if scale_bias_bound.is_some_and(|b| !(0.0..1.0).contains(&b)) {
        return Err("scaleBiasBound must be a fractional bound in [0, 1)".into());
    }
    if scene.views.len() < 2 || scene.points.is_empty() {
        return Ok(unavailable("need multiple views and independent landmarks"));
    }
    let mut skipped = vec![];
    for pair in matches {
        pair.propose(&scene, &mut proposals, &mut skipped)?
    }
    let mut sizes = crate::json::IndexMap::new();
    for (name, v) in &scene.views {
        let size = v.size.ok_or("include size in each view")?;
        if size.iter().any(|s| *s <= 0.) {
            return Err("invalid view size".into());
        }
        if !v
            .k1
            .as_ref()
            .is_some_and(|k| k.is_number() || k == "auto" || k["sigma"].as_f64().is_some_and(|s| s > 0.))
        {
            return Ok(unavailable(
                "declare calibrated k1 or estimate distortion with k1=auto in every view",
            ));
        }
        sizes.insert(name.clone(), size);
    }
    scene.robust = Some("none".into());
    scene.state = None;
    scene.model = None;
    let mut f = match solve::fit(&scene, &sizes, &Priors::load(&[])?, false, None) {
        Ok(f) => f,
        Err(e) => {
            let mut response = unavailable(&e.to_string());
            let detail = e.response();
            response["errorCode"] = detail["errorCode"].clone();
            if let Some(witness) = detail.get("witness") {
                response["witness"] = witness.clone();
            }
            return Ok(response);
        }
    };
    if let Err(e) = quality(&f) {
        return Ok(unavailable(&e.to_string()));
    }
    let mut names = HashSet::new();
    let mut measurements = vec![];
    for m in &scene.measures {
        let name = m.label();
        if !names.insert(name.clone()) {
            return Err("duplicate measure".into());
        }
        let (fun, unit, widen) = f.measure_fn(m)?;
        let value = fun(&f.p);
        let gradient = f.measurement_gradient(m)?;
        let covariance = f.scov.as_ref().ok_or("missing reference covariance")?;
        let half = 2. * f.with_systematic(&gradient, f.vf * covariance.quad_form(&gradient)).sqrt() * widen;
        if !value.is_finite() || !half.is_finite() || half <= 0. {
            return Ok(unavailable("undefined measurement variance"));
        }
        // Keep random uncertainty separate from a common multiplicative
        // calibration error. Either endpoint may be negative for a signed rise.
        let [mut low, mut high] = [value - half, value + half];
        let bias = scale_bias_bound.filter(|_| unit == "m");
        if let Some(b) = bias {
            low /= if low < 0. { 1. - b } else { 1. + b };
            high /= if high < 0. { 1. + b } else { 1. - b };
        }
        if !low.is_finite() || !high.is_finite() {
            return Ok(unavailable("unbounded measurement interval"));
        }
        let mut item =
            json!({"measure":name,"value":value,"unit":unit,"twoSigma":half,"interval":[low,high]});
        if let Some(bound) = bias {
            item["scaleBiasBound"] = json!(bound);
        }
        if let Some(l) = limits.iter().find(|l| l.measure == name) {
            if unit != "m" || l.tolerance_m <= 0. {
                return Err("limits require a metric measurement and positive toleranceM".into());
            }
            let min = l.nominal_m - l.tolerance_m;
            let max = l.nominal_m + l.tolerance_m;
            item["decision"] = json!(if low >= min && high <= max {
                "within"
            } else if high < min || low > max {
                "outside"
            } else {
                "indeterminate"
            });
        }
        measurements.push(item);
    }
    if limits.iter().any(|l| !names.remove(&l.measure)) {
        return Err("unknown or duplicate limit".into());
    }
    let (_, rank) = f.geometry_diagnostics();
    let rays = f.c.obs.len();
    let mut factors = vec![];
    let mut ids = HashSet::new();
    for proposal in &proposals {
        let factor = attach(&mut f, proposal)?;
        if factor.id.trim().is_empty() || factor.source.trim().is_empty() || !ids.insert(factor.id) {
            return Err("supply unique ids and nonempty sources".into());
        }
        factors.push(factor);
    }
    let p = &mut f.prob;
    p.partition = Problem::make_partition(&f.c, p.xo, p.p, p.yaw_ref, &p.orphans, &p.loose);
    let (rows, labels, _) = p.linearize_sparse(&f.c, &f.p, true);
    let mut witnesses = vec![];
    let mut groups = vec![];
    for a in factors {
        let indices: Vec<_> = labels
            .iter()
            .enumerate()
            .filter(|(_, l)| l.class == a.class)
            .skip(a.ordinal)
            .take(a.count)
            .map(|(i, _)| i)
            .collect();
        if indices.len() != a.count {
            return Err("proposal row mapping failed".into());
        }
        // Innovation covariance R + J C J^T in units of declared observation sigma.
        let mut residual = [0.; 2];
        let mut cov = [[1., 0.], [0., 1.]];
        for (i, &ix) in indices.iter().enumerate() {
            let row = &rows[ix];
            residual[i] = row.res * a.scale;
            let mut g = vec![0.; f.p.len()];
            for &(k, x) in &row.entries {
                g[k] += x * a.scale
            }
            let cg = f.cov_mul(&g).ok_or("missing reference covariance")?;
            let nominal: Vec<f64> = cg.iter().map(|v| f.vf * v).collect();
            let added = f.systematic.mul_vec(&g, &nominal);
            for (j, &jx) in indices.iter().enumerate() {
                cov[i][j] += f.vf * rows[jx].entries.iter().map(|&(k, x)| x * a.scale * cg[k]).sum::<f64>();
                cov[i][j] += rows[jx].entries.iter().map(|&(k, x)| x * a.scale * added[k]).sum::<f64>();
            }
        }
        let [x, y] = residual;
        let [[u, b], [_, v]] = cov;
        let z2 = (v * x * x - 2. * b * x * y + u * y * y) / (u * v - b * b);
        if !z2.is_finite() || z2 < 0. || u * v <= b * b {
            return Ok(unavailable("invalid innovation covariance"));
        }
        let reject = z2 > 16.;
        witnesses.push(json!({"id":a.id,"source":a.source,"residualSigma":&residual[..a.count],"innovationCovariance":cov[..a.count].iter().map(|r|&r[..a.count]).collect::<Vec<_>>(),"mahalanobis":z2.sqrt(),"status":if reject{"rejected"}else{"compatible"}}));
        groups.push((indices, a.scale, reject));
    }
    let mut joint = f.p.clone();
    if !groups.is_empty() {
        // Geman-McClure continuation. Hard holdout vetoes stay zero at every scale.
        for cutoff in [32., 16., 8., 4.] {
            for _ in 0..3 {
                let (current, _, _) = f.prob.linearize_sparse(&f.c, &joint, false);
                f.prob.weights = vec![1.; rows.len()];
                for (indices, s, reject) in &groups {
                    let r2 = indices.iter().map(|&i| (current[i].res * s).powi(2)).sum::<f64>();
                    let w = if *reject { 0. } else { s / (1. + r2 / (cutoff * cutoff)) };
                    for &i in indices {
                        f.prob.weights[i] = w
                    }
                }
                let (q, cost) = solve::lm_sparse(&f.c, &f.prob, &joint, 30);
                if !cost.is_finite() {
                    return Ok(unavailable("nonfinite proposal fit"));
                }
                joint = q;
            }
        }
        for (w, (indices, s, _)) in witnesses.iter_mut().zip(&groups) {
            w["weight"] = json!((f.prob.weights[indices[0]] / s).powi(2));
        }
    }
    for (m, item) in scene.measures.iter().zip(&mut measurements) {
        let (fun, _, _) = f.measure_fn(m)?;
        item["jointEstimate"] = json!(fun(&joint));
    }
    Ok(
        json!({"status":"conditional","reference":{"rays":rays,"chi2":f.chi2,"dof":f.dof,"rank":rank},"measurements":measurements,"skipped":skipped,"witnesses":witnesses,"threshold":4,"assumptions":"Independent reference observations, specified camera model and local linear covariance. Decisions exclude proposals. No field certification."}),
    )
}
