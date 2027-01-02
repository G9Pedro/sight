//! Covariance of each solid's reported parameters.
use super::noise::{bin, sandwich, Noise};
use super::refit::Fit;
use super::shape::*;
use super::util::*;
use super::Context;

pub struct Params {
    pub names: Vec<&'static str>,
    pub values: Vec<f64>,
    pub cov: Vec<f64>,
    /// One-sigma error of each latent coordinate.
    pub latent_sigma: Vec<f64>,
    pub h: f64,
    pub v: f64,
    pub split: (f64, f64),
    pub rms: f64,
    pub points: usize,
}

impl Params {
    pub fn sigma(&self, i: usize) -> f64 {
        self.cov[i * self.names.len() + i].max(0.).sqrt()
    }
}

/// One-sigma error of a boundary that no fitted surface fixes.
fn derived(basis: Basis, f: &Fit, span: f64, ground: f64, cx: &Context) -> f64 {
    let edge = cx.cell.max(f.solid.s);
    match basis {
        Basis::Ground => ground.max(0.05 * cx.cell),
        Basis::Extent => edge,
        Basis::RoofEdge => edge.max(0.03 * span),
        // Wall ends fade where stereo loses the corner or smears past it.
        Basis::WallEnd | Basis::Arc | Basis::Surface => edge.max(0.05 * span),
    }
}

fn latent_cov(f: &Fit, noise: &Noise, ground: f64, cx: &Context) -> (Vec<f64>, f64, usize) {
    let n = f.latent.len();
    let k = f.columns.len();
    let mut c = vec![0.; n * n];
    let mut fitted = vec![false; n];
    let (mut rms_out, mut count) = (f.solid.s, f.solid.support.len());
    if k > 0 {
        let o = bin(&f.rows, k, if matches!(f.solid.body, Body::Box(_)) { 160 } else { 100 });
        (rms_out, count) = (o.rms, o.count);
        let model = noise.at_least(o.rms * o.rms);
        if let Some(s) = sandwich(&o, &model) {
            for (i, a) in f.columns.iter().enumerate() {
                fitted[*a] = true;
                for (j, b) in f.columns.iter().enumerate() {
                    c[a * n + b] = s[i * k + j];
                }
            }
        }
    }
    let height = f.solid.z1 - f.solid.z0;
    let mut set = |i: usize, basis: Basis, span: f64| {
        if !fitted[i] {
            c[i * n + i] = derived(basis, f, span, ground, cx).powi(2);
        }
    };
    set(n - 2, f.solid.top, height);
    set(n - 1, f.solid.base, height);
    match &f.solid.body {
        Body::Cylinder(cyl) => {
            (0..3).for_each(|i| set(i, Basis::Arc, cyl.circle.r));
            // Disagreement between height slices is evidence the pooled model missed.
            let want = cyl.slice_sigma.powi(2);
            if c[2 * n + 2] < want && c[2 * n + 2] > 0. {
                let g = want / c[2 * n + 2];
                for i in 0..n {
                    for j in 0..n {
                        if i < 3 || j < 3 {
                            c[i * n + j] *= if i < 3 && j < 3 { g } else { g.sqrt() };
                        }
                    }
                }
            }
        }
        Body::Box(b) | Body::Panel(b) => {
            let size = rect_size(&b.rect);
            for i in 0..4 {
                set(i + 1, b.sides[i], size[i / 2]);
            }
            if !fitted[0] {
                c[0] = (cx.cell / size[0].max(size[1]).max(cx.cell)).powi(2);
            }
        }
    }
    (c, rms_out, count)
}

/// Linear map from latent coordinates to reported parameters.
struct Map {
    n: usize,
    names: Vec<&'static str>,
    values: Vec<f64>,
    rows: Vec<f64>,
}

impl Map {
    fn push(&mut self, name: &'static str, value: f64, terms: &[(usize, f64)]) {
        let mut r = vec![0.; self.n];
        terms.iter().for_each(|(i, w)| r[*i] += w);
        self.names.push(name);
        self.values.push(value);
        self.rows.extend(r);
    }
    fn cov(&self, c: &[f64]) -> Vec<f64> {
        let (m, n) = (self.names.len(), self.n);
        let mut t = vec![0.; m * n];
        for i in 0..m {
            for a in 0..n {
                let w = self.rows[i * n + a];
                for b in 0..n {
                    t[i * n + b] += w * c[a * n + b];
                }
            }
        }
        let mut out = vec![0.; m * m];
        for i in 0..m {
            for j in 0..m {
                out[i * m + j] = (0..n).map(|b| t[i * n + b] * self.rows[j * n + b]).sum();
            }
        }
        out
    }
}

fn mapping(f: &Fit) -> Map {
    let l = &f.latent;
    let mut m = Map { n: l.len(), names: vec![], values: vec![], rows: vec![] };
    let n = l.len();
    let (top, base) = (n - 2, n - 1);
    let height = [(top, 1.), (base, -1.)];
    match &f.solid.body {
        Body::Cylinder(_) => {
            m.push("x", l[0], &[(0, 1.)]);
            m.push("y", l[1], &[(1, 1.)]);
            m.push("radius", l[2], &[(2, 1.)]);
            m.push("height", l[top] - l[base], &height);
            m.push("base", l[base], &[(base, 1.)]);
        }
        Body::Box(_) | Body::Panel(_) => {
            let panel = matches!(f.solid.body, Body::Panel(_));
            let mid = [0.5 * (l[1] + l[2]), 0.5 * (l[3] + l[4])];
            let off = from_frame(mid, l[0]);
            let (u, v) = (heading(l[0]), perp(heading(l[0])));
            let wy = if panel { [(3, 1.), (4, 0.)] } else { [(3, 0.5), (4, 0.5)] };
            for (k, name) in ["x", "y"].into_iter().enumerate() {
                let turn = if k == 0 { -off[1] } else { off[0] };
                m.push(
                    name,
                    f.pivot[k] + off[k],
                    &[(0, turn), (1, 0.5 * u[k]), (2, 0.5 * u[k]), (3, wy[0].1 * v[k]), (4, wy[1].1 * v[k])],
                );
            }
            m.push("width", l[2] - l[1], &[(1, -1.), (2, 1.)]);
            if !panel {
                m.push("length", l[4] - l[3], &[(3, -1.), (4, 1.)]);
            }
            m.push("height", l[top] - l[base], &height);
            m.push("yawRad", l[0], &[(0, 1.)]);
            m.push("base", l[base], &[(base, 1.)]);
        }
    }
    m
}

/// Largest horizontal and vertical one-sigma error among the parameters.
fn axes(names: &[&str], sigma: &[f64], reach: f64) -> (f64, f64) {
    let (mut h, mut v) = (0f64, 0f64);
    for (name, s) in names.iter().zip(sigma) {
        match *name {
            "height" | "base" => v = v.max(*s),
            "yawRad" => h = h.max(s * reach),
            _ => h = h.max(*s),
        }
    }
    (h, v)
}

pub fn params(f: &Fit, noise: &Noise, ground: f64, cx: &Context) -> Params {
    let (c, rms, points) = latent_cov(f, noise, ground, cx);
    let n = f.latent.len();
    let m = mapping(f);
    let floor = 1e-3 * cx.cell;
    let mut cov = m.cov(&c);
    let k = m.names.len();
    for i in 0..k {
        if m.names[i] != "yawRad" {
            cov[i * k + i] = cov[i * k + i].max(floor * floor);
        }
    }
    let sigma: Vec<f64> = (0..k).map(|i| cov[i * k + i].max(0.).sqrt()).collect();
    let reach = f.solid.reach();
    let (h, v) = axes(&m.names, &sigma, reach);
    let split: Vec<f64> = (0..k)
        .map(|i| (0..n).map(|a| (m.rows[i * n + a] * f.split[a]).powi(2)).sum::<f64>().sqrt())
        .collect();
    let (sh, sv) = axes(&m.names, &split, reach);
    Params {
        names: m.names,
        values: m.values,
        cov,
        latent_sigma: (0..n)
            .map(|i| c[i * n + i].max(0.).sqrt().max(if i == 0 && n == 7 { 0. } else { floor }))
            .collect(),
        h: h.max(floor),
        v: v.max(floor),
        split: (sh, sv),
        rms,
        points,
    }
}
