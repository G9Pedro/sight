//! Weighted residuals and derivatives of sightings and factors.
use super::factor::{Node, Seen};
use super::layout::{nodes_of, Layout, NONE};
use super::lens::LENS_TERMS;
use super::state::{pose_jacobian, State};
use super::Graph;
use crate::geom::{dot, mv3, sub, tr3, V3};

/// One sighting, weighted by its sigma and loss.
pub(super) struct Projected {
    pub r: [f64; 2],
    /// d/d(point) in world axes.
    pub point: [V3; 2],
    pub pose: [[f64; 6]; 2],
    pub lens: [[f64; LENS_TERMS]; 2],
    pub cost: f64,
}

/// Squared miss in sigmas.
pub(super) fn miss(s: &State, x: &V3, o: &Seen, scale: f64) -> Option<f64> {
    let px = s.project(o.camera as usize, x)?;
    let k = 1. / (o.sigma_px * scale);
    let (a, b) = ((px[0] - o.px[0]) * k, (px[1] - o.px[1]) * k);
    Some(a * a + b * b)
}

/// With `exact`, the curvature follows the loss itself, which speeds up descent. Without it the
/// rows are those of weighted least squares.
pub(super) fn project(
    g: &Graph,
    l: &Layout,
    s: &State,
    class: usize,
    x: &V3,
    o: &Seen,
    exact: bool,
) -> Option<Projected> {
    let class = &g.classes[class];
    let cam = o.camera as usize;
    let pose = &s.cameras[cam];
    let lens = s.lens(pose.lens);
    let d = sub(x, &pose.center);
    let c = mv3(&pose.r_w2c, &d);
    let (px, j) = lens.project(&c)?;
    let k = 1. / (o.sigma_px * class.scale);
    let e = [(px[0] - o.px[0]) * k, (px[1] - o.px[1]) * k];
    let sq = e[0] * e[0] + e[1] * e[1];
    let rho = class.loss.weight(sq);
    let w = rho.sqrt();
    let k = k * w;
    let back = tr3(&pose.r_w2c);
    let jp = pose_jacobian(&pose.r_w2c, &d);
    let mut out = Projected {
        r: [e[0] * w, e[1] * w],
        point: [[0.; 3]; 2],
        pose: [[0.; 6]; 2],
        lens: [[0.; LENS_TERMS]; 2],
        cost: class.loss.cost(sq),
    };
    for i in 0..2 {
        let ji = j[i].map(|v| v * k);
        out.point[i] = mv3(&back, &ji);
        for m in 0..6 {
            out.pose[i][m] = dot(&ji, &[jp[0][m], jp[1][m], jp[2][m]]);
        }
    }
    let group = s.lenses[pose.lens].group;
    if !l.terms[group].is_empty() {
        let full = s.groups[group].jacobian(lens, &c, &px);
        for i in 0..2 {
            for (m, &t) in l.terms[group].iter().enumerate() {
                out.lens[i][m] = full[i][t] * k;
            }
        }
    }
    let bend = class.loss.curvature(sq);
    if exact && bend < 0. {
        // Triggs' correction: the curvature along the residual is lower than across it.
        let alpha = (-2. * sq * bend / rho).min(1. - 1e-8);
        let root = (1. - alpha).sqrt();
        let u = [out.r[0] / (w * sq.sqrt()), out.r[1] / (w * sq.sqrt())];
        let mix = |a: &mut f64, b: &mut f64| {
            let along = (1. - root) * (u[0] * *a + u[1] * *b);
            *a -= along * u[0];
            *b -= along * u[1];
        };
        out.r = out.r.map(|r| r / root);
        let [a, b] = &mut out.point;
        a.iter_mut().zip(b.iter_mut()).for_each(|(a, b)| mix(a, b));
        let [a, b] = &mut out.pose;
        a.iter_mut().zip(b.iter_mut()).for_each(|(a, b)| mix(a, b));
        let [a, b] = &mut out.lens;
        a.iter_mut().zip(b.iter_mut()).for_each(|(a, b)| mix(a, b));
    }
    Some(out)
}

/// Derivative of a factor's residuals with respect to one node, row-major [dim][width].
pub(super) struct Part {
    pub node: Node,
    pub block: usize,
    pub width: usize,
    pub j: Vec<f64>,
}

impl Part {
    pub fn row(&self, i: usize) -> &[f64] {
        &self.j[i * self.width..(i + 1) * self.width]
    }
}

pub(super) struct Linear {
    pub r: Vec<f64>,
    pub parts: Vec<Part>,
    pub cost: f64,
}

/// Evaluates `f` after moving coordinate `k` of `node` by `h`, then restores `s`.
fn nudged<T>(l: &Layout, s: &mut State, node: Node, k: usize, h: f64, f: impl Fn(&State) -> T) -> T {
    match node {
        Node::Camera(c) => {
            let keep = s.cameras[c];
            let mut d = [0.; 6];
            d[k] = h;
            s.move_camera(c, &d);
            let out = f(s);
            s.cameras[c] = keep;
            out
        }
        Node::Lens(g) => {
            let t = l.terms[g][k];
            let keep = s.groups[g].offset[t];
            s.groups[g].offset[t] = keep + h;
            s.refresh_group(g);
            let out = f(s);
            s.groups[g].offset[t] = keep;
            s.refresh_group(g);
            out
        }
        Node::Point(p) => {
            let keep = s.points[p][k];
            s.points[p][k] = keep + h;
            let out = f(s);
            s.points[p][k] = keep;
            out
        }
        Node::Var(v) => {
            let keep = s.vars[v].value[k];
            s.vars[v].value[k] = keep + h;
            let out = f(s);
            s.vars[v].value[k] = keep;
            out
        }
    }
}

fn step(l: &Layout, s: &State, node: Node, k: usize) -> f64 {
    match node {
        Node::Camera(_) if k < 3 => 1e-6,
        Node::Camera(_) | Node::Point(_) => 1e-6 * l.depth,
        Node::Lens(_) => 1e-6,
        Node::Var(v) => 1e-5 * s.vars[v].scale,
    }
}

/// Central differences of `f` over the free coordinates of `nodes`.
pub(super) fn differentiate(
    l: &Layout,
    s: &mut State,
    nodes: &[Node],
    dim: usize,
    f: &dyn Fn(&State) -> Option<Vec<f64>>,
) -> Option<Vec<Part>> {
    let mut parts = vec![];
    for &node in nodes {
        let block = l.block(node);
        let width = match node {
            _ if block != NONE => l.blocks[block].len,
            Node::Point(p) if l.landmark_of[p] != NONE => 3,
            _ => continue,
        };
        let mut j = vec![0.; dim * width];
        for k in 0..width {
            let h = step(l, s, node, k);
            let up = nudged(l, s, node, k, h, f)?;
            let down = nudged(l, s, node, k, -h, f)?;
            for i in 0..dim {
                j[i * width + k] = (up[i] - down[i]) / (2. * h);
            }
        }
        parts.push(Part { node, block, width, j });
    }
    Some(parts)
}

pub(super) fn linearize(g: &Graph, l: &Layout, s: &mut State, f: usize) -> Option<Linear> {
    let factor = &g.factors[f];
    let mut r = factor.whitened(s)?;
    let sq: f64 = r.iter().map(|v| v * v).sum();
    let w = factor.loss.weight(sq).sqrt();
    let mut parts = differentiate(l, s, &nodes_of(g, f), r.len(), &|s| factor.whitened(s))?;
    r.iter_mut().for_each(|v| *v *= w);
    parts.iter_mut().flat_map(|p| &mut p.j).for_each(|v| *v *= w);
    Some(Linear { r, parts, cost: factor.loss.cost(sq) })
}
