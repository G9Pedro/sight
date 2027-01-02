//! Turns a pre-aligned solve and its control into a factor graph.
use super::super::evidence::Item;
use super::super::factor::{horizon_miss, on_vertical, Factor as Control, Seen as Seen3};
use super::super::math::*;
use super::super::observe::Sighting;
use super::super::{ControlItem, Lens};
use super::input::{JointOptions, TiedModel, Verdict};
use crate::geom::{add, cross, dot, mul3, mv3, sub, tr3, V3};
use crate::graph::{self, Class, Factor, Graph, LensGroup, Loss, Measure, Measured, Node, Pose, Seen, State};
use std::collections::HashMap;
use std::sync::Arc;

/// Track residuals beyond this many sigmas lose weight.
const TRACK_HUBER: f64 = 2.;
/// Fewest cameras that can say anything about a shared lens.
const MIN_LENS_CAMERAS: usize = 3;
/// Single-camera lenses this close in focal length are one lens that drifted.
const DRIFT: f64 = 0.05;

/// One control item inside the graph.
#[derive(Clone, Debug)]
pub(super) struct Entry {
    pub points: Vec<usize>,
    pub factors: Vec<usize>,
    /// Whether the points have depth of their own.
    pub located: bool,
    pub offsets: Vec<usize>,
}

pub(super) struct Built {
    pub graph: Graph,
    pub entries: Vec<Entry>,
    /// Index into `ties` of each leading point.
    pub ties: Vec<usize>,
    /// Group of each lens.
    pub group_of: Vec<usize>,
    pub shared: Vec<(String, usize)>,
}

fn inferred(l: &Lens) -> [bool; graph::LENS_TERMS] {
    let off = |c: f64, size: f64| (c - 0.5 * (size - 1.)).abs() > 0.5;
    let p = l.p != [0., 0.];
    [true, off(l.cx, l.width), off(l.cy, l.height), l.k[0] != 0., l.k[1] != 0., p, p]
}

/// Terms of a calibration model, which may carry notes such as `f(prior)` or `f+k1+per-frame`.
pub(super) fn calibrated(model: &str) -> Option<[bool; graph::LENS_TERMS]> {
    let parts: Vec<&str> = model
        .split('+')
        .map(|t| t.split('(').next().unwrap_or_default().trim())
        .filter(|&t| t != "per-frame")
        .collect();
    graph::parse_terms(&parts.join("+"))
}

fn terms(l: &Lens, v: Option<&Verdict>, cameras: usize, o: &JointOptions) -> [bool; graph::LENS_TERMS] {
    if let Some(t) = o.lens {
        return t;
    }
    if cameras < MIN_LENS_CAMERAS {
        return [false; graph::LENS_TERMS];
    }
    match v {
        Some(v) if v.verdict == "unobservable" => [false; graph::LENS_TERMS],
        Some(v) => calibrated(&v.model).unwrap_or_else(|| inferred(l)),
        None => inferred(l),
    }
}

/// Lenses that move together. Per-frame lenses of one drifting lens share their offsets.
fn lens_groups(m: &TiedModel) -> (Vec<usize>, Vec<usize>) {
    let mut users = vec![0; m.lenses.len()];
    m.lens_of.iter().for_each(|&l| users[l] += 1);
    let mut first: Vec<usize> = vec![];
    let mut group_of = vec![];
    let mut size = vec![];
    for (i, (_, l)) in m.lenses.iter().enumerate() {
        let kin = first.iter().position(|&j| {
            let o = &m.lenses[j].1;
            users[i] == 1
                && users[j] == 1
                && o.width == l.width
                && o.height == l.height
                && (l.fx / o.fx).ln().abs() < DRIFT
                && m.verdicts[i].as_ref().map(|v| &v.model) == m.verdicts[j].as_ref().map(|v| &v.model)
        });
        let g = kin.unwrap_or_else(|| {
            first.push(i);
            size.push(0);
            first.len() - 1
        });
        size[g] += users[i];
        group_of.push(g);
    }
    (group_of, size)
}

/// The solve alone, moved into the site frame.
pub(super) fn scene(m: &TiedModel, t: &Similarity, o: &JointOptions) -> Built {
    let mut s = State::default();
    let (group_of, size) = lens_groups(m);
    let mut priors = vec![];
    for (i, (id, l)) in m.lenses.iter().enumerate() {
        let g = group_of[i];
        if g == s.groups.len() {
            let v = m.verdicts[i].as_ref();
            let free = terms(l, v, size[g], o);
            s.groups.push(LensGroup::new(l, free));
            if let Some(sigma) = v.filter(|v| v.verdict == "prior").and_then(|v| v.focal_sigma) {
                if free[0] {
                    let name = format!("lens:{id}");
                    priors.push(
                        Factor::new(&name, "calibration", &name, vec![sigma], graph::lens_prior(g, 0))
                            .prior(),
                    );
                }
            }
        }
        s.add_lens(*l, g);
    }
    let back = tr3(&t.rot);
    s.cameras = m
        .cameras
        .views
        .iter()
        .zip(&m.lens_of)
        .map(|(v, &lens)| Pose {
            center: t.apply(&v.center),
            r_w2c: orthonormal(&mul3(&v.r_w2c, &back)),
            lens,
            fixed: false,
        })
        .collect();
    let mut g = Graph::new(s);
    let class = g.add_class(Class {
        estimated: true,
        ..Class::new("tracks", "\u{0}tracks", Loss::Huber(TRACK_HUBER))
    });
    let mut ties = vec![];
    for (i, tie) in m.ties.iter().enumerate() {
        let x = t.apply(&tie.at);
        let seen: Vec<Seen> = tie
            .seen
            .iter()
            .filter(|o| g.state.project(o.0, &x).is_some())
            .map(|&(c, px, sigma)| Seen { camera: c as u32, px, sigma_px: sigma.unwrap_or(1.) })
            .collect();
        if seen.len() >= 2 {
            let p = g.state.add_point(x);
            g.add_track(p, class, &seen);
            ties.push(i);
        }
    }
    priors.into_iter().for_each(|f| {
        g.add_factor(f);
    });
    Built { graph: g, entries: vec![], ties, group_of, shared: vec![] }
}

struct Adder<'a> {
    g: &'a mut Graph,
    t: Similarity,
    id: String,
    source: String,
    group: String,
    class: usize,
    e: Entry,
}

impl Adder<'_> {
    fn point(&mut self, x: V3, picks: &[Sighting]) -> usize {
        let p = self.g.state.add_point(x);
        let seen: Vec<Seen> =
            picks.iter().map(|s| Seen { camera: s.view as u32, px: s.px, sigma_px: s.pick_px }).collect();
        self.g.add_track(p, self.class, &seen);
        self.e.points.push(p);
        p
    }

    fn factor(&mut self, sigma: Vec<f64>, m: Arc<dyn Measure>) {
        let f = self.g.add_factor(Factor::new(&self.id, &self.source, &self.group, sigma, m));
        self.e.factors.push(f);
    }

    fn lean(&mut self, sigma: f64) -> usize {
        let v = self.g.state.add_var(&self.id, vec![0.], sigma);
        let f = Factor::new(&self.id, &self.source, &self.group, vec![sigma], graph::var_prior(v, vec![0.]));
        self.e.factors.push(self.g.add_factor(f));
        v
    }

    fn located(&mut self, item: &Item) -> Vec<usize> {
        let t = self.t;
        item.factor
            .located()
            .iter()
            .zip(&item.picks)
            .map(|(l, picks)| self.point(t.apply(&l.at), picks))
            .collect()
    }
}

fn own_rad(s: &Sighting) -> f64 {
    s.sigma_rad * s.pick_px / s.sigma_px
}

impl Built {
    pub fn add_control(
        &mut self,
        items: &[Item],
        sources: &HashMap<&str, &ControlItem>,
        t: &Similarity,
        o: &JointOptions,
    ) {
        for (name, [h, v]) in &o.shared {
            let var = self.graph.state.add_var(name, vec![0.; 3], h.max(*v));
            let id = format!("shared:{name}");
            let f = Factor::new(
                &id,
                name,
                &format!("\u{0}{id}"),
                vec![*h, *h, *v],
                graph::var_prior(var, vec![0.; 3]),
            );
            self.graph.add_factor(f.prior());
            self.shared.push((name.clone(), var));
        }
        for item in items {
            let cited = sources.get(item.id.as_str()).map_or(&[][..], |c| &c.sources[..]);
            let offsets: Vec<usize> =
                self.shared.iter().filter(|s| cited.contains(&s.0)).map(|s| s.1).collect();
            let source = if cited.is_empty() { "control".to_string() } else { cited.join("+") };
            let class = self.graph.add_class(Class::new(&source, &item.group, Loss::Squared));
            let mut a = Adder {
                g: &mut self.graph,
                t: *t,
                id: item.id.clone(),
                source,
                group: item.group.clone(),
                class,
                e: Entry { points: vec![], factors: vec![], located: true, offsets: vec![] },
            };
            add_item(&mut a, item, &offsets);
            let e = a.e;
            self.entries.push(e);
        }
    }

    pub fn enable(&mut self, k: usize, on: bool) {
        enable(&mut self.graph, &self.entries[k], on);
    }
}

pub(super) fn enable(g: &mut Graph, e: &Entry, on: bool) {
    for &f in &e.factors {
        g.factors[f].active = on;
    }
    // Picks of a located point stay as a tie; a point without depth of its own goes with its control.
    if !e.located {
        for c in
            g.tracks().iter().filter(|t| e.points.contains(&t.point)).map(|t| t.class).collect::<Vec<_>>()
        {
            g.classes[c].active = on;
        }
    }
}

fn add_item(a: &mut Adder, item: &Item, offsets: &[usize]) {
    match &item.factor {
        Control::Point { seen, at, cov, plan_only } => {
            let p = match seen {
                Seen3::At { .. } => a.located(item)[0],
                Seen3::Rays(rays) => {
                    a.e.located = false;
                    let x = if *plan_only { on_vertical(rays, &a.t, at).unwrap_or(*at) } else { *at };
                    a.point(x, rays)
                }
            };
            let sigma: Vec<f64> = (0..if *plan_only { 2 } else { 3 }).map(|k| cov[4 * k].sqrt()).collect();
            a.e.offsets = offsets.to_vec();
            a.factor(sigma.clone(), graph::position(p, *at, sigma.len(), offsets));
        }
        Control::Plane { origin, normal, sigma, .. } => {
            a.e.offsets = offsets.to_vec();
            for p in a.located(item) {
                a.factor(vec![*sigma], graph::on_plane(p, *origin, *normal, offsets));
            }
        }
        Control::Bar { length, sigma, .. } => {
            let p = a.located(item);
            a.factor(vec![*sigma], graph::distance(p[0], p[1], *length));
        }
        Control::Plumb { sigma, .. } => {
            let p = a.located(item);
            a.factor(vec![*sigma; 2], graph::plumb(p[0], p[1], UP));
        }
        Control::Edges { edges, sigma } => {
            let v = a.lean(*sigma);
            let first = edges[0].normal;
            for e in edges {
                let [lo, hi] = e.ends;
                let sign = if dot(&e.normal, &first) < 0. { -1. } else { 1. };
                let own = lo.pick_px.hypot(hi.pick_px) / (hi.px[0] - lo.px[0]).hypot(hi.px[1] - lo.px[1]);
                let m = Measured::shared(vec![Node::Camera(lo.view), Node::Var(v)], 1, move |s, r| {
                    let (Some(d0), Some(d1)) = (s.ray(lo.view, &lo.px), s.ray(hi.view, &hi.px)) else {
                        return false;
                    };
                    let Some(n) = direction(&cross(&d0, &d1)) else { return false };
                    r[0] = n[2].clamp(-1., 1.).asin() - sign * s.vars[v].value[0];
                    true
                });
                a.factor(vec![own], m);
            }
        }
        Control::Horizon { rays, level_z, sigma } => {
            let v = a.lean(*sigma);
            let level = *level_z;
            for &q in rays {
                let m = Measured::shared(vec![Node::Camera(q.view), Node::Var(v)], 1, move |s, r| {
                    let Some(dir) = s.ray(q.view, &q.px) else { return false };
                    let now = Sighting { origin: s.cameras[q.view].center, dir, ..q };
                    r[0] = horizon_miss(&now, level, &Similarity::IDENTITY) - s.vars[v].value[0];
                    true
                });
                a.factor(vec![own_rad(&q)], m);
            }
        }
    }
}

/// Least-squares similarity from `from` onto `to`.
pub(super) fn best_fit(from: &[V3], to: &[V3]) -> Option<Similarity> {
    let (ca, cb) = (mean(from), mean(to));
    let (mut m, mut saa) = ([0.; 9], 0.);
    for (a, b) in from.iter().zip(to) {
        let (a, b) = (sub(a, &ca), sub(b, &cb));
        saa += dot(&a, &a);
        for i in 0..9 {
            m[i] += a[i / 3] * b[i % 3];
        }
    }
    let rot = super::super::init::best_rotation(&m)?;
    let num: f64 = from.iter().zip(to).map(|(a, b)| dot(&mv3(&rot, &sub(a, &ca)), &sub(b, &cb))).sum();
    let scale = num / saa;
    (scale > 0. && scale.is_finite()).then(|| Similarity {
        scale,
        rot,
        offset: add(&cb, &mv3(&rot, &ca), -scale),
    })
}
