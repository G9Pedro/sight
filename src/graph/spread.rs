//! How large the errors of tracks really are, alone and shared by neighbours.
use super::covariance::Covariance;
use super::factor::Node;
use super::gauge::inner;
use super::layout::{Layout, NONE};
use super::linearize::{miss, project};
use super::small::median;
use super::Graph;
use crate::geom::{add, dot, mv3, sub, V3};

/// Median of a chi-squared variable with two degrees of freedom.
const MEDIAN_CHI2_2: f64 = 2. * std::f64::consts::LN_2;
const SPLITS: usize = 5;
const MIN_PER_CLUSTER: usize = 12;
const MIN_CLUSTERS: usize = 8;

impl Graph {
    /// Rescales every estimated class so that its residuals match its sigmas. Returns the
    /// factor applied to each class.
    pub fn calibrate(&mut self) -> Vec<f64> {
        let mut applied = vec![1.; self.classes.len()];
        for (c, a) in applied.iter_mut().enumerate() {
            let class = &self.classes[c];
            if !class.estimated || !class.active {
                continue;
            }
            let mut squares = vec![];
            for t in self.tracks.iter().filter(|t| t.class == c) {
                let seen = self.seen(t);
                if seen.len() < 2 {
                    continue;
                }
                // Each point absorbs three of its residuals.
                let rows = 2. * seen.len() as f64;
                let keep = rows / (rows - 3.);
                let x = &self.state.points[t.point];
                squares
                    .extend(seen.iter().filter_map(|o| Some(miss(&self.state, x, o, class.scale)? * keep)));
            }
            let k = (median(squares) / MEDIAN_CHI2_2).sqrt();
            if k > 0. && k.is_finite() {
                self.classes[c].scale *= k;
                *a = k;
            }
        }
        applied
    }

    /// Mean distance in pixels between sightings and projections, per camera and overall.
    pub fn reprojection(&self, classes: &[usize]) -> (Vec<Option<f64>>, f64) {
        let mut per = vec![(0., 0usize); self.state.cameras.len()];
        for t in self.tracks.iter().filter(|t| classes.contains(&t.class)) {
            let x = &self.state.points[t.point];
            for o in self.seen(t) {
                if let Some(px) = self.state.project(o.camera as usize, x) {
                    let e = &mut per[o.camera as usize];
                    e.0 += (px[0] - o.px[0]).hypot(px[1] - o.px[1]);
                    e.1 += 1;
                }
            }
        }
        let (sum, n) = per.iter().fold((0., 0), |a, e| (a.0 + e.0, a.1 + e.1));
        let mean = |(s, n): (f64, usize)| (n > 0).then_some(s / n as f64);
        (per.into_iter().map(mean).collect(), mean((sum, n)).unwrap_or(0.))
    }

    /// How many times the variance of the solved poses exceeds what independent track noise
    /// predicts, judged from the disagreement between spatial clusters of tracks. At least 1.
    pub fn cluster_inflation(&self, cov: &Covariance) -> f64 {
        let l = cov.layout();
        let members: Vec<usize> = (0..l.landmarks.len())
            .filter(|&m| {
                let m = &l.landmarks[m];
                m.factors.is_empty() && m.tracks.iter().all(|&t| self.classes[self.tracks[t].class].estimated)
            })
            .collect();
        let groups = clusters(self, l, members);
        if groups.is_empty() {
            return 1.;
        }
        let shifts: Vec<Vec<f64>> = groups.iter().map(|g| cov.shift(&self.score(cov, g))).collect();
        let k = shifts.len() as f64;
        let gain = k / (k - 1.);
        let (mid, radius) = super::gauge::extent(&self.state);
        let radius = radius.max(1e-3 * l.depth);
        // Compare along the ways the scene bends: the motion of each stretch of cameras.
        let (mut seen, mut expected) = (0., 0.);
        for probe in probes(self, l, &mid, radius) {
            let nominal = cov.nominal(&probe);
            if nominal <= 0. {
                continue;
            }
            let along: Vec<f64> = shifts.iter().map(|s| inner(s, &probe)).collect();
            let mean = along.iter().sum::<f64>() / k;
            let spread: f64 = along.iter().map(|a| (a - mean).powi(2)).sum::<f64>() * gain;
            seen += spread / nominal;
            expected += 1.;
        }
        if expected > 0. {
            (seen / expected).max(1.)
        } else {
            1.
        }
    }

    /// Reduced score of some landmarks.
    fn score(&self, cov: &Covariance, members: &[usize]) -> Vec<f64> {
        let l = cov.layout();
        let s = &self.state;
        let mut score = vec![0.; l.n];
        let mut w: Vec<(usize, V3)> = vec![];
        for &m in members {
            let mark = &l.landmarks[m];
            let x = &s.points[mark.point];
            let mut g = [0.; 3];
            w.clear();
            for &t in &mark.tracks {
                let t = &self.tracks[t];
                for o in self.seen(t) {
                    let Some(p) = project(self, l, s, t.class, x, o, false) else { continue };
                    let blocks = l.sighting_blocks(self, o.camera as usize);
                    for i in 0..2 {
                        let jp = &p.point[i];
                        g = add(&g, jp, p.r[i]);
                        let rows: [&[f64]; 2] = [&p.pose[i], &p.lens[i]];
                        for (b, row) in blocks.into_iter().zip(rows) {
                            if b == NONE {
                                continue;
                            }
                            let b = l.blocks[b];
                            for (k, &j) in row.iter().take(b.len).enumerate() {
                                score[b.start + k] += j * p.r[i];
                                w.push((b.start + k, jp.map(|c| c * j)));
                            }
                        }
                    }
                }
            }
            let pull = mv3(cov.inverse(m), &g);
            for (c, w) in &w {
                score[*c] -= dot(w, &pull);
            }
        }
        score
    }
}

/// Directions that describe bending: the difference in position between stretches of the path.
fn probes(g: &Graph, l: &Layout, mid: &V3, radius: f64) -> Vec<Vec<f64>> {
    let cams: Vec<(usize, usize)> = l
        .blocks
        .iter()
        .filter_map(|b| if let Node::Camera(c) = b.node { Some((c, b.start)) } else { None })
        .collect();
    if cams.len() < 4 {
        return vec![];
    }
    let stretches = (cams.len() / 4).clamp(2, 6);
    let mut out = vec![];
    for i in 0..stretches {
        let part = &cams[i * cams.len() / stretches..(i + 1) * cams.len() / stretches];
        for axis in 0..3 {
            let mut v = vec![0.; l.n];
            for &(_, at) in &cams {
                v[at + 3 + axis] -= 1. / cams.len() as f64;
            }
            for &(_, at) in part {
                v[at + 3 + axis] += 1. / part.len() as f64;
            }
            out.push(v);
        }
    }
    // Growth of the path about its middle.
    let mut v = vec![0.; l.n];
    for &(c, at) in &cams {
        let arm = sub(&g.state.cameras[c].center, mid);
        for k in 0..3 {
            v[at + 3 + k] = arm[k] / radius;
        }
    }
    out.push(v);
    out
}

fn clusters(g: &Graph, l: &Layout, mut members: Vec<usize>) -> Vec<Vec<usize>> {
    let mut depth = SPLITS;
    while depth > 0 && members.len() >> depth < MIN_PER_CLUSTER {
        depth -= 1;
    }
    if 1 << depth < MIN_CLUSTERS {
        return vec![];
    }
    let at: Vec<V3> = l.landmarks.iter().map(|m| g.state.points[m.point]).collect();
    let mut out = vec![];
    split(&at, &mut members, depth, &mut out);
    out
}

fn split(at: &[V3], members: &mut [usize], depth: usize, out: &mut Vec<Vec<usize>>) {
    if depth == 0 {
        out.push(members.to_vec());
        return;
    }
    let n = members.len() as f64;
    let spread = |k: usize| {
        let mean = members.iter().map(|&i| at[i][k]).sum::<f64>() / n;
        members.iter().map(|&i| (at[i][k] - mean).abs()).sum::<f64>()
    };
    let axis = (0..3).max_by(|&a, &b| spread(a).total_cmp(&spread(b))).unwrap_or(0);
    let mid = members.len() / 2;
    members.select_nth_unstable_by(mid, |&a, &b| at[a][axis].total_cmp(&at[b][axis]).then(a.cmp(&b)));
    let (left, right) = members.split_at_mut(mid);
    split(at, left, depth - 1, out);
    split(at, right, depth - 1, out);
}
