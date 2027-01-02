//! Influence of spatial clusters of tracks on the reduced parameters.
//! Neighbouring tracks share errors from unmodelled optics, rolling shutter
//! and stabilization, which an independent-noise covariance averages away.
use super::pose_covariance::System;
use crate::ba::damped_inv_sym3;
use crate::geom::{dot, V3};
use crate::scheduler::prelude::*;

const SPLITS: usize = 5;
/// Fewest tracks per cluster for its summed score to be meaningful.
const MIN_PER_CLUSTER: usize = 12;
const MIN_CLUSTERS: usize = 8;

/// Split tracks into balanced spatial groups by recursive median cuts.
fn clusters(points: &[V3], mut members: Vec<usize>) -> Vec<Vec<usize>> {
    let mut groups = Vec::new();
    let mut depth = SPLITS;
    while depth > 0 && members.len() >> depth < MIN_PER_CLUSTER {
        depth -= 1;
    }
    if 1 << depth < MIN_CLUSTERS {
        return groups;
    }
    split(points, &mut members, depth, &mut groups);
    groups
}

fn split(points: &[V3], members: &mut [usize], depth: usize, out: &mut Vec<Vec<usize>>) {
    if depth == 0 {
        out.push(members.to_vec());
        return;
    }
    let spread = |k: usize| {
        let n = members.len() as f64;
        let mean = members.iter().map(|&i| points[i][k]).sum::<f64>() / n;
        // Mean absolute deviation keeps single far points from choosing the axis.
        members.iter().map(|&i| (points[i][k] - mean).abs()).sum::<f64>() / n
    };
    let axis = (0..3).max_by(|&a, &b| spread(a).total_cmp(&spread(b))).unwrap_or(0);
    let mid = members.len() / 2;
    members.select_nth_unstable_by(mid, |&a, &b| points[a][axis].total_cmp(&points[b][axis]).then(a.cmp(&b)));
    let (left, right) = members.split_at_mut(mid);
    split(points, left, depth - 1, out);
    split(points, right, depth - 1, out);
}

/// Add one track's reduced score to `score`.
fn add_score(sys: &System, point: usize, score: &mut [f64]) {
    let pt = &sys.lin.points[point];
    let Some(inverse) = damped_inv_sym3(&pt.v, 0.0) else { return };
    for &o in sys.observations(point) {
        let Some(j) = sys.jacobian(o) else { continue };
        let w = j.weight * sys.weight(o);
        for (g, d) in sys.columns(sys.p.obs[o].cam, &j) {
            score[g] += w * (d[0] * j.residual[0] + d[1] * j.residual[1]);
        }
    }
    let pull = inverse.apply(pt.g);
    for (g, w) in pt.couplings() {
        score[g] -= dot(&w, &pull);
    }
}

/// Centered one-step parameter shifts caused by each cluster, scaled so that
/// the sum of their outer products is the cluster-robust covariance.
pub(super) fn cluster_influences(sys: &System) -> Vec<Vec<f64>> {
    let n = sys.lay.n_free;
    let members = (0..sys.p.points.len()).filter(|&i| !sys.observations(i).is_empty()).collect();
    let groups = clusters(&sys.p.points, members);
    let mut shifts: Vec<Vec<f64>> = groups
        .par_iter()
        .map(|group| {
            let mut score = vec![0.0; n];
            for &i in group {
                add_score(sys, i, &mut score);
            }
            sys.inverse.mul_vec(&score)
        })
        .collect();
    let k = shifts.len() as f64;
    let mut mean = vec![0.0; n];
    for s in &shifts {
        for (m, v) in mean.iter_mut().zip(s) {
            *m += v / k;
        }
    }
    let gain = (k / (k - 1.0).max(1.0) * sys.leverage).sqrt();
    for s in &mut shifts {
        for (v, m) in s.iter_mut().zip(&mean) {
            *v = gain * (*v - m);
        }
    }
    shifts
}
