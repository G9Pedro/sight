//! Map optimizer increments to `[rotation vector, center]` and move them into
//! a free-network datum by an S-transformation.
use super::pose_covariance::System;
use crate::auto_types::camera_center_from_w2c;
use crate::ba::{damped_inv_sym3, BaCamera};
use crate::geom::{add, cross, dot, mv3, norm, sub, tr3, M3, V3};
use crate::linalg::solve_small;

const MODES: usize = 7;
const AXES: [V3; 3] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
/// Points farther than this many median radii do not define the datum.
const DATUM_REACH: f64 = 3.0;
const MEDIAN_STEPS: usize = 30;

/// Linear map between `[w, dt]` of the optimizer and `[δ, dc]` in world axes.
pub(super) struct PoseMap {
    r: M3,
    t: V3,
}

impl PoseMap {
    pub fn of(c: &BaCamera) -> Self {
        Self { r: c.r, t: c.t }
    }

    /// `R' = exp(w) R` gives `δ = -Rᵀ w`; `c = -Rᵀ t` gives `dc = -Rᵀ (t × w + dt)`.
    fn forward(&self, x: [f64; 6]) -> [f64; 6] {
        let (w, dt) = ([x[0], x[1], x[2]], [x[3], x[4], x[5]]);
        let rt = tr3(&self.r);
        let d = mv3(&rt, &w).map(|v| -v);
        let dc = mv3(&rt, &add(&cross(&self.t, &w), &dt, 1.0)).map(|v| -v);
        [d[0], d[1], d[2], dc[0], dc[1], dc[2]]
    }

    fn rows_dense(&self) -> [[f64; 6]; 6] {
        let mut out = [[0.0; 6]; 6];
        for k in 0..6 {
            let mut e = [0.0; 6];
            e[k] = 1.0;
            for (row, v) in out.iter_mut().zip(self.forward(e)) {
                row[k] = v;
            }
        }
        out
    }

    pub fn rows(&self, cols: &[usize; 6], n: usize) -> [Vec<f64>; 6] {
        self.rows_dense().map(|row| {
            let mut out = vec![0.0; n];
            for (&g, v) in cols.iter().zip(row) {
                if g != usize::MAX {
                    out[g] = v;
                }
            }
            out
        })
    }
}

/// Displacement of a point at `r` from the datum origin under each similarity mode.
fn modes(r: &V3) -> [V3; MODES] {
    [AXES[0], AXES[1], AXES[2], cross(&AXES[0], r), cross(&AXES[1], r), cross(&AXES[2], r), *r]
}

pub(super) struct Datum {
    /// `(A G)⁻¹ A`: the similarity content of a reduced increment.
    fit: Vec<Vec<f64>>,
    /// Similarity modes of each camera in `[δ, dc]`.
    cameras: Vec<[[f64; 6]; MODES]>,
}

impl Datum {
    pub fn apply(&self, cam: usize, rows: &mut [Vec<f64>; 6]) {
        for (fit, mode) in self.fit.iter().zip(&self.cameras[cam]) {
            for (row, &g) in rows.iter_mut().zip(mode) {
                if g != 0.0 {
                    for (v, f) in row.iter_mut().zip(fit) {
                        *v -= g * f;
                    }
                }
            }
        }
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mid = v.len() / 2;
    *v.select_nth_unstable_by(mid, f64::total_cmp).1
}

/// Geometric median by Weiszfeld steps, which does not depend on the world axes.
fn middle(points: &[V3]) -> V3 {
    let mut m = points.iter().fold([0.0; 3], |a, x| add(&a, x, 1.0 / points.len() as f64));
    for _ in 0..MEDIAN_STEPS {
        let (mut sum, mut total) = ([0.0; 3], 0.0);
        for x in points {
            let d = norm(&sub(x, &m));
            if d > 0.0 {
                sum = add(&sum, x, 1.0 / d);
                total += 1.0 / d;
            }
        }
        if total > 0.0 {
            m = sum.map(|v| v / total);
        }
    }
    m
}

/// Points that define the datum, their centroid and their RMS radius.
fn datum_points(sys: &System) -> Option<(Vec<usize>, V3, f64)> {
    let usable: Vec<usize> = (0..sys.p.points.len())
        .filter(|&i| sys.observations(i).len() >= 2 && damped_inv_sym3(&sys.lin.points[i].v, 0.0).is_some())
        .collect();
    let middle = middle(&usable.iter().map(|&i| sys.p.points[i]).collect::<Vec<_>>());
    let reach = DATUM_REACH * median(usable.iter().map(|&i| norm(&sub(&sys.p.points[i], &middle))).collect());
    let kept: Vec<usize> =
        usable.into_iter().filter(|&i| norm(&sub(&sys.p.points[i], &middle)) <= reach).collect();
    if kept.len() < 3 {
        return None;
    }
    let n = kept.len() as f64;
    let origin = kept.iter().fold([0.0; 3], |a, &i| add(&a, &sys.p.points[i], 1.0 / n));
    let radius =
        (kept.iter().map(|&i| norm(&sub(&sys.p.points[i], &origin)).powi(2)).sum::<f64>() / n).sqrt();
    (radius.is_finite() && radius > 0.0).then_some((kept, origin, radius))
}

pub(super) fn datum_rows(sys: &System) -> Option<Datum> {
    let (kept, origin, radius) = datum_points(sys)?;
    let local = |x: &V3| sub(x, &origin).map(|v| v / radius);
    let n = sys.lay.n_free;
    let mut a = vec![vec![0.0; n]; MODES];
    let mut gram = vec![vec![0.0; MODES]; MODES];
    for &i in &kept {
        let pt = &sys.lin.points[i];
        let inverse = damped_inv_sym3(&pt.v, 0.0)?;
        let g = modes(&local(&sys.p.points[i]));
        for m in 0..MODES {
            for k in 0..MODES {
                gram[m][k] += dot(&g[m], &g[k]);
            }
            // The point follows the reduced parameters by -V⁻¹ Wᵀ.
            let pull = inverse.apply(g[m]);
            for (col, w) in pt.couplings() {
                a[m][col] -= dot(&w, &pull);
            }
        }
    }
    let fit = (0..MODES)
        .map(|m| {
            let e: Vec<f64> = (0..MODES).map(|k| if k == m { 1.0 } else { 0.0 }).collect();
            let weights = solve_small(&gram, &e)?;
            let mut row = vec![0.0; n];
            for (line, w) in a.iter().zip(weights) {
                for (v, x) in row.iter_mut().zip(line) {
                    *v += w * x;
                }
            }
            Some(row)
        })
        .collect::<Option<Vec<_>>>()?;
    let cameras = sys
        .p
        .cameras
        .iter()
        .map(|c| {
            let g = modes(&local(&camera_center_from_w2c(&c.r, &c.t)));
            std::array::from_fn(|m| {
                // Fitted coefficients multiply `modes` in world units, so one
                // unit of a rotation mode turns by 1 / radius radians.
                let turn = if (3..6).contains(&m) { AXES[m - 3].map(|v| v / radius) } else { [0.0; 3] };
                [turn[0], turn[1], turn[2], g[m][0], g[m][1], g[m][2]]
            })
        })
        .collect();
    Some(Datum { fit, cameras })
}
