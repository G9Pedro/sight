//! Information of a chosen set of rows, in units of tolerable error.

use crate::geom::{norm, V3};
use crate::linalg::direct::{spectrum, Factor, SparseCov, SparseSym, Spectrum};
use crate::linalg::SparseRow;
use crate::problem::CurveKind;
use crate::solve::Fit;

pub(super) type Gradient = Vec<(usize, f64)>;

/// Information added along every direction so that an undetermined one has
/// a finite variance, 10,000 times the tolerable variance. A gradient that
/// loads on such a direction by more than 1% then exceeds its tolerance.
const FLOOR: f64 = 1e-4;

/// Largest tolerable standard deviation of each parameter.
pub(super) struct Units {
    /// Diagonal of the scene's bounding box, in meters.
    pub extent: f64,
    pub scale: Vec<f64>,
}

impl Units {
    pub fn of(fit: &Fit) -> Units {
        let extent = extent(fit);
        let (c, prob) = (&fit.c, &fit.prob);
        let mut scale = vec![extent; prob.p];
        let mut angular = |k: usize| {
            if let Some(s) = scale.get_mut(k) {
                *s = 1.0;
            }
        };
        for v in 0..c.nv() {
            [0, 1, 2, 5, 6].into_iter().for_each(|k| angular(7 * v + k));
        }
        prob.kidx.iter().chain(&prob.azidx).flatten().for_each(|&k| angular(k));
        (prob.suno..prob.suno + 2 * c.sun_groups.len()).for_each(&mut angular);
        for b in 0..c.bays.len() {
            angular(prob.bayo + 6 * b + 3);
            angular(prob.bayo + 6 * b + 4);
        }
        c.curves
            .iter()
            .zip(&prob.curve_off)
            .filter(|(k, _)| k.plane.is_none())
            .for_each(|(_, &k)| angular(k));
        for (i, curve) in c.curves.iter().enumerate() {
            let profile = prob.curve_profile_off(c, i);
            match curve.kind {
                CurveKind::Parabola => {
                    scale[profile + 1] = 1.0;
                    scale[profile + 2] = 1.0 / extent;
                }
                CurveKind::Catenary => scale[profile + 2] = 1.0 / extent,
                CurveKind::Circle => {}
            }
        }
        Units { extent, scale }
    }
}

fn extent(fit: &Fit) -> f64 {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut include = |p: V3, dims: usize| {
        for k in 0..dims {
            if p[k].is_finite() {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    };
    // A point with no depth may sit anywhere along its ray.
    let mut placed = vec![true; fit.c.n()];
    fit.prob.orphans.iter().for_each(|&r| placed[r] = false);
    if !placed.contains(&true) {
        placed.fill(true);
    }
    (0..fit.c.n()).filter(|&r| placed[r]).for_each(|r| include(fit.at(r), 3));
    for &i in &fit.prob.cyl_xy_idx {
        include([fit.p[i], fit.p[i + 1], 0.0], 2);
    }
    let span: V3 = std::array::from_fn(|k| if hi[k] >= lo[k] { hi[k] - lo[k] } else { 0.0 });
    let radii = (fit.prob.ro..fit.prob.dto).chain(fit.prob.cyl_rad_idx.iter().copied());
    let widest = radii.map(|k| 2.0 * fit.p[k].abs()).filter(|d| d.is_finite()).fold(0.0, f64::max);
    let size = norm(&span).max(widest);
    if size > 1e-9 && size.is_finite() {
        size
    } else {
        1.0
    }
}

pub(super) fn row(entries: Gradient) -> SparseRow {
    SparseRow { res: 0.0, weight: 1.0, entries }
}

pub(super) fn sparse(g: &[f64]) -> Gradient {
    g.iter().copied().enumerate().filter(|e| e.1 != 0.0).collect()
}

/// Stiffest gauge row kept, in tolerable deviations. The solver's fixed
/// 1 mm gauge would otherwise swamp rounding on scenes many km across.
const STIFFEST_GAUGE: f64 = 1e4;

/// A gauge row no stiffer than needed to hold the frame. Other rows keep
/// their weight, since softening one would change the balance of evidence.
pub(super) fn gauge(r: &SparseRow, units: &Units) -> SparseRow {
    let size = r.entries.iter().map(|&(k, v)| (v * r.weight * units.scale[k]).powi(2)).sum::<f64>().sqrt();
    let weight = if size > STIFFEST_GAUGE { r.weight * STIFFEST_GAUGE / size } else { r.weight };
    SparseRow { res: 0.0, weight, entries: r.entries.clone() }
}

/// Normal matrix of `rows` in original units.
pub(super) fn information(rows: &[SparseRow], units: &Units) -> SparseSym {
    SparseSym::normal(units.scale.len(), rows).0
}

/// Directions of `a` whose standard deviation exceeds the tolerance.
pub(super) fn physical_rank(a: &SparseSym, units: &Units, modes: usize) -> Option<Spectrum> {
    spectrum(a, &units.scale, 1.0, modes)
}

/// Covariance under a set of rows. Undetermined directions get a variance
/// far beyond tolerance, however many there are.
pub(super) struct System<'a> {
    cov: SparseCov,
    scale: &'a [f64],
}

impl<'a> System<'a> {
    pub fn new(rows: &[SparseRow], units: &'a Units) -> Option<System<'a>> {
        Self::from_information(&information(rows, units), units)
    }

    pub fn from_information(a: &SparseSym, units: &'a Units) -> Option<System<'a>> {
        // Very stiff rows need a higher floor to factor. Past 0.01 a tenth
        // of a gradient on an undetermined direction would go unseen.
        [FLOOR, 10.0 * FLOOR, 100.0 * FLOOR].into_iter().find_map(|floor| {
            let f = Factor::new(&a.scaled(&units.scale, floor))?;
            Some(System { cov: SparseCov::from_factor(f), scale: &units.scale })
        })
    }

    fn scaled(&self, g: &[(usize, f64)]) -> Gradient {
        g.iter().map(|&(k, v)| (k, v * self.scale[k])).collect()
    }

    pub fn variance(&self, g: &[(usize, f64)]) -> f64 {
        self.cov.quad_sparse(&self.scaled(g))
    }

    /// [var a, cov a b, var b].
    pub fn pair(&self, a: &[(usize, f64)], b: &[(usize, f64)]) -> [f64; 3] {
        self.cov.quad_pair(&self.scaled(a), &self.scaled(b))
    }

    /// Σ g in original units.
    pub fn apply(&self, g: &[(usize, f64)]) -> Vec<f64> {
        let mut dense = vec![0.0; self.scale.len()];
        for &(k, v) in g {
            dense[k] += v * self.scale[k];
        }
        self.cov.mul_vec(&dense).iter().zip(self.scale).map(|(u, s)| u * s).collect()
    }
}
