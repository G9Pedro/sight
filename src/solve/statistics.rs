//! Post-fit residual statistics: redundancy per row, variance components per
//! source class, and a family-wise outlier test on standardized pick residuals.
use super::leverage::Leverage;
use super::tails::{pick_gate, scalar_gate, FAMILY_ALPHA};
use super::{r3, Fit};
use crate::geom::dist2;
use crate::json::{json, Value};
use crate::linalg::{SchurCov, SparseRow};
use crate::problem::{Class, Label};
use crate::scheduler::striped_map;
use std::collections::BTreeMap;

/// Directions checked less than this by the rest of the data are not standardized.
const MIN_REDUNDANCY: f64 = 0.1;
/// Smallest standardized pick residual worth a warning, however few picks there are.
const PICK_FLOOR: f64 = 3.5;
/// Smallest pixel miss worth a warning.
const PICK_FLOOR_PX: f64 = 3.0;
/// A class needs this much redundancy before its own component is trusted for screening.
const MIN_CLASS_REDUNDANCY: f64 = 10.0;

/// Förstner's estimate for one source class: Σ r² / Σ redundancy.
#[derive(Clone, Debug)]
pub struct VarianceComponent {
    pub class: Class,
    pub rows: usize,
    pub chi2: f64,
    pub redundancy: f64,
}

impl VarianceComponent {
    pub fn factor(&self) -> f64 {
        if self.redundancy >= MIN_REDUNDANCY {
            self.chi2 / self.redundancy
        } else {
            f64::NAN
        }
    }
}

/// A pick whose standardized residual exceeds the family-wise gate.
#[derive(Clone, Debug)]
pub struct PickOutlier {
    pub obs: usize,
    pub px: f64,
    pub statistic: f64,
    pub gate: f64,
}

#[derive(Clone, Debug, Default)]
pub struct ResidualStatistics {
    pub components: Vec<VarianceComponent>,
    pub outliers: Vec<PickOutlier>,
    /// Picks with at least one testable direction.
    pub tested: usize,
    /// Gate on a two-dimensional standardized pick residual.
    pub gate: f64,
    /// Variance factor the pick test divides by.
    pub scale: f64,
    /// Per pick, whether the rest of the data checks at least one direction.
    checked: Vec<bool>,
}

impl ResidualStatistics {
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn checked(&self, obs: usize) -> bool {
        self.checked.get(obs).copied().unwrap_or(false)
    }
}

/// Standardized pick residual before scaling.
#[derive(Clone, Copy, Default)]
struct PickTest {
    chi2: f64,
    dof: usize,
    /// Weighted contribution to the class sums.
    weighted: f64,
    redundancy: f64,
}

/// Covariance of the raw residual of a row fitted with information weight `a`.
/// Exact at a = 1 (I − H) and a = 0 (I + H).
fn raw_covariance(h: [f64; 3], a: f64) -> [f64; 3] {
    let k = 1.0 - 2.0 * a;
    [1.0 + k * h[0], k * h[1], 1.0 + k * h[2]]
}

/// Mahalanobis distance over the testable principal directions of a 2×2 covariance.
fn standardized(r: [f64; 2], q: [f64; 3]) -> (f64, usize) {
    let [xx, xy, yy] = q;
    let mean = 0.5 * (xx + yy);
    let radius = (0.5 * (xx - yy)).hypot(xy);
    let angle = 0.5 * (2.0 * xy).atan2(xx - yy);
    let (s, c) = angle.sin_cos();
    let along = c * r[0] + s * r[1];
    let across = -s * r[0] + c * r[1];
    let (mut chi2, mut dof) = (0.0, 0);
    for (value, var) in [(along, mean + radius), (across, mean - radius)] {
        if var >= MIN_REDUNDANCY {
            chi2 += value * value / var;
            dof += 1;
        }
    }
    (chi2, dof)
}

fn test_pick(lev: &mut Leverage, x: &SparseRow, y: &SparseRow) -> PickTest {
    let r = [x.res, y.res];
    if x.entries.is_empty() || !r.iter().all(|v| v.is_finite()) {
        // Behind the camera: the penalty is the evidence.
        return PickTest { chi2: r[0] * r[0] + r[1] * r[1], dof: 2, ..Default::default() };
    }
    let a = x.weight * x.weight;
    let h = lev.two(&x.entries, &y.entries);
    let (mut chi2, mut dof) = standardized(r, raw_covariance(h, a));
    if dof == 0 {
        // Nothing independent checks this pick; only a gross raw miss can show.
        let raw = r[0] * r[0] + r[1] * r[1];
        if raw > PICK_FLOOR * PICK_FLOOR {
            (chi2, dof) = (raw, 2);
        }
    }
    PickTest {
        chi2,
        dof,
        weighted: a * (r[0] * r[0] + r[1] * r[1]),
        redundancy: (2.0 - a * (h[0] + h[2])).clamp(0.0, 2.0),
    }
}

fn pick_tests(cov: &SchurCov, rows: &[SparseRow], picks: usize) -> Vec<PickTest> {
    const CHUNK: usize = 256;
    let chunks = striped_map(picks.div_ceil(CHUNK), 1, |chunk| {
        let mut lev = Leverage::new(cov);
        (chunk * CHUNK..picks.min((chunk + 1) * CHUNK))
            .map(|i| test_pick(&mut lev, &rows[2 * i], &rows[2 * i + 1]))
            .collect::<Vec<_>>()
    });
    chunks.into_iter().flatten().collect()
}

/// Rows the solver invents carry no evidence about the stated noise.
fn is_evidence(label: &Label) -> bool {
    !matches!(label.class, Class::Gauge | Class::Depth) && !label.item.starts_with("range guess ")
}

fn components(
    cov: &SchurCov,
    rows: &[SparseRow],
    labels: &[Label],
    tests: &[PickTest],
) -> Vec<VarianceComponent> {
    let mut by: BTreeMap<Class, VarianceComponent> = BTreeMap::new();
    let mut add = |class: Class, n: usize, chi2: f64, redundancy: f64| {
        let e = by.entry(class).or_insert(VarianceComponent { class, rows: 0, chi2: 0.0, redundancy: 0.0 });
        e.rows += n;
        e.chi2 += chi2;
        e.redundancy += redundancy;
    };
    for t in tests {
        add(Class::Click, 2, t.weighted, t.redundancy);
    }
    let first = 2 * tests.len();
    let rest: Vec<(f64, f64)> = {
        const CHUNK: usize = 128;
        let n = rows.len() - first;
        striped_map(n.div_ceil(CHUNK), 1, |chunk| {
            let mut lev = Leverage::new(cov);
            (first + chunk * CHUNK..rows.len().min(first + (chunk + 1) * CHUNK))
                .map(|i| {
                    let row = &rows[i];
                    if !is_evidence(&labels[i]) || row.entries.is_empty() {
                        return (0.0, 0.0);
                    }
                    let a = row.weight * row.weight;
                    (a * row.res * row.res, (1.0 - a * lev.one(&row.entries)).clamp(0.0, 1.0))
                })
                .collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect()
    };
    for (i, (chi2, red)) in (first..).zip(rest) {
        if is_evidence(&labels[i]) {
            add(labels[i].class, 1, chi2, red);
        }
    }
    by.into_values().collect()
}

/// Variance factor for screening picks. Each candidate is judged against the
/// others, so one blunder cannot inflate the scale that hides it.
struct Screening {
    chi2: f64,
    redundancy: f64,
    fallback: f64,
}

impl Screening {
    fn new(tests: &[PickTest], fallback: f64) -> Self {
        let (chi2, redundancy) =
            tests.iter().fold((0.0, 0.0), |(c, r), t| (c + t.weighted, r + t.redundancy));
        Self { chi2, redundancy, fallback }
    }

    fn overall(&self) -> f64 {
        if self.redundancy >= MIN_CLASS_REDUNDANCY {
            (self.chi2 / self.redundancy).max(1.0)
        } else {
            self.fallback.max(1.0)
        }
    }

    fn without(&self, t: &PickTest) -> f64 {
        if self.redundancy >= MIN_CLASS_REDUNDANCY {
            ((self.chi2 - t.weighted).max(0.0) / (self.redundancy - t.redundancy).max(1.0)).max(1.0)
        } else {
            self.fallback.max(1.0)
        }
    }
}

/// Run the family-wise pick test over fitted rows. `miss_px` gives the pixel
/// miss of a pick and is only asked for picks that pass the statistical gate.
pub fn analyze(
    cov: &SchurCov,
    rows: &[SparseRow],
    labels: &[Label],
    picks: usize,
    fallback: f64,
    miss_px: &dyn Fn(usize) -> f64,
) -> ResidualStatistics {
    let tests = pick_tests(cov, rows, picks);
    let components = components(cov, rows, labels, &tests);
    let screening = Screening::new(&tests, fallback);
    let tested = tests.iter().filter(|t| t.dof > 0).count();
    let gates = [f64::INFINITY, pick_gate(tested, 1, PICK_FLOOR), pick_gate(tested, 2, PICK_FLOOR)];
    let mut outliers = vec![];
    for (obs, t) in tests.iter().enumerate() {
        if t.dof == 0 {
            continue;
        }
        let gate = gates[t.dof];
        let statistic = (t.chi2 / screening.without(t)).sqrt();
        if statistic > gate || statistic.is_nan() {
            let px = miss_px(obs);
            if px > PICK_FLOOR_PX || px.is_nan() {
                outliers.push(PickOutlier { obs, px, statistic, gate });
            }
        }
    }
    let checked = tests.iter().map(|t| t.dof > 0).collect();
    ResidualStatistics { components, outliers, tested, gate: gates[2], scale: screening.overall(), checked }
}

impl ResidualStatistics {
    pub fn json(&self) -> Value {
        let components: Vec<Value> = self
            .components
            .iter()
            .map(|c| {
                json!({"class": c.class.name(), "rows": c.rows, "chi2": r3(c.chi2),
                    "redundancy": r3(c.redundancy), "varianceFactor": r3(c.factor())})
            })
            .collect();
        json!({"varianceComponents": components,
            "outlierTest": {"familyAlpha": FAMILY_ALPHA, "tested": self.tested, "gate": r3(self.gate),
                "scale": r3(self.scale), "flagged": self.outliers.len()}})
    }
}

impl Fit {
    /// Residual statistics of this fit. Without a covariance there is no
    /// redundancy, so picks fall back to their raw residuals.
    pub fn residual_statistics(&self) -> ResidualStatistics {
        let cams: Vec<_> = (0..self.c.nv()).map(|v| self.cam(v)).collect();
        let miss = |i: usize| {
            let o = &self.c.obs[i];
            dist2(&cams[o.v].project(&self.at(o.r)).0, &o.q)
        };
        let picks = self.c.obs.len();
        let rows = &self.rows[..self.data_rows];
        match &self.scov {
            Some(cov) => analyze(cov, rows, &self.labels[..self.data_rows], picks, self.vf, &miss),
            None => {
                let gate = pick_gate(picks, 2, PICK_FLOOR);
                let outliers = (0..picks)
                    .filter_map(|obs| {
                        let statistic = rows[2 * obs].res.hypot(rows[2 * obs + 1].res) / self.vf.sqrt();
                        let px = miss(obs);
                        (statistic > gate && px > PICK_FLOOR_PX).then_some(PickOutlier {
                            obs,
                            px,
                            statistic,
                            gate,
                        })
                    })
                    .collect();
                ResidualStatistics { outliers, tested: picks, gate, scale: self.vf, ..Default::default() }
            }
        }
    }

    /// Whether any raw data residual exceeds a family-wise gate of at least `floor`.
    pub(crate) fn has_gross_residual(&self, floor: f64) -> bool {
        let gate = scalar_gate(self.data_rows, floor);
        self.rows[..self.data_rows].iter().any(|r| !r.res.is_finite() || r.res.abs() > gate)
    }

    /// Gate on raw scale residuals, widened for scenes with many scale rows.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn scale_gate(&self) -> f64 {
        let n = self.labels.iter().filter(|l| matches!(l.class, Class::Scale | Class::Rect)).count();
        scalar_gate(n, 3.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_checked_directions_are_tested() {
        let (chi2, dof) = standardized([1.0, 5.0], [0.5, 0.0, 0.0]);
        assert_eq!(dof, 1);
        assert!((chi2 - 2.0).abs() < 1e-12);
        let (chi2, dof) = standardized([1.0, 1.0], [0.5, 0.0, 0.5]);
        assert_eq!(dof, 2);
        assert!((chi2 - 4.0).abs() < 1e-12);
        let (chi2, _) = standardized([1.0, 0.0], [0.6, 0.2, 0.6]);
        assert!((chi2 - 0.6 / 0.32).abs() < 1e-12);
    }

    #[test]
    fn rejected_rows_gain_prediction_variance() {
        assert_eq!(raw_covariance([0.25, 0.0, 0.5], 1.0), [0.75, 0.0, 0.5]);
        assert_eq!(raw_covariance([0.25, 0.0, 0.5], 0.0), [1.25, 0.0, 1.5]);
    }
}
