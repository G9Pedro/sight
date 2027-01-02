//! Reference measurements kept out of the fit to test accuracy claims.
//! Field names follow the `Check` and `Verdict` shapes of the geometry contract.

/// Held-out evidence for one scene. Nothing here enters the fit.
#[derive(Clone, Debug, Default)]
pub struct HoldoutSpec {
    /// Ancestors of the fit's evidence: captures, control sets, scale references.
    pub lineage: Vec<String>,
    pub checks: Vec<CheckSpec>,
}
crate::json::record!(exact HoldoutSpec {
    lineage: "lineage" field always,
    checks: "checks" field always,
});

/// One reference value for the quantity that `kind`, `a` and `b` name,
/// in the same terms as a measurement.
#[derive(Clone, Debug)]
pub struct CheckSpec {
    pub what: String,
    pub kind: String,
    pub a: String,
    pub b: Option<String>,
    pub expected_m: f64,
    pub reference_sigma_m: f64,
    pub lineage: Vec<String>,
    /// Correlated checks share a cluster and count once.
    pub cluster: String,
    pub tier: Tier,
    pub holdout_id: Option<String>,
    pub evidence: Vec<String>,
}
crate::json::record!(exact CheckSpec {
    what: "what" field always,
    kind: "kind" field always,
    a: "a" field always,
    b: "b" optional some,
    expected_m: "expectedM" field always,
    reference_sigma_m: "referenceSigmaM" field always,
    lineage: "lineage" field always,
    cluster: "cluster" field always,
    tier: "tier" field always,
    holdout_id: "holdoutId" optional some,
    evidence: "evidence" optional nonempty,
});

/// What kind of reference stands behind a check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    /// Commissioned survey.
    A,
    /// Standardized part or surveyed as-built.
    B,
    /// Public lidar, orthoimagery or records.
    C,
    /// A second capture.
    D,
}
crate::json::strings!(Tier { A: "A", B: "B", C: "C", D: "D" });

impl CheckSpec {
    pub fn measure(&self) -> super::MeasureSpec {
        super::MeasureSpec {
            name: Some(self.what.clone()),
            kind: self.kind.clone(),
            a: self.a.clone(),
            b: self.b.clone(),
            c: None,
            truth: None,
        }
    }
}
