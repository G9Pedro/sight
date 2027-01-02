//! Carry per-point evidence from the dense stage to the files beside the cloud.

use super::Stages;
use crate::auto_types::{AutoGeometry, DenseCloud};
use crate::dense::{clear_evidence, write_evidence, EvidenceCloud, PointEvidence, WrittenEvidence};
use crate::json::Value;
use std::path::Path;

#[derive(Default)]
pub(super) struct CloudEvidence {
    evidence: Vec<PointEvidence>,
    shared_sigma: Option<f64>,
    written: Option<WrittenEvidence>,
}

impl CloudEvidence {
    /// Keep the evidence and hand back the cloud.
    pub(super) fn take(&mut self, dense: EvidenceCloud) -> DenseCloud {
        self.evidence = dense.evidence;
        self.shared_sigma = dense.shared_sigma;
        dense.cloud
    }

    /// Write the sidecars once the cloud itself is on disk.
    pub(super) fn write(
        &mut self,
        st: &mut Stages,
        dir: &Path,
        cloud: &DenseCloud,
        geometry: Option<&AutoGeometry>,
    ) {
        let evidence = std::mem::take(&mut self.evidence);
        if geometry.is_none() {
            let r = clear_evidence(dir);
            st.soft("evidence", r);
            return;
        }
        let r = write_evidence(dir, &cloud.points, &evidence, self.shared_sigma);
        self.written = st.soft("evidence", r).flatten();
    }

    pub(super) fn describe(&self, result: &mut Value) {
        if let (Some(written), Some(geometry)) = (&self.written, result.get_mut("geometry")) {
            written.describe(geometry);
        }
    }
}
