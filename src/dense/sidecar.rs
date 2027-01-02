//! Per-point sigma and support stored beside a dense cloud.
//!
//! Both files are headerless little-endian arrays holding one value per
//! vertex of the cloud, in the same order.

use crate::auto_types::{DenseCloud, DensePoint};
use crate::error::{Error, Result};
use crate::json::{json, Value};
use std::io::ErrorKind;
use std::path::Path;

/// Sidecar names used by `sight auto`, relative to its output directory.
pub const SIGMA_FILE: &str = "dense-sigma.f32";
pub const SUPPORT_FILE: &str = "dense-support.u16";

/// What supports one dense point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointEvidence {
    /// One standard deviation along the viewing ray, in the cloud's units.
    pub sigma: f32,
    /// Number of views whose depth maps agree on the point. Zero marks a
    /// point filled in from the visual hull.
    pub support: u16,
}

/// A dense cloud with one evidence record per point.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EvidenceCloud {
    pub cloud: DenseCloud,
    /// Parallel to `cloud.points`. Empty when no stereo point survived.
    pub evidence: Vec<PointEvidence>,
    /// Typical share of `sigma` that comes from camera pose error. It is
    /// common to points seen by the same views. `None` when the solve gave
    /// no pose uncertainty.
    pub shared_sigma: Option<f64>,
}

impl EvidenceCloud {
    /// `cloud` holds the stereo points followed by hull fill, or only the
    /// hull when too few stereo points survived.
    pub(super) fn with_hull_fill(
        cloud: DenseCloud,
        mut evidence: Vec<PointEvidence>,
        shared_sigma: Option<f64>,
        voxel: f64,
    ) -> Self {
        if cloud.kind != "dense MVS" || evidence.is_empty() || evidence.len() > cloud.points.len() {
            return Self { cloud, evidence: Vec::new(), shared_sigma: None };
        }
        let usable = |s: f32| s.is_finite() && s > 0.0;
        let fallback = if usable(voxel as f32) {
            voxel as f32
        } else {
            median(evidence.iter().map(|e| f64::from(e.sigma)).collect()) as f32
        };
        for p in &cloud.points[evidence.len()..] {
            let sigma = if usable(p.sigma_m) { p.sigma_m } else { fallback };
            evidence.push(PointEvidence { sigma, support: 0 });
        }
        Self { cloud, evidence, shared_sigma }
    }
}

/// Sidecars written for one cloud.
#[derive(Clone, Debug, PartialEq)]
pub struct WrittenEvidence {
    pub count: usize,
    pub median_sigma: f64,
    pub median_support: u16,
    pub shared_sigma: Option<f64>,
}

impl WrittenEvidence {
    /// Add the sidecar references to a `geometry` record of `result.json`.
    pub fn describe(&self, geometry: &mut Value) {
        geometry["count"] = json!(self.count);
        geometry["sigmaFile"] = json!(SIGMA_FILE);
        geometry["supportFile"] = json!(SUPPORT_FILE);
        let mut summary = json!({ "medianSigma": self.median_sigma, "medianSupport": self.median_support });
        if let Some(shared) = self.shared_sigma {
            summary["sharedSigma"] = json!(shared);
        }
        geometry["evidence"] = summary;
    }
}

/// Write the sidecars for `points` into `dir`. Points that `write_ply`
/// drops are dropped here too, so the arrays stay aligned with the PLY.
/// Returns `None` when there is no evidence, after clearing stale sidecars.
pub fn write_evidence(
    dir: &Path,
    points: &[DensePoint],
    evidence: &[PointEvidence],
    shared_sigma: Option<f64>,
) -> Result<Option<WrittenEvidence>> {
    clear_evidence(dir)?;
    if evidence.is_empty() {
        return Ok(None);
    }
    if evidence.len() != points.len() {
        return Err(Error::InvalidInput(format!(
            "{} evidence records for {} points",
            evidence.len(),
            points.len()
        )));
    }
    let kept: Vec<PointEvidence> = points
        .iter()
        .zip(evidence)
        .filter(|(p, _)| p.xyz.iter().all(|v| v.is_finite()))
        .map(|(_, e)| *e)
        .collect();
    if kept.is_empty() {
        return Ok(None);
    }
    check_sigmas(&kept)?;
    let sigma: Vec<u8> = kept.iter().flat_map(|e| e.sigma.to_le_bytes()).collect();
    let support: Vec<u8> = kept.iter().flat_map(|e| e.support.to_le_bytes()).collect();
    let written =
        write(&dir.join(SIGMA_FILE), &sigma).and_then(|()| write(&dir.join(SUPPORT_FILE), &support));
    if let Err(e) = written {
        let _ = clear_evidence(dir);
        return Err(e);
    }
    Ok(Some(WrittenEvidence {
        count: kept.len(),
        median_sigma: median(kept.iter().map(|e| f64::from(e.sigma)).collect()),
        median_support: median_support(&kept),
        shared_sigma: shared_sigma.filter(|s| s.is_finite() && *s > 0.0),
    }))
}

/// Remove sidecars left by an earlier run in `dir`.
pub fn clear_evidence(dir: &Path) -> Result<()> {
    for name in [SIGMA_FILE, SUPPORT_FILE] {
        let path = dir.join(name);
        match std::fs::remove_file(&path) {
            Err(e) if e.kind() != ErrorKind::NotFound => return Err(Error::io(path, e)),
            _ => {}
        }
    }
    Ok(())
}

/// Read sidecars for a cloud of `count` points.
pub fn read_evidence(sigma_file: &Path, support_file: &Path, count: usize) -> Result<Vec<PointEvidence>> {
    let sigma = read_exact(sigma_file, count, 4)?;
    let support = read_exact(support_file, count, 2)?;
    let evidence: Vec<PointEvidence> = sigma
        .chunks_exact(4)
        .zip(support.chunks_exact(2))
        .map(|(s, n)| PointEvidence {
            sigma: f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
            support: u16::from_le_bytes([n[0], n[1]]),
        })
        .collect();
    check_sigmas(&evidence)?;
    Ok(evidence)
}

fn check_sigmas(evidence: &[PointEvidence]) -> Result<()> {
    match evidence.iter().position(|e| !(e.sigma.is_finite() && e.sigma > 0.0)) {
        Some(i) => Err(Error::Format(format!(
            "point {i} has sigma {}, expected a positive number",
            evidence[i].sigma
        ))),
        None => Ok(()),
    }
}

fn write(path: &Path, bytes: &[u8]) -> Result<()> {
    std::fs::write(path, bytes).map_err(|e| Error::io(path, e))
}

fn read_exact(path: &Path, count: usize, width: usize) -> Result<Vec<u8>> {
    let expected = count
        .checked_mul(width)
        .ok_or_else(|| Error::InvalidInput(format!("{count} points overflow a sidecar")))?;
    let bytes = std::fs::read(path).map_err(|e| Error::io(path, e))?;
    if bytes.len() != expected {
        return Err(Error::Format(format!(
            "{}: {} bytes, expected {expected} for {count} points",
            path.display(),
            bytes.len()
        )));
    }
    Ok(bytes)
}

pub(super) fn median(mut values: Vec<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mid = values.len() / 2;
    *values.select_nth_unstable_by(mid, f64::total_cmp).1
}

fn median_support(evidence: &[PointEvidence]) -> u16 {
    let mut values: Vec<u16> = evidence.iter().map(|e| e.support).collect();
    let mid = values.len() / 2;
    *values.select_nth_unstable(mid).1
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("sight-sidecar-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn point(x: f32) -> DensePoint {
        DensePoint { xyz: [x, 0.0, 0.0], ..Default::default() }
    }

    fn record(sigma: f32, support: u16) -> PointEvidence {
        PointEvidence { sigma, support }
    }

    #[test]
    fn sidecars_follow_the_points_kept_in_the_ply() {
        let dir = scratch("roundtrip");
        let points = [point(0.0), point(f32::NAN), point(2.0), point(3.0)];
        let evidence = [record(0.5, 4), record(9.0, 9), record(0.25, 300), record(2.0, 0)];
        let written = write_evidence(&dir, &points, &evidence, Some(0.1)).unwrap().unwrap();
        assert_eq!(written.count, 3);
        assert_eq!(std::fs::read(dir.join(SIGMA_FILE)).unwrap()[..4], 0.5f32.to_le_bytes());
        assert_eq!(std::fs::read(dir.join(SUPPORT_FILE)).unwrap()[2..4], [44, 1]);
        let back = read_evidence(&dir.join(SIGMA_FILE), &dir.join(SUPPORT_FILE), 3).unwrap();
        assert_eq!(back, [evidence[0], evidence[2], evidence[3]]);

        let mut geometry = json!({ "path": "dense.ply", "kind": "dense MVS" });
        written.describe(&mut geometry);
        assert_eq!(geometry["count"].as_u64(), Some(3));
        assert_eq!(geometry["sigmaFile"], SIGMA_FILE);
        assert_eq!(geometry["supportFile"], SUPPORT_FILE);
        assert_eq!(geometry["evidence"]["medianSigma"].as_f64(), Some(0.5));
        assert_eq!(geometry["evidence"]["medianSupport"].as_u64(), Some(4));
        assert_eq!(geometry["evidence"]["sharedSigma"].as_f64(), Some(0.1));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn hull_fill_gets_zero_support() {
        let mut fill = point(1.0);
        fill.sigma_m = 0.5;
        let cloud = DenseCloud {
            points: vec![point(0.0), fill, point(2.0)],
            faces: Vec::new(),
            kind: "dense MVS".into(),
        };
        let filled = EvidenceCloud::with_hull_fill(cloud.clone(), vec![record(0.1, 6)], None, 0.25);
        assert_eq!(filled.evidence, [record(0.1, 6), record(0.5, 0), record(0.25, 0)]);
        let hull_only = DenseCloud { kind: "visual hull".into(), ..cloud };
        assert!(EvidenceCloud::with_hull_fill(hull_only, vec![record(0.1, 6)], Some(1.0), 0.25)
            .evidence
            .is_empty());
    }

    #[test]
    fn a_run_without_evidence_clears_stale_sidecars() {
        let dir = scratch("stale");
        write_evidence(&dir, &[point(0.0)], &[record(1.0, 3)], None).unwrap().unwrap();
        assert_eq!(write_evidence(&dir, &[point(0.0)], &[], None).unwrap(), None);
        assert!(!dir.join(SIGMA_FILE).exists() && !dir.join(SUPPORT_FILE).exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn mismatched_or_invalid_evidence_is_refused() {
        let dir = scratch("invalid");
        assert!(write_evidence(&dir, &[point(0.0), point(1.0)], &[record(1.0, 3)], None).is_err());
        assert!(write_evidence(&dir, &[point(0.0)], &[record(0.0, 3)], None).is_err());
        assert!(write_evidence(&dir, &[point(0.0)], &[record(f32::NAN, 3)], None).is_err());
        assert!(!dir.join(SIGMA_FILE).exists());
        write_evidence(&dir, &[point(0.0)], &[record(1.0, 3)], None).unwrap();
        assert!(read_evidence(&dir.join(SIGMA_FILE), &dir.join(SUPPORT_FILE), 2).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
