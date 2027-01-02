//! Place the solver's lens verdicts on the exported lenses.
use super::arc::parallax_deg;
use super::document::{Camera, Lens, Track};
use crate::auto_types::evidence::{CalibrationRecord, LensCalibration};

/// Terms of a lens that differ from a centred pinhole.
fn terms(l: &Lens) -> String {
    let off = |c: f64, size: u32| (c - 0.5 * (size as f64 - 1.0)).abs() > 0.5;
    let used = [
        ("f", true),
        ("cx", off(l.cx, l.width)),
        ("cy", off(l.cy, l.height)),
        ("k1", l.k1 != 0.0),
        ("k2", l.k2 != 0.0),
        ("p", l.p1 != 0.0 || l.p2 != 0.0),
    ];
    used.iter().filter(|(_, on)| *on).map(|(name, _)| *name).collect::<Vec<_>>().join("+")
}

/// At most one record per exported lens. `groups` pairs each lens with the
/// solver's lens group. The list is empty unless the solver gave verdicts,
/// so readers can fall back to other sources.
pub(super) fn records(
    verdicts: &[LensCalibration],
    groups: &[(Option<usize>, Lens)],
    cameras: &[Camera],
    tracks: &[Track],
) -> Vec<CalibrationRecord> {
    let mut parallax = None;
    groups
        .iter()
        .filter_map(|(group, lens)| {
            let verdict = verdicts.iter().find(|v| Some(v.lens) == *group)?;
            let mut record = verdict.renamed(lens.id.clone());
            if record.model.is_empty() {
                record.model = terms(lens);
            }
            if record.parallax_deg.is_none() {
                record.parallax_deg = *parallax.get_or_insert_with(|| parallax_deg(cameras, tracks));
            }
            Some(record)
        })
        .collect()
}
