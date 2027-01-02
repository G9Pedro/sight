//! One self-calibrated lens per take. A supplied calibration stays shared.

use super::Recon;
use crate::auto_types::IngestedPacket;

/// The take that separates lenses, when lenses are self-calibrated.
pub(super) fn lens_take(packet: &IngestedPacket, i: usize) -> Option<&str> {
    if packet.intrinsics.is_some() {
        return None;
    }
    packet.frames[i].take.as_deref()
}

impl Recon {
    fn lens_use(&self) -> Vec<usize> {
        let mut used = vec![0; self.lenses.len()];
        for &v in &self.order {
            used[self.views[v].lens] += 1;
        }
        used
    }

    /// Take over the lenses that `other` determined and this reconstruction has not used.
    pub(super) fn adopt_lenses(&mut self, other: &Recon) {
        if self.lens_known || self.lenses.len() != other.lenses.len() {
            return;
        }
        let (mine, theirs) = (self.lens_use(), other.lens_use());
        let mut changed = false;
        for g in 0..mine.len() {
            if mine[g] == 0 && theirs[g] > 0 {
                self.lenses[g] = other.lenses[g];
                self.lens_aspects[g] = other.lens_aspects[g];
                changed = true;
            }
        }
        if changed {
            self.update_norm();
        }
    }

    /// Whether most of the `open` views use a lens this reconstruction has not determined.
    pub(super) fn lacks_lens_for(&self, open: &[bool]) -> bool {
        let used = self.lens_use();
        let views = || self.views.iter().zip(open).filter(|(_, &o)| o).map(|(v, _)| v.lens);
        views().filter(|&g| used[g] == 0).count() * 2 > views().count()
    }

    pub(super) fn lens_summary(&self) -> Option<String> {
        let used = self.lens_use();
        if self.lens_known || used.iter().filter(|&&u| u > 0).count() < 2 {
            return None;
        }
        let parts: Vec<String> = used
            .iter()
            .zip(&self.lenses)
            .filter(|(&u, _)| u > 0)
            .map(|(u, l)| format!("{:.1} px k1 {:.4} ({u} views)", l[0], l[3]))
            .collect();
        Some(format!("sfm lenses: {}", parts.join(", ")))
    }
}
