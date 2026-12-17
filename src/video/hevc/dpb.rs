//! Picture order counts and reference lists (H.265 §§8.3.1–8.3.4).
//! The demuxer already knows the output order. Retain just the references,
//! without a display queue or a synthetic replacement for missing pictures.
use super::{ensure, picture::FrameRef, slice::SliceHeader, Result};

#[derive(Clone)]
pub struct Reference {
    pub frame: FrameRef,
    pub poc: i32,
    pub long_term: bool,
}

#[derive(Default)]
pub(super) struct Buffer {
    prev_tid0: i32,
    pictures: Vec<Reference>,
}

#[derive(Default)]
pub(super) struct Set {
    before: Vec<Reference>,
    after: Vec<Reference>,
    long: Vec<Reference>,
}

impl Buffer {
    pub fn start(&mut self, sh: &SliceHeader, modulus: i32, reset: bool) -> Result<(i32, Set)> {
        let lsb = sh.poc_lsb as i32;
        let prev = self.prev_tid0.rem_euclid(modulus);
        let mut base = self.prev_tid0 - prev;
        if reset {
            self.pictures.clear();
            base = 0;
        } else if prev - lsb >= modulus / 2 {
            base = base.checked_add(modulus).ok_or("HEVC POC overflow")?;
        } else if lsb - prev > modulus / 2 {
            base = base.checked_sub(modulus).ok_or("HEVC POC underflow")?;
        }
        let poc = base + lsb;
        ensure!(poc.unsigned_abs() < 1 << 29, "POC outside implementation limits");
        let nal = sh.nal;
        if nal.temporal_id == 0 && !nal.is_rasl() && !nal.is_radl() && !nal.is_sub_layer_non_ref() {
            self.prev_tid0 = poc;
        }
        let mut set = Set::default();
        let old = std::mem::take(&mut self.pictures);
        let mut mark = |entry: Option<&Reference>, used: bool, long_term: bool, list: &mut Vec<Reference>| {
            if let Some(entry) = entry {
                let reference = Reference { long_term, ..entry.clone() };
                self.pictures.push(reference.clone());
                if used {
                    list.push(reference);
                }
            } else {
                ensure!(!used, "missing reference for POC {poc}");
            }
            Ok::<_, crate::Error>(())
        };
        for (&(offset, used), before) in
            sh.st_rps.s0.iter().map(|e| (e, true)).chain(sh.st_rps.s1.iter().map(|e| (e, false)))
        {
            let entry = old.iter().find(|r| !r.long_term && r.poc == poc + offset);
            mark(entry, used, false, if before { &mut set.before } else { &mut set.after })?;
        }
        for &(low, used, explicit, cycles) in &sh.lt {
            let entry = old.iter().find(|r| {
                if explicit {
                    i64::from(r.poc)
                        == i64::from(base) + i64::from(low) - i64::from(cycles) * i64::from(modulus)
                } else {
                    r.poc.rem_euclid(modulus) == low as i32
                }
            });
            mark(entry, used, true, &mut set.long)?;
        }
        Ok((poc, set))
    }

    pub fn store(&mut self, frame: FrameRef, limit: u32) -> Result<()> {
        ensure!(self.pictures.len() < limit as usize, "DPB capacity exceeded");
        self.pictures.push(Reference { poc: frame.poc, frame, long_term: false });
        Ok(())
    }
}

impl Set {
    pub fn lists(&self, sh: &SliceHeader) -> Result<[Vec<Reference>; 2]> {
        let mut out = [Vec::new(), Vec::new()];
        for (list, dst) in out.iter_mut().enumerate() {
            let (a, b) = if list == 0 { (&self.before, &self.after) } else { (&self.after, &self.before) };
            let entries: Vec<_> = a.iter().chain(b).chain(&self.long).collect();
            for i in 0..sh.num_ref_idx[list] as usize {
                ensure!(!entries.is_empty(), "empty reference list");
                let idx = sh.list_entry[list].as_ref().map_or(i % entries.len(), |m| m[i] as usize);
                dst.push((*entries.get(idx).ok_or("invalid HEVC reference list")?).clone());
            }
        }
        Ok(out)
    }
}
