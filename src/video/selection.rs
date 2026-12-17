use super::*;

/// Visible luma area, including predicted P-skip vectors. Intra blocks have
/// no vector. A vector points into its coded reference, which can vary from
/// one partition to the next. These are neither velocities nor camera poses.
#[derive(Default, Debug, Clone, Copy)]
pub struct PictureMotion {
    pub inter_pixels: u32,
    pub intra_pixels: u32,
    pub skip_pixels: u32,
    pub(super) displacement_sum: f64,
}
impl PictureMotion {
    /// Mean vector length in luma pixels, weighted by visible inter area.
    pub fn mean_pixels(self) -> Option<f64> {
        (self.inter_pixels > 0).then(|| self.displacement_sum / f64::from(self.inter_pixels))
    }
}
#[derive(Debug)]
pub struct MotionSelection {
    pub indices: Vec<usize>,
    pub p_frames: usize,
    pub b_frames: usize,
    pub fallback: Option<String>,
}

impl<T: Read + Seek> Movie<T> {
    /// Analyze a non-sync sample. None identifies a B picture.
    pub fn picture_motion(&mut self, index: usize) -> R<Option<PictureMotion>> {
        check(&self.video.codec == b"avc1", "motion requires fixed avc1 configuration")?;
        let s = self.video.samples.get(index).ok_or("video sample index")?.clone();
        check(!s.sync, "expected non-sync sample")?;
        let data = self.sample_data(&s)?;
        avc::probe(&self.video.config, &data)
    }
    /// Probe the first P picture in presentation order in each sync gap.
    /// Counts cover probes only. Any missing measurement invalidates the entire
    /// motion pass, preserving timestamp selection and reporting the reason.
    pub fn select_motion(&mut self, start: f64, end: f64, want: usize) -> R<MotionSelection> {
        let ids = self.select_samples(start, end, usize::MAX, false)?;
        let mut out = MotionSelection { indices: vec![], p_frames: 0, b_frames: 0, fallback: None };
        if ids.len() <= want {
            out.indices = self.select(start, end, want)?;
            return Ok(out);
        }
        if want <= 2 {
            out.indices = self.select(start, end, want)?;
            return Ok(out);
        }
        let mut lengths = Vec::with_capacity(ids.len() - 1);
        for pair in ids.windows(2) {
            let mut measured = None;
            for i in pair[0] + 1..pair[1] {
                match self.picture_motion(i) {
                    Ok(None) => out.b_frames += 1,
                    Ok(Some(m)) => {
                        out.p_frames += 1;
                        measured = m.mean_pixels();
                        break;
                    }
                    Err(e) => {
                        out.fallback = Some(format!("sample {i}: {e}"));
                        break;
                    }
                }
            }
            let Some(length) = measured else {
                out.fallback.get_or_insert_with(|| {
                    format!("no P vectors between sync samples {} and {}", pair[0], pair[1])
                });
                out.indices = self.select(start, end, want)?;
                return Ok(out);
            };
            lengths.push(length);
        }
        let sum = lengths.iter().sum::<f64>();
        let pts = |i: usize| self.video.samples[ids[i]].pts;
        let span = pts(ids.len() - 1) - pts(0);
        if sum == 0. || span == 0. {
            out.indices = self.select(start, end, want)?;
            return Ok(out);
        }
        // Equal shares for elapsed time and accumulated probe displacement.
        let mut path = vec![0.];
        let mut distance = 0.;
        for (i, length) in lengths.iter().enumerate() {
            distance += length;
            path.push(0.5 * ((pts(i + 1) - pts(0)) / span + distance / sum));
        }
        let mut lo = 0;
        for i in 0..want {
            let target = i as f64 / (want - 1) as f64;
            let hi = ids.len() - want + i;
            let j = (lo + path[lo..=hi].partition_point(|&x| x < target)).min(hi);
            let best = if i + 1 == want {
                hi
            } else if j > lo && target - path[j - 1] <= path[j] - target {
                j - 1
            } else {
                j
            };
            out.indices.push(ids[best]);
            lo = best + 1;
        }
        Ok(out)
    }
}
