//! Split footage into continuous shots and choose keyframes by overlap and parallax.
//!
//! Corners are tracked through the sampled frames. A break in tracking starts a new shot.
//! Inside a shot, a sparse solve of the tracks measures parallax, and keyframes are spaced
//! so that each step covers about one target parallax angle or one allowed loss of overlap.

mod cli;
mod flow;
mod geometry;
mod motion;
mod output;
mod request;
mod select;
mod solve;
mod source;
mod target;
mod tracks;

pub(super) use cli::{reject_flags, run_cli};
pub use flow::AnalysisFrame;
pub use motion::FocalSource;
pub use select::Reason;

use geometry::quantile;
use motion::{Motion, Region};
use select::{Candidates, Spacing};

/// One sampled frame offered for selection.
#[derive(Clone, Debug)]
pub struct Sample {
    /// Seconds on the source clock.
    pub at: f64,
    pub sharpness: f64,
    pub frame: AnalysisFrame,
}

/// A region to choose keyframes for, marked in the frame nearest `at`.
#[derive(Clone, Debug, PartialEq)]
pub struct Target {
    pub id: String,
    pub at: f64,
    /// `[x, y, w, h]` as shares of the frame width and height.
    pub rect: [f64; 4],
}

#[derive(Clone, Debug)]
pub struct Options {
    /// Parallax between neighbouring keyframes, degrees.
    pub parallax_deg: f64,
    /// Overlap kept between neighbouring keyframes.
    pub min_overlap: f64,
    /// Bounds on the keyframes of one moving shot.
    pub min_frames: usize,
    pub max_frames: usize,
    /// Known focal length as a multiple of the frame width.
    pub focal: Option<f64>,
    /// Empty selects for the whole frame.
    pub targets: Vec<Target>,
    /// Regions to ignore, `[x, y, w, h]` as shares of the frame.
    pub masks: Vec<[f64; 4]>,
    /// Times that must become keyframes.
    pub keep: Vec<f64>,
    /// Choose only the kept times and measure the steps between them.
    pub only_keep: bool,
    /// Times held out for review and never chosen.
    pub review: Vec<f64>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            parallax_deg: 2.0,
            min_overlap: 0.8,
            min_frames: 8,
            max_frames: 60,
            focal: None,
            targets: vec![],
            masks: vec![],
            keep: vec![],
            only_keep: false,
            review: vec![],
        }
    }
}

#[derive(Clone, Debug)]
pub struct Keyframe {
    /// Index into the samples.
    pub sample: usize,
    pub reason: Reason,
    /// Share of the previous keyframe's content still seen.
    pub overlap: f64,
    /// Median parallax since the previous keyframe.
    pub parallax_deg: f64,
    /// Target region in this frame, `[x, y, w, h]` as shares of the frame.
    pub region: Option<[f64; 4]>,
}

#[derive(Clone, Debug)]
pub struct Shot {
    /// First and last sample of the continuous shot.
    pub first: usize,
    pub last: usize,
    pub target: Option<String>,
    pub keyframes: Vec<Keyframe>,
    /// Samples held out for review.
    pub review: Vec<usize>,
    /// Keyframes the spacing and bounds ask for. More than were chosen when sampling is too sparse.
    pub wanted: usize,
    /// Angle swept around the content or target.
    pub arc_deg: f64,
    /// Median parallax between keyframes as a share of the frame width.
    pub parallax: f64,
    /// Focal length used to measure parallax, as a multiple of the frame width.
    pub focal: f64,
    pub focal_source: FocalSource,
    pub notes: Vec<String>,
}

fn invalid(msg: impl Into<String>) -> crate::Error {
    crate::Error::InvalidInput(msg.into())
}

fn check_rect(r: &[f64; 4], what: &str) -> crate::error::Result<()> {
    let ok = r.iter().all(|v| v.is_finite()) && r[2] > 0.0 && r[3] > 0.0;
    if ok && r[0] < 1.0 && r[1] < 1.0 && r[0] + r[2] > 0.0 && r[1] + r[3] > 0.0 {
        Ok(())
    } else {
        Err(invalid(format!("{what} must be a non-empty rectangle inside the frame")))
    }
}

impl Options {
    pub fn validate(&self) -> crate::error::Result<()> {
        if !(self.parallax_deg.is_finite() && self.parallax_deg > 0.0 && self.parallax_deg < 90.0) {
            return Err(invalid("parallax step must be between 0 and 90 degrees"));
        }
        if !(self.min_overlap > 0.0 && self.min_overlap < 1.0) {
            return Err(invalid("minimum overlap must be between 0 and 1"));
        }
        if self.max_frames < 2 || self.min_frames > self.max_frames {
            return Err(invalid("need at least 2 maximum frames and no more minimum frames than that"));
        }
        if self.focal.is_some_and(|f| !(f.is_finite() && f > 0.0)) {
            return Err(invalid("focal length must be positive"));
        }
        if self.only_keep && self.keep.is_empty() {
            return Err(invalid("no keyframe times given"));
        }
        for (i, t) in self.targets.iter().enumerate() {
            check_rect(&t.rect, &format!("target {}", t.id))?;
            if t.id.is_empty() || self.targets[..i].iter().any(|o| o.id == t.id) {
                return Err(invalid(format!("target ids must be unique and non-empty, got \"{}\"", t.id)));
            }
        }
        self.masks.iter().try_for_each(|m| check_rect(m, "mask"))
    }
}

fn to_region(r: &[f64; 4], size: (usize, usize)) -> Region {
    let (w, h) = (size.0 as f64, size.1 as f64);
    [r[0] * w, r[1] * h, (r[0] + r[2]) * w, (r[1] + r[3]) * h]
}

fn to_rect(r: &Region, size: (usize, usize)) -> [f64; 4] {
    let (w, h) = (size.0 as f64, size.1 as f64);
    [r[0] / w, r[1] / h, (r[2] - r[0]) / w, (r[3] - r[1]) / h]
}

fn nearest_sample(samples: &[Sample], at: f64) -> usize {
    (0..samples.len())
        .min_by(|&a, &b| (samples[a].at - at).abs().total_cmp(&(samples[b].at - at).abs()))
        .unwrap_or(0)
}

/// Split `samples` (in time order) into shots and choose keyframes in each.
/// With targets, every target yields one entry for the shot that holds it.
pub fn choose(samples: &[Sample], options: &Options) -> crate::error::Result<Vec<Shot>> {
    choose_bridged(samples, options, &mut |_| vec![])
}

/// `bridge(k)` may supply extra frames between samples `k-1` and `k` when tracking fails there.
pub(super) fn choose_bridged(
    samples: &[Sample],
    options: &Options,
    bridge: tracks::Bridge,
) -> crate::error::Result<Vec<Shot>> {
    options.validate()?;
    let Some(head) = samples.first() else { return Err(invalid("no frames to choose keyframes from")) };
    if let Some(s) = samples.iter().find(|s| !s.frame.valid()) {
        return Err(invalid(format!("frame at {:.3} s is too small to analyse", s.at)));
    }
    let (lo, hi) = (head.at, samples[samples.len() - 1].at);
    let slack = if samples.len() > 1 { (hi - lo) / (samples.len() - 1) as f64 } else { 0.0 } + 1e-6;
    let within = |at: f64| at >= lo - slack && at <= hi + slack;
    if let Some(t) = options.targets.iter().find(|t| !within(t.at)) {
        return Err(invalid(format!("target {} at {:.3} s lies outside {lo:.3}-{hi:.3} s", t.id, t.at)));
    }
    let locate = |times: &[f64], what: &str| -> crate::error::Result<Vec<usize>> {
        if let Some(t) = times.iter().find(|&&t| !within(t)) {
            return Err(invalid(format!("{what} time {t:.3} s lies outside {lo:.3}-{hi:.3} s")));
        }
        let mut v: Vec<usize> = times.iter().map(|&t| nearest_sample(samples, t)).collect();
        v.sort_unstable();
        v.dedup();
        Ok(v)
    };
    let (keep, review) = (locate(&options.keep, "kept")?, locate(&options.review, "review")?);
    if let Some(&k) = keep.iter().find(|k| review.contains(k)) {
        return Err(invalid(format!("the frame at {:.3} s is both kept and held for review", samples[k].at)));
    }
    let ignore: Vec<Region> =
        options.masks.iter().map(|m| to_region(m, (head.frame.w, head.frame.h))).collect();
    let spacing = Spacing {
        step: options.parallax_deg.to_radians(),
        min_overlap: options.min_overlap,
        min_frames: options.min_frames,
        max_frames: options.max_frames,
    };
    let mut shots = vec![];
    let frames: Vec<&AnalysisFrame> = samples.iter().map(|s| &s.frame).collect();
    for seg in tracks::segment(&frames, &ignore, bridge) {
        let (first, n) = (seg.start, seg.tracks.len());
        let local = |v: &[usize]| -> Vec<usize> {
            v.iter().filter(|&&k| k >= first && k < first + n).map(|&k| k - first).collect()
        };
        let wanted: Vec<(&Target, usize)> = options
            .targets
            .iter()
            .map(|t| (t, nearest_sample(samples, t.at)))
            .filter(|(_, k)| *k >= first && *k < first + n)
            .map(|(t, k)| (t, k - first))
            .collect();
        if !options.targets.is_empty() && wanted.is_empty() {
            continue;
        }
        let size = (frames[first].w, frames[first].h);
        let sharp: Vec<f64> = samples[first..first + n].iter().map(|s| s.sharpness).collect();
        let (pinned, excluded) = (local(&keep), local(&review));
        if options.only_keep && pinned.is_empty() {
            continue;
        }
        let mut tracks = seg.tracks;
        tracks.times = samples[first..first + n].iter().map(|s| s.at).collect();
        let mut motion = Motion::new(&tracks, size, options.focal.map(|f| f * size.0 as f64));
        let mut jobs: Vec<(Option<String>, Option<target::Followed>)> = vec![];
        if wanted.is_empty() {
            jobs.push((None, None));
        }
        for (t, k) in wanted {
            jobs.push((Some(t.id.clone()), Some(target::follow(&tracks, k, to_region(&t.rect, size), size))));
        }
        for (id, followed) in jobs {
            let cands = Candidates {
                span: followed.as_ref().map_or((0, n - 1), |f| f.span),
                sharp: &sharp,
                size,
                regions: followed.as_ref().map(|f| f.regions.as_slice()),
                pinned: &pinned,
                excluded: &excluded,
                only_pinned: options.only_keep,
            };
            let sel = select::select(&mut motion, &cands, &spacing);
            if sel.picks.is_empty() {
                continue;
            }
            let keys: Vec<usize> = sel.picks.iter().map(|p| p.frame).collect();
            let arc = motion.arc(&keys, &|k| cands.region(k));
            let mut steps: Vec<f64> = sel.picks.iter().skip(1).map(|p| p.change.parallax).collect();
            let mut notes = describe(&motion, &sel, &spacing, options.only_keep);
            if cands.span != (0, n - 1) {
                notes.push(format!(
                    "target visible from {:.2} to {:.2} s",
                    samples[first + cands.span.0].at,
                    samples[first + cands.span.1].at
                ));
            }
            shots.push(Shot {
                first,
                last: first + n - 1,
                target: id,
                keyframes: sel
                    .picks
                    .iter()
                    .map(|p| Keyframe {
                        sample: first + p.frame,
                        reason: p.reason,
                        overlap: p.change.overlap,
                        parallax_deg: p.change.parallax.to_degrees(),
                        region: cands.region(p.frame).map(|r| to_rect(&r, size)),
                    })
                    .collect(),
                review: excluded
                    .iter()
                    .filter(|&&k| k >= cands.span.0 && k <= cands.span.1)
                    .map(|&k| first + k)
                    .collect(),
                wanted: sel.wanted,
                arc_deg: arc.to_degrees(),
                parallax: quantile(&mut steps, 0.5) * motion.lens.f / size.0 as f64,
                focal: motion.lens.f / size.0 as f64,
                focal_source: motion.source,
                notes,
            });
        }
    }
    Ok(shots)
}

fn describe(motion: &Motion, sel: &select::Selection, s: &Spacing, only_keep: bool) -> Vec<String> {
    let mut notes = vec![if motion.solved() {
        "parallax measured from a sparse solve of tracked corners".to_string()
    } else {
        "parallax measured from two-view fits; the tracks gave no sparse solve".to_string()
    }];
    if motion.source == FocalSource::Assumed {
        notes.push("focal length assumed; angles scale with the true focal length".into());
    }
    let got = sel.picks.len();
    if only_keep {
        notes.push(format!("kept the given keyframes; spacing alone asks for {}", sel.natural));
    } else if got == 1 {
        notes.push("too little change for a second keyframe".into());
    } else if sel.natural > s.max_frames {
        notes.push(format!("spacing asks for {} keyframes; limited to {}", sel.natural, s.max_frames));
    } else if sel.natural < s.min_frames {
        notes.push(format!("spacing asks for {} keyframes; filled to {got}", sel.natural));
    }
    if got + 1 < sel.wanted {
        notes.push(format!("sampling offers {got} of the {} keyframes asked for", sel.wanted));
    }
    notes
}
