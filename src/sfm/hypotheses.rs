//! Grow several reconstructions and keep the one that best predicts tracks
//! withheld from all of them. Unknown lenses vary the focal seed. Known or
//! prior-held lenses vary the initial pair, since one wrong start can reverse
//! the depth of the whole scene.
use super::bootstrap::{attempt, rank_init_pairs_masked, self_calibrate_focal};
use super::starts::{diverse_starts, Candidate};
use super::{Recon, Track, M3, NONE, V3};
use crate::auto_types::{FeatureSet, IngestedPacket, MatchPair};
use crate::ba::self_cal::{
    compare, compare_starts, focal_seeds, growth_lens, hold_out, prior_of, Grown, RawTrack,
};
use crate::ba::{BaCamera, BaLens, BaObs, BaProblem, FocalPrior, LensCalibration};
use crate::scheduler::prelude::*;
use std::collections::HashSet;

/// Field of view, as focal length over the long side, at which the default
/// triangulation gate applies.
const GATE_REFERENCE: f64 = 1.2;
/// Tracks used to grow each hypothesis. Choosing among hypotheses needs far
/// fewer than the final reconstruction, which gets all of them back.
const GROWTH_TRACKS: usize = 4000;
const MIN_VIEW_TRACKS: usize = 300;
/// Distinct initial pairs tried under one lens.
const STARTS: usize = 3;

type Ranked = (usize, f64, M3, V3);

pub(super) struct Start {
    pub base: Recon,
    pub rc: Recon,
    pub init_k: usize,
    pub calibration: Vec<LensCalibration>,
}

/// The same pixel parallax subtends a smaller angle through a longer lens.
/// Scaling the gate lets every focal length admit comparable tracks.
fn gate_scale(focal_over_side: f64) -> f64 {
    (GATE_REFERENCE / focal_over_side).min(1.0)
}

impl Recon {
    pub(super) fn growth_lens(&self, l: usize, views: usize, huber_px: f64) -> BaLens {
        growth_lens(self.lenses[l], self.lens_dims[l], views, self.focal_priors[l], huber_px, self.prior)
    }

    fn seeded(
        packet: &IngestedPacket,
        features: &[FeatureSet],
        tracks: &[Track],
        seed: f64,
        prior: Option<FocalPrior>,
    ) -> Recon {
        let mut rc = Recon::new(packet, features, tracks, None, 17);
        for (l, &(w, h)) in rc.lens_dims.iter().enumerate() {
            rc.lenses[l][0] = seed * w.max(h);
            rc.focal_priors[l] = rc.lenses[l][0];
        }
        rc.prior = prior;
        rc.min_angle *= gate_scale(seed);
        rc.update_norm();
        rc
    }

    fn focal_over_side(&self) -> f64 {
        match (self.lenses.first(), self.lens_dims.first()) {
            (Some(l), Some(&(w, h))) => l[0] / w.max(h).max(1.0),
            _ => GATE_REFERENCE,
        }
    }

    fn grown(&self, seed: f64) -> Grown {
        let mut problem = BaProblem {
            lenses: self
                .lenses
                .iter()
                .zip(&self.lens_aspects)
                .map(|(&l, &a)| BaLens::fixed_with_aspect(l, a))
                .collect(),
            ..Default::default()
        };
        let mut camera_of = vec![None; self.views.len()];
        for (v, view) in self.views.iter().enumerate() {
            if view.reg {
                camera_of[v] = Some(problem.cameras.len());
                problem.cameras.push(BaCamera {
                    r: view.r,
                    t: view.t,
                    lens: view.lens,
                    fixed: false,
                    fixed_t: [false; 3],
                });
            }
        }
        for t in self.tracks.iter().filter(|t| t.has) {
            let point = problem.points.len();
            let before = problem.obs.len();
            for (&(v, k), &a) in t.obs.iter().zip(&t.active) {
                if let (true, Some(cam)) = (a, camera_of[v as usize]) {
                    problem.obs.push(BaObs { cam, point, px: self.views[v as usize].px[k as usize] });
                }
            }
            if problem.obs.len() >= before + 2 {
                problem.points.push(t.xyz);
            } else {
                problem.obs.truncate(before);
            }
        }
        Grown { seed, problem, camera_of }
    }

    fn grow_fully(&mut self) {
        let n = self.views.len();
        let free = !self.lens_known;
        self.polish(free);
        for _ in 0..3 {
            let before = self.registered();
            for v in &mut self.views {
                v.fail_count = 0;
            }
            self.grow(n, free, 10);
            if self.registered() == before {
                break;
            }
            self.polish(free);
        }
    }

    /// Grow from the first of `pairs` that succeeds.
    fn grow_from(&self, matches: &[MatchPair], pairs: &[Ranked]) -> Option<(Recon, usize)> {
        let (mut rc, k) = attempt(self, matches, pairs, self.views.len(), !self.lens_known, 6, None)?;
        rc.grow_fully();
        Some((rc, k))
    }

    /// Refined starts, or the linear ones when no refined start qualifies.
    fn starts(&self, matches: &[MatchPair], candidates: &[Candidate]) -> Vec<Ranked> {
        if candidates.is_empty() {
            rank_init_pairs_masked(self, matches, None, 60)
        } else {
            candidates.iter().map(Candidate::ranked).collect()
        }
    }

    fn raw_tracks(&self, tracks: &[Track]) -> Vec<RawTrack> {
        tracks
            .iter()
            .map(|t| {
                t.obs.iter().map(|&(v, k)| (v as usize, self.views[v as usize].px[k as usize])).collect()
            })
            .collect()
    }

    /// Replace the tracks with `tracks`, none of them triangulated.
    fn reset_tracks(&mut self, tracks: Vec<Track>) {
        for v in &mut self.views {
            v.track.fill(NONE);
        }
        self.tracks = tracks;
        for (ti, t) in self.tracks.iter_mut().enumerate() {
            t.has = false;
            t.tried_with = 0;
            t.active.fill(false);
            for &(v, k) in &t.obs {
                self.views[v as usize].track[k as usize] = ti as u32;
            }
        }
    }

    /// Carry refined lenses and poses back into SfM over all `tracks`.
    fn adopt(&mut self, g: &Grown, refined: &BaProblem, tracks: &[Track]) {
        for (l, lens) in refined.lenses.iter().enumerate() {
            self.lenses[l] = lens.p;
            self.focal_priors[l] = lens.p[0];
        }
        for (v, c) in g.camera_of.iter().enumerate() {
            if let Some(c) = c {
                self.views[v].r = refined.cameras[*c].r;
                self.views[v].t = refined.cameras[*c].t;
            }
        }
        self.update_norm();
        self.reset_tracks(tracks.to_vec());
        self.retriangulate();
        self.run_ba_with_huber(true, None, !self.lens_known, 30, 1.5);
        self.filter();
    }
}

/// Tracks for growing hypotheses and tracks withheld to judge them.
struct Split {
    train: Vec<Track>,
    test: Vec<Track>,
}

impl Split {
    fn new(tracks: &[Track], views: usize) -> Option<Split> {
        let lengths: Vec<usize> = tracks.iter().map(|t| t.obs.len()).collect();
        let mask = hold_out(&lengths);
        if mask.is_empty() {
            return None;
        }
        let (mut train, mut test) = (Vec::new(), Vec::new());
        for (t, held) in tracks.iter().zip(mask) {
            if held { &mut test } else { &mut train }.push(t.clone());
        }
        Some(Split { train: thin(train, views, GROWTH_TRACKS), test })
    }

    /// `matches` without the correspondences of withheld tracks, so that
    /// initial poses are fitted without them too. Indices are preserved.
    fn visible(&self, matches: &[MatchPair]) -> Vec<MatchPair> {
        let mut hidden: HashSet<(usize, u32)> = HashSet::new();
        for t in &self.test {
            hidden.extend(t.obs.iter().map(|&(v, k)| (v as usize, k)));
        }
        matches
            .iter()
            .map(|m| MatchPair {
                correspondences: m
                    .correspondences
                    .iter()
                    .copied()
                    .filter(|c| !hidden.contains(&(m.i, c[0])) && !hidden.contains(&(m.j, c[1])))
                    .collect(),
                ..*m
            })
            .collect()
    }

    fn whole(tracks: &[Track]) -> Split {
        Split { train: tracks.to_vec(), test: Vec::new() }
    }
}

/// An even sample of about `cap` tracks that leaves every view supported.
fn thin(tracks: Vec<Track>, views: usize, cap: usize) -> Vec<Track> {
    let n = tracks.len();
    if n <= cap {
        return tracks;
    }
    let mut keep: Vec<bool> = (0..n).map(|i| (i + 1) * cap / n > i * cap / n).collect();
    let mut support = vec![0usize; views];
    for (t, _) in tracks.iter().zip(&keep).filter(|(_, &k)| k) {
        for &(v, _) in &t.obs {
            support[v as usize] += 1;
        }
    }
    for (t, k) in tracks.iter().zip(&mut keep) {
        if !*k && t.obs.iter().any(|&(v, _)| support[v as usize] < MIN_VIEW_TRACKS) {
            *k = true;
            for &(v, _) in &t.obs {
                support[v as usize] += 1;
            }
        }
    }
    tracks.into_iter().zip(keep).filter_map(|(t, k)| k.then_some(t)).collect()
}

/// Seeds suggested by two-view geometry and by lens metadata.
fn suggested(packet: &IngestedPacket, matches: &[MatchPair], notes: &mut Vec<String>) -> Vec<f64> {
    let side = |i: usize| packet.frames.get(i).map_or(1.0, |f| f.width.max(f.height).max(1) as f64);
    let mut out = Vec::new();
    if let Some(f) = self_calibrate_focal(packet, matches) {
        notes.push(format!("self-calibrated focal {f:.1} px"));
        out.push(f / side(0));
    }
    // Metadata can be stale after cropping, so it only adds a seed.
    let mut tagged: Vec<f64> =
        (0..packet.frames.len()).filter_map(|i| Some(packet.focal_hint(i)? / side(i))).collect();
    tagged.sort_by(f64::total_cmp);
    if let Some(&f) = tagged.get(tagged.len() / 2) {
        notes.push(format!(
            "lens metadata: {} frames, median focal seed {:.1} px",
            tagged.len(),
            f * side(0)
        ));
        out.push(f);
    }
    out
}

/// One hypothesis to grow: a focal seed and the starts it may use.
struct Plan {
    seed: f64,
    base: usize,
    pairs: Vec<Ranked>,
}

fn single(starts: Vec<(usize, M3, V3)>) -> impl Iterator<Item = Vec<Ranked>> {
    starts.into_iter().map(|(k, r, t)| vec![(k, 1.0, r, t)])
}

/// Plans for `seeds`. Few seeds leave room for further starts, so that no
/// lens rests on a single initial pair.
fn plans(seeds: &[f64], bases: &[Recon], matches: &[MatchPair], compare: bool) -> Vec<Plan> {
    let candidates: Vec<Vec<Candidate>> = bases.par_iter().map(|b| b.start_candidates(matches)).collect();
    let mut out = Vec::new();
    for (i, (&seed, base)) in seeds.iter().zip(bases).enumerate() {
        let extra = match seeds.len() {
            _ if !compare => 0,
            1 => STARTS,
            2..=STARTS => 2,
            _ => 0,
        };
        let mut starts = diverse_starts(&candidates[i], matches, base.views.len(), extra);
        if !starts.is_empty() {
            starts.remove(0);
        }
        out.push(Plan { seed, base: i, pairs: base.starts(matches, &candidates[i]) });
        out.extend(single(starts).map(|pairs| Plan { seed, base: i, pairs }));
    }
    out
}

/// Grow and compare focal hypotheses for a capture without intrinsics.
pub(super) fn search(
    packet: &IngestedPacket,
    features: &[FeatureSet],
    matches: &[MatchPair],
    tracks: &[Track],
    notes: &mut Vec<String>,
) -> crate::error::Result<Start> {
    let prior = prior_of(packet)?;
    let side = packet.frames.first().map_or(1.0, |f| f.width.max(f.height).max(1) as f64);
    let extra = suggested(packet, matches, notes);
    let mut seeds = focal_seeds(&extra, prior.map(|p| (p.focal_px / side, p.sigma_rel)));
    let split = Split::new(tracks, packet.frames.len());
    if split.is_none() {
        // Too little redundancy to compare. Grow the best-informed seed alone.
        let only = prior.map(|p| p.focal_px / side).or(extra.first().copied()).unwrap_or(GATE_REFERENCE);
        seeds = focal_seeds(&[], Some((only, 0.01)));
    }
    let compared = split.is_some();
    let split = split.unwrap_or_else(|| Split::whole(tracks));
    let bases: Vec<Recon> =
        seeds.iter().map(|&s| Recon::seeded(packet, features, &split.train, s, prior)).collect();
    let visible = split.visible(matches);
    let matches = visible.as_slice();
    let plans = plans(&seeds, &bases, matches, compared);
    let runs: Vec<Option<(Recon, usize)>> =
        plans.par_iter().map(|p| bases[p.base].grow_from(matches, &p.pairs)).collect();
    let (mut kept, mut grown) = (Vec::new(), Vec::new());
    for (p, run) in plans.iter().zip(runs) {
        if let Some((rc, k)) = run {
            grown.push(rc.grown(p.seed));
            kept.push((p.base, rc, k));
        }
    }
    let Some(&(first, _, _)) = kept.first() else {
        return Err("sfm: no image pair has enough parallax and inliers to initialise".into());
    };
    let raw = bases[first].raw_tracks(&split.test);
    let result = compare(&grown, &raw, &bases[first].lens_dims, prior)
        .ok_or("sfm: every initial pair failed to triangulate")?;
    let (b, mut rc, init_k) = kept.swap_remove(result.winner);
    let mut base = bases.into_iter().nth(b).ok_or("sfm: every initial pair failed to triangulate")?;
    rc.min_angle = 1.5f64.to_radians() * gate_scale(result.problem.lenses[0].p[0] / side);
    rc.adopt(&grown[result.winner], &result.problem, tracks);
    base.reset_tracks(tracks.to_vec());
    base.focal_priors = rc.focal_priors.clone();
    base.min_angle = rc.min_angle;
    notes.extend(result.calibration.iter().map(|c| c.hypotheses_summary(raw.len())));
    Ok(Start { base, rc, init_k, calibration: result.calibration })
}

/// Start a capture with supplied intrinsics. The usual start stands unless
/// another predicts withheld tracks clearly better.
pub(super) fn search_known(
    packet: &IngestedPacket,
    base: Recon,
    matches: &[MatchPair],
    tracks: &[Track],
    notes: &mut Vec<String>,
) -> crate::error::Result<Start> {
    let n = base.views.len();
    let pairs = rank_init_pairs_masked(&base, matches, None, 60);
    if pairs.is_empty() {
        return Err("sfm: no image pair has enough parallax and inliers to initialise".into());
    }
    let (rc, init_k) = attempt(&base, matches, &pairs, n, false, 6, None)
        .ok_or("sfm: every initial pair failed to triangulate")?;
    let usual = Start { base, rc, init_k, calibration: Vec::new() };
    let Some(split) = Split::new(tracks, n) else { return Ok(usual) };
    let visible = split.visible(matches);
    let matches = visible.as_slice();
    let mut probe = usual.base.clone();
    probe.reset_tracks(split.train);
    probe.min_angle *= gate_scale(probe.focal_over_side());
    let rivals = diverse_starts(&probe.start_candidates(matches), matches, n, STARTS);
    let Some(first) = pairs.iter().copied().find(|p| p.0 == init_k).filter(|_| !rivals.is_empty()) else {
        return Ok(usual);
    };
    // The usual start grows again on the same tracks. It keeps the pose that
    // produced the reconstruction on trial: a refitted pose can land in
    // another basin and vouch for a start that was never judged.
    let starts: Vec<Vec<Ranked>> = std::iter::once(vec![first]).chain(single(rivals)).collect();
    let runs: Vec<Option<(Recon, usize)>> = starts.par_iter().map(|s| probe.grow_from(matches, s)).collect();
    if runs[0].is_none() {
        return Ok(usual);
    }
    let mut runs: Vec<(Recon, usize)> = runs.into_iter().flatten().collect();
    let seed = probe.focal_over_side();
    let grown: Vec<Grown> = runs.iter().map(|(rc, _)| rc.grown(seed)).collect();
    let raw = probe.raw_tracks(&split.test);
    let Some(choice) = compare_starts(&grown, &raw, &probe.lens_dims) else { return Ok(usual) };
    let list: Vec<String> = runs
        .iter()
        .zip(&choice.rms_px)
        .enumerate()
        .map(|(i, ((rc, k), e))| {
            let m = &matches[*k];
            let mark = if i == choice.winner { " *" } else { "" };
            format!(
                "{}/{} views {} {e:.2}px{mark}",
                packet.frames[m.i].id,
                packet.frames[m.j].id,
                rc.registered()
            )
        })
        .collect();
    notes.push(format!("initial pairs on {} held-out tracks: {}", raw.len(), list.join(", ")));
    if choice.winner == 0 {
        return Ok(usual);
    }
    let (mut rc, init_k) = runs.swap_remove(choice.winner);
    rc.min_angle = usual.base.min_angle;
    rc.adopt(&grown[choice.winner], &choice.problem, tracks);
    Ok(Start { base: usual.base, rc, init_k, calibration: Vec::new() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn withheld_tracks_are_hidden_from_initial_poses() {
        let track = Track {
            obs: vec![(0, 1), (1, 5), (2, 7)],
            xyz: [0.0; 3],
            has: false,
            active: vec![false; 3],
            tried_with: 0,
            angle: 0.0,
            pnp_weight: 1.0,
        };
        let split = Split { train: Vec::new(), test: vec![track] };
        let m = MatchPair { i: 0, j: 1, correspondences: vec![[0, 4], [1, 5]], ..Default::default() };
        let visible = split.visible(&[m]);
        assert_eq!(visible[0].correspondences, vec![[0, 4]]);
    }
}
