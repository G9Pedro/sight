//! Space keyframes evenly in accumulated overlap loss and parallax.

use super::geometry::quantile;
use super::motion::{Change, Motion, Region};

/// Why a keyframe was chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    /// First keyframe of the shot.
    Start,
    /// Parallax since the previous keyframe is the larger share of a step.
    Parallax,
    /// Overlap lost since the previous keyframe is the larger share of a step.
    Overlap,
    /// The caller required this frame.
    Pinned,
}

impl Reason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Parallax => "parallax",
            Self::Overlap => "overlap",
            Self::Pinned => "pinned",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Spacing {
    /// Parallax of one step, radians.
    pub step: f64,
    pub min_overlap: f64,
    pub min_frames: usize,
    pub max_frames: usize,
}

impl Spacing {
    fn shares(&self, c: &Change) -> (f64, f64) {
        (c.parallax / self.step, (1.0 - c.overlap) / (1.0 - self.min_overlap))
    }
    fn progress(&self, c: &Change) -> f64 {
        let (a, b) = self.shares(c);
        a.max(b)
    }
}

/// Per-frame inputs over the whole shot.
pub(super) struct Candidates<'a> {
    pub span: (usize, usize),
    pub sharp: &'a [f64],
    pub regions: Option<&'a [Option<Region>]>,
    pub size: (usize, usize),
    pub pinned: &'a [usize],
    pub excluded: &'a [usize],
    /// Choose only the pinned frames.
    pub only_pinned: bool,
}

impl Candidates<'_> {
    pub(super) fn region(&self, k: usize) -> Option<Region> {
        self.regions.and_then(|r| r[k])
    }

    /// Change from frame `i` to frame `j`. A target overlaps by the share of its area kept in view.
    fn change(&self, m: &mut Motion, i: usize, j: usize) -> Change {
        let from = self.region(i);
        let mut c = m.change(i, j, from.as_ref());
        if let (Some(a), Some(b)) = (from, self.region(j)) {
            c.overlap = super::target::overlap(&a, &b, self.size);
        }
        c
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Pick {
    pub frame: usize,
    pub change: Change,
    pub reason: Reason,
}

pub(super) struct Selection {
    pub picks: Vec<Pick>,
    /// Keyframes the spacing alone asks for.
    pub natural: usize,
    /// Keyframes asked for after applying the bounds.
    pub wanted: usize,
}

/// Accumulated steps from `first` to `last`. Progress is measured from an anchor that
/// moves once per step, so jitter between neighbours does not add up.
fn accumulate(m: &mut Motion, c: &Candidates, s: &Spacing) -> Vec<f64> {
    let (first, last) = c.span;
    let mut path = vec![0.0];
    let (mut anchor, mut base) = (first, 0.0);
    for k in first + 1..=last {
        let g = s.progress(&c.change(m, anchor, k));
        let v = (base + g).max(path[k - first - 1]);
        path.push(v);
        if g >= 1.0 {
            base = v;
            anchor = k;
        }
    }
    path
}

/// Frames sharp enough beside their neighbours and not excluded.
fn usable(c: &Candidates) -> Vec<bool> {
    let (first, last) = c.span;
    (first..=last)
        .map(|k| {
            if c.excluded.contains(&k) {
                return false;
            }
            let lo = k.saturating_sub(4).max(first);
            let hi = (k + 4).min(last);
            let med = quantile(&mut c.sharp[lo..=hi].to_vec(), 0.5);
            c.sharp[k] >= 0.5 * med
        })
        .collect()
}

/// Best frame near `goal` on the path, strictly after `after`.
fn nearest(
    path: &[f64],
    ok: &[bool],
    sharp: &[f64],
    goal: f64,
    reach: f64,
    after: Option<usize>,
) -> Option<usize> {
    let lo = after.map_or(0, |a| a + 1);
    let open: Vec<usize> = (lo..path.len()).filter(|&k| ok[k]).collect();
    let closest =
        open.iter().copied().min_by(|&a, &b| (path[a] - goal).abs().total_cmp(&(path[b] - goal).abs()))?;
    let score = |k: usize| {
        let off = if reach > 0.0 { (path[k] - goal).abs() / reach } else { 0.0 };
        sharp[k] * (1.0 - 0.3 * off.min(1.0))
    };
    open.into_iter()
        .filter(|&k| k == closest || (path[k] - goal).abs() <= reach)
        .max_by(|&a, &b| score(a).total_cmp(&score(b)).then(b.cmp(&a)))
}

/// A stretch of the path between two anchors, or between an anchor and an end of the path.
struct Stretch {
    len: f64,
    /// Frames still wanted here.
    want: usize,
    /// Frames granted here.
    got: usize,
    /// An end stretch gains one step per frame; an inner one already has one.
    base: usize,
}

impl Stretch {
    fn new(len: f64, want: usize, base: usize) -> Self {
        Self { len, want, got: 0, base }
    }
    fn step(&self) -> f64 {
        self.len / (self.got + self.base).max(1) as f64
    }
}

/// Hand out at most `budget` frames, each to the stretch with the widest step.
fn grant(stretches: &mut [Stretch], budget: usize) {
    for _ in 0..budget {
        let next =
            stretches.iter_mut().filter(|s| s.got < s.want).max_by(|a, b| a.step().total_cmp(&b.step()));
        let Some(s) = next else { break };
        s.got += 1;
    }
}

/// Lay out keyframes evenly between pinned frames and the ends of the path.
/// Frames beyond the pinned ones are added only while the total stays within `budget`.
fn around_pins(
    path: &[f64],
    ok: &[bool],
    sharp: &[f64],
    pinned: &[usize],
    gap: f64,
    budget: usize,
) -> Vec<usize> {
    let total = path[path.len() - 1];
    let (head, tail) = (pinned[0], pinned[pinned.len() - 1]);
    let end = |goal: f64, after: Option<usize>| nearest(path, ok, sharp, goal, 0.1 * gap, after);
    let first = end(0.0, None).filter(|&k| k < head && path[head] > 0.5 * gap);
    let last = end(total, Some(tail)).filter(|_| total - path[tail] > 0.5 * gap);
    let inner = |a: usize, b: usize| {
        let len = path[b] - path[a];
        Stretch::new(len, (len / gap).round().max(1.0) as usize - 1, 1)
    };
    let outer = |e: Option<usize>, pin: usize| match e {
        Some(e) => {
            let len = (path[e] - path[pin]).abs();
            Stretch::new(len, (len / gap).round().max(1.0) as usize, 0)
        }
        None => Stretch::new(0.0, 0, 0),
    };
    let mut stretches = vec![outer(first, head)];
    stretches.extend(pinned.windows(2).map(|w| inner(w[0], w[1])));
    stretches.push(outer(last, tail));
    grant(&mut stretches, budget.saturating_sub(pinned.len()));

    let mut anchors: Vec<usize> = pinned.to_vec();
    let mut fills: Vec<usize> = stretches[1..=pinned.len() - 1].iter().map(|s| s.got).collect();
    if let (Some(e), Some(fill)) = (first, stretches[0].got.checked_sub(1)) {
        anchors.insert(0, e);
        fills.insert(0, fill);
    }
    if let (Some(e), Some(fill)) = (last, stretches[pinned.len()].got.checked_sub(1)) {
        anchors.push(e);
        fills.push(fill);
    }
    let mut chosen = vec![anchors[0]];
    for (w, fill) in anchors.windows(2).zip(fills) {
        let (a, b) = (w[0], w[1]);
        let step = (path[b] - path[a]) / (fill + 1) as f64;
        let inside: Vec<bool> = ok.iter().enumerate().map(|(k, &o)| o && k > a && k < b).collect();
        let mut prev = a;
        for i in 1..=fill {
            if let Some(k) = nearest(path, &inside, sharp, path[a] + step * i as f64, 0.25 * step, Some(prev))
            {
                chosen.push(k);
                prev = k;
            }
        }
        chosen.push(b);
    }
    chosen
}

/// Choose keyframes inside the candidates' span.
pub(super) fn select(m: &mut Motion, c: &Candidates, s: &Spacing) -> Selection {
    let (first, last) = c.span;
    let path = accumulate(m, c, s);
    let total = path[last - first];
    let sharp = &c.sharp[first..=last];
    let mut ok = usable(c);
    if !ok.contains(&true) {
        ok = (first..=last).map(|k| !c.excluded.contains(&k)).collect();
    }
    let open = ok.iter().filter(|&&o| o).count();
    // Rounding up keeps each step within its limit.
    let natural = (total - 0.1).ceil().max(0.0) as usize + 1;
    // A shot with under half a step of change offers one view.
    let wanted = if total < 0.5 { 1 } else { natural.max(s.min_frames).min(s.max_frames) };
    let count = if c.only_pinned { 0 } else { wanted.min(open) };
    let mut chosen: Vec<usize> = vec![];
    if count == 1 {
        chosen.extend(nearest(&path, &ok, sharp, total / 2.0, total, None));
    } else if count > 1 {
        let gap = total / (count - 1) as f64;
        for i in 0..count {
            let reach = if i == 0 || i + 1 == count { 0.1 * gap } else { 0.25 * gap };
            let next = nearest(&path, &ok, sharp, gap * i as f64, reach, chosen.last().copied());
            chosen.extend(next);
        }
    }
    let mut pinned: Vec<usize> =
        c.pinned.iter().filter(|&&k| (first..=last).contains(&k)).map(|&k| k - first).collect();
    pinned.sort_unstable();
    pinned.dedup();
    if !pinned.is_empty() {
        chosen = if count > 1 {
            around_pins(&path, &ok, sharp, &pinned, total / (count - 1) as f64, s.max_frames)
        } else {
            pinned.clone()
        };
    }
    let mut picks: Vec<Pick> = Vec::with_capacity(chosen.len());
    for &k in &chosen {
        let frame = first + k;
        let (change, reason) = match picks.last() {
            None => (Change { overlap: 1.0, parallax: 0.0 }, Reason::Start),
            Some(prev) => {
                let ch = c.change(m, prev.frame, frame);
                let (par, ov) = s.shares(&ch);
                (ch, if par >= ov { Reason::Parallax } else { Reason::Overlap })
            }
        };
        let reason = if pinned.contains(&k) { Reason::Pinned } else { reason };
        picks.push(Pick { frame, change, reason });
    }
    let wanted = if c.only_pinned { picks.len() } else { wanted };
    Selection { picks, natural, wanted }
}

#[cfg(test)]
mod tests {
    use super::around_pins;

    #[test]
    fn fill_around_pins_respects_the_budget() {
        let path: Vec<f64> = (0..40).map(|i| i as f64 / 3.0).collect();
        let (ok, sharp) = (vec![true; 40], vec![1.0; 40]);
        let pins = [13, 26];
        assert_eq!(around_pins(&path, &ok, &sharp, &pins, 6.5, 3).len(), 3);
        assert_eq!(around_pins(&path, &ok, &sharp, &pins, 6.5, 2), pins);
        assert_eq!(around_pins(&path, &ok, &sharp, &pins, 6.5, 1), pins);
        assert_eq!(around_pins(&path, &ok, &sharp, &pins, 6.5, 60), [0, 13, 26, 39]);
        for budget in 2..30 {
            let got = around_pins(&path, &ok, &sharp, &pins, 1.0, budget);
            assert_eq!(got.len(), budget.min(13), "{got:?}");
            assert!(got.windows(2).all(|w| w[0] < w[1]) && pins.iter().all(|p| got.contains(p)));
        }
    }
}
