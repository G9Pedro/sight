//! Split a clip into continuous takes and select sharp keyframes.

use super::*;

pub fn detect_cuts(thumbs: &[Thumb]) -> Vec<usize> {
    let n = thumbs.len();
    if n < 4 {
        return vec![];
    }
    let res: Vec<f64> = (1..n).into_par_iter().map(|i| thumb_shift(&thumbs[i - 1], &thumbs[i]).2).collect();
    (0..res.len())
        .filter(|&k| {
            let lo = k.saturating_sub(8);
            let hi = (k + 9).min(res.len());
            let mut around: Vec<f64> =
                (lo..hi).filter(|&j| j != k).map(|j| res[j]).filter(|r| r.is_finite()).collect();
            if around.len() < 3 {
                return !res[k].is_finite();
            }
            around.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let calm = around[around.len() / 4];
            !res[k].is_finite() || (res[k] > CUT_RESIDUAL && res[k] > CUT_RATIO * calm)
        })
        .map(|k| k + 1)
        .collect()
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TakeSelection {
    pub start: usize,
    pub end: usize,
    pub keys: Vec<usize>,
    pub blurred: usize,
    pub duplicates: usize,
    pub motion: f64,
}

fn sharp_enough(sharp: &[f64], start: usize, end: usize) -> Vec<bool> {
    (start..end)
        .map(|i| {
            let lo = i.saturating_sub(7).max(start);
            let hi = (i + 8).min(end);
            let mut win: Vec<f64> = sharp[lo..hi].to_vec();
            let m = median(&mut win);
            sharp[i] >= 0.45 * m
        })
        .collect()
}

struct TakeTrack {
    start: usize,
    end: usize,
    ok: Vec<bool>,
    path: Vec<f64>,
    motion: f64,
}

fn pick_take(t: &TakeTrack, slots: usize, sharp: &[f64], thumbs: &[Thumb]) -> TakeSelection {
    let blurred = t.ok.iter().filter(|o| !**o).count();
    let mut sel =
        TakeSelection { start: t.start, end: t.end, keys: vec![], blurred, duplicates: 0, motion: t.motion };
    let len = t.end - t.start;
    if slots == 0 || len == 0 {
        return sel;
    }
    let total = t.path[len - 1].max(1e-12);
    let mut best: Vec<Option<(usize, f64)>> = vec![None; slots];
    for k in 0..len {
        if !t.ok[k] {
            continue;
        }
        let pos = if len == 1 { 0.5 } else { t.path[k] / total * (slots as f64 - 1e-9) };
        let slot = (pos as usize).min(slots - 1);
        let off = (2.0 * (pos - slot as f64) - 1.0).abs().min(1.0);
        let score = sharp[t.start + k] * (1.0 - 0.4 * off);
        if best[slot].is_none_or(|b| score > b.1) {
            best[slot] = Some((t.start + k, score));
        }
    }
    for (i, _) in best.into_iter().flatten() {
        match sel.keys.last() {
            Some(&last) if parallax(&thumbs[last], &thumbs[i]) < DUPLICATE_FLOOR => sel.duplicates += 1,
            _ => sel.keys.push(i),
        }
    }
    sel
}

pub fn select_keyframes(
    sharp: &[f64],
    thumbs: &[Thumb],
    cuts: &[usize],
    budget: usize,
) -> Vec<TakeSelection> {
    let n = sharp.len().min(thumbs.len());
    if n == 0 {
        return vec![];
    }
    let mut bounds: Vec<usize> = cuts.iter().copied().filter(|&c| c > 0 && c < n).collect();
    bounds.sort_unstable();
    bounds.dedup();
    bounds.insert(0, 0);
    bounds.push(n);
    let steps: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|i| if i == 0 || bounds.contains(&i) { 0.0 } else { parallax(&thumbs[i - 1], &thumbs[i]) })
        .collect();
    let moving: Vec<f64> = steps.iter().copied().filter(|s| *s > 0.0).collect();
    let tick = 0.25 * moving.iter().sum::<f64>() / moving.len().max(1) as f64;
    let tracks: Vec<TakeTrack> = bounds
        .windows(2)
        .map(|w| {
            let (start, end) = (w[0], w[1]);
            let mut acc = 0.0;
            let path: Vec<f64> = (start..end)
                .map(|i| {
                    acc += steps[i] + tick;
                    acc
                })
                .collect();
            TakeTrack {
                start,
                end,
                ok: sharp_enough(sharp, start, end),
                path,
                motion: (start..end).map(|i| steps[i]).sum(),
            }
        })
        .collect();
    let select = |ask: usize| -> Vec<TakeSelection> {
        let weight: Vec<f64> = tracks
            .iter()
            .map(|t| {
                if t.end - t.start >= MIN_TAKE_FRAMES {
                    t.motion + tick * (t.end - t.start) as f64
                } else {
                    0.0
                }
            })
            .collect();
        let sum = weight.iter().sum::<f64>();
        let mut share: Vec<usize> = if sum > 0.0 {
            weight.iter().map(|w| (ask as f64 * w / sum) as usize).collect()
        } else {
            tracks.iter().map(|_| ask / tracks.len()).collect()
        };
        let mut order: Vec<usize> = (0..tracks.len()).collect();
        let lost = |i: usize| if sum > 0.0 { ask as f64 * weight[i] / sum - share[i] as f64 } else { 0.0 };
        order.sort_by(|&a, &b| lost(b).partial_cmp(&lost(a)).unwrap_or(std::cmp::Ordering::Equal));
        let mut left = ask.saturating_sub(share.iter().sum());
        for &i in order.iter().cycle().take(tracks.len() * 2) {
            if left == 0 {
                break;
            }
            if weight[i] > 0.0 || sum <= 0.0 {
                share[i] += 1;
                left -= 1;
            }
        }
        tracks
            .iter()
            .zip(&share)
            .map(|(t, &s)| pick_take(t, s.min(4 * (t.end - t.start)), sharp, thumbs))
            .collect()
    };
    let count = |s: &[TakeSelection]| s.iter().map(|t| t.keys.len()).sum::<usize>();
    let budget = budget.max(1);
    let mut best = select(budget);
    let (mut ask, mut over) = (budget, None);
    for _ in 0..8 {
        let got = count(&best);
        if got >= budget || got == 0 {
            break;
        }
        let next = match over {
            Some(o) => (ask + o) / 2,
            None => ((ask as f64 * budget as f64 / got as f64).ceil() as usize).max(ask + 1).min(4 * n),
        };
        if next <= ask {
            break;
        }
        let trial = select(next);
        if count(&trial) > budget {
            over = Some(next);
        } else if count(&trial) < got {
            break;
        } else {
            ask = next;
            best = trial;
        }
    }
    best
}
