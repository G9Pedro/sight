//! Decode a known set of pictures, running independent groups of pictures
//! on separate workers. Each group starts from its own sync sample, exactly
//! as a cold `decode_yuv` would, and reconstructs every picture once.
use super::*;
use crate::scheduler::{current_num_threads, prelude::*};
use std::collections::BTreeMap;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Mutex, MutexGuard, PoisonError,
};

/// One requested output: its position in the request and its coded index.
#[derive(Clone, Copy)]
struct Target {
    coded: usize,
    slot: usize,
}

/// Pictures that share a sync sample, in decode order.
struct Group {
    first: usize,
    targets: Vec<Target>,
}

impl Group {
    fn last(&self) -> usize {
        self.targets.last().map_or(self.first, |t| t.coded)
    }
    fn cost(&self) -> usize {
        self.last() - self.first + 1
    }
    fn earliest(&self) -> usize {
        self.targets.iter().map(|t| t.slot).min().unwrap_or(usize::MAX)
    }
    /// The request that a failure at `coded` would have hit first serially.
    fn blame(&self, coded: usize) -> usize {
        self.targets.iter().filter(|t| t.coded >= coded).map(|t| t.slot).min().unwrap_or(0)
    }
}

/// A failed request: the position in the requested indices and the cause.
pub(crate) type Failure = (usize, crate::Error);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Run `work` for every job on up to `lanes` workers, pulling jobs in order.
/// Returns results in job order, or the failure with the lowest slot.
fn run_jobs<J: Sync, O: Send>(
    jobs: &[J],
    lanes: usize,
    earliest: impl Fn(&J) -> usize + Sync,
    work: impl Fn(&J) -> Result<Vec<(usize, O)>, Failure> + Sync,
) -> Result<Vec<(usize, O)>, Failure> {
    let next = AtomicUsize::new(0);
    let failed = AtomicUsize::new(usize::MAX);
    let lane = |_| {
        let mut done = Vec::new();
        let mut error: Option<Failure> = None;
        while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
            if earliest(job) > failed.load(Ordering::Relaxed) {
                continue;
            }
            match work(job) {
                Ok(out) => done.extend(out),
                Err((slot, e)) => {
                    failed.fetch_min(slot, Ordering::Relaxed);
                    if error.as_ref().is_none_or(|(s, _)| slot < *s) {
                        error = Some((slot, e));
                    }
                }
            }
        }
        (done, error)
    };
    let lanes = lanes.clamp(1, jobs.len().max(1));
    let parts: Vec<_> =
        crate::scheduler::with_threads(lanes, || (0..lanes).into_par_iter().map(lane).collect());
    let mut out = Vec::new();
    let mut error: Option<Failure> = None;
    for (done, e) in parts {
        out.extend(done);
        if let Some((slot, e)) = e {
            if error.as_ref().is_none_or(|(s, _)| slot < *s) {
                error = Some((slot, e));
            }
        }
    }
    match error {
        Some(e) => Err(e),
        None => {
            out.sort_unstable_by_key(|(slot, _)| *slot);
            Ok(out)
        }
    }
}

fn in_order<O>(out: Vec<(usize, O)>) -> Vec<O> {
    out.into_iter().map(|(_, o)| o).collect()
}

impl<T> Movie<T> {
    /// Whether any sample of this track can be decoded to planar pictures.
    pub(crate) fn is_predictive(&self) -> bool {
        matches!(&self.video.codec, b"avc1" | b"avc3" | b"hvc1" | b"hev1" | b"mp4v")
            || is_external(&self.video.codec)
    }
}

impl<T: Read + Seek> Movie<T> {
    /// Number of pictures that must be decoded to reach each sample.
    pub(crate) fn decode_costs(&self, indices: &[usize]) -> Result<Vec<usize>, Failure> {
        indices
            .iter()
            .enumerate()
            .map(|(slot, &i)| self.decode_range(i).map(|r| r.end() - r.start() + 1).map_err(|e| (slot, e)))
            .collect()
    }

    fn groups(&self, indices: &[usize]) -> Result<Vec<Group>, Failure> {
        let mut groups: BTreeMap<usize, Vec<Target>> = BTreeMap::new();
        for (slot, &index) in indices.iter().enumerate() {
            let range = self.decode_range(index).map_err(|e| (slot, e))?;
            groups.entry(*range.start()).or_default().push(Target { coded: *range.end(), slot });
        }
        let mut groups: Vec<Group> = groups
            .into_iter()
            .map(|(first, mut targets)| {
                targets.sort_by_key(|t| (t.coded, t.slot));
                Group { first, targets }
            })
            .collect();
        // Longest first keeps the tail of the schedule short.
        groups.sort_by_key(|g| (std::cmp::Reverse(g.cost()), g.first));
        Ok(groups)
    }
}

impl<T: Read + Seek + Send> Movie<T> {
    /// Decode every requested picture and apply `f(slot, picture)` on the
    /// worker that decoded it. Results follow the order of `indices`.
    pub(crate) fn decode_each<O: Send>(
        &mut self,
        indices: &[usize],
        f: impl Fn(usize, Yuv420) -> R<O> + Sync,
    ) -> Result<Vec<O>, Failure> {
        let groups = self.groups(indices)?;
        let avc = matches!(&self.video.codec, b"avc1" | b"avc3");
        let lanes = current_num_threads();
        let external = is_external(&self.video.codec)
            .then(|| external::External::new(&self.video))
            .transpose()
            .map_err(|e| (0, e))?;
        // Share spare workers with each FFmpeg process.
        let threads = (lanes / groups.len().max(1)).max(1);
        let (track, coded) = (&self.video, &self.coded);
        let source = Mutex::new(&mut self.source);
        let read = |d: usize| read_at(&mut **lock(&source), coded[d].offset, coded[d].size);
        let out = run_jobs(&groups, lanes, Group::earliest, |g| {
            let mut out = Vec::with_capacity(g.targets.len());
            let mut emit = |targets: &[Target], picture: Yuv420| -> Result<(), Failure> {
                let Some((last, rest)) = targets.split_last() else { return Ok(()) };
                for t in rest {
                    out.push((t.slot, f(t.slot, picture.clone()).map_err(|e| (t.slot, e))?));
                }
                out.push((last.slot, f(last.slot, picture).map_err(|e| (last.slot, e))?));
                Ok(())
            };
            let fail = |d: usize| move |e: crate::Error| (g.blame(d), e);
            if avc && g.last() == g.first {
                let data = read(g.first).map_err(fail(g.first))?;
                emit(&g.targets, avc::decode(&track.config, &data).map_err(fail(g.first))?)?;
                return Ok(out);
            }
            if let Some(external) = &external {
                let units = (g.first..=g.last()).map(read).collect::<R<Vec<_>>>().map_err(fail(g.first))?;
                let mut wanted: Vec<usize> = g.targets.iter().map(|t| t.coded - g.first).collect();
                wanted.dedup();
                let mut pending = g.targets.as_slice();
                let mut failure = None;
                external
                    .decode(units, &wanted, threads, |n, picture| {
                        let k = pending.partition_point(|t| t.coded == g.first + n);
                        let (now, later) = pending.split_at(k);
                        pending = later;
                        emit(now, picture).map_err(|e| {
                            failure = Some(e);
                            "picture rejected".into()
                        })
                    })
                    .map_err(|e| failure.unwrap_or_else(|| (g.earliest(), e)))?;
                return Ok(out);
            }
            let mut decoder = Decoder::new(track).map_err(fail(g.first))?;
            let mut pending = g.targets.as_slice();
            for d in g.first..=g.last() {
                let n = pending.partition_point(|t| t.coded == d);
                let (now, later) = pending.split_at(n);
                pending = later;
                let data = read(d).map_err(fail(d))?;
                let picture = decoder
                    .decode(&data, n > 0)
                    .map_err(|e| fail(d)(e.context(format!("coded sample {d}"))))?;
                if n > 0 {
                    emit(now, picture.ok_or_else(|| fail(d)("missing decoded picture".into()))?)?;
                }
            }
            Ok(out)
        })?;
        Ok(in_order(out))
    }
}
