//! Static scoped parallelism. SIGHT_THREADS sets the native budget (legacy
//! RAYON_NUM_THREADS is accepted); wasm runs entirely on the calling thread.
//! A scope splits its budget among contiguous ranges, including the caller.
//! Results are consumed in input order, never completion order.
use std::{cell::Cell, iter::Sum, ops::Range};

pub mod prelude {
    pub use super::{IntoParallel, ParallelSlice};
}

thread_local! {
    static BUDGET: Cell<usize> = const { Cell::new(0) };
}

#[cfg(not(target_family = "wasm"))]
fn default_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        ["SIGHT_THREADS", "RAYON_NUM_THREADS"]
            .iter()
            .find_map(|key| std::env::var(key).ok()?.parse::<usize>().ok().filter(|&n| n > 0))
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from).min(8))
            .min(256)
    })
}

#[cfg(target_family = "wasm")]
fn default_threads() -> usize {
    1
}

pub fn current_num_threads() -> usize {
    match BUDGET.get() {
        0 => default_threads(),
        n => n,
    }
}

/// Override the budget for this call. Nested scopes may only decrease it.
pub fn with_threads<T>(threads: usize, f: impl FnOnce() -> T) -> T {
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            BUDGET.set(self.0);
        }
    }
    let old = BUDGET.get();
    let limit = if cfg!(target_family = "wasm") {
        1
    } else if old == 0 {
        256
    } else {
        old
    };
    let _restore = Restore(BUDGET.replace(threads.clamp(1, limit)));
    f()
}

pub fn join<A: Send, B: Send>(a: impl FnOnce() -> A + Send, b: impl FnOnce() -> B + Send) -> (A, B) {
    #[cfg(not(target_family = "wasm"))]
    {
        let n = current_num_threads();
        if n > 1 {
            return std::thread::scope(|s| {
                let right = s.spawn(move || with_threads(n / 2, b));
                (with_threads(n - n / 2, a), right.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
            });
        }
    }
    (a(), b())
}

fn ranges(n: usize) -> impl DoubleEndedIterator<Item = Range<usize>> {
    let workers = current_num_threads().min(n.max(1));
    let boundary = move |i: usize| i * (n / workers) + i.min(n % workers);
    (0..workers).map(move |i| boundary(i)..boundary(i + 1))
}

/// Distribute short contiguous blocks cyclically. Adjacent feature tracks
/// often have similar observation counts, so a single large range per lane
/// can put all long tracks on one worker. Restore order before any reduction.
pub(crate) fn striped_map<T: Send>(len: usize, grain: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let blocks = len.div_ceil(grain);
    let lanes = current_num_threads().min(blocks);
    if lanes <= 1 {
        return (0..len).map(f).collect();
    }
    let mut parts: Vec<_> = (0..lanes)
        .into_par_iter()
        .map(|lane| {
            let mut values = Vec::with_capacity(blocks.div_ceil(lanes) * grain);
            for b in (lane..blocks).step_by(lanes) {
                let start = b * grain;
                values.extend((start..len.min(start + grain)).map(&f));
            }
            values.into_iter()
        })
        .collect();
    let mut result = Vec::with_capacity(len);
    for b in 0..blocks {
        result.extend(parts[b % lanes].by_ref().take(grain));
    }
    result
}

#[test]
fn striped_map_restores_source_order() {
    for n in [0, 1, 7, 33, 127, 1025] {
        let v = with_threads(5, || striped_map(n, 8, |i| i * 2));
        assert_eq!(v, (0..n).map(|i| i * 2).collect::<Vec<_>>());
    }
}

/// Reuse scoped workers across rounds of the same operation. Only owned
/// messages cross rounds. Each call dispatches one job per lane, in order.
/// The controller can use its full budget between calls (workers are idle).
pub(crate) fn with_team<I: Send, O: Send, T>(
    lanes: usize,
    work: impl Fn(I) -> O + Sync,
    body: impl FnOnce(&mut dyn FnMut(Vec<I>) -> Vec<O>) -> T,
) -> T {
    let n = lanes.max(1).min(current_num_threads());
    #[cfg(not(target_family = "wasm"))]
    if n > 1 {
        let run =
            |job| std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| with_threads(1, || work(job))));
        return std::thread::scope(|scope| {
            let workers: Vec<_> = (1..n)
                .map(|_| {
                    let (tx, jobs) = std::sync::mpsc::channel();
                    let (results, rx) = std::sync::mpsc::channel();
                    let run = &run;
                    scope.spawn(move || {
                        for job in jobs {
                            if results.send(run(job)).is_err() {
                                break;
                            }
                        }
                    });
                    (tx, rx)
                })
                .collect();
            body(&mut |jobs| {
                assert_eq!(jobs.len(), n);
                if current_num_threads() < n {
                    return jobs.into_iter().map(&work).collect();
                }
                let mut jobs = jobs.into_iter();
                let Some(first) = jobs.next() else { return Vec::new() };
                for ((tx, _), job) in workers.iter().zip(jobs) {
                    assert!(tx.send(job).is_ok(), "worker stopped");
                }
                // Drain the entire round before propagating a panic. A caller
                // that catches it can safely dispatch another round.
                let mut out = Vec::with_capacity(n);
                out.push(run(first));
                for (_, rx) in &workers {
                    let Ok(value) = rx.recv() else { panic!("worker stopped") };
                    out.push(value);
                }
                out.into_iter().map(|v| v.unwrap_or_else(|p| std::panic::resume_unwind(p))).collect()
            })
        });
    }
    body(&mut |jobs| {
        assert_eq!(jobs.len(), n);
        jobs.into_iter().map(&work).collect()
    })
}

/// Each iterator owns one disjoint partition. Adapters stay lazy until a terminal
/// operation, so filtering and scratch storage run inside the worker.
pub struct Par<I>(Vec<I>);

impl<I: Iterator> Par<I> {
    fn adapt<J>(self, f: impl FnMut(I) -> J) -> Par<J> {
        Par(self.0.into_iter().map(f).collect())
    }
    pub fn enumerate(self) -> Par<impl Iterator<Item = (usize, I::Item)>>
    where
        I: ExactSizeIterator,
    {
        let mut offset = 0;
        self.adapt(|it| {
            let start = offset;
            offset += it.len();
            (start..offset).zip(it)
        })
    }
    /// Both sources must be aligned, with the same length and partitioning.
    pub fn zip<J: ExactSizeIterator>(self, other: Par<J>) -> Par<std::iter::Zip<I, J>>
    where
        I: ExactSizeIterator,
    {
        assert_eq!(self.0.len(), other.0.len());
        Par(self
            .0
            .into_iter()
            .zip(other.0)
            .map(|(a, b)| {
                assert_eq!(a.len(), b.len());
                a.zip(b)
            })
            .collect())
    }
    pub fn map<T, F: Fn(I::Item) -> T + Clone>(self, f: F) -> Par<std::iter::Map<I, F>> {
        self.adapt(|it| it.map(f.clone()))
    }
    pub fn filter<F: Fn(&I::Item) -> bool + Clone>(self, f: F) -> Par<std::iter::Filter<I, F>> {
        self.adapt(|it| it.filter(f.clone()))
    }
    pub fn filter_map<T, F: Fn(I::Item) -> Option<T> + Clone>(self, f: F) -> Par<std::iter::FilterMap<I, F>> {
        self.adapt(|it| it.filter_map(f.clone()))
    }
    pub fn flat_map_iter<U: IntoIterator, F: Fn(I::Item) -> U + Clone>(
        self,
        f: F,
    ) -> Par<std::iter::FlatMap<I, U, F>> {
        self.adapt(|it| it.flat_map(f.clone()))
    }
    pub fn copied<'a, T: 'a + Copy>(self) -> Par<std::iter::Copied<I>>
    where
        I: Iterator<Item = &'a T>,
    {
        self.adapt(Iterator::copied)
    }
}

impl<I: Iterator + Send> Par<I> {
    fn run<T: Send>(self, f: impl Fn(I) -> T + Sync) -> Vec<T> {
        let jobs = self.0.into_iter();
        #[cfg(not(target_family = "wasm"))]
        if jobs.len() > 1 {
            let n = current_num_threads();
            // A lazy iterator can be moved into a smaller nested budget.
            if jobs.len() > n {
                return jobs.map(f).collect();
            }
            let mut jobs = jobs;
            let k = jobs.len();
            let f = &f;
            let run = move |i: usize, it| with_threads(n / k + usize::from(i < n % k), || f(it));
            return std::thread::scope(|s| {
                let Some(first) = jobs.next() else { return Vec::new() };
                let handles: Vec<_> =
                    jobs.enumerate().map(|(i, it)| s.spawn(move || run(i + 1, it))).collect();
                let mut out = Vec::with_capacity(k);
                out.push(run(0, first));
                for h in handles {
                    out.push(h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)));
                }
                out
            });
        }
        jobs.map(f).collect()
    }
    pub fn for_each(self, f: impl Fn(I::Item) + Sync) {
        self.run(|it| it.for_each(&f));
    }
    pub fn try_for_each<E: Send>(self, f: impl Fn(I::Item) -> Result<(), E> + Sync) -> Result<(), E> {
        self.run(|mut it| it.try_for_each(&f)).into_iter().collect()
    }
    pub fn try_for_each_init<S, E: Send>(
        self,
        init: impl Fn() -> S + Sync,
        f: impl Fn(&mut S, I::Item) -> Result<(), E> + Sync,
    ) -> Result<(), E> {
        self.run(|mut it| {
            let mut state = init();
            it.try_for_each(|v| f(&mut state, v))
        })
        .into_iter()
        .collect()
    }
    pub fn map_init<S, T>(
        self,
        init: impl Fn() -> S + Clone,
        f: impl Fn(&mut S, I::Item) -> T + Clone,
    ) -> Par<impl Iterator<Item = T>> {
        self.adapt(|it| {
            let (init, f) = (init.clone(), f.clone());
            let mut state = None;
            it.map(move |v| f(state.get_or_insert_with(&init), v))
        })
    }
    pub fn count(self) -> usize {
        self.run(Iterator::count).into_iter().sum()
    }
    pub fn collect<C: FromIterator<I::Item>>(self) -> C
    where
        I::Item: Send,
    {
        if self.0.len() == 1 {
            return self.0.into_iter().flatten().collect();
        }
        let chunks = self.run(|it| it.collect::<Vec<_>>());
        let len = chunks.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(len);
        for chunk in chunks {
            out.extend(chunk);
        }
        out.into_iter().collect()
    }
    pub fn sum<T: Sum<I::Item>>(self) -> T
    where
        I::Item: Send,
    {
        self.collect::<Vec<_>>().into_iter().sum()
    }
}

impl<I: Iterator<Item = (usize, usize)> + Send> Par<I> {
    // Only exact integer counts can be regrouped by worker. Floating-point
    // reductions use ordered collect/sum or explicit fixed-size blocks.
    pub fn sum_counts(self) -> (usize, usize) {
        let add = |a: (usize, usize), b: (usize, usize)| (a.0 + b.0, a.1 + b.1);
        self.run(|it| it.fold((0, 0), add)).into_iter().fold((0, 0), add)
    }
}

pub trait IntoParallel {
    type Iter: Iterator;
    fn into_par_iter(self) -> Par<Self::Iter>;
}
impl<T> IntoParallel for Vec<T> {
    type Iter = std::vec::IntoIter<T>;
    fn into_par_iter(self) -> Par<Self::Iter> {
        let mut rest = self;
        let mut parts = Vec::new();
        for r in ranges(rest.len()).rev() {
            if r.start == 0 {
                break;
            }
            parts.push(rest.split_off(r.start).into_iter());
        }
        parts.push(rest.into_iter());
        parts.reverse();
        Par(parts)
    }
}
macro_rules! parallel_range {
    ($t:ty) => {
        impl IntoParallel for Range<$t> {
            type Iter = Self;
            fn into_par_iter(self) -> Par<Self> {
                let Some(len) = usize::try_from(self.end.saturating_sub(self.start)).ok() else {
                    return Par(vec![self]);
                };
                Par(ranges(len).map(|r| self.start + r.start as $t..self.start + r.end as $t).collect())
            }
        }
    };
}
parallel_range!(usize);
parallel_range!(u32);
parallel_range!(u64);

pub trait ParallelSlice<T> {
    fn par_iter(&self) -> Par<std::slice::Iter<'_, T>>;
    /// For cheap kernels, amortize thread startup over at least this many items per lane.
    fn par_iter_min(&self, grain: usize) -> Par<std::slice::Iter<'_, T>>;
    fn par_iter_mut(&mut self) -> Par<std::slice::IterMut<'_, T>>;
    fn par_chunks(&self, width: usize) -> Par<std::slice::Chunks<'_, T>>;
    fn par_chunks_mut(&mut self, width: usize) -> Par<std::slice::ChunksMut<'_, T>>;
    fn par_chunks_exact(&self, width: usize) -> Par<std::slice::ChunksExact<'_, T>>;
    fn par_windows(&self, width: usize) -> Par<std::slice::Windows<'_, T>>;
    fn par_sort_unstable(&mut self)
    where
        T: Ord + Send;
}
impl<T> ParallelSlice<T> for [T] {
    fn par_iter(&self) -> Par<std::slice::Iter<'_, T>> {
        Par(ranges(self.len()).map(|r| self[r].iter()).collect())
    }
    fn par_iter_min(&self, grain: usize) -> Par<std::slice::Iter<'_, T>> {
        let lanes = (self.len() / grain).max(1).min(current_num_threads());
        with_threads(lanes, || self.par_iter())
    }
    fn par_iter_mut(&mut self) -> Par<std::slice::IterMut<'_, T>> {
        let mut rest = self;
        Par(ranges(rest.len())
            .map(|r| {
                let (part, tail) = std::mem::take(&mut rest).split_at_mut(r.len());
                rest = tail;
                part.iter_mut()
            })
            .collect())
    }
    fn par_chunks(&self, w: usize) -> Par<std::slice::Chunks<'_, T>> {
        Par(ranges(self.len().div_ceil(w))
            .map(|r| self[r.start * w..r.end.saturating_mul(w).min(self.len())].chunks(w))
            .collect())
    }
    fn par_chunks_mut(&mut self, w: usize) -> Par<std::slice::ChunksMut<'_, T>> {
        let mut rest = self;
        Par(ranges(rest.len().div_ceil(w))
            .map(|r| {
                let len = r.len().saturating_mul(w).min(rest.len());
                let (part, tail) = std::mem::take(&mut rest).split_at_mut(len);
                rest = tail;
                part.chunks_mut(w)
            })
            .collect())
    }
    fn par_chunks_exact(&self, w: usize) -> Par<std::slice::ChunksExact<'_, T>> {
        Par(ranges(self.len() / w).map(|r| self[r.start * w..r.end * w].chunks_exact(w)).collect())
    }
    fn par_windows(&self, w: usize) -> Par<std::slice::Windows<'_, T>> {
        let n = self.windows(w).len();
        Par(ranges(n).map(|r| self[r.start..r.end + (w - 1).min(self.len())].windows(w)).collect())
    }
    fn par_sort_unstable(&mut self)
    where
        T: Ord + Send,
    {
        if self.len() < 65536 || current_num_threads() == 1 {
            self.sort_unstable();
        } else {
            let (lo, _, hi) = self.select_nth_unstable(self.len() / 2);
            join(|| lo.par_sort_unstable(), || hi.par_sort_unstable());
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn worker_panics_preserve_payload_and_input_order() {
        with_threads(3, || {
            let work = |id: usize| {
                if id > 10 {
                    std::panic::panic_any(id);
                }
                id
            };
            with_team(3, work, |dispatch| {
                for jobs in [vec![0, 12, 13], vec![11, 12, 13]] {
                    let expected = jobs.iter().copied().find(|&v| v > 10);
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dispatch(jobs)));
                    let payload = result.err().and_then(|e| e.downcast::<usize>().ok());
                    assert_eq!(payload.as_deref().copied(), expected);
                    assert_eq!(dispatch(vec![7, 8, 9]), [7, 8, 9]);
                }
            });
        });
    }

    #[test]
    fn range_partition_preserves_large_offsets_and_empty_ranges() {
        with_threads(4, || {
            for input in [usize::MAX - 9..usize::MAX, usize::MAX..usize::MAX] {
                assert_eq!(input.clone().into_par_iter().collect::<Vec<_>>(), input.collect::<Vec<_>>());
            }
            let high = u64::MAX - 13..u64::MAX;
            assert_eq!(high.clone().into_par_iter().collect::<Vec<_>>(), high.collect::<Vec<_>>());
        });
    }

    #[test]
    fn team_reuses_workers_and_drains_panics() {
        with_threads(3, || {
            let work = |i| {
                assert_eq!(with_threads(99, current_num_threads), 1);
                assert_ne!(i, 99);
                (i, std::thread::current().id())
            };
            with_team(3, work, |round| {
                let first = round(vec![1, 2, 3]);
                assert_ne!(first[0].1, first[1].1);
                assert_ne!(first[1].1, first[2].1);
                for bad in [vec![99, 5, 6], vec![4, 99, 6]] {
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| round(bad)));
                    assert!(result.is_err());
                    assert_eq!(first, round(vec![1, 2, 3]));
                }
                with_threads(1, || {
                    assert!(round(vec![1, 2, 3]).iter().all(|v| v.1 == first[0].1));
                });
            });
        });
    }

    #[test]
    fn nested_budget_runs_four_concurrent_lanes() {
        let gate = Barrier::new(4);
        with_threads(4, || {
            let branch = || {
                assert_eq!(current_num_threads(), 2);
                (0..2usize)
                    .into_par_iter()
                    .map(|_| {
                        assert_eq!(with_threads(99, current_num_threads), 1);
                        gate.wait();
                        std::thread::current().id()
                    })
                    .collect::<Vec<_>>()
            };
            let (a, b) = join(branch, branch);
            assert_eq!(a.into_iter().chain(b).collect::<std::collections::HashSet<_>>().len(), 4);
        });
    }

    #[test]
    fn serial_parity_on_uneven_partitions() {
        for n in [1, 2, 3, 7, 8] {
            with_threads(n, || {
                for len in [0usize, 1, 2, 5, 19, 101] {
                    let input: Vec<_> = (0..len).collect();
                    let mut dest = vec![0; len];
                    input.clone().into_par_iter().zip(dest.par_iter_mut()).for_each(|(i, v)| *v = i);
                    assert_eq!(dest, input);
                    dest.par_chunks_mut(3).enumerate().for_each(|(i, part)| part.fill(i));
                    assert_eq!(dest, (0..len).map(|i| i / 3).collect::<Vec<_>>());
                    assert_eq!(
                        input.par_windows(3).collect::<Vec<_>>(),
                        input.windows(3).collect::<Vec<_>>()
                    );
                    assert_eq!(
                        input.par_chunks_exact(4).collect::<Vec<_>>(),
                        input.chunks_exact(4).collect::<Vec<_>>()
                    );
                    let values = |i: usize| [1e16, 1.0, -1e16, 0.25][i % 4];
                    let sum: f64 = (0..len).into_par_iter().map(values).sum();
                    assert_eq!(sum.to_bits(), (0..len).map(values).sum::<f64>().to_bits());
                }
                let error =
                    (1..31usize).into_par_iter().try_for_each(|i| if i % 3 == 0 { Err(i) } else { Ok(()) });
                assert_eq!(error, Err(3));
                let mut keys: Vec<_> = (0..151_001).map(|i| (i * 733) % 937).collect();
                let mut expected = keys.clone();
                expected.sort_unstable();
                keys.par_sort_unstable();
                assert_eq!(keys, expected);
            });
        }
    }

    #[test]
    fn scratch_is_local_and_reused_and_errors_are_ordered() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let created = AtomicUsize::new(0);
        with_threads(3, || {
            let init = || {
                created.fetch_add(1, Ordering::Relaxed);
                0usize
            };
            let values: Vec<_> = (0..8usize)
                .into_par_iter()
                .map_init(init, |s, i| {
                    *s += 1;
                    (i, *s)
                })
                .filter(|&(i, _)| i % 2 == 0)
                .collect();
            assert_eq!(values, [(0, 1), (2, 3), (4, 2), (6, 1)]);
            assert_eq!(created.load(Ordering::Relaxed), 3);
            let err = (0..8u64).into_par_iter().try_for_each_init(init, |state, i| {
                *state += 1;
                if *state == 2 {
                    Err(i)
                } else {
                    Ok(())
                }
            });
            assert_eq!(err, Err(1));
            assert_eq!(created.load(Ordering::Relaxed), 6);
            let pending = (0..8usize).into_par_iter();
            let budgets: Vec<_> = with_threads(1, || pending.map(|_| current_num_threads()).collect());
            assert_eq!(budgets, [1; 8]);
        });
    }

    #[test]
    fn restores_budget_after_unwind() {
        let before = current_num_threads();
        let panic = std::panic::catch_unwind(|| with_threads(2, || join(|| (), || panic!("worker"))));
        assert!(panic.is_err());
        assert_eq!(current_num_threads(), before);
    }
}
