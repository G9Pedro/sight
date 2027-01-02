//! `sight grab <video|dir> --select parallax`.

use super::output::{Run, MANIFEST};
use super::request::{Flags, Request};
use super::source::Source;
use super::{choose_bridged, invalid, Options, Sample, Shot};
use crate::error::Result;
use crate::json::{json, Value};
use std::path::Path;

/// Samples per wanted keyframe when a span is sampled again more densely.
const SAMPLES_PER_KEY: usize = 3;

struct Sampled {
    picks: Vec<usize>,
    samples: Vec<Sample>,
}

impl Sampled {
    fn add(&mut self, src: &mut Source, mut more: Vec<usize>) -> Result<()> {
        more.sort_unstable();
        more.dedup();
        more.retain(|e| self.picks.binary_search(e).is_err());
        if more.is_empty() {
            return Ok(());
        }
        let fresh = src.samples(&more)?;
        let mut all: Vec<(usize, Sample)> =
            self.picks.drain(..).zip(self.samples.drain(..)).chain(more.into_iter().zip(fresh)).collect();
        all.sort_by_key(|a| a.0);
        (self.picks, self.samples) = all.into_iter().unzip();
        Ok(())
    }

    fn choose(&self, src: &mut Source, options: &Options) -> Result<Vec<Shot>> {
        choose_bridged(&self.samples, options, &mut |k| src.bridge(self.picks[k - 1], self.picks[k]))
    }
}

/// Extra entries for shots whose spacing asks for more keyframes than were sampled.
fn denser(src: &Source, s: &Sampled, shots: &[Shot]) -> Vec<usize> {
    let mut more = vec![];
    for shot in shots.iter().filter(|s| s.keyframes.len() + 1 < s.wanted) {
        let (Some(a), Some(b)) = (shot.keyframes.first(), shot.keyframes.last()) else { continue };
        let (a, b) = if shot.target.is_some() { (a.sample, b.sample) } else { (shot.first, shot.last) };
        let have = b - a;
        let per_gap = (SAMPLES_PER_KEY * shot.wanted).div_ceil(have.max(1)).saturating_sub(1).max(1);
        for k in a..b {
            more.extend(src.between(s.picks[k], s.picks[k + 1], per_gap));
        }
    }
    more
}

/// Times the caller named that must be sampled exactly.
fn named(src: &Source, options: &Options) -> Result<Vec<usize>> {
    let (lo, hi) = (src.entries.first().map_or(0.0, |e| e.at), src.entries.last().map_or(0.0, |e| e.at));
    let find = |at: f64, what: &str| {
        src.nearest(at).ok_or_else(|| invalid(format!("{what} at {at:.3} s lies outside {lo:.3}-{hi:.3} s")))
    };
    let mut out = vec![];
    for t in &options.targets {
        out.push(find(t.at, &format!("target {}", t.id))?);
    }
    for &at in &options.keep {
        out.push(find(at, "kept frame")?);
    }
    for &at in &options.review {
        out.push(find(at, "review frame")?);
    }
    Ok(out)
}

fn unused(src: &Source, s: &Sampled, options: &Options, shots: &[Shot]) -> Vec<String> {
    let used = |at: f64, review: bool| {
        let e = src.nearest(at);
        shots.iter().any(|sh| {
            if review {
                sh.review.iter().any(|&k| Some(s.picks[k]) == e)
            } else {
                sh.keyframes.iter().any(|k| Some(s.picks[k.sample]) == e)
            }
        })
    };
    let mut out: Vec<String> = options
        .keep
        .iter()
        .filter(|&&t| !used(t, false))
        .map(|t| format!("kept frame at {t:.3} s shows no target and was left out"))
        .collect();
    out.extend(
        options
            .review
            .iter()
            .filter(|&&t| !used(t, true))
            .map(|t| format!("review frame at {t:.3} s lies in no chosen shot and was left out")),
    );
    for t in &options.targets {
        if !shots.iter().any(|sh| sh.target.as_ref() == Some(&t.id)) {
            out.push(format!("target {} got no keyframes", t.id));
        }
    }
    out
}

/// Flags that only mean something with `--select parallax`.
const OWN_FLAGS: [&str; 9] =
    ["offset", "focal", "parallax", "overlap", "min-frames", "review", "target", "mask", "spec"];

pub(in crate::ingest) fn reject_flags(flags: &Flags) -> Result<()> {
    match OWN_FLAGS.iter().find(|f| flags.contains_key(**f)) {
        Some(f) => Err(invalid(format!("--{f} needs --select parallax"))),
        None => Ok(()),
    }
}

pub(in crate::ingest) fn run_cli(source: &str, flags: &Flags) -> Result<Value> {
    if crate::ingest::is_url(source) {
        return Err(invalid(crate::ingest::remote_error(source)));
    }
    let request = Request::parse(flags)?;
    let path = Path::new(source);
    if let (Ok(a), Ok(b)) = (path.canonicalize(), request.out.canonicalize()) {
        if a.is_dir() && a.starts_with(&b) {
            return Err(invalid("--out must not contain the source"));
        }
    }
    let mut src = Source::open(path, request.offset, request.from, request.to)?;
    let options = request.options(src.size)?;
    let mut picks = match request.interval(src.is_movie()) {
        Some(every) => src.schedule(every),
        None => (0..src.entries.len()).collect(),
    };
    picks.extend(named(&src, &options)?);
    let mut sampled = Sampled { picks: vec![], samples: vec![] };
    sampled.add(&mut src, picks)?;
    let mut shots = sampled.choose(&mut src, &options)?;
    if request.every.is_none() {
        let more = denser(&src, &sampled, &shots);
        if !more.is_empty() {
            sampled.add(&mut src, more)?;
            shots = sampled.choose(&mut src, &options)?;
        }
    }
    let mut warnings = std::mem::take(&mut src.warnings);
    warnings.extend(unused(&src, &sampled, &options, &shots));
    if shots.is_empty() {
        return Err(invalid(format!("no keyframes chosen from {source}. {}", warnings.join("; "))));
    }
    let run = Run {
        source,
        request: &request,
        options: &options,
        picks: &sampled.picks,
        sharpness: sampled.samples.iter().map(|s| s.sharpness).collect(),
        shots: &shots,
    };
    let mut doc = run.write(&mut src, warnings)?;
    let next: Vec<String> = doc["shots"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|s| s["packet"].as_str())
        .map(|p| {
            let dir = request.out.join(p);
            format!("sight auto --input {} --out {}-recon", dir.display(), dir.display())
        })
        .collect();
    let mut res = json!({
        "ok": true,
        "outDir": request.out,
        "keyframesJson": request.out.join(MANIFEST),
        "shotCount": shots.len(),
        "frameCount": shots.iter().map(|s| s.keyframes.len()).sum::<usize>(),
    });
    if let (Some(r), Some(d)) = (res.as_object_mut(), doc.as_object_mut()) {
        for (k, v) in std::mem::take(d) {
            r.insert(k, v);
        }
    }
    res["next"] = json!(next);
    Ok(res)
}
