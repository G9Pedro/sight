//! Parse a keyframe request from command flags and an optional capture spec.

use super::{invalid, Options, Target};
use crate::error::Result;
use crate::ingest::grab::{parse_res_height, parse_timestamp_s};
use crate::ingest::read_json;
use crate::json::{IndexMap, Value};
use std::path::{Path, PathBuf};

pub(super) type Flags = IndexMap<String, Option<String>>;

/// Default seconds between analysed movie frames.
const DEFAULT_EVERY: f64 = 0.25;

/// A rectangle in pixels of a frame of `size`, or of the source frame.
#[derive(Clone, Debug, PartialEq)]
struct Rect {
    px: [f64; 4],
    size: Option<(f64, f64)>,
}

impl Rect {
    fn frame(&self, source: (usize, usize)) -> (f64, f64) {
        self.size.unwrap_or((source.0 as f64, source.1 as f64))
    }
    fn shares(&self, source: (usize, usize)) -> [f64; 4] {
        let (w, h) = self.frame(source);
        [self.px[0] / w, self.px[1] / h, self.px[2] / w, self.px[3] / h]
    }
}

#[derive(Clone, Debug)]
pub(super) struct Request {
    pub out: PathBuf,
    pub capture: Option<String>,
    pub route: Option<String>,
    pub prefix: Option<String>,
    pub offset: f64,
    pub from: Option<f64>,
    pub to: Option<f64>,
    /// Seconds between analysed frames. `None` analyses every still.
    pub every: Option<f64>,
    pub max_height: Option<u32>,
    options: Options,
    focal_px: Option<(f64, Option<(f64, f64)>)>,
    targets: Vec<(String, f64, Rect)>,
    masks: Vec<Rect>,
}

fn flag<'a>(flags: &'a Flags, key: &str) -> Result<Option<&'a str>> {
    match flags.get(key) {
        None => Ok(None),
        Some(Some(v)) => Ok(Some(v.as_str())),
        Some(None) => Err(invalid(format!("--{key} needs a value"))),
    }
}

fn number(raw: &str, what: &str) -> Result<f64> {
    raw.trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| invalid(format!("{what} \"{raw}\" is not a number")))
}

fn count(v: f64, what: &str) -> Result<usize> {
    if v >= 0.0 && v.fract() == 0.0 && v < 1e9 {
        Ok(v as usize)
    } else {
        Err(invalid(format!("{what} must be a whole number")))
    }
}

fn list(raw: &str, sep: char) -> impl Iterator<Item = &str> {
    raw.split(sep).map(str::trim).filter(|s| !s.is_empty())
}

fn times(raw: &str) -> Result<Vec<f64>> {
    list(raw, ',').map(parse_timestamp_s).collect()
}

fn numbers<const N: usize>(parts: &[&str], what: &str) -> Result<[f64; N]> {
    let v: Vec<f64> = parts.iter().map(|p| number(p, what)).collect::<Result<_>>()?;
    v.try_into().map_err(|_| invalid(format!("{what} needs {N} numbers")))
}

fn json_num(v: &Value, key: &str) -> Result<Option<f64>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(x) => x
            .as_f64()
            .filter(|f| f.is_finite())
            .map(Some)
            .ok_or_else(|| invalid(format!("{key} must be a number"))),
    }
}

fn json_str(v: &Value, key: &str) -> Result<Option<String>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(x) => {
            x.as_str().map(|s| Some(s.to_string())).ok_or_else(|| invalid(format!("{key} must be text")))
        }
    }
}

fn json_list<'a>(v: &'a Value, key: &str) -> Result<&'a [Value]> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(&[]),
        Some(x) => x.as_array().map(Vec::as_slice).ok_or_else(|| invalid(format!("{key} must be a list"))),
    }
}

fn json_nums<const N: usize>(v: &Value, what: &str) -> Result<[f64; N]> {
    let got: Option<Vec<f64>> = v.as_array().and_then(|a| a.iter().map(Value::as_f64).collect());
    got.and_then(|g| g.try_into().ok()).ok_or_else(|| invalid(format!("{what} must be {N} numbers")))
}

fn json_times(v: &Value, key: &str) -> Result<Vec<f64>> {
    json_list(v, key)?
        .iter()
        .map(|t| t.as_f64().filter(|t| *t >= 0.0).ok_or_else(|| invalid(format!("{key} must list seconds"))))
        .collect()
}

fn json_size(v: &Value) -> Result<Option<(f64, f64)>> {
    let Some(s) = v.get("size") else { return Ok(None) };
    let [w, h] = json_nums::<2>(s, "size")?;
    if w > 0.0 && h > 0.0 {
        Ok(Some((w, h)))
    } else {
        Err(invalid("size must be positive"))
    }
}

/// `[ID=]AT,X,Y,W,H`
fn parse_target(raw: &str, n: usize) -> Result<(String, f64, Rect)> {
    let (id, body) = match raw.split_once('=') {
        Some((id, body)) => (id.trim().to_string(), body),
        None => (format!("target-{n}"), raw),
    };
    let parts: Vec<&str> = list(body, ',').collect();
    let Some((at, rest)) = parts.split_first() else {
        return Err(invalid("--target needs [ID=]AT,X,Y,W,H"));
    };
    Ok((id, parse_timestamp_s(at)?, Rect { px: numbers(rest, "--target X,Y,W,H")?, size: None }))
}

impl Request {
    pub(super) fn parse(flags: &Flags) -> Result<Self> {
        let out = flag(flags, "out")?.ok_or_else(|| invalid("sight grab: give --out <dir>"))?;
        let mut r = Request {
            out: PathBuf::from(out),
            capture: None,
            route: None,
            prefix: flag(flags, "prefix")?.map(String::from),
            offset: 0.0,
            from: None,
            to: None,
            every: None,
            max_height: parse_res_height(flag(flags, "res")?)?,
            options: Options::default(),
            focal_px: None,
            targets: vec![],
            masks: vec![],
        };
        if let Some(spec) = flag(flags, "spec")? {
            let doc = read_json(Path::new(spec))?.ok_or_else(|| invalid(format!("spec {spec} not found")))?;
            r.read_spec(&doc).map_err(|e| e.context(spec))?;
        }
        r.read_flags(flags)?;
        if let (Some(a), Some(b)) = (r.from, r.to) {
            if b <= a {
                return Err(invalid(format!("--end ({b:.2}s) must be after --start ({a:.2}s)")));
            }
        }
        if r.every.is_some_and(|e| e <= 0.0) {
            return Err(invalid("--every must be positive"));
        }
        if r.options.max_frames >= 2 && flag(flags, "min-frames")?.is_none() {
            r.options.min_frames = r.options.min_frames.min(r.options.max_frames);
        }
        r.options.validate()?;
        Ok(r)
    }

    /// A capture spec: `from`, `to`, `keyframes`, `review`, `masks`, `route`, `id`,
    /// and selection settings under `settings`.
    fn read_spec(&mut self, doc: &Value) -> Result<()> {
        if !doc.is_object() {
            return Err(invalid("spec must be a JSON object"));
        }
        self.capture = json_str(doc, "id")?;
        self.route = json_str(doc, "route")?;
        if let Some(route) = self.route.as_deref().filter(|r| !matches!(*r, "multi-view" | "few-view")) {
            return Err(invalid(format!("route \"{route}\" is not multi-view or few-view")));
        }
        self.from = json_num(doc, "from")?;
        self.to = json_num(doc, "to")?;
        self.options.review = json_times(doc, "review")?;
        if doc.get("keyframes").is_some() {
            self.options.keep = json_times(doc, "keyframes")?;
            self.options.only_keep = true;
        }
        let empty = Value::Null;
        let s = doc.get("settings").unwrap_or(&empty);
        let size = json_size(s)?;
        for m in json_list(doc, "masks")? {
            self.masks.push(Rect { px: json_nums(m, "mask")?, size });
        }
        self.offset = json_num(s, "offsetS")?.unwrap_or(0.0);
        self.every = json_num(s, "everyS")?;
        self.focal_px = json_num(s, "focalPx")?.map(|f| (f, size));
        if let Some(v) = json_num(s, "parallaxDeg")? {
            self.options.parallax_deg = v;
        }
        if let Some(v) = json_num(s, "minOverlap")? {
            self.options.min_overlap = v;
        }
        if let Some(v) = json_num(s, "minFrames")? {
            self.options.min_frames = count(v, "minFrames")?;
        }
        if let Some(v) = json_num(s, "maxFrames")? {
            self.options.max_frames = count(v, "maxFrames")?;
        }
        self.options.keep.extend(json_times(s, "keep")?);
        for (i, t) in json_list(s, "targets")?.iter().enumerate() {
            let id = json_str(t, "id")?.unwrap_or_else(|| format!("target-{}", i + 1));
            let at = json_num(t, "at")?.ok_or_else(|| invalid(format!("target {id} needs at")))?;
            let px = json_nums(&t["rect"], &format!("target {id} rect"))?;
            self.targets.push((id, at, Rect { px, size: json_size(t)?.or(size) }));
        }
        Ok(())
    }

    fn read_flags(&mut self, flags: &Flags) -> Result<()> {
        let time = |k: &str| flag(flags, k)?.map(parse_timestamp_s).transpose();
        let num = |k: &str| flag(flags, k)?.map(|v| number(v, &format!("--{k}"))).transpose();
        if let Some(v) = time("offset")? {
            self.offset = v;
        }
        self.from = time("start")?.or(self.from);
        self.to = time("end")?.or(self.to);
        self.every = num("every")?.or(self.every);
        if let Some(v) = num("focal")? {
            self.focal_px = Some((v, None));
        }
        self.options.parallax_deg = num("parallax")?.unwrap_or(self.options.parallax_deg);
        self.options.min_overlap = num("overlap")?.unwrap_or(self.options.min_overlap);
        if let Some(v) = num("min-frames")? {
            self.options.min_frames = count(v, "--min-frames")?;
        }
        if let Some(v) = num("max-frames")? {
            self.options.max_frames = count(v, "--max-frames")?;
        }
        if let Some(v) = flag(flags, "at")? {
            self.options.keep.extend(times(v)?);
        }
        if let Some(v) = flag(flags, "review")? {
            self.options.review.extend(times(v)?);
        }
        for t in list(flag(flags, "target")?.unwrap_or(""), ';') {
            let n = self.targets.len() + 1;
            self.targets.push(parse_target(t, n)?);
        }
        for m in list(flag(flags, "mask")?.unwrap_or(""), ';') {
            let parts: Vec<&str> = list(m, ',').collect();
            self.masks.push(Rect { px: numbers(&parts, "--mask X,Y,W,H")?, size: None });
        }
        Ok(())
    }

    /// Seconds between analysed frames of this kind of source.
    pub(super) fn interval(&self, movie: bool) -> Option<f64> {
        self.every.or(movie.then_some(DEFAULT_EVERY))
    }

    /// Selection options with pixels turned into shares of a frame of `size`.
    pub(super) fn options(&self, size: (usize, usize)) -> Result<Options> {
        let mut o = self.options.clone();
        o.focal = self.focal_px.map(|(f, s)| f / s.map_or(size.0 as f64, |s| s.0));
        o.targets = self
            .targets
            .iter()
            .map(|(id, at, r)| Target { id: id.clone(), at: *at, rect: r.shares(size) })
            .collect();
        o.masks = self.masks.iter().map(|m| m.shares(size)).collect();
        o.validate()?;
        Ok(o)
    }
}
