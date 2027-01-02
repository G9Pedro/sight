//! Write one reconstruction packet per shot and the `keyframes.json` manifest.

use super::request::Request;
use super::source::Source;
use super::{invalid, Options, Shot};
use crate::error::Result;
use crate::image::save_png;
use crate::ingest::sanitize;
use crate::json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::{Component, Path, PathBuf};

pub(super) const MANIFEST: &str = "keyframes.json";
/// Arc around the content that supports a multi-view solve.
const MULTI_VIEW_ARC_DEG: f64 = 30.0;

fn round(v: f64, digits: i32) -> f64 {
    let k = 10f64.powi(digits);
    (v * k).round() / k + 0.0
}

fn make_dir(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(|e| crate::Error::io(dir, e))
}

fn write_json(path: &Path, v: &Value) -> Result<()> {
    std::fs::write(path, crate::json::to_string_pretty(v)?).map_err(|e| crate::Error::io(path, e))
}

fn inside(rel: &str) -> bool {
    !rel.is_empty() && Path::new(rel).components().all(|c| matches!(c, Component::Normal(_)))
}

/// Remove what an earlier run wrote here, so that no stale frame joins a packet.
pub(super) fn clear_previous(out: &Path) -> Result<()> {
    let manifest = out.join(MANIFEST);
    let Some(doc) = crate::ingest::read_json(&manifest)? else { return Ok(()) };
    for shot in doc["shots"].as_array().into_iter().flatten() {
        let files = ["frames", "review"].iter().flat_map(|k| shot[*k].as_array().into_iter().flatten());
        let mut dirs = HashSet::new();
        for rel in files.filter_map(|f| f["file"].as_str()).filter(|r| inside(r)) {
            let path = out.join(rel);
            let _ = std::fs::remove_file(&path);
            dirs.extend(path.parent().map(Path::to_path_buf));
        }
        for d in dirs {
            let _ = std::fs::remove_dir(d);
        }
        if let Some(rel) = shot["packet"].as_str().filter(|r| inside(r)) {
            let _ = std::fs::remove_file(out.join(rel).join("inputs.json"));
            let _ = std::fs::remove_dir(out.join(rel));
        }
    }
    std::fs::remove_file(&manifest).map_err(|e| crate::Error::io(&manifest, e))
}

/// Stable frame id: the source's own, or the frame's time in milliseconds.
fn frame_id(src: &Source, prefix: &str, e: usize, taken: &mut HashSet<String>) -> String {
    let base = match src.given_id(e) {
        Some(id) => id.to_string(),
        None => format!("{prefix}-t{:08}", (src.entries[e].at * 1000.0).round() as u64),
    };
    let mut id = base.clone();
    let mut k = 2;
    while !taken.insert(sanitize(&id)) {
        id = format!("{base}-{k}");
        k += 1;
    }
    id
}

struct Written {
    id: String,
    at: f64,
    /// Path inside the packet.
    rel: String,
    sharpness: f64,
    size: (usize, usize),
}

/// Frames of one packet with their source entries.
type Files = Vec<(usize, Written)>;

impl Written {
    fn keyframe(&self, packet: &str) -> Value {
        json!({
            "id": self.id,
            "at": self.at,
            "width": self.size.0,
            "height": self.size.1,
            "file": format!("{packet}/{}", self.rel),
            "sharpness": round(self.sharpness, 2),
        })
    }
}

pub(super) struct Run<'a> {
    pub source: &'a str,
    pub request: &'a Request,
    pub options: &'a Options,
    /// Source entry of each sample.
    pub picks: &'a [usize],
    pub sharpness: Vec<f64>,
    pub shots: &'a [Shot],
}

impl Run<'_> {
    fn packet_names(&self, prefix: &str) -> Vec<String> {
        let mut taken = HashSet::new();
        self.shots
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let base = match &s.target {
                    Some(t) => sanitize(t),
                    None => format!("{prefix}-s{:02}", i + 1),
                };
                let mut name = base.clone();
                let mut k = 2;
                while !taken.insert(name.to_ascii_lowercase()) {
                    name = format!("{base}-{k}");
                    k += 1;
                }
                name
            })
            .collect()
    }

    fn plan(&self, src: &Source, prefix: &str, shot: &Shot) -> (Files, Files) {
        let mut taken = HashSet::new();
        let mut one = |sample: usize, dir: &str| {
            let e = self.picks[sample];
            let id = frame_id(src, prefix, e, &mut taken);
            let ext = match (src.still(e), self.request.max_height) {
                (Some(p), None) => p.extension().map_or("png".into(), |x| x.to_string_lossy().to_lowercase()),
                _ => "png".into(),
            };
            let rel = format!("{dir}/{}.{ext}", sanitize(&id));
            (
                e,
                Written {
                    id,
                    at: round(src.entries[e].at, 6),
                    rel,
                    sharpness: self.sharpness[sample],
                    size: (0, 0),
                },
            )
        };
        let keys = shot.keyframes.iter().map(|k| one(k.sample, "frames")).collect();
        let review = shot.review.iter().map(|&s| one(s, "review")).collect();
        (keys, review)
    }

    /// Decode every chosen frame once and store it in each packet that uses it.
    fn store(
        &self,
        src: &mut Source,
        jobs: &BTreeMap<usize, Vec<PathBuf>>,
    ) -> Result<BTreeMap<usize, (usize, usize)>> {
        let picks: Vec<usize> = jobs.keys().copied().collect();
        if self.request.max_height.is_none() && !src.is_movie() {
            let mut sizes = BTreeMap::new();
            for e in picks {
                let from = src.still(e).ok_or_else(|| invalid("missing source frame"))?;
                for to in &jobs[&e] {
                    std::fs::copy(from, to).map_err(|err| crate::Error::io(to, err))?;
                }
                let img = crate::image::load(&from.to_string_lossy())?;
                sizes.insert(e, (img.w, img.h));
            }
            return Ok(sizes);
        }
        let sizes = src.frames(&picks, self.request.max_height, |e, img| {
            let (first, rest) = jobs[&e].split_first().ok_or_else(|| invalid("frame has no destination"))?;
            save_png(&img, &first.to_string_lossy())?;
            for to in rest {
                std::fs::copy(first, to).map_err(|err| crate::Error::io(to, err))?;
            }
            Ok((e, (img.w, img.h)))
        })?;
        Ok(sizes.into_iter().collect())
    }

    pub(super) fn write(&self, src: &mut Source, warnings: Vec<String>) -> Result<Value> {
        let out = &self.request.out;
        let stem = Path::new(self.source).file_stem().map(|s| s.to_string_lossy().into_owned());
        let prefix = sanitize(
            self.request
                .prefix
                .as_deref()
                .or(self.request.capture.as_deref())
                .or(stem.as_deref())
                .unwrap_or(""),
        );
        let names = self.packet_names(&prefix);
        let mut plans: Vec<_> = self.shots.iter().map(|s| self.plan(src, &prefix, s)).collect();
        clear_previous(out)?;
        let mut jobs: BTreeMap<usize, Vec<PathBuf>> = BTreeMap::new();
        for ((keys, review), name) in plans.iter().zip(&names) {
            let dir = out.join(name);
            if dir.join("inputs.json").exists() || dir.join("frames").exists() {
                return Err(invalid(format!("{} already holds frames; choose another --out", dir.display())));
            }
            for (e, w) in keys.iter().chain(review) {
                jobs.entry(*e).or_default().push(dir.join(&w.rel));
            }
        }
        for path in jobs.values().flatten() {
            make_dir(path.parent().unwrap_or(out))?;
        }
        let sizes = self.store(src, &jobs)?;
        let mut shots = vec![];
        for ((shot, name), (keys, review)) in self.shots.iter().zip(&names).zip(&mut plans) {
            for (e, w) in keys.iter_mut().chain(review.iter_mut()) {
                w.size = sizes[e];
            }
            let listed: Vec<Value> = keys
                .iter()
                .map(|(_, w)| json!({"id": w.id, "file": w.rel, "timestampS": w.at, "take": name}))
                .collect();
            write_json(
                &out.join(name).join("inputs.json"),
                &json!({"source": self.source, "frames": listed}),
            )?;
            shots.push(self.describe(src, shot, name, keys, review));
        }
        let mut doc = json!({
            "source": self.source,
            "offsetS": self.request.offset,
            "from": src.entries.first().map(|e| round(e.at, 6)),
            "to": src.entries.last().map(|e| round(e.at, 6)),
            "sampled": self.picks.len(),
            "spacing": {
                "parallaxDeg": self.options.parallax_deg,
                "minOverlap": self.options.min_overlap,
                "minFrames": self.options.min_frames,
                "maxFrames": self.options.max_frames,
            },
            "shots": shots,
            "warnings": warnings,
        });
        if let Some(c) = &self.request.capture {
            doc["capture"] = json!(c);
        }
        write_json(&out.join(MANIFEST), &doc)?;
        Ok(doc)
    }

    fn describe(
        &self,
        src: &Source,
        shot: &Shot,
        name: &str,
        keys: &[(usize, Written)],
        review: &[(usize, Written)],
    ) -> Value {
        let (w, h) = keys.first().map_or(src.size, |k| k.1.size);
        let at = |s: usize| round(src.entries[self.picks[s]].at, 6);
        let route = self.request.route.as_deref().unwrap_or(if shot.arc_deg >= MULTI_VIEW_ARC_DEG {
            "multi-view"
        } else {
            "few-view"
        });
        let steps: Vec<Value> = shot
            .keyframes
            .iter()
            .zip(keys)
            .map(|(k, (_, f))| {
                let mut step = json!({
                    "frame": f.id,
                    "reason": k.reason.as_str(),
                    "overlap": round(k.overlap, 3),
                    "parallaxDeg": round(k.parallax_deg, 2),
                });
                if let Some(r) = k.region {
                    let (w, h) = (f.size.0 as f64, f.size.1 as f64);
                    step["region"] = json!([
                        round(r[0] * w, 1),
                        round(r[1] * h, 1),
                        round(r[2] * w, 1),
                        round(r[3] * h, 1)
                    ]);
                }
                step
            })
            .collect();
        let mut v = json!({"id": name});
        if let Some(t) = &shot.target {
            v["target"] = json!(t);
        }
        v["from"] = json!(at(shot.first));
        v["to"] = json!(at(shot.last));
        v["route"] = json!(route);
        v["frames"] = json!(keys.iter().map(|(_, f)| f.keyframe(name)).collect::<Vec<_>>());
        v["review"] = json!(review.iter().map(|(_, f)| f.keyframe(name)).collect::<Vec<_>>());
        v["arcDeg"] = json!(round(shot.arc_deg, 2));
        v["parallax"] = json!(round(shot.parallax, 5));
        v["notes"] = json!(shot.notes);
        v["steps"] = json!(steps);
        v["focal"] = json!({
            "px": round(shot.focal * w as f64, 1),
            "size": [w, h],
            "source": shot.focal_source.as_str(),
        });
        v["packet"] = json!(name);
        v
    }
}
