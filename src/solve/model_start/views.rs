//! Pair scene views with model cameras and convert those cameras.
use crate::auto::export::{self, Lens, ModelDocument};
use crate::auto_types::qxyzw_to_rot_c2w;
use crate::ba::{distort, undistort_aspect};
use crate::error::Result as R;
use crate::geom::*;
use crate::json::IndexMap;
use crate::problem::Compiled;
use crate::scene::ViewSpec;
use std::collections::HashMap;
use std::iter::once;

/// Largest gap in seconds between a view's `t` and a camera's `at`.
const TIME_TOLERANCE: f64 = 0.02;
/// Largest relative difference in aspect between a view and its lens.
const ASPECT_TOLERANCE: f64 = 0.01;

/// A model camera seen through the pixels of one scene view.
#[derive(Clone, Debug)]
pub(super) struct ModelView {
    pub r: M3,
    pub center: V3,
    lens: [f64; 7],
    aspect: f64,
    /// View pixels per lens pixel.
    scale: V2,
}

/// Frame ids `sight auto` may have given the image at `path`.
fn image_ids(path: &str) -> Vec<String> {
    let path = path.replace('\\', "/");
    let mut parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty() && *p != "." && *p != "..").collect();
    let Some(file) = parts.pop() else { return vec![] };
    let stem = match file.rfind('.') {
        Some(i) if i > 0 => &file[..i],
        _ => file,
    };
    let mut ids = vec![stem.to_string(), file.to_string()];
    let mut nested = stem.to_string();
    for dir in parts.iter().rev() {
        nested = format!("{dir}-{nested}");
        ids.push(nested.clone());
    }
    ids
}

fn by_name(index: &HashMap<&str, usize>, name: &str, spec: &ViewSpec) -> Option<usize> {
    let ids = spec.frame.as_deref().map(image_ids).unwrap_or_default();
    once(name).chain(ids.iter().map(String::as_str)).find_map(|id| index.get(id).copied())
}

fn by_time(doc: &ModelDocument, t: f64) -> Option<usize> {
    let mut near = doc
        .cameras
        .iter()
        .enumerate()
        .filter(|(_, cam)| cam.at.is_some_and(|at| (at - t).abs() <= TIME_TOLERANCE));
    let (i, _) = near.next()?;
    near.next().is_none().then_some(i)
}

/// The views of a scene, in order.
pub(super) struct Views<'a> {
    pub views: Vec<&'a String>,
    pub specs: Vec<&'a ViewSpec>,
    pub sizes: Vec<[f64; 2]>,
}

impl<'a> Views<'a> {
    pub fn of(c: &'a Compiled) -> Self {
        Self { views: c.views.iter().collect(), specs: c.specs.iter().collect(), sizes: c.sizes.clone() }
    }
}

/// Index of the model camera of each view.
pub(super) fn pair(
    c: &Views,
    doc: &ModelDocument,
    frames: &IndexMap<String, String>,
) -> R<Vec<Option<usize>>> {
    let mut index = HashMap::new();
    for (i, cam) in doc.cameras.iter().enumerate() {
        if index.insert(cam.frame.as_str(), i).is_some() {
            return Err(format!("frame \"{}\" appears twice", cam.frame).into());
        }
    }
    if let Some(view) = frames.keys().find(|v| !c.views.contains(v)) {
        return Err(format!("frames names view \"{view}\", which the scene does not have").into());
    }
    let mut out = vec![None; c.views.len()];
    let mut taken: HashMap<usize, usize> = HashMap::new();
    for (v, name) in c.views.iter().enumerate() {
        if let Some(frame) = frames.get(name.as_str()) {
            let i = *index
                .get(frame.as_str())
                .ok_or_else(|| format!("no camera for frame \"{frame}\" (given for view \"{name}\")"))?;
            if let Some(other) = taken.insert(i, v) {
                return Err(
                    format!("views \"{}\" and \"{name}\" share frame \"{frame}\"", c.views[other]).into()
                );
            }
            out[v] = Some(i);
        }
    }
    for pass in 0..2 {
        for v in 0..c.views.len() {
            if out[v].is_some() {
                continue;
            }
            let found = if pass == 0 {
                by_name(&index, c.views[v], c.specs[v])
            } else {
                c.specs[v].t.and_then(|t| by_time(doc, t))
            };
            if let Some(i) = found.filter(|i| !taken.contains_key(i)) {
                taken.insert(i, v);
                out[v] = Some(i);
            }
        }
    }
    if out.iter().all(Option::is_none) {
        let some: Vec<&str> = doc.cameras.iter().take(3).map(|k| k.frame.as_str()).collect();
        return Err(format!(
            "no view matches a camera (model frames include {}): name views after frames or map them in \"model\": {{\"path\", \"frames\"}}",
            some.join(", ")
        )
        .into());
    }
    Ok(out)
}

pub(super) fn valid_pose(cam: &export::Camera) -> bool {
    let q: f64 = cam.quat.iter().map(|x| x * x).sum();
    cam.center.iter().all(|x| x.is_finite()) && q.is_finite() && (q - 1.0).abs() < 0.01
}

fn valid_lens(l: &Lens) -> bool {
    l.width > 0
        && l.height > 0
        && l.fx > 0.0
        && l.fy > 0.0
        && [l.fx, l.fy, l.cx, l.cy, l.k1, l.k2, l.p1, l.p2].iter().all(|x| x.is_finite())
}

pub(super) fn convert(c: &Views, doc: &ModelDocument, pairs: &[Option<usize>]) -> R<Vec<Option<ModelView>>> {
    let lenses: HashMap<&str, &Lens> = doc.lenses.iter().map(|l| (l.id.as_str(), l)).collect();
    let mut out = Vec::with_capacity(pairs.len());
    for (v, pair) in pairs.iter().enumerate() {
        let Some(cam) = pair.and_then(|i| doc.cameras.get(i)) else {
            out.push(None);
            continue;
        };
        let lens = lenses
            .get(cam.lens.as_str())
            .filter(|l| valid_lens(l))
            .ok_or_else(|| format!("frame \"{}\" has no valid lens \"{}\"", cam.frame, cam.lens))?;
        if !valid_pose(cam) {
            return Err(format!("frame \"{}\" has an invalid pose", cam.frame).into());
        }
        let [w, h] = c.sizes[v];
        let scale = [w / lens.width as f64, h / lens.height as f64];
        if !(scale[0] > 0.0 && scale[1] > 0.0) || (scale[0] / scale[1] - 1.0).abs() > ASPECT_TOLERANCE {
            return Err(format!(
                "view \"{}\" is {w}x{h} but frame \"{}\" is {}x{}",
                c.views[v], cam.frame, lens.width, lens.height
            )
            .into());
        }
        out.push(Some(ModelView {
            r: tr3(&qxyzw_to_rot_c2w(&cam.quat)),
            center: cam.center,
            lens: [lens.fx, lens.cx, lens.cy, lens.k1, lens.k2, lens.p1, lens.p2],
            aspect: lens.fy / lens.fx,
            scale,
        }));
    }
    Ok(out)
}

impl ModelView {
    /// World direction through a view pixel.
    pub fn ray(&self, q: &V2) -> V3 {
        let px = [(q[0] + 0.5) / self.scale[0] - 0.5, (q[1] + 0.5) / self.scale[1] - 0.5];
        let [x, y] = undistort_aspect(&self.lens, self.aspect, px);
        unit(&mv3(&tr3(&self.r), &[x, y, 1.0]))
    }

    fn focal(&self) -> f64 {
        self.lens[0] * (self.scale[0] * self.scale[1] * self.aspect).sqrt()
    }

    /// The solver's `k1` that best follows this lens's radial distortion.
    fn radial(&self, half_diag: f64) -> f64 {
        let f = self.focal();
        let (mut num, mut den) = (0.0, 0.0);
        for i in 1..=8 {
            let ideal = i as f64 / 8.0;
            let [u, _] =
                distort(&[f, 0.0, 0.0, self.lens[3], self.lens[4], 0.0, 0.0], ideal * half_diag / f, 0.0);
            let seen = u * f / half_diag;
            if seen > 1e-9 && seen.is_finite() {
                // ideal = seen (1 + k1 seen^2)
                let g = seen * seen * seen;
                num += g * (ideal - seen);
                den += g * g;
            }
        }
        if den > 0.0 {
            num / den
        } else {
            0.0
        }
    }

    /// The same camera in the solver's terms.
    pub fn camera(&self, c: &Compiled, v: usize) -> Camera {
        let [w, h] = c.sizes[v];
        let k1 = if c.k1[v].is_some() && c.k1_fixed[v] == 0.0 {
            self.radial((w / 2.0).hypot(h / 2.0))
        } else {
            c.k1_fixed[v]
        };
        Camera {
            f: self.focal(),
            cx: (self.lens[1] + 0.5) * self.scale[0] - 0.5,
            cy: (self.lens[2] + 0.5) * self.scale[1] - 0.5,
            r: self.r,
            t: mv3(&self.r, &self.center).map(|x| -x),
            k1,
        }
    }
}
