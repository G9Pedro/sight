//! Turns control items and their picks into factors, and records what cannot be used.
use super::factor::{edge_of, Edge, Factor, Seen};
use super::input::{Control, ControlItem, Evidence, Kind, Pick};
use super::math::{diag3, direction, dist, mean, median, median3, spread, widest};
use super::model::CameraModel;
use super::observe::MAX_MISS;
use super::observe::{locate_robust, mean_dir, meet, Fix, Index, Located, Sighting};
use crate::geom::{add, dot, sub, V3};

/// Shortest plumb edge, in pixels, that says anything about tilt.
const MIN_EDGE_PX: f64 = 20.;

#[derive(Clone, Debug)]
pub(super) struct Item {
    pub id: String,
    pub group: String,
    pub kind: Kind,
    pub factor: Factor,
    /// Picks kept for each located point, in the order of `factor.located()`.
    pub picks: Vec<Vec<Sighting>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rejection {
    pub control: String,
    pub kind: Kind,
    pub group: String,
    /// Stable code: `unobserved`, `inconsistentPicks`, `noDepth`, `degenerate`, `unusable`, `outlier`.
    pub code: &'static str,
    pub reason: String,
}

/// A single pick or plane sample left out of an item that was otherwise used.
#[derive(Clone, Debug, PartialEq)]
pub struct Ignored {
    pub control: String,
    pub reason: String,
}

pub(super) struct Gathered {
    pub items: Vec<Item>,
    pub rejected: Vec<Rejection>,
    pub ignored: Vec<Ignored>,
    /// Middle of the evidence in the solve frame.
    pub focus: V3,
    pub parallax_deg: f64,
}

type Why = (&'static str, String);

impl Rejection {
    pub(super) fn of(id: &str, kind: Kind, group: &str, code: &'static str, reason: String) -> Self {
        Rejection { control: id.into(), kind, group: group.into(), code, reason }
    }
}

struct Collector<'a> {
    index: Index<'a>,
    ignored: Vec<Ignored>,
    current: String,
    kept: Vec<Vec<Sighting>>,
}

struct Found {
    seen: Vec<Sighting>,
    fix: Fix,
}

impl Collector<'_> {
    fn ignore(&mut self, reason: String) {
        self.ignored.push(Ignored { control: self.current.clone(), reason });
    }

    fn sightings(&mut self, picks: &[Pick], one_per_frame: bool) -> Result<Vec<Sighting>, Why> {
        let mut out: Vec<Sighting> = Vec::new();
        let mut first_problem = None;
        for p in picks {
            let problem = match self.index.sight(p) {
                Ok(None) => continue,
                Ok(Some(s)) if one_per_frame && out.iter().any(|q| q.view == s.view) => {
                    format!("second pick on frame {} ignored", self.index.view(s.view).frame)
                }
                Ok(Some(s)) => {
                    out.push(s);
                    continue;
                }
                Err(e) => e,
            };
            first_problem.get_or_insert_with(|| problem.clone());
            self.ignore(problem);
        }
        if out.is_empty() {
            let why = first_problem.unwrap_or_else(|| "every pick belongs to another capture".into());
            return Err(("unobserved", why));
        }
        out.sort_by_key(|s| s.view);
        Ok(out)
    }

    fn find(&mut self, picks: &[Pick]) -> Result<Found, Why> {
        let seen = self.sightings(picks, true)?;
        let (fix, kept, dropped) = locate_robust(&self.index, &seen);
        self.ignore_strays(&dropped);
        Ok(Found { seen: kept, fix })
    }

    fn ignore_strays(&mut self, dropped: &[Sighting]) {
        for d in dropped {
            let why =
                format!("pick on frame {} disagrees with the other picks", self.index.view(d.view).frame);
            self.ignore(why);
        }
    }

    fn located(&mut self, picks: &[Pick]) -> Result<Located, Why> {
        let found = self.find(picks)?;
        let point = settled(found.fix)?.ok_or_else(no_depth)?;
        self.kept.push(found.seen);
        Ok(point)
    }

    fn factor(&mut self, e: &Evidence) -> Result<Factor, Why> {
        match e {
            Evidence::Point { at, sigma_h, sigma_v, plan_only, seen } => {
                let found = self.find(seen)?;
                let seen = match settled(found.fix)? {
                    Some(point) => {
                        let seen = Seen::At {
                            point,
                            dir: mean_dir(&found.seen),
                            range: median(found.seen.iter().map(|s| dist(&s.origin, &point.at)).collect()),
                        };
                        self.kept.push(found.seen);
                        seen
                    }
                    None => Seen::Rays(found.seen),
                };
                let (h, v) = (sigma_h * sigma_h, sigma_v * sigma_v);
                Ok(Factor::Point { seen, at: *at, cov: diag3([h, h, v]), plan_only: *plan_only })
            }
            Evidence::Plane { origin, normal, sigma_m, polygon, seen } => {
                let mut samples = Vec::new();
                let mut last = None;
                for (i, s) in seen.iter().enumerate() {
                    match self.located(s) {
                        Ok(p) => samples.push(p),
                        Err(why) => {
                            self.ignore(format!("sample {i}: {}", why.1));
                            last = Some(why);
                        }
                    }
                }
                if samples.is_empty() {
                    return Err(last.unwrap_or_else(no_depth));
                }
                Ok(Factor::Plane {
                    samples,
                    origin: *origin,
                    normal: *normal,
                    sigma: *sigma_m,
                    polygon: polygon.clone(),
                })
            }
            Evidence::ScaleBar { length_m, sigma_m, a, b } => {
                let (a, b) = (self.located(a)?, self.located(b)?);
                if dist(&a.at, &b.at) <= 0. {
                    return Err(("degenerate", "both ends are the same point".into()));
                }
                Ok(Factor::Bar { a, b, length: *length_m, sigma: *sigma_m })
            }
            Evidence::Plumb { sigma_rad, bottom, top } => self.plumb(*sigma_rad, bottom, top),
            Evidence::Horizon { sigma_rad, level_z, seen } => Ok(Factor::Horizon {
                rays: self.sightings(seen, false)?,
                level_z: *level_z,
                sigma: *sigma_rad,
            }),
        }
    }

    fn plumb(&mut self, sigma: f64, bottom: &[Pick], top: &[Pick]) -> Result<Factor, Why> {
        let (a, b) = (self.sightings(bottom, true)?, self.sightings(top, true)?);
        let (lo, lo_kept, lo_strays) = locate_robust(&self.index, &a);
        let (hi, hi_kept, hi_strays) = locate_robust(&self.index, &b);
        if let (Ok(Some(bottom)), Ok(Some(top))) = (settled(lo), settled(hi)) {
            if dist(&bottom.at, &top.at) > 0. {
                self.ignore_strays(&lo_strays);
                self.ignore_strays(&hi_strays);
                self.kept.extend([lo_kept, hi_kept]);
                return Ok(Factor::Plumb { bottom, top, sigma });
            }
        }
        // Picks along an edge need not mark the same two points in every frame.
        let edges: Vec<Edge> = a
            .iter()
            .filter_map(|lo| {
                let hi = b.iter().find(|hi| hi.view == lo.view)?;
                let len = (hi.px[0] - lo.px[0]).hypot(hi.px[1] - lo.px[1]);
                (len >= MIN_EDGE_PX).then(|| edge_of(lo, hi)).flatten()
            })
            .collect();
        if edges.is_empty() {
            return Err((
                "noDepth",
                format!("its ends are neither located nor seen {MIN_EDGE_PX} px apart in one frame"),
            ));
        }
        Ok(Factor::Edges { edges, sigma })
    }
}

fn no_depth() -> Why {
    ("noDepth", "its picks have too little parallax to locate it".into())
}

fn settled(fix: Fix) -> Result<Option<Located>, Why> {
    match fix {
        Fix::Located { miss, .. } if miss > MAX_MISS => {
            Err(("inconsistentPicks", format!("its picks disagree by {miss:.1} sigma")))
        }
        Fix::Located { point, .. } => Ok(Some(point)),
        Fix::Loose => Ok(None),
        Fix::Diverging => Err(("inconsistentPicks", "its picks do not meet in front of the cameras".into())),
    }
}

fn reject(c: &ControlItem, (code, reason): Why) -> Rejection {
    Rejection::of(&c.id, c.kind(), &c.group, code, reason)
}

pub(super) fn gather(model: &CameraModel, control: &Control) -> Gathered {
    let mut c = Collector {
        index: Index::new(model, &control.settings, control.capture.as_deref()),
        ignored: vec![],
        current: String::new(),
        kept: vec![],
    };
    let (mut items, mut rejected) = (vec![], vec![]);
    for item in &control.items {
        c.current = item.id.clone();
        let mark = c.ignored.len();
        c.kept.clear();
        match c.factor(&item.evidence) {
            Ok(factor) => items.push(Item {
                id: item.id.clone(),
                group: item.group.clone(),
                kind: item.kind(),
                factor,
                picks: std::mem::take(&mut c.kept),
            }),
            Err(why) => {
                c.ignored.truncate(mark);
                rejected.push(reject(item, why));
            }
        }
    }
    let located: Vec<V3> = items.iter().flat_map(|i| i.factor.located()).map(|p| p.at).collect();
    let focus = if located.is_empty() { scene_focus(model) } else { median3(&located) };
    let dirs: Vec<V3> =
        spread(&model.views, 200).iter().filter_map(|v| direction(&sub(&v.center, &focus))).collect();
    Gathered { items, rejected, ignored: c.ignored, focus, parallax_deg: widest(&dirs).to_degrees() }
}

fn scene_focus(model: &CameraModel) -> V3 {
    let ahead = |p: &V3| {
        model.views.iter().filter(|v| dot(&sub(p, &v.center), &v.axis()) > 0.).count() * 2 > model.views.len()
    };
    if let Some(f) = model.focus.filter(ahead) {
        return f;
    }
    let axes: Vec<(V3, V3)> = model.views.iter().map(|v| (v.center, v.axis())).collect();
    if let Some(f) = meet(axes.iter().map(|(o, d)| (o, d, 1.))).filter(ahead) {
        return f;
    }
    let centers: Vec<V3> = axes.iter().map(|a| a.0).collect();
    let mid = mean(&centers);
    let reach = centers.iter().map(|c| dist(c, &mid)).fold(0., f64::max);
    let (o, d) = axes.get(axes.len() / 2).copied().unwrap_or(([0.; 3], [0., 0., 1.]));
    add(&o, &d, if reach > 0. { 8. * reach } else { 1. })
}
