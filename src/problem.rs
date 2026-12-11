use crate::geom::*;
use crate::linalg::{solve_small, sym_eig, SchurPartition, SparseRow};
use crate::priors::Priors;
use crate::scene::*;
use indexmap::IndexMap;
use std::collections::{HashMap, HashSet};

pub const LOOSE_M: f64 = 10.0;

#[derive(Clone, Debug)]
pub struct Obs {
    pub v: usize,
    pub r: usize,
    pub q: V2,
    pub s: f64,
}
#[derive(Clone, Debug)]
pub struct Rim {
    pub v: usize,
    pub pts: Vec<V2>,
    pub ellipse: Option<Ellipse>,
    pub arc: f64,
}
#[derive(Clone, Debug)]
pub struct Circ {
    pub name: String,
    pub r: usize,
    pub rims: Vec<Rim>,
    pub diameter: Option<f64>,
    pub source: Option<String>,
    pub sigma: f64,
    pub vertical: bool,
}
#[derive(Clone, Debug)]
pub struct Level {
    pub name: String,
    pub refs: Vec<usize>,
    pub sigma: f64,
    pub z: Option<f64>,
    pub z_sigma: f64,
}
#[derive(Clone, Debug)]
pub struct Bar {
    pub name: String,
    pub a: usize,
    pub b: usize,
    pub l: f64,
    pub sigma: f64,
    pub source: String,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RectOrient {
    Any,
    Horizontal,
    Vertical,
}
#[derive(Clone, Debug)]
pub struct Rect {
    pub name: String,
    pub pts: [usize; 4],
    pub w: f64,
    pub h: f64,
    pub w_sigma: f64,
    pub h_sigma: f64,
    pub orient: RectOrient,
    pub source: String,
}
#[derive(Clone, Debug)]
pub struct Coplanar {
    pub name: String,
    pub refs: Vec<usize>,
    pub sigma: f64,
}
#[derive(Clone, Debug)]
pub struct Plane {
    pub name: String,
    pub through: usize,
    pub u0: usize,
    pub u1: usize,
    pub refs: Vec<usize>,
    pub sigma: f64,
}
#[derive(Clone, Debug)]
pub struct Pair {
    pub name: String,
    pub a: [usize; 2],
    pub b: [usize; 2],
    pub sigma: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RobustMode {
    None,
    Huber,
    Tukey,
    Auto,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Class {
    Click,
    Rim,
    Level,
    Vertical,
    Scale,
    Rect,
    Coplanar,
    Angle,
    Plane,
    Parallel,
    Equal,
    Horizon,
    Lens,
    Tilt,
    Depth,
    Gauge,
    Control,
    Datum,
}
impl Class {
    pub fn name(&self) -> &'static str {
        match self {
            Class::Click => "click",
            Class::Rim => "rim",
            Class::Level => "level",
            Class::Vertical => "vertical",
            Class::Scale => "scale",
            Class::Rect => "rect",
            Class::Coplanar => "coplanar",
            Class::Angle => "right angle",
            Class::Plane => "plane",
            Class::Parallel => "parallel",
            Class::Equal => "equal",
            Class::Horizon => "horizon",
            Class::Lens => "lens",
            Class::Tilt => "tilt",
            Class::Depth => "depth guess",
            Class::Gauge => "gauge",
            Class::Control => "map control",
            Class::Datum => "imagery shift",
        }
    }
}
#[derive(Clone, Debug)]
pub struct Label {
    pub class: Class,
    pub item: String,
}

pub struct Compiled {
    pub views: Vec<String>,
    pub specs: Vec<ViewSpec>,
    pub sizes: Vec<[f64; 2]>,
    pub refs: Vec<String>,
    pub ref_index: HashMap<String, usize>,
    pub obs: Vec<Obs>,
    pub circles: Vec<Circ>,
    pub levels: Vec<Level>,
    pub verticals: Vec<(usize, usize, f64)>,
    pub bars: Vec<Bar>,
    pub rects: Vec<Rect>,
    pub coplanar: Vec<Coplanar>,
    pub angles: Vec<[usize; 3]>,
    pub angles_3d: Vec<[usize; 3]>,
    pub angle_sigma: f64,
    pub planes: Vec<Plane>,
    pub parallel: Vec<Pair>,
    pub equal: Vec<Pair>,
    pub horizons: Vec<(usize, Vec<V2>, f64)>,
    pub held: Vec<(usize, f64, f64)>,
    pub same_lens: Vec<(usize, usize, f64)>,
    pub seen: Vec<IndexMap<usize, V2>>,
    pub datum_name: Option<String>,
    pub origin_ref: usize,
    pub datum_ref: usize,
    pub abs_z: bool,
    pub x_axis: Option<usize>,
    pub click: f64,
    pub robust: bool,
    pub robust_mode: RobustMode,
    pub controls: Vec<Ctl>,
    pub datums: Vec<(String, f64)>,
    pub geo_origin: Option<V2>,
    pub k1: Vec<Option<f64>>,
    pub k1_fixed: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct Ctl {
    pub r: usize,
    pub xy: Option<V2>,
    pub z: Option<f64>,
    pub sigma: f64,
    pub z_sigma: f64,
    pub datum: Option<usize>,
}

pub const EARTH_R: f64 = 6378137.0;

const RING: usize = 96;
const TAU: f64 = std::f64::consts::TAU;
pub const RIM_SPREAD: f64 = 0.3;

pub fn enu(origin: &V2, ll: &V2) -> V2 {
    let k = std::f64::consts::PI / 180.0;
    [(ll[0] - origin[0]) * k * EARTH_R * (origin[1] * k).cos(), (ll[1] - origin[1]) * k * EARTH_R]
}

pub fn lnglat(origin: &V2, xy: &V2) -> V2 {
    let k = std::f64::consts::PI / 180.0;
    [origin[0] + xy[0] / (k * EARTH_R * (origin[1] * k).cos()), origin[1] + xy[1] / (k * EARTH_R)]
}

type R<T> = Result<T, String>;

fn plane_normal(a: &V3, b: &V3) -> Option<V2> {
    let d = (b[0] - a[0]).hypot(b[1] - a[1]);
    if d > 1e-9 {
        Some([-(b[1] - a[1]) / d, (b[0] - a[0]) / d])
    } else {
        None
    }
}

impl Compiled {
    pub fn new(sc: &Scene, sizes: &IndexMap<String, [f64; 2]>, priors: &Priors) -> R<Compiled> {
        let click = sc.click();
        let views: Vec<String> = sc.views.keys().cloned().collect();
        if views.is_empty() {
            return Err("no views: add one with `sight view <scene> <name> --frame <png>`".into());
        }
        let vi: HashMap<&str, usize> = views.iter().enumerate().map(|(i, n)| (n.as_str(), i)).collect();
        let mut refs: Vec<String> = vec![];
        let mut ref_index: HashMap<String, usize> = HashMap::new();
        let add_ref = |n: &str, refs: &mut Vec<String>, ri: &mut HashMap<String, usize>| -> R<usize> {
            if ri.contains_key(n) {
                return Err(format!("\"{n}\" is named twice"));
            }
            ri.insert(n.to_string(), refs.len());
            refs.push(n.to_string());
            Ok(refs.len() - 1)
        };
        let mut obs = vec![];
        for (name, spec) in &sc.points {
            let r = add_ref(name, &mut refs, &mut ref_index)?;
            let sg = spec.get("sigmaPx").and_then(|v| v.as_f64()).unwrap_or(click);
            for (k, val) in spec {
                if k == "sigmaPx" || k == "snap" {
                    continue;
                }
                let v = *vi.get(k.as_str()).ok_or_else(|| format!("point \"{name}\": no view named \"{k}\" (views: {})", views.join(", ")))?;
                let a = val.as_array().filter(|a| a.len() == 2).and_then(|a| Some([a[0].as_f64()?, a[1].as_f64()?]));
                let q = a.ok_or_else(|| format!("point \"{name}\" in view \"{k}\": give [x, y]"))?;
                obs.push(Obs { v, r, q, s: sg });
            }
        }
        let mut circles = vec![];
        for (name, c) in &sc.circles {
            let r = add_ref(&format!("{name}.center"), &mut refs, &mut ref_index)?;
            ref_index.entry(name.clone()).or_insert(r);
            let mut rims = vec![];
            for (k, pts) in &c.rim {
                let v = *vi.get(k.as_str()).ok_or_else(|| format!("circle \"{name}\": no view named \"{k}\""))?;
                let ellipse = fit_ellipse(pts);
                let arc = ellipse.as_ref().map(|e| arc_covered(e, pts)).unwrap_or(0.0);
                rims.push(Rim { v, pts: pts.clone(), ellipse, arc });
            }
            if !rims.iter().any(|x| x.ellipse.is_some()) {
                return Err(format!("circle \"{name}\": give 6 or more rim points, spread round the rim, in at least one view"));
            }
            let (diameter, source, prior_sigma) = match &c.diameter {
                None => (None, None, None),
                Some(v) => {
                    let k = priors.length(v)?;
                    (Some(k.meters), Some(k.source), k.sigma)
                }
            };
            let vertical = c.orientation.as_deref().is_some_and(|o| o.eq_ignore_ascii_case("vertical"));
            circles.push(Circ { name: name.clone(), r, rims, diameter, source, sigma: c.sigma.or(prior_sigma).unwrap_or(0.05), vertical });
        }
        let n = refs.len();
        if n == 0 {
            return Err("no points or circles to fit".into());
        }
        let rf = |nm: &str, wh: &str| -> R<usize> { ref_index.get(nm).copied().ok_or_else(|| format!("{wh}: no point or circle named \"{nm}\"")) };
        let mut levels = vec![];
        for (name, spec) in &sc.level {
            let pts = spec.points();
            if pts.is_empty() {
                return Err(format!("level group \"{name}\" has no points"));
            }
            let (sigma, z, zs) = match spec {
                LevelSpec::List(_) => (None, None, None),
                LevelSpec::Full { sigma, z, z_sigma, .. } => (*sigma, *z, *z_sigma),
            };
            let refs_: R<Vec<usize>> = pts.iter().map(|p| rf(p, &format!("level group \"{name}\""))).collect();
            levels.push(Level { name: name.clone(), refs: refs_?, sigma: sigma.unwrap_or(0.03), z, z_sigma: zs.unwrap_or(1.0) });
        }
        let mut verticals = vec![];
        for v in &sc.vertical {
            let (a, b, s) = v.pair();
            verticals.push((rf(a, "vertical")?, rf(b, "vertical")?, s.unwrap_or(0.03)));
        }
        let mut bars = vec![];
        for b in &sc.bars {
            let k = priors.length(&b.length)?;
            bars.push(Bar {
                name: b.name.clone().unwrap_or_else(|| format!("{} to {}", b.a, b.b)),
                a: rf(&b.a, "bar")?,
                b: rf(&b.b, "bar")?,
                l: k.meters,
                sigma: b.sigma.unwrap_or(k.sigma.unwrap_or(0.05)),
                source: k.source,
            });
        }
        let mut rects = vec![];
        for (i, rc) in sc.rects.iter().enumerate() {
            let name = rc.name.clone().unwrap_or_else(|| format!("rect {}", i + 1));
            let pts = [
                rf(&rc.points[0], &name)?,
                rf(&rc.points[1], &name)?,
                rf(&rc.points[2], &name)?,
                rf(&rc.points[3], &name)?,
            ];
            let kw = priors.length(&rc.width)?;
            let kh = priors.length(&rc.height)?;
            let orient = match rc.orientation.as_deref().map(|s| s.to_ascii_lowercase()).as_deref() {
                Some("horizontal" | "level") => RectOrient::Horizontal,
                Some("vertical" | "wall") => RectOrient::Vertical,
                _ => RectOrient::Any,
            };
            rects.push(Rect {
                name,
                pts,
                w: kw.meters,
                h: kh.meters,
                w_sigma: rc.sigma.or(kw.sigma).unwrap_or(0.01),
                h_sigma: rc.sigma.or(kh.sigma).unwrap_or(0.01),
                orient,
                source: format!("{} x {}", kw.source, kh.source),
            });
        }
        let mut coplanar = vec![];
        for (i, cp) in sc.coplanar.iter().enumerate() {
            let name = cp.name.clone().unwrap_or_else(|| format!("coplanar {}", i + 1));
            if cp.points.len() < 4 {
                return Err(format!("{name}: give 4 or more points"));
            }
            let rfs: R<Vec<usize>> = cp.points.iter().map(|p| rf(p, &name)).collect();
            coplanar.push(Coplanar { name, refs: rfs?, sigma: cp.sigma.unwrap_or(0.02) });
        }
        let mut angles = vec![];
        for t in &sc.right_angles {
            angles.push([rf(&t[0], "rightAngles")?, rf(&t[1], "rightAngles")?, rf(&t[2], "rightAngles")?]);
        }
        let mut angles_3d = vec![];
        for t in &sc.right_angles_3d {
            angles_3d.push([rf(&t[0], "rightAngles3d")?, rf(&t[1], "rightAngles3d")?, rf(&t[2], "rightAngles3d")?]);
        }
        let mut planes = vec![];
        for (i, pl) in sc.planes.iter().enumerate() {
            let wh = format!("plane {}", pl.name.clone().unwrap_or((i + 1).to_string()));
            let refs_: R<Vec<usize>> = pl.points.iter().map(|p| rf(p, &wh)).collect();
            planes.push(Plane {
                name: wh.clone(),
                through: rf(&pl.through, &wh)?,
                u0: rf(&pl.along[0], &wh)?,
                u1: rf(&pl.along[1], &wh)?,
                refs: refs_?,
                sigma: pl.sigma.unwrap_or(0.05),
            });
        }
        let pairs = |list: &Vec<PairSpec>, kind: &str, def: f64| -> R<Vec<Pair>> {
            list.iter()
                .map(|p| {
                    Ok(Pair {
                        name: p.name.clone().unwrap_or_else(|| format!("{kind} {}-{} {}-{}", p.a[0], p.a[1], p.b[0], p.b[1])),
                        a: [rf(&p.a[0], kind)?, rf(&p.a[1], kind)?],
                        b: [rf(&p.b[0], kind)?, rf(&p.b[1], kind)?],
                        sigma: p.sigma.unwrap_or(def),
                    })
                })
                .collect()
        };
        let parallel = pairs(&sc.parallel, "parallel", 1.0)?;
        let equal = pairs(&sc.equal, "equal", 0.05)?;
        if bars.is_empty()
            && rects.is_empty()
            && !circles.iter().any(|c| c.diameter.is_some())
            && sc.control.iter().filter(|k| k.xy.is_some() || k.lng_lat.is_some()).count() < 2
        {
            return Err("nothing gives the scale: `sight bar <scene> A B <meters|object.dim>` between two picked points (sight priors lists objects of published size), `sight rect`, a circle with --diameter, or two map control points".into());
        }
        let mut seen: Vec<IndexMap<usize, V2>> = views.iter().map(|_| IndexMap::new()).collect();
        for o in &obs {
            seen[o.v].insert(o.r, o.q);
        }
        for c in &circles {
            for rim in &c.rims {
                if let Some(e) = &rim.ellipse {
                    seen[rim.v].insert(c.r, e.center);
                }
            }
        }
        for (v, nm) in views.iter().enumerate() {
            if seen[v].is_empty() {
                return Err(format!("view \"{nm}\" has no points"));
            }
        }
        let datum_name = sc.datum.clone().or_else(|| levels.first().map(|l| l.name.clone()));
        let datum_level = datum_name.as_ref().and_then(|d| levels.iter().find(|l| &l.name == d));
        let origin_ref = match &sc.origin {
            Some(o) => rf(o, "origin")?,
            None => circles.first().map(|c| c.r).or(datum_level.map(|l| l.refs[0])).unwrap_or(0),
        };
        let datum_ref = match (datum_level, &datum_name) {
            (Some(l), _) => l.refs[0],
            (None, Some(d)) => rf(d, "datum")?,
            _ => origin_ref,
        };
        let x_axis = match &sc.x_axis {
            Some(x) => Some(rf(x, "xAxis")?),
            None => None,
        };
        let specs: Vec<ViewSpec> = sc.views.values().cloned().collect();
        let mut sz = vec![];
        for nm in &views {
            sz.push(*sizes.get(nm).ok_or_else(|| format!("view \"{nm}\" has no frame or size: give --frame <image> or --size W,H"))?);
        }
        let mut horizons = vec![];
        let mut held = vec![];
        let mut same_lens = vec![];
        for (v, sp) in specs.iter().enumerate() {
            if let Some(h) = &sp.horizon {
                if h.len() < 2 {
                    return Err(format!("view \"{}\": give two or more horizon points", views[v]));
                }
                horizons.push((v, h.clone(), sp.horizon_sigma_deg.unwrap_or(0.3) / RAD));
            }
            if let Some(ts) = sp.tilt_sigma_deg {
                let t = sp.tilt_deg.ok_or_else(|| format!("view \"{}\": tiltSigmaDeg needs tiltDeg", views[v]))?;
                if ts <= 0.0 {
                    return Err(format!("view \"{}\": tiltSigmaDeg must be above 0", views[v]));
                }
                held.push((v, t / RAD, ts / RAD));
            }
            if let Some(l) = &sp.lens {
                let u = *vi.get(l.as_str()).filter(|&&u| u != v).ok_or_else(|| format!("view \"{}\": \"lens\" names another view shot through the same lens; \"{l}\" is not one", views[v]))?;
                same_lens.push((v, u, sp.lens_sigma.unwrap_or(0.02)));
            }
        }
        let geo_origin = sc.geo_origin.or_else(|| {
            let ll: Vec<V2> = sc.control.iter().filter_map(|k| k.lng_lat).collect();
            (!ll.is_empty()).then(|| [ll.iter().map(|q| q[0]).sum::<f64>() / ll.len() as f64, ll.iter().map(|q| q[1]).sum::<f64>() / ll.len() as f64])
        });
        let datums: Vec<(String, f64)> = sc.datums.iter().map(|(k, v)| (k.clone(), *v)).collect();
        let mut controls = vec![];
        for k in &sc.control {
            let Some(&r) = ref_index.get(&k.point) else { continue };
            let xy = k.xy.or_else(|| Some(enu(geo_origin.as_ref()?, k.lng_lat.as_ref()?)));
            let datum = match &k.datum {
                Some(d) => Some(datums.iter().position(|x| &x.0 == d).ok_or_else(|| format!("control \"{}\": datum \"{d}\" is not in \"datums\" (give \"datums\": {{\"{d}\": <sigma m>}})", k.point))?),
                None => None,
            };
            controls.push(Ctl { r, xy, z: k.z, sigma: k.sigma, z_sigma: k.z_sigma.unwrap_or(k.sigma), datum });
        }
        let k1: Vec<Option<f64>> = specs
            .iter()
            .map(|sp| match &sp.k1 {
                Some(serde_json::Value::String(s)) if s == "auto" => Some(0.05),
                Some(serde_json::Value::Object(o)) => o.get("sigma").and_then(|x| x.as_f64()),
                _ => None,
            })
            .collect();
        let k1_fixed: Vec<f64> = specs.iter().map(|sp| sp.k1.as_ref().and_then(|v| v.as_f64().or_else(|| v.get("value").and_then(|x| x.as_f64()))).unwrap_or(0.0)).collect();
        let abs_z = controls.iter().any(|k| k.z.is_some());
        let robust_mode = match sc.robust.as_deref() {
            Some("none") => RobustMode::None,
            Some("tukey") => RobustMode::Tukey,
            Some("auto") => RobustMode::Auto,
            _ => RobustMode::Huber,
        };
        Ok(Compiled {
            abs_z,
            k1_fixed,
            controls,
            datums,
            geo_origin,
            k1,
            views,
            specs,
            sizes: sz,
            refs,
            ref_index,
            obs,
            circles,
            levels,
            verticals,
            bars,
            rects,
            coplanar,
            angles,
            angles_3d,
            angle_sigma: sc.angle_sigma_deg.unwrap_or(1.0) / RAD,
            planes,
            parallel,
            equal,
            horizons,
            held,
            same_lens,
            seen,
            datum_name,
            origin_ref,
            datum_ref,
            x_axis,
            click,
            robust: robust_mode != RobustMode::None,
            robust_mode,
        })
    }
    pub fn has_up(&self) -> bool {
        !self.levels.is_empty()
            || !self.verticals.is_empty()
            || !self.horizons.is_empty()
            || !self.planes.is_empty()
            || !self.circles.is_empty()
            || self.rects.iter().any(|r| r.orient != RectOrient::Any)
            || self.abs_z
            || self.specs.iter().any(|s| s.tilt_deg.is_some())
    }
    pub fn n(&self) -> usize {
        self.refs.len()
    }
    pub fn nv(&self) -> usize {
        self.views.len()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Wp {
    pub r: M3,
    pub s: f64,
    pub o: V2,
}
fn wp_project(c: &Wp, x: &V3) -> V2 {
    [c.o[0] + c.s * dot(&row(&c.r, 0), x), c.o[1] + c.s * dot(&row(&c.r, 1), x)]
}
fn wp_ray(c: &Wp, q: &V2) -> (V3, V3) {
    let r0 = row(&c.r, 0);
    let r1 = row(&c.r, 1);
    let d = row(&c.r, 2);
    let a = add(&add(&[0.0; 3], &r0, (q[0] - c.o[0]) / c.s), &r1, (q[1] - c.o[1]) / c.s);
    (a, d)
}

#[derive(Clone, Debug)]
pub struct Hint {
    pub tilt: Option<f64>,
    pub rolls: Vec<f64>,
    pub sure: bool,
    pub has_ellipse: bool,
    pub roll_free: bool,
}

#[derive(Clone, Debug)]
pub struct Start {
    pub wps: Vec<Wp>,
    pub x: Vec<V3>,
    pub radii: Vec<f64>,
    pub orphans: HashSet<usize>,
    pub loose: HashSet<usize>,
    pub notes: Vec<String>,
    pub ranges: Option<Vec<f64>>,
    pub cams: Option<Vec<Camera>>,
}

impl Compiled {
    pub fn hints(&self) -> Vec<Hint> {
        (0..self.nv())
            .map(|v| {
                let sp = &self.specs[v];
                let mut up: Option<V2> = None;
                if let Some([a, b]) = sp.up {
                    let d = dist2(&a, &b);
                    if d > 0.0 {
                        up = Some([(b[0] - a[0]) / d, (b[1] - a[1]) / d]);
                    }
                } else {
                    let (mut sx, mut sy) = (0.0, 0.0);
                    for &(a, b, _) in &self.verticals {
                        if let (Some(pa), Some(pb)) = (self.seen[v].get(&a), self.seen[v].get(&b)) {
                            if dist2(pa, pb) > 8.0 {
                                sx += pb[0] - pa[0];
                                sy += pb[1] - pa[1];
                            }
                        }
                    }
                    for rc in &self.rects {
                        if rc.orient == RectOrient::Vertical {
                            for (a, b) in [(rc.pts[0], rc.pts[3]), (rc.pts[1], rc.pts[2])] {
                                if let (Some(pa), Some(pb)) = (self.seen[v].get(&a), self.seen[v].get(&b)) {
                                    if dist2(pa, pb) > 8.0 {
                                        sx += pb[0] - pa[0];
                                        sy += pb[1] - pa[1];
                                    }
                                }
                            }
                        }
                    }
                    let h = sx.hypot(sy);
                    if h > 0.0 {
                        up = Some([sx / h, sy / h]);
                    }
                }
                if up.is_none() {
                    if let Some(hz) = &sp.horizon {
                        if hz.len() >= 2 {
                            let mut hz = hz.clone();
                            hz.sort_by(|a, b| a[0].total_cmp(&b[0]));
                            let (a, b) = (hz[0], hz[hz.len() - 1]);
                            let d = dist2(&a, &b);
                            if d > 0.0 {
                                up = Some([(b[1] - a[1]) / d, -(b[0] - a[0]) / d]);
                            }
                        }
                    }
                }
                let mut ell: Option<Ellipse> = None;
                for c in &self.circles {
                    if c.vertical {
                        continue;
                    }
                    for rim in &c.rims {
                        if rim.v == v && rim.arc >= 200.0 {
                            if let Some(e) = rim.ellipse {
                                if ell.map_or(true, |x| e.a > x.a) {
                                    ell = Some(e);
                                }
                            }
                        }
                    }
                }
                let mut tilt = sp.tilt_deg;
                if tilt.is_none() {
                    if let (Some(hz), Some(fov)) = (&sp.horizon, sp.fov_deg) {
                        if !hz.is_empty() {
                            let [w, h] = self.sizes[v];
                            let f = w / 2.0 / (fov / 2.0 / RAD).tan();
                            let hy = hz.iter().map(|q| q[1]).sum::<f64>() / hz.len() as f64;
                            tilt = Some((90.0 - ((h / 2.0 - hy) / f).atan() * RAD).clamp(5.0, 89.0));
                        }
                    }
                }
                let mut roll_free = false;
                let rolls;
                if let Some(e) = ell {
                    tilt = Some((e.b / e.a).min(1.0).acos() * RAD);
                    let mut far: V2 = [-e.major[1], e.major[0]];
                    let g = up.unwrap_or([0.0, -1.0]);
                    if far[0] * g[0] + far[1] * g[1] < 0.0 {
                        far = [-far[0], -far[1]];
                    }
                    let roll = far[0].atan2(-far[1]) * RAD;
                    rolls = if up.is_some() { vec![roll] } else { vec![roll, roll + 180.0] };
                } else if let Some(u) = up {
                    rolls = vec![u[0].atan2(-u[1]) * RAD];
                } else {
                    rolls = vec![0.0, -8.0, 8.0];
                    roll_free = true;
                }
                Hint { tilt, rolls, sure: up.is_some(), has_ellipse: ell.is_some(), roll_free }
            })
            .collect()
    }

    pub fn seed_view(&self, hints: &[Hint]) -> usize {
        let score = |v: usize| (if hints[v].tilt.is_some() { 1000 } else { 0 }) + self.seen[v].len();
        let mut best = 0;
        for v in 1..self.nv() {
            if score(v) > score(best) {
                best = v;
            }
        }
        best
    }

    pub fn initialize(&self, hints: &[Hint], seed: usize, seed_tilt: f64, seed_roll: f64) -> R<Start> {
        let nv = self.nv();
        let n = self.n();
        let mut notes = vec![];
        let mut wps: Vec<Option<Wp>> = vec![None; nv];
        let sp: Vec<V2> = self.seen[seed].values().copied().collect();
        let mean = |p: &[V2]| -> V2 { [p.iter().map(|x| x[0]).sum::<f64>() / p.len() as f64, p.iter().map(|x| x[1]).sum::<f64>() / p.len() as f64] };
        wps[seed] = Some(Wp { r: rot_of(seed_roll, seed_tilt, 0.0), s: 1.0, o: mean(&sp) });
        let mut done: Vec<usize> = vec![seed];

        let triangulate_all = |wps: &Vec<Option<Wp>>, done: &Vec<usize>| -> Vec<Option<V3>> {
            (0..n)
                .map(|r| {
                    let vs: Vec<usize> = done.iter().copied().filter(|&v| self.seen[v].contains_key(&r)).collect();
                    if vs.len() < 2 {
                        return None;
                    }
                    let mut spread: f64 = 0.0;
                    for &a in &vs {
                        for &b in &vs {
                            let c = dot(&row(&wps[a].unwrap().r, 2), &row(&wps[b].unwrap().r, 2)).abs().min(1.0);
                            spread = spread.max(c.acos() * RAD);
                        }
                    }
                    if spread < 3.0 {
                        return None;
                    }
                    let mut a = vec![vec![0.0; 3]; 3];
                    let mut b = vec![0.0; 3];
                    for &v in &vs {
                        let c = wps[v].unwrap();
                        let q = self.seen[v][&r];
                        for k in 0..2 {
                            let p = row(&c.r, k).map(|x| x * c.s);
                            let rhs = q[k] - c.o[k];
                            for i in 0..3 {
                                b[i] += p[i] * rhs;
                                for j in 0..3 {
                                    a[i][j] += p[i] * p[j];
                                }
                            }
                        }
                    }
                    let x = solve_small(&a, &b)?;
                    if x.iter().all(|v| v.is_finite()) {
                        Some([x[0], x[1], x[2]])
                    } else {
                        None
                    }
                })
                .collect()
        };

        let scan = |v: usize, score: &dyn Fn(&M3) -> Option<(f64, f64, V2)>| -> Option<Wp> {
            let h = &hints[v];
            let tilts: Vec<f64> = match h.tilt {
                Some(t) => vec![t],
                None => (1..=17).map(|i| 5.0 * i as f64).collect(),
            };
            let mut best: Option<(f64, f64, f64, f64)> = None;
            for &roll in &h.rolls {
                for &tilt in &tilts {
                    for az in 0..360 {
                        if let Some((cost, _, _)) = score(&rot_of(roll, tilt, az as f64)) {
                            if best.map_or(true, |b| cost < b.0) {
                                best = Some((cost, roll, tilt, az as f64));
                            }
                        }
                    }
                }
            }
            let (_, broll, btilt, baz) = best?;
            let make = |x: &[f64]| rot_of(if h.roll_free { x[2] } else { broll }, if h.tilt.is_none() { x[1].clamp(0.0, 89.0) } else { btilt }, x[0]);
            let (x, _) = nelder_mead(
                &|x: &[f64]| score(&make(x)).map(|s| s.0).unwrap_or(1e9),
                &[baz, btilt, broll],
                &[0.7, if h.tilt.is_none() { 2.0 } else { 0.0 }, if h.roll_free { 2.0 } else { 0.0 }],
                300,
                1e-9,
            );
            let r = make(&x);
            let (_, s, o) = score(&r)?;
            Some(Wp { r, s, o })
        };

        let mut x = triangulate_all(&wps, &done);
        while done.len() < nv {
            let mut pick: Option<(usize, usize, Option<usize>)> = None;
            for v in 0..nv {
                if done.contains(&v) {
                    continue;
                }
                let known = self.seen[v].keys().filter(|r| x[**r].is_some()).count();
                if known >= 4 || (known >= 3 && done.len() >= 2) {
                    if pick.map_or(true, |p| known + 100 > p.1) {
                        pick = Some((v, known + 100, None));
                    }
                    continue;
                }
                for &a in &done {
                    let k = self.seen[v].keys().filter(|r| self.seen[a].contains_key(*r)).count();
                    let rank = k + if hints[v].tilt.is_some() { 50 } else { 0 };
                    if k >= 4 && pick.map_or(true, |p| rank > p.1) {
                        pick = Some((v, rank, Some(a)));
                    }
                }
            }
            let Some((v, _, refv)) = pick else {
                let left: Vec<String> = (0..nv).filter(|v| !done.contains(v)).map(|v| format!("\"{}\"", self.views[v])).collect();
                return Err(format!("view {} shares too few points with the others: a view needs 4 points (a circle's middle counts) that another view also has", left.join(", ")));
            };
            let wp = match refv {
                None => {
                    let known: Vec<(V3, V2)> = self.seen[v].iter().filter_map(|(r, q)| x[*r].map(|p| (p, *q))).collect();
                    let k = known.len() as f64;
                    let xm = known.iter().fold([0.0; 3], |s, (p, _)| add(&s, p, 1.0 / k));
                    let qm = [known.iter().map(|(_, q)| q[0]).sum::<f64>() / k, known.iter().map(|(_, q)| q[1]).sum::<f64>() / k];
                    scan(v, &|r: &M3| {
                        let (mut num, mut den) = (0.0, 0.0);
                        let pr: Vec<(V2, V2)> = known
                            .iter()
                            .map(|(p, q)| {
                                let d = sub(p, &xm);
                                let pp = [dot(&row(r, 0), &d), dot(&row(r, 1), &d)];
                                let qq = [q[0] - qm[0], q[1] - qm[1]];
                                num += qq[0] * pp[0] + qq[1] * pp[1];
                                den += qq[0] * qq[0] + qq[1] * qq[1];
                                (pp, qq)
                            })
                            .collect();
                        let kk = num / den;
                        if !(kk > 0.0) {
                            return None;
                        }
                        let cost = (pr.iter().map(|(p, q)| (kk * q[0] - p[0]).powi(2) + (kk * q[1] - p[1]).powi(2)).sum::<f64>() / pr.len() as f64).sqrt() / kk;
                        let s = 1.0 / kk;
                        Some((cost, s, [qm[0] - s * dot(&row(r, 0), &xm), qm[1] - s * dot(&row(r, 1), &xm)]))
                    })
                }
                Some(a) => {
                    let wa = wps[a].unwrap();
                    let shared: Vec<(V2, V2)> = self.seen[v].iter().filter_map(|(r, q)| self.seen[a].get(r).map(|qa| (*qa, *q))).collect();
                    let k = shared.len() as f64;
                    let am = [shared.iter().map(|s| s.0[0]).sum::<f64>() / k, shared.iter().map(|s| s.0[1]).sum::<f64>() / k];
                    let bm = [shared.iter().map(|s| s.1[0]).sum::<f64>() / k, shared.iter().map(|s| s.1[1]).sum::<f64>() / k];
                    let da = row(&wa.r, 2);
                    let a0 = wp_ray(&wa, &am).0;
                    let rays: Vec<V3> = shared.iter().map(|s| sub(&wp_ray(&wa, &s.0).0, &a0)).collect();
                    scan(v, &|r: &M3| {
                        let e = [dot(&row(r, 0), &da), dot(&row(r, 1), &da)];
                        let en = e[0].hypot(e[1]);
                        if en < 0.08 {
                            return None;
                        }
                        let nn = [-e[1] / en, e[0] / en];
                        let (mut num, mut den) = (0.0, 0.0);
                        let uw: Vec<(f64, f64)> = shared
                            .iter()
                            .zip(&rays)
                            .map(|(s, ray)| {
                                let u = nn[0] * (s.1[0] - bm[0]) + nn[1] * (s.1[1] - bm[1]);
                                let w = nn[0] * dot(&row(r, 0), ray) + nn[1] * dot(&row(r, 1), ray);
                                num += u * w;
                                den += u * u;
                                (u, w)
                            })
                            .collect();
                        let kk = num / den;
                        if !(kk > 0.0) {
                            return None;
                        }
                        let cost = (uw.iter().map(|(u, w)| (kk * u - w).powi(2)).sum::<f64>() / uw.len() as f64).sqrt() / kk;
                        let s = 1.0 / kk;
                        Some((cost, s, [bm[0] - s * dot(&row(r, 0), &a0), bm[1] - s * dot(&row(r, 1), &a0)]))
                    })
                }
            };
            let Some(wp) = wp else {
                return Err(format!("no camera for view \"{}\" agrees with the others: check that its points are the same features", self.views[v]));
            };
            wps[v] = Some(wp);
            done.push(v);
            x = triangulate_all(&wps, &done);
        }
        let wps: Vec<Wp> = wps.into_iter().map(|w| w.unwrap()).collect();
        let view_of = |r: usize| (0..nv).find(|&v| self.seen[v].contains_key(&r));
        for r in 0..n {
            if view_of(r).is_none() {
                return Err(format!("\"{}\" is in no view", self.refs[r]));
            }
        }
        let ray_of = |r: usize| {
            let v = view_of(r).unwrap();
            wp_ray(&wps[v], &self.seen[v][&r])
        };
        let on_plane = |r: usize, z: f64| -> Option<V3> {
            let (a, d) = ray_of(r);
            if d[2].abs() < 0.03 {
                return None;
            }
            Some(add(&a, &d, (z - a[2]) / d[2]))
        };
        let mut orphans = HashSet::new();
        let mut loose = HashSet::new();
        for _round in 0..(4 * n + 8) {
            let mut progress = false;
            for r in 0..n {
                if x[r].is_some() {
                    continue;
                }
                if let Some(lv) = self.levels.iter().find(|l| l.refs.contains(&r) && l.refs.iter().any(|o| x[*o].is_some())) {
                    let zs: Vec<f64> = lv.refs.iter().filter_map(|o| x[*o].map(|p| p[2])).collect();
                    if let Some(p) = on_plane(r, zs.iter().sum::<f64>() / zs.len() as f64) {
                        x[r] = Some(p);
                        progress = true;
                        continue;
                    }
                }
                if let Some(rc) = self.rects.iter().find(|q| q.orient == RectOrient::Horizontal && q.pts.contains(&r) && q.pts.iter().any(|o| x[*o].is_some())) {
                    let zs: Vec<f64> = rc.pts.iter().filter_map(|o| x[*o].map(|p| p[2])).collect();
                    if let Some(p) = on_plane(r, zs.iter().sum::<f64>() / zs.len() as f64) {
                        x[r] = Some(p);
                        progress = true;
                        continue;
                    }
                }
                if let Some(pl) = self.planes.iter().find(|q| q.refs.contains(&r) && x[q.through].is_some() && x[q.u0].is_some() && x[q.u1].is_some()) {
                    let nn = plane_normal(&x[pl.u0].unwrap(), &x[pl.u1].unwrap());
                    let (a, d) = ray_of(r);
                    if let Some(nn) = nn {
                        let nd = nn[0] * d[0] + nn[1] * d[1];
                        if nd.abs() > 0.03 {
                            let pa = x[pl.through].unwrap();
                            x[r] = Some(add(&a, &d, (nn[0] * (pa[0] - a[0]) + nn[1] * (pa[1] - a[1])) / nd));
                            progress = true;
                            continue;
                        }
                    }
                }
                if let Some(&(va, vb, _)) = self.verticals.iter().find(|t| (t.0 == r && x[t.1].is_some()) || (t.1 == r && x[t.0].is_some())) {
                    let other = x[if va == r { vb } else { va }].unwrap();
                    let (a, d) = ray_of(r);
                    let dd = d[0] * d[0] + d[1] * d[1];
                    if dd > 1e-4 {
                        x[r] = Some(add(&a, &d, ((other[0] - a[0]) * d[0] + (other[1] - a[1]) * d[1]) / dd));
                        progress = true;
                        continue;
                    }
                }
                let vert_rect_other = self.rects.iter().filter(|rc| rc.orient == RectOrient::Vertical).find_map(|rc| {
                    for (a, b) in [(rc.pts[0], rc.pts[3]), (rc.pts[1], rc.pts[2])] {
                        if a == r && x[b].is_some() {
                            return x[b];
                        }
                        if b == r && x[a].is_some() {
                            return x[a];
                        }
                    }
                    None
                });
                if let Some(other) = vert_rect_other {
                    let (a, d) = ray_of(r);
                    let dd = d[0] * d[0] + d[1] * d[1];
                    if dd > 1e-4 {
                        x[r] = Some(add(&a, &d, ((other[0] - a[0]) * d[0] + (other[1] - a[1]) * d[1]) / dd));
                        progress = true;
                        continue;
                    }
                }
            }
            if progress {
                continue;
            }
            let left: Vec<usize> = (0..n).filter(|r| x[*r].is_none()).collect();
            if left.is_empty() {
                break;
            }
            let dz = if self.abs_z { 0.0 } else { x[self.datum_ref].map(|p| p[2]).unwrap_or(0.0) };
            let stated = left.iter().copied().find(|r| self.levels.iter().any(|l| l.refs.contains(r) && l.z.is_some()));
            let r = stated
                .or_else(|| left.iter().copied().find(|x| *x == self.datum_ref))
                .or_else(|| left.iter().copied().find(|x| self.levels.iter().any(|l| l.refs.contains(x))))
                .unwrap_or(left[0]);
            let lv = self.levels.iter().find(|l| l.refs.contains(&r));
            let z = dz + if stated.is_some() { lv.unwrap().z.unwrap() } else { 0.0 };
            x[r] = Some(on_plane(r, z).unwrap_or_else(|| ray_of(r).0));
            if stated.is_none() && r != self.datum_ref {
                let circle = self.circles.iter().find(|c| c.r == r);
                let in_rect = self.rects.iter().any(|rc| rc.pts.contains(&r));
                if let Some(lv) = lv.filter(|l| Some(&l.name) != self.datum_name.as_ref()) {
                    loose.insert(r);
                    notes.push(format!("level group \"{}\" is tied to nothing else (no point of it is in two views, straight above or below a known point, or given a z): its height above the datum is taken as 0 +- {LOOSE_M} m. Give it `z` and `zSigma` to narrow lengths measured in it", lv.name));
                } else if lv.is_none() && circle.is_some() {
                    loose.insert(r);
                    notes.push(format!("circle \"{}\" is tied to nothing else: its height above the datum is taken as 0 +- {LOOSE_M} m. Put its middle in a level group", circle.unwrap().name));
                } else if lv.is_none() && !in_rect {
                    orphans.insert(r);
                    notes.push(format!("\"{}\" is in one view and in no level group or vertical pair: it has no depth. Its position is where its ray meets the datum's plane, and its z is not measured", self.refs[r]));
                }
            }
        }
        let xs: Vec<V3> = x.into_iter().map(|p| p.unwrap()).collect();
        let radii: Vec<f64> = self
            .circles
            .iter()
            .map(|c| {
                let each: Vec<f64> = c.rims.iter().filter_map(|rim| rim.ellipse.map(|e| e.a / wps[rim.v].s)).collect();
                each.iter().sum::<f64>() / each.len().max(1) as f64
            })
            .collect();
        let mut ratios = vec![];
        for b in &self.bars {
            let d = norm(&sub(&xs[b.a], &xs[b.b]));
            if d > 1e-9 {
                ratios.push(b.l / d);
            }
        }
        for rc in &self.rects {
            for &(a, b, len) in &[
                (rc.pts[0], rc.pts[1], rc.w),
                (rc.pts[2], rc.pts[3], rc.w),
                (rc.pts[1], rc.pts[2], rc.h),
                (rc.pts[3], rc.pts[0], rc.h),
            ] {
                let d = norm(&sub(&xs[a], &xs[b]));
                if d > 1e-9 {
                    ratios.push(len / d);
                }
            }
        }
        for (i, c) in self.circles.iter().enumerate() {
            if let Some(d) = c.diameter {
                if radii[i] > 1e-9 {
                    ratios.push(d / (2.0 * radii[i]));
                }
            }
        }
        ratios.sort_by(|a, b| a.total_cmp(b));
        let k = ratios.get(ratios.len() / 2).copied().unwrap_or(f64::NAN);
        if !(k > 0.0 && k.is_finite()) {
            return Err("the bars or scale anchors have no length in the first guess: their end points fall on each other".into());
        }
        let o = xs[self.origin_ref];
        let shift = [o[0], o[1], xs[self.datum_ref][2]];
        let turn = match self.x_axis {
            Some(xa) => (xs[xa][1] - o[1]).atan2(xs[xa][0] - o[0]) * RAD,
            None => 0.0,
        };
        let rw = rz(-turn);
        let out: Vec<V3> = xs.iter().map(|p| mv3(&rw, &sub(p, &shift)).map(|v| v * k)).collect();
        let cams: Vec<Wp> = wps.iter().map(|c| Wp { r: mul3(&c.r, &tr3(&rw)), s: c.s / k, o: wp_project(c, &shift) }).collect();
        Ok(Start { wps: cams, x: out, radii: radii.iter().map(|r| r * k).collect(), orphans, loose, notes, ranges: None, cams: None })
    }
}

pub struct ViewPrior {
    pub lr: f64,
    pub sigma: f64,
    pub lf: Option<f64>,
    pub f_sigma: f64,
}

pub struct Problem {
    pub r0: Vec<M3>,
    pub t0: Vec<V3>,
    pub start: Vec<f64>,
    pub prior: Vec<ViewPrior>,
    pub orphans: Vec<usize>,
    pub loose: Vec<usize>,
    pub yaw_ref: Option<usize>,
    pub yaw0: f64,
    pub xo: usize,
    pub ro: usize,
    pub dto: usize,
    pub kidx: Vec<Option<usize>>,
    pub azidx: Vec<Option<usize>>,
    pub p: usize,
    pub weights: Vec<f64>,
    pub partition: SchurPartition,
}

impl Problem {
    pub fn build(c: &Compiled, st: &Start, fov_guess: Option<f64>) -> Problem {
        let nv = c.nv();
        let n = c.n();
        let xo = 7 * nv;
        let ro = xo + 3 * n;
        let dto = ro + c.circles.len();
        let ko = dto + 2 * c.datums.len();
        let mut kidx = vec![];
        let mut kn = 0;
        for k in &c.k1 {
            kidx.push(k.map(|_| {
                kn += 1;
                ko + kn - 1
            }));
        }
        let ao = ko + kn;
        let mut azidx = vec![];
        let mut an = 0;
        for ci in &c.circles {
            if ci.vertical {
                azidx.push(Some(ao + an));
                an += 1;
            } else {
                azidx.push(None);
            }
        }
        let p = ao + an;
        let t0: Vec<V3> = (0..nv)
            .map(|v| {
                let rs: Vec<usize> = c.seen[v].keys().copied().collect();
                rs.iter().fold([0.0; 3], |s, r| add(&s, &st.x[*r], 1.0 / rs.len() as f64))
            })
            .collect();
        let mut r0 = vec![];
        let mut start = vec![0.0; p];
        let mut prior = vec![];
        for v in 0..nv {
            let sp = &c.specs[v];
            let [w, h] = c.sizes[v];
            let f0 = sp.fov_deg.map(|fov| w / 2.0 / (fov / 2.0 / RAD).tan());
            if let Some(cams) = &st.cams {
                let cam = &cams[v];
                let rt = mv3(&cam.r, &t0[v]);
                let range = cam.t[2] + rt[2];
                r0.push(cam.r);
                start[7 * v + 3] = cam.t[0] + rt[0] - (cam.cx - w / 2.0) * range / cam.f;
                start[7 * v + 4] = cam.t[1] + rt[1] - (cam.cy - h / 2.0) * range / cam.f;
                start[7 * v + 5] = (cam.f / range.max(1e-6)).ln();
                start[7 * v + 6] = range.max(1e-6).ln();
                prior.push(ViewPrior { lr: sp.range_m.unwrap_or(range).ln(), sigma: sp.range_sigma.unwrap_or(0.5), lf: f0.map(|f| f.ln()), f_sigma: sp.fov_deg.map(|fd| sp.fov_sigma_deg.unwrap_or(fd * 0.05) / fd).unwrap_or(1.0) });
                continue;
            }
            let wp = &st.wps[v];
            let firm = sp.firm_fov().map(|fov| w / 2.0 / (fov / 2.0 / RAD).tan());
            let guess = if firm.is_none() && sp.range_m.is_none() { fov_guess.or(sp.fov_deg).map(|g| w / 2.0 / (g / 2.0 / RAD).tan() / wp.s) } else { None };
            let range = st.ranges.as_ref().map(|r| r[v]).unwrap_or_else(|| firm.map(|f| f / wp.s).or(guess).or(sp.range_m).unwrap_or(600.0));
            let pt = wp_project(wp, &t0[v]);
            r0.push(wp.r);
            start[7 * v + 3] = (pt[0] - w / 2.0) / wp.s;
            start[7 * v + 4] = (pt[1] - h / 2.0) / wp.s;
            start[7 * v + 5] = wp.s.ln();
            start[7 * v + 6] = range.ln();
            let lr = if st.ranges.is_some() { sp.range_m.unwrap_or(range) } else { range };
            prior.push(ViewPrior { lr: lr.ln(), sigma: sp.range_sigma.unwrap_or(0.5), lf: f0.map(|f| f.ln()), f_sigma: sp.fov_deg.map(|fd| sp.fov_sigma_deg.unwrap_or(fd * 0.05) / fd).unwrap_or(1.0) });
        }
        for (r, pt) in st.x.iter().enumerate() {
            start[xo + 3 * r..xo + 3 * r + 3].copy_from_slice(pt);
        }
        for (i, rad) in st.radii.iter().enumerate() {
            start[ro + i] = *rad;
        }
        let mut yaw_ref = c.x_axis;
        if yaw_ref.is_none() {
            let o = st.x[c.origin_ref];
            let mut far = 0.0;
            for (r, pt) in st.x.iter().enumerate() {
                let d = (pt[0] - o[0]).hypot(pt[1] - o[1]);
                if d > far {
                    far = d;
                    yaw_ref = Some(r);
                }
            }
        }
        let yaw0 = yaw_ref.map(|r| st.x[r][1].atan2(st.x[r][0])).unwrap_or(0.0);
        let mut orphans: Vec<usize> = st.orphans.iter().copied().collect();
        orphans.sort();
        let mut loose: Vec<usize> = st.loose.iter().copied().collect();
        loose.sort();
        for (v, k) in kidx.iter().enumerate() {
            if let Some(i) = k {
                start[*i] = st.cams.as_ref().map(|cs| cs[v].k1).filter(|x| *x != 0.0).unwrap_or(c.k1_fixed[v]);
            }
        }
        for (ci, az_opt) in azidx.iter().enumerate() {
            if let Some(i) = az_opt {
                let v0 = c.circles[ci].rims.first().map(|r| r.v).unwrap_or(0);
                let fwd = row(&r0[v0], 2);
                start[*i] = (-fwd[0]).atan2(fwd[1]);
            }
        }
        let partition = Self::make_partition(c, xo, p, yaw_ref, &orphans, &loose);
        Problem { r0, t0, start, prior, orphans, loose, yaw_ref, yaw0, xo, ro, dto, kidx, azidx, p, weights: vec![], partition }
    }

    fn make_partition(c: &Compiled, xo: usize, p: usize, yaw_ref: Option<usize>, orphans: &[usize], loose: &[usize]) -> SchurPartition {
        let mut coupled = vec![false; c.n()];
        let mut mark = |r: usize| {
            if r < coupled.len() {
                coupled[r] = true;
            }
        };
        mark(c.origin_ref);
        mark(c.datum_ref);
        if let Some(y) = yaw_ref {
            mark(y);
        }
        for ci in &c.circles {
            mark(ci.r);
        }
        for lv in &c.levels {
            for &r in &lv.refs {
                mark(r);
            }
        }
        for &(a, b, _) in &c.verticals {
            mark(a);
            mark(b);
        }
        for b in &c.bars {
            mark(b.a);
            mark(b.b);
        }
        for rc in &c.rects {
            for &r in &rc.pts {
                mark(r);
            }
        }
        for cp in &c.coplanar {
            for &r in &cp.refs {
                mark(r);
            }
        }
        for &[a, b, cc] in &c.angles {
            mark(a);
            mark(b);
            mark(cc);
        }
        for &[a, b, cc] in &c.angles_3d {
            mark(a);
            mark(b);
            mark(cc);
        }
        for pl in &c.planes {
            mark(pl.through);
            mark(pl.u0);
            mark(pl.u1);
            for &r in &pl.refs {
                mark(r);
            }
        }
        for pr in &c.parallel {
            mark(pr.a[0]);
            mark(pr.a[1]);
            mark(pr.b[0]);
            mark(pr.b[1]);
        }
        for pr in &c.equal {
            mark(pr.a[0]);
            mark(pr.a[1]);
            mark(pr.b[0]);
            mark(pr.b[1]);
        }
        if !c.abs_z {
            for &r in orphans {
                mark(r);
            }
            for &r in loose {
                mark(r);
            }
        }
        let ind: Vec<[usize; 3]> = (0..c.n()).filter(|&r| !coupled[r]).map(|r| [xo + 3 * r, xo + 3 * r + 1, xo + 3 * r + 2]).collect();
        SchurPartition::new(p, &ind)
    }

    pub fn cam(&self, c: &Compiled, p: &[f64], v: usize) -> Camera {
        let r = mul3(&rodrigues(&[p[7 * v], p[7 * v + 1], p[7 * v + 2]]), &self.r0[v]);
        let range = p[7 * v + 6].exp();
        let rt = mv3(&r, &self.t0[v]);
        let [w, h] = c.sizes[v];
        Camera {
            f: p[7 * v + 5].exp() * range,
            cx: w / 2.0,
            cy: h / 2.0,
            r,
            t: [p[7 * v + 3] - rt[0], p[7 * v + 4] - rt[1], range - rt[2]],
            k1: self.kidx[v].map(|i| p[i]).unwrap_or(c.k1_fixed[v]),
        }
    }

    pub fn circle_point(&self, p: &[f64], ci: usize, ctr: &V3, rad: f64, t: f64) -> V3 {
        if let Some(ai) = self.azidx[ci] {
            let az = p[ai];
            let (sa, ca) = az.sin_cos();
            let (st, ct) = t.sin_cos();
            [ctr[0] + rad * ct * ca, ctr[1] + rad * ct * sa, ctr[2] + rad * st]
        } else {
            [ctr[0] + rad * t.cos(), ctr[1] + rad * t.sin(), ctr[2]]
        }
    }

    #[inline]
    pub fn at(&self, p: &[f64], r: usize) -> V3 {
        [p[self.xo + 3 * r], p[self.xo + 3 * r + 1], p[self.xo + 3 * r + 2]]
    }

    fn eval_rim_point(&self, cam: &Camera, p: &[f64], ci: usize, ctr: &V3, rad: f64, q: &V2, ring: &[V2]) -> (V2, f64) {
        let at = |t: f64| cam.project(&self.circle_point(p, ci, ctr, rad, t)).0;
        let k0 = (0..RING).min_by(|a, b| dist2(&ring[*a], q).total_cmp(&dist2(&ring[*b], q))).unwrap_or(0);
        let step = TAU / RING as f64;
        let (mut lo, mut hi) = ((k0 as f64 - 1.0) * step, (k0 as f64 + 1.0) * step);
        for _ in 0..30 {
            let (m1, m2) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
            if dist2(&at(m1), q) < dist2(&at(m2), q) {
                hi = m2;
            } else {
                lo = m1;
            }
        }
        let t = (lo + hi) / 2.0;
        (at(t), t)
    }

    pub fn residuals(&self, c: &Compiled, p: &[f64], mut labels: Option<&mut Vec<Label>>) -> Vec<f64> {
        let mut out: Vec<f64> = Vec::with_capacity(2 * c.obs.len() + 64);
        let lab = |l: &mut Option<&mut Vec<Label>>, k: usize, class: Class, item: &dyn Fn() -> String| {
            if let Some(l) = l.as_deref_mut() {
                let s = item();
                for _ in 0..k {
                    l.push(Label { class, item: s.clone() });
                }
            }
        };
        let cams: Vec<Camera> = (0..c.nv()).map(|v| self.cam(c, p, v)).collect();
        let centers: Vec<V3> = cams.iter().map(|k| k.center()).collect();
        let xo = self.xo;
        for o in &c.obs {
            let (q, z) = cams[o.v].project(&self.at(p, o.r));
            if !(z > 1e-4) || !q[0].is_finite() || !q[1].is_finite() {
                let pen = 1e4 * (1.0 - z.min(0.0));
                out.push(pen);
                out.push(pen);
            } else {
                out.push((q[0] - o.q[0]) / o.s);
                out.push((q[1] - o.q[1]) / o.s);
            }
            lab(&mut labels, 2, Class::Click, &|| format!("{}@{}", c.refs[o.r], c.views[o.v]));
        }
        for (ci, circ) in c.circles.iter().enumerate() {
            let rad = p[self.ro + ci];
            let ctr = self.at(p, circ.r);
            for rim in &circ.rims {
                let cam = &cams[rim.v];
                let ring: Vec<V2> = (0..RING).map(|k| cam.project(&self.circle_point(p, ci, &ctr, rad, k as f64 * TAU / RING as f64)).0).collect();
                let mut around = [0.0, 0.0];
                for q in &rim.pts {
                    let (pp, t) = self.eval_rim_point(cam, p, ci, &ctr, rad, q, &ring);
                    around[0] += t.cos() / rim.pts.len() as f64;
                    around[1] += t.sin() / rim.pts.len() as f64;
                    out.push((pp[0] - q[0]) / c.click);
                    out.push((pp[1] - q[1]) / c.click);
                }
                lab(&mut labels, 2 * rim.pts.len(), Class::Rim, &|| format!("{}@{}", circ.name, c.views[rim.v]));
                if rim.arc >= 200.0 {
                    let h = rim.arc / RAD / 2.0;
                    out.push((around[0].hypot(around[1]) - h.sin() / h - RIM_SPREAD).max(0.0) / 0.05);
                    lab(&mut labels, 1, Class::Rim, &|| format!("{} picked all round@{}", circ.name, c.views[rim.v]));
                }
            }
        }
        let dz = if c.abs_z { 0.0 } else { p[xo + 3 * c.datum_ref + 2] };
        for l in &c.levels {
            let z0 = p[xo + 3 * l.refs[0] + 2];
            for r in &l.refs[1..] {
                out.push((p[xo + 3 * r + 2] - z0) / l.sigma);
            }
            lab(&mut labels, l.refs.len() - 1, Class::Level, &|| l.name.clone());
            if let Some(z) = l.z {
                if c.abs_z || Some(&l.name) != c.datum_name.as_ref() {
                    out.push((z0 - dz - z) / l.z_sigma);
                    lab(&mut labels, 1, Class::Level, &|| format!("{} z", l.name));
                }
            }
        }
        for &(a, b, s) in &c.verticals {
            out.push((p[xo + 3 * a] - p[xo + 3 * b]) / s);
            out.push((p[xo + 3 * a + 1] - p[xo + 3 * b + 1]) / s);
            lab(&mut labels, 2, Class::Vertical, &|| format!("{}-{}", c.refs[a], c.refs[b]));
        }
        for b in &c.bars {
            out.push((norm(&sub(&self.at(p, b.a), &self.at(p, b.b))) - b.l) / b.sigma);
            lab(&mut labels, 1, Class::Scale, &|| format!("bar {}", b.name));
        }
        for rc in &c.rects {
            let [p0, p1, p2, p3] = rc.pts;
            let diag = rc.w.hypot(rc.h);
            let sd = rc.w_sigma.hypot(rc.h_sigma);
            out.push((norm(&sub(&self.at(p, p1), &self.at(p, p0))) - rc.w) / rc.w_sigma);
            out.push((norm(&sub(&self.at(p, p2), &self.at(p, p3))) - rc.w) / rc.w_sigma);
            out.push((norm(&sub(&self.at(p, p2), &self.at(p, p1))) - rc.h) / rc.h_sigma);
            out.push((norm(&sub(&self.at(p, p3), &self.at(p, p0))) - rc.h) / rc.h_sigma);
            out.push((norm(&sub(&self.at(p, p2), &self.at(p, p0))) - diag) / sd);
            out.push((norm(&sub(&self.at(p, p3), &self.at(p, p1))) - diag) / sd);
            lab(&mut labels, 6, Class::Rect, &|| format!("rect {}", rc.name));
            let so = rc.w_sigma.min(rc.h_sigma).max(0.005);
            match rc.orient {
                RectOrient::Horizontal => {
                    let z0 = p[xo + 3 * p0 + 2];
                    for r in [p1, p2, p3] {
                        out.push((p[xo + 3 * r + 2] - z0) / so);
                    }
                    lab(&mut labels, 3, Class::Rect, &|| format!("rect {} level", rc.name));
                }
                RectOrient::Vertical => {
                    out.push((p[xo + 3 * p3] - p[xo + 3 * p0]) / so);
                    out.push((p[xo + 3 * p3 + 1] - p[xo + 3 * p0 + 1]) / so);
                    out.push((p[xo + 3 * p2] - p[xo + 3 * p1]) / so);
                    out.push((p[xo + 3 * p2 + 1] - p[xo + 3 * p1 + 1]) / so);
                    out.push((p[xo + 3 * p1 + 2] - p[xo + 3 * p0 + 2]) / so);
                    out.push((p[xo + 3 * p2 + 2] - p[xo + 3 * p3 + 2]) / so);
                    lab(&mut labels, 6, Class::Rect, &|| format!("rect {} vertical", rc.name));
                }
                RectOrient::Any => {}
            }
        }
        for cp in &c.coplanar {
            let k = cp.refs.len();
            let pts: Vec<V3> = cp.refs.iter().map(|&r| self.at(p, r)).collect();
            let mu = pts.iter().fold([0.0; 3], |s, q| add(&s, q, 1.0 / k as f64));
            let mut cov = vec![vec![0.0; 3]; 3];
            for q in &pts {
                let d = sub(q, &mu);
                for i in 0..3 {
                    for j in 0..3 {
                        cov[i][j] += d[i] * d[j];
                    }
                }
            }
            let (_, vecs) = sym_eig(&cov);
            let mut n = [vecs[0][0], vecs[0][1], vecs[0][2]];
            if n[2] < 0.0 || (n[2] == 0.0 && (n[1] < 0.0 || (n[1] == 0.0 && n[0] < 0.0))) {
                n = [-n[0], -n[1], -n[2]];
            }
            for q in &pts {
                out.push(dot(&n, &sub(q, &mu)) / cp.sigma);
            }
            lab(&mut labels, k, Class::Coplanar, &|| cp.name.clone());
        }
        for (i, circ) in c.circles.iter().enumerate() {
            if let Some(d) = circ.diameter {
                out.push((2.0 * p[self.ro + i] - d) / circ.sigma);
                lab(&mut labels, 1, Class::Scale, &|| format!("diameter {}", circ.name));
            }
        }
        let plan = |a: usize, b: usize| -> V2 { [p[xo + 3 * a] - p[xo + 3 * b], p[xo + 3 * a + 1] - p[xo + 3 * b + 1]] };
        for &[a, b, cc] in &c.angles {
            let u = plan(a, b);
            let w = plan(cc, b);
            out.push((u[0] * w[0] + u[1] * w[1]) / (u[0].hypot(u[1]) * w[0].hypot(w[1])).max(1e-9) / c.angle_sigma);
            lab(&mut labels, 1, Class::Angle, &|| format!("{}-{}-{}", c.refs[a], c.refs[b], c.refs[cc]));
        }
        for &[a, b, cc] in &c.angles_3d {
            let u = sub(&self.at(p, a), &self.at(p, b));
            let w = sub(&self.at(p, cc), &self.at(p, b));
            out.push(dot(&u, &w) / (norm(&u) * norm(&w)).max(1e-9) / c.angle_sigma);
            lab(&mut labels, 1, Class::Angle, &|| format!("3d {}-{}-{}", c.refs[a], c.refs[b], c.refs[cc]));
        }
        for pl in &c.planes {
            let nn = plane_normal(&self.at(p, pl.u0), &self.at(p, pl.u1)).unwrap_or([0.0, 0.0]);
            let a = self.at(p, pl.through);
            for r in &pl.refs {
                out.push((nn[0] * (p[xo + 3 * r] - a[0]) + nn[1] * (p[xo + 3 * r + 1] - a[1])) / pl.sigma);
            }
            lab(&mut labels, pl.refs.len(), Class::Plane, &|| pl.name.clone());
        }
        for pr in &c.parallel {
            let u = plan(pr.a[1], pr.a[0]);
            let w = plan(pr.b[1], pr.b[0]);
            let cr = (u[0] * w[1] - u[1] * w[0]) / (u[0].hypot(u[1]) * w[0].hypot(w[1])).max(1e-9);
            out.push(cr / (pr.sigma / RAD));
            lab(&mut labels, 1, Class::Parallel, &|| pr.name.clone());
        }
        for pr in &c.equal {
            let la = norm(&sub(&self.at(p, pr.a[0]), &self.at(p, pr.a[1])));
            let lb = norm(&sub(&self.at(p, pr.b[0]), &self.at(p, pr.b[1])));
            out.push((la - lb) / pr.sigma);
            lab(&mut labels, 1, Class::Equal, &|| pr.name.clone());
        }
        for (v, pts, sigma) in &c.horizons {
            let cam = &cams[*v];
            let dip = ((2.0 * (centers[*v][2] - dz).max(1.0)) / 6.371e6).sqrt() * 0.93;
            let rt = tr3(&cam.r);
            for q in pts {
                let d = mv3(&rt, &[(q[0] - cam.cx) / cam.f, (q[1] - cam.cy) / cam.f, 1.0]);
                out.push(((d[2] / norm(&d)).clamp(-1.0, 1.0).asin() + dip) / sigma);
            }
            lab(&mut labels, pts.len(), Class::Horizon, &|| c.views[*v].clone());
        }
        for (v, pr) in self.prior.iter().enumerate() {
            match pr.lf {
                Some(lf) => out.push((p[7 * v + 5] + p[7 * v + 6] - lf) / pr.f_sigma),
                None => out.push((p[7 * v + 6] - pr.lr) / pr.sigma),
            }
            lab(&mut labels, 1, Class::Lens, &|| if pr.lf.is_some() { format!("fov {}", c.views[v]) } else { format!("range guess {}", c.views[v]) });
        }
        for &(v, u, s) in &c.same_lens {
            out.push((p[7 * v + 5] + p[7 * v + 6] - p[7 * u + 5] - p[7 * u + 6]) / s);
            lab(&mut labels, 1, Class::Lens, &|| format!("same lens {}={}", c.views[v], c.views[u]));
        }
        for &(v, tilt, s) in &c.held {
            let fwd = row(&cams[v].r, 2);
            if tilt < s {
                out.push(fwd[0] / s.sin());
                out.push(fwd[1] / s.sin());
                lab(&mut labels, 2, Class::Tilt, &|| c.views[v].clone());
            } else {
                out.push((fwd[0].hypot(fwd[1]).atan2(-fwd[2]) - tilt) / s);
                lab(&mut labels, 1, Class::Tilt, &|| c.views[v].clone());
            }
        }
        for &r in &self.orphans {
            out.push((p[xo + 3 * r + 2] - dz) / 50.0);
            lab(&mut labels, 1, Class::Depth, &|| c.refs[r].clone());
        }
        for &r in &self.loose {
            out.push((p[xo + 3 * r + 2] - dz) / LOOSE_M);
            lab(&mut labels, 1, Class::Depth, &|| c.refs[r].clone());
        }
        let mut held_xy = std::collections::HashSet::new();
        let mut held_z = false;
        for k in &c.controls {
            let x = self.at(p, k.r);
            if let Some(xy) = k.xy {
                let s = k.datum.map(|d| [p[self.dto + 2 * d], p[self.dto + 2 * d + 1]]).unwrap_or([0.0, 0.0]);
                out.push((x[0] - xy[0] - s[0]) / k.sigma);
                out.push((x[1] - xy[1] - s[1]) / k.sigma);
                lab(&mut labels, 2, Class::Control, &|| c.refs[k.r].clone());
                held_xy.insert(k.r);
            }
            if let Some(z) = k.z {
                out.push((x[2] - z) / k.z_sigma);
                lab(&mut labels, 1, Class::Control, &|| c.refs[k.r].clone());
                held_z = true;
            }
        }
        for (d, (name, s)) in c.datums.iter().enumerate() {
            out.push(p[self.dto + 2 * d] / s);
            out.push(p[self.dto + 2 * d + 1] / s);
            lab(&mut labels, 2, Class::Datum, &|| name.clone());
        }
        for (v, k) in c.k1.iter().enumerate() {
            if let (Some(s), Some(i)) = (k, self.kidx[v]) {
                out.push((p[i] - c.k1_fixed[v]) / s);
                lab(&mut labels, 1, Class::Lens, &|| format!("distortion {}", c.views[v]));
            }
        }
        if held_xy.is_empty() {
            out.push(p[xo + 3 * c.origin_ref] / 1e-3);
            out.push(p[xo + 3 * c.origin_ref + 1] / 1e-3);
            lab(&mut labels, 2, Class::Gauge, &|| "origin".into());
        }
        if !held_z {
            out.push(dz / 1e-3);
            lab(&mut labels, 1, Class::Gauge, &|| "datum".into());
        }
        if let Some(y) = self.yaw_ref.filter(|y| *y != c.origin_ref && held_xy.len() < 2) {
            out.push((-self.yaw0.sin() * p[xo + 3 * y] + self.yaw0.cos() * p[xo + 3 * y + 1]) / 1e-3);
            lab(&mut labels, 1, Class::Gauge, &|| "yaw".into());
        }
        if !self.weights.is_empty() {
            for (r, w) in out.iter_mut().zip(&self.weights) {
                *r *= w;
            }
        }
        out
    }

    pub fn linearize_sparse(&self, c: &Compiled, p: &[f64], need_labels: bool) -> (Vec<SparseRow>, Vec<Label>, usize) {
        let mut rows: Vec<SparseRow> = Vec::with_capacity(2 * c.obs.len() + 64);
        let mut labels: Vec<Label> = if need_labels { Vec::with_capacity(2 * c.obs.len() + 64) } else { vec![] };
        let nv = c.nv();
        let xo = self.xo;
        let cams: Vec<Camera> = (0..nv).map(|v| self.cam(c, p, v)).collect();
        let jl_cams: Vec<M3> = (0..nv).map(|v| so3_left_jac(&[p[7 * v], p[7 * v + 1], p[7 * v + 2]])).collect();
        let ranges: Vec<f64> = (0..nv).map(|v| p[7 * v + 6].exp()).collect();
        let centers: Vec<V3> = cams.iter().map(|k| k.center()).collect();

        let weight_of = |idx: usize| -> f64 {
            if self.weights.is_empty() { 1.0 } else { self.weights.get(idx).copied().unwrap_or(1.0) }
        };
        let mut push_row = |res: f64, entries: Vec<(usize, f64)>, class: Class, item: &dyn Fn() -> String| {
            let w = weight_of(rows.len());
            rows.push(SparseRow { res, weight: w, entries });
            if need_labels {
                labels.push(Label { class, item: item() });
            }
        };

        for o in &c.obs {
            let v = o.v;
            let cam = &cams[v];
            let x = self.at(p, o.r);
            let dx = sub(&x, &self.t0[v]);
            let qv = mv3(&cam.r, &dx);
            let range = ranges[v];
            let xc = qv[0] + p[7 * v + 3];
            let yc = qv[1] + p[7 * v + 4];
            let zc = qv[2] + range;
            if !(zc > 1e-4) {
                let pen = 1e4 * (1.0 - zc.min(0.0));
                push_row(pen, vec![], Class::Click, &|| format!("{}@{}", c.refs[o.r], c.views[v]));
                push_row(pen, vec![], Class::Click, &|| format!("{}@{}", c.refs[o.r], c.views[v]));
                continue;
            }
            let ix = cam.f * xc / zc;
            let iy = cam.f * yc / zc;
            let ideal = [cam.cx + ix, cam.cy + iy];
            let (dist_pt, jd, dk1) = cam.distort_with_jac(&ideal);
            let inv_s = 1.0 / o.s;
            let j_xyz = [
                [cam.f / zc, 0.0, -ix / zc],
                [0.0, cam.f / zc, -iy / zc],
            ];
            let mut m = [[0.0; 3]; 2];
            for row_i in 0..2 {
                for col_j in 0..3 {
                    m[row_i][col_j] = inv_s * (jd[row_i][0] * j_xyz[0][col_j] + jd[row_i][1] * j_xyz[1][col_j]);
                }
            }
            let jl = &jl_cams[v];
            let mut ex = Vec::with_capacity(11);
            let mut ey = Vec::with_capacity(11);
            for k in 0..3 {
                let jk = [jl[k], jl[3 + k], jl[6 + k]];
                let dqv = cross(&jk, &qv);
                ex.push((7 * v + k, m[0][0] * dqv[0] + m[0][1] * dqv[1] + m[0][2] * dqv[2]));
                ey.push((7 * v + k, m[1][0] * dqv[0] + m[1][1] * dqv[1] + m[1][2] * dqv[2]));
            }
            ex.push((7 * v + 3, m[0][0]));
            ex.push((7 * v + 4, m[0][1]));
            ey.push((7 * v + 3, m[1][0]));
            ey.push((7 * v + 4, m[1][1]));
            let d5x = inv_s * (jd[0][0] * ix + jd[0][1] * iy);
            let d5y = inv_s * (jd[1][0] * ix + jd[1][1] * iy);
            ex.push((7 * v + 5, d5x));
            ey.push((7 * v + 5, d5y));
            ex.push((7 * v + 6, d5x + m[0][2] * range));
            ey.push((7 * v + 6, d5y + m[1][2] * range));
            if let Some(ki) = self.kidx[v] {
                ex.push((ki, inv_s * dk1[0]));
                ey.push((ki, inv_s * dk1[1]));
            }
            for k in 0..3 {
                let rx_k = m[0][0] * cam.r[k] + m[0][1] * cam.r[3 + k] + m[0][2] * cam.r[6 + k];
                let ry_k = m[1][0] * cam.r[k] + m[1][1] * cam.r[3 + k] + m[1][2] * cam.r[6 + k];
                ex.push((xo + 3 * o.r + k, rx_k));
                ey.push((xo + 3 * o.r + k, ry_k));
            }
            push_row((dist_pt[0] - o.q[0]) * inv_s, ex, Class::Click, &|| format!("{}@{}", c.refs[o.r], c.views[v]));
            push_row((dist_pt[1] - o.q[1]) * inv_s, ey, Class::Click, &|| format!("{}@{}", c.refs[o.r], c.views[v]));
        }

        for (ci, circ) in c.circles.iter().enumerate() {
            let rad = p[self.ro + ci];
            let ctr = self.at(p, circ.r);
            for rim in &circ.rims {
                let v = rim.v;
                let mut local_idx: Vec<usize> = (7 * v..7 * v + 7).collect();
                local_idx.extend([xo + 3 * circ.r, xo + 3 * circ.r + 1, xo + 3 * circ.r + 2, self.ro + ci]);
                if let Some(ki) = self.kidx[v] {
                    local_idx.push(ki);
                }
                if let Some(ai) = self.azidx[ci] {
                    local_idx.push(ai);
                }
                let eval_rim = |pp: &[f64]| -> (Vec<V2>, f64) {
                    let cam = self.cam(c, pp, v);
                    let ctr_l = self.at(pp, circ.r);
                    let rad_l = pp[self.ro + ci];
                    let ring: Vec<V2> = (0..RING).map(|k| cam.project(&self.circle_point(pp, ci, &ctr_l, rad_l, k as f64 * TAU / RING as f64)).0).collect();
                    let mut around = [0.0, 0.0];
                    let mut pts_out = Vec::with_capacity(rim.pts.len());
                    for q in &rim.pts {
                        let (proj, t) = self.eval_rim_point(&cam, pp, ci, &ctr_l, rad_l, q, &ring);
                        around[0] += t.cos() / rim.pts.len() as f64;
                        around[1] += t.sin() / rim.pts.len() as f64;
                        pts_out.push([(proj[0] - q[0]) / c.click, (proj[1] - q[1]) / c.click]);
                    }
                    let spread = if rim.arc >= 200.0 {
                        let h = rim.arc / RAD / 2.0;
                        (around[0].hypot(around[1]) - h.sin() / h - RIM_SPREAD).max(0.0) / 0.05
                    } else {
                        0.0
                    };
                    (pts_out, spread)
                };
                let (base_pts, base_spread) = eval_rim(p);
                let mut pt_rows_x: Vec<Vec<(usize, f64)>> = vec![Vec::with_capacity(local_idx.len()); rim.pts.len()];
                let mut pt_rows_y: Vec<Vec<(usize, f64)>> = vec![Vec::with_capacity(local_idx.len()); rim.pts.len()];
                let mut spread_row: Vec<(usize, f64)> = Vec::with_capacity(local_idx.len());
                let mut q_buf = p.to_vec();
                for &idx in &local_idx {
                    let h = 1e-6 * p[idx].abs().max(1.0);
                    q_buf[idx] = p[idx] + h;
                    let (a_pts, a_sp) = eval_rim(&q_buf);
                    q_buf[idx] = p[idx] - h;
                    let (b_pts, b_sp) = eval_rim(&q_buf);
                    q_buf[idx] = p[idx];
                    for m in 0..rim.pts.len() {
                        let dx = (a_pts[m][0] - b_pts[m][0]) / (2.0 * h);
                        let dy = (a_pts[m][1] - b_pts[m][1]) / (2.0 * h);
                        if dx != 0.0 {
                            pt_rows_x[m].push((idx, dx));
                        }
                        if dy != 0.0 {
                            pt_rows_y[m].push((idx, dy));
                        }
                    }
                    if rim.arc >= 200.0 {
                        let ds = (a_sp - b_sp) / (2.0 * h);
                        if ds != 0.0 {
                            spread_row.push((idx, ds));
                        }
                    }
                }
                for m in 0..rim.pts.len() {
                    push_row(base_pts[m][0], std::mem::take(&mut pt_rows_x[m]), Class::Rim, &|| format!("{}@{}", circ.name, c.views[v]));
                    push_row(base_pts[m][1], std::mem::take(&mut pt_rows_y[m]), Class::Rim, &|| format!("{}@{}", circ.name, c.views[v]));
                }
                if rim.arc >= 200.0 {
                    push_row(base_spread, spread_row, Class::Rim, &|| format!("{} picked all round@{}", circ.name, c.views[v]));
                }
            }
            let _ = (rad, ctr);
        }

        let dz = if c.abs_z { 0.0 } else { p[xo + 3 * c.datum_ref + 2] };
        let dz_idx = xo + 3 * c.datum_ref + 2;
        for l in &c.levels {
            let i0 = xo + 3 * l.refs[0] + 2;
            let z0 = p[i0];
            let inv_s = 1.0 / l.sigma;
            for &r in &l.refs[1..] {
                let ir = xo + 3 * r + 2;
                push_row((p[ir] - z0) * inv_s, vec![(ir, inv_s), (i0, -inv_s)], Class::Level, &|| l.name.clone());
            }
            if let Some(z) = l.z {
                if c.abs_z || Some(&l.name) != c.datum_name.as_ref() {
                    let inv_zs = 1.0 / l.z_sigma;
                    let entries = if c.abs_z {
                        vec![(i0, inv_zs)]
                    } else if i0 == dz_idx {
                        vec![]
                    } else {
                        vec![(i0, inv_zs), (dz_idx, -inv_zs)]
                    };
                    push_row((z0 - dz - z) * inv_zs, entries, Class::Level, &|| format!("{} z", l.name));
                }
            }
        }
        for &(a, b, s) in &c.verticals {
            let inv_s = 1.0 / s;
            push_row((p[xo + 3 * a] - p[xo + 3 * b]) * inv_s, vec![(xo + 3 * a, inv_s), (xo + 3 * b, -inv_s)], Class::Vertical, &|| format!("{}-{}", c.refs[a], c.refs[b]));
            push_row((p[xo + 3 * a + 1] - p[xo + 3 * b + 1]) * inv_s, vec![(xo + 3 * a + 1, inv_s), (xo + 3 * b + 1, -inv_s)], Class::Vertical, &|| format!("{}-{}", c.refs[a], c.refs[b]));
        }
        let dist_entries = |a: usize, b: usize, inv_s: f64| -> (f64, Vec<(usize, f64)>) {
            let d = sub(&self.at(p, a), &self.at(p, b));
            let len = norm(&d);
            if len > 1e-12 {
                let u = [d[0] / len * inv_s, d[1] / len * inv_s, d[2] / len * inv_s];
                (len, vec![(xo + 3 * a, u[0]), (xo + 3 * a + 1, u[1]), (xo + 3 * a + 2, u[2]), (xo + 3 * b, -u[0]), (xo + 3 * b + 1, -u[1]), (xo + 3 * b + 2, -u[2])])
            } else {
                (len, vec![])
            }
        };
        for b in &c.bars {
            let inv_s = 1.0 / b.sigma;
            let (len, ent) = dist_entries(b.a, b.b, inv_s);
            push_row((len - b.l) * inv_s, ent, Class::Scale, &|| format!("bar {}", b.name));
        }
        for rc in &c.rects {
            let [p0, p1, p2, p3] = rc.pts;
            let diag = rc.w.hypot(rc.h);
            let sd = rc.w_sigma.hypot(rc.h_sigma);
            for &(a, b, target, sig) in &[
                (p1, p0, rc.w, rc.w_sigma),
                (p2, p3, rc.w, rc.w_sigma),
                (p2, p1, rc.h, rc.h_sigma),
                (p3, p0, rc.h, rc.h_sigma),
                (p2, p0, diag, sd),
                (p3, p1, diag, sd),
            ] {
                let inv_s = 1.0 / sig;
                let (len, ent) = dist_entries(a, b, inv_s);
                push_row((len - target) * inv_s, ent, Class::Rect, &|| format!("rect {}", rc.name));
            }
            let so = rc.w_sigma.min(rc.h_sigma).max(0.005);
            let inv_so = 1.0 / so;
            match rc.orient {
                RectOrient::Horizontal => {
                    let i0 = xo + 3 * p0 + 2;
                    for r in [p1, p2, p3] {
                        let ir = xo + 3 * r + 2;
                        push_row((p[ir] - p[i0]) * inv_so, vec![(ir, inv_so), (i0, -inv_so)], Class::Rect, &|| format!("rect {} level", rc.name));
                    }
                }
                RectOrient::Vertical => {
                    for &(a, b, k) in &[(p3, p0, 0), (p3, p0, 1), (p2, p1, 0), (p2, p1, 1), (p1, p0, 2), (p2, p3, 2)] {
                        let ia = xo + 3 * a + k;
                        let ib = xo + 3 * b + k;
                        push_row((p[ia] - p[ib]) * inv_so, vec![(ia, inv_so), (ib, -inv_so)], Class::Rect, &|| format!("rect {} vertical", rc.name));
                    }
                }
                RectOrient::Any => {}
            }
        }
        for cp in &c.coplanar {
            let k = cp.refs.len();
            let pts: Vec<V3> = cp.refs.iter().map(|&r| self.at(p, r)).collect();
            let mu = pts.iter().fold([0.0; 3], |s, q| add(&s, q, 1.0 / k as f64));
            let ds: Vec<V3> = pts.iter().map(|q| sub(q, &mu)).collect();
            let mut cov = vec![vec![0.0; 3]; 3];
            for d in &ds {
                for i in 0..3 {
                    for j in 0..3 {
                        cov[i][j] += d[i] * d[j];
                    }
                }
            }
            let (vals, vecs) = sym_eig(&cov);
            let mut e0 = [vecs[0][0], vecs[0][1], vecs[0][2]];
            if e0[2] < 0.0 || (e0[2] == 0.0 && (e0[1] < 0.0 || (e0[1] == 0.0 && e0[0] < 0.0))) {
                e0 = [-e0[0], -e0[1], -e0[2]];
            }
            let e1 = [vecs[1][0], vecs[1][1], vecs[1][2]];
            let e2 = [vecs[2][0], vecs[2][1], vecs[2][2]];
            let inv_s = 1.0 / cp.sigma;
            let inv_k = 1.0 / k as f64;
            let zs: Vec<f64> = ds.iter().map(|d| dot(&e0, d)).collect();
            let u1s: Vec<f64> = ds.iter().map(|d| dot(&e1, d)).collect();
            let u2s: Vec<f64> = ds.iter().map(|d| dot(&e2, d)).collect();
            let d1 = vals[0] - vals[1];
            let d2 = vals[0] - vals[2];
            for i in 0..k {
                let mut ent = Vec::with_capacity(3 * k);
                for j in 0..k {
                    let base = if i == j { 1.0 - inv_k } else { -inv_k };
                    let mut g = [base * e0[0], base * e0[1], base * e0[2]];
                    if d1.abs() > 1e-12 {
                        let f1 = u1s[i] / d1;
                        for c_k in 0..3 {
                            g[c_k] += f1 * (u1s[j] * e0[c_k] + zs[j] * e1[c_k]);
                        }
                    }
                    if d2.abs() > 1e-12 {
                        let f2 = u2s[i] / d2;
                        for c_k in 0..3 {
                            g[c_k] += f2 * (u2s[j] * e0[c_k] + zs[j] * e2[c_k]);
                        }
                    }
                    let rj = cp.refs[j];
                    for c_k in 0..3 {
                        ent.push((xo + 3 * rj + c_k, g[c_k] * inv_s));
                    }
                }
                push_row(zs[i] * inv_s, ent, Class::Coplanar, &|| cp.name.clone());
            }
        }
        for (i, circ) in c.circles.iter().enumerate() {
            if let Some(d) = circ.diameter {
                let inv_s = 1.0 / circ.sigma;
                push_row((2.0 * p[self.ro + i] - d) * inv_s, vec![(self.ro + i, 2.0 * inv_s)], Class::Scale, &|| format!("diameter {}", circ.name));
            }
        }
        let plan = |a: usize, b: usize| -> V2 { [p[xo + 3 * a] - p[xo + 3 * b], p[xo + 3 * a + 1] - p[xo + 3 * b + 1]] };
        let inv_as = 1.0 / c.angle_sigma;
        for &[a, b, cc] in &c.angles {
            let u = plan(a, b);
            let w = plan(cc, b);
            let lu = u[0].hypot(u[1]);
            let lw = w[0].hypot(w[1]);
            let den = (lu * lw).max(1e-9);
            let cos_t = (u[0] * w[0] + u[1] * w[1]) / den;
            let mut ent = Vec::with_capacity(6);
            if lu > 1e-9 && lw > 1e-9 {
                let uh = [u[0] / lu, u[1] / lu];
                let wh = [w[0] / lw, w[1] / lw];
                let du = [(wh[0] - cos_t * uh[0]) / lu * inv_as, (wh[1] - cos_t * uh[1]) / lu * inv_as];
                let dw = [(uh[0] - cos_t * wh[0]) / lw * inv_as, (uh[1] - cos_t * wh[1]) / lw * inv_as];
                ent.extend([
                    (xo + 3 * a, du[0]),
                    (xo + 3 * a + 1, du[1]),
                    (xo + 3 * cc, dw[0]),
                    (xo + 3 * cc + 1, dw[1]),
                    (xo + 3 * b, -(du[0] + dw[0])),
                    (xo + 3 * b + 1, -(du[1] + dw[1])),
                ]);
            }
            push_row(cos_t * inv_as, ent, Class::Angle, &|| format!("{}-{}-{}", c.refs[a], c.refs[b], c.refs[cc]));
        }
        for &[a, b, cc] in &c.angles_3d {
            let u = sub(&self.at(p, a), &self.at(p, b));
            let w = sub(&self.at(p, cc), &self.at(p, b));
            let lu = norm(&u);
            let lw = norm(&w);
            let den = (lu * lw).max(1e-9);
            let cos_t = dot(&u, &w) / den;
            let mut ent = Vec::with_capacity(9);
            if lu > 1e-9 && lw > 1e-9 {
                let uh = [u[0] / lu, u[1] / lu, u[2] / lu];
                let wh = [w[0] / lw, w[1] / lw, w[2] / lw];
                for k in 0..3 {
                    let duk = (wh[k] - cos_t * uh[k]) / lu * inv_as;
                    let dwk = (uh[k] - cos_t * wh[k]) / lw * inv_as;
                    ent.push((xo + 3 * a + k, duk));
                    ent.push((xo + 3 * cc + k, dwk));
                    ent.push((xo + 3 * b + k, -(duk + dwk)));
                }
            }
            push_row(cos_t * inv_as, ent, Class::Angle, &|| format!("3d {}-{}-{}", c.refs[a], c.refs[b], c.refs[cc]));
        }
        for pl in &c.planes {
            let pu0 = self.at(p, pl.u0);
            let pu1 = self.at(p, pl.u1);
            let dx = pu1[0] - pu0[0];
            let dy = pu1[1] - pu0[1];
            let l = dx.hypot(dy);
            let (nn, tt) = if l > 1e-9 { ([-dy / l, dx / l], [dx / l, dy / l]) } else { ([0.0, 0.0], [0.0, 0.0]) };
            let a = self.at(p, pl.through);
            let inv_s = 1.0 / pl.sigma;
            for &r in &pl.refs {
                let ex = p[xo + 3 * r] - a[0];
                let ey = p[xo + 3 * r + 1] - a[1];
                let res = (nn[0] * ex + nn[1] * ey) * inv_s;
                let mut ent = Vec::with_capacity(8);
                if l > 1e-9 {
                    let te = (tt[0] * ex + tt[1] * ey) / l;
                    let add_ent = |ent: &mut Vec<(usize, f64)>, idx: usize, val: f64| {
                        if let Some(e) = ent.iter_mut().find(|(k, _)| *k == idx) {
                            e.1 += val;
                        } else {
                            ent.push((idx, val));
                        }
                    };
                    add_ent(&mut ent, xo + 3 * r, nn[0] * inv_s);
                    add_ent(&mut ent, xo + 3 * r + 1, nn[1] * inv_s);
                    add_ent(&mut ent, xo + 3 * pl.through, -nn[0] * inv_s);
                    add_ent(&mut ent, xo + 3 * pl.through + 1, -nn[1] * inv_s);
                    add_ent(&mut ent, xo + 3 * pl.u1, -te * nn[0] * inv_s);
                    add_ent(&mut ent, xo + 3 * pl.u1 + 1, -te * nn[1] * inv_s);
                    add_ent(&mut ent, xo + 3 * pl.u0, te * nn[0] * inv_s);
                    add_ent(&mut ent, xo + 3 * pl.u0 + 1, te * nn[1] * inv_s);
                }
                push_row(res, ent, Class::Plane, &|| pl.name.clone());
            }
        }
        for pr in &c.parallel {
            let u = plan(pr.a[1], pr.a[0]);
            let w = plan(pr.b[1], pr.b[0]);
            let lu = u[0].hypot(u[1]);
            let lw = w[0].hypot(w[1]);
            let inv_s = RAD / pr.sigma;
            let cr = (u[0] * w[1] - u[1] * w[0]) / (lu * lw).max(1e-9);
            let mut ent = Vec::with_capacity(8);
            if lu > 1e-9 && lw > 1e-9 {
                let uh = [u[0] / lu, u[1] / lu];
                let wh = [w[0] / lw, w[1] / lw];
                let du = [(wh[1] - cr * uh[0]) / lu * inv_s, (-wh[0] - cr * uh[1]) / lu * inv_s];
                let dw = [(-uh[1] - cr * wh[0]) / lw * inv_s, (uh[0] - cr * wh[1]) / lw * inv_s];
                let mut acc = |idx: usize, val: f64| {
                    if let Some(e) = ent.iter_mut().find(|(k, _)| *k == idx) {
                        e.1 += val;
                    } else {
                        ent.push((idx, val));
                    }
                };
                acc(xo + 3 * pr.a[1], du[0]);
                acc(xo + 3 * pr.a[1] + 1, du[1]);
                acc(xo + 3 * pr.a[0], -du[0]);
                acc(xo + 3 * pr.a[0] + 1, -du[1]);
                acc(xo + 3 * pr.b[1], dw[0]);
                acc(xo + 3 * pr.b[1] + 1, dw[1]);
                acc(xo + 3 * pr.b[0], -dw[0]);
                acc(xo + 3 * pr.b[0] + 1, -dw[1]);
            }
            push_row(cr * inv_s, ent, Class::Parallel, &|| pr.name.clone());
        }
        for pr in &c.equal {
            let inv_s = 1.0 / pr.sigma;
            let (la, ea) = dist_entries(pr.a[0], pr.a[1], inv_s);
            let (lb, eb) = dist_entries(pr.b[0], pr.b[1], -inv_s);
            let mut ent = ea;
            for (k, v) in eb {
                if let Some(e) = ent.iter_mut().find(|(idx, _)| *idx == k) {
                    e.1 += v;
                } else {
                    ent.push((k, v));
                }
            }
            push_row((la - lb) * inv_s, ent, Class::Equal, &|| pr.name.clone());
        }
        for (v, pts, sigma) in &c.horizons {
            let cam = &cams[*v];
            let rt = tr3(&cam.r);
            let h_cam = centers[*v][2] - dz;
            let dip = ((2.0 * h_cam.max(1.0)) / 6.371e6).sqrt() * 0.93;
            let ddip_dh = if h_cam > 1.0 { 0.93 / (2.0 * h_cam * 6.371e6).sqrt() } else { 0.0 };
            let jl = &jl_cams[*v];
            let range = ranges[*v];
            let inv_s = 1.0 / sigma;
            let ct = [p[7 * v + 3], p[7 * v + 4], range];
            let mut dc_z_dp = [0.0f64; 7];
            for k in 0..3 {
                let jk = [jl[k], jl[3 + k], jl[6 + k]];
                let d_rt_ct = mv3(&rt, &cross(&jk, &ct));
                dc_z_dp[k] = d_rt_ct[2];
            }
            dc_z_dp[3] = -rt[6];
            dc_z_dp[4] = -rt[7];
            dc_z_dp[6] = -rt[8] * range;
            for q in pts {
                let dc = [(q[0] - cam.cx) / cam.f, (q[1] - cam.cy) / cam.f, 1.0];
                let nd = norm(&dc);
                let dw = mv3(&rt, &dc);
                let s_el = (dw[2] / nd).clamp(-1.0 + 1e-12, 1.0 - 1e-12);
                let el = s_el.asin();
                let d_asin = 1.0 / (1.0 - s_el * s_el).sqrt();
                let mut ent = Vec::with_capacity(8);
                for k in 0..3 {
                    let jk = [jl[k], jl[3 + k], jl[6 + k]];
                    let ddw = mv3(&rt, &cross(&jk, &dc));
                    let d_el = d_asin * (-ddw[2]) / nd;
                    ent.push((7 * v + k, (d_el + ddip_dh * dc_z_dp[k]) * inv_s));
                }
                if ddip_dh != 0.0 {
                    ent.push((7 * v + 3, ddip_dh * dc_z_dp[3] * inv_s));
                    ent.push((7 * v + 4, ddip_dh * dc_z_dp[4] * inv_s));
                }
                let ddc_dlf = [-dc[0], -dc[1], 0.0];
                let ddw_dlf = mv3(&rt, &ddc_dlf);
                let dnd_dlf = (dc[0] * ddc_dlf[0] + dc[1] * ddc_dlf[1]) / nd;
                let d_el_dlf = d_asin * (ddw_dlf[2] * nd - dw[2] * dnd_dlf) / (nd * nd);
                ent.push((7 * v + 5, d_el_dlf * inv_s));
                ent.push((7 * v + 6, (d_el_dlf + ddip_dh * dc_z_dp[6]) * inv_s));
                if !c.abs_z && ddip_dh != 0.0 {
                    ent.push((dz_idx, -ddip_dh * inv_s));
                }
                push_row((el + dip) * inv_s, ent, Class::Horizon, &|| c.views[*v].clone());
            }
        }
        for (v, pr) in self.prior.iter().enumerate() {
            match pr.lf {
                Some(lf) => {
                    let inv_s = 1.0 / pr.f_sigma;
                    push_row((p[7 * v + 5] + p[7 * v + 6] - lf) * inv_s, vec![(7 * v + 5, inv_s), (7 * v + 6, inv_s)], Class::Lens, &|| format!("fov {}", c.views[v]));
                }
                None => {
                    let inv_s = 1.0 / pr.sigma;
                    push_row((p[7 * v + 6] - pr.lr) * inv_s, vec![(7 * v + 6, inv_s)], Class::Lens, &|| format!("range guess {}", c.views[v]));
                }
            }
        }
        for &(v, u, s) in &c.same_lens {
            let inv_s = 1.0 / s;
            push_row(
                (p[7 * v + 5] + p[7 * v + 6] - p[7 * u + 5] - p[7 * u + 6]) * inv_s,
                vec![(7 * v + 5, inv_s), (7 * v + 6, inv_s), (7 * u + 5, -inv_s), (7 * u + 6, -inv_s)],
                Class::Lens,
                &|| format!("same lens {}={}", c.views[v], c.views[u]),
            );
        }
        for &(v, tilt, s) in &c.held {
            let cam = &cams[v];
            let fwd = row(&cam.r, 2);
            let jl = &jl_cams[v];
            let dfwd: [V3; 3] = std::array::from_fn(|k| {
                let jk = [jl[k], jl[3 + k], jl[6 + k]];
                let r0 = row(&cam.r, 0);
                let r1 = row(&cam.r, 1);
                [-jk[1] * r0[0] + jk[0] * r1[0], -jk[1] * r0[1] + jk[0] * r1[1], -jk[1] * r0[2] + jk[0] * r1[2]]
            });
            if tilt < s {
                let inv_s = 1.0 / s.sin();
                push_row(fwd[0] * inv_s, vec![(7 * v, dfwd[0][0] * inv_s), (7 * v + 1, dfwd[1][0] * inv_s), (7 * v + 2, dfwd[2][0] * inv_s)], Class::Tilt, &|| c.views[v].clone());
                push_row(fwd[1] * inv_s, vec![(7 * v, dfwd[0][1] * inv_s), (7 * v + 1, dfwd[1][1] * inv_s), (7 * v + 2, dfwd[2][1] * inv_s)], Class::Tilt, &|| c.views[v].clone());
            } else {
                let fh = fwd[0].hypot(fwd[1]).max(1e-12);
                let den = fh * fh + fwd[2] * fwd[2];
                let inv_s = 1.0 / s;
                let mut ent = Vec::with_capacity(3);
                for k in 0..3 {
                    let dfh = (fwd[0] * dfwd[k][0] + fwd[1] * dfwd[k][1]) / fh;
                    let dt = (-fwd[2] * dfh + fh * dfwd[k][2]) / den;
                    ent.push((7 * v + k, dt * inv_s));
                }
                push_row((fwd[0].hypot(fwd[1]).atan2(-fwd[2]) - tilt) * inv_s, ent, Class::Tilt, &|| c.views[v].clone());
            }
        }
        for &r in &self.orphans {
            let ir = xo + 3 * r + 2;
            let ent = if c.abs_z { vec![(ir, 1.0 / 50.0)] } else if ir == dz_idx { vec![] } else { vec![(ir, 1.0 / 50.0), (dz_idx, -1.0 / 50.0)] };
            push_row((p[ir] - dz) / 50.0, ent, Class::Depth, &|| c.refs[r].clone());
        }
        for &r in &self.loose {
            let ir = xo + 3 * r + 2;
            let inv_l = 1.0 / LOOSE_M;
            let ent = if c.abs_z { vec![(ir, inv_l)] } else if ir == dz_idx { vec![] } else { vec![(ir, inv_l), (dz_idx, -inv_l)] };
            push_row((p[ir] - dz) * inv_l, ent, Class::Depth, &|| c.refs[r].clone());
        }
        let mut held_xy = HashSet::new();
        let mut held_z = false;
        for k in &c.controls {
            let x = self.at(p, k.r);
            if let Some(xy) = k.xy {
                let inv_s = 1.0 / k.sigma;
                let s = k.datum.map(|d| [p[self.dto + 2 * d], p[self.dto + 2 * d + 1]]).unwrap_or([0.0, 0.0]);
                let mut ex = vec![(xo + 3 * k.r, inv_s)];
                let mut ey = vec![(xo + 3 * k.r + 1, inv_s)];
                if let Some(d) = k.datum {
                    ex.push((self.dto + 2 * d, -inv_s));
                    ey.push((self.dto + 2 * d + 1, -inv_s));
                }
                push_row((x[0] - xy[0] - s[0]) * inv_s, ex, Class::Control, &|| c.refs[k.r].clone());
                push_row((x[1] - xy[1] - s[1]) * inv_s, ey, Class::Control, &|| c.refs[k.r].clone());
                held_xy.insert(k.r);
            }
            if let Some(z) = k.z {
                let inv_zs = 1.0 / k.z_sigma;
                push_row((x[2] - z) * inv_zs, vec![(xo + 3 * k.r + 2, inv_zs)], Class::Control, &|| c.refs[k.r].clone());
                held_z = true;
            }
        }
        for (d, (name, s)) in c.datums.iter().enumerate() {
            let inv_s = 1.0 / s;
            push_row(p[self.dto + 2 * d] * inv_s, vec![(self.dto + 2 * d, inv_s)], Class::Datum, &|| name.clone());
            push_row(p[self.dto + 2 * d + 1] * inv_s, vec![(self.dto + 2 * d + 1, inv_s)], Class::Datum, &|| name.clone());
        }
        for (v, k) in c.k1.iter().enumerate() {
            if let (Some(s), Some(i)) = (k, self.kidx[v]) {
                let inv_s = 1.0 / s;
                push_row((p[i] - c.k1_fixed[v]) * inv_s, vec![(i, inv_s)], Class::Lens, &|| format!("distortion {}", c.views[v]));
            }
        }
        drop(push_row);
        let data_rows = rows.len();
        let mut push_gauge = |res: f64, entries: Vec<(usize, f64)>, name: &str| {
            let w = weight_of(rows.len());
            rows.push(SparseRow { res, weight: w, entries });
            if need_labels {
                labels.push(Label { class: Class::Gauge, item: name.to_string() });
            }
        };
        if held_xy.is_empty() {
            push_gauge(p[xo + 3 * c.origin_ref] / 1e-3, vec![(xo + 3 * c.origin_ref, 1e3)], "origin");
            push_gauge(p[xo + 3 * c.origin_ref + 1] / 1e-3, vec![(xo + 3 * c.origin_ref + 1, 1e3)], "origin");
        }
        if !held_z {
            let ent = if c.abs_z { vec![] } else { vec![(dz_idx, 1e3)] };
            push_gauge(dz / 1e-3, ent, "datum");
        }
        if let Some(y) = self.yaw_ref.filter(|y| *y != c.origin_ref && held_xy.len() < 2) {
            push_gauge(
                (-self.yaw0.sin() * p[xo + 3 * y] + self.yaw0.cos() * p[xo + 3 * y + 1]) / 1e-3,
                vec![(xo + 3 * y, -self.yaw0.sin() * 1e3), (xo + 3 * y + 1, self.yaw0.cos() * 1e3)],
                "yaw",
            );
        }
        (rows, labels, data_rows)
    }

    pub fn param_label(&self, c: &Compiled, k: usize) -> String {
        let nv = c.nv();
        if k < self.xo {
            let v = k / 7;
            let comp = ["rx", "ry", "rz", "tx", "ty", "logScale", "logRange"][k % 7];
            return format!("cam {}:{}", c.views[v], comp);
        }
        if k < self.ro {
            let d = k - self.xo;
            let r = d / 3;
            let comp = ["x", "y", "z"][d % 3];
            return format!("pt {}.{}", c.refs[r], comp);
        }
        if k < self.dto {
            return format!("circle {}.r", c.circles[k - self.ro].name);
        }
        let d_end = self.dto + 2 * c.datums.len();
        if k < d_end {
            let d = (k - self.dto) / 2;
            let comp = if (k - self.dto) % 2 == 0 { "dx" } else { "dy" };
            return format!("datum {}.{}", c.datums[d].0, comp);
        }
        for v in 0..nv {
            if self.kidx[v] == Some(k) {
                return format!("cam {}:k1", c.views[v]);
            }
        }
        for (ci, a) in self.azidx.iter().enumerate() {
            if *a == Some(k) {
                return format!("circle {}.az", c.circles[ci].name);
            }
        }
        format!("p[{k}]")
    }

    pub fn as_start(&self, c: &Compiled, p: &[f64], notes: &[String]) -> Start {
        let cams: Vec<Camera> = (0..c.nv()).map(|v| self.cam(c, p, v)).collect();
        Start {
            wps: vec![],
            x: (0..c.n()).map(|r| self.at(p, r)).collect(),
            radii: (0..c.circles.len()).map(|i| p[self.ro + i]).collect(),
            orphans: self.orphans.iter().copied().collect(),
            loose: self.loose.iter().copied().collect(),
            notes: notes.to_vec(),
            ranges: None,
            cams: Some(cams),
        }
    }
}
