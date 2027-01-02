//! The `solids` block of `cad.json`.
use super::ground::Ground;
use super::noise::Noise;
use super::refit::Fit;
use super::sample::{Frame, Region, Sample};
use super::shape::*;
use super::sigma::Params;
use super::util::*;
use super::GroundSigma;
use crate::auto_types::rot_w2c_to_c2w_qxyzw;
use crate::cad::reject::Report as Rejections;
use crate::geom::{unit, V2, V3};
use crate::json::{json, Value};
use std::f64::consts::{PI, TAU};

pub struct Report<'a> {
    pub frame: &'a Frame,
    pub region: &'a Region,
    pub region_points: usize,
    pub sample: &'a Sample,
    pub components: usize,
    pub min_points: usize,
    pub noise: &'a Noise,
    pub ground: Option<(&'a Ground, &'a GroundSigma)>,
    pub fits: &'a [(Fit, Params)],
    pub unexplained: f64,
    pub unexplained_above: f64,
    pub rejected: Rejections,
}

/// Parse `--roi x0,y0,z0,x1,y1,z1`.
pub fn parse_roi(s: &str) -> crate::error::Result<(V3, V3)> {
    let v: Option<Vec<f64>> =
        s.split(',').map(|p| p.trim().parse::<f64>().ok().filter(|x| x.is_finite())).collect();
    match v.as_deref() {
        Some(&[a, b, c, d, e, f]) if a < d && b < e && c < f => Ok(([a, b, c], [d, e, f])),
        _ => Err(crate::Error::InvalidInput(format!(
            "--roi \"{s}\": give x0,y0,z0,x1,y1,z1 with each minimum below its maximum"
        ))),
    }
}

fn region(r: &Region, points: usize) -> Value {
    match r {
        Region::All => json!({ "source": "all", "points": points }),
        Region::Given { min, max } => json!({ "source": "given", "min": min, "max": max, "points": points }),
        Region::Cameras { centre, radius, .. } => {
            json!({ "source": "cameras", "center": centre, "radius": radius, "points": points })
        }
    }
}

pub fn empty(r: &Region, points: usize, why: &str) -> Value {
    json!({ "region": region(r, points), "candidates": [], "note": why })
}

/// Quaternion [x, y, z, w] that turns the given axes into the cloud frame.
fn quat(a: [V3; 3]) -> [f64; 4] {
    rot_w2c_to_c2w_qxyzw(&std::array::from_fn(|i| a[i / 3][i % 3]))
}

fn hv(h: f64, v: f64) -> Value {
    json!({ "h": h, "v": v })
}

fn status(b: Basis) -> &'static str {
    if b.observed() {
        "observed"
    } else {
        "derived"
    }
}

struct Out<'a> {
    f: &'a Frame,
    /// Added to local coordinates to give reported parameters.
    shift: V3,
}

impl Out<'_> {
    fn at(&self, p: V2, z: f64) -> V3 {
        self.f.world_at(p, z)
    }
    fn dir(&self, d: V2) -> V3 {
        self.f.dir_out(&[d[0], d[1], 0.])
    }
    fn face(&self, name: &str, b: Basis, centre: V3, normal: V3, sigma: f64) -> Value {
        json!({ "name": name, "status": status(b), "basis": b.name(), "center": centre, "normal": normal, "sigmaM": sigma })
    }
}

fn cautions(f: &Fit, p: &Params) -> Vec<String> {
    let mut out = vec![];
    match &f.solid.body {
        Body::Cylinder(c) => {
            if c.arc.1 < 120f64.to_radians() {
                out.push(format!("arc of only {:.0} degrees", c.arc.1.to_degrees()));
            }
            if p.sigma(2) > 0.05 * c.circle.r {
                out.push("radius uncertain by more than 5%".into());
            }
        }
        Body::Box(b) => {
            if b.sides.iter().filter(|s| s.observed()).count() < 2 {
                out.push("fewer than two walls observed".into());
            }
        }
        Body::Panel(_) => out.push("a single wall".into()),
    }
    if f.coverage < 0.6 {
        out.push(format!("points cover {:.0}% of the observed surface", 100. * f.coverage));
    }
    if p.split.0 > 3. * p.h {
        out.push("upper and lower halves disagree".into());
    }
    out
}

fn candidate(o: &Out, id: usize, f: &Fit, p: &Params) -> Value {
    let s = &f.solid;
    let c = s.centre();
    let mid = 0.5 * (s.z0 + s.z1);
    let up = o.f.axes[2];
    let n = p.latent_sigma.len();
    let (top_sigma, base_sigma) = (p.latent_sigma[n - 2], p.latent_sigma[n - 1]);
    let mut faces = vec![];
    let mut arc = None;
    let mut derived: Vec<&str> = vec![];
    let shape = match &s.body {
        Body::Cylinder(cyl) => {
            let (start, len) = cyl.arc;
            let r = cyl.circle.r;
            let sigma = p.sigma(2);
            arc = Some(len.to_degrees());
            let part = |name: &str, b: Basis, from: f64, span: f64| {
                let d = heading(from + 0.5 * span);
                let mut v = o.face(name, b, o.at(add2(c, d, r), mid), o.dir(d), sigma);
                v["from"] = json!(o.dir(heading(from)));
                v["to"] = json!(o.dir(heading(from + span)));
                v["arcDeg"] = json!(span.to_degrees());
                v
            };
            faces.push(part("side", Basis::Surface, start, len));
            if len < TAU - 1e-6 {
                faces.push(part("hidden-side", Basis::Arc, start + len, TAU - len));
                if len < PI {
                    derived.push(Basis::Arc.name());
                }
            }
            json!({ "type": "cylinder", "from": o.at(c, s.z0), "to": o.at(c, s.z1), "radius": r })
        }
        Body::Box(b) => {
            let size = rect_size(&b.rect);
            for (i, name) in ["-x", "+x", "-y", "+y"].into_iter().enumerate() {
                let basis = b.sides[i];
                if !basis.observed() && !derived.contains(&basis.name()) {
                    derived.push(basis.name());
                }
                faces.push(o.face(
                    name,
                    basis,
                    o.at(side_centre(&b.rect, i), mid),
                    o.dir(side_normal(&b.rect, i)),
                    p.latent_sigma[i + 1],
                ));
            }
            let u = heading(b.rect.theta);
            json!({
                "type": "box",
                "center": o.at(c, mid),
                "size": [size[0], size[1], s.z1 - s.z0],
                "quat": quat([o.dir(u), o.dir(perp(u)), up]),
            })
        }
        Body::Panel(b) => {
            let size = rect_size(&b.rect);
            let u = heading(b.rect.theta);
            let (w, h) = (0.5 * size[0], s.z1 - s.z0);
            faces.push(o.face(
                "face",
                Basis::Surface,
                o.at(c, mid),
                o.dir(side_normal(&b.rect, 2)),
                p.latent_sigma[3],
            ));
            for (i, name) in ["-x", "+x"].into_iter().enumerate() {
                faces.push(o.face(
                    name,
                    b.sides[i],
                    o.at(side_centre(&b.rect, i), mid),
                    o.dir(side_normal(&b.rect, i)),
                    p.latent_sigma[i + 1],
                ));
            }
            json!({
                "type": "panel",
                "outline": [[-w, 0.], [w, 0.], [w, h], [-w, h]],
                "thickness": size[1],
                "plane": { "origin": o.at(c, s.z0), "x": o.dir(u), "y": up },
            })
        }
    };
    faces.push(o.face("top", s.top, o.at(c, s.z1), up, top_sigma));
    faces.push(o.face("base", s.base, o.at(c, s.z0), up.map(|v| -v), base_sigma));

    let values: Vec<f64> = p
        .names
        .iter()
        .zip(&p.values)
        .map(|(name, v)| match *name {
            "x" => v + o.shift[0],
            "y" => v + o.shift[1],
            "base" => v + o.shift[2],
            _ => *v,
        })
        .collect();
    let mut quality =
        json!({ "rmsM": p.rms, "support": f.coverage, "spanM": (2. * s.reach()).max(s.z1 - s.z0) });
    if let Some(a) = arc {
        quality["arcDeg"] = json!(a);
    }
    match p.split {
        (h, v) if h > 0. && v > 0. => quality["splitHalfM"] = hv(h, v),
        // One axis only: the other repeats it, as the consumer's contract asks.
        (h, _) if h > 0. => {
            quality["splitHalfM"] = hv(h, h);
            quality["measuredAxis"] = json!("h");
        }
        (_, v) if v > 0. => {
            quality["splitHalfM"] = hv(v, v);
            quality["measuredAxis"] = json!("v");
        }
        _ => {}
    }
    let cautions = cautions(f, p);
    let mut v = json!({
        "id": format!("solid-{}", id + 1),
        "shape": shape,
        "status": if cautions.is_empty() { "ok" } else { "weak" },
        "fidelity": if derived.is_empty() { "measured" } else { "derived" },
    });
    if !derived.is_empty() {
        v["basis"] = json!(derived.join(", "));
    }
    v["sigmaM"] = hv(p.h, p.v);
    v["params"] = json!({ "names": p.names, "values": values, "cov": p.cov });
    v["quality"] = quality;
    v["points"] = json!(p.points);
    v["faces"] = json!(faces);
    v["alternatives"] = json!(s
        .alternatives
        .iter()
        .map(|a| json!({ "type": a.kind, "marginNats": a.margin }))
        .collect::<Vec<_>>());
    if !cautions.is_empty() {
        v["cautions"] = json!(cautions);
    }
    v
}

fn ground(o: &Out, g: &Ground, gs: &GroundSigma, floor: f64) -> Value {
    let z = g.plane[0] * g.centre[0] + g.plane[1] * g.centre[1] + g.plane[2];
    let normal = unit(&o.f.dir_out(&[-g.plane[0], -g.plane[1], 1.]));
    let mut cov = gs.cov.clone();
    cov[0] = cov[0].max(floor * floor);
    let mut heights = Vec::with_capacity(g.w * g.h);
    for j in 0..g.h {
        for i in 0..g.w {
            heights.push(g.node(i, j)[2] + o.shift[2]);
        }
    }
    let first = g.node(0, 0);
    json!({
        "point": o.at(g.centre, z),
        "normal": normal,
        "sigmaM": cov[0].sqrt(),
        "tiltSigmaDeg": (cov[4] + cov[8]).max(0.).sqrt().to_degrees(),
        "params": {
            "names": ["z", "slopeX", "slopeY"],
            "values": [z + o.shift[2], g.plane[0], g.plane[1]],
            "cov": cov,
        },
        "rmsM": gs.rms,
        "points": gs.points,
        "grid": {
            "origin": [first[0] + o.shift[0], first[1] + o.shift[1]],
            "step": g.step,
            "width": g.w,
            "height": g.h,
            "z": heights,
            "sigmaM": gs.seat,
        },
    })
}

pub fn block(r: &Report) -> Value {
    // A cloud that is already upright reports parameters in its own coordinates.
    let upright = r.frame.axes == [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let o = Out { f: r.frame, shift: if upright { r.frame.origin } else { [0.; 3] } };
    let origin = if upright { [0.; 3] } else { r.frame.origin };
    let floor = 1e-3 * r.sample.cell;
    let mut v = json!({
        "frame": { "at": origin, "quat": quat(r.frame.axes) },
        "region": region(r.region, r.region_points),
        "voxelSize": r.sample.cell,
        "workingPoints": r.sample.p.len(),
        "minPoints": r.min_points,
        "components": r.components,
        "candidates": r.fits.iter().enumerate().map(|(i, (f, p))| candidate(&o, i, f, p)).collect::<Vec<_>>(),
        "noise": {
            "white": r.noise.white.sqrt(),
            "corr": r.noise.corr.sqrt(),
            "corrLen": r.noise.len,
            "kernel": r.noise.kernel.name(),
        },
    });
    if let Some((g, gs)) = r.ground {
        v["ground"] = ground(&o, g, gs, floor);
    }
    v["unexplained"] = json!(r.unexplained);
    v["unexplainedAboveGround"] = json!(r.unexplained_above);
    v["rejected"] = json!(r.rejected.listed);
    v["rejectedCount"] = json!(r.rejected.count);
    v["rejectedByReason"] = json!(r.rejected.histogram);
    v
}

/// Counts per shape for summaries.
pub fn brief(block: &Value) -> Value {
    let all = block["candidates"].as_array().map_or(&[][..], Vec::as_slice);
    let count = |t: &str| all.iter().filter(|c| c["shape"]["type"].as_str() == Some(t)).count();
    json!({
        "counts": { "cylinder": count("cylinder"), "box": count("box"), "panel": count("panel") },
        "rejectedByReason": block["rejectedByReason"],
        "unexplained": block["unexplained"],
    })
}
