//! Continuous next-view design. Condition on a fitted scene, never on a
//! perfectly known future pose. Work in observation space to keep each trial
//! independent of the number of parameters in the original bundle.
use crate::geom::{add, dot, mul3, mv3, norm, rodrigues, sub, Camera, WorldPoint, RAD, V2, V3};
use crate::json::IndexMap;
use crate::json::{json, Value};
use crate::linalg::{cholesky, Mat};
use crate::{priors::Priors, scene::Scene, solve};

const LIMIT: usize = 24;
const TURN: f64 = 30.0 / RAD;
type Step = [f64; 6];

pub struct Request {
    scene: Scene,
    sizes: IndexMap<String, V2>,
    measure: Option<String>,
    from: Option<String>,
    max_step_m: Option<f64>,
    required: Vec<String>,
}
crate::json::record!(strict Request {
    scene: "scene" field always,
    sizes: "sizes" optional always,
    measure: "measure" optional always,
    from: "from" optional always,
    max_step_m: "maxStepM" optional always,
    required: "required" optional always,
});

struct Landmark {
    name: String,
    world: V3,
    cross_cov: V3,
    required: bool,
}

struct Design {
    base: Camera,
    size: V2,
    step: f64,
    click: f64,
    points: Vec<Landmark>,
    cov: Mat,
}

struct Row {
    point: usize,
    world: V3,
    nuisance: [f64; 8],
}

fn project(cam: &Camera, point: usize, x: V3) -> Option<(V2, [Row; 2])> {
    let prediction = cam.linearize_visible(WorldPoint(x), 1e-6)?;
    let rotation = prediction.camera.left_rotation(prediction.position);
    let rows = std::array::from_fn(|k| {
        let [tx, ty, tz] = prediction.camera.0[k];
        let [rx, ry, rz] = rotation[k];
        Row {
            point,
            world: prediction.world.0[k],
            nuisance: [tx, ty, tz, rx, ry, rz, prediction.log_focal[k], prediction.radial[k]],
        }
    });
    Some((prediction.pixel.0, rows))
}

fn inner(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// With S = J C J' + R, y = J C g, B the future camera Jacobian,
// the variance reduction is min_b || L^-1 (y - B b) ||², LL' = S.
// Orthogonalize the whitened columns twice to avoid squaring their condition
// number. Refuse a singular resection instead of inventing a pose prior.
fn reduction(s: &Mat, mut y: Vec<f64>, mut b: [Vec<f64>; 8]) -> Option<f64> {
    let l = cholesky(s)?;
    for v in b.iter_mut().chain(std::iter::once(&mut y)) {
        for i in 0..s.n {
            v[i] = (v[i] - inner(&l.a[i * s.n..i * s.n + i], &v[..i])) / l.at(i, i);
        }
    }
    for k in 0..8 {
        let (basis, rest) = b.split_at_mut(k);
        let v = &mut rest[0];
        let initial = inner(v, v);
        for _ in 0..2 {
            for q in basis.iter() {
                let t = inner(q, v);
                for (x, u) in v.iter_mut().zip(q) {
                    *x -= t * u;
                }
            }
        }
        let len = inner(v, v).sqrt();
        if !len.is_finite() || len <= 1e-7 * initial.sqrt() {
            return None;
        }
        for x in v.iter_mut() {
            *x /= len;
        }
        let t = inner(v, &y);
        for (x, u) in y.iter_mut().zip(v.iter()) {
            *x -= t * u;
        }
    }
    let gain = inner(&y, &y);
    gain.is_finite().then_some(gain)
}

// Independent balls for physical displacement and axis-angle in the
// source camera frame. Positive rotation describes the camera, not the world.
fn bounded(mut q: Step) -> Step {
    for group in q.chunks_mut(3) {
        let scale = inner(group, group).sqrt().max(1.0);
        for v in group {
            *v /= scale;
        }
    }
    q
}

struct Trial {
    gain: f64,
    visible: Vec<(usize, V2)>,
}

impl Design {
    fn pose(&self, q: Step) -> Camera {
        let [x, y, z, a, b, c] = q;
        let dr = rodrigues(&[-a * TURN, -b * TURN, -c * TURN]);
        Camera {
            r: mul3(&dr, &self.base.r),
            t: mv3(&dr, &add(&self.base.t, &[x, y, z], -self.step)),
            ..self.base
        }
    }

    fn score(&self, q: Step) -> Option<Trial> {
        let cam = self.pose(q);
        let mut visible = vec![];
        let mut rows = vec![];
        for (i, p) in self.points.iter().enumerate() {
            let hit = project(&cam, i, p.world)
                .filter(|(xy, _)| (0..2).all(|k| (0.03..=0.97).contains(&(xy[k] / self.size[k]))));
            if let Some((xy, pair)) = hit {
                visible.push((i, xy));
                rows.extend(pair);
            } else if p.required {
                return None;
            }
        }
        if visible.len() < 5 {
            return None;
        }
        let mut s = Mat::zeros(rows.len());
        let mut y = Vec::with_capacity(rows.len());
        let mut b = std::array::from_fn(|_| Vec::with_capacity(rows.len()));
        for (i, a) in rows.iter().enumerate() {
            y.push(dot(&a.world, &self.points[a.point].cross_cov));
            for (col, v) in b.iter_mut().zip(a.nuisance) {
                col.push(v);
            }
            for (j, r) in rows[..=i].iter().enumerate() {
                let mut v = if i == j { self.click * self.click } else { 0.0 };
                for k in 0..3 {
                    let start = (a.point * 3 + k) * self.cov.n + r.point * 3;
                    v += a.world[k] * inner(&self.cov.a[start..start + 3], &r.world);
                }
                s.set(i, j, v);
                s.set(j, i, v);
            }
        }
        Some(Trial { gain: reduction(&s, y, b)?, visible })
    }

    fn optimize(&self) -> Option<(Step, Trial, Option<f64>)> {
        if self.points.len() < 5 {
            return None;
        }
        let mut q = [0.0; 6];
        let mut best = self.score(q);
        let repeat = best.as_ref().map(|s| s.gain);
        // Deterministic multi-start search also crosses visibility boundaries.
        let mut distances: Vec<_> =
            self.points.iter().map(|p| norm(&sub(&p.world, &self.base.center()))).collect();
        distances.sort_by(f64::total_cmp);
        let turn = self.step.atan2(distances[distances.len() / 2]) / TURN;
        for axis in 0..3 {
            for scale in [-1.0, -0.5, 0.5, 1.0] {
                let mut seed = [0.0; 6];
                seed[axis] = scale;
                seed[3] = seed[1] * turn;
                seed[4] = -seed[0] * turn;
                let seed = bounded(seed);
                if let Some(next) = self.score(seed) {
                    if best.as_ref().is_none_or(|old| next.gain > old.gain) {
                        best = Some(next);
                        q = seed;
                    }
                }
            }
        }
        let mut best = best?;
        let mut radius = 0.4;
        for _ in 0..12 {
            // Differentiate the marginal variance, including re-estimation
            // of the future pose and intrinsics. Backtrack at frame edges.
            let mut gradient = [0.0; 6];
            for k in 0..6 {
                let side = |delta| {
                    let mut p = q;
                    p[k] += delta;
                    self.score(bounded(p)).map_or(best.gain, |s| s.gain)
                };
                gradient[k] = (side(1e-4) - side(-1e-4)) / 2e-4;
            }
            let length = inner(&gradient, &gradient).sqrt();
            if length <= 1e-12 * best.gain || !length.is_finite() {
                break;
            }
            loop {
                let p = bounded(std::array::from_fn(|k| q[k] + gradient[k] * radius / length));
                if let Some(s) = self.score(p) {
                    if s.gain > best.gain * (1.0 + 1e-9) {
                        best = s;
                        q = p;
                        break;
                    }
                }
                radius *= 0.5;
                if radius < 1e-4 {
                    return Some((q, best, repeat));
                }
            }
        }
        Some((q, best, repeat))
    }
}

pub fn run(input: Value) -> crate::error::Result<Value> {
    solve_request(crate::json::from_value(input)?)
}

pub fn solve_request(request: Request) -> crate::error::Result<Value> {
    let Request { mut scene, mut sizes, measure, from, max_step_m, mut required } = request;
    let step = max_step_m.unwrap_or(0.5);
    if !(1e-6..=1e5).contains(&step) || !(scene.click()).gt(&(0.0)) {
        return Err("maxStepM must be 1e-6 to 1e5 metres and clickPx must be positive".into());
    }
    for (name, v) in &scene.views {
        let size = sizes.get(name).copied().or(v.size).ok_or_else(|| format!("missing size for {name}"))?;
        if size.iter().any(|&x| x < 1.0) || v.size.is_some_and(|s| s != size) {
            return Err(crate::Error::InvalidInput(format!("invalid or conflicting size for {name}")));
        }
        sizes.insert(name.clone(), size);
    }
    let target = scene
        .measures
        .iter()
        .find(|m| measure.as_ref().is_none_or(|name| name == &m.label()))
        .ok_or("guide needs a named metric measure in scene.measures")?;
    if scene.measures.iter().filter(|m| m.label() == target.label()).count() != 1 {
        return Err("ambiguous measure label".into());
    }
    let v = match from {
        Some(name) => scene.views.get_index_of(&name).ok_or("unknown source view")?,
        None => scene.views.len().checked_sub(1).ok_or("no source view")?,
    };
    scene.model = None;
    let fit = solve::fit(&scene, &sizes, &Priors::load(&[])?, false, scene.state.as_ref())?;
    let scov = fit.scov.as_ref().ok_or("no scene covariance")?;
    if fit.dof <= 0
        || !fit.vf.is_finite()
        || scov.ridge != 0.0
        || !scov.degenerate_blocks.is_empty()
        || scov.rank_diag.as_ref().is_none_or(|d| d.rank != d.dim)
    {
        return Err(
            "guide requires overdetermined geometry and a verified full-rank fit without regularization"
                .into(),
        );
    }
    let (_, unit, widen) = fit.measure_fn(target)?;
    if unit != "m" {
        return Err("guide requires a metric target".into());
    }
    let g = fit.measurement_gradient(target)?;
    let u = scov.mul_vec(&g);
    let var = inner(&g, &u);
    if !var.is_finite() || var <= 0.0 {
        return Err("target has no finite positive variance".into());
    }
    for name in std::iter::once(&target.a).chain(target.b.iter()) {
        if scene.points.contains_key(name) {
            required.push(name.clone());
        }
    }
    let mut ids: Vec<_> = (0..fit.c.n())
        .filter(|&i| {
            scene.points.contains_key(&fit.c.refs[i]) && fit.c.seen.iter().any(|view| view.contains_key(&i))
        })
        .collect();
    let needed = |i: usize| required.contains(&fit.c.refs[i]);
    if required.iter().any(|n| !ids.iter().any(|&i| n == &fit.c.refs[i]))
        || ids.iter().filter(|&&i| needed(i)).count() > LIMIT
    {
        return Err("required points must be picked landmarks (24 maximum including target)".into());
    }
    let offset = |i| fit.prob.xo + 3 * i;
    let cross_cov = |i| std::array::from_fn(|k| u[offset(i) + k]);
    ids.sort_by(|&a, &b| {
        needed(b).cmp(&needed(a)).then_with(|| norm(&cross_cov(b)).total_cmp(&norm(&cross_cov(a))))
    });
    ids.truncate(LIMIT);
    let points = ids
        .iter()
        .map(|&i| Landmark {
            name: fit.c.refs[i].clone(),
            world: fit.at(i),
            cross_cov: cross_cov(i),
            required: needed(i),
        })
        .collect();
    let mut cov = Mat::zeros(ids.len() * 3);
    let mut e = vec![0.0; g.len()];
    for j in 0..cov.n {
        let ix = offset(ids[j / 3]) + j % 3;
        e[ix] = 1.0;
        let col = scov.mul_vec(&e);
        e[ix] = 0.0;
        for i in 0..cov.n {
            cov.set(i, j, col[offset(ids[i / 3]) + i % 3]);
        }
    }
    let design = Design { base: fit.cam(v), size: fit.c.sizes[v], step, click: fit.c.click, points, cov };
    let (q,best,repeat) = design.optimize().ok_or(
        "no feasible view: include all required points and at least five well-spread landmarks with varied depths")?;
    if best.gain <= 1e-12 * var || best.gain >= var {
        return Err("no numerically reliable variance reduction".into());
    }
    let added = fit.systematic.variance(&g, var * fit.vf);
    let interval = |gain: f64| 2.0 * widen * ((var - gain) * fit.vf + added).sqrt();
    if !interval(0.0).is_finite() {
        return Err("unbounded metric uncertainty".into());
    }
    let reticle: Vec<_> =
        best.visible.iter().map(|(i, xy)| json!({"point":design.points[*i].name,"xy":xy})).collect();
    let movement = [q[0] * step, q[1] * step, q[2] * step];
    let rotation = [q[3] * TURN * RAD, q[4] * TURN * RAD, q[5] * TURN * RAD];
    let mut actions = vec![];
    for (d, pos, neg) in
        [(movement[0], "right", "left"), (movement[1], "down", "up"), (movement[2], "forward", "back")]
    {
        if d.abs() >= 0.0005 {
            actions.push(format!("{:.1} cm {}", d.abs() * 100.0, if d > 0.0 { pos } else { neg }));
        }
    }
    for (d, pos, neg) in [
        (rotation[0], "tilt up", "tilt down"),
        (rotation[1], "pan right", "pan left"),
        (rotation[2], "roll clockwise", "roll counterclockwise"),
    ] {
        if d.abs() >= 0.05 {
            actions.push(format!("{} {:.1}°", if d > 0.0 { pos } else { neg }, d.abs()));
        }
    }
    actions.push("align landmarks with the reticle and recapture".to_owned());
    Ok(json!({
        "ok":true,"measure":target.label(),"from":fit.c.views[v],"size":design.size,
        "now2SigmaM":interval(0.0),"predicted2SigmaM":interval(best.gain),
        "repeat2SigmaM":repeat.filter(|g| *g < var).map(interval),
        "moveCameraM":movement,"rotateCameraDeg":rotation,"camera":design.pose(q),
        "reticle":reticle,"instruction":actions.join(", "),
        "note":"Local linear prediction under independent picks, unknown pose, focal length and k1. Check visibility and access manually. Refit with real observations before making a decision."
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::chol_solve;

    fn fixture() -> Design {
        let mut base = Camera::look_at([1.0, -7.0, 4.0], [0.0, 0.0, 1.0], 850.0, 640.0, 480.0);
        base.k1 = 0.08;
        let world = [
            [-2.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-2.0, 1.0, 0.0],
            [-2.0, -1.0, 2.0],
            [1.0, -1.0, 2.0],
            [0.2, 1.4, 1.2],
            [-1.2, 0.5, 2.3],
        ];
        let mut cov = Mat::zeros(world.len() * 3);
        for j in 0..cov.n {
            cov.set(j, j, 1e-4);
        }
        let points = world
            .iter()
            .enumerate()
            .map(|(i, &x)| Landmark {
                name: format!("p{i}"),
                world: x,
                required: true,
                cross_cov: if i == 0 { [1e-4, 0., 0.] } else { [0.; 3] },
            })
            .collect();
        Design { base, size: [1280., 960.], step: 0.65, click: 0.5, points, cov }
    }

    #[test]
    fn jacobians_match_distorted_finite_differences() {
        let d = fixture();
        let x = d.points[0].world;
        let (_, rows) = project(&d.base, 0, x).unwrap();
        for j in 0..11 {
            let obs = |delta: f64| {
                let mut cam = d.base;
                let mut p = x;
                match j {
                    0..=2 => cam.t[j] += delta,
                    3..=5 => {
                        let mut axis = [0.; 3];
                        axis[j - 3] = delta;
                        let dr = rodrigues(&axis);
                        cam.r = mul3(&dr, &cam.r);
                        cam.t = mv3(&dr, &cam.t);
                    }
                    6 => cam.f *= delta.exp(),
                    7 => cam.k1 += delta,
                    _ => p[j - 8] += delta,
                }
                cam.project(&p).0
            };
            for (k, row) in rows.iter().enumerate() {
                let numeric = (obs(1e-6)[k] - obs(-1e-6)[k]) / 2e-6;
                let analytic = if j < 8 { row.nuisance[j] } else { row.world[j - 8] };
                assert!((numeric - analytic).abs() < 1e-5, "column {j}, axis {k}");
            }
        }
    }

    #[test]
    fn marginal_gain_matches_joint_refit_and_beats_repeat() {
        let d = fixture();
        let (q, best, repeat) = d.optimize().unwrap();
        assert!(best.gain > repeat.unwrap());
        let cam = d.pose(q);
        assert!(norm(&sub(&cam.center(), &d.base.center())) <= d.step + 1e-10);
        assert!(inner(&q[3..], &q[3..]) <= 1. + 1e-10);
        let n = d.cov.n;
        let mut h = Mat::zeros(n + 8);
        for i in 0..n {
            h.set(i, i, 1.0 / d.cov.at(i, i));
        }
        for (i, p) in d.points.iter().enumerate() {
            for row in project(&cam, i, p.world).unwrap().1 {
                let mut jac = vec![0.; n + 8];
                jac[3 * i..3 * i + 3].copy_from_slice(&row.world);
                jac[n..].copy_from_slice(&row.nuisance);
                for j in 0..jac.len() {
                    for k in 0..jac.len() {
                        h.add(j, k, jac[j] * jac[k] / d.click.powi(2));
                    }
                }
            }
        }
        let mut g = vec![0.; n + 8];
        g[0] = 1.;
        let posterior = chol_solve(&cholesky(&h).unwrap(), &g)[0];
        assert!((d.cov.at(0, 0) - best.gain - posterior).abs() < 1e-12);
    }

    #[test]
    fn invisible_required_and_singular_cameras_fail_closed() {
        let mut d = fixture();
        d.points[0].world = d.base.center();
        assert!(d.score([0.; 6]).is_none());
        for p in &mut d.points {
            p.world = [0., 0., 0.];
        }
        assert!(d.optimize().is_none());
        d.points.clear();
        assert!(d.optimize().is_none());
    }

    #[test]
    fn guide_refits_metric_scene_and_refuses_missing_scale() {
        let d = fixture();
        let mut scene = json!({
            "views":{},"points":{},"clickPx":0.5,
            "rects":[{"points":["p0","p1","p2","p3"],"width":3.0,"height":2.0,"orientation":"horizontal","sigma":0.002}],
            "vertical":[["p0","p4"],["p1","p5"]],
            "measures":[{"name":"diagonal","kind":"distance","a":"p4","b":"p6"}]
        });
        for (id, eye) in [("a", [1., -7., 4.]), ("b", [7., -3., 5.]), ("c", [-5., -5., 3.])] {
            let cam = Camera::look_at(eye, [0., 0., 1.], 850., 640., 480.);
            scene["views"][id] =
                json!({"size":d.size,"fovDeg":cam.hfov_deg(d.size[0]),"tiltDeg":cam.tilt_from_nadir_deg()});
            for p in &d.points {
                scene["points"][&p.name][id] = json!(cam.project(&p.world).0);
            }
        }
        let out = run(json!({"scene":scene,"required":["p0","p1"]})).unwrap();
        assert!(out["predicted2SigmaM"].as_f64().unwrap() < out["now2SigmaM"].as_f64().unwrap());
        for name in ["p0", "p1", "p4", "p6"] {
            assert!(out["reticle"].as_array().unwrap().iter().any(|p| p["point"] == name));
        }
        scene["rects"] = json!([]);
        assert!(run(json!({"scene":scene})).unwrap_err().to_string().contains("scale"));
    }
}
