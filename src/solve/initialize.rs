//! Candidate initialization, control resection and warm starting.
use super::*;

pub(super) fn one_view_start(
    sc: &Scene,
    c: &Compiled,
    sizes: &IndexMap<String, [f64; 2]>,
    priors: &Priors,
    seed: usize,
    like: &Start,
) -> Option<(Start, f64)> {
    let n = c.n();
    let picked_n = n - c.unpicked.len();
    let whole: Vec<usize> = (0..c.nv()).filter(|v| c.seen[*v].len() == picked_n).collect();
    let v0 = if whole.contains(&seed) { seed } else { *whole.first()? };
    let name = &c.views[v0];
    let mut view = sc.views[name].clone();
    view.lens = None;
    view.lens_sigma = None;
    let mut sub = sc.clone();
    sub.state = None;
    sub.measures = vec![];
    sub.views = IndexMap::from([(name.clone(), view)]);
    for spec in sub.points.values_mut() {
        spec.retain(|k, _| k == name || k == "sigmaPx");
    }
    for circ in sub.circles.values_mut() {
        circ.rim.retain(|k, _| k == name);
    }
    sub.shadows.retain(|s| s.view == *name);
    for cy in sub.cylinders.values_mut() {
        cy.limbs.retain(|k, _| k == name);
    }
    sub.cylinders.retain(|_, cy| !cy.limbs.is_empty());
    let one = fit(&sub, sizes, priors, true, None).ok()?;
    let cam0 = one.prob.cam(&one.c, &one.p, 0);
    let x: Vec<V3> = c
        .refs
        .iter()
        .map(|nm| one.c.ref_index.get(nm).map(|r| one.prob.at(&one.p, *r)))
        .collect::<Option<Vec<_>>>()?;
    let mut cams = vec![];
    for v in 0..c.nv() {
        if v == v0 {
            cams.push(cam0);
            continue;
        }
        let pairs: Vec<(usize, V2)> = c.seen[v].iter().map(|(r, q)| (*r, *q)).collect();
        if pairs.len() < 4 {
            return None;
        }
        let world: Vec<V3> = pairs.iter().map(|(r, _)| x[*r]).collect();
        let image: Vec<V2> = pairs.iter().map(|(_, q)| *q).collect();
        let mid = world.iter().fold([0.0; 3], |s, p| add(&s, p, 1.0 / world.len() as f64));
        let [w, h] = c.sizes[v];
        let f = c.specs[v]
            .fov_deg
            .map(|fd| w / 2.0 / (fd / 2.0 / RAD).tan())
            .unwrap_or(cam0.f * w / c.sizes[v0][0]);
        let mut best: Option<(f64, Camera)> = None;
        for k in 0..24 {
            let az = 15.0 * k as f64;
            let back = rz(-az);
            let r = mul3(&cam0.r, &back);
            let t = add(&mv3(&cam0.r, &crate::geom::sub(&mid, &mv3(&back, &mid))), &cam0.t, 1.0);
            let cam =
                refine_camera(&Camera { f, cx: w / 2.0, cy: h / 2.0, r, t, k1: 0.0 }, &world, &image, true);
            let rms =
                (world.iter().zip(&image).map(|(p, q)| dist2(&cam.project(p).0, q).powi(2)).sum::<f64>()
                    / world.len() as f64)
                    .sqrt();
            if rms.is_finite()
                && best.is_none_or(|b| rms < b.0)
                && world.iter().all(|p| cam.project(p).1 > 0.0)
            {
                best = Some((rms, cam));
            }
        }
        cams.push(best?.1);
    }
    let radii: Vec<f64> = c
        .circles
        .iter()
        .map(|ci| {
            one.c
                .circles
                .iter()
                .position(|x| x.name == ci.name)
                .map(|i| one.p[one.prob.ro + i])
                .unwrap_or(0.0)
        })
        .collect();
    if radii.iter().any(|r| r.is_nan() || *r <= 0.0) {
        return None;
    }
    let fov = 2.0 * (c.sizes[v0][0] / 2.0 / cam0.f).atan() * RAD;
    Some((
        Start {
            wps: vec![],
            x,
            radii,
            orphans: like.orphans.clone(),
            loose: like.loose.clone(),
            notes: like.notes.clone(),
            ranges: None,
            cams: Some(cams),
        },
        fov,
    ))
}

pub(super) fn pnp(world: &[V3], image: &[V2], w: f64, h: f64, fov: Option<f64>) -> Vec<(f64, Camera)> {
    let n = world.len() as f64;
    let cen = [
        world.iter().map(|p| p[0]).sum::<f64>() / n,
        world.iter().map(|p| p[1]).sum::<f64>() / n,
        world.iter().map(|p| p[2]).sum::<f64>() / n,
    ];
    let spread = world.iter().map(|p| (p[0] - cen[0]).hypot(p[1] - cen[1])).fold(5.0, f64::max);
    let fs: Vec<f64> = match fov {
        Some(fd) => vec![w / 2.0 / (fd / 2.0 / RAD).tan()],
        None => [25.0, 45.0, 65.0, 85.0].iter().map(|fd: &f64| w / 2.0 / (fd / 2.0 / RAD).tan()).collect(),
    };
    let mut starts = vec![];
    for &f in &fs {
        for el in [8.0, 20.0, 35.0, 50.0, 65.0, 80.0, 89.0] {
            for k in 0..12 {
                for fix in [true, fov.is_none()] {
                    starts.push((f, el, 30.0 * k as f64, fix));
                }
            }
        }
    }
    starts.dedup();
    let rms = |cam: &Camera| {
        (world.iter().zip(image).map(|(p, q)| dist2(&cam.project(p).0, q).powi(2)).sum::<f64>() / n).sqrt()
    };
    let found: Vec<((f64, bool), f64, Camera)> = starts
        .par_iter()
        .filter_map(|&(f, el, az, fix)| {
            let range = spread * f / (0.3 * w);
            let (sa, ca, se, ce) = ((az / RAD).sin(), (az / RAD).cos(), (el / RAD).sin(), (el / RAD).cos());
            let eye = [cen[0] - range * sa * ce, cen[1] - range * ca * ce, cen[2] + range * se];
            let cam = Camera::look_at(eye, cen, f, w / 2.0, h / 2.0);
            let cam = refine_camera(&cam, world, image, fix);
            let e = rms(&cam);
            (e.is_finite() && cam.f > 0.0 && world.iter().all(|p| cam.project(p).1 > 0.0)).then_some((
                (f, fix),
                e,
                cam,
            ))
        })
        .collect();
    let keys: Vec<(f64, bool)> = fs.iter().flat_map(|&f| [(f, true), (f, false)]).collect();
    let mut best: Vec<(f64, Camera)> = keys
        .iter()
        .filter_map(|k0| {
            found
                .iter()
                .filter(|(k, ..)| k == k0)
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(_, e, cam)| (*e, *cam))
        })
        .collect();
    best.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut kept: Vec<(f64, Camera)> = vec![];
    for (e, cam) in best {
        if kept.iter().all(|(_, k)| {
            (k.f / cam.f - 1.0).abs() > 0.05
                || norm(&sub(&k.center(), &cam.center())) > 0.02 * norm(&sub(&k.center(), &cen))
        }) {
            kept.push((e, cam));
        }
    }
    kept
}

pub(super) fn control_starts(c: &Compiled, like: &Start) -> Vec<Start> {
    let placed: Vec<_> = c.controls.iter().filter_map(|k| Some((k, k.xy?))).collect();
    if placed.len() < 3 {
        return vec![];
    }
    let mut per_view = vec![];
    for v in 0..c.nv() {
        let (mut world, mut image) = (vec![], vec![]);
        for &(k, xy) in &placed {
            if let Some(q) = c.seen[v].get(&k.r) {
                world.push([xy[0], xy[1], k.z.unwrap_or(0.0)]);
                image.push(*q);
            }
        }
        let fov = c.specs[v].firm_fov();
        if world.len() < 4 && !(world.len() >= 3 && fov.is_some()) {
            return vec![];
        }
        let [w, h] = c.sizes[v];
        let cams = pnp(&world, &image, w, h, fov);
        if cams.is_empty() {
            return vec![];
        }
        per_view.push(cams);
    }
    let most = per_view.iter().map(|v| v.len()).max().unwrap_or(0);
    (0..most)
        .filter_map(|i| {
            let mut state = State::default();
            for (v, cams) in per_view.iter().enumerate() {
                state.cameras.insert(c.views[v].clone(), cams[i.min(cams.len() - 1)].1);
            }
            for &(k, xy) in &placed {
                state.positions.insert(c.refs[k.r].clone(), [xy[0], xy[1], k.z.unwrap_or(0.0)]);
            }
            warm_start(c, &state, like)
        })
        .collect()
}

pub(super) fn reseed_circles(c: &Compiled, prob: &Problem, p: &[f64]) -> Vec<f64> {
    let mut q = p.to_vec();
    let cams: Vec<Camera> = (0..c.nv()).map(|v| prob.cam(c, p, v)).collect();
    for (i, ci) in c.circles.iter().enumerate() {
        if ci.vertical {
            continue;
        }
        let z = p[prob.xo + 3 * ci.r + 2];
        let hits: Vec<V3> = ci
            .rims
            .iter()
            .flat_map(|rim| {
                let cam = cams[rim.v];
                let o = cam.center();
                rim.pts.iter().filter_map(move |pt| {
                    let d = cam.ray(pt);
                    let t = (z - o[2]) / d[2];
                    (d[2].abs() > 1e-9 && t > 0.0).then(|| add(&o, &d, t))
                })
            })
            .collect();
        if hits.len() < 3 {
            continue;
        }
        let m = hits.iter().fold([0.0; 3], |a, h| add(&a, h, 1.0 / hits.len() as f64));
        let rad = hits.iter().map(|h| (h[0] - m[0]).hypot(h[1] - m[1])).sum::<f64>() / hits.len() as f64;
        if rad.is_finite() && rad > 0.0 {
            q[prob.xo + 3 * ci.r] = m[0];
            q[prob.xo + 3 * ci.r + 1] = m[1];
            q[prob.ro + i] = rad;
        }
    }
    q
}

pub(super) fn warm_start(c: &Compiled, state: &State, like: &Start) -> Option<Start> {
    let cams: Vec<Camera> =
        c.views.iter().map(|v| state.cameras.get(v).copied()).collect::<Option<Vec<_>>>()?;
    let dz =
        if c.abs_z { 0.0 } else { state.positions.get(&c.refs[c.datum_ref]).map(|p| p[2]).unwrap_or(0.0) };
    let mut x_opt: Vec<Option<V3>> = Vec::with_capacity(c.n());
    for (r, nm) in c.refs.iter().enumerate() {
        if let Some(p) = state.positions.get(nm) {
            x_opt.push(Some(*p));
            continue;
        }
        if c.unpicked.contains(&r) {
            x_opt.push(None);
            continue;
        }
        let vs: Vec<(usize, V2)> = (0..c.nv()).filter_map(|v| c.seen[v].get(&r).map(|q| (v, *q))).collect();
        let rays: Vec<(V3, V3)> = vs.iter().map(|(v, q)| (cams[*v].center(), cams[*v].ray(q))).collect();
        let p = if rays.len() >= 2 {
            let mut a = vec![vec![0.0; 3]; 3];
            let mut b = vec![0.0; 3];
            for (o, d) in &rays {
                for i in 0..3 {
                    for j in 0..3 {
                        let m = if i == j { 1.0 } else { 0.0 } - d[i] * d[j];
                        a[i][j] += m;
                        b[i] += m * o[j];
                    }
                }
            }
            solve_small(&a, &b).map(|s| [s[0], s[1], s[2]])
        } else {
            None
        };
        let zt = dz + c.levels.iter().find(|l| l.refs.contains(&r)).and_then(|l| l.z).unwrap_or(0.0);
        let p = p.or_else(|| {
            let (o, d) = rays.first()?;
            if d[2].abs() < 1e-6 {
                return None;
            }
            Some(add(o, d, (zt - o[2]) / d[2]))
        })?;
        x_opt.push(Some(p));
    }
    c.seed_unpicked_metric(&mut x_opt);
    let mut x: Vec<V3> = x_opt.into_iter().map(|p| p.unwrap_or([0.0; 3])).collect();
    let mut radii: Vec<f64> = c
        .circles
        .iter()
        .enumerate()
        .map(|(i, ci)| {
            state.radii.get(&ci.name).copied().unwrap_or(like.radii.get(i).copied().unwrap_or(1.0))
        })
        .collect();
    for (i, ci) in c.circles.iter().enumerate() {
        if ci.vertical || state.radii.contains_key(&ci.name) || state.positions.contains_key(&c.refs[ci.r]) {
            continue;
        }
        let z = x[ci.r][2];
        let hits: Vec<V3> = ci
            .rims
            .iter()
            .flat_map(|rim| {
                let cam = cams[rim.v];
                let o = cam.center();
                rim.pts.iter().filter_map(move |q| {
                    let d = cam.ray(q);
                    let t = (z - o[2]) / d[2];
                    (d[2].abs() > 1e-9 && t > 0.0).then(|| add(&o, &d, t))
                })
            })
            .collect();
        if hits.len() < 3 {
            continue;
        }
        let m = hits.iter().fold([0.0; 3], |a, h| add(&a, h, 1.0 / hits.len() as f64));
        let rad = hits.iter().map(|h| (h[0] - m[0]).hypot(h[1] - m[1])).sum::<f64>() / hits.len() as f64;
        if rad.is_finite() && rad > 0.0 {
            x[ci.r] = [m[0], m[1], z];
            radii[i] = rad;
        }
    }
    Some(Start {
        wps: vec![],
        x,
        radii,
        orphans: like.orphans.clone(),
        loose: like.loose.clone(),
        notes: like.notes.clone(),
        ranges: None,
        cams: Some(cams),
    })
}
