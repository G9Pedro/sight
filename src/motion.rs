//! Multi-track bundle with piecewise linear motion and shared camera timing.
//! The fixed metric cameras define the spatial gauge. All times are seconds.
use crate::geom::{add, cross, dot, norm, row, sub, unit, Camera, V2, V3};
use crate::json::{json, Value};
use crate::linalg::{chol_solve, cholesky, Mat};

pub struct Capture {
    times_s: Vec<f64>,
    cameras: Vec<Sensor>,
    tracks: Vec<Track>,
    links: Vec<Link>,
    spans: Vec<Span>,
    shadows: Vec<Shadow>,
}
crate::json::record!(strict Capture {
    times_s: "timesS" field always,
    cameras: "cameras" field always,
    tracks: "tracks" field always,
    links: "links" optional always,
    spans: "spans" optional always,
    shadows: "shadows" optional always,
});

struct Sensor {
    camera: Camera,
    height: u32,
    offset_s: f64,
    readout_s: f64,
    fit_offset: bool,
    fit_readout: bool,
    offset: Option<usize>,
    readout: Option<usize>,
}
crate::json::record!(strict Sensor {
    camera: "camera" field always,
    height: "height" field always,
    offset_s: "offsetS" optional always,
    readout_s: "readoutS" optional always,
    fit_offset: "fitOffset" optional always,
    fit_readout: "fitReadout" optional always,
    @skip offset,
    @skip readout,
});

struct Track {
    id: String,
    observations: Vec<Pick>,
    acceleration_mps2: Option<V3>,
    sigma_accel_mps2: Option<f64>,
}
crate::json::record!(strict Track {
    id: "id" field always,
    observations: "observations" field always,
    acceleration_mps2: "accelerationMps2" optional always,
    sigma_accel_mps2: "sigmaAccelMps2" optional always,
});

struct Pick {
    camera: usize,
    time_s: f64,
    px: V2,
    sigma_px: f64,
}
crate::json::record!(strict Pick {
    camera: "camera" field always,
    time_s: "timeS" field always,
    px: "px" field always,
    sigma_px: "sigmaPx" field always,
});

struct Link {
    tracks: [usize; 2],
    length_m: f64,
    sigma_m: f64,
    alpha_per_k: f64,
    delta_k: Option<Vec<f64>>,
}
crate::json::record!(strict Link {
    tracks: "tracks" field always,
    length_m: "lengthM" field always,
    sigma_m: "sigmaM" field always,
    alpha_per_k: "alphaPerK" optional always,
    delta_k: "deltaK" optional always,
});

struct Span {
    // Left support, midpoint, right support. World Z is up.
    tracks: [usize; 3],
    sigma_m: f64,
    knot: usize,
    // Uniform load divided by flexural rigidity, or catenary parameter.
    load_over_ei: Option<f64>,
    catenary_a_m: Option<f64>,
}
crate::json::record!(strict Span {
    tracks: "tracks" field always,
    sigma_m: "sigmaM" field always,
    knot: "knot" field always,
    load_over_ei: "loadOverEi" optional always,
    catenary_a_m: "catenaryAM" optional always,
});

struct Shadow {
    tracks: [usize; 2],
    knot: usize,
    sun_direction: V3,
    sigma_m: f64,
}
crate::json::record!(strict Shadow {
    tracks: "tracks" field always,
    knot: "knot" field always,
    sun_direction: "sunDirection" field always,
    sigma_m: "sigmaM" field always,
});

struct System {
    h: Mat,
    rhs: Vec<f64>,
    cost: f64,
    count: usize,
    worst: (f64, usize),
}

impl System {
    fn new(n: usize) -> Self {
        Self { h: Mat::zeros(n), rhs: vec![0.; n], cost: 0., count: 0, worst: (0., 0) }
    }
    fn factor(&mut self, e: f64, sigma: f64, jac: &[(usize, f64)]) {
        let r = e / sigma;
        self.cost += r * r;
        if r.abs() > self.worst.0 {
            self.worst = (r.abs(), self.count);
        }
        self.count += 1;
        for &(i, a) in jac {
            self.rhs[i] -= (a / sigma) * r;
            for &(j, b) in jac {
                self.h.add(i, j, (a / sigma) * (b / sigma));
            }
        }
    }
    // Normalize units before testing for weak directions. Never use the LM
    // damping in the reported covariance or the observability check.
    fn factorize(&self, damping: f64) -> Option<(Mat, Vec<f64>)> {
        let mut h = self.h.clone();
        let scale: Vec<_> = (0..h.n).map(|i| h.at(i, i).sqrt().recip()).collect();
        for i in 0..h.n {
            for j in 0..h.n {
                h.set(i, j, h.at(i, j) * scale[i] * scale[j]);
            }
            h.add(i, i, damping);
        }
        let l = cholesky(&h)?;
        (0..h.n).all(|i| l.at(i, i) > 1e-6).then_some((l, scale))
    }
}

fn solve((l, s): &(Mat, Vec<f64>), b: &[f64]) -> Vec<f64> {
    let scaled: Vec<_> = b.iter().zip(s).map(|(a, b)| a * b).collect();
    chol_solve(l, &scaled).iter().zip(s).map(|(a, b)| a * b).collect()
}

fn xyz(x: &[f64], i: usize) -> V3 {
    [x[i], x[i + 1], x[i + 2]]
}

impl Capture {
    fn base(&self, t: usize, k: usize) -> usize {
        3 * (self.times_s.len() * t + k)
    }

    fn prepare(&mut self) -> crate::error::Result<Vec<f64>> {
        let n = self.times_s.len();
        if n < 2
            || self.tracks.is_empty()
            || self.cameras.len() < 2
            || self.tracks.len() * n > 64
            || self.cameras.len() > 32
            || self.times_s.windows(2).any(|w| w[1] <= w[0])
        {
            return Err("need increasing timesS, 2..32 cameras and 1..64 total track knots".into());
        }
        if self.cameras[0].fit_offset {
            return Err("camera 0 must anchor time".into());
        }
        let mut x = vec![0.; 3 * n * self.tracks.len()];
        for c in &mut self.cameras {
            let r = &c.camera.r;
            if c.height < 2
                || c.camera.f <= 0.
                || (0..3).any(|a| (norm(&row(r, a)) - 1.).abs() > 1e-5)
                || norm(&sub(&cross(&row(r, 0), &row(r, 1)), &row(r, 2))) > 1e-5
                || dot(&row(r, 0), &row(r, 1)).abs() > 1e-5
            {
                return Err("invalid camera rotation, height or focal length".into());
            }
            if c.fit_offset {
                c.offset = Some(x.len());
                x.push(c.offset_s);
            }
            if c.fit_readout {
                c.readout = Some(x.len());
                x.push(c.readout_s);
            }
        }
        for (i, t) in self.tracks.iter().enumerate() {
            if t.id.is_empty()
                || self.tracks[..i].iter().any(|s| s.id == t.id)
                || t.observations.len() < 2 * n
                || t.observations.iter().any(|o| {
                    o.camera >= self.cameras.len()
                        || o.sigma_px <= 0.
                        || o.px[1] < 0.
                        || o.px[1] >= self.cameras[o.camera].height as f64
                })
            {
                return Err(crate::Error::InvalidInput(format!("invalid track {}, need unique id, >=2 observations per knot on average, valid camera, row and positive sigmaPx",t.id)));
            }
            if t.acceleration_mps2.is_some() != t.sigma_accel_mps2.is_some()
                || t.sigma_accel_mps2.is_some_and(|s| s <= 0. || n < 3)
            {
                return Err("acceleration needs >=3 knots and positive sigmaAccelMps2".into());
            }
        }
        let valid = |ids: &[usize]| {
            ids.iter().enumerate().all(|(i, &v)| v < self.tracks.len() && !ids[..i].contains(&v))
        };
        for l in &self.links {
            if !valid(&l.tracks)
                || l.length_m <= 0.
                || l.sigma_m <= 0.
                || (l.alpha_per_k != 0. && l.delta_k.is_none())
                || l.delta_k
                    .as_ref()
                    .is_some_and(|d| d.len() != n || d.iter().any(|v| 1. + l.alpha_per_k * v <= 0.))
            {
                return Err("invalid length link or temperature series".into());
            }
        }
        for s in &self.spans {
            if !valid(&s.tracks)
                || s.knot >= n
                || s.sigma_m <= 0.
                || !matches!((s.load_over_ei,s.catenary_a_m),(Some(w),None) if w>=0.)
                    && !matches!((s.load_over_ei,s.catenary_a_m),(None,Some(a)) if a>0.)
            {
                return Err("invalid span, specify loadOverEi or catenaryAM".into());
            }
        }
        for s in &self.shadows {
            if !valid(&s.tracks)
                || s.knot >= n
                || s.sigma_m <= 0.
                || s.sun_direction[2] <= 0.
                || !norm(&s.sun_direction).is_finite()
            {
                return Err("invalid shadow, expected tip and top tracks and upward sunDirection".into());
            }
        }
        Ok(x)
    }

    fn assemble(&self, x: &[f64], seed: bool) -> Option<System> {
        let n = self.times_s.len();
        let mut sys = System::new(if seed { self.base(self.tracks.len(), 0) } else { x.len() });
        for (i, t) in self.tracks.iter().enumerate() {
            for o in &t.observations {
                let sensor = &self.cameras[o.camera];
                let c = &sensor.camera;
                let phase = (o.px[1] + 0.5) / sensor.height as f64 - 0.5;
                let time = o.time_s
                    + sensor.offset.map_or(sensor.offset_s, |j| x[j])
                    + phase * sensor.readout.map_or(sensor.readout_s, |j| x[j]);
                let k = self.times_s.partition_point(|&v| v <= time).clamp(1, n - 1) - 1;
                let dt = self.times_s[k + 1] - self.times_s[k];
                let u = (time - self.times_s[k]) / dt;
                if !(-0.25..=1.25).contains(&u) {
                    return None;
                }
                let a = self.base(i, k);
                let delta = sub(&xyz(x, a + 3), &xyz(x, a));
                let p = add(&xyz(x, a), &delta, u);
                let mut pixel = |r: f64, j: V3| {
                    let mut jac = Vec::with_capacity(8);
                    for (d, &derivative) in j.iter().enumerate() {
                        jac.push((a + d, (1. - u) * derivative));
                        jac.push((a + d + 3, u * derivative));
                    }
                    if !seed {
                        let rate = dot(&delta, &j) / dt;
                        if let Some(b) = sensor.offset {
                            jac.push((b, rate));
                        }
                        if let Some(b) = sensor.readout {
                            jac.push((b, phase * rate));
                        }
                    }
                    sys.factor(r, o.sigma_px, &jac);
                };
                if seed {
                    // Cross-multiplied pinhole equations are linear in the knots.
                    let q = c.undistort(&o.px);
                    for d in 0..2 {
                        let slope = (q[d] - [c.cx, c.cy][d]) / c.f;
                        pixel(c.t[d] - slope * c.t[2], add(&row(&c.r, d), &row(&c.r, 2), -slope));
                    }
                } else {
                    let (q, z) = c.project_ideal(&p);
                    if z <= 1e-8 {
                        return None;
                    }
                    let (pred, jd, _) = c.distort_with_jac(&q);
                    if crate::geom::dist2(&c.undistort(&pred), &q) > 1e-5 {
                        return None;
                    }
                    for d in 0..2 {
                        let mut j = [0.; 3];
                        for h in 0..2 {
                            let slope = (q[h] - [c.cx, c.cy][h]) / c.f;
                            let grad = add(&row(&c.r, h), &row(&c.r, 2), -slope);
                            j = add(&j, &grad, jd[d][h] * c.f / z);
                        }
                        pixel(pred[d] - o.px[d], j);
                    }
                }
            }
            if !seed {
                if let (Some(acc), Some(s)) = (t.acceleration_mps2, t.sigma_accel_mps2) {
                    for k in 1..n - 1 {
                        let l = self.times_s[k] - self.times_s[k - 1];
                        let r = self.times_s[k + 1] - self.times_s[k];
                        let (a, b) = (2. / (l * (l + r)), 2. / (r * (l + r)));
                        for (d, &acceleration) in acc.iter().enumerate() {
                            let j = self.base(i, k) + d;
                            sys.factor(
                                a * (x[j - 3] - x[j]) + b * (x[j + 3] - x[j]) - acceleration,
                                s,
                                &[(j - 3, a), (j, -a - b), (j + 3, b)],
                            );
                        }
                    }
                }
            }
        }
        if !seed {
            self.physics(x, &mut sys)?;
        }
        sys.cost.is_finite().then_some(sys)
    }

    fn physics(&self, x: &[f64], sys: &mut System) -> Option<()> {
        for l in &self.links {
            for k in 0..self.times_s.len() {
                let [a, b] = l.tracks.map(|i| self.base(i, k));
                let v = sub(&xyz(x, a), &xyz(x, b));
                if norm(&v) < 1e-12 {
                    return None;
                }
                let mut jac = Vec::new();
                for (d, g) in unit(&v).into_iter().enumerate() {
                    jac.extend([(a + d, g), (b + d, -g)]);
                }
                let target = l.length_m * (1. + l.alpha_per_k * l.delta_k.as_ref().map_or(0., |t| t[k]));
                sys.factor(norm(&v) - target, l.sigma_m, &jac);
            }
        }
        for s in &self.spans {
            let [a, m, b] = s.tracks.map(|i| self.base(i, s.knot));
            let dx = x[b] - x[a];
            let dy = x[b + 1] - x[a + 1];
            let length = dx.hypot(dy);
            if length < 1e-9 {
                return None;
            }
            let (sag, deriv) = if let Some(w) = s.load_over_ei {
                (5. * w * length.powi(4) / 384., 5. * w * length.powi(3) / 96.)
            } else {
                let scale = s.catenary_a_m?;
                let h = length / (2. * scale);
                (2. * scale * (h / 2.).sinh().powi(2), 0.5 * h.sinh())
            };
            sys.factor(x[a + 2] - x[b + 2], s.sigma_m, &[(a + 2, 1.), (b + 2, -1.)]);
            for d in 0..2 {
                sys.factor(
                    x[m + d] - 0.5 * (x[a + d] + x[b + d]),
                    s.sigma_m,
                    &[(m + d, 1.), (a + d, -0.5), (b + d, -0.5)],
                );
            }
            let (gx, gy) = (deriv * dx / length, deriv * dy / length);
            sys.factor(
                x[m + 2] - 0.5 * (x[a + 2] + x[b + 2]) + sag,
                s.sigma_m,
                &[(m + 2, 1.), (a + 2, -0.5), (b + 2, -0.5), (a, -gx), (b, gx), (a + 1, -gy), (b + 1, gy)],
            );
        }
        for s in &self.shadows {
            let [a, b] = s.tracks.map(|i| self.base(i, s.knot));
            let v = sub(&xyz(x, b), &xyz(x, a));
            let sun = unit(&s.sun_direction);
            if dot(&v, &sun) <= 0. {
                return None;
            }
            let u = unit(&cross(&sun, if sun[2] > 0.9 { &[1., 0., 0.] } else { &[0., 0., 1.] }));
            for axis in [u, cross(&sun, &u)] {
                let mut jac = Vec::new();
                for (d, &component) in axis.iter().enumerate() {
                    jac.extend([(a + d, -component), (b + d, component)]);
                }
                sys.factor(dot(&axis, &v), s.sigma_m, &jac);
            }
        }
        Some(())
    }
}

fn unavailable(reason: &str) -> Value {
    json!({"status":"unavailable","reason":reason})
}

pub fn run(input: Value) -> crate::error::Result<Value> {
    solve_request(crate::json::from_value(input)?)
}

pub fn solve_request(request: Capture) -> crate::error::Result<Value> {
    let mut data = request;
    let mut x = data.prepare()?;
    let Some(seed) = data.assemble(&x, true) else {
        return Ok(unavailable("check time coverage and calibration"));
    };
    let Some(f) = seed.factorize(0.) else {
        return Ok(unavailable("rank deficient ray bundle, add independent views across the trajectory"));
    };
    x[..seed.h.n].copy_from_slice(&solve(&f, &seed.rhs));
    let Some(mut sys) = data.assemble(&x, false) else {
        return Ok(unavailable("invalid initial depth, distortion or physical configuration"));
    };
    let mut lambda = 1e-4;
    let mut converged = false;
    for _ in 0..80 {
        let Some(f) = sys.factorize(lambda) else {
            break;
        };
        if sys.rhs.iter().zip(&f.1).all(|(r, s)| (r * s).abs() < 1e-7) {
            converged = true;
            break;
        }
        let step = solve(&f, &sys.rhs);
        let trial: Vec<_> = x.iter().zip(step).map(|(a, b)| a + b).collect();
        if let Some(next) = data.assemble(&trial, false).filter(|t| t.cost < sys.cost) {
            let gain = sys.cost - next.cost;
            x = trial;
            sys = next;
            if gain < 1e-12 * (1. + sys.cost) && lambda < 1e-3 {
                converged = true;
                break;
            }
            lambda = (lambda * 0.25).max(1e-12);
        } else {
            lambda *= 10.;
        }
    }
    if !converged {
        return Ok(unavailable("joint motion and timing fit did not converge"));
    }
    let Some(f) = sys.factorize(0.) else {
        return Ok(unavailable("unobservable motion or timing, fix clocks or add diverse rows and motion"));
    };
    let dof = sys.count.saturating_sub(x.len());
    if dof == 0 {
        return Ok(unavailable("no residual degrees of freedom, add independent observations"));
    }
    let chi = sys.cost / dof as f64;
    let witness = json!({"reducedChiSquared":chi,"degreesOfFreedom":dof,"maxAbsSigma":sys.worst.0,"worstFactorRow":sys.worst.1});
    if chi > 4. || sys.worst.0 > 5. {
        return Ok(json!({"status":"unavailable","reason":"residual conflict","fit":witness}));
    }
    let cov: Vec<_> = (0..x.len())
        .map(|j| {
            let mut e = vec![0.; x.len()];
            e[j] = 1.;
            solve(&f, &e)
        })
        .collect();
    if cov.iter().flatten().any(|a| !a.is_finite()) {
        return Ok(unavailable("nonfinite covariance"));
    }
    let sigma = |i: usize| (cov[i][i] * chi.max(1.)).sqrt();
    // Unit normalization alone can turn roundoff in a stationary track into a
    // formally independent clock column. Reject timing uncertainty on the
    // scale of the entire recording, even for an invertible normal matrix.
    let duration = data.times_s[data.times_s.len() - 1] - data.times_s[0];
    if data
        .cameras
        .iter()
        .flat_map(|c| [c.offset, c.readout])
        .flatten()
        .any(|i| !sigma(i).is_finite() || sigma(i) >= duration)
    {
        return Ok(unavailable("timing unresolved over recording duration"));
    }
    let sensors: Vec<_> = data
        .cameras
        .iter()
        .map(|c| {
            json!({
                "offsetS": c.offset.map_or(c.offset_s, |i| x[i]),
                "offsetSigmaS": c.offset.map(sigma),
                "readoutS": c.readout.map_or(c.readout_s, |i| x[i]),
                "readoutSigmaS": c.readout.map(sigma)
            })
        })
        .collect();
    let tracks: Vec<_> = data
        .tracks
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let knots: Vec<_> = data
                .times_s
                .iter()
                .enumerate()
                .map(|(k, time)| {
                    let a = data.base(i, k);
                    json!({"timeS":time,"positionM":xyz(&x,a),"sigmaM":([a,a+1,a+2].map(sigma))})
                })
                .collect();
            let segments: Vec<_> = data
                .times_s
                .windows(2)
                .enumerate()
                .map(|(k, w)| {
                    let a = data.base(i, k);
                    let b = a + 3;
                    let dt = w[1] - w[0];
                    let delta = sub(&xyz(&x, b), &xyz(&x, a));
                    let diff_cov = |d: usize, e: usize| {
                        (cov[a + d][a + e] + cov[b + d][b + e] - cov[a + d][b + e] - cov[b + d][a + e])
                            * chi.max(1.)
                    };
                    let sd = [0, 1, 2].map(|d| diff_cov(d, d).max(0.).sqrt());
                    let u = unit(&delta);
                    let mut v = 0.;
                    for d in 0..3 {
                        for e in 0..3 {
                            v += u[d] * u[e] * diff_cov(d, e);
                        }
                    }
                    json!({
                        "deltaM": delta,
                        "deltaSigmaM": sd,
                        "speedMps": norm(&delta)/dt,
                        "speedSigmaMps": (norm(&delta)>2.*norm(&sd)).then(||v.max(0.).sqrt()/dt)
                    })
                })
                .collect();
            json!({"id":t.id,"knots":knots,"segments":segments})
        })
        .collect();
    Ok(json!({"status":"ok","fit":witness,"tracks":tracks,"cameras":sensors,
        "uncertainty":"local 1 sigma conditional on fixed cameras, input noise and motion model"}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn documented_example_matches_displacement() {
        let example =
            include_str!("../docs/motion.md").split("```json").nth(1).unwrap().split("```").next().unwrap();
        let report = run(crate::json::from_str(example).unwrap()).unwrap();
        let segment = &report["tracks"][0]["segments"][0];
        assert!((segment["deltaM"][0].as_f64().unwrap() - 0.5).abs() < 1e-10);
    }
    #[test]
    fn coupled_span_thermal_and_shadow_residuals() {
        let mut input = scene();
        input["cameras"][1]["fitOffset"] = json!(false);
        input["cameras"][1]["fitReadout"] = json!(false);
        let mut tracks = Vec::new();
        for i in 0..3 {
            let mut picks = Vec::new();
            for k in 0..2 {
                let length = 2. + 0.02 * k as f64;
                let sag = if k == 0 { 0.01 } else { 10. * ((length / 20_f64).cosh() - 1.) };
                let p = [(i as f64 - 1.) * length / 2., 0., if i == 1 { 5. - sag } else { 5. }];
                for j in 0..3 {
                    let c: Camera = crate::json::from_value(input["cameras"][j]["camera"].clone()).unwrap();
                    picks.push(json!({"camera":j,"timeS":k,"px":c.project(&p).0,"sigmaPx":0.01}));
                }
            }
            tracks.push(json!({"id":format!("track-{i}"),"observations":picks}));
        }
        input["tracks"] = json!(tracks);
        input["links"] =
            json!([{"tracks":[0,2],"lengthM":2,"sigmaM":0.0001,"alphaPerK":0.001,"deltaK":[0,10]}]);
        input["spans"] = json!([
            {"tracks":[0,1,2],"knot":0,"loadOverEi":0.048,"sigmaM":0.0001},
            {"tracks":[0,1,2],"knot":1,"catenaryAM":10,"sigmaM":0.0001}
        ]);
        input["shadows"] = json!([{"tracks":[1,2],"knot":0,"sunDirection":[1,0,0.01],"sigmaM":0.0001}]);
        let report = run(input.clone()).unwrap();
        assert_eq!(report["status"], "ok", "{report}");
        input["links"][0]["deltaK"] = json!([0, 100]);
        assert_eq!(run(input).unwrap()["status"], "unavailable");
    }
    fn scene() -> Value {
        let mut picks = Vec::new();
        let mut cameras = Vec::new();
        for i in 0..3 {
            let c = Camera {
                f: 800.,
                cx: 640.,
                cy: 360.,
                r: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
                t: [i as f64 - 1., 0., 0.],
                k1: 0.,
            };
            cameras.push(json!({"camera":c,"height":720,"fitOffset":i==1,"fitReadout":i==1}));
            for k in 1..10 {
                let t = k as f64 / 10.;
                let p = c.project(&[t, 2. * t - 1., 5.]).0;
                let timestamp = if i == 1 { t - 0.03 - 0.014 * ((p[1] + 0.5) / 720. - 0.5) } else { t };
                picks.push(json!({"camera":i,"timeS":timestamp,"px":p,"sigmaPx":0.1}));
            }
        }
        json!({"timesS":[0,1],"cameras":cameras,"tracks":[{"id":"corner","observations":picks}]})
    }
    #[test]
    fn recovers_shared_timing_and_velocity() {
        let result = run(scene()).unwrap();
        assert_eq!(result["status"], "ok", "{result}");
        let c = &result["cameras"][1];
        assert!((c["offsetS"].as_f64().unwrap() - 0.03).abs() < 1e-7);
        assert!((c["readoutS"].as_f64().unwrap() - 0.014).abs() < 1e-7);
        let s = &result["tracks"][0]["segments"][0];
        assert!((s["speedMps"].as_f64().unwrap() - 5f64.sqrt()).abs() < 1e-7);
        assert!(s["speedSigmaMps"].as_f64().unwrap() > 0.);
    }
    #[test]
    fn refuses_static_timing_and_bad_pixels() {
        let mut input = scene();
        input["tracks"][0]["observations"][0]["px"][0] = json!(1000.);
        assert_eq!(run(input).unwrap()["status"], "unavailable");
        let mut input = scene();
        for p in input["tracks"][0]["observations"].as_array_mut().unwrap() {
            p["px"] = json!([480. + 160. * p["camera"].as_f64().unwrap(), 360.]);
        }
        assert_eq!(run(input).unwrap()["status"], "unavailable");
    }
}
