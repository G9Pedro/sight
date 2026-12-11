use crate::auto_types::SparseModel;
use crate::geom::{add, cross, dot, mv3, norm, sub, unit, M3, RAD, V3};
use crate::linalg::{solve_small, sym_eig};
use serde::{Deserialize, Serialize};

pub const UP_RIGHT_NULL: &str = "camera-right-null-space";
pub const UP_PLANE: &str = "dominant-plane-normal";
pub const UP_CAMERA: &str = "camera-up-average";
pub const FOCUS_AXES: &str = "optical-axis-intersection";
pub const FOCUS_POINTS: &str = "point-median";
pub const FOCUS_CAMERAS: &str = "camera-centroid";
const LOW_CONFIDENCE: f64 = 0.5;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UprightTransform {
    pub rotation: [f64; 9],
    pub translation: [f64; 3],
    pub up_axis: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneFrame {
    pub up: [f64; 3],
    pub up_confidence: f64,
    pub up_method: String,
    pub low_confidence: bool,
    pub focus: [f64; 3],
    pub focus_method: String,
    pub radius: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ground_height: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ground_confidence: Option<f64>,
    pub to_upright: UprightTransform,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

#[derive(Clone, Copy, Debug)]
pub struct View {
    pub r_w2c: M3,
    pub center: V3,
}

impl View {
    fn right(&self) -> V3 {
        [self.r_w2c[0], self.r_w2c[1], self.r_w2c[2]]
    }
    fn up(&self) -> V3 {
        [-self.r_w2c[3], -self.r_w2c[4], -self.r_w2c[5]]
    }
    fn forward(&self) -> V3 {
        [self.r_w2c[6], self.r_w2c[7], self.r_w2c[8]]
    }
}

fn finite(v: &V3) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    v[v.len() / 2]
}

fn mean_dir(vs: impl Iterator<Item = V3>) -> V3 {
    let s = vs.fold([0.0; 3], |a, v| add(&a, &v, 1.0));
    s
}

fn scatter(vs: &[V3], w: &[f64]) -> (Vec<f64>, Vec<V3>) {
    let mut m = vec![vec![0.0; 3]; 3];
    let sw: f64 = w.iter().sum::<f64>().max(1e-300);
    for (v, &wi) in vs.iter().zip(w) {
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += wi * v[i] * v[j] / sw;
            }
        }
    }
    let (vals, vecs) = sym_eig(&m);
    (vals, vecs.iter().map(|v| [v[0], v[1], v[2]]).collect())
}

fn angle_deg(sine: f64) -> f64 {
    sine.abs().min(1.0).asin() * RAD
}

struct UpEstimate {
    up: V3,
    confidence: f64,
    method: &'static str,
}

// A gimbal holds roll at zero, so gravity is orthogonal to every camera's right vector: it is the
// null direction of the right vectors' scatter. That needs the cameras to look in different
// horizontal directions; when they do not, the answer comes from the dominant plane of the points,
// or failing that from the cameras' own up vectors.
fn estimate_up(views: &[View], points: &[V3], notes: &mut Vec<String>) -> UpEstimate {
    let rights: Vec<V3> = views.iter().map(View::right).collect();
    let cam_up = mean_dir(views.iter().map(View::up));
    let cam_fwd = mean_dir(views.iter().map(View::forward));
    let n = views.len();
    let mut w = vec![1.0; n];
    let (mut vals, mut vecs) = scatter(&rights, &w);
    for _ in 0..4 {
        let axis = vecs[0];
        for (wi, r) in w.iter_mut().zip(&rights) {
            let e = dot(r, &axis) / 0.05;
            *wi = 1.0 / (1.0 + e * e);
        }
        let s = scatter(&rights, &w);
        vals = s.0;
        vecs = s.1;
    }
    let axis = unit(&vecs[0]);
    let span_deg = angle_deg((vals[1].max(0.0) / (vals[1].max(0.0) + vals[2].max(1e-300))).sqrt());
    let mut resid: Vec<f64> = rights.iter().map(|r| angle_deg(dot(r, &axis))).collect();
    let inliers = resid.iter().filter(|a| **a < 5.0).count() as f64 / n.max(1) as f64;
    let sigma_deg = 1.4826 * median(&mut resid);
    let dir_err_deg = sigma_deg / ((span_deg / RAD).sin().max(1e-6) * (n as f64).sqrt());
    let clamp01 = |x: f64| x.clamp(0.0, 1.0);
    let mut conf = clamp01(span_deg / 6.0) * clamp01(1.0 - sigma_deg / 8.0) * clamp01(1.0 - dir_err_deg / 3.0) * inliers;
    if n >= 3 && span_deg >= 2.0 && conf > 0.0 {
        let along_up = dot(&axis, &unit(&cam_up)) * norm(&cam_up) / n as f64;
        let along_fwd = dot(&axis, &unit(&cam_fwd)) * norm(&cam_fwd) / n as f64;
        let sign = if along_up.abs() > 0.2 {
            along_up.signum()
        } else if along_fwd.abs() > 0.2 {
            conf *= 0.7;
            notes.push("up sign taken from the viewing direction: the cameras look along the up axis, so they are assumed to look down".into());
            -along_fwd.signum()
        } else {
            conf *= 0.3;
            notes.push("up sign is ambiguous: neither the camera up vectors nor the viewing direction pick a side".into());
            if along_up >= 0.0 { 1.0 } else { -1.0 }
        };
        return UpEstimate { up: [axis[0] * sign, axis[1] * sign, axis[2] * sign], confidence: conf, method: UP_RIGHT_NULL };
    }
    // Zero roll still pins up to the plane orthogonal to the shared right vector; within it the
    // cameras' up is off by their pitch.
    let shared_right = unit(&vecs[2]);
    let mut guess = add(&cam_up, &shared_right, -dot(&cam_up, &shared_right));
    if norm(&guess) < 1e-9 {
        guess = cam_up;
    }
    if norm(&guess) < 1e-9 {
        notes.push("up could not be estimated: camera up vectors cancel out".into());
        return UpEstimate { up: [0.0, 0.0, 1.0], confidence: 0.0, method: UP_CAMERA };
    }
    let guess = unit(&guess);
    if let Some((normal, frac)) = dominant_plane(points) {
        let normal = if dot(&normal, &guess) < 0.0 { [-normal[0], -normal[1], -normal[2]] } else { normal };
        if dot(&normal, &guess) > (45.0 / RAD).cos() && frac >= 0.3 {
            notes.push(format!("cameras share one heading, so up is the normal of the dominant plane ({:.0}% of the sparse points)", 100.0 * frac));
            return UpEstimate { up: normal, confidence: (0.15 + frac).min(0.6), method: UP_PLANE };
        }
    }
    notes.push("cameras share one heading and no ground-like plane was found: up is the average camera up, which is off by the camera pitch".into());
    UpEstimate { up: guess, confidence: 0.2, method: UP_CAMERA }
}

fn lcg(state: &mut u64) -> usize {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*state >> 33) as usize
}

fn dominant_plane(points: &[V3]) -> Option<(V3, f64)> {
    if points.len() < 40 {
        return None;
    }
    let step = (points.len() / 4000).max(1);
    let pts: Vec<V3> = points.iter().step_by(step).copied().collect();
    let centre = [0, 1, 2].map(|k| median(&mut pts.iter().map(|p| p[k]).collect::<Vec<_>>()));
    let scale = median(&mut pts.iter().map(|p| norm(&sub(p, &centre))).collect::<Vec<_>>());
    if !(scale > 0.0) {
        return None;
    }
    let tol = 0.02 * scale;
    let mut seed = 0x5eed_u64;
    let mut best: (usize, V3, f64) = (0, [0.0; 3], 0.0);
    for _ in 0..400 {
        let (a, b, c) = (pts[lcg(&mut seed) % pts.len()], pts[lcg(&mut seed) % pts.len()], pts[lcg(&mut seed) % pts.len()]);
        let nrm = cross(&sub(&b, &a), &sub(&c, &a));
        if norm(&nrm) < 1e-9 * scale * scale {
            continue;
        }
        let nrm = unit(&nrm);
        let d = dot(&nrm, &a);
        let count = pts.iter().filter(|p| (dot(&nrm, p) - d).abs() < tol).count();
        if count > best.0 {
            best = (count, nrm, d);
        }
    }
    if best.0 < 20 {
        return None;
    }
    let inl: Vec<V3> = pts.iter().filter(|p| (dot(&best.1, p) - best.2).abs() < tol).copied().collect();
    let mean = inl.iter().fold([0.0; 3], |a, p| add(&a, p, 1.0 / inl.len() as f64));
    let rel: Vec<V3> = inl.iter().map(|p| sub(p, &mean)).collect();
    let (_, vecs) = scatter(&rel, &vec![1.0; rel.len()]);
    Some((unit(&vecs[0]), best.0 as f64 / pts.len() as f64))
}

// The point every camera looks at: least-squares closest point to all optical axes.
fn axis_focus(views: &[View]) -> Option<V3> {
    if views.len() < 3 {
        return None;
    }
    let dirs: Vec<V3> = views.iter().map(|v| unit(&v.forward())).collect();
    let (vals, _) = scatter(&dirs, &vec![1.0; dirs.len()]);
    // Parallel axes meet nowhere: the two smaller eigenvalues measure how far the axes fan out.
    if vals[1] < 0.004 {
        return None;
    }
    let mut w = vec![1.0; views.len()];
    let mut focus = [0.0; 3];
    for _ in 0..4 {
        let mut a = vec![vec![0.0; 3]; 3];
        let mut b = vec![0.0; 3];
        for ((v, d), &wi) in views.iter().zip(&dirs).zip(&w) {
            for i in 0..3 {
                for j in 0..3 {
                    let m = wi * (if i == j { 1.0 } else { 0.0 } - d[i] * d[j]);
                    a[i][j] += m;
                    b[i] += m * v.center[j];
                }
            }
        }
        let x = solve_small(&a, &b)?;
        focus = [x[0], x[1], x[2]];
        let miss: Vec<f64> = views.iter().zip(&dirs).map(|(v, d)| norm(&cross(&sub(&focus, &v.center), d))).collect();
        let s = median(&mut miss.clone()).max(1e-12);
        for (wi, m) in w.iter_mut().zip(&miss) {
            *wi = 1.0 / (1.0 + (m / (3.0 * s)).powi(2));
        }
    }
    if !finite(&focus) {
        return None;
    }
    let ahead = views.iter().zip(&dirs).filter(|(v, d)| dot(&sub(&focus, &v.center), d) > 0.0).count();
    let mut dist: Vec<f64> = views.iter().map(|v| norm(&sub(&focus, &v.center))).collect();
    let radius = median(&mut dist);
    let mut miss: Vec<f64> = views.iter().zip(&dirs).map(|(v, d)| norm(&cross(&sub(&focus, &v.center), d))).collect();
    (ahead * 10 >= views.len() * 7 && median(&mut miss) < 0.5 * radius).then_some(focus)
}

// The lowest well-populated level of the sparse points along up, in the output frame: the ground
// plane is dot(x, up) = height.
fn ground_height(views: &[View], points: &[V3], up: &V3, focus: &V3, radius: f64) -> Option<(f64, f64)> {
    let near: Vec<f64> = points
        .iter()
        .filter(|p| {
            let d = sub(p, focus);
            let h = dot(&d, up);
            norm(&add(&d, up, -h)) < 2.5 * radius
        })
        .map(|p| dot(p, up))
        .collect();
    if near.len() < 60 || !(radius > 0.0) {
        return None;
    }
    let mut h = near;
    h.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let band = 0.03 * radius;
    let mut counts = vec![0usize; h.len()];
    let mut j = 0;
    for i in 0..h.len() {
        while j < h.len() && h[j] <= h[i] + band {
            j += 1;
        }
        counts[i] = j - i;
    }
    let peak = counts.iter().copied().max().unwrap_or(0);
    let need = (peak / 2).max(h.len() * 3 / 100).max(15);
    let i = counts.iter().position(|&c| c >= need)?;
    let level = h[i + counts[i] / 2];
    let support = h.iter().filter(|x| (**x - level).abs() <= band).count() as f64 / h.len() as f64;
    let mut cam_h: Vec<f64> = views.iter().map(|v| dot(&v.center, up)).collect();
    cam_h.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let below_cameras = level < cam_h[cam_h.len() / 10];
    // Points well under the level mean a slope or a hill, where no single ground height is right.
    let under = h.iter().filter(|x| **x < level - 2.0 * band).count() as f64 / h.len() as f64;
    let confidence = (support / 0.15).min(1.0) * (1.0 - under / 0.3).max(0.0) * if below_cameras { 1.0 } else { 0.3 };
    (confidence >= 0.1).then_some((level, confidence))
}

fn upright(up: &V3, focus: &V3, views: &[View]) -> UprightTransform {
    let horizontal = |v: &V3| add(v, up, -dot(v, up));
    let mut ez = views.iter().map(|v| horizontal(&sub(&v.center, focus))).find(|v| norm(v) > 1e-9).unwrap_or([0.0; 3]);
    if norm(&ez) < 1e-9 {
        let k = (0..3).min_by(|&a, &b| up[a].abs().partial_cmp(&up[b].abs()).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(0);
        let mut e = [0.0; 3];
        e[k] = 1.0;
        ez = horizontal(&e);
    }
    let ez = unit(&ez);
    let ex = unit(&cross(up, &ez));
    let rotation = [ex[0], ex[1], ex[2], up[0], up[1], up[2], ez[0], ez[1], ez[2]];
    let t = mv3(&rotation, focus);
    UprightTransform { rotation, translation: [-t[0], -t[1], -t[2]], up_axis: "y".into() }
}

pub fn estimate(views: &[View], points: &[V3]) -> Option<SceneFrame> {
    let views: Vec<View> = views.iter().filter(|v| finite(&v.center) && v.r_w2c.iter().all(|x| x.is_finite())).copied().collect();
    if views.is_empty() {
        return None;
    }
    let points: Vec<V3> = points.iter().filter(|p| finite(p)).copied().collect();
    let mut notes = vec![];
    let est = estimate_up(&views, &points, &mut notes);
    let up = unit(&est.up);
    let n = views.len() as f64;
    let centroid = views.iter().fold([0.0; 3], |a, v| add(&a, &v.center, 1.0 / n));
    let (focus, focus_method) = match axis_focus(&views) {
        Some(f) => (f, FOCUS_AXES),
        None if points.len() >= 20 => {
            notes.push("optical axes do not converge on one point: focus is the median of the sparse points".into());
            ([0, 1, 2].map(|k| median(&mut points.iter().map(|p| p[k]).collect::<Vec<_>>())), FOCUS_POINTS)
        }
        None => {
            notes.push("optical axes do not converge and there are too few points: focus is the camera centroid".into());
            (centroid, FOCUS_CAMERAS)
        }
    };
    let mut dist: Vec<f64> = views.iter().map(|v| norm(&sub(&v.center, &focus))).collect();
    let mut radius = median(&mut dist);
    if !(radius > 0.0) {
        radius = median(&mut points.iter().map(|p| norm(&sub(p, &focus))).collect::<Vec<_>>());
    }
    let ground = if est.confidence >= LOW_CONFIDENCE { ground_height(&views, &points, &up, &focus, radius) } else { None };
    let low_confidence = est.confidence < LOW_CONFIDENCE;
    if low_confidence {
        notes.push(format!("up is low confidence ({:.2}): check it before relying on it", est.confidence));
    }
    Some(SceneFrame {
        up,
        up_confidence: est.confidence,
        up_method: est.method.into(),
        low_confidence,
        focus,
        focus_method: focus_method.into(),
        radius,
        ground_height: ground.map(|g| g.0),
        ground_confidence: ground.map(|g| g.1),
        to_upright: upright(&up, &focus, &views),
        notes,
    })
}

pub fn scene_frame(model: &SparseModel) -> Option<SceneFrame> {
    let views: Vec<View> = model.poses.iter().filter(|p| p.registered).map(|p| View { r_w2c: p.r_w2c, center: p.center() }).collect();
    let points: Vec<V3> = model.tracks.iter().map(|t| t.xyz).collect();
    estimate(&views, &points)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::rodrigues;

    struct Rng(u64);
    impl Rng {
        fn unit(&mut self) -> f64 {
            (lcg(&mut self.0) % 1_000_000) as f64 / 1_000_000.0
        }
        fn sym(&mut self) -> f64 {
            2.0 * self.unit() - 1.0
        }
    }

    // A camera at `c` looking at `target` with zero roll about gravity `g`, then rolled by `roll` rad.
    fn look_at(c: V3, target: V3, g: &V3, roll: f64) -> View {
        let fwd = unit(&sub(&target, &c));
        let right = unit(&cross(&fwd, g));
        let down = cross(&fwd, &right);
        let (s, k) = roll.sin_cos();
        let r = add(&[right[0] * k, right[1] * k, right[2] * k], &down, s);
        let d = cross(&fwd, &r);
        View { r_w2c: [r[0], r[1], r[2], d[0], d[1], d[2], fwd[0], fwd[1], fwd[2]], center: c }
    }

    // World frame with gravity `g`: two horizontal axes and g.
    fn basis(g: &V3) -> (V3, V3) {
        let a = unit(&cross(g, &[0.3, 0.1, 0.9]));
        (a, cross(g, &a))
    }

    fn orbit(g: &V3, target: V3, n: usize, arc_deg: f64, radius: f64, height: impl Fn(f64) -> f64) -> Vec<View> {
        let (a, b) = basis(g);
        (0..n)
            .map(|i| {
                let t = arc_deg / RAD * i as f64 / n as f64;
                let c = add(&add(&add(&target, &a, radius * t.cos()), &b, radius * t.sin()), g, height(t));
                look_at(c, target, g, 0.0)
            })
            .collect()
    }

    fn angle_between(a: &V3, b: &V3) -> f64 {
        dot(&unit(a), &unit(b)).clamp(-1.0, 1.0).acos() * RAD
    }

    fn tilted_gravity() -> V3 {
        mv3(&rodrigues(&[0.4, -0.3, 1.1]), &[0.0, -1.0, 0.0])
    }

    #[test]
    fn full_orbit_gives_up_focus_and_radius() {
        let g = tilted_gravity();
        let target = [3.0, -1.0, 7.0];
        let views = orbit(&g, target, 72, 360.0, 10.0, |_| 4.0);
        let s = estimate(&views, &[]).unwrap();
        assert!(angle_between(&s.up, &g) < 0.01, "{:?}", s.up);
        assert_eq!(s.up_method, UP_RIGHT_NULL);
        assert!(s.up_confidence > 0.95 && !s.low_confidence);
        assert!(norm(&sub(&s.focus, &target)) < 1e-6);
        assert_eq!(s.focus_method, FOCUS_AXES);
        assert!((s.radius - 116f64.sqrt()).abs() < 1e-6);
        assert!(s.ground_height.is_none());
    }

    #[test]
    fn partial_arc_still_finds_up_and_focus() {
        let g = tilted_gravity();
        let target = [0.5, 2.0, -4.0];
        let views = orbit(&g, target, 24, 40.0, 12.0, |_| 5.0);
        let s = estimate(&views, &[]).unwrap();
        assert!(angle_between(&s.up, &g) < 0.01);
        assert_eq!(s.up_method, UP_RIGHT_NULL);
        assert!(s.up_confidence > 0.8, "{}", s.up_confidence);
        assert!(norm(&sub(&s.focus, &target)) < 1e-6);
    }

    #[test]
    fn tilted_orbit_plane_does_not_tilt_up() {
        let g = tilted_gravity();
        let target = [0.0, 0.0, 0.0];
        // The drone climbs across the orbit: its centres lie in a plane 25 degrees off level.
        let slope = (25.0 / RAD).tan();
        let views = orbit(&g, target, 60, 360.0, 10.0, |t| 6.0 + 10.0 * slope * t.cos());
        let centres: Vec<V3> = views.iter().map(|v| v.center).collect();
        let mean = centres.iter().fold([0.0; 3], |a, p| add(&a, p, 1.0 / centres.len() as f64));
        let rel: Vec<V3> = centres.iter().map(|p| sub(p, &mean)).collect();
        let plane_normal = scatter(&rel, &vec![1.0; rel.len()]).1[0];
        assert!(angle_between(&plane_normal, &g).min(angle_between(&plane_normal, &[-g[0], -g[1], -g[2]])) > 20.0);
        let s = estimate(&views, &[]).unwrap();
        assert!(angle_between(&s.up, &g) < 0.01);
        assert!(norm(&sub(&s.focus, &target)) < 1e-6);
        assert!(!s.low_confidence);
    }

    #[test]
    fn noisy_orbit_with_rolled_outliers_stays_upright() {
        let g = tilted_gravity();
        let target = [1.0, 1.0, 1.0];
        let (a, b) = basis(&g);
        let mut rng = Rng(7);
        let views: Vec<View> = (0..60)
            .map(|i| {
                let t = 300.0 / RAD * i as f64 / 60.0;
                let c = add(&add(&add(&target, &a, 9.0 * t.cos()), &b, 9.0 * t.sin()), &g, 3.0 + 0.3 * rng.sym());
                let aim = add(&add(&target, &a, 0.4 * rng.sym()), &b, 0.4 * rng.sym());
                let roll = if i % 15 == 3 { 0.35 } else { 0.01 * rng.sym() };
                look_at(c, aim, &g, roll)
            })
            .collect();
        let s = estimate(&views, &[]).unwrap();
        assert!(angle_between(&s.up, &g) < 1.0, "{}", angle_between(&s.up, &g));
        assert!(s.up_confidence > 0.6, "{}", s.up_confidence);
        assert!(norm(&sub(&s.focus, &target)) < 0.5);
    }

    fn ground_points(g: &V3, origin: V3, level: f64, n: usize, half: f64, rng: &mut Rng) -> Vec<V3> {
        let (a, b) = basis(g);
        (0..n).map(|_| add(&add(&add(&origin, &a, half * rng.sym()), &b, half * rng.sym()), g, level + 0.01 * rng.sym())).collect()
    }

    #[test]
    fn ground_height_is_the_lowest_populated_level() {
        let g = tilted_gravity();
        let target = [2.0, 0.0, -3.0];
        let views = orbit(&g, target, 48, 360.0, 10.0, |_| 5.0);
        let mut rng = Rng(11);
        let mut pts = ground_points(&g, target, -1.5, 600, 8.0, &mut rng);
        let (a, b) = basis(&g);
        // A building above the ground and a few stray points below it.
        pts.extend((0..500).map(|_| add(&add(&add(&target, &a, 2.0 * rng.sym()), &b, 2.0 * rng.sym()), &g, -1.5 + 3.0 * rng.unit())));
        pts.extend((0..12).map(|_| add(&add(&target, &a, 6.0 * rng.sym()), &g, -4.0 - 3.0 * rng.unit())));
        let s = estimate(&views, &pts).unwrap();
        let truth = dot(&target, &g) - 1.5;
        let h = s.ground_height.expect("ground height");
        assert!((h - truth).abs() < 0.1, "{h} vs {truth}");
        assert!(s.ground_confidence.unwrap() > 0.5);
        // The same scene on a slope: a third of the points fall away below, so the level is not trusted.
        pts.extend((0..700).map(|_| add(&add(&add(&target, &a, 8.0 * rng.sym()), &b, 8.0 * rng.sym()), &g, -2.5 - 6.0 * rng.unit())));
        let s = estimate(&views, &pts).unwrap();
        assert!(s.ground_confidence.unwrap_or(0.0) < 0.5, "{:?}", s.ground_confidence);
    }

    #[test]
    fn forward_flight_falls_back_to_the_ground_plane_then_to_camera_up() {
        let g = tilted_gravity();
        let (a, b) = basis(&g);
        // A straight pass at constant heading, pitched 30 degrees down: all right vectors agree.
        let views: Vec<View> = (0..20)
            .map(|i| {
                let c = add(&add(&[0.0; 3], &a, i as f64), &g, 6.0);
                look_at(c, add(&add(&c, &a, 3.0f64.sqrt()), &g, -1.0), &g, 0.0)
            })
            .collect();
        let mut rng = Rng(3);
        let mut pts = ground_points(&g, add(&[0.0; 3], &a, 15.0), 0.0, 800, 12.0, &mut rng);
        pts.extend((0..150).map(|_| add(&add(&add(&[0.0; 3], &a, 20.0 * rng.unit()), &b, 5.0 * rng.sym()), &g, 4.0 * rng.unit())));
        let s = estimate(&views, &pts).unwrap();
        assert_eq!(s.up_method, UP_PLANE);
        assert!(angle_between(&s.up, &g) < 2.0, "{}", angle_between(&s.up, &g));
        assert_eq!(s.focus_method, FOCUS_POINTS);
        let s = estimate(&views, &[]).unwrap();
        assert_eq!(s.up_method, UP_CAMERA);
        assert!(s.low_confidence && s.up_confidence < 0.5);
        assert_eq!(s.focus_method, FOCUS_CAMERAS);
        assert!(angle_between(&s.up, &g) < 35.0);
        assert!(!s.notes.is_empty());
    }

    #[test]
    fn upright_transform_maps_up_to_y_and_focus_to_origin() {
        let g = tilted_gravity();
        let target = [3.0, -1.0, 7.0];
        let views = orbit(&g, target, 36, 360.0, 10.0, |_| 4.0);
        let s = estimate(&views, &[]).unwrap();
        let r = s.to_upright.rotation;
        let map = |p: &V3| add(&mv3(&r, p), &s.to_upright.translation, 1.0);
        assert!(norm(&map(&target)) < 1e-6);
        let lifted = map(&add(&target, &g, 2.0));
        assert!(norm(&sub(&lifted, &[0.0, 2.0, 0.0])) < 1e-6);
        let first = map(&views[0].center);
        assert!(first[0].abs() < 1e-6 && first[2] > 0.0 && (first[1] - 4.0).abs() < 1e-6);
        let rrt = crate::geom::mul3(&r, &crate::geom::tr3(&r));
        for (i, v) in rrt.iter().enumerate() {
            assert!((v - if i % 4 == 0 { 1.0 } else { 0.0 }).abs() < 1e-9);
        }
        let det = dot(&cross(&[r[0], r[1], r[2]], &[r[3], r[4], r[5]]), &[r[6], r[7], r[8]]);
        assert!((det - 1.0).abs() < 1e-9);
        assert_eq!(s.to_upright.up_axis, "y");
    }
}
