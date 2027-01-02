//! Fit the silhouette of a rectangular extrusion, with optional centered
//! through bore, directly in calibrated images. No point cloud is involved.
use crate::cad::{step, BoxPrim, BoxSigma};
use crate::geom::{cross, dot, norm, row, sub, Camera, V2, V3};
use crate::image::{load, Img};
use crate::json::{json, Value};
use crate::linalg::{analyze_normalized_rank, chol_inverse, chol_solve, cholesky, Mat};
use std::array::from_fn;

pub mod fit;

/// A request naming a `shape` fits that primitive and answers in the
/// `EdgeSolution` shape. Any other request is the axis-aligned extrusion fit.
pub enum Request {
    Extrusion(Extrusion),
    Shape(Box<fit::Request>),
}

impl crate::json::Decode for Request {
    fn decode(v: &Value) -> crate::json::Result<Self> {
        if v.get("shape").is_some() {
            Ok(Self::Shape(Box::new(fit::Request::decode(v)?)))
        } else {
            Extrusion::decode(v).map(Self::Extrusion)
        }
    }
}

pub fn solve_request(request: Request) -> crate::error::Result<Value> {
    match request {
        Request::Extrusion(req) => solve_extrusion(req),
        Request::Shape(req) => req.run(),
    }
}

pub struct Extrusion {
    center_m: V3,
    size_m: V3,
    bore_diameter_m: Option<f64>,
    views: Vec<View>,
    sigma_px: f64,
    scale_sigma_rel: f64,
    step_path: Option<String>,
    qc: Option<Qc>,
}
crate::json::record!(strict Extrusion {
    center_m: "centerM" field always,
    size_m: "sizeM" field always,
    bore_diameter_m: "boreDiameterM" optional always,
    views: "views" field always,
    sigma_px: "sigmaPx" field always,
    scale_sigma_rel: "scaleSigmaRel" optional always,
    step_path: "stepPath" optional always,
    qc: "qc" optional always,
});

struct View {
    image: String,
    camera: Camera,
}
crate::json::record!(strict View {
    image: "image" field always,
    camera: "camera" field always,
});

struct Qc {
    nominal_m: Vec<f64>,
    tolerance_m: Vec<f64>,
}
crate::json::record!(strict Qc {
    nominal_m: "nominalM" field always,
    tolerance_m: "toleranceM" field always,
});

fn valid(x: &[f64]) -> bool {
    x.iter().all(|v| v.is_finite() && v.abs() < 1e7)
        && x[3..].iter().all(|v| *v > 1e-6)
        && (x.len() == 6 || x[6] + 1e-6 < x[3].min(x[4]))
}

// Signed displacement of a locally unique gradient peak. Local integration
// removes most pixel-phase bias on a bilinearly interpolated step.
fn peak(img: &Img, p: V2, n: V2, range: i32) -> Option<f64> {
    let margin = f64::from(range) + 2.;
    if !(p[0] >= margin && p[0] < img.w as f64 - margin && p[1] >= margin && p[1] < img.h as f64 - margin) {
        return None;
    }
    let sample = |d: f64| img.gray(p[0] + n[0] * d, p[1] + n[1] * d);
    let gradient = |i: i32| {
        let d = f64::from(i) * 0.5;
        (sample(d + 0.75) - sample(d - 0.75)).abs()
    };
    let mut best = 0;
    let mut height = 0.;
    for i in -2 * range..=2 * range {
        let g = gradient(i);
        if g > height {
            best = i;
            height = g;
        }
    }
    if height < 18.
        || best.abs() >= 2 * range
        || (-2 * range..=2 * range).any(|i| (i - best).abs() > 5 && gradient(i) > 0.8 * height)
    {
        return None;
    }
    let mut sum = 0.;
    let mut moment = 0.;
    for i in best - 4..=best + 4 {
        let w = gradient(i);
        sum += w;
        moment += f64::from(i) * w;
    }
    Some(0.5 * moment / sum)
}

struct Hit {
    jac: [f64; 7],
    delta: f64,
}

// Each coordinate is center + size * fraction + diameter * radial.
fn observe(
    cam: &Camera,
    img: &Img,
    x: &[f64],
    fraction: V3,
    radial: V2,
    tangent: V3,
    range: i32,
) -> Option<Hit> {
    let world: V3 = from_fn(|k| {
        x[k] + fraction[k] * x[k + 3] + if k < 2 { radial[k] * x.get(6).copied().unwrap_or(0.) } else { 0. }
    });
    let (uv, z) = cam.project_ideal(&world);
    if z <= 1e-6 {
        return None;
    }
    let (pixel, lens, _) = cam.distort_with_jac(&uv);
    let du: V3 = from_fn(|k| (cam.f * cam.r[k] - (uv[0] - cam.cx) * cam.r[k + 6]) / z);
    let dv: V3 = from_fn(|k| (cam.f * cam.r[k + 3] - (uv[1] - cam.cy) * cam.r[k + 6]) / z);
    let dx: V3 = from_fn(|k| lens[0][0] * du[k] + lens[0][1] * dv[k]);
    let dy: V3 = from_fn(|k| lens[1][0] * du[k] + lens[1][1] * dv[k]);
    let (a, b) = (dot(&dx, &tangent), dot(&dy, &tangent));
    let len = a.hypot(b);
    if len < 8. {
        return None;
    }
    let n = [-b / len, a / len];
    let delta = peak(img, pixel, n, range)?;
    let mut jac = [0.; 7];
    for k in 0..3 {
        jac[k] = n[0] * dx[k] + n[1] * dy[k];
        jac[k + 3] = jac[k] * fraction[k];
    }
    jac[6] = jac[0] * radial[0] + jac[1] * radial[1];
    Some(Hit { jac, delta })
}

struct Normal {
    h: Mat,
    rhs: Vec<f64>,
    hits: usize,
    squared: f64,
    groups: usize,
    worst_rms: f64,
}

impl Normal {
    // A whole edge counts as at most one independent scalar sample.
    fn accumulate(&mut self, hits: &[Hit], scale: f64) {
        let mut squared = 0.;
        for hit in hits {
            let w = 1. / (hits.len() as f64 * (1. + (hit.delta / scale).powi(2)));
            for i in 0..self.rhs.len() {
                self.rhs[i] += hit.jac[i] * hit.delta * w;
                for j in 0..self.rhs.len() {
                    self.h.add(i, j, hit.jac[i] * hit.jac[j] * w);
                }
            }
            squared += hit.delta.powi(2);
        }
        self.worst_rms = self.worst_rms.max((squared / hits.len() as f64).sqrt());
        self.squared += squared;
        self.hits += hits.len();
        self.groups += 1;
    }
}

fn linearize(views: &[(Camera, Img)], x: &[f64], range: i32, scale: f64) -> crate::error::Result<Normal> {
    let mut sys = Normal {
        h: Mat::zeros(x.len()),
        rhs: vec![0.; x.len()],
        hits: 0,
        squared: 0.,
        groups: 0,
        worst_rms: 0.,
    };
    let mut rims = 0;
    for (idx, (cam, img)) in views.iter().enumerate() {
        let c = [x[0], x[1], x[2]];
        let eye = sub(&cam.center(), &c);
        let near = cam.project_ideal(&c).1 - (0..3).map(|k| cam.r[k + 6].abs() * x[k + 3] * 0.5).sum::<f64>();
        if near <= 1e-6 {
            return Err(crate::Error::InvalidInput(format!("view {idx}: part crosses camera plane")));
        }
        let start = sys.groups;
        for k in 0..3 {
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            for si in [-0.5, 0.5] {
                for sj in [-0.5, 0.5] {
                    // Silhouette edges separate a visible and a hidden face.
                    if (eye[i] * si > x[i + 3] * 0.25) == (eye[j] * sj > x[j + 3] * 0.25) {
                        continue;
                    }
                    let mut tangent = [0.; 3];
                    tangent[k] = x[k + 3];
                    let hits: Vec<_> = (1..=12)
                        .filter_map(|s| {
                            let mut f = [0.; 3];
                            f[i] = si;
                            f[j] = sj;
                            f[k] = (f64::from(s) - 6.5) / 15.;
                            observe(cam, img, x, f, [0.; 2], tangent, range)
                        })
                        .collect();
                    if hits.len() >= 7 {
                        sys.accumulate(&hits, scale);
                    }
                }
            }
        }
        if sys.groups - start < 4 {
            return Err(crate::Error::InvalidInput(format!(
                "view {idx}: fewer than four supported silhouette edges"
            )));
        }
        if x.len() == 7 && eye[2].abs() > x[5] * 0.5 {
            let z = eye[2].signum() * 0.5;
            let hits: Vec<_> = (0..48)
                .filter_map(|i| {
                    let (s, c) = (std::f64::consts::TAU * f64::from(i) / 48.).sin_cos();
                    observe(cam, img, x, [0., 0., z], [0.5 * c, 0.5 * s], [-s * x[6], c * x[6], 0.], range)
                })
                .collect();
            if hits.len() >= 30 {
                sys.accumulate(&hits, scale);
                rims += 1;
            }
        }
    }
    if x.len() == 7 && rims < 2 {
        return Err("need two clearly visible bore rims".into());
    }
    if analyze_normalized_rank(&sys.h, 1e-8).rank < x.len() {
        return Err("rank deficient silhouette geometry".into());
    }
    Ok(sys)
}

fn fit(
    views: &[(Camera, Img)],
    mut x: Vec<f64>,
    sigma: f64,
) -> crate::error::Result<(Vec<f64>, Normal, Vec<f64>)> {
    for iter in 0..30 {
        let (range, scale) = if iter < 5 { (10, 5.) } else { (4, 1.5 * sigma) };
        let sys = linearize(views, &x, range, scale)?;
        let l = cholesky(&sys.h).ok_or("singular edge normal matrix")?;
        let step = chol_solve(&l, &sys.rhs);
        let motion = step.iter().zip(sys.h.mul_vec(&step)).map(|(d, h)| d * h).sum::<f64>().sqrt();
        if iter >= 5 && motion < 0.02 * (sys.groups as f64).sqrt() {
            if sys.worst_rms > 3. * sigma {
                return Err(crate::Error::InvalidInput(format!(
                    "inconsistent edge, worst RMS {:.3} px exceeds 3 sigma",
                    sys.worst_rms
                )));
            }
            let cov = chol_inverse(&l);
            let noise = sigma.max((sys.squared / sys.hits as f64).sqrt());
            let std: Vec<_> = (0..x.len()).map(|i| cov.at(i, i).sqrt() * noise).collect();
            if std.iter().any(|s| !s.is_finite() || *s <= 0.) || (3..x.len()).any(|i| x[i] <= 2. * std[i]) {
                return Err("size is unresolved at two sigma".into());
            }
            if x.len() == 7 && (3..=4).any(|i| x[i] - x[6] <= 2. * (std[i] + std[6])) {
                return Err("bore clearance unresolved at two sigma".into());
            }
            return Ok((x, sys, std));
        }
        for (v, d) in x.iter_mut().zip(step) {
            *v += 0.8 * d;
        }
        if !valid(&x) {
            return Err("invalid extrusion during optimization".into());
        }
    }
    Err("edge fit did not converge".into())
}

fn band(value: f64, sigma: f64, nominal: f64, tolerance: f64) -> &'static str {
    let d = (value - nominal).abs();
    if d + 2. * sigma <= tolerance {
        "inside"
    } else if d - 2. * sigma > tolerance {
        "outside"
    } else {
        "indeterminate"
    }
}

pub fn run(input: Value) -> crate::error::Result<Value> {
    solve_request(crate::json::from_value(input)?)
}

fn solve_extrusion(req: Extrusion) -> crate::error::Result<Value> {
    let x: Vec<_> = req.center_m.into_iter().chain(req.size_m).chain(req.bore_diameter_m).collect();
    if !(0.0..1.).contains(&req.scale_sigma_rel) {
        return Err("scaleSigmaRel must be a fractional standard deviation in [0,1)".into());
    }
    if !valid(&x) || !(0.1..=2.).contains(&req.sigma_px) || !(2..=32).contains(&req.views.len()) {
        return Err("expected positive extrusion, interior bore, 2..32 views and sigmaPx in [0.1,2]".into());
    }
    if let Some(q) = &req.qc {
        if [&q.nominal_m, &q.tolerance_m].iter().any(|v| v.len() != x.len() - 3 || v.iter().any(|n| *n <= 0.))
        {
            return Err(
                "QC requires one positive nominal and tolerance per size and optional diameter".into()
            );
        }
    }
    let mut views: Vec<(Camera, Img)> = Vec::new();
    for view in req.views {
        let cam = view.camera;
        let [a, b, c] = [0, 1, 2].map(|i| row(&cam.r, i));
        if cam.f <= 0.
            || !((norm(&a) - 1.).abs() < 1e-5
                && (norm(&b) - 1.).abs() < 1e-5
                && dot(&a, &b).abs() < 1e-5
                && norm(&sub(&cross(&a, &b), &c)) < 1e-5)
        {
            return Err("invalid calibrated camera".into());
        }
        let image = load(&view.image)?;
        if views.iter().any(|(other, im)| {
            norm(&sub(&other.center(), &cam.center())) < 1e-6
                || (im.w == image.w && im.h == image.h && im.px == image.px)
        }) {
            return Err("duplicate camera center or duplicate image".into());
        }
        views.push((cam, image));
    }
    let (x, sys, mut std) = match fit(&views, x, req.sigma_px) {
        Ok(result) => result,
        Err(reason) => return Ok(json!({"status":"unavailable","reason":reason})),
    };
    // Shared scale uncertainty does not diminish with added views. The
    // common factor affects both diameters equally in the clearance check.
    for i in 3..x.len() {
        std[i] = std[i].hypot(x[i] * req.scale_sigma_rel);
        if 2. * std[i] >= x[i] {
            return Ok(
                json!({"status":"unavailable","reason":"scale uncertainty dominates the fitted size"}),
            );
        }
    }
    let center = [x[0], x[1], x[2]];
    let size = [x[3], x[4], x[5]];
    let part = BoxPrim {
        id: "edge-fit".into(),
        inliers: sys.hits,
        source_points: 0,
        rms: 0.,
        color: [160; 3],
        center,
        axes: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        size,
        faces: vec![],
        bounds: Default::default(),
        squareness_deg: 0.,
        sigma: BoxSigma {
            size: [std[3], std[4], std[5]],
            center: std[0].max(std[1]).max(std[2]),
            axes_deg: 0.,
        },
    };
    let solid = step::write_edge_box(part, x.get(6).map(|v| 0.5 * v));
    let check = step::check_step(&solid)?;
    if check.solids != 1 || check.open_shells != 0 || check.faces != x.len() {
        return Err("unexpected STEP topology".into());
    }
    if let Some(path) = &req.step_path {
        use std::io::Write;
        let mut file = std::fs::File::create_new(path).map_err(|e| format!("{path}: {e}"))?;
        file.write_all(solid.as_bytes())?;
    }
    let dimensions: Vec<_> = (3..x.len())
        .map(|i| {
            let k = i - 3;
            json!({
                "name": (["width", "height", "depth", "boreDiameter"][k]),
                "valueM": x[i],
                "sigmaM": std[i],
                "interval2SigmaM": [x[i] - 2. * std[i], x[i] + 2. * std[i]],
                "qc": req.qc.as_ref().map(|q| band(x[i], std[i], q.nominal_m[k], q.tolerance_m[k]))
            })
        })
        .collect();
    Ok(json!({
        "status": "estimated",
        "centerM": center,
        "sizeM": size,
        "dimensions": dimensions,
        "boreDiameterM": x.get(6),
        "stepPath": req.step_path,
        "closedSolids": check.solids,
        "faces": check.faces,
        "samples": sys.hits,
        "supportedContours": sys.groups,
        "rmsPx": (sys.squared / sys.hits as f64).sqrt(),
        "worstContourRmsPx": sys.worst_rms,
        "scaleSigmaRel": req.scale_sigma_rel,
        "conditionalOn": "Fixed cameras except supplied scale uncertainty, axes, extrusion topology, correct edge identity and pixel noise. No manufacturing certification."
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::save_png;

    // Independent slab intersection, with the near circular cut and its
    // interior shaded like the background. No edge predictions are reused.
    fn render(cam: Camera) -> Img {
        let mut img = Img::new(320, 320, [16; 3]);
        let eye = cam.center();
        let half = [0.12, 0.09, 0.04];
        for y in 0..320 {
            for x in 0..320 {
                let ray = cam.ray(&[x as f64, y as f64]);
                let (mut lo, mut hi) = (0.0_f64, f64::INFINITY);
                for k in 0..3 {
                    let a = (-half[k] - eye[k]) / ray[k];
                    let b = (half[k] - eye[k]) / ray[k];
                    lo = lo.max(a.min(b));
                    hi = hi.min(a.max(b));
                }
                if lo < hi && (eye[0] + lo * ray[0]).hypot(eye[1] + lo * ray[1]) >= 0.032 {
                    img.set(x, y, [240; 3]);
                }
            }
        }
        img
    }

    #[test]
    fn bored_extrusion_from_pixels_through_step_and_qc() {
        let dir = std::env::temp_dir().join(format!(
            "sight-edge-cad-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("fit.step");
        let mut views = vec![];
        for (i, eye) in [[0.24, 0.18, 0.6], [-0.28, 0.2, 0.55], [0.21, -0.32, 0.52]].into_iter().enumerate() {
            let camera = Camera::look_at(eye, [0.; 3], 610., 160., 160.);
            let image = dir.join(format!("{i}.png"));
            save_png(&render(camera), image.to_str().unwrap()).unwrap();
            views.push(json!({"camera":camera,"image":image}));
        }
        let input = json!({"views":views,"centerM":[0.001,-0.002,0.001],"sizeM":[0.244,0.178,0.082],
            "sigmaPx":0.6,"boreDiameterM":0.068,"stepPath":path,
            "qc":{"nominalM":[0.24,0.18,0.08,0.09],"toleranceM":[0.008,0.008,0.008,0.003]}});
        let report = run(input.clone()).unwrap();
        assert_eq!(report["status"], "estimated", "{report}");
        for (i, truth) in [0.24, 0.18, 0.08, 0.064].into_iter().enumerate() {
            assert!((report["dimensions"][i]["valueM"].as_f64().unwrap() - truth).abs() < 0.002, "{report}");
        }
        assert_eq!(report["dimensions"][0]["qc"], "inside");
        assert_eq!(report["dimensions"][3]["qc"], "outside");
        let mut uncertain = input.clone();
        uncertain["stepPath"] = Value::Null;
        uncertain["scaleSigmaRel"] = json!(0.03);
        let uncertain = run(uncertain).unwrap();
        assert_eq!(uncertain["dimensions"][0]["qc"], "indeterminate");
        let data = std::fs::read_to_string(&path).unwrap();
        assert_eq!(step::check_step(&data).unwrap().faces, 7);
        assert!(data.contains("CYLINDRICAL_SURFACE"));
        assert!(run(input).is_err(), "do not overwrite an existing STEP file");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn two_views_of_the_same_front_face_cannot_determine_thickness() {
        let views = [-0.02, 0.02].map(|x| {
            let cam = Camera::look_at([x, 0., 0.7], [0.; 3], 450., 160., 160.);
            (cam, render(cam))
        });
        let result = fit(&views, vec![0., 0., 0., 0.24, 0.18, 0.08], 0.5);
        assert!(matches!(result, Err(e) if e.to_string().contains("rank deficient")));
    }

    #[test]
    fn no_edges_no_measurement() {
        let cam = Camera::look_at([0.2, 0.3, 0.5], [0.; 3], 450., 160., 160.);
        let blank = Img::new(320, 320, [60; 3]);
        let result = fit(&[(cam, blank)], vec![0., 0., 0., 0.24, 0.18, 0.08], 0.5);
        assert!(matches!(result, Err(e) if e.to_string().contains("supported silhouette")));
        assert!(!valid(&[0., 0., 0., 0.1, 0.1, 0.1, 0.11]));
        assert_eq!(band(0.101, 0.001, 0.1, 0.002), "indeterminate");
    }
}
