//! A post-fit screen, never a calibration certificate. Camera motion, scene
//! motion, lens changes and correspondence errors can project to the same
//! residual field. BA may absorb any of them completely. The sparse model's
//! observation indices refer to the original keypoints, not BA's refined picks.
use crate::auto_types::{FeatureSet, IngestedPacket, Keypoint, SparseModel};
use crate::features::dot128;
use crate::json::{json, Value};
use crate::linalg::{chol_solve, cholesky, Mat};

const MIN_OBS: usize = 32;
const MAX_PROBES: usize = 128;

struct Observation {
    // Position relative to the principal point, in units of max(width, height).
    basis: [f64; 3],
    error: [f64; 2],
}

fn median(values: &mut [f64]) -> f64 {
    let mid = values.len() / 2;
    *values.select_nth_unstable_by(mid, f64::total_cmp).1
}

type Affine = [[f64; 3]; 2];

fn residual(obs: &Observation, coef: &Affine) -> f64 {
    let [x, y] = std::array::from_fn(|i| obs.error[i] - crate::geom::dot(&obs.basis, &coef[i]));
    x.hypot(y)
}

struct Field {
    coef: Affine,
    noise: f64,
    se: [f64; 3],
}

fn fit(obs: &[Observation]) -> Option<Field> {
    if obs.len() < MIN_OBS {
        return None;
    }
    let mut coef = [[0.; 3]; 2];
    let mut errors = Vec::with_capacity(obs.len());
    let mut se = [0.; 3];
    // Vector Huber weights reject isolated mistracks without selecting an axis.
    // The radial median of iid Gaussian XY noise is sigma * sqrt(2 ln 2).
    for _ in 0..6 {
        errors.clear();
        errors.extend(obs.iter().map(|o| residual(o, &coef)));
        let cutoff = 2.5 * (median(&mut errors) / 1.17741).max(0.15);
        let mut h = Mat::zeros(3);
        let mut rhs = [[0.; 3]; 2];
        for o in obs {
            let w = cutoff / residual(o, &coef).max(cutoff);
            for (i, &x) in o.basis.iter().enumerate() {
                for (j, &y) in o.basis.iter().enumerate() {
                    h.add(i, j, w * x * y);
                }
                for (row, e) in rhs.iter_mut().zip(o.error) {
                    row[i] += w * x * e;
                }
            }
        }
        // Reject tight clusters and line-only support. A large extrapolation
        // from a tiny patch can otherwise look like focus breathing.
        let l = cholesky(&h)?;
        if h.at(0, 0) < 0.65 * obs.len() as f64 || l.at(1, 1).min(l.at(2, 2)) < 0.065 * l.at(0, 0) {
            return None;
        }
        for (c, b) in coef.iter_mut().zip(rhs) {
            c.copy_from_slice(&chol_solve(&l, &b));
        }
        for (i, s) in se.iter_mut().enumerate() {
            let mut e = [0.; 3];
            e[i] = 1.;
            *s = chol_solve(&l, &e)[i].sqrt();
        }
    }
    errors.clear();
    errors.extend(obs.iter().map(|o| residual(o, &coef)));
    let noise = median(&mut errors) / 1.17741;
    Some(Field { coef, noise, se: se.map(|s| s * noise.max(0.15)) })
}

impl Field {
    fn report(&self, size: f64, flags: &mut Vec<&'static str>) -> Value {
        let [a, b] = self.coef;
        // The symmetric part removes first-order image-plane rotation.
        let scale = (a[1] + b[2]) * 0.5;
        let shear = a[2] + b[1];
        let slope_se = self.se[1].hypot(self.se[2]);
        // Absolute floors plus conservative signal-to-noise screens. These
        // are warning thresholds, not hypothesis tests on independent data.
        if scale.abs() > (size * 0.001).max(1.5).max(3. * slope_se) {
            flags.push("radialScale");
        }
        if a[0].hypot(b[0]) > 1.0_f64.max(6. * self.se[0]) {
            flags.push("centerShift");
        }
        if shear.abs() > (size * 0.0015).max(2.).max(6. * slope_se) {
            flags.push("shear");
        }
        json!({"radialScaleFraction":scale/size,"shiftAtPrincipalPx":[a[0],b[0]],
            "symmetricShear":shear/size,"robustScatterPx":self.noise})
    }
}

// Perfectly periodic aliases can have zero reprojection error. Independently
// probe well-separated descriptors for near duplicates. A high proportion is a
// texture ambiguity signal, not evidence that specific matches are wrong.
fn repetition(keypoints: &[Keypoint], size: f64) -> Option<f64> {
    let n = keypoints.len().min(MAX_PROBES);
    let probes: Vec<_> = (0..n)
        .map(|i| &keypoints[i * keypoints.len() / n])
        .filter(|p| dot128(&p.descriptor, &p.descriptor) > 0.99)
        .collect();
    if probes.len() < MIN_OBS {
        return None;
    }
    let separation = (0.06 * size).max(12.) as f32;
    let mut repeated = vec![false; probes.len()];
    for (i, p) in probes.iter().enumerate() {
        for (j, q) in probes.iter().enumerate().take(i) {
            if (p.x - q.x).hypot(p.y - q.y) > separation && dot128(&p.descriptor, &q.descriptor) > 0.985 {
                repeated[i] = true;
                repeated[j] = true;
            }
        }
    }
    Some(repeated.iter().filter(|&&v| v).count() as f64 / probes.len() as f64)
}

pub(super) fn screen(
    packet: &IngestedPacket,
    model: &SparseModel,
    features: &[FeatureSet],
    warnings: &mut Vec<String>,
) -> Value {
    let mut views = Vec::new();
    let n = packet.frames.len();
    let mut poses = vec![None; n];
    let mut sets = vec![None; n];
    let mut samples = Vec::with_capacity(n);
    for p in &model.poses {
        if p.registered && p.frame_idx < n {
            poses[p.frame_idx] = Some(p);
        }
    }
    for f in features {
        if f.frame_idx < n {
            sets[f.frame_idx] = Some(f);
        }
    }
    samples.resize_with(n, Vec::new);
    for t in &model.tracks {
        for &(idx, k) in &t.obs {
            if idx >= n {
                continue;
            }
            let (Some(p), Some(kp)) = (poses[idx], sets[idx].and_then(|f| f.keypoints.get(k))) else {
                continue;
            };
            let Some([x, y]) = p.project(&t.xyz) else {
                continue;
            };
            let size = packet.frames[idx].width.max(packet.frames[idx].height) as f64;
            let error = [kp.x as f64 - x, kp.y as f64 - y];
            if size > 0. && error.iter().all(|e| e.is_finite() && e.abs() < size) {
                samples[idx].push(Observation { basis: [1., (x - p.cx) / size, (y - p.cy) / size], error });
            }
        }
    }
    // Compare only cameras sharing a physical raster. Explicit per-frame
    // calibration is supplied data and is not an inferred lens adjustment.
    let mut grouped = std::collections::BTreeMap::new();
    let lens_of = crate::sfm::lens_groups(packet);
    let mut adjusted = false;
    let mut counts = [0usize; 4];
    for (i, frame) in packet.frames.iter().enumerate() {
        let size = frame.width.max(frame.height) as f64;
        let mut flags = Vec::new();
        let field = fit(&samples[i]).map(|f| f.report(size, &mut flags));
        let ratio = sets[i].and_then(|f| repetition(&f.keypoints, size));
        if ratio.is_some_and(|r| r > 0.35) {
            flags.push("repeatedTexture");
        }
        for (count, flag) in counts.iter_mut().zip(["radialScale", "centerShift", "shear", "repeatedTexture"])
        {
            *count += usize::from(flags.contains(&flag));
        }
        let lens = poses[i].map(|p| {
            let params = [p.focal, p.fy(), p.cx, p.cy];
            if packet.frame_focals_px.is_empty() {
                let reference = grouped.entry(lens_of[i]).or_insert(params);
                adjusted |= params != *reference;
            }
            json!({"focalPx":[p.focal, p.fy()],"principalPx":[p.cx,p.cy],"imagePx":[frame.width,frame.height]})
        });
        views.push(
            json!({"lens":lens,"id":frame.id,"registered":poses[i].is_some(),"observations":samples[i].len(),
            "affine":field,"repeatedDescriptorFraction":ratio,"flags":flags}),
        );
    }
    for (count,advice) in counts.into_iter().zip([
        "radial scale residuals. Check autofocus or zoom and compare locked-focus captures.",
        "coherent pixel shifts. Check EIS, crop and principal point against independent controls.",
        "sheared residuals. Check rolling shutter and recapture with slower motion.",
        "repeated texture. Checkerboard or lattice matches can alias even with low residuals. Add distinctive markers.",
    ]) {
        if count>0 {warnings.push(format!("Capture diagnostics: {count} view(s) with {advice}"));}
    }
    if adjusted {
        warnings.push("Estimated per-frame lens variation. Verify focal length, crop and scale independently before relying on metric geometry.".into());
    }
    let fixed = !adjusted && packet.intrinsics.as_ref().is_some_and(|lens| lens.fixed);
    let path = crate::sfm::path_gate::screen(packet, model, warnings);
    json!({"views":views,"path":path,"fixedIntrinsicsAssumed":fixed,"opticalDriftAdjusted":adjusted,"limits":"Original keypoint residuals after fitting. Null means insufficient support. Camera and scene errors may cancel. Flags indicate patterns, not proven causes or accuracy."})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auto_types::{CameraPose, FrameEntry, Track3D};

    fn case(scale: f64, shift: f64, shear: f64, rotate: f64, repeated: bool) -> (Value, Vec<String>) {
        let packet = IngestedPacket {
            frames: vec![FrameEntry {
                id: "camera-7".into(),
                width: 1000,
                height: 800,
                ..Default::default()
            }],
            ..Default::default()
        };
        let pose = CameraPose {
            registered: true,
            r_w2c: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
            focal: 1000.,
            cx: 500.,
            cy: 400.,
            ..Default::default()
        };
        let mut features = FeatureSet::default();
        let mut model = SparseModel { poses: vec![pose], ..Default::default() };
        for i in 0..100 {
            let x = (i % 10) as f64 * 80. - 360.;
            let y = (i / 10) as f64 * 60. - 270.;
            let mut descriptor = [0.; 128];
            descriptor[if repeated { i % 2 } else { i }] = 1.;
            // Isolated wrong matches and alternating subpixel localization error.
            let noise = if i % 17 == 0 {
                40.
            } else if i % 2 == 0 {
                0.1
            } else {
                -0.1
            };
            features.keypoints.push(Keypoint {
                x: (500. + x * (1. + scale) + shift + (shear - rotate) * y + noise) as f32,
                y: (400. + y * (1. + scale) + rotate * x - noise) as f32,
                response: 1.,
                scale: 1.,
                angle: 0.,
                descriptor,
            });
            model.tracks.push(Track3D { xyz: [x, y, 1000.], obs: vec![(0, i)], ..Default::default() });
        }
        let mut warnings = Vec::new();
        let report = screen(&packet, &model, &[features], &mut warnings);
        (report["views"][0].clone(), warnings)
    }

    #[test]
    fn detects_signed_scale_shift_and_shear_with_mistracks() {
        for sign in [-1., 1.] {
            let (view, warnings) = case(sign * 0.03, sign * 15., sign * 0.025, 0., false);
            assert_eq!(view["flags"], json!(["radialScale", "centerShift", "shear"]));
            assert_eq!(warnings.len(), 3);
            let field = &view["affine"];
            assert!((field["radialScaleFraction"].as_f64().unwrap() - sign * 0.03).abs() < 0.001);
            assert!((field["shiftAtPrincipalPx"][0].as_f64().unwrap() - sign * 15.).abs() < 0.1);
            assert!((field["symmetricShear"].as_f64().unwrap() - sign * 0.025).abs() < 0.001);
        }
    }

    #[test]
    fn rotation_and_isolated_mistracks_do_not_trigger_shear() {
        let (view, warnings) = case(0., 0., 0., 0.025, false);
        assert!(warnings.is_empty(), "{view}");
        assert!(view["affine"].is_object());
    }

    #[test]
    fn repeated_descriptors_warn_even_without_systematic_reprojection_error() {
        let (view, warnings) = case(0., 0., 0., 0., true);
        assert_eq!(view["flags"], json!(["repeatedTexture"]));
        assert_eq!(warnings.len(), 1);
    }

    #[test]
    fn collinear_or_sparse_support_is_inconclusive() {
        let line: Vec<_> =
            (0..50).map(|i| Observation { basis: [1., 0., i as f64 / 50.], error: [1., 2.] }).collect();
        assert!(fit(&line).is_none());
        assert!(fit(&line[..8]).is_none());
        assert_eq!(repetition(&[], 1000.), None);
    }
}
