//! Opt-in rotational rolling shutter correction. Never infer gyro axes,
//! exposure synchronization or readout from the frame rate.
use crate::auto_types::Intrinsics;
use crate::geom::{cross, dot, mv3, norm, rodrigues, row, M3, V3};
use crate::image::Img;
use crate::json::Value;
use crate::video::MotionSample;

pub struct Calibration {
    readout: f64,
    offset: f64,
    axes: M3,
    lens: Intrinsics,
}

impl Calibration {
    pub fn parse(v: &Value, lens: Intrinsics) -> crate::error::Result<Self> {
        let scalar = |key: &str| {
            v[key]
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("rollingShutter requires finite {key}"))
        };
        let readout = scalar("readoutS")?;
        let offset = scalar("gyroTimeOffsetS")?;
        let axes: M3 = crate::json::from_value(v["gyroToCamera"].clone())
            .map_err(|_| "gyroToCamera needs nine row-major values")?;
        let [a, b, c] = [row(&axes, 0), row(&axes, 1), row(&axes, 2)];
        if !axes.iter().all(|x| x.is_finite())
            || [a, b, c].iter().any(|r| (norm(r) - 1.).abs() > 1e-5)
            || (dot(&cross(&a, &b), &c) - 1.).abs() > 1e-5
        {
            return Err("gyroToCamera must be a proper rotation".into());
        }
        if readout == 0.
            || readout.abs() > 1.
            || [lens.k1, lens.k2, lens.p1, lens.p2].iter().any(|&d| d != 0.)
        {
            return Err("rollingShutter requires nonzero signed readout within one second and undistorted pinhole input".into());
        }
        Ok(Self { readout, offset, axes, lens })
    }

    pub fn correct(&self, img: Img, gyro: &[MotionSample], pts: f64) -> crate::error::Result<Img> {
        let t = pts + self.offset;
        let j = gyro.partition_point(|s| s.time < t);
        let omega = if gyro.get(j).is_some_and(|s| s.time == t) {
            gyro[j].value
        } else if j > 0 && j < gyro.len() && gyro[j].time - gyro[j - 1].time <= 0.05 {
            let (a, b) = (&gyro[j - 1], &gyro[j]);
            let f = (t - a.time) / (b.time - a.time);
            std::array::from_fn(|k| a.value[k] + (b.value[k] - a.value[k]) * f)
        } else {
            return Err(crate::Error::InvalidInput(format!("no synchronized gyro coverage at {t:.6}s")));
        };
        let omega = mv3(&self.axes, &omega);
        let k = &self.lens;
        if img.h < 2 || img.w != k.width as usize || img.h != k.height as usize {
            return Err("rollingShutter requires intrinsics at decoded resolution".into());
        }
        if !norm(&omega).is_finite() || norm(&omega) * self.readout.abs() > 0.25 {
            return Err("angular sweep outside small-motion shutter model".into());
        }
        if norm(&omega) == 0. {
            return Ok(img);
        }
        let rows: Vec<_> = (0..img.h)
            .map(|i| {
                let dt = (0.5 - i as f64 / (img.h - 1) as f64) * self.readout;
                rodrigues(&omega.map(|x| x * dt))
            })
            .collect();
        let mut out = Img::new(img.w, img.h, [0; 3]);
        for (i, p) in out.px.chunks_exact_mut(3).enumerate() {
            let (x, y) = ((i % img.w) as f64, (i / img.w) as f64);
            let q = inverse(&rows, k, [x, y])?;
            p.copy_from_slice(&img.sample(q[0], q[1]));
        }
        Ok(out)
    }
}

// Solve for the *source* scanline, interpolating its inverse rotation.
fn inverse(rows: &[M3], k: &Intrinsics, [x, y]: [f64; 2]) -> crate::error::Result<[f64; 2]> {
    let ray: V3 = [(x - k.cx) / k.focal, (y - k.cy) / k.focal, 1.];
    let mut v = y;
    for _ in 0..10 {
        let r = v.clamp(0., (rows.len() - 1) as f64);
        let j = (r as usize).min(rows.len() - 2);
        let w = r - j as f64;
        let a = mv3(&rows[j], &ray);
        let b = mv3(&rows[j + 1], &ray);
        let p: V3 = std::array::from_fn(|i| a[i] + w * (b[i] - a[i]));
        if p[2] <= 0. {
            break;
        }
        let next = k.cy + k.focal * p[1] / p[2];
        if (v - next).abs() < 0.001 {
            return Ok([k.cx + k.focal * p[0] / p[2], next]);
        }
        v = next;
    }
    Err("shutter inverse did not converge".into())
}

#[test]
fn inverse_recovers_camera_rays_and_rejects_missing_time() {
    use crate::json::json;
    let k = Intrinsics { width: 640, height: 480, cx: 319.5, cy: 239.5, focal: 500., ..Default::default() };
    let c = Calibration::parse(
        &json!({"readoutS":0.024,"gyroTimeOffsetS":0.0,"gyroToCamera":[1,0,0,0,1,0,0,0,1]}),
        k.clone(),
    )
    .unwrap();
    let omega = [1.2, -0.7, 0.2];
    let s = crate::video::Shutter { focal: k.focal, center: [k.cx, k.cy], readout_s: c.readout, omega };
    let rows: Vec<_> =
        (0..480).map(|i| rodrigues(&omega.map(|v| v * c.readout * (0.5 - i as f64 / 479.)))).collect();
    for p in [[42., 18.], [274., 233.], [555., 442.]] {
        let q = inverse(&rows, &k, s.rectify(p, 480).unwrap()).unwrap();
        assert!((q[0] - p[0]).hypot(q[1] - p[1]) < 0.002);
    }
    assert!(c.correct(Img::new(640, 480, [0; 3]), &[], 1.).is_err());
}
