//! Prints the digests that `src/ba/projection_tests.blood` asserts.
use sight::auto_types::qxyzw_to_rot_c2w;
use sight::ba::projection::*;
use sight::ba::*;
use sight::geom::{tr3, Pixel, Rng, WorldPoint};

struct Fnv(u64);
impl Fnv {
    fn new() -> Fnv {
        Fnv(14695981039346656037)
    }
    fn word(&mut self, v: u64) {
        self.0 = (self.0 ^ v).wrapping_mul(1099511628211);
    }
    fn all(&mut self, v: &[f64]) {
        v.iter().for_each(|x| self.word(x.to_bits()));
    }
    fn opt(&mut self, v: Option<[f64; 2]>) {
        match v {
            Some(p) => self.all(&p),
            None => self.word(1),
        }
    }
}

fn camera(rng: &mut Rng) -> BaCamera {
    let q = [rng.range(-0.2, 0.2), rng.range(-0.2, 0.2), rng.range(-0.2, 0.2), 1.0];
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let r = tr3(&qxyzw_to_rot_c2w(&[q[0] / n, q[1] / n, q[2] / n, q[3] / n]));
    let t = [rng.range(-0.5, 0.5), rng.range(-0.5, 0.5), rng.range(3.0, 6.0)];
    BaCamera { r, t, lens: 0, fixed: false, fixed_t: [false; 3] }
}

fn lens(rng: &mut Rng) -> BaLens {
    let p = [
        rng.range(700.0, 1100.0),
        rng.range(470.0, 490.0),
        rng.range(290.0, 310.0),
        rng.range(-0.1, 0.1),
        rng.range(-0.02, 0.02),
        rng.range(-0.004, 0.004),
        rng.range(-0.004, 0.004),
    ];
    BaLens::fixed_with_aspect(p, rng.range(0.9, 1.1))
}

fn point(rng: &mut Rng) -> [f64; 3] {
    [rng.range(-1.5, 1.5), rng.range(-1.5, 1.5), rng.range(-1.5, 1.5)]
}

fn main() {
    let mut rng = Rng::new(11);
    let mut h = Fnv::new();
    for k in 0..300 {
        let (cam, l, x) = (camera(&mut rng), lens(&mut rng), point(&mut rng));
        let px = [rng.range(0.0, 960.0), rng.range(0.0, 600.0)];
        h.all(&distort(&l.p, x[0] * 0.3, x[1] * 0.3));
        h.all(&undistort_aspect(&l.p, l.aspect, px));
        h.all(&undistort(&l.p, px));
        h.opt(project_px(&cam.r, &cam.t, &l.p, &x));
        h.opt(project_px_lens(&cam.r, &cam.t, &l, &x));
        let near = project_px_lens(&cam.r, &cam.t, &l, &x).unwrap_or(px);
        let near = [near[0] + rng.range(-3.0, 3.0), near[1] + rng.range(-3.0, 3.0)];
        let loss = if k % 2 == 0 { RobustLoss::Huber(2.0) } else { RobustLoss::Cauchy(1.5) };
        match linearize_obs(&cam, &l, WorldPoint(x), Pixel(near), loss) {
            Some(j) => {
                h.all(&j.residual);
                h.all(&[j.weight]);
                j.pose.iter().for_each(|row| h.all(row));
                j.lens.iter().for_each(|row| h.all(row));
                j.point.iter().for_each(|row| h.all(row));
            }
            None => h.word(1),
        }
        match project_jac_point(&cam, &l, WorldPoint(x)) {
            Some((p, j)) => {
                h.all(&p.0);
                j.0.iter().for_each(|row| h.all(row));
            }
            None => h.word(1),
        }
        let v = [rng.range(1.0, 3.0), rng.range(-0.5, 0.5), rng.range(-0.5, 0.5), rng.range(1.0, 3.0), rng.range(-0.5, 0.5), rng.range(1.0, 3.0)];
        match sight::ba::damped_inv_sym3(&v, 1e-3) {
            Some(i) => h.all(&i.apply(x)),
            None => h.word(1),
        }
    }
    println!("KERNELS {}", h.0);

    let mut h = Fnv::new();
    let mut moved = 0u64;
    for k in 0..150 {
        let x = point(&mut rng);
        let cams: Vec<BaCamera> = (0..2 + k % 4).map(|_| camera(&mut rng)).collect();
        let l = lens(&mut rng);
        let pixels: Vec<[f64; 2]> = cams
            .iter()
            .map(|c| {
                let p = project_px_lens(&c.r, &c.t, &l, &x).unwrap();
                [p[0] + rng.range(-1.0, 1.0), p[1] + rng.range(-1.0, 1.0)]
            })
            .collect();
        let obs: Vec<TrackObservation> = cams.iter().zip(&pixels).map(|(c, &p)| TrackObservation::new(c, &l, Pixel(p))).collect();
        let start = [x[0] + rng.range(-0.2, 0.2), x[1] + rng.range(-0.2, 0.2), x[2] + rng.range(-0.2, 0.2)];
        match refine_track(&obs, WorldPoint(start), 20) {
            Some(p) => {
                moved += (p.0 != start) as u64;
                h.all(&p.0)
            }
            None => h.word(1),
        }
    }
    println!("REFINE {moved} {}", h.0);
}
