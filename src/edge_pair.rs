//! Subpixel parallel-edge and tapered cylinder measurements.
mod cylinder;
mod limbs;
mod parallel;
mod sampling;
mod statistics;

use crate::geom::V2;
use crate::image::Img;
pub use cylinder::{
    solve_vertical_cylinder_from_camera, solve_vertical_cylinder_from_edge_pair,
    solve_vertical_cylinder_limbs, solve_vertical_cylinder_limbs_from_camera,
};
pub use limbs::measure_cylinder_limbs;
use parallel::fit_parallel_for_signs;
use sampling::{edge_support_sigma, scan_edge_peaks};

const GAUSS_SIGMA: f64 = 0.85;
const GAUSS_RAD: isize = 3;
const SIGMA_FLOOR_PX: f64 = 0.008;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgePolarity {
    Opposite,
    Same,
    Auto,
}
crate::json::strings!(EdgePolarity { Opposite: "opposite", Same: "same", Auto: "auto" });

impl EdgePolarity {
    pub fn parse(s: &str) -> crate::error::Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "opposite" | "opp" | "bar" | "cylinder" => Ok(EdgePolarity::Opposite),
            "same" | "rail" | "stripe" => Ok(EdgePolarity::Same),
            "auto" => Ok(EdgePolarity::Auto),
            _ => Err(crate::Error::InvalidInput(format!(
                "unknown edge polarity \"{s}\": use opposite, same, or auto"
            ))),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            EdgePolarity::Opposite => "opposite",
            EdgePolarity::Same => "same",
            EdgePolarity::Auto => "auto",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EdgePairQuery {
    pub a0: [f64; 2],
    pub a1: [f64; 2],
    pub b0: [f64; 2],
    pub b1: [f64; 2],
    pub search_px: f64,
    pub samples: usize,
    pub polarity: EdgePolarity,
}

impl EdgePairQuery {
    pub fn from_segments(
        a0: [f64; 2],
        a1: [f64; 2],
        b0: [f64; 2],
        b1: [f64; 2],
        search_px: f64,
        samples: usize,
        polarity: EdgePolarity,
    ) -> Self {
        Self { a0, a1, b0, b1, search_px, samples, polarity }
    }

    pub fn from_centerline(
        c0: [f64; 2],
        c1: [f64; 2],
        half_width_px: f64,
        search_px: f64,
        samples: usize,
        polarity: EdgePolarity,
    ) -> Self {
        let dx = c1[0] - c0[0];
        let dy = c1[1] - c0[1];
        let len = dx.hypot(dy).max(1e-9);
        let nx = -dy / len;
        let ny = dx / len;
        let hw = half_width_px.abs();
        Self {
            a0: [c0[0] - hw * nx, c0[1] - hw * ny],
            a1: [c1[0] - hw * nx, c1[1] - hw * ny],
            b0: [c0[0] + hw * nx, c0[1] + hw * ny],
            b1: [c1[0] + hw * nx, c1[1] + hw * ny],
            search_px,
            samples,
            polarity,
        }
    }

    pub fn from_bar(
        p0: [f64; 2],
        p1: [f64; 2],
        along_px: f64,
        search_px: f64,
        samples: usize,
        polarity: EdgePolarity,
    ) -> Self {
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let len = dx.hypot(dy).max(1e-9);
        let nx = dx / len;
        let ny = dy / len;
        let tx = -ny;
        let ty = nx;
        let half = 0.5 * along_px.abs();
        Self {
            a0: [p0[0] - half * tx, p0[1] - half * ty],
            a1: [p0[0] + half * tx, p0[1] + half * ty],
            b0: [p1[0] - half * tx, p1[1] - half * ty],
            b1: [p1[0] + half * tx, p1[1] + half * ty],
            search_px,
            samples,
            polarity,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EdgePairFit {
    pub separation_px: f64,
    pub sigma_px: f64,
    pub angle_rad: f64,
    pub normal: [f64; 2],
    pub edge_a: [[f64; 2]; 2],
    pub edge_b: [[f64; 2]; 2],
    pub midpoint: [f64; 2],
    pub contrast_a: f64,
    pub contrast_b: f64,
    pub inliers_a: usize,
    pub inliers_b: usize,
    pub rms_px: f64,
    pub polarity: EdgePolarity,
}
crate::json::record!(both EdgePairFit {
    separation_px: "separationPx" field always,
    sigma_px: "sigmaPx" field always,
    angle_rad: "angleRad" field always,
    normal: "normal" field always,
    edge_a: "edgeA" field always,
    edge_b: "edgeB" field always,
    midpoint: "midpoint" field always,
    contrast_a: "contrastA" field always,
    contrast_b: "contrastB" field always,
    inliers_a: "inliersA" field always,
    inliers_b: "inliersB" field always,
    rms_px: "rmsPx" field always,
    polarity: "polarity" field always,
});

#[derive(Clone, Copy, Debug)]
pub struct CylinderLimbObservation {
    pub left_edge: [[f64; 2]; 2],
    pub right_edge: [[f64; 2]; 2],
    pub top_width_px: f64,
    pub mid_width_px: f64,
    pub bot_width_px: f64,
    pub sigma_px: f64,
    pub taper_px_per_px: f64,
    pub taper_sigma: f64,
    pub axis_length_px: f64,
    pub midpoint: [f64; 2],
    pub contrast_left: f64,
    pub contrast_right: f64,
    pub inliers_left: usize,
    pub inliers_right: usize,
    pub rms_px: f64,
    pub polarity: EdgePolarity,
    pub parallel_fit: EdgePairFit,
    cov_left: [f64; 3],
    cov_right: [f64; 3],
    mu_left: [f64; 2],
    mu_right: [f64; 2],
    n_left: [f64; 2],
    n_right: [f64; 2],
}
crate::json::record!(both CylinderLimbObservation {
    left_edge: "leftEdge" field always,
    right_edge: "rightEdge" field always,
    top_width_px: "topWidthPx" field always,
    mid_width_px: "midWidthPx" field always,
    bot_width_px: "botWidthPx" field always,
    sigma_px: "sigmaPx" field always,
    taper_px_per_px: "taperPxPerPx" field always,
    taper_sigma: "taperSigma" field always,
    axis_length_px: "axisLengthPx" field always,
    midpoint: "midpoint" field always,
    contrast_left: "contrastLeft" field always,
    contrast_right: "contrastRight" field always,
    inliers_left: "inliersLeft" field always,
    inliers_right: "inliersRight" field always,
    rms_px: "rmsPx" field always,
    polarity: "polarity" field always,
    parallel_fit: "parallelFit" field always,
    cov_left: "covLeft" field always,
    cov_right: "covRight" field always,
    mu_left: "muLeft" field always,
    mu_right: "muRight" field always,
    n_left: "nLeft" field always,
    n_right: "nRight" field always,
});

#[derive(Clone, Copy, Debug)]
pub enum CylinderConstraint {
    KnownRange { range_m: f64, range_sigma_m: f64 },
    KnownDiameter { diameter_m: f64, diameter_sigma_m: f64 },
}

#[derive(Clone, Copy, Debug)]
pub struct CylinderLimbFit {
    pub diameter_m: f64,
    pub diameter_sigma_m: f64,
    pub range_m: f64,
    pub range_sigma_m: f64,
    pub half_angle_rad: f64,
    pub separation_px: f64,
    pub separation_sigma_px: f64,
    pub tilt_deg: f64,
    pub tilt_sigma_deg: f64,
    pub rms_px: f64,
}
crate::json::record!(both CylinderLimbFit {
    diameter_m: "diameterM" field always,
    diameter_sigma_m: "diameterSigmaM" field always,
    range_m: "rangeM" field always,
    range_sigma_m: "rangeSigmaM" field always,
    half_angle_rad: "halfAngleRad" field always,
    separation_px: "separationPx" field always,
    separation_sigma_px: "separationSigmaPx" field always,
    tilt_deg: "tiltDeg" field always,
    tilt_sigma_deg: "tiltSigmaDeg" field always,
    rms_px: "rmsPx" field always,
});

#[derive(Clone, Copy)]
struct Peak {
    transect: usize,
    p: [f64; 2],
    offset: f64,
    contrast: f64,
    align: f64,
    sign: i8,
}

// Signed offsets use the same normal as peak sampling and refinement.
#[derive(Clone, Copy)]
struct Corridor {
    centerline: [V2; 2],
    origin: V2,
    tangent: V2,
    normal: V2,
    length: f64,
    offsets: [f64; 2],
}

struct OrientedQuery {
    a: [V2; 2],
    b: [V2; 2],
    corridor: Corridor,
}

#[derive(Clone, Copy)]
struct Candidate {
    fit: EdgePairFit,
    score: f64,
    signs: [i8; 2],
}

fn orient_query(query: &EdgePairQuery) -> crate::error::Result<OrientedQuery> {
    if !(query.search_px > 0.5 && query.search_px.is_finite()) {
        return Err("search_px must be a finite value > 0.5".into());
    }
    let a0 = query.a0;
    let a1 = query.a1;
    let mut b0 = query.b0;
    let mut b1 = query.b1;
    let da_vec = [a1[0] - a0[0], a1[1] - a0[1]];
    let db_vec = [b1[0] - b0[0], b1[1] - b0[1]];
    if da_vec[0] * db_vec[0] + da_vec[1] * db_vec[1] < 0.0 {
        std::mem::swap(&mut b0, &mut b1);
    }
    let c0 = [0.5 * (a0[0] + b0[0]), 0.5 * (a0[1] + b0[1])];
    let c1 = [0.5 * (a1[0] + b1[0]), 0.5 * (a1[1] + b1[1])];
    let dv = [c1[0] - c0[0], c1[1] - c0[1]];
    let len = dv[0].hypot(dv[1]);
    if len.is_nan() || len < 4.0 {
        return Err("edge-pair corridor must be at least 4 px long".into());
    }
    let t0 = [dv[0] / len, dv[1] / len];
    let o = [0.5 * (c0[0] + c1[0]), 0.5 * (c0[1] + c1[1])];
    let a_mid = [0.5 * (a0[0] + a1[0]), 0.5 * (a0[1] + a1[1])];
    let b_mid = [0.5 * (b0[0] + b1[0]), 0.5 * (b0[1] + b1[1])];
    let mut n0 = [-t0[1], t0[0]];
    if (b_mid[0] - a_mid[0]) * n0[0] + (b_mid[1] - a_mid[1]) * n0[1] < 0.0 {
        n0 = [-n0[0], -n0[1]];
    }
    let seed_da = (a_mid[0] - o[0]) * n0[0] + (a_mid[1] - o[1]) * n0[1];
    let seed_db = (b_mid[0] - o[0]) * n0[0] + (b_mid[1] - o[1]) * n0[1];
    if seed_db - seed_da < 1.5 {
        return Err("seed edge separation must be at least 1.5 px".into());
    }
    Ok(OrientedQuery {
        a: [a0, a1],
        b: [b0, b1],
        corridor: Corridor {
            origin: o,
            centerline: [c0, c1],
            length: len,
            tangent: t0,
            normal: n0,
            offsets: [seed_da, seed_db],
        },
    })
}

fn sign_pairs(pol: EdgePolarity) -> &'static [(i8, i8)] {
    match pol {
        EdgePolarity::Opposite => &[(1, -1), (-1, 1)],
        EdgePolarity::Same => &[(1, 1), (-1, -1)],
        EdgePolarity::Auto => &[(1, -1), (-1, 1), (1, 1), (-1, -1)],
    }
}

pub fn fit_edge_pair(img: &Img, query: &EdgePairQuery) -> crate::error::Result<EdgePairFit> {
    let OrientedQuery { a: [a0, a1], b: [b0, b1], corridor } = orient_query(query)?;
    let n0 = corridor.normal;
    let len = corridor.length;
    let n_samples = if query.samples == 0 {
        let span = len.min((img.w as f64).hypot(img.h as f64));
        (span.round() as usize).clamp(64, 2048)
    } else {
        query.samples.max(8)
    };
    let (peaks_a, valid_a) = scan_edge_peaks(img, a0, a1, n0, query.search_px, n_samples);
    let (peaks_b, valid_b) = scan_edge_peaks(img, b0, b1, n0, query.search_px, n_samples);
    let valid_t = valid_a.min(valid_b);
    if valid_t < 8 {
        return Err("insufficient in-bounds transects along edge-pair corridor".into());
    }
    let mut best: Option<Candidate> = None;
    for &(sa, sb) in sign_pairs(query.polarity) {
        if let Some((mut fit, sc)) = fit_parallel_for_signs(
            &peaks_a,
            &peaks_b,
            [sa, sb],
            &corridor,
            n_samples,
            valid_t,
            query.search_px,
        ) {
            if best.is_none_or(|b| sc > b.score) {
                let Some(floor) = edge_support_sigma(img, fit.edge_a, fit.edge_b, fit.normal, sa, sb) else {
                    continue;
                };
                fit.sigma_px = fit.sigma_px.max(floor);
                best = Some(Candidate { fit, score: sc, signs: [sa, sb] });
            }
        }
    }
    let Candidate { fit: fit1, signs: [sa, sb], .. } =
        best.ok_or_else(|| "could not fit coherent parallel edge pair".to_string())?;
    let refine_search = (query.search_px * 0.5).clamp(2.0, 4.0).min(query.search_px);
    let (pa2, va2) =
        scan_edge_peaks(img, fit1.edge_a[0], fit1.edge_a[1], fit1.normal, refine_search, n_samples);
    let (pb2, vb2) =
        scan_edge_peaks(img, fit1.edge_b[0], fit1.edge_b[1], fit1.normal, refine_search, n_samples);
    let vt2 = va2.min(vb2);
    if vt2 >= 8 {
        let t1 = [fit1.angle_rad.cos(), fit1.angle_rad.sin()];
        let c0_2 =
            [0.5 * (fit1.edge_a[0][0] + fit1.edge_b[0][0]), 0.5 * (fit1.edge_a[0][1] + fit1.edge_b[0][1])];
        let c1_2 =
            [0.5 * (fit1.edge_a[1][0] + fit1.edge_b[1][0]), 0.5 * (fit1.edge_a[1][1] + fit1.edge_b[1][1])];
        let o2 = fit1.midpoint;
        let len2 = (c1_2[0] - c0_2[0]).hypot(c1_2[1] - c0_2[1]).max(1.0);
        let half_sep = 0.5 * fit1.separation_px;
        if let Some((mut fit2, _)) = fit_parallel_for_signs(
            &pa2,
            &pb2,
            [sa, sb],
            &Corridor {
                origin: o2,
                tangent: t1,
                normal: fit1.normal,
                offsets: [-half_sep, half_sep],
                centerline: [c0_2, c1_2],
                length: len2,
            },
            n_samples,
            vt2,
            refine_search,
        ) {
            if let Some(floor) = edge_support_sigma(img, fit2.edge_a, fit2.edge_b, fit2.normal, sa, sb) {
                fit2.sigma_px = fit2.sigma_px.max(floor);
                return Ok(fit2);
            }
        }
    }
    Ok(fit1)
}

pub fn edge_pair_from_bar(
    img: &Img,
    p0: [f64; 2],
    p1: [f64; 2],
    along_px: f64,
    search_px: f64,
    polarity: EdgePolarity,
) -> crate::error::Result<EdgePairFit> {
    let query = EdgePairQuery::from_bar(p0, p1, along_px, search_px, 0, polarity);
    fit_edge_pair(img, &query)
}
