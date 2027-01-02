//! WGS84 geodetic coordinates and the local east-north-up tangent frame.
//!
//! Every conversion goes through Earth-centred, Earth-fixed (ECEF) Cartesian
//! coordinates, so the frame is rigid and agrees with PROJ `topocentric`.
//! Geodetic triples are `[longitude_deg, latitude_deg, ellipsoidal_height_m]`.
//! Datum shifts and geoid undulations are the caller's responsibility.

use super::{add, dot, mv3, sub, tr3, M3, V2, V3};

/// Semi-major axis of the WGS84 ellipsoid in metres.
pub const WGS84_A: f64 = 6_378_137.0;
/// Flattening of the WGS84 ellipsoid.
pub const WGS84_F: f64 = 1.0 / 298.257_223_563;
const E2: f64 = WGS84_F * (2.0 - WGS84_F);

/// The fixed-point latitude iteration contracts by about `E2` per step near
/// the surface, so this many steps reach rounding error.
const LATITUDE_STEPS: usize = 8;
const HEIGHT_STEPS: usize = 20;
const HEIGHT_TOLERANCE_M: f64 = 1e-7;

/// Whether `[longitude, latitude]` is a finite position in degrees.
pub fn is_lng_lat(p: V2) -> bool {
    (-180.0..=180.0).contains(&p[0]) && (-90.0..=90.0).contains(&p[1])
}

/// Whether `p` is a finite geodetic position.
pub fn is_geodetic(p: V3) -> bool {
    is_lng_lat([p[0], p[1]]) && p[2].is_finite()
}

fn prime_vertical(sin_lat: f64) -> f64 {
    WGS84_A / (1.0 - E2 * sin_lat * sin_lat).sqrt()
}

/// Geodetic position to ECEF metres.
pub fn to_ecef(g: V3) -> V3 {
    let (sin_lon, cos_lon) = g[0].to_radians().sin_cos();
    let (sin_lat, cos_lat) = g[1].to_radians().sin_cos();
    let n = prime_vertical(sin_lat);
    let r = (n + g[2]) * cos_lat;
    [r * cos_lon, r * sin_lon, (n * (1.0 - E2) + g[2]) * sin_lat]
}

/// ECEF metres to geodetic position, by fixed-point iteration on latitude.
pub fn from_ecef(p: V3) -> V3 {
    let r = p[0].hypot(p[1]);
    let mut lat = p[2].atan2(r * (1.0 - E2));
    for _ in 0..LATITUDE_STEPS {
        let s = lat.sin();
        let next = (p[2] + E2 * prime_vertical(s) * s).atan2(r);
        if next == lat {
            break;
        }
        lat = next;
    }
    let (s, c) = lat.sin_cos();
    // Projecting onto the normal stays well conditioned at the poles.
    let h = r * c + p[2] * s - WGS84_A * (1.0 - E2 * s * s).sqrt();
    [p[1].atan2(p[0]).to_degrees(), lat.to_degrees(), h]
}

/// Mean of a set of positions, continuous across the antimeridian.
pub fn mean_lng_lat(points: &[V2]) -> Option<V2> {
    let first = points.first()?[0];
    let n = points.len() as f64;
    let offset: f64 = points.iter().map(|p| wrap_longitude(p[0] - first)).sum::<f64>() / n;
    let lat = points.iter().map(|p| p[1]).sum::<f64>() / n;
    Some([wrap_longitude(first + offset), lat])
}

fn wrap_longitude(lon: f64) -> f64 {
    if (-180.0..=180.0).contains(&lon) {
        lon
    } else {
        (lon + 180.0).rem_euclid(360.0) - 180.0
    }
}

/// Local tangent frame with axes east, north and up, in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnuFrame {
    origin: V3,
    ecef: V3,
    /// Rows are the east, north and up axes in ECEF.
    axes: M3,
}

impl EnuFrame {
    /// Frame tangent at the geodetic `origin`. Callers validate input with
    /// [`is_geodetic`].
    pub fn new(origin: V3) -> Self {
        let (so, co) = origin[0].to_radians().sin_cos();
        let (sl, cl) = origin[1].to_radians().sin_cos();
        Self {
            origin,
            ecef: to_ecef(origin),
            axes: [-so, co, 0.0, -sl * co, -sl * so, cl, cl * co, cl * so, sl],
        }
    }

    /// Geodetic position of the frame origin.
    pub fn origin(&self) -> V3 {
        self.origin
    }

    /// Geodetic position to `[east, north, up]`.
    pub fn to_enu(&self, g: V3) -> V3 {
        mv3(&self.axes, &sub(&to_ecef(g), &self.ecef))
    }

    /// `[east, north]` of a position at the origin's ellipsoidal height.
    pub fn to_en(&self, p: V2) -> V2 {
        let v = self.to_enu([p[0], p[1], self.origin[2]]);
        [v[0], v[1]]
    }

    /// `[east, north, up]` to geodetic position.
    pub fn to_geo(&self, v: V3) -> V3 {
        from_ecef(add(&self.ecef, &mv3(&tr3(&self.axes), &v), 1.0))
    }

    /// The geodetic position at ellipsoidal height `h` whose east and north
    /// are `e` and `n`. This is the inverse for callers that hold only a plan
    /// position. Returns NaN when the line along `up` misses that surface.
    pub fn to_geo_at_height(&self, e: f64, n: f64, h: f64) -> V3 {
        let up = [self.axes[6], self.axes[7], self.axes[8]];
        let radius = WGS84_A + h;
        let d2 = e * e + n * n;
        let mut u = (radius * radius - d2).sqrt() - (WGS84_A + self.origin[2]);
        for _ in 0..HEIGHT_STEPS {
            let g = self.to_geo([e, n, u]);
            let miss = h - g[2];
            if miss.abs() < HEIGHT_TOLERANCE_M {
                return [g[0], g[1], h];
            }
            let slope = dot(&normal(g), &up);
            if slope.is_nan() || slope <= 0.0 {
                break;
            }
            u += miss / slope;
        }
        [f64::NAN; 3]
    }
}

fn normal(g: V3) -> V3 {
    let (so, co) = g[0].to_radians().sin_cos();
    let (sl, cl) = g[1].to_radians().sin_cos();
    [cl * co, cl * so, sl]
}
