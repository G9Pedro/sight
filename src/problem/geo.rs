//! Placement of `lngLat` control in the scene's east-north-up frame.

use crate::error::{Error, Result};
use crate::geom::geodesy::{is_lng_lat, mean_lng_lat, EnuFrame};
use crate::geom::{V2, V3};
use crate::scene::{ControlSpec, GeoOriginSpec, Scene};

/// How a scene maps geodetic control onto its Cartesian frame.
///
/// With a declared origin height, `z` is a height above the origin's
/// ellipsoidal surface and passes through the full 3D transform. Without one,
/// the frame sits on the ellipsoid and `z` is used unchanged as `up`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneFrame {
    origin: GeoOriginSpec,
    frame: EnuFrame,
}

/// The `lngLat` that places a control. An explicit `xy` takes precedence.
fn placed_by_lng_lat(k: &ControlSpec) -> Option<V2> {
    if k.xy.is_some() {
        None
    } else {
        k.lng_lat
    }
}

fn checked(p: V2, what: &str) -> Result<V2> {
    if is_lng_lat(p) {
        Ok(p)
    } else {
        Err(Error::InvalidInput(format!(
            "{what}: lngLat [{}, {}] is outside longitude [-180, 180] and latitude [-90, 90]",
            p[0], p[1]
        )))
    }
}

impl SceneFrame {
    pub fn new(origin: GeoOriginSpec) -> Self {
        let [lng, lat] = origin.lng_lat;
        Self { origin, frame: EnuFrame::new([lng, lat, origin.height_m.unwrap_or(0.0)]) }
    }

    /// The declared origin, or the mean of the scene's `lngLat` control.
    pub fn of(sc: &Scene) -> Result<Option<Self>> {
        let mut points = Vec::new();
        for k in &sc.control {
            if let Some(p) = placed_by_lng_lat(k) {
                points.push(checked(p, &format!("control \"{}\"", k.point))?);
            }
        }
        let origin = sc
            .geo_origin
            .or_else(|| mean_lng_lat(&points).map(|lng_lat| GeoOriginSpec { lng_lat, height_m: None }));
        Ok(origin.map(Self::new))
    }

    pub fn origin(&self) -> GeoOriginSpec {
        self.origin
    }

    /// Whether heights follow the ellipsoid.
    pub fn is_3d(&self) -> bool {
        self.origin.height_m.is_some()
    }

    fn enu(&self, p: V2, z: f64) -> V3 {
        self.frame.to_enu([p[0], p[1], self.frame.origin()[2] + z])
    }

    /// Scene position of a geodetic position with input height `z`.
    pub fn place(&self, p: V2, z: f64) -> V3 {
        if self.is_3d() {
            self.enu(p, z)
        } else {
            let [e, n] = self.frame.to_en(p);
            [e, n, z]
        }
    }

    /// Inverse of [`SceneFrame::place`] for a plan position at input height `z`.
    pub fn lng_lat(&self, xy: V2, z: f64) -> V2 {
        let h = if self.is_3d() { self.frame.origin()[2] + z } else { 0.0 };
        let g = self.frame.to_geo_at_height(xy[0], xy[1], h);
        [g[0], g[1]]
    }

    /// Scene `up` of input height `z` at the plan position `xy`.
    pub fn up_at(&self, xy: V2, z: f64) -> f64 {
        if !self.is_3d() {
            return z;
        }
        let g = self.frame.to_geo_at_height(xy[0], xy[1], self.frame.origin()[2] + z);
        self.frame.to_enu(g)[2]
    }

    /// Scene `xy` and `z` of one control.
    pub fn control(frame: Option<&Self>, k: &ControlSpec) -> (Option<V2>, Option<f64>) {
        match (frame, placed_by_lng_lat(k)) {
            (Some(f), Some(p)) => {
                let [e, n, u] = f.place(p, k.z.unwrap_or(0.0));
                (Some([e, n]), k.z.map(|_| u))
            }
            _ => (k.xy, k.z),
        }
    }

    /// Scene `up` for a height `z` whose position is unknown, taken at the
    /// mean of the scene's `lngLat` control.
    pub fn unlocated_up(&self, sc: &Scene, z: f64) -> f64 {
        if !self.is_3d() {
            return z;
        }
        let points: Vec<V2> = sc.control.iter().filter_map(placed_by_lng_lat).collect();
        mean_lng_lat(&points).map_or(z, |p| self.enu(p, z)[2])
    }
}

/// Warning for a two-element origin when the ignored curvature drop exceeds
/// the vertical sigma of some control.
pub fn curvature_warning(sc: &Scene) -> Option<String> {
    let frame = SceneFrame::of(sc).ok()??;
    if frame.is_3d() {
        return None;
    }
    let affected: Vec<(&str, f64, f64)> = sc
        .control
        .iter()
        .filter(|k| k.z.is_some())
        .filter_map(|k| {
            let drop = -frame.enu(placed_by_lng_lat(k)?, 0.0)[2];
            let sigma = k.z_sigma.unwrap_or(k.sigma);
            (drop > sigma).then_some((k.point.as_str(), drop, sigma))
        })
        .collect();
    let &(name, drop, sigma) = affected.iter().max_by(|a, b| a.1.total_cmp(&b.1))?;
    Some(format!(
        "EARTH CURVATURE: {} lngLat control point(s) lie where the Earth's surface drops below the flat frame by more than their z sigma (worst \"{name}\": {drop:.3} m against {sigma:.3} m). z is used as flat height. Give \"geoOrigin\": [lng, lat, ellipsoidalHeightM] to treat z as height above the origin's surface",
        affected.len()
    ))
}
