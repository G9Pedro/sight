//! Declared coordinate reference system and frame origin of GeoJSON input.

use super::{GeoOrigin, R};
use crate::error::Error;
use crate::geom::geodesy::{is_geodetic, is_lng_lat, mean_lng_lat};
use crate::geom::V2;
use crate::json::{IndexMap, Value};

/// Coordinate systems that `sight map` reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Crs {
    /// WGS84 longitude and latitude in degrees.
    Wgs84,
    /// Local plan coordinates in metres.
    Local,
}

impl Crs {
    /// Parse a name such as `EPSG:4326`, `urn:ogc:def:crs:OGC:1.3:CRS84` or `local`.
    pub fn parse(name: &str) -> R<Self> {
        let key = name.trim().to_ascii_uppercase();
        let tail: Vec<&str> = key.split([':', '/']).filter(|s| !s.is_empty()).collect();
        let registered = match tail[..] {
            [authority, code] | ["URN", "OGC", "DEF", "CRS", authority, code] => (authority, code),
            ["URN", "OGC", "DEF", "CRS", authority, _, code] => (authority, code),
            ["HTTP" | "HTTPS", "WWW.OPENGIS.NET", "DEF", "CRS", authority, _, code] => (authority, code),
            _ => ("", ""),
        };
        match (key.as_str(), registered) {
            ("WGS84" | "CRS84", _) | (_, ("EPSG", "4326" | "4979") | ("OGC", "CRS84")) => Ok(Self::Wgs84),
            ("LOCAL" | "LOCAL-METRIC", _) => Ok(Self::Local),
            _ => Err(Error::InvalidInput(format!(
                "unsupported CRS \"{name}\": use EPSG:4326 (WGS84 longitude, latitude) or local (metres). Convert other systems to one of these first"
            ))),
        }
    }

    fn from_json(v: &Value) -> R<Self> {
        let name = v.as_str().or_else(|| v["properties"]["name"].as_str());
        Self::parse(name.ok_or("crs must be a name such as \"EPSG:4326\" or \"local\"")?)
    }
}

/// Caller-supplied declarations. They override what the file declares.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GeoInput {
    pub crs: Option<Crs>,
    /// `[longitude, latitude]` of the frame origin.
    pub origin: Option<V2>,
    /// Ellipsoidal height of the frame origin in metres.
    pub origin_height_m: Option<f64>,
}

fn flag<'a>(flags: &'a IndexMap<String, Option<String>>, key: &str) -> R<Option<&'a str>> {
    match flags.get(key) {
        None => Ok(None),
        Some(Some(v)) => Ok(Some(v)),
        Some(None) => Err(Error::InvalidInput(format!("--{key} needs a value"))),
    }
}

fn number(text: &str, key: &str) -> R<f64> {
    text.trim()
        .parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .ok_or_else(|| Error::InvalidInput(format!("--{key}: \"{text}\" is not a number")))
}

impl GeoInput {
    /// Read `--crs`, `--origin lon,lat[,h]` and `--origin-height`.
    pub fn from_flags(flags: &IndexMap<String, Option<String>>) -> R<Self> {
        let mut out = Self {
            crs: flag(flags, "crs")?.map(Crs::parse).transpose()?,
            origin: None,
            origin_height_m: flag(flags, "origin-height")?.map(|v| number(v, "origin-height")).transpose()?,
        };
        if let Some(text) = flag(flags, "origin")? {
            let parts = text.split(',').map(|p| number(p, "origin")).collect::<R<Vec<f64>>>()?;
            match parts[..] {
                [lon, lat] => out.origin = Some([lon, lat]),
                [lon, lat, h] => {
                    if out.origin_height_m.is_some_and(|o| o != h) {
                        return Err("--origin and --origin-height give different heights".into());
                    }
                    out.origin = Some([lon, lat]);
                    out.origin_height_m = Some(h);
                }
                _ => return Err("--origin takes lon,lat or lon,lat,heightM".into()),
            }
        }
        Ok(out)
    }

    pub(super) fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    pub(super) fn reject_for(&self, what: &str) -> R<()> {
        if self.is_empty() {
            Ok(())
        } else {
            Err(Error::InvalidInput(format!(
                "--crs, --origin and --origin-height apply to GeoJSON input, and {what} is not GeoJSON"
            )))
        }
    }
}

fn declared<'a>(doc: &'a Value, key: &str) -> Option<&'a Value> {
    [doc.get(key), doc["properties"].get(key)].into_iter().flatten().find(|v| !v.is_null())
}

/// Read an `origin` object `{latDeg, lonDeg, altM}`. A missing height is 0.
pub(super) fn read_origin(v: &Value) -> R<GeoOrigin> {
    let get =
        |k: &str| v[k].as_f64().ok_or_else(|| Error::InvalidInput(format!("origin needs a numeric \"{k}\"")));
    let alt_m = if v["altM"].is_null() { 0.0 } else { get("altM")? };
    checked(GeoOrigin { lat_deg: get("latDeg")?, lon_deg: get("lonDeg")?, alt_m })
}

fn checked(o: GeoOrigin) -> R<GeoOrigin> {
    if is_geodetic([o.lon_deg, o.lat_deg, o.alt_m]) {
        Ok(o)
    } else {
        Err(Error::InvalidInput(format!(
            "origin [{}, {}] is outside longitude [-180, 180] and latitude [-90, 90]",
            o.lon_deg, o.lat_deg
        )))
    }
}

/// The frame origin for GeoJSON coordinates, or `None` for local metres.
/// Undeclared GeoJSON is WGS84, as RFC 7946 defines.
pub(super) fn resolve(doc: &Value, input: &GeoInput, coords: &[V2]) -> R<Option<GeoOrigin>> {
    let file_origin = declared(doc, "origin").map(read_origin).transpose()?;
    let file_height = declared(doc, "originHeightM")
        .map(|h| h.as_f64().ok_or("originHeightM must be a number of metres"))
        .transpose()?;
    let crs = match input.crs {
        Some(c) => c,
        None => declared(doc, "crs").map(Crs::from_json).transpose()?.unwrap_or(Crs::Wgs84),
    };
    if crs == Crs::Local {
        let given = input.origin.is_some() || input.origin_height_m.is_some();
        if given || (input.crs.is_none() && (file_origin.is_some() || file_height.is_some())) {
            return Err("a geodetic origin needs WGS84 coordinates, and the CRS is local".into());
        }
        return Ok(None);
    }
    if let Some(p) = coords.iter().find(|p| !is_lng_lat(**p)) {
        return Err(Error::InvalidInput(format!(
            "coordinate [{}, {}] is not a WGS84 longitude and latitude. Declare local metres with --crs local or \"crs\": \"local\"",
            p[0], p[1]
        )));
    }
    let position =
        input.origin.or(file_origin.map(|o| [o.lon_deg, o.lat_deg])).or_else(|| mean_lng_lat(coords));
    let Some([lon_deg, lat_deg]) = position else { return Ok(None) };
    let alt_m = input.origin_height_m.or(file_height).or(file_origin.map(|o| o.alt_m)).unwrap_or(0.0);
    checked(GeoOrigin { lon_deg, lat_deg, alt_m }).map(Some)
}
