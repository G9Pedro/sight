use crate::json::IndexMap;
use crate::json::Value;

const DEFAULT: &str = include_str!("../priors/default.json");

#[derive(Clone, Debug)]
pub struct Object {
    pub category: Option<String>,
    pub name: Option<String>,
    pub length: Option<f64>,
    pub width: Option<f64>,
    pub height: Option<f64>,
    pub diameter: Option<f64>,
    pub dims: IndexMap<String, f64>,
    pub sigma: Option<Value>,
    pub basis: Option<String>,
    pub source: Option<String>,
    pub says: Option<String>,
}
crate::json::record!(both Object {
    category: "category" optional always,
    name: "name" optional always,
    length: "length" optional always,
    width: "width" optional always,
    height: "height" optional always,
    diameter: "diameter" optional always,
    dims: "dims" optional always,
    sigma: "sigma" optional always,
    basis: "basis" optional always,
    source: "source" optional always,
    says: "says" optional always,
});

impl Object {
    pub fn dim(&self, key: &str) -> Option<f64> {
        match key {
            "length" => self.length,
            "width" => self.width,
            "height" => self.height,
            "diameter" => self.diameter,
            other => self.dims.get(other).copied(),
        }
    }

    pub fn all_dims(&self) -> IndexMap<String, f64> {
        let mut out = IndexMap::new();
        for (k, v) in [
            ("length", self.length),
            ("width", self.width),
            ("height", self.height),
            ("diameter", self.diameter),
        ] {
            if let Some(v) = v {
                out.insert(k.to_string(), v);
            }
        }
        for (k, &v) in &self.dims {
            out.entry(k.clone()).or_insert(v);
        }
        out
    }

    pub fn sigma_for(&self, dim: &str) -> Option<f64> {
        match &self.sigma {
            Some(Value::Number(n)) => n.as_f64(),
            Some(Value::Object(per)) => per.get(dim).and_then(|x| x.as_f64()),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Priors {
    pub objects: IndexMap<String, Object>,
}
crate::json::record!(both Priors {
    objects: "objects" optional always,
});

#[derive(Clone, Debug)]
pub struct Known {
    pub meters: f64,
    pub sigma: Option<f64>,
    pub source: String,
}

fn parse_unit_length(s: &str) -> Option<f64> {
    let s = s.trim();
    if let Ok(m) = s.parse::<f64>() {
        return m.is_finite().then_some(m);
    }
    let lower = s.to_ascii_lowercase();
    for (suffix, scale) in [("mm", 0.001), ("cm", 0.01), ("in", 0.0254), ("ft", 0.3048), ("m", 1.0)] {
        if let Some(num) = lower.strip_suffix(suffix) {
            if let Ok(v) = num.trim().parse::<f64>() {
                if v.is_finite() {
                    return Some(v * scale);
                }
            }
        }
    }
    None
}

pub fn strip_bom(s: &str) -> &str {
    s.strip_prefix('\u{feff}').unwrap_or(s)
}

impl Priors {
    pub fn from_json(text: &str) -> crate::error::Result<Priors> {
        Ok(crate::json::from_str(strip_bom(text)).map_err(|e| format!("{e}"))?)
    }

    pub fn load(extra: &[String]) -> crate::error::Result<Priors> {
        let mut p = Self::from_json(DEFAULT).map_err(|e| format!("default priors: {e}"))?;
        for f in extra {
            let text = std::fs::read_to_string(f).map_err(|e| format!("priors {f}: {e}"))?;
            let q = Self::from_json(&text).map_err(|e| format!("priors {f}: {e}"))?;
            p.objects.extend(q.objects);
        }
        Ok(p)
    }

    pub fn length(&self, v: &Value) -> crate::error::Result<Known> {
        if let Some(m) = v.as_f64() {
            return Ok(Known { meters: m, sigma: None, source: "given".into() });
        }
        let s =
            v.as_str().ok_or("a known length is meters (e.g. 2.5, 36in, 1200mm) or \"<object>.<dim>\"")?;
        if let Some(m) = parse_unit_length(s) {
            return Ok(Known { meters: m, sigma: None, source: "given".into() });
        }
        let s = s.strip_prefix("unit:").unwrap_or(s);
        let (id, dim) =
            s.rsplit_once('.').ok_or_else(|| format!("\"{s}\": give meters or <object>.<dim>"))?;
        let o = self.objects.get(id).ok_or_else(|| {
            format!("no object \"{id}\" in the priors (see `sight priors`); pass --priors <file> to add one")
        })?;
        let m = o.dim(dim).ok_or_else(|| {
            let avail: Vec<String> = o.all_dims().keys().cloned().collect();
            format!("object \"{id}\" has no {dim} (available: {})", avail.join(", "))
        })?;
        let sigma = o.sigma_for(dim);
        Ok(Known {
            meters: m,
            sigma,
            source: format!(
                "{id}.{dim} = {m} m ({}{})",
                o.basis.clone().unwrap_or("given".into()),
                o.source.as_ref().map(|u| format!(", {u}")).unwrap_or_default()
            ),
        })
    }
}
