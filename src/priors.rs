
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;

const DEFAULT: &str = include_str!("../priors/default.json");

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Object {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub length: Option<f64>,
    #[serde(default)]
    pub width: Option<f64>,
    #[serde(default)]
    pub height: Option<f64>,
    #[serde(default)]
    pub diameter: Option<f64>,
    #[serde(default)]
    pub sigma: Option<Value>,
    #[serde(default)]
    pub basis: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub says: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Priors {
    #[serde(default)]
    pub objects: IndexMap<String, Object>,
}

pub struct Known {
    pub meters: f64,
    pub sigma: Option<f64>,
    pub source: String,
}

impl Priors {
    pub fn load(extra: &[String]) -> Result<Priors, String> {
        let mut p: Priors = serde_json::from_str(DEFAULT).map_err(|e| format!("default priors: {e}"))?;
        for f in extra {
            let text = std::fs::read_to_string(f).map_err(|e| format!("priors {f}: {e}"))?;
            let q: Priors = serde_json::from_str(&text).map_err(|e| format!("priors {f}: {e}"))?;
            p.objects.extend(q.objects);
        }
        Ok(p)
    }

    pub fn length(&self, v: &Value) -> Result<Known, String> {
        if let Some(m) = v.as_f64() {
            return Ok(Known { meters: m, sigma: None, source: "given".into() });
        }
        let s = v.as_str().ok_or("a known length is meters or \"<object>.<length|width|height|diameter>\"")?;
        if let Ok(m) = s.parse::<f64>() {
            return Ok(Known { meters: m, sigma: None, source: "given".into() });
        }
        let s = s.strip_prefix("unit:").unwrap_or(s);
        let (id, dim) = s.rsplit_once('.').ok_or_else(|| format!("\"{s}\": give <object>.<length|width|height|diameter>"))?;
        let o = self.objects.get(id).ok_or_else(|| format!("no object \"{id}\" in the priors (see `sight priors`); pass --priors <file> to add one"))?;
        let m = match dim {
            "length" => o.length,
            "width" => o.width,
            "height" => o.height,
            "diameter" => o.diameter,
            _ => None,
        }
        .ok_or_else(|| format!("object \"{id}\" has no {dim}"))?;
        let sigma = match &o.sigma {
            Some(Value::Number(n)) => n.as_f64(),
            Some(Value::Object(per)) => per.get(dim).and_then(|x| x.as_f64()),
            _ => None,
        };
        Ok(Known {
            meters: m,
            sigma,
            source: format!("{id}.{dim} = {m} m ({}{})", o.basis.clone().unwrap_or("given".into()), o.source.as_ref().map(|u| format!(", {u}")).unwrap_or_default()),
        })
    }
}
