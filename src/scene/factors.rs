//! Scene records for single-observation edge factors and one-sided bounds.
use super::CylinderSpec;
use crate::geom::V2;
use crate::json::{alias, field, object, optional, Decode, Encode, IndexMap, Result, Value};

macro_rules! strict_record {
    ($t:ident { $($body:tt)* }) => {
        crate::json::record!(write $t { $($body)* });
        crate::json::record!(strict $t { $($body)* });
    };
}

/// Pixels on one straight image edge. A lone `[x, y]` is read as one sample.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Samples(pub Vec<V2>);

impl Encode for Samples {
    fn encode(&self) -> Value {
        self.0.encode()
    }
}

impl Decode for Samples {
    fn decode(v: &Value) -> Result<Self> {
        let lone = v.as_array().and_then(|a| a.first()).is_some_and(|x| x.as_f64().is_some());
        if lone {
            return Ok(Self(vec![Decode::decode(v)?]));
        }
        Vec::decode(v).map(Self)
    }
}

/// Pixels seen on a straight edge in one view.
#[derive(Clone, Debug, Default)]
pub struct EdgeSeen {
    pub px: Samples,
    pub sigma_px: Option<f64>,
}

strict_record!(EdgeSeen {
    px: "px" field always,
    sigma_px: "sigmaPx" optional some,
});

/// A straight edge through points `a` and `b`, seen at arbitrary places along it.
#[derive(Clone, Debug, Default)]
pub struct EdgeSpec {
    pub name: Option<String>,
    pub a: String,
    pub b: String,
    pub seen: IndexMap<String, EdgeSeen>,
    pub source: Option<String>,
}

strict_record!(EdgeSpec {
    name: "name" optional some,
    a: "a" field always,
    b: "b" field always,
    seen: "seen" field always,
    source: "source" optional some,
});

/// One tangent silhouette of a cylinder in one view.
#[derive(Clone, Debug, Default)]
pub struct SilhouetteSpec {
    pub px: Samples,
    pub sigma_px: Option<f64>,
    /// Image direction from the silhouette toward the body of the cylinder.
    pub inside: Option<V2>,
    pub source: Option<String>,
}

strict_record!(SilhouetteSpec {
    px: "px" field always,
    sigma_px: "sigmaPx" optional some,
    inside: "inside" optional some,
    source: "source" optional some,
});

/// A lower and/or upper limit on a measured length, in the vocabulary of `measures`.
#[derive(Clone, Debug, Default)]
pub struct BoundSpec {
    pub name: Option<String>,
    pub kind: Option<String>,
    pub a: String,
    pub b: Option<String>,
    pub min_m: Option<f64>,
    pub max_m: Option<f64>,
    pub sigma_m: f64,
    pub source: Option<String>,
}

strict_record!(BoundSpec {
    name: "name" optional some,
    kind: "kind" optional some,
    a: "a" field always,
    b: "b" optional some,
    min_m: "minM" optional some,
    max_m: "maxM" optional some,
    sigma_m: "sigmaM" field always,
    source: "source" optional some,
});

impl BoundSpec {
    pub fn kind(&self) -> &str {
        self.kind.as_deref().unwrap_or("distance")
    }

    pub fn label(&self) -> String {
        self.name.clone().unwrap_or_else(|| match &self.b {
            Some(b) => format!("{} {}-{}", self.kind(), self.a, b),
            None => format!("{} {}", self.kind(), self.a),
        })
    }
}

impl Decode for CylinderSpec {
    fn decode(v: &Value) -> Result<Self> {
        let m = object(v)?;
        let mut spec = CylinderSpec {
            limbs: IndexMap::new(),
            diameter: optional(m, "diameter")?,
            sigma: optional(m, "sigma")?,
            axis_point: alias(m, "axisPoint", "axis_point")?,
            axis_ends: optional(m, "axisEnds")?,
            silhouettes: optional(m, "silhouettes")?,
        };
        if !m.contains_key("limbs") && !spec.silhouettes.is_empty() {
            return Ok(spec);
        }
        let limbs: Value = field(m, "limbs")?;
        let limbs = object(&limbs).map_err(|e| format!("limbs: {e}"))?;
        for (view, edges) in limbs {
            let context = |e: crate::json::Error| format!("limbs: {view}: {e}");
            // A view that shows one limb of the pair carries a single silhouette.
            if edges.as_array().is_some_and(|a| a.len() == 1) {
                let [edge]: [[V2; 2]; 1] = Decode::decode(edges).map_err(context)?;
                let single = SilhouetteSpec { px: Samples(edge.to_vec()), ..Default::default() };
                spec.silhouettes.entry(view.clone()).or_default().push(single);
            } else {
                spec.limbs.insert(view.clone(), Decode::decode(edges).map_err(context)?);
            }
        }
        Ok(spec)
    }
}
