//! `model`: the solved cameras a scene starts from.
use crate::json::{Decode, Encode, IndexMap, Result, Value};
use std::path::PathBuf;

/// `"run/model.json"` or `{"path": "run/model.json", "frames": {"view": "frame"}}`.
#[derive(Clone, Debug, Default)]
pub struct ModelSpec {
    /// A `model.json` file or the directory that holds one, relative to the scene.
    pub path: String,
    /// Model frame of each view whose name, image or time does not identify it.
    pub frames: IndexMap<String, String>,
    /// Directory of the scene file. Not serialized.
    pub base: PathBuf,
}

#[derive(Default)]
struct Fields {
    path: String,
    frames: IndexMap<String, String>,
}
crate::json::record!(write Fields {
    path: "path" field always,
    frames: "frames" optional nonempty,
});
crate::json::record!(strict Fields {
    path: "path" field always,
    frames: "frames" optional nonempty,
});

impl ModelSpec {
    pub fn new(path: impl Into<String>) -> Self {
        Self { path: path.into(), ..Default::default() }
    }

    pub fn resolved(&self) -> PathBuf {
        self.base.join(&self.path)
    }
}

impl Encode for ModelSpec {
    fn encode(&self) -> Value {
        if self.frames.is_empty() {
            return self.path.encode();
        }
        Fields { path: self.path.clone(), frames: self.frames.clone() }.encode()
    }
}

impl Decode for ModelSpec {
    fn decode(v: &Value) -> Result<Self> {
        let spec = match v {
            Value::String(path) => Self::new(path.clone()),
            Value::Object(_) => {
                let Fields { path, frames } = Fields::decode(v)?;
                Self { path, frames, base: PathBuf::new() }
            }
            _ => return Err("model: give the path of a model.json, or {\"path\", \"frames\"}".into()),
        };
        if spec.path.trim().is_empty() {
            return Err("model: the path is empty".into());
        }
        Ok(spec)
    }
}
