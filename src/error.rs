//! Errors shared by native commands, the library and the browser kernel.
//! Keep paths and original causes until the transport serializes the response.
use std::{
    fmt, io,
    path::{Path, PathBuf},
};

pub type Result<T> = std::result::Result<T, Error>;

/// Two measurements of the same undirected edge, in metres.
#[derive(Debug, Clone)]
pub struct ScaleReading {
    pub name: String,
    pub meters: f64,
    pub sigma: f64,
}

#[derive(Debug)]
pub struct ScaleConflict {
    pub endpoints: [String; 2],
    pub readings: [ScaleReading; 2],
    pub combined_sigma: f64,
}

impl fmt::Display for ScaleConflict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [a, b] = &self.endpoints;
        let [left, right] = &self.readings;
        write!(f, "conflicting scale anchors on {a}–{b}: {} {} ± {} m vs {} {} ± {} m ({:.2} combined sigma). Check the object, units and endpoint identities before solving",
            left.name, left.meters, left.sigma, right.name, right.meters, right.sigma, self.combined_sigma)
    }
}

#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    InvalidInput(String),
    Context {
        label: String,
        source: Box<Error>,
    },
    Geometry(String),
    Backend(String),
    Format(String),
    ScaleConflict(Box<ScaleConflict>),
    Io {
        path: Option<PathBuf>,
        source: io::Error,
    },
    Json {
        path: Option<PathBuf>,
        source: crate::json::Error,
    },
    #[cfg(not(target_arch = "wasm32"))]
    Ply(crate::mesh_io::PlyError),
}

impl Error {
    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidInput(_) => "invalid_input",
            Self::Context { source, .. } => source.code(),
            Self::Geometry(_) => "geometry",
            Self::Backend(_) => "backend",
            Self::Format(_) => "invalid_format",
            Self::ScaleConflict(_) => "scale_conflict",
            Self::Io { .. } => "io",
            Self::Json { .. } => "json",
            #[cfg(not(target_arch = "wasm32"))]
            Self::Ply(_) => "ply",
        }
    }

    pub fn context(self, label: impl Into<String>) -> Self {
        Self::Context { label: label.into(), source: Box::new(self) }
    }
    pub fn root(&self) -> &Self {
        match self {
            Self::Context { source, .. } => source.root(),
            error => error,
        }
    }
    pub fn response(&self) -> crate::json::Value {
        let mut obj = crate::json!({"ok":false,"error":self.to_string(),"errorCode":self.code()});
        if let Self::ScaleConflict(conflict) = self.root() {
            let readings = conflict
                .readings
                .each_ref()
                .map(|r| crate::json!({"name":r.name,"lengthM":r.meters,"sigmaM":r.sigma}));
            obj["witness"] = crate::json!({
                "endpoints":conflict.endpoints,"combinedSigma":conflict.combined_sigma,"readings":readings
            });
        }
        obj
    }
    pub fn io(path: impl AsRef<Path>, source: io::Error) -> Self {
        Self::Io { path: Some(path.as_ref().to_owned()), source }
    }

    pub fn json(path: impl AsRef<Path>, source: crate::json::Error) -> Self {
        Self::Json { path: Some(path.as_ref().to_owned()), source }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Context { label, source } => write!(f, "{label}: {source}"),
            Self::InvalidInput(text) | Self::Geometry(text) | Self::Backend(text) | Self::Format(text) => {
                f.write_str(text)
            }
            Self::ScaleConflict(conflict) => conflict.fmt(f),
            Self::Io { path, source } => with_path(f, path.as_deref(), source),
            Self::Json { path, source } => with_path(f, path.as_deref(), source),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Ply(source) => source.fmt(f),
        }
    }
}

fn with_path(f: &mut fmt::Formatter<'_>, path: Option<&Path>, source: &dyn fmt::Display) -> fmt::Result {
    if let Some(p) = path {
        write!(f, "{}: ", p.display())?;
    }
    source.fmt(f)
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Context { source, .. } => Some(source.as_ref()),
            Self::Io { source, .. } => Some(source),
            Self::Json { source, .. } => Some(source),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Ply(source) => Some(source),
            _ => None,
        }
    }
}
impl From<io::Error> for Error {
    fn from(source: io::Error) -> Self {
        Self::Io { path: None, source }
    }
}
impl From<crate::json::Error> for Error {
    fn from(source: crate::json::Error) -> Self {
        Self::Json { path: None, source }
    }
}
impl From<String> for Error {
    fn from(text: String) -> Self {
        Self::InvalidInput(text)
    }
}
impl From<&str> for Error {
    fn from(text: &str) -> Self {
        Self::InvalidInput(text.to_owned())
    }
}
impl crate::json::Encode for Error {
    fn encode(&self) -> crate::json::Value {
        crate::json::Value::String(self.to_string())
    }
}
