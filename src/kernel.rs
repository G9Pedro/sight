//! The transport boundary shared by the command line, MCP and the browser worker.
//! Insufficient evidence is a valid solver response, not a decoding failure.
use crate::json::Value;
use std::{error::Error, fmt};

#[derive(Debug)]
pub enum KernelError {
    Unsupported(String),
    InvalidRequest(crate::json::Error),
    Rejected { command: &'static str, reason: crate::Error },
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(name) => write!(f, "unsupported kernel command {name}"),
            Self::InvalidRequest(source) => write!(f, "invalid request: {source}"),
            Self::Rejected { command, reason } => write!(f, "{command}: {reason}"),
        }
    }
}
impl Error for KernelError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidRequest(source) => Some(source),
            Self::Rejected { reason, .. } => Some(reason),
            _ => None,
        }
    }
}

pub enum Job {
    Prove(Box<crate::proof::Request>),
    Capture(Box<crate::guide::Request>),
    Motion(crate::motion::Capture),
    #[cfg(not(target_arch = "wasm32"))]
    EdgeCad(crate::edge_cad::Request),
}

impl Job {
    pub fn decode(command: &str, input: Value) -> Result<Self, KernelError> {
        match command {
            "prove" => crate::json::from_value(input).map(Self::Prove),
            "capture" => crate::json::from_value(input).map(Self::Capture),
            "motion" => crate::json::from_value(input).map(Self::Motion),
            #[cfg(not(target_arch = "wasm32"))]
            "edge-cad" => crate::json::from_value(input).map(Self::EdgeCad),
            _ => return Err(KernelError::Unsupported(command.to_owned())),
        }
        .map_err(KernelError::InvalidRequest)
    }

    pub fn execute(self) -> Result<Value, KernelError> {
        let (command, result) = match self {
            Self::Prove(request) => ("prove", crate::proof::solve_request(*request)),
            Self::Capture(request) => ("capture", crate::guide::solve_request(*request)),
            Self::Motion(request) => ("motion", crate::motion::solve_request(request)),
            #[cfg(not(target_arch = "wasm32"))]
            Self::EdgeCad(request) => ("edge-cad", crate::edge_cad::solve_request(request)),
        };
        result.map_err(|reason| KernelError::Rejected { command, reason })
    }
}

pub fn dispatch(command: &str, input: Value) -> crate::error::Result<Value> {
    Job::decode(command, input).and_then(Job::execute).map_err(|e| match e {
        KernelError::Rejected { command, reason } => reason.context(command),
        KernelError::InvalidRequest(source) => crate::Error::from(source).context("invalid request"),
        KernelError::Unsupported(_) => crate::Error::InvalidInput(e.to_string()),
    })
}
