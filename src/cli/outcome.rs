//! One explicit mapping from wire outcomes to process status and MCP isError.
//! Inspect only requested outputs, not nested observations or historical data.
use crate::json::{json, Value};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Outcome {
    Completed = 0,
    Failed = 1,
    Unavailable = 2,
    ReliabilityFailure = 3,
}

impl Outcome {
    pub fn from_result(result: &Value, strict: bool) -> Self {
        let failed = |value: &Value| {
            value["ok"].as_bool() == Some(false)
                || matches!(value["status"].as_str(), Some("error" | "failed" | "unavailable"))
        };
        if result["status"] == "unavailable" {
            Self::Unavailable
        } else if failed(result)
            || ["tiles", "renders", "report", "splat", "mesh", "cad"].iter().any(|&key| failed(&result[key]))
        {
            Self::Failed
        } else if strict && !result.is_null() && result["reliability"]["status"] != "conditional" {
            Self::ReliabilityFailure
        } else {
            Self::Completed
        }
    }
    pub fn code(self) -> u8 {
        self as u8
    }
}

pub fn exit_code(result: &Value, strict: bool) -> u8 {
    Outcome::from_result(result, strict).code()
}

#[derive(Debug)]
pub struct Execution {
    pub value: Value,
    pub outcome: Outcome,
}

#[derive(Debug)]
pub struct Failure {
    pub command: String,
    pub kind: FailureKind,
}

#[derive(Debug)]
pub enum FailureKind {
    UnknownCommand(String),
    MissingScene(String),
    Usage(String),
    Execution(crate::Error),
    Output(std::io::Error),
}

impl From<FailureKind> for crate::Error {
    fn from(kind: FailureKind) -> Self {
        match kind {
            FailureKind::Execution(e) => e,
            FailureKind::Output(e) => Self::from(e).context("writing command output"),
            other => Self::InvalidInput(other.to_string()),
        }
    }
}
impl From<crate::json::Error> for FailureKind {
    fn from(e: crate::json::Error) -> Self {
        Self::Execution(e.into())
    }
}
impl From<crate::Error> for FailureKind {
    fn from(error: crate::Error) -> Self {
        Self::Execution(error)
    }
}
impl From<String> for FailureKind {
    fn from(message: String) -> Self {
        Self::Execution(message.into())
    }
}

impl From<std::io::Error> for FailureKind {
    fn from(error: std::io::Error) -> Self {
        Self::Output(error)
    }
}

impl fmt::Display for FailureKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownCommand(cmd) => {
                write!(f, "unknown command \"{cmd}\" (run `sight help` or `sight schema`)")
            }
            Self::MissingScene(path) => write!(f, "{path}: no such scene (sight init {path})"),
            Self::Usage(message) => f.write_str(message),
            Self::Execution(error) => error.fmt(f),
            Self::Output(e) => write!(f, "writing command output: {e}"),
        }
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.kind.fmt(f)
    }
}

impl std::error::Error for Failure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.kind {
            FailureKind::Execution(e) => Some(e),
            FailureKind::Output(e) => Some(e),
            _ => None,
        }
    }
}

impl Failure {
    pub fn json(&self) -> Value {
        let mut obj = match &self.kind {
            FailureKind::Execution(error) => error.response(),
            kind => {
                let code = match kind {
                    FailureKind::UnknownCommand(_) => "unknown_command",
                    FailureKind::MissingScene(_) => "missing_scene",
                    FailureKind::Usage(_) => "usage",
                    _ => "output",
                };
                json!({"ok":false,"error":self.to_string(),"errorCode":code})
            }
        };
        match &self.kind {
            FailureKind::UnknownCommand(name) => {
                if let Some(suggestion) = crate::inspect::suggest_command(name).filter(|s| s != name) {
                    obj["didYouMean"] = json!(suggestion);
                }
                obj["hint"]=json!("Run `sight schema` for machine-readable command specs or `sight guide` for agent playbooks.");
            }
            FailureKind::MissingScene(path) => {
                obj["hint"] = json!(format!("Run `sight init {path}` to create the scene."))
            }
            _ if crate::inspect::command_help(&self.command).is_some() => {
                let cmd = &self.command;
                obj["hint"] = json!(format!("Run `sight {cmd} --help` or `sight schema {cmd}` for usage."));
            }
            _ => {}
        }
        obj
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::json;

    #[test]
    fn only_actionable_failures_affect_the_process() {
        assert_eq!(exit_code(&json!({"ok":true,"tiles":{"ok":false}}), false), 1);
        assert_eq!(exit_code(&json!({"diagnostics":{"ok":false}}), false), 0);
        assert_eq!(exit_code(&json!({"status":"unavailable","ok":false}), true), 2);
        assert_eq!(exit_code(&json!({"ok":true}), true), 3);
    }
}
