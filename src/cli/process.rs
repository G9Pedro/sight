//! The process adapter owns printing and global switches. Library and MCP
//! callers can execute a command without producing stdout side effects.
use super::*;
use std::io::Write;

pub fn run(argv: Vec<String>) -> R<Value> {
    run_typed(argv).map(|execution| execution.value).map_err(|failure| failure.kind.into())
}

pub fn run_typed(argv: Vec<String>) -> Result<Execution, Failure> {
    let (a, priors) = args::parse_with_priors(&argv);
    let command = a.pos.first().cloned().unwrap_or_else(|| "help".into());
    let strict = a.flags.contains_key("strict");
    let value = invoke(&command, a, &argv, priors, strict).map_err(|kind| Failure { command, kind })?;
    Ok(Execution { outcome: Outcome::from_result(&value, strict), value })
}

fn print_json(value: &Value, pretty: bool) -> Result<(), FailureKind> {
    let encoded = if pretty { crate::json::to_string_pretty(value) } else { crate::json::to_string(value) };
    writeln!(std::io::stdout().lock(), "{}", encoded?)?;
    Ok(())
}

fn invoke(
    cmd: &str,
    a: Args,
    argv: &[String],
    priors: Vec<String>,
    strict: bool,
) -> Result<Value, FailureKind> {
    if (cmd == "help" && !a.flags.contains_key("version"))
        || cmd == "-h"
        || a.flags.contains_key("help")
        || argv.iter().take_while(|s| *s != "--").any(|s| s == "-h")
    {
        let topic = if matches!(cmd, "help" | "-h") { a.pos.get(1).map(String::as_str) } else { Some(cmd) };
        if a.flags.contains_key("json") {
            let schema = crate::inspect::schema_json(topic).map_err(|e| match topic {
                Some(name) => FailureKind::UnknownCommand(name.into()),
                None => FailureKind::Execution(e),
            })?;
            print_json(&schema, true)?;
        } else if let Some(name) = topic {
            let help =
                crate::inspect::command_help(name).ok_or_else(|| FailureKind::UnknownCommand(name.into()))?;
            write!(std::io::stdout().lock(), "{help}")?;
        } else {
            write!(std::io::stdout().lock(), "{HELP}")?;
        }
        return Ok(Value::Null);
    }
    if cmd == "version" || cmd == "-V" || a.flags.contains_key("version") {
        writeln!(std::io::stdout().lock(), "sight {VERSION}")?;
        return Ok(Value::Null);
    }
    if strict && !matches!(cmd, "solve" | "explain" | "auto") {
        return Err(FailureKind::Usage("--strict is supported for solve, explain and auto".into()));
    }
    if a.flags.contains_key("ffmpeg") {
        crate::video::enable_ffmpeg();
    }
    if cmd == "mcp" {
        if let Some(dev) = a.get("device") {
            crate::gpu::set_device_preference(dev)?;
        }
        crate::mcp::serve_stdio()?;
        return Ok(Value::Null);
    }
    let ctx = Ctx {
        priors: Priors::load(&priors)?,
        no_solve: a.flags.contains_key("no-solve"),
        pretty: a.flags.contains_key("pretty"),
        full: a.flags.contains_key("full"),
    };
    let result = dispatch(a, argv, &ctx)?;
    print_json(&result, ctx.pretty)?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_failure_kinds_do_not_depend_on_message_contents() {
        let typo = run_typed(["--pretty", "grabb", "--help"].map(String::from).to_vec()).unwrap_err();
        assert!(matches!(&typo.kind, FailureKind::UnknownCommand(name) if name=="grabb"));
        assert_eq!(typo.json()["didYouMean"], "grab");
        let usage = run_typed(["doctor", "--strict"].map(String::from).to_vec()).unwrap_err();
        assert!(matches!(usage.kind, FailureKind::Usage(_)));
        let failure = run_typed(["solve", "unknown command does not exist.json"].map(String::from).to_vec())
            .unwrap_err();
        assert!(
            matches!(&failure.kind, FailureKind::Execution(crate::Error::Io {source, ..}) if source.kind()==std::io::ErrorKind::NotFound)
        );
        assert_eq!(failure.json()["errorCode"], "io");
        assert!(failure.json()["didYouMean"].is_null());
    }

    #[test]
    fn failed_numeric_edits_never_write_null_coordinates() -> R<()> {
        let mut scene = Scene::default();
        apply(&mut scene, &parse(&["view", "main", "--size", "640,480"].map(String::from)))?;
        for point in ["p@main=NaN,10", "p@main=1e999,10", "p@main=10,-inf"] {
            assert!(apply(&mut scene, &parse(&["pick", point].map(String::from))).is_err());
        }
        assert!(scene.points.is_empty());
        apply(&mut scene, &parse(&["pick", "p@main=12.5,10"].map(String::from)))?;
        assert_eq!(scene.point_pixel("p", "main"), Some([12.5, 10.0]));
        Ok(())
    }
}
