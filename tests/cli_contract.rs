use sight::json::{self, Value};
use std::{fs, process::Command};

fn run(args: &[&str], code: i32) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_sight")).args(args).output().unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(
        output.status.code(),
        Some(code),
        "{args:?}: {stdout} {}",
        String::from_utf8_lossy(&output.stderr)
    );
    stdout
}

fn response(args: &[&str], code: i32) -> Value {
    json::from_str(&run(args, code)).unwrap()
}

#[test]
fn help_is_scoped_and_unknown_topics_fail() {
    let help = run(&["cad", "--help"], 0);
    assert_eq!(help, run(&["help", "cad"], 0));
    assert_eq!(help, run(&["cad", "-h"], 0));
    for flag in ["--out", "--step", "--dxf", "--section"] {
        assert!(help.contains(flag));
    }
    assert!(!help.contains("sight init"));
    assert!(help.contains("cad.step (CLI default off)"));
    assert!(run(&["prove", "--help"], 0).contains("proposals"));
    assert_eq!(
        response(&["motion", "--help", "--json"], 0)["command"]["inputSchema"]["properties"]["tracks"]
            ["type"],
        "array"
    );
    assert_eq!(response(&["grabb", "--help"], 1)["didYouMean"], "grab");
    let schema = response(&["cad", "--help", "--json"], 0);
    assert!(schema["command"]["flags"]["--step"].as_str().is_some());
    assert_eq!(response(&["cadd", "--help"], 1)["ok"], false);
    assert!(run(&["--version"], 0).starts_with("sight "));
}

#[test]
fn unavailable_and_failed_commands_emit_one_json_document() {
    let folder = std::env::temp_dir().join(format!("sight-contract-{}", std::process::id()));
    let out = folder.to_str().unwrap();
    let summary = response(&["auto", "--input", &format!("{out}/missing"), "--out", out, "--pretty"], 2);
    assert_eq!(summary["status"], "unavailable");
    assert_eq!(summary["reliability"]["status"], "blocked");
    let saved: Value = json::from_slice(&fs::read(folder.join("result.json")).unwrap()).unwrap();
    assert_eq!(saved["reason"], summary["reason"]);
    assert_eq!(saved["reliability"], summary["reliability"]);
    assert_eq!(response(&["gpu-bench", "--device", "cpu"], 1)["ok"], false);
    fs::remove_dir_all(folder).unwrap();
}

#[test]
fn strict_checks_preserve_fit_and_diagnostics() {
    let file = std::env::temp_dir().join(format!("sight-strict-{}.json", std::process::id()));
    let path = file.to_str().unwrap();
    let mut request: Value = json::from_str(include_str!("../web/prove.json")).unwrap();
    let scene = &mut request["scene"];
    // A misplaced pick of p3 in view b draws a warning.
    scene["points"]["p3"]["b"][0] = json::json!(660.106416);
    fs::write(path, scene.to_string()).unwrap();
    let review = response(&["solve", path, "--dry", "--strict"], 3);
    assert_eq!(review["reliability"]["status"], "review");
    assert!(!review["warnings"].as_array().unwrap().is_empty());
    scene["points"]["p3"].as_object_mut().unwrap().remove("b");
    fs::write(path, scene.to_string()).unwrap();
    let good = response(&["solve", path, "--dry", "--strict"], 0);
    assert_eq!(good["reliability"]["status"], "conditional");
    scene["points"]["p7"].as_object_mut().unwrap().remove("c");
    fs::write(path, scene.to_string()).unwrap();
    let diagnostic = response(&["solve", path, "--dry"], 0);
    let strict = response(&["solve", path, "--strict", "--dry"], 3);
    let explain = response(&["explain", path, "--strict"], 3);
    assert_eq!(strict["reliability"]["status"], "blocked");
    assert_eq!(diagnostic["reliability"], strict["reliability"]);
    assert_eq!(strict["reliability"], explain["reliability"]);
    assert_eq!(strict["fit"], explain["fit"]);
    assert_eq!(strict["measures"][0]["subInchReady"], false);
    fs::remove_file(file).unwrap();
}

#[test]
fn mcp_refusal_is_a_tool_error_with_structured_evidence() {
    let ctx = sight::cli::Ctx {
        priors: sight::priors::Priors::load(&[]).unwrap(),
        no_solve: false,
        pretty: false,
        full: false,
    };
    let call = json::json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"sight_prove","arguments":{"scene":{}}}});
    let reply = sight::mcp::handle_request(&call, &ctx).unwrap();
    assert_eq!(reply["result"]["isError"], true);
    assert_eq!(reply["result"]["structuredContent"]["status"], "unavailable");
}
