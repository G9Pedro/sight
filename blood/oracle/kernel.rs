//! Prints what `src/kernel_tests.blood` asserts.
use sight::json::{json, Value};
use sight::kernel::{dispatch, Job};

const MOTION: &str = include_str!("../web/motion.json");

fn line(name: &str, value: String) {
    println!("{name}\t{value}");
}
fn show(name: &str, command: &str, input: Value) {
    match dispatch(command, input) {
        Ok(v) => line(name, sight::json::to_string(&v).unwrap()),
        Err(e) => line(name, format!("error: {e}")),
    }
}

fn main() {
    let motion: Value = sight::json::from_str(MOTION).unwrap();
    show("motion", "motion", motion.clone());
    show("missing", "missing", json!({}));
    show("extra", "motion", {
        let mut v = motion.clone();
        v["extra"] = json!(1);
        v
    });
    show("still", "motion", {
        let mut v = motion.clone();
        v["timesS"] = json!([0, 0]);
        v
    });
    show("edge", "edge-cad", json!({"centerM":[0,0,0],"sizeM":[1,1,1],"views":[],"sigmaPx":1}));
    for (name, command, input) in [("decode.extra", "motion", json!({"extra":1})), ("decode.missing", "nope", json!({}))] {
        match Job::decode(command, input) {
            Ok(_) => line(name, "ok".into()),
            Err(e) => line(name, e.to_string()),
        }
    }
    let still = {
        let mut v = motion;
        v["timesS"] = json!([0, 0]);
        v
    };
    match Job::decode("prove", json!({"scene":{},"proposals":[{"kind":"mystery"}]})) {
        Ok(_) => line("decode.prove", "ok".into()),
        Err(e) => line("decode.prove", e.to_string()),
    }
    match Job::decode("capture", json!({"scene":{},"maxStepM":-1})).unwrap().execute() {
        Ok(_) => line("capture", "ok".into()),
        Err(e) => line("capture", e.to_string()),
    }
    match Job::decode("motion", still).unwrap().execute() {
        Ok(_) => line("rejected", "ok".into()),
        Err(e) => line("rejected", e.to_string()),
    }
}
