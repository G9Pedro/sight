// Guide requests and the release's answer to each, one `name\tinput\tanswer` line per case.
use sight::json::{json, Value};

fn fixture() -> Value {
    sight::json::from_str(include_str!("../web/capture.json")).unwrap()
}

fn show(name: &str, input: Value) {
    let answer = match sight::guide::run(input.clone()) {
        Ok(v) => v.to_string(),
        Err(e) => format!("error: {e}"),
    };
    println!("{name}\t{input}\t{answer}");
}

fn main() {
    show("base", fixture());
    show("defaults", json!({"scene":fixture()["scene"]}));
    let edits: [(&str, fn(&mut Value)); 20] = [
        ("fromA", |r| r["from"] = json!("a")),
        ("tiny", |r| r["maxStepM"] = json!(0.05)),
        ("far", |r| r["maxStepM"] = json!(4)),
        ("sized", |r| r["sizes"] = json!({"a":[1280,960]})),
        ("noRequired", |r| r["required"] = json!([])),
        ("allRequired", |r| r["required"] = json!(["p0","p1","p2","p3","p4","p5","p6","p7"])),
        ("edge", |r| r["measure"] = { r["scene"]["measures"].as_array_mut().unwrap().push(json!({"name":"edge","kind":"distance","a":"p1","b":"p5"})); json!("edge") }),
        ("zeroStep", |r| r["maxStepM"] = json!(0)),
        ("hugeStep", |r| r["maxStepM"] = json!(1e6)),
        ("zeroClick", |r| r["scene"]["clickPx"] = json!(0)),
        ("unknownMeasure", |r| r["measure"] = json!("nope")),
        ("noMeasures", |r| r["scene"]["measures"] = json!([])),
        ("ambiguous", |r| { let m = r["scene"]["measures"][0].clone(); r["scene"]["measures"].as_array_mut().unwrap().push(m) }),
        ("unknownView", |r| r["from"] = json!("z")),
        ("noSize", |r| { r["scene"]["views"]["a"].as_object_mut().unwrap().remove("size"); }),
        ("conflictingSize", |r| r["sizes"] = json!({"a":[640,480]})),
        ("unknownRequired", |r| r["required"] = json!(["p0","nope"])),
        ("angle", |r| r["scene"]["measures"] = json!([{"name":"diagonal","kind":"angle","points":["p0","p1","p5"]}])),
        ("unanchored", |r| r["scene"]["rects"] = json!([])),
        ("unknownKey", |r| r["nope"] = json!(1)),
    ];
    for (name, edit) in edits {
        let mut r = fixture();
        edit(&mut r);
        show(name, r);
    }
}
