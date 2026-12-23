// Proof requests and the release's answer to each, one `name\tinput\tanswer` line per case.
use sight::json::{json, Value};

fn fixture() -> Value {
    sight::json::from_str(include_str!("../web/prove.json")).unwrap()
}

fn show(name: &str, input: Value) {
    let answer = match sight::proof::run(input.clone()) {
        Ok(v) => v.to_string(),
        Err(e) => format!("error: {e}"),
    };
    println!("{name}\t{input}\t{answer}");
}

fn main() {
    let mut req = fixture();
    show("base", req.clone());
    req["proposals"][1]["points"] = json!(["p0", "p1", "p2"]);
    req["proposals"][2]["xy"] = json!([88., 72.]);
    req["limits"][0]["toleranceM"] = json!(0.1);
    show("moved", req.clone());
    req["limits"][0]["nominalM"] = json!(4.);
    req["proposals"][1]["points"] = json!(["p0", "p1", "p3"]);
    show("outside", req);
    let mut req = fixture();
    req["proposals"] = json!([]);
    req["matches"] = json!([{"source":"embedding","view":"b","sigmaPx":0.5,
        "anchors":{"p7":[1,0],"p0":[0,1]},
        "candidates":[{"xy":[55,90],"descriptor":[1,0]},{"xy":[112,12],"descriptor":[0,1]}]}]);
    show("matched", req.clone());
    req["matches"][0]["candidates"][1]["descriptor"] = json!([1, 0]);
    show("ambiguous", req.clone());
    req["matches"][0]["anchors"] = json!({"zz":[1,0],"p0":[0,1]});
    show("unknownAnchor", req.clone());
    req["matches"][0]["anchors"] = json!({"p7":[1,0],"p0":[0,0]});
    show("flatDescriptor", req.clone());
    req["matches"][0]["sigmaPx"] = json!(0);
    show("badPair", req);
    let mut r = fixture();
    r["scene"]["rects"] = json!([]);
    show("unanchored", r);
    let mut r = fixture();
    r["scene"]["views"]["a"]["k1"] = Value::Null;
    show("noK1", r);
    let mut r = fixture();
    r["proposals"][2]["view"] = json!("a");
    show("takenPixel", r);
    for (name, bias) in [("biased", 0.01), ("badBias", 1.0)] {
        let mut r = fixture();
        r["scaleBiasBound"] = json!(bias);
        show(name, r);
    }
    let edits: [(&str, fn(&mut Value)); 9] = [
        ("samePoint", |r| r["proposals"][0]["b"] = r["proposals"][0]["a"].clone()),
        ("unknownLandmark", |r| r["proposals"][0]["a"] = json!("nope")),
        ("flatAngle", |r| r["proposals"][1]["points"] = json!(["p0", "p1", "p0"])),
        ("duplicateId", |r| r["proposals"][1]["id"] = r["proposals"][0]["id"].clone()),
        ("unknownLimit", |r| r["limits"][0]["measure"] = json!("nope")),
        ("duplicateLimit", |r| {
            let l = r["limits"][0].clone();
            r["limits"].as_array_mut().unwrap().push(l)
        }),
        ("duplicateMeasure", |r| {
            let m = r["scene"]["measures"][0].clone();
            r["scene"]["measures"].as_array_mut().unwrap().push(m)
        }),
        ("oneView", |r| {
            r["scene"]["views"].as_object_mut().unwrap().remove("b");
            r["scene"]["views"].as_object_mut().unwrap().remove("c");
        }),
        ("mystery", |r| r["proposals"][0]["kind"] = json!("mystery")),
    ];
    for (name, edit) in edits {
        let mut r = fixture();
        edit(&mut r);
        show(name, r);
    }
}
