use super::*;

#[test]
fn unicode_and_order_survive_both_writers() {
    let v:Value = from_str(r#"{"z":"\ud83d\ude80\u00e9","a":[true,null,{"~/":"\b\f\n\r\t\u0000\\\""}],"z":"\ud83d\ude80\u00e9"}"#).unwrap();
    assert_eq!(v["z"].as_str(), Some("\u{1f680}\u{e9}"));
    assert_eq!(v.pointer("/a/2/~0~1").unwrap(), "\x08\x0c\n\r\t\0\\\"");
    assert_eq!(v.as_object().unwrap().keys().collect::<Vec<_>>(), ["z", "a"]);
    for text in [to_string(&v).unwrap(), to_string_pretty(&v).unwrap()] {
        assert_eq!(from_slice::<Value>(text.as_bytes()).unwrap(), v);
    }
    assert_eq!(
        to_string_pretty(&json!({"z":[1,null],"a":{}})).unwrap(),
        "{\n  \"z\": [\n    1,\n    null\n  ],\n  \"a\": {}\n}"
    );
}
#[test]
fn invalid_input_is_rejected_with_bounded_errors() {
    for s in [
        "",
        "[",
        "{",
        "[1,]",
        "{\"x\":1,}",
        "01",
        "+1",
        "-.1",
        "1.",
        "1e-",
        "1e400",
        "null false",
        "\"\n\"",
        "\"\0\"",
        "\"\\",
        "\"abc",
        r#""\x20""#,
        r#""\uD800""#,
        r#""\ud800\u0041""#,
        r#""\udc00""#,
        r#""\u123""#,
    ] {
        assert!(from_str::<Value>(s).is_err(), "{s:?}");
    }
    assert!(from_slice::<Value>(&[0xff]).is_err());
    let deep = "[".repeat(2048) + &"]".repeat(2048);
    assert!(from_str::<Value>(&deep).unwrap_err().to_string().len() < 100);
    let mut v = Value::Null;
    for _ in 0..130 {
        v = Value::Array(vec![v]);
    }
    assert!(to_string(&v).is_err());
}
#[test]
fn exact_numbers_and_typed_bounds() {
    for x in [f64::MAX, f64::MIN_POSITIVE, f64::from_bits(1), -0.0, 1.0, -1e-7, 12345.678901234567] {
        assert_eq!(from_str::<f64>(&to_string(&x).unwrap()).unwrap().to_bits(), x.to_bits());
    }
    assert_eq!(from_str::<u64>("18446744073709551615").unwrap(), u64::MAX);
    assert_eq!(from_str::<i64>("-9223372036854775808").unwrap(), i64::MIN);
    for s in ["-1", "256", "1.0", "null", "1e4"] {
        assert!(from_str::<u8>(s).is_err())
    }
    assert_eq!(json!([f64::NAN, f64::INFINITY]), json!([null, null]));
    assert!(from_str::<[f64; 2]>("[1]").is_err());
}
#[test]
fn indexed_map_keeps_its_order_when_updated() {
    let mut m: IndexMap<_, _> = (0..80).map(|i| (i.to_string(), i)).collect();
    assert_eq!(m.insert("4".into(), 42), Some(4));
    assert_eq!(m.shift_remove("2"), Some(2));
    assert_eq!(m.get_index_of("4"), Some(3));
    m.retain(|_, n| *n % 2 == 0);
    for (i, k) in m.keys().enumerate() {
        assert_eq!(m.get_index_of(k), Some(i))
    }
    assert_eq!(m["4"], 42);
}
#[test]
fn scene_alias_defaults_and_untagged_forms() {
    use crate::scene::Scene;
    let sc: Scene = from_value(json!({
        "views":{"b":{"fovDeg":45.0},"a":{}},
        "level":{"l":["p","q"],"h":{"points":["q"],"zSigma":0.2}},
        "vertical":[["p","q"],{"points":["q","r"],"sigma":0.5}],
        "cylinders":{"c":{"limbs":{},"axis_point":"p"}}
    }))
    .unwrap();
    let v = to_value(&sc).unwrap();
    assert_eq!(v["cylinders"]["c"], json!({"limbs":{},"axisPoint":"p"}));
    assert_eq!(v["level"]["h"], json!({"points":["q"],"zSigma":0.2}));
    assert_eq!(v["vertical"][0], json!(["p", "q"]));
    assert_eq!(v["points"], json!({}));
    assert!(v.get("bars").is_none());
    assert_eq!(v["views"].as_object().unwrap().first().unwrap().0, "b");
    assert_eq!(from_value::<Scene>(v.clone()).unwrap().encode(), v);
    assert!(from_value::<Scene>(json!({"cylinders":{"x":{"limbs":{},"axisPoint":"a","axis_point":"b"}}}))
        .is_err());
}
#[test]
fn strict_records_reject_skipped_and_unknown_keys() {
    struct Input {
        camera_id: usize,
        private: Option<usize>,
        gain: f64,
    }
    crate::json::record!(strict Input {
        camera_id: "cameraId" field always,
        gain: "gain" optional always,
        @skip private,
    });
    let input: Input = from_value(json!({"cameraId":5})).unwrap();
    assert_eq!((input.camera_id, input.private, input.gain), (5, None, 0.));
    for key in ["private", "", "camera_id", &"x".repeat(10000)] {
        let mut v = json!({"cameraId":1});
        v[key] = json!(1);
        let error = from_value::<Input>(v).err().unwrap().to_string();
        assert!(error.contains("unknown field") && error.len() < 120);
    }
    assert!(from_value::<Input>(json!({"cameraId":1,"gain":null})).is_err());
    assert!(from_value::<Input>(json!({})).is_err());
}
