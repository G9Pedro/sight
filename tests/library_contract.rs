//! Public contracts shared by Rust library consumers and agents.
use sight::auto_types::CameraPose;
use sight::geom::{Pixel, WorldPoint};
use sight::json::{json, Value};
use sight::{cli, mcp, priors::Priors, Error};
use std::error::Error as _;

#[test]
fn missing_file_and_invalid_json_retain_distinct_causes() {
    let path = std::env::temp_dir().join(format!("sight-invalid-scene-{}.json", std::process::id()));
    let name = path.to_str().unwrap();
    std::fs::write(&path, b"{").unwrap();
    let malformed = cli::load(name).err().unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(matches!(&malformed, Error::Json {path:Some(p),..} if p == &path));
    assert!(malformed.source().unwrap().is::<sight::json::Error>());
    let absent = cli::load(name).err().unwrap();
    assert!(
        matches!(&absent, Error::Io {path:Some(p),source} if p == &path && source.kind() == std::io::ErrorKind::NotFound)
    );
    assert_eq!(absent.context("capture").response()["errorCode"], "io");
}

#[test]
fn mcp_returns_the_same_typed_failure_in_text_and_structured_content() {
    let ctx = cli::Ctx { priors: Priors::load(&[]).unwrap(), no_solve: false, pretty: false, full: false };
    let request = json!({"id":7,"jsonrpc":"2.0","method":"tools/call","params":{
        "name":"sight_prove","arguments":{"scene":42}
    }});
    let message = mcp::handle_request(&request, &ctx).unwrap();
    let result = &message["result"];
    assert_eq!(result["isError"], true);
    let parsed: Value = sight::json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(parsed, result["structuredContent"]);
    assert_eq!(parsed["errorCode"], "json");
}

#[test]
fn frame_typed_projection_preserves_focal_aspect_and_refuses_invalid_points() {
    let pose = CameraPose {
        focal: 400.,
        focal_y: 420.,
        cx: 320.,
        cy: 240.,
        r_w2c: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
        t_w2c: [0., 0., 1.],
        ..Default::default()
    };
    assert_eq!(pose.project_visible(WorldPoint([1., -1., 3.])), Some(Pixel([420., 135.])));
    for xyz in [[0., 0., -1.], [0., 0., -2.], [f64::NAN, 0., 1.], [0., 0., f64::INFINITY], [1e200, 1e200, 1.]]
    {
        assert_eq!(pose.project_visible(WorldPoint(xyz)), None);
        assert_eq!(pose.project(&xyz), None);
    }
}

#[test]
fn scene_writes_preserve_wrappers_and_refuse_unreadable_or_imported_data() {
    let path = std::env::temp_dir().join(format!("sight-scene-wrapper-{}.json", std::process::id()));
    let name = path.to_str().unwrap();
    for key in ["scene", "bundle", "points"] {
        let mut document = json!({"owner":"preserve this"});
        document[key] = json!({"views":{}});
        std::fs::write(&path, document.to_string()).unwrap();
        let mut scene = cli::load(name).unwrap();
        scene.note = Some("revised".to_owned());
        cli::save(name, &scene).unwrap();
        let result: Value = sight::json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(result["owner"], "preserve this");
        assert_eq!(result[key]["note"], "revised");
    }
    for data in ["{", r#"{"scene":{"points":[]}}"#, r#"{"points":[]}"#] {
        std::fs::write(&path, data).unwrap();
        assert!(cli::save(name, &Default::default()).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), data);
    }
    std::fs::remove_file(path).unwrap();
}
