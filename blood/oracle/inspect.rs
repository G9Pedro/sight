use sight::cli::Ctx;
use sight::json::json;
use sight::priors::Priors;

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf29ce484222325u64, |h, &c| (h ^ c as u64).wrapping_mul(0x100000001b3))
}

fn main() {
    let show = |name: String, text: String| println!("{name} {} {}", text.len(), fnv(text.as_bytes()));
    let all = sight::inspect::schema_json(None).unwrap();
    show("schema".into(), sight::json::to_string(&all).unwrap());
    let mut help = String::new();
    for c in sight::inspect::command_catalog() {
        help += &sight::inspect::command_help(c["name"].as_str().unwrap()).unwrap();
    }
    show("help".into(), help);
    let mut guides = String::new();
    for topic in [None, Some("AUTO"), Some("render"), Some("query"), Some("metrology"), Some("mcp"), Some("nope")] {
        for md in [false, true] {
            guides += &sight::json::to_string(&sight::inspect::guide(topic, md)).unwrap();
            guides.push('\n');
        }
    }
    show("guides".into(), guides);

    let ctx = Ctx { priors: Priors::load(&[]).unwrap(), no_solve: false, pretty: false, full: false };
    let mut replies = String::new();
    let mut ask = |req: sight::json::Value| {
        if let Some(r) = sight::mcp::handle_request(&req, &ctx) {
            replies += &sight::json::to_string(&r).unwrap();
        }
        replies.push('\n');
    };
    ask(json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}));
    ask(json!({"jsonrpc":"2.0","id":"a","method":"initialize"}));
    ask(json!({"jsonrpc":"2.0","method":"notifications/initialized"}));
    ask(json!({"jsonrpc":"2.0","method":"initialized"}));
    ask(json!({"jsonrpc":"2.0","method":"ping"}));
    ask(json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}));
    ask(json!({"jsonrpc":"2.0","id":3,"method":"resources/list"}));
    for uri in ["sight://guide", "sight://schema", "sight://priors", "sight://no"] {
        ask(json!({"jsonrpc":"2.0","id":4,"method":"resources/read","params":{"uri":uri}}));
    }
    ask(json!({"jsonrpc":"2.0","id":5,"method":"prompts/list"}));
    for name in ["reconstruct-and-inspect", "scan-to-cad", "cloud-diff-audit", "no"] {
        ask(json!({"jsonrpc":"2.0","id":6,"method":"prompts/get","params":{"name":name}}));
        ask(json!({"jsonrpc":"2.0","id":6,"method":"prompts/get","params":{"name":name,"arguments":{"input":"i","out":"o","query":"q","reference":"r"}}}));
    }
    ask(json!({"jsonrpc":"2.0","id":7,"method":"nope"}));
    ask(json!({"id":8}));
    for (name, arguments) in [
        ("sight_look", json!({"target":"scene.json","mode":"doctor"})),
        ("sight_guide", json!({"markdown":"false"})),
        ("sight_guide", json!({"topic":5})),
        ("sight_priors", json!({"query":42})),
        ("sight_auto", json!({"out":"ignored","video":true})),
        ("sight_doctor", json!([])),
        ("sight_inspect", json!({})),
        ("sight_inspect", json!({"path":""})),
        ("sight_query", json!({"input":"x.ply","subquery":"stats","flags":3})),
        ("sight_query", json!({"input":"x.ply","subquery":"stats","flags":{"k":[1]}})),
        ("sight_scene", json!({"scene":"s.json","action":"dance"})),
        ("sight_scene", json!({"scene":"s.json","action":"next","top":-1})),
        ("sight_render", json!({"input":"c.ply","width":1.5})),
        ("sight_mesh", json!({"input":"c.ply"})),
        ("sight_cad", json!({"input":"c.ply"})),
        ("sight_prove", json!({"scene":42})),
        ("sight_guide", json!({"topic":"mcp"})),
        ("sight_schema", json!({"command":"nope"})),
        ("sight_priors", json!({"query":"rail"})),
        ("bogus", json!({})),
    ] {
        ask(json!({"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":name,"arguments":arguments}}));
    }
    for (i, line) in replies.lines().enumerate() {
        show(format!("reply{i}"), line.to_owned());
    }
}
