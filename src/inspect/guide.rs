use crate::json::{json, Value};
pub fn guide(topic: Option<&str>, markdown: bool) -> Value {
    let topics: &[(&str, &str, &[&str])] = &[
        (
            "overview",
            "End-to-end spatial intelligence workflow for AI agents",
            &[
                "1. Preflight once: `sight doctor` (verifies binary, threads, video capabilities, priors).",
                "2. Orient on any file or folder: `sight inspect <path>` returns exact structure + ready-to-run nextCommands.",
                "3. Reconstruct in one shot: `sight auto --input <dir> --out <run> --quality high --mesh --cad --tiles --render --report --progress`.",
                "4. Visually verify headless: `sight render <run> --views sheet` and `--views modes` produce pure-Rust PNGs you can view directly.",
                "5. Interrogate geometry deterministically: `sight query <run> stats|measure|nearest|slice|crop|diff|calibrate`.",
                "6. Share an interactive 3D dossier: `sight report <run> --out <run>/report.html` (zero-CDN offline WebGL2).",
                "7. Connect via native MCP: configure `{ \"command\": \"sight\", \"args\": [\"mcp\"] }` for typed tool calls.",
            ],
        ),
        (
            "auto",
            "Automatic multi-view / video 3D reconstruction",
            &[
                "Place overlapping PNG/JPEG frames in `<dir>/frames/` (optional `intrinsics.json`, `masks/`, `inputs.json`).",
                "Or pass `--video clip.mp4` (repeatable, accepts local folders).",
                "Quality presets: `draft` (fast preview), `standard` (default), `high` (960px, 48 views), `ultra` (1280px, 72 views).",
                "Add `--mesh --cad --tiles --render --report` to build the complete 3D deliverable bundle in one pass.",
                "Pass `--progress` to stream NDJSON stage events to stderr without affecting stdout JSON.",
            ],
        ),
        (
            "render",
            "Zero-GPU 3D visual verification for headless agents",
            &[
                "`sight render <run> --views sheet` outputs a 4-panel engineering contact sheet (Perspective + Top/Front/Side ortho with scale bars, camera frustums, CAD wireframes, and dimension callouts).",
                "`sight render <run> --views modes` outputs a 4-panel diagnostic suite: Shaded RGB, Elevation Heatmap, Surface Normals, and CAD+Cameras.",
                "`sight render <run> --views turntable --frames 8 --out <dir>` renders an 8-view orbit + tiled contact sheet.",
            ],
        ),
        (
            "query",
            "Spatial metrology queries & cloud diffing",
            &[
                "`sight query <run> stats` returns AABB, PCA OBB, upright width/depth/height, elevation percentiles, and point spacing.",
                "`sight query <run> measure <primA|X,Y,Z> <primB|X,Y,Z>` measures 3D distance, plan distance, rise, angle, and CAD surface clearance.",
                "`sight query <run> slice up=1.0 --svg plan.svg` cuts a horizontal cross-section and writes a vector SVG floorplan.",
                "`sight query <run>/dense.ply diff <truth.ply> --out-heatmap diff.ply` computes accuracy, completeness, Chamfer, F1, and a color-coded error cloud.",
                "`sight query <run> calibrate --from A --to B --length <meters|OBJECT.DIM>` promotes an `arbitrary_scale` scan to a metric `local` frame.",
            ],
        ),
        (
            "metrology",
            "Joint photo metrology with conditional 1-sigma error estimates",
            &[
                "Start a scene: `sight init s.json` then add frames with `sight view s.json a --frame a.png`.",
                "Inspect pixels with `sight look s.json a`, pick corners with `sight pick` or subpixel edges with `sight edge-pair --apply`.",
                "Set scale with `sight bar`, `sight rect`, `sight circle --diameter`, or `sight priors <query>`.",
                "Add targets with `sight measure`, then follow `sight next s.json` and `sight explain s.json` to assess errorM. Confirm scale and calibration with independent controls.",
                "Use `sight batch s.json -` to apply many constraints in a single solve.",
            ],
        ),
        (
            "mcp",
            "Native Model Context Protocol server",
            &[
                "Run `sight mcp` over stdio (supports both newline-delimited JSON-RPC 2.0 and Content-Length framed stdio).",
                "Use tools/list to discover the full catalog, including sight_prove, sight_capture, sight_motion and sight_edge_cad.",
                "Also exposes MCP Resources (`sight://guide`, `sight://schema`, `sight://priors`) and workflow Prompts.",
            ],
        ),
    ];

    let key = topic.unwrap_or("overview").to_lowercase();
    let chosen = topics.iter().find(|t| t.0 == key).unwrap_or(&topics[0]);
    if markdown {
        let mut md = format!("# sight guide: {} — {}\n\n", chosen.0, chosen.1);
        for line in chosen.2 {
            md.push_str(&format!("- {line}\n"));
        }
        md.push_str("\nAvailable topics: ");
        md.push_str(&topics.iter().map(|t| t.0).collect::<Vec<_>>().join(", "));
        return json!({ "ok": true, "topic": chosen.0, "markdown": md });
    }
    json!({
        "ok": true,
        "topic": chosen.0,
        "title": chosen.1,
        "steps": chosen.2,
        "availableTopics": topics.iter().map(|t| t.0).collect::<Vec<_>>(),
    })
}
