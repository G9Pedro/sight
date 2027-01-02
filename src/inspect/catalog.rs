use super::{json, Value};
pub fn command_catalog() -> Vec<Value> {
    let mut commands = vec![
        json!({
            "name": "auto",
            "category": "3d-reconstruction",
            "summary": "Automatic end-to-end 3D reconstruction from overlapping images or videos",
            "usage": "sight auto (--input <dir> | --video <file|dir>...) --out <dir> [--focal-prior <px>:<sigma>] [--frame-lenses] [--sparse-only] [--quality draft|standard|high|ultra] [--roi <file>] [--mesh] [--cad] [--tiles] [--render] [--report] [--progress]",
            "flags": {
                "--input": "Directory with frames/ (and optional intrinsics.json, masks/, inputs.json)",
                "--video": "Repeatable local MP4/MOV file or directory",
                "--out": "Output directory (required)",
                "--requests": "Measurement requests JSON",
                "--footprints": "Footprint data file",
                "--intrinsics": "Camera calibration file",
                "--focal-prior": "Independent focal length in pixels of the decoded frames and its relative sigma, such as 5100:3%",
                "--masks": "Directory of per-frame masks",
                "--start": "First video timestamp",
                "--end": "Last video timestamp",
                "--splat": "Also train a Gaussian splat model",
                "--control": "Control file (points, planes, scale bars, plumb lines with sigma and group) to register the solve to",
                "--frame-lenses": "Validate per-frame focal length and principal point on held-out observations",
                "--sparse-only": "Solve cameras and sparse tracks only, without dense reconstruction or measurement",
                "--quality": "draft | standard (default) | high | ultra",
                "--roi": "Region of interest JSON that confines dense reconstruction (default: roi.json in the input)",
                "--max-frames": "Keyframe budget for video ingest (default 72)",
                "--ffmpeg": "Decode VP9/AV1 video (MP4, WebM, MKV) through an external FFmpeg process",
                "--video-height": "Max video decode height in pixels (default 1080)",
                "--mesh": "Also reconstruct surface mesh (mesh.glb)",
                "--cad": "Also run scan-to-CAD (cad.json, cad.step, cad.dxf)",
                "--tiles": "Also build streaming octree tileset (tiles/tileset.json)",
                "--render": "Also render zero-GPU 4-panel engineering contact sheet (render-sheet.png) and diagnostic strip (render-modes.png)",
                "--report": "Also build standalone interactive 3D HTML engineering showcase (report.html)",
                "--progress": "Emit NDJSON stage progress events to stderr while keeping stdout clean JSON"
            },
            "examples": [
                "sight auto --input capture --out run --quality high --mesh --cad --tiles --render --report",
                "sight auto --video drone.mp4 --out site --mesh --cad --report --progress"
            ]
        }),
        json!({
            "name": "render",
            "category": "visual-inspection",
            "summary": "Pure-Rust zero-GPU 3D software renderer for point clouds, camera frustums, and CAD wireframes",
            "usage": "sight render <cloud.ply | auto-dir> [--out <png|dir>] [--views sheet|modes|hero|top|front|side|turntable] [--color shaded|rgb|height|normal|cad] [--width N] [--height N] [--az DEG] [--el DEG] [--zoom F] [--splat N] [--frames N] [--no-cameras] [--no-cad] [--no-grid]",
            "flags": {
                "--out": "Output PNG file (or directory for --views turntable)",
                "--views": "sheet (default 4-panel engineering sheet) | modes (4-mode diagnostic strip) | hero | top | front | side | turntable",
                "--color": "shaded (default) | rgb | height | normal | cad",
                "--az": "Camera azimuth in degrees (default 38)",
                "--el": "Camera elevation in degrees (default 26)",
                "--zoom": "Zoom factor (default 1.0)",
                "--splat": "Point splat radius in pixels (0..6, auto by default)",
                "--frames": "Orbit frame count for --views turntable (default 8)"
            },
            "examples": [
                "sight render run --views sheet --out run/sheet.png",
                "sight render run --views modes --out run/modes.png",
                "sight render run --views turntable --frames 8 --out run/turntable"
            ]
        }),
        json!({
            "name": "query",
            "category": "spatial-intelligence",
            "summary": "Deterministic 3D spatial query, metrology, cross-section, cloud diff, and metric calibration engine",
            "usage": "sight query <cloud.ply | auto-dir> <stats|measure|nearest|slice|crop|diff|calibrate> [args...]",
            "subqueries": {
                "stats": "AABB, PCA OBB, upright dimensions, elevation percentiles, and surface point spacing",
                "measure <A> <B>": "3D distance, horizontal plan distance, rise, angle, and CAD surface clearance between X,Y,Z coordinates or CAD primitive IDs",
                "nearest <X,Y,Z> [--k N]": "k-nearest surface points with distances, normals, and RGB",
                "slice <x=V|y=V|z=V|up=H|n=nx,ny,nz,d> [--thickness M] [--svg out.svg]": "Cross-section area, perimeter, convex hull, and optional vector SVG blueprint",
                "crop [--min X,Y,Z] [--max X,Y,Z] [--above Z] [--below Z] [--out sub.ply]": "3D region filter and optional binary PLY export",
                "diff <reference.ply> [--thresholds 0.005,0.01,0.025] [--out-heatmap diff.ply]": "Cloud-to-cloud accuracy, completeness, Chamfer, F1, and deviation heatmap PLY",
                "calibrate (--scale F | --from A --to B --length M|OBJ.DIM) [--out dir]": "Rescale an arbitrary_scale reconstruction into a metric local frame"
            },
            "examples": [
                "sight query run stats",
                "sight query run measure plane-1 cylinder-1",
                "sight query run slice up=1.0 --svg run/floorplan.svg",
                "sight query run/dense.ply diff truth.ply --out-heatmap run/diff.ply"
            ]
        }),
        json!({
            "name": "report",
            "category": "showcase",
            "summary": "Generate a standalone zero-CDN interactive 3D WebGL2 HTML engineering showcase from any reconstruction or PLY cloud",
            "usage": "sight report <cloud.ply | auto-dir> [--out report.html] [--max-points N] [--title TEXT]",
            "flags": {
                "--out": "Output HTML file path (default <dir>/report.html)",
                "--max-points": "Maximum embedded 3D points (default 90000)",
                "--title": "Custom showcase title"
            },
            "examples": [
                "sight report run --out run/report.html --title \"Site Survey\""
            ]
        }),
        json!({
            "name": "splat",
            "category": "gpu-neural-rendering",
            "summary": "Pure-Rust + GPU 3D Gaussian Splatting optimizer, novel-view renderer, and standard 3DGS PLY exporter",
            "usage": "sight splat <cloud.ply | auto-dir> [--frames <capture-dir>] [--out <dir>] [--steps N] [--max-gaussians N] [--width N] [--lr F]",
            "flags": {
                "--frames": "Original capture directory for photometric GPU Adam optimization",
                "--out": "Output directory (writes splats.ply, splat-hero.png, and splat-eval.png)",
                "--steps": "GPU Adam optimization steps (default 60)",
                "--max-gaussians": "Max 3D Gaussians initialized from cloud (default 65000)",
                "--width": "Training render width in pixels (default 480)"
            },
            "examples": ["sight splat run --frames capture --out run/splat --steps 80"]
        }),
        json!({
            "name": "map",
            "category": "mapping-and-drafting",
            "summary": "Floor plan & GeoJSON map integration, scan-to-map Sim(2) georeferencing, and multi-sheet architectural blueprint drafting (SVG, DXF, GeoJSON)",
            "usage": "sight map <draw|align|inspect> <scan-dir | plan.json | map.geojson> [--footprints <map.geojson>] [--out <dir>] [--crs EPSG:4326|local] [--origin LON,LAT[,H]] [--origin-height M]",
            "flags": {
                "--crs": "GeoJSON coordinates: EPSG:4326 (default) or local metres",
                "--origin": "LON,LAT[,H] of the local east-north-up frame",
                "--origin-height": "Ellipsoidal height of the frame origin in metres"
            },
            "examples": [
                "sight map draw run --out run/blueprints",
                "sight map align run --footprints campus.geojson --out run/georef"
            ]
        }),
        json!({
            "name": "model",
            "category": "universal-3d-export",
            "summary": "Turn any GeoJSON map, Floor Plan JSON (with wall openings), or 3D scan into a watertight 3D model and export to GLB, OBJ+MTL, STL, USDA, DXF, GeoJSON, and SVG blueprints",
            "usage": "sight model <plan.json | map.geojson | scan-dir> --out <dir> [--formats glb,obj,stl,usda,dxf,geojson] [--crs EPSG:4326|local] [--origin LON,LAT[,H]] [--origin-height M]",
            "flags": {
                "--crs": "GeoJSON coordinates: EPSG:4326 (default) or local metres",
                "--origin": "LON,LAT[,H] of the local east-north-up frame",
                "--origin-height": "Ellipsoidal height of the frame origin in metres"
            },
            "examples": [
                "sight model floorplan.json --out model-out",
                "sight model campus.geojson --out campus-3d --formats glb,usda,obj,stl"
            ]
        }),
        json!({
            "name": "gpu-bench",
            "category": "verification",
            "summary": "Benchmark native zero-dependency GPU compute kernels against CPU on this machine",
            "usage": "sight gpu-bench [--n N]",
            "examples": ["sight gpu-bench --n 4096 --pretty"]
        }),
        json!({
            "name": "grab",
            "category": "3d-reconstruction",
            "summary": "Select local video keyframes near timestamps, in a time window, or by overlap and parallax per shot",
            "usage": "sight grab <video> --out <dir> [--at TS1,TS2,...] [--start TS --end TS --every S] [--res native|4k|1080] [--ffmpeg] | sight grab <video|dir> --select parallax --out <dir> [--offset S] [--start TS --end TS] [--every S] [--parallax DEG] [--overlap F] [--min-frames N] [--max-frames N] [--focal PX] [--at TS,...] [--review TS,...] [--target [ID=]TS,X,Y,W,H;...] [--mask X,Y,W,H;...] [--spec FILE] [--res RES] [--prefix NAME]",
            "examples": ["sight grab clip.mp4 --at 12:34,15:02,18:45 --res native --out frames", "sight grab clip.mp4 --select parallax --out shots"]
        }),
        json!({
            "name": "inspect",
            "category": "agent-ergonomics",
            "summary": "Universal spatial artifact inspector for auto runs, PLY clouds, meshes, CAD JSON, tilesets, scenes, images, or capture folders",
            "usage": "sight inspect <path>",
            "examples": ["sight inspect run", "sight inspect dense.ply", "sight inspect scene.json"]
        }),
        json!({
            "name": "mcp",
            "category": "agent-ergonomics",
            "summary": "Start the built-in zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio",
            "usage": "sight mcp",
            "examples": ["sight mcp"]
        }),
        json!({
            "name": "doctor",
            "category": "agent-ergonomics",
            "summary": "Check binary version, CPU threads, priors, and native capabilities",
            "usage": "sight doctor",
            "examples": ["sight doctor --pretty"]
        }),
        json!({
            "name": "schema",
            "category": "agent-ergonomics",
            "summary": "Emit machine-readable JSON schemas for all CLI commands or one specific command",
            "usage": "sight schema [command]",
            "examples": ["sight schema", "sight schema query --pretty"]
        }),
        json!({
            "name": "guide",
            "category": "agent-ergonomics",
            "summary": "Concise agent workflow playbooks (overview, auto, metrology, cad, query, render, report, mcp, video)",
            "usage": "sight guide [topic] [--md]",
            "examples": ["sight guide", "sight guide metrology --md"]
        }),
        crate::command_spec::cad_cli(),
        json!({
            "name": "mesh",
            "category": "3d-reconstruction",
            "summary": "Reconstruct a coloured triangle mesh (GLB, PLY, STL, or OBJ) from an oriented point cloud",
            "usage": "sight mesh <cloud.ply> --out <mesh.glb|.ply|.stl|.obj> [--voxel SIZE | --depth N] [--target-tris N] [--density N] [--trim N] [--levels N] [--min-component N]",
            "examples": ["sight mesh run/dense.ply --out run/mesh.glb --target-tris 250000"]
        }),
        json!({
            "name": "tile",
            "category": "3d-reconstruction",
            "summary": "Build an additive streaming level-of-detail octree tile set for browser viewing",
            "usage": "sight tile --input <cloud.ply> --out <dir> [--normals] [--node-points N] [--memory-mb N]",
            "examples": ["sight tile --input run/dense.ply --out run/tiles --normals"]
        }),
        json!({
            "name": "bench",
            "category": "verification",
            "summary": "Score and compare sight binaries on synthetic ground-truth, ETH3D laser-scan, and real sequences",
            "usage": "sight bench --bin [label=]<binary> [--scenes tower,yard,model,mug,drum] [--eth3d <dir>] [--real <dir>]",
            "examples": ["sight bench --bin new=target/release/sight --scenes tower,drum --width 960 --repeats 1"]
        }),
        json!({
            "name": "init",
            "category": "photo-metrology",
            "summary": "Create a new metrology scene JSON file",
            "usage": "sight init <scene.json> [--snap off|corner]",
            "examples": ["sight init scene.json"]
        }),
        json!({
            "name": "batch",
            "category": "photo-metrology",
            "summary": "Apply multiple scene commands from a file or stdin in one atomic joint solve",
            "usage": "sight batch <scene.json> <file | ->",
            "examples": ["sight batch scene.json commands.txt"]
        }),
        json!({
            "name": "solve",
            "category": "photo-metrology",
            "summary": "Jointly solve cameras, 3D points, and uncertainty-propagated measurements",
            "usage": "sight solve <scene.json> [--full] [--dry] [--model <model.json|none>]",
            "examples": ["sight solve scene.json --full --pretty"]
        }),
        json!({
            "name": "explain",
            "category": "photo-metrology",
            "summary": "Break down each measurement's 1-sigma uncertainty share by share",
            "usage": "sight explain <scene.json> [measure]",
            "examples": ["sight explain scene.json"]
        }),
        json!({
            "name": "next",
            "category": "photo-metrology",
            "summary": "Rank the highest-leverage next actions by predicted error reduction",
            "usage": "sight next <scene.json> [measure] [--top N]",
            "examples": ["sight next scene.json --top 5"]
        }),
        json!({
            "name": "look",
            "category": "photo-metrology",
            "summary": "Inspect a frame with pixel grid, zoom contact plates, or vector SVG blueprints",
            "usage": "sight look <scene|frame> [view] [X,Y|pt...] [--r PX] [--plate] [--svg [path]] [--out path]",
            "examples": ["sight look frame.png", "sight look scene.json a --svg blueprint.svg"]
        }),
        json!({
            "name": "edge-pair",
            "category": "photo-metrology",
            "summary": "Fit parallel sub-0.05px edges and estimate separation in pixels",
            "usage": "sight edge-pair <scene|frame> [view] <A> <B> [--along PX] [--r PX] [--polarity auto|same|opposite] [--apply]",
            "examples": ["sight edge-pair frame.png 60,100 84,100 --along 120 --polarity opposite"]
        }),
        json!({
            "name": "priors",
            "category": "photo-metrology",
            "summary": "Search built-in library of objects with published physical dimensions",
            "usage": "sight priors [query]",
            "examples": ["sight priors container", "sight priors rail"]
        }),
    ];
    for tool in crate::command_spec::kernel_tools() {
        let Some(name) = tool["name"].as_str().and_then(|n| n.strip_prefix("sight_")) else {
            continue;
        };
        let cmd = name.replace('_', "-");
        commands.push(json!({
            "name":cmd, "category":"metrology", "summary":tool["description"],
            "usage":format!("sight {cmd} <request.json|-> [--pretty]"),
            "inputSchema":tool["inputSchema"],
            "examples":[format!("sight {cmd} request.json --pretty")]
        }));
    }
    commands.extend(crate::command_spec::positional());
    for command in &mut commands {
        if matches!(command["name"].as_str(), Some("solve" | "explain" | "auto")) {
            command["flags"]["--strict"] =
                json!("Exit 3 when reliability needs review or is blocked. JSON is still emitted.");
        }
    }
    commands
}
