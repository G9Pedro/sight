use crate::json::{json, Value};
pub(super) fn tools_spec() -> Vec<Value> {
    let mut tools = crate::command_spec::kernel_tools();
    tools.extend([
        json!({
            "name": "sight_doctor",
            "description": "Check sight binary version, CPU cores, built-in physical priors, and native capabilities.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        }),
        json!({
            "name": "sight_guide",
            "description": "Get a concise agent workflow playbook for a topic (overview, auto, render, query, metrology, mcp).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "topic": { "type": "string", "description": "Playbook topic (default: overview)" },
                    "markdown": { "type": "boolean", "description": "Return formatted Markdown instead of JSON steps" }
                }
            }
        }),
        json!({
            "name": "sight_schema",
            "description": "Get machine-readable CLI schemas for all sight commands or one specific command.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "Optional subcommand name (e.g. auto, query, render, cad)" }
                }
            }
        }),
        json!({
            "name": "sight_inspect",
            "description": "Inspect ANY spatial artifact (auto run directory, PLY cloud, GLB/STL/OBJ mesh, cad.json, tileset.json, scene.json, image, or capture directory) and get structured metadata plus recommended next commands.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Absolute or workspace path to inspect" }
                },
                "required": ["path"]
            }
        }),
        json!({
            "name": "sight_priors",
            "description": "Search built-in library of real-world objects with published physical dimensions (containers, vehicles, rail gauges, sports courts, doorways, etc.) for metric scale calibration.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Optional search keyword" }
                }
            }
        }),
        json!({
            "name": "sight_auto",
            "description": "Run automatic 3D photogrammetry reconstruction from overlapping photos or video(s), optionally building surface mesh (GLB), parametric CAD (JSON/STEP/DXF), streaming LOD tiles, zero-GPU visual renders, and a standalone interactive 3D HTML report.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Directory containing frames/ (and optional intrinsics.json, masks/, inputs.json)" },
                    "video": { "type": "array", "items": { "type": "string" }, "description": "Local video files or directories" },
                    "out": { "type": "string", "description": "Output directory" },
                    "quality": { "type": "string", "enum": ["draft", "standard", "high", "ultra"], "description": "Dense reconstruction quality preset (default: standard)" },
                    "control": { "type": "string", "description": "Control file to register the solve to (see docs/control.md)" },
                    "roi": { "type": "string", "description": "Path to a region of interest JSON that confines dense reconstruction" },
                    "focalPrior": { "type": "string", "description": "Independent focal length in pixels of the decoded frames and its relative sigma, such as 5100:3%" },
                    "frameLenses": { "type": "boolean", "description": "Try per-frame focal length and principal point refinement with held-out validation" },
                    "sparseOnly": { "type": "boolean", "description": "Solve cameras and sparse tracks only, without dense reconstruction or measurement" },
                    "maxFrames": { "type": "integer", "description": "Keyframe budget for video ingest" },
                    "mesh": { "type": "boolean", "description": "Reconstruct surface mesh (mesh.glb)" },
                    "cad": { "type": "boolean", "description": "Extract scan-to-CAD primitives, STEP, and DXF" },
                    "tiles": { "type": "boolean", "description": "Build streaming octree tileset" },
                    "render": { "type": "boolean", "description": "Render 4-panel engineering contact sheet and diagnostic strip PNGs" },
                    "report": { "type": "boolean", "description": "Generate standalone zero-CDN interactive 3D HTML showcase (report.html)" }
                },
                "required": ["out"]
            }
        }),
        json!({
            "name": "sight_render",
            "description": "Render zero-GPU pure-Rust 3D engineering visualizations (4-panel orthographic+perspective contact sheet, 4-mode diagnostic suite, single views, or turntable orbit) of any PLY cloud or sight auto output directory, including camera frustums and CAD wireframes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Path to .ply cloud or sight auto output directory" },
                    "out": { "type": "string", "description": "Output PNG path (or directory for turntable)" },
                    "views": { "type": "string", "enum": ["sheet", "modes", "hero", "top", "front", "side", "turntable"] },
                    "color": { "type": "string", "enum": ["shaded", "rgb", "height", "normal", "cad"] },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "az": { "type": "number", "description": "Azimuth degrees" },
                    "el": { "type": "number", "description": "Elevation degrees" },
                    "zoom": { "type": "number" },
                    "frames": { "type": "integer", "description": "Orbit frame count for turntable" },
                    "title": { "type": "string" }
                },
                "required": ["input"]
            }
        }),
        json!({
            "name": "sight_query",
            "description": "Run deterministic 3D spatial queries on a PLY cloud or sight auto directory: stats (OBB/AABB/spacing), measure (3D points or CAD primitive clearances), nearest, slice (cross-section + SVG blueprint), crop, diff (cloud-to-cloud accuracy/completeness/Chamfer/F1 + deviation heatmap), or calibrate (promote arbitrary_scale to metric).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Path to .ply cloud or sight auto directory" },
                    "subquery": { "type": "string", "enum": ["stats", "measure", "nearest", "slice", "crop", "diff", "calibrate"] },
                    "args": { "type": "array", "items": { "type": "string" }, "description": "Positional arguments for subquery (e.g. [\"plane-1\", \"cylinder-1\"], [\"up=1.0\"], [\"truth.ply\"])" },
                    "flags": { "type": "object", "additionalProperties": { "type": "string" }, "description": "Optional flags without leading -- (e.g. {\"svg\": \"plan.svg\", \"k\": \"5\", \"out-heatmap\": \"diff.ply\"})" }
                },
                "required": ["input", "subquery"]
            }
        }),
        crate::command_spec::cad_mcp(),
        json!({
            "name": "sight_mesh",
            "description": "Reconstruct a coloured triangle mesh (GLB, PLY, STL, or OBJ) from an oriented point cloud.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Input .ply cloud" },
                    "out": { "type": "string", "description": "Output mesh path (.glb, .ply, .stl, .obj)" },
                    "targetTris": { "type": "integer" },
                    "voxel": { "type": "number" }
                },
                "required": ["input", "out"]
            }
        }),
        json!({
            "name": "sight_tile",
            "description": "Build a streaming level-of-detail octree tile set from a point cloud.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "out": { "type": "string" },
                    "normals": { "type": "boolean" }
                },
                "required": ["input", "out"]
            }
        }),
        json!({
            "name": "sight_report",
            "description": "Generate a single-file, zero-CDN standalone interactive 3D WebGL2 HTML engineering showcase from any reconstruction directory or PLY cloud.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "out": { "type": "string" },
                    "title": { "type": "string" },
                    "maxPoints": { "type": "integer" }
                },
                "required": ["input"]
            }
        }),
        json!({
            "name": "sight_scene",
            "description": "Execute a metrology scene workflow action (init, solve, explain, next, validate, predict, or multi-line batch script) on a scene JSON file.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": { "type": "string", "description": "Path to scene.json" },
                    "action": { "type": "string", "enum": ["init", "batch", "solve", "explain", "next", "validate", "predict"] },
                    "commands": { "type": "string", "description": "Newline-separated scene commands when action is 'batch'" },
                    "full": { "type": "boolean" },
                    "model": { "type": "string", "description": "model.json to start the solve from, or 'none' (action 'solve')" },
                    "top": { "type": "integer" }
                },
                "required": ["scene", "action"]
            }
        }),
        json!({
            "name": "sight_splat",
            "description": "Train a GPU-accelerated 3D Gaussian Splat field from any reconstruction, compute PSNR improvement, render novel views, and export standard 3DGS splats.ply.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "PLY cloud or sight auto output directory" },
                    "frames": { "type": "string", "description": "Optional capture directory with source frames for GPU optimization" },
                    "out": { "type": "string" },
                    "steps": { "type": "integer" },
                    "maxGaussians": { "type": "integer" }
                },
                "required": ["input"]
            }
        }),
        json!({
            "name": "sight_gpu_bench",
            "description": "Benchmark sight's native zero-dependency GPU compute runtime vs CPU on the host GPU.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "n": { "type": "integer", "description": "Descriptors per view (default 2048)" }
                }
            }
        }),
        json!({
            "name": "sight_map",
            "description": "Integrate floor plans and WGS84/local GeoJSON maps: draw architectural SVG floor plans & elevations + layered R12 DXF + GeoJSON, or align a 3D scan to a map footprint.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["draw", "align", "inspect"] },
                    "input": { "type": "string", "description": "Scan directory, floorplan JSON, or GeoJSON path" },
                    "footprints": { "type": "string", "description": "Map GeoJSON path (required for action='align')" },
                    "crs": { "type": "string", "description": "GeoJSON coordinates: EPSG:4326 (default) or local metres" },
                    "origin": { "type": "string", "description": "LON,LAT[,H] of the local east-north-up frame" },
                    "originHeight": { "type": "number", "description": "Ellipsoidal height of the frame origin in metres" },
                    "out": { "type": "string" }
                },
                "required": ["action", "input"]
            }
        }),
        json!({
            "name": "sight_model",
            "description": "Turn any GeoJSON map, floor plan JSON (walls/doors/windows/columns), or 3D scan into a clean watertight 3D model exported to GLB, OBJ+MTL, STL, USDA (Vision Pro/Omniverse/UE5), DXF, GeoJSON, and SVG blueprints, with ready-to-paste import instructions.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "out": { "type": "string" },
                    "crs": { "type": "string", "description": "GeoJSON coordinates: EPSG:4326 (default) or local metres" },
                    "origin": { "type": "string", "description": "LON,LAT[,H] of the local east-north-up frame" },
                    "originHeight": { "type": "number", "description": "Ellipsoidal height of the frame origin in metres" },
                    "formats": { "type": "string", "description": "Comma-separated formats (default: glb,obj,stl,usda,dxf,geojson)" }
                },
                "required": ["input", "out"]
            }
        }),
        json!({
            "name": "sight_grab",
            "description": "Select local video keyframes near timestamps or in a time window. With select=parallax, split at cuts and choose keyframes by overlap and parallax.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source": { "type": "string", "description": "Local video file" },
                    "out": { "type": "string", "description": "Output directory (writes frames/ + inputs.json)" },
                    "at": { "type": "string", "description": "Comma-separated timestamps (seconds, MM:SS, or HH:MM:SS)" },
                    "start": { "type": "string", "description": "Start timestamp" },
                    "end": { "type": "string", "description": "End timestamp" },
                    "every": { "type": "number", "description": "Sampling interval in seconds (default: 5)" },
                    "res": { "type": "string", "description": "Resolution mode: native, 4k, 1080, 720 (default: native)" },
                    "maxFrames": { "type": "integer", "description": "Max frames to extract (default: 24, or 60 per shot with parallax)" },
                    "select": { "type": "string", "enum": ["time", "parallax"], "description": "Selection mode (default: time). parallax also reads a frame directory and writes one packet per shot plus keyframes.json" },
                    "offset": { "type": "number", "description": "parallax: seconds into the original video at the file start" },
                    "parallax": { "type": "number", "description": "parallax: degrees between keyframes (default: 2)" },
                    "overlap": { "type": "number", "description": "parallax: overlap kept between keyframes (default: 0.8)" },
                    "minFrames": { "type": "integer", "description": "parallax: fewest keyframes per moving shot (default: 8)" },
                    "focal": { "type": "number", "description": "parallax: known focal length in source pixels" },
                    "review": { "type": "string", "description": "parallax: comma-separated timestamps held out for review" },
                    "target": { "type": "string", "description": "parallax: [ID=]TS,X,Y,W,H regions in source pixels, separated by ;" },
                    "mask": { "type": "string", "description": "parallax: X,Y,W,H regions to ignore, separated by ;" },
                    "spec": { "type": "string", "description": "parallax: path to a capture spec JSON file" }
                },
                "required": ["source", "out"]
            }
        }),
        json!({
            "name": "sight_look",
            "description": "Inspect a 2D image or scene view with a pixel grid PNG, zoom plate, SVG blueprint, or subpixel parallel edge-pair measurement.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target": { "type": "string", "description": "Image path or scene.json path" },
                    "mode": { "type": "string", "enum": ["look", "edge-pair", "overlay"], "description": "Default: look" },
                    "view": { "type": "string" },
                    "pointA": { "type": "string", "description": "X,Y or point name for edge-pair" },
                    "pointB": { "type": "string", "description": "X,Y or point name for edge-pair" },
                    "out": { "type": "string" },
                    "svg": { "type": "string" }
                },
                "required": ["target"]
            }
        }),
    ]);
    tools
}

pub(super) fn resources_spec() -> Vec<Value> {
    vec![
        json!({
            "uri": "sight://guide",
            "name": "Sight Agent Spatial Intelligence Guide",
            "mimeType": "text/markdown",
            "description": "Concise end-to-end workflow playbook for AI agents using sight."
        }),
        json!({
            "uri": "sight://schema",
            "name": "Sight CLI Command Schema",
            "mimeType": "application/json",
            "description": "Complete machine-readable schema for all sight CLI commands."
        }),
        json!({
            "uri": "sight://priors",
            "name": "Sight Physical Object Priors",
            "mimeType": "application/json",
            "description": "Published physical dimensions of standard real-world objects for metric scale calibration."
        }),
    ]
}

pub(super) fn prompts_spec() -> Vec<Value> {
    vec![
        json!({
            "name": "reconstruct-and-inspect",
            "description": "Run a full 3D reconstruction, extract CAD & mesh, render 4-panel verification visuals, and generate a standalone 3D HTML report.",
            "arguments": [
                { "name": "input", "description": "Capture folder or video path", "required": true },
                { "name": "out", "description": "Output directory", "required": true }
            ]
        }),
        json!({
            "name": "scan-to-cad",
            "description": "Convert a point cloud or reconstruction into parametric CAD (JSON, STEP, DXF) with cross-section blueprints and clearance audit.",
            "arguments": [
                { "name": "input", "description": "PLY cloud or auto output directory", "required": true }
            ]
        }),
        json!({
            "name": "cloud-diff-audit",
            "description": "Compare two 3D point clouds with accuracy/completeness/Chamfer/F1 metrics and render a color-coded deviation heatmap.",
            "arguments": [
                { "name": "query", "description": "Candidate PLY cloud", "required": true },
                { "name": "reference", "description": "Ground-truth or baseline PLY cloud", "required": true }
            ]
        }),
    ]
}
