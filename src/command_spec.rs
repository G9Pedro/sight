//! CAD has both CLI and MCP entry points. Keep option names, types, and
//! descriptions together. MCP retains its historical export defaults.
use crate::json::{json, Value};

const SUMMARY: &str =
    "Fit CAD primitives with uncertainties, relationships, dimensions, STEP, DXF and section cuts";
#[derive(Clone, Copy)]
enum Kind {
    Switch(bool),
    Count,
    Length,
    Cuts,
    Units,
    Path,
    Direction,
    Bounds,
}
use Kind::*;
struct OptionSpec(&'static str, &'static str, Kind, &'static str);
const CAD: &[OptionSpec] = &[
    OptionSpec("step", "step", Switch(true), "Write cad.step (CLI default off)"),
    OptionSpec("dxf", "dxf", Switch(true), "Write cad.dxf (CLI default off)"),
    OptionSpec("ply", "ply", Switch(false), "Export labelled points"),
    OptionSpec("section", "sections", Cuts, "Repeat for each section plane, e.g. up=1.0"),
    OptionSpec("min-inliers", "minInliers", Count, "Minimum points supporting a primitive"),
    OptionSpec("tolerance", "tolerance", Length, "Positive fitting distance in cloud units"),
    OptionSpec("voxel", "voxel", Length, "Positive sampling cell size in cloud units"),
    OptionSpec("max-points", "maxPoints", Count, "Maximum number of sampled points"),
    OptionSpec("units", "units", Units, "Declare the point cloud units"),
    OptionSpec(
        "scene",
        "scene",
        Path,
        "Auto run directory or result.json that supplies the cloud's frame and up",
    ),
    OptionSpec("up", "up", Direction, "Up direction in the cloud's frame"),
    OptionSpec("roi", "roi", Bounds, "Box x0,y0,z0,x1,y1,z1 in which to look for solid candidates"),
];

pub fn cad_usage() -> String {
    let mut usage = String::from("sight cad <cloud.ply | auto-dir> --out <dir>");
    for &OptionSpec(key, _, kind, _) in CAD {
        let arg = match kind {
            Switch(_) => "",
            Count => " N",
            Length => " LENGTH",
            Cuts => " axis=value ...",
            Units => " m|arbitrary",
            Path => " <auto-dir|result.json>",
            Direction => " X,Y,Z",
            Bounds => " X0,Y0,Z0,X1,Y1,Z1",
        };
        usage.push_str(&format!(" [--{key}{arg}]"));
    }
    usage
}

pub fn cad_cli() -> Value {
    let mut flags = json!({"--out":"Output directory (required)"});
    for &OptionSpec(key, _, _, desc) in CAD {
        flags[&format!("--{key}")[..]] = json!(desc);
    }
    json!({"name":"cad","category":"3d-reconstruction","summary":SUMMARY,
        "usage":cad_usage(),"flags":flags,"examples":["sight cad run --out run --step --dxf --section up=1.0"]})
}

pub fn cad_mcp() -> Value {
    let mut props = json!({"input":{"type":"string"},"out":{"type":"string"}});
    for &OptionSpec(_, field, kind, desc) in CAD {
        let mut schema = match kind {
            Switch(default) => json!({"type":"boolean","default":default}),
            Count => json!({"type":"integer","minimum":1}),
            Length => json!({"type":"number","exclusiveMinimum":0}),
            Cuts => json!({"type":"array","items":{"type":"string"}}),
            Units => json!({"type":"string","enum":["m","arbitrary"]}),
            Path => json!({"type":"string"}),
            Direction => json!({"type":"array","items":{"type":"number"},"minItems":3,"maxItems":3}),
            Bounds => json!({"type":"array","items":{"type":"number"},"minItems":6,"maxItems":6}),
        };
        schema["description"] = json!(desc);
        props[field] = schema;
    }
    json!({"name":"sight_cad","description":SUMMARY,
        "inputSchema":{"type":"object","properties":props,"required":["input","out"]}})
}

pub fn cad_argv(args: &Value) -> crate::error::Result<Vec<String>> {
    let required = |key: &str| {
        args[key]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("missing required argument: {key}"))
    };
    let mut argv =
        vec!["cad".to_owned(), required("input")?.to_owned(), format!("--out={}", required("out")?)];
    for &OptionSpec(key, field, kind, _) in CAD {
        let invalid = || format!("invalid CAD argument: {field}");
        let Some(v) = args.get(field) else {
            if let Switch(true) = kind {
                argv.push(format!("--{key}"));
            }
            continue;
        };
        match kind {
            Switch(_) => {
                if v.as_bool().ok_or_else(invalid)? {
                    argv.push(format!("--{key}"));
                }
            }
            Count => argv.push(format!("--{key}={}", v.as_u64().ok_or_else(invalid)?)),
            Length => argv.push(format!("--{key}={}", v.as_f64().ok_or_else(invalid)?)),
            Units | Path => argv.push(format!("--{key}={}", v.as_str().ok_or_else(invalid)?)),
            Direction => {
                let d: [f64; 3] = crate::json::from_value(v.clone()).map_err(|_| invalid())?;
                argv.push(format!("--{key}={},{},{}", d[0], d[1], d[2]));
            }
            Bounds => {
                let b: [f64; 6] = crate::json::from_value(v.clone()).map_err(|_| invalid())?;
                argv.push(format!("--{key}={}", b.map(|x| x.to_string()).join(",")));
            }
            Cuts => {
                for cut in v.as_array().ok_or_else(invalid)? {
                    argv.push(format!("--{key}={}", cut.as_str().ok_or_else(invalid)?));
                }
            }
        }
    }
    Ok(argv)
}

#[test]
fn cad_surfaces_reach_parser() {
    let tool = cad_mcp();
    let help = crate::inspect::command_help("cad").unwrap();
    for &OptionSpec(key, field, _, _) in CAD {
        assert!(help.contains(&format!("--{key}")));
        assert!(tool["inputSchema"]["properties"].get(field).is_some());
    }
    let argv = cad_argv(&json!({"input":"a.ply","out":"out","step":false,"sections":["x=1","y=2"],
        "maxPoints":120,"minInliers":8,"tolerance":0.01,"voxel":0.05,"units":"m","scene":"run","up":[0,-2,0],"roi":[-1,0,0,1,2,3]}))
    .unwrap();
    let a = crate::cli::parse(&argv);
    let c = crate::cad::parse_args(&a.pos, &a.flags, &argv).unwrap();
    assert!(!c.export.step && c.export.dxf && !c.export.ply);
    assert_eq!(c.sections, ["x=1", "y=2"]);
    assert_eq!(c.scene.as_deref(), Some(std::path::Path::new("run")));
    assert_eq!(c.up, Some([0., -1., 0.]));
    assert_eq!(c.roi, Some(([-1., 0., 0.], [1., 2., 3.])));
    assert_eq!(
        (c.max_points, c.min_inliers, c.tolerance, c.voxel, c.units.as_deref()),
        (Some(120), Some(8), Some(0.01), Some(0.05), Some("m"))
    );
}

// Commands with a positional grammar share this registry with the CLI and
// the sight_schema MCP endpoint. Preserve multiline options in each usage.
const POSITIONAL: &[(&str, &str, &str)] = &[
    ("view", "view <scene> <name> [--frame <png|jpg> | --size W,H | --rm] [--fov DEG [--fov-sigma DEG]] [--range M [--range-sigma LN]] [--tilt DEG --tilt-sigma DEG] [--lens <other view>] [--up X1,Y1,X2,Y2] [--video URL --t S]", "add or change a view"),
    ("pick", "pick <scene> <point>@<view>=X,Y ... [--sigma PX] [--snap off|corner]", "pick points (X,Y in frame pixels); =- removes"),
    ("circle", "circle <scene> <name> <view> X,Y X,Y ... [--diameter M|OBJECT.dim] [--sigma M] [--vertical]", "a circle's rim (6+ points, round >180 deg)"),
    ("cylinder", "cylinder <scene> <name> <view> L0 L1 R0 R1 [--diameter M|OBJECT.dim] [--sigma M] [--axis PT]", "vertical cylinder tangent limbs (X,Y pairs)"),
    ("bar", "bar <scene> A B <M|OBJECT.DIM> [--sigma M]", "a known length (scale). OBJECT from `sight priors`"),
    ("rect", "rect <scene> P0 P1 P2 P3 <W> <H> [--orientation horizontal|vertical|any] [--sigma M] [--name N]", "a known-size rectangular facet (locks scale+pose)"),
    ("coplanar", "coplanar <scene> P0 P1 P2 P3 [P...]", "3D coplanar constraint (sloped roof, ramp, slab)"),
    ("level", "level <scene> <group> P... [--z M --z-sigma M]", "Constrain a group to one height"),
    ("vertical", "vertical <scene> A B", "B straight above A"),
    ("shadow", "shadow <scene> <top> <tip> <view> [--sigma DEG] [--group NAME]", "shared directional sun-shadow ray"),
    ("curve", "curve <scene> <parabola|circle|catenary> P... [--plane A,B,C] [--sigma M] [--name N]", "planar arch/rib curve through points"),
    ("bay", "bay <scene> P0 P1 P2 [P...] [--pitch M|OBJECT.DIM] [--indices 0,1,...] [--sigma M] [--name N]", "uniform periodic structural lattice"),
    ("right", "right <scene> A B C [--3d]", "right angle at B (plan or --3d)"),
    ("parallel", "parallel <scene> A B C D [--sigma DEG]", "AB parallel to CD, in plan"),
    ("equal", "equal <scene> A B C D [--sigma M]", "|AB| = |CD|"),
    ("plane", "plane <scene> <through-pt> <along-pt1> <along-pt2> P...", "Constrain points to a vertical plane"),
    ("horizon", "horizon <scene> <view> X,Y X,Y ...", "the sea-level or flat horizon"),
    ("measure", "measure <scene> <kind> A [B [C]] [--name N] [--truth M]", "Add a distance, plan, rise, coordinate, diameter or angle measurement"),
    ("rm", "rm <scene> <point|pick|view|circle|cylinder|shadow|curve|bay|plane|bar|rect|coplanar|level|measure> <name>", "Remove a named scene item"),
    ("overlay", "overlay <scene> [view] [--out path] [--vec-scale N] [--svg [path]] [--theme dark|light]", "Draw reprojection crosses, error vectors, circles and metric calipers"),
    ("rectify", "rectify <scene> <view> <plane> [--ppm N] [--pad M] [--units m|in|both] [--out path]", "metric 1:1 orthographic plane unwarping"),
    ("ortho", "ortho <scene> [view] [--ppm N] [--z M] [--level G] [--pad M] [--units m|in|both] [--out path]", "ground-plane metric orthophoto with ruler grid"),
    ("snap", "snap <scene|frame> [view] [X,Y|pt...] [--r PX] [--mode off|corner|edge|rim|edge-pair] [--circle N] [--along PX] [--polarity auto|same|opposite]", "refine corner, saddle or edge-intersection picks"),
    ("connect", "connect <scene> [viewA viewB] [--wide] [--max-ties N] [--prefix tie] [--apply]", "wide-baseline affine cross-media tie stitching"),
    ("validate", "validate <scene>", "handedness, mirror-order & epipolar tie audit"),
    ("predict", "predict <scene> [view] [--apply]", "epipolar & 3D correspondence transfer"),
    ("eval", "eval <case.json>...", "check measures against known truth"),
    ("eval-points", "eval-points <case.json>", "measure a points file case blind"),
    ("register", "register <model.json> --control <file> [--out <file>] [--joint [--tracks <file>]]", "register solved cameras to site control by weighted similarity"),
    ("version", "version | sight --version", "print the version"),
    ("note", "note <scene> <text...>", "Set the scene note"),
    ("import", "import <points-file> <scene>", "Import a points file into a new scene"),
];

pub fn positional() -> impl Iterator<Item = Value> {
    POSITIONAL.iter().map(|&(name, syntax, summary)| {
        json!({"name":name, "usage":format!("sight {syntax}"), "summary":summary,
               "category":if name == "version" { "system" } else { "photo-metrology" }})
    })
}

#[test]
fn catalog_has_unique_names_and_scoped_help() {
    let mut names = std::collections::HashSet::new();
    let catalog = crate::inspect::command_catalog();
    for command in &catalog {
        let name = command["name"].as_str().unwrap();
        assert!(names.insert(name), "duplicate command {name}");
        let help = crate::inspect::command_help(name).unwrap();
        assert!(help.contains(&format!("sight {name}")), "{name}");
    }
    for line in crate::cli::HELP.lines() {
        if let Some(name) = line.strip_prefix("  sight ").and_then(|s| s.split_whitespace().next()) {
            assert!(names.contains(name), "missing help for {name}");
        }
    }
}

/// Shared request keys for CLI help, JSON schema discovery and MCP.
pub fn kernel_tools() -> Vec<Value> {
    vec![
        json!({
          "name": "sight_edge_cad",
          "description": "Fit a seeded box, cylinder or sphere to image edges, or a solid to calibrated gradients with optional STEP",
          "inputSchema": {
            "type": "object",
            "properties": {
              "views": {
                "type": "array"
              },
              "centerM": {
                "type": "array"
              },
              "sizeM": {
                "type": "array"
              },
              "sigmaPx": {
                "type": "number"
              },
              "boreDiameterM": {
                "type": "number"
              },
              "scaleSigmaRel": {
                "type": "number"
              },
              "qc": {
                "type": "object"
              },
              "stepPath": {
                "type": "string"
              },
              "shape": {
                "type": "object",
                "description": "Seed box, cylinder or sphere. Selects the EdgeSolution fit; omit for the extrusion fit, which needs centerM, sizeM and sigmaPx"
              },
              "params": {"type": "object"},
              "model": {"type": "object"},
              "lenses": {"type": "array"},
              "video": {"type": "object"},
              "encoding": {"type": "string"},
              "masks": {"type": "array"},
              "maxViews": {"type": "integer"},
              "options": {"type": "object"}
            },
            "required": [
              "views"
            ],
            "additionalProperties": false
          }
        }),
        json!({
          "name": "sight_motion",
          "description": "Fit timed calibrated tracks with clock and rolling shutter constraints",
          "inputSchema": {
            "type": "object",
            "properties": {
              "timesS": {
                "type": "array"
              },
              "cameras": {
                "type": "array"
              },
              "tracks": {
                "type": "array"
              },
              "links": {
                "type": "array"
              },
              "spans": {
                "type": "array"
              },
              "shadows": {
                "type": "array"
              }
            },
            "required": [
              "timesS",
              "cameras",
              "tracks"
            ],
            "additionalProperties": false
          }
        }),
        json!({
          "name": "sight_capture",
          "description": "Optimize a continuous six-axis next camera pose for a measured length",
          "inputSchema": {
            "type": "object",
            "properties": {
              "scene": {
                "type": "object"
              },
              "required": {
                "type": "array"
              },
              "measure": {
                "type": "string"
              },
              "sizes": {
                "type": "object"
              },
              "maxStepM": {
                "type": "number"
              },
              "from": {
                "type": "string"
              }
            },
            "required": [
              "scene"
            ],
            "additionalProperties": false
          }
        }),
        json!({
          "name": "sight_prove",
          "description": "Audit proposed lengths, right angles and pixel correspondences against independent scene evidence",
          "inputSchema": {
            "type": "object",
            "properties": {
              "scene": {
                "type": "object"
              },
              "matches": { "type": "array" },
              "scaleBiasBound": { "type":"number", "minimum":0, "exclusiveMaximum":1,
                "description":"Maximum common relative metric scale error. Use 0.01 for one percent." },
              "proposals": {
                "type": "array"
              },
              "limits": {
                "type": "array"
              }
            },
            "required": [
              "scene"
            ],
            "additionalProperties": false
          }
        }),
    ]
}
