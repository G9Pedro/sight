use crate::imgsize::image_size;
use crate::priors::Priors;
use crate::scene::*;
use crate::solve;
use indexmap::IndexMap;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

type R<T> = Result<T, String>;

pub const HELP: &str = r#"sight: measure objects in photos and video frames by one joint solve, with every value's error.

A scene (JSON file) holds views (frames), picks (named points in pixels), known sizes and geometry,
and the measures you want. Every command that changes the scene saves it, re-solves everything
together, and prints the measures with errorM, what limits each, and warnings. A scene-bundle
JSON is already a scene.

  sight init <scene> [--snap off|corner]              new empty scene
  sight view <scene> <name> --frame <png|jpg>          add or change a view
        [--size W,H] [--fov DEG [--fov-sigma DEG]] [--range M [--range-sigma LN]]
        [--tilt DEG --tilt-sigma DEG] [--lens <other view>] [--up X1,Y1,X2,Y2] [--video URL --t S]
  sight pick <scene> <point>@<view>=X,Y ...           pick points (X,Y in frame pixels); =- removes
        [--sigma PX] [--snap off|corner]               pick precision (default 1.5 px, clickPx)
  sight circle <scene> <name> <view> X,Y X,Y ...       a circle's rim (6+ points, round >180 deg)
        [--diameter M|OBJECT.dim] [--sigma M] [--vertical]
  sight cylinder <scene> <name> <view> L0 L1 R0 R1     vertical cylinder tangent limbs (X,Y pairs)
        [--diameter M|OBJECT.dim] [--sigma M] [--axis PT]
  sight edge-pair <scene|frame> [view] A B             fit parallel edges and estimate separation in pixels
        [--along PX] [--r PX] [--polarity auto|same|opposite] [--apply]
  sight bar <scene> A B <M|OBJECT.DIM> [--sigma M]     a known length (scale). OBJECT from `sight priors`
  sight rect <scene> P0 P1 P2 P3 <W> <H>              a known-size rectangular facet (locks scale+pose)
        [--orientation horizontal|vertical|any] [--sigma M] [--name N]
  sight coplanar <scene> P0 P1 P2 P3 [P...]           3D coplanar constraint (sloped roof, ramp, slab)
  sight level <scene> <group> P... [--z M --z-sigma M] points at one height (first group is the datum)
  sight vertical <scene> A B                           B straight above A
  sight shadow <scene> <top> <tip> <view>              shared directional sun-shadow ray
        [--sigma DEG] [--group NAME]
  sight curve <scene> <parabola|circle|catenary> P...  planar arch/rib curve through points
        [--plane A,B,C] [--sigma M] [--name N]
  sight bay <scene> P0 P1 P2 [P...]                    uniform periodic structural lattice
        [--pitch M|OBJECT.DIM] [--indices 0,1,...] [--sigma M] [--name N]
  sight right <scene> A B C [--3d]                     right angle at B (plan or --3d)
  sight parallel <scene> A B C D [--sigma DEG]         AB parallel to CD, in plan
  sight equal <scene> A B C D [--sigma M]              |AB| = |CD|
  sight plane <scene> <through-pt> <along-pt1> <along-pt2> P... vertical plane (wall) through point names
  sight horizon <scene> <view> X,Y X,Y ...             the sea-level or flat horizon
  sight measure <scene> <kind> A [B [C]] [--name N] [--truth M]
        kinds: distance, plan, rise, z, x, y, diameter, angle, angle3d
  sight rm <scene> <point|pick|view|circle|cylinder|shadow|curve|bay|plane|bar|rect|coplanar|level|measure> <name>
  sight look <scene|frame> [view] [X,Y|pt...]          pixel grid, residuals, --plate, or --svg blueprint
        [--r PX] [--plate] [--out path] [--svg [path]] [--theme dark|light] [--embed-image]
  sight overlay <scene> [view] [--out path]            reprojection crosses, error vectors, circles,
        [--vec-scale N] [--svg [path]] [--theme dark|light] horizon line, tilt HUD, and metric calipers
  sight rectify <scene> <view> <plane>                 metric 1:1 orthographic plane unwarping
        [--ppm N] [--pad M] [--units m|in|both] [--out path]
  sight ortho <scene> [view]                           ground-plane metric orthophoto with ruler grid
        [--ppm N] [--z M] [--level G] [--pad M] [--units m|in|both] [--out path]
  sight snap <scene|frame> [view] [X,Y|pt...]          refine corner, saddle or edge-intersection picks
        [--r PX] [--mode off|corner|edge|rim|edge-pair] [--circle N] [--along PX] [--polarity auto|same|opposite]
  sight connect <scene> [viewA viewB]                  wide-baseline affine cross-media tie stitching
        [--wide] [--max-ties N] [--prefix tie] [--apply]
  sight validate <scene>                               handedness, mirror-order & epipolar tie audit
  sight predict <scene> [view] [--apply]               epipolar & 3D correspondence transfer
  sight solve <scene> [--full]                         solve and print (--full adds points, bars)
  sight explain <scene> [measure]                      what sets each error, share by share
  sight next <scene> [measure] [--top N]               actions ranked by predicted error drop
  sight batch <scene> <file|->                         many commands (one per line), one solve
  sight priors [query]                                 objects of published physical size
  sight eval <case.json>...                            check measures against known truth
  sight eval-points <case.json>                        measure a points file case blind
  sight auto --input <dir> --out <dir>                 automatic reconstruction pipeline
        [--requests <file>] [--footprints <file>] [--masks <dir>] [--intrinsics <file>]
        [--video <file|dir|url> ...] [--max-frames N] [--video-height PX] [--mesh] [--cad]
        [--quality draft|standard|high|ultra]          dense width and view count (standard)
        [--tiles]                                      also write <out>/tiles, a streamable tile set
  sight mesh <cloud.ply> --out <mesh.glb|.ply|.stl|.obj>   surface mesh from an oriented coloured point cloud
        [--voxel SIZE | --depth N] [--target-tris N]   (x y z nx ny nz + rgb, as dense.ply): resolution from point
        [--density N] [--trim N] [--levels N]          density unless given (--density points per voxel); faces
        [--min-component N]                            under --trim points per voxel go, so unobserved regions stay
                                                       open; --levels coarser passes cover sparse areas; components
                                                       under --min-component triangles are dropped as floaters
  sight cad <cloud.ply | auto-output-dir> --out <dir>  scan to CAD: planes, cylinders, spheres and boxes with 1-sigma
        [--step] [--dxf] [--ply]                       uncertainties, relationships and dimensions in cad.json
        [--section axis=value ...]                     (docs/cad-json.md); B-rep STEP, DXF outlines and section cuts
        [--min-inliers N] [--tolerance M]              (x=, y=, z=, up=H above the main plane, or n=nx,ny,nz,d)
  sight tile --input <cloud.ply> --out <dir>           point cloud to a streaming level-of-detail tile set
        [--normals] [--node-points N] [--memory-mb N]  (docs/tiles.md; view it with web/tiles-demo.html)
  sight bench --bin [label=]<sight binary>...          score binaries on accuracy, completeness and speed against
        [--eth3d <dir>] [--real <dir>] [--scenes ..]   ground truth and compare them (sight bench --help)
  sight version | sight --version                     print the version

Global flags: --priors <file> (more known objects; repeatable), --no-solve, --pretty.
"#;

pub struct Ctx {
    pub priors: Priors,
    pub no_solve: bool,
    pub pretty: bool,
    pub full: bool,
}

fn emit(ctx: &Ctx, v: &Value) {
    if ctx.pretty {
        println!("{}", serde_json::to_string_pretty(v).unwrap());
    } else {
        println!("{}", serde_json::to_string(v).unwrap());
    }
}

pub fn load(path: &str) -> R<Scene> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let clean = crate::priors::strip_bom(&text);
    let v: Value = serde_json::from_str(clean).map_err(|e| format!("{path}: {e}"))?;
    let inner = v.get("scene").or_else(|| v.get("bundle")).or_else(|| v.get("points").filter(|p| p.is_object() && v.get("views").is_none())).filter(|x| x.is_object()).cloned().unwrap_or(v);
    if crate::points::is_points_file(&inner) {
        return crate::points::to_scene(&inner).map_err(|e| format!("{path}: {e}"));
    }
    serde_json::from_value(inner).map_err(|e| format!("{path}: {e}"))
}

pub fn save(path: &str, sc: &Scene) -> R<()> {
    let old: Option<Value> = std::fs::read_to_string(path).ok().and_then(|t| serde_json::from_str(crate::priors::strip_bom(&t)).ok());
    if old.as_ref().map_or(false, crate::points::is_points_file) {
        return Err(format!("{path} is a points file, which sight reads but does not rewrite: make a scene of it once with `sight import {path} scene.json`, then work on scene.json"));
    }
    let text = match old {
        Some(mut w) if ["scene", "bundle"].iter().any(|k| w.get(*k).map_or(false, |x| x.is_object())) => {
            let k = if w.get("scene").map_or(false, |x| x.is_object()) { "scene" } else { "bundle" };
            w[k] = serde_json::to_value(sc).unwrap();
            serde_json::to_string_pretty(&w).unwrap()
        }
        _ => serde_json::to_string_pretty(sc).unwrap(),
    };
    if let Some(dir) = Path::new(path).parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
    }
    std::fs::write(path, text).map_err(|e| format!("{path}: {e}"))
}

pub fn sizes(sc: &Scene, scene_path: &str) -> R<IndexMap<String, [f64; 2]>> {
    let dir = Path::new(scene_path).parent().map(Path::to_path_buf).unwrap_or_default();
    let mut out = IndexMap::new();
    for (name, v) in &sc.views {
        let s = match (v.size, &v.frame) {
            (Some(s), _) => s,
            (None, Some(f)) => {
                let p: PathBuf = if Path::new(f).is_absolute() { PathBuf::from(f) } else { dir.join(f) };
                image_size(&p.to_string_lossy())?
            }
            _ => return Err(format!("view \"{name}\" has no frame or size: `sight view <scene> {name} --frame <png>` or --size W,H")),
        };
        out.insert(name.clone(), s);
    }
    Ok(out)
}

fn xy(s: &str) -> R<[f64; 2]> {
    let (a, b) = s.split_once(',').ok_or_else(|| format!("\"{s}\": give X,Y"))?;
    Ok([a.trim().parse().map_err(|_| format!("\"{s}\": give X,Y"))?, b.trim().parse().map_err(|_| format!("\"{s}\": give X,Y"))?])
}
fn num(s: &str) -> R<f64> {
    s.parse().map_err(|_| format!("\"{s}\" is not a number"))
}

pub struct Args {
    pub pos: Vec<String>,
    pub flags: IndexMap<String, Option<String>>,
}
const SWITCHES: &[&str] = &["no-solve", "pretty", "full", "rm", "dry", "wide", "plate", "vertical", "3d", "embed-image", "mesh", "cad", "step", "dxf", "ply", "tiles", "normals"];
const REPEATABLE: &[&str] = &["video"];
pub fn parse(args: &[String]) -> Args {
    let mut pos = vec![];
    let mut flags = IndexMap::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if let Some(k) = a.strip_prefix("--") {
            if let Some((k, v)) = k.split_once('=') {
                flags.insert(k.to_string(), Some(v.to_string()));
            } else if SWITCHES.contains(&k) || i + 1 >= args.len() || args[i + 1].starts_with("--") {
                flags.insert(k.to_string(), None);
            } else {
                let v = match flags.get(k) {
                    Some(Some(prev)) if REPEATABLE.contains(&k) => format!("{prev}\n{}", args[i + 1]),
                    _ => args[i + 1].clone(),
                };
                flags.insert(k.to_string(), Some(v));
                i += 1;
            }
        } else {
            pos.push(a.clone());
        }
        i += 1;
    }
    Args { pos, flags }
}
impl Args {
    fn get(&self, k: &str) -> Option<&str> {
        self.flags.get(k).and_then(|v| v.as_deref())
    }
    fn f(&self, k: &str) -> R<Option<f64>> {
        self.get(k).map(num).transpose()
    }
    fn need(&self, i: usize, what: &str) -> R<&str> {
        self.pos.get(i).map(|s| s.as_str()).ok_or_else(|| format!("missing {what}"))
    }
}

fn length_value(s: &str) -> Value {
    s.parse::<f64>().map(|x| json!(x)).unwrap_or_else(|_| json!(s))
}

pub fn apply(sc: &mut Scene, a: &Args) -> R<String> {
    let cmd = a.need(0, "command")?;
    match cmd {
        "view" => {
            let name = a.need(1, "view name")?.to_string();
            if a.flags.contains_key("rm") {
                sc.views.shift_remove(&name);
                return Ok(format!("removed view {name}"));
            }
            let v = sc.views.entry(name.clone()).or_default();
            if let Some(f) = a.get("frame") {
                v.frame = Some(f.to_string());
            }
            if let Some(s) = a.get("size") {
                v.size = Some(xy(s)?);
            }
            if let Some(x) = a.f("fov")? {
                v.fov_deg = Some(x);
            }
            if let Some(x) = a.f("fov-sigma")? {
                v.fov_sigma_deg = Some(x);
            }
            if let Some(x) = a.f("range")? {
                v.range_m = Some(x);
            }
            if let Some(x) = a.f("range-sigma")? {
                v.range_sigma = Some(x);
            }
            if let Some(x) = a.f("tilt")? {
                v.tilt_deg = Some(x);
            }
            if let Some(x) = a.f("tilt-sigma")? {
                v.tilt_sigma_deg = Some(x);
            }
            if let Some(x) = a.get("lens") {
                v.lens = Some(x.to_string());
            }
            if let Some(x) = a.get("video") {
                v.video = Some(x.to_string());
            }
            if let Some(x) = a.f("t")? {
                v.t = Some(x);
            }
            if let Some(x) = a.get("utc") {
                v.utc = Some(x.to_string());
            }
            if let Some(u) = a.get("up") {
                let n: Vec<f64> = u.split(',').map(num).collect::<R<_>>()?;
                if n.len() != 4 {
                    return Err("--up X1,Y1,X2,Y2: a line in the frame from bottom to top of something vertical".into());
                }
                v.up = Some([[n[0], n[1]], [n[2], n[3]]]);
            }
            Ok(format!("view {name}"))
        }
        "pick" => {
            let sigma = a.f("sigma")?;
            let snap_opt = match a.get("snap") {
                Some(s) => Some(crate::snap::SnapMode::parse(s)? != crate::snap::SnapMode::Off),
                None => None,
            };
            let mut n = 0;
            for p in &a.pos[1..] {
                let (lhs, rhs) = p.split_once('=').ok_or_else(|| format!("\"{p}\": give point@view=X,Y"))?;
                let (pt, view) = lhs.split_once('@').ok_or_else(|| format!("\"{p}\": give point@view=X,Y"))?;
                if !sc.views.contains_key(view) {
                    return Err(format!("\"{p}\": no view \"{view}\" (add it with `sight view`)"));
                }
                if rhs == "-" {
                    if let Some(e) = sc.points.get_mut(pt) {
                        e.shift_remove(view);
                        if e.keys().all(|k| k == "sigmaPx" || k == "snap") {
                            sc.points.shift_remove(pt);
                        }
                    }
                    continue;
                }
                let q = xy(rhs)?;
                let e = sc.points.entry(pt.to_string()).or_default();
                e.insert(view.to_string(), json!(q));
                if let Some(s) = sigma {
                    e.insert("sigmaPx".into(), json!(s));
                }
                if let Some(sn) = snap_opt {
                    e.insert("snap".into(), json!(sn));
                }
                n += 1;
            }
            Ok(format!("{n} picks"))
        }
        "cylinder" => {
            let name = a.need(1, "cylinder name")?.to_string();
            let view = a.need(2, "view")?.to_string();
            if !sc.views.contains_key(&view) {
                return Err(format!("no view \"{view}\" (add it with `sight view`)"));
            }
            let l0 = xy(a.need(3, "L0 X,Y")?)?;
            let l1 = xy(a.need(4, "L1 X,Y")?)?;
            let r0 = xy(a.need(5, "R0 X,Y")?)?;
            let r1 = xy(a.need(6, "R1 X,Y")?)?;
            let c = sc.cylinders.entry(name.clone()).or_insert(CylinderSpec {
                limbs: IndexMap::new(),
                diameter: None,
                sigma: None,
                axis_point: None,
            });
            c.limbs.insert(view, [[l0, l1], [r0, r1]]);
            if let Some(d) = a.get("diameter") {
                c.diameter = Some(length_value(d));
            }
            if let Some(s) = a.f("sigma")? {
                c.sigma = Some(s);
            }
            if let Some(ax) = a.get("axis") {
                c.axis_point = Some(ax.to_string());
            }
            Ok(format!("cylinder {name}"))
        }
        "shadow" => {
            let top = a.need(1, "top point")?.to_string();
            let tip = a.need(2, "shadow tip point")?.to_string();
            let view = a.need(3, "view")?.to_string();
            if !sc.views.contains_key(&view) {
                return Err(format!("no view \"{view}\" (add it with `sight view`)"));
            }
            let sigma_deg = a.f("sigma")?;
            let group = a.get("group").map(String::from);
            sc.shadows.retain(|s| !(s.top == top && s.tip == tip && s.view == view));
            sc.shadows.push(ShadowSpec { top: top.clone(), tip: tip.clone(), view, sigma_deg, group });
            Ok(format!("shadow {top}->{tip}"))
        }
        "curve" => {
            let kind = a.need(1, "curve kind (parabola|circle|catenary)")?.to_string();
            let pts: Vec<String> = a.pos[2..].to_vec();
            if pts.len() < 4 {
                return Err("curve needs 4 or more point names".into());
            }
            let plane = match a.get("plane") {
                Some(s) => {
                    let parts: Vec<String> = s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
                    if parts.len() != 3 {
                        return Err("--plane needs three point names: through,along1,along2".into());
                    }
                    Some([parts[0].clone(), parts[1].clone(), parts[2].clone()])
                }
                None => None,
            };
            sc.curves.push(CurveSpec { name: a.get("name").map(String::from), kind: kind.clone(), points: pts, plane, sigma: a.f("sigma")? });
            Ok(format!("curve {kind}"))
        }
        "bay" => {
            let pts: Vec<String> = a.pos[1..].to_vec();
            if pts.len() < 3 {
                return Err("bay needs 3 or more point names".into());
            }
            let indices = match a.get("indices") {
                Some(s) => Some(s.split(',').map(|x| num(x.trim())).collect::<R<Vec<f64>>>()?),
                None => None,
            };
            sc.bays.push(BaySpec {
                name: a.get("name").map(String::from),
                points: pts,
                indices,
                pitch: a.get("pitch").map(length_value),
                sigma: a.f("sigma")?,
            });
            Ok("bay".into())
        }
        "circle" => {
            let name = a.need(1, "circle name")?.to_string();
            let view = a.need(2, "view")?.to_string();
            let pts: Vec<[f64; 2]> = a.pos[3..].iter().map(|s| xy(s)).collect::<R<_>>()?;
            let c = sc.circles.entry(name.clone()).or_insert(CircleSpec { rim: IndexMap::new(), diameter: None, sigma: None, orientation: None });
            if !pts.is_empty() {
                c.rim.insert(view, pts);
            }
            if let Some(d) = a.get("diameter") {
                c.diameter = Some(length_value(d));
            }
            if let Some(s) = a.f("sigma")? {
                c.sigma = Some(s);
            }
            if a.flags.contains_key("vertical") {
                c.orientation = Some("vertical".into());
            } else if let Some(o) = a.get("orientation") {
                c.orientation = Some(o.to_string());
            }
            Ok(format!("circle {name}"))
        }
        "bar" => {
            let (x, y, l) = (a.need(1, "A")?, a.need(2, "B")?, a.need(3, "length (meters or OBJECT.DIM)")?);
            sc.bars.retain(|b| !((b.a == x && b.b == y) || (b.a == y && b.b == x)));
            sc.bars.push(BarSpec { name: a.get("name").map(String::from), a: x.into(), b: y.into(), length: length_value(l), sigma: a.f("sigma")? });
            Ok(format!("bar {x}-{y}"))
        }
        "rect" => {
            let pts = [
                a.need(1, "P0")?.into(),
                a.need(2, "P1")?.into(),
                a.need(3, "P2")?.into(),
                a.need(4, "P3")?.into(),
            ];
            let w = length_value(a.need(5, "width")?);
            let h = length_value(a.need(6, "height")?);
            let orient = if a.flags.contains_key("vertical") {
                Some("vertical".into())
            } else {
                a.get("orientation").map(String::from)
            };
            sc.rects.push(RectSpec { name: a.get("name").map(String::from), points: pts, width: w, height: h, orientation: orient, sigma: a.f("sigma")? });
            Ok("rect".into())
        }
        "coplanar" => {
            let pts: Vec<String> = a.pos[1..].to_vec();
            if pts.len() < 4 {
                return Err("coplanar needs 4 or more point names".into());
            }
            sc.coplanar.push(CoplanarSpec { name: a.get("name").map(String::from), points: pts, sigma: a.f("sigma")? });
            Ok("coplanar".into())
        }
        "level" => {
            let g = a.need(1, "group")?.to_string();
            let pts: Vec<String> = a.pos[2..].to_vec();
            let (sigma, z, zs) = (a.f("sigma")?, a.f("z")?, a.f("z-sigma")?);
            let e = sc.level.entry(g.clone()).or_insert(LevelSpec::List(vec![]));
            for p in pts {
                if !e.points().contains(&p) {
                    e.points_mut().push(p);
                }
            }
            if sigma.is_some() || z.is_some() || zs.is_some() {
                let pts = e.points().clone();
                let (s0, z0, zs0) = match e {
                    LevelSpec::Full { sigma, z, z_sigma, .. } => (*sigma, *z, *z_sigma),
                    _ => (None, None, None),
                };
                *e = LevelSpec::Full { points: pts, sigma: sigma.or(s0), z: z.or(z0), z_sigma: zs.or(zs0) };
            }
            Ok(format!("level {g}"))
        }
        "vertical" => {
            let (x, y) = (a.need(1, "A")?, a.need(2, "B")?);
            sc.vertical.push(match a.f("sigma")? {
                Some(s) => VerticalSpec::Full { points: [x.into(), y.into()], sigma: Some(s) },
                None => VerticalSpec::Pair([x.into(), y.into()]),
            });
            Ok(format!("vertical {x}-{y}"))
        }
        "right" => {
            let tri = [a.need(1, "A")?.into(), a.need(2, "B")?.into(), a.need(3, "C")?.into()];
            if a.flags.contains_key("3d") {
                sc.right_angles_3d.push(tri);
                Ok("right angle 3d".into())
            } else {
                sc.right_angles.push(tri);
                Ok("right angle".into())
            }
        }
        "parallel" | "equal" => {
            let p = PairSpec { name: a.get("name").map(String::from), a: [a.need(1, "A")?.into(), a.need(2, "B")?.into()], b: [a.need(3, "C")?.into(), a.need(4, "D")?.into()], sigma: a.f("sigma")? };
            if cmd == "parallel" {
                sc.parallel.push(p)
            } else {
                sc.equal.push(p)
            }
            Ok(cmd.to_string())
        }
        "plane" => {
            sc.planes.push(PlaneSpec { name: a.get("name").map(String::from), through: a.need(1, "through")?.into(), along: [a.need(2, "along1")?.into(), a.need(3, "along2")?.into()], points: a.pos[4..].to_vec(), sigma: a.f("sigma")? });
            Ok("plane".into())
        }
        "horizon" => {
            let view = a.need(1, "view")?.to_string();
            let pts: Vec<[f64; 2]> = a.pos[2..].iter().map(|s| xy(s)).collect::<R<_>>()?;
            let v = sc.views.get_mut(&view).ok_or_else(|| format!("no view \"{view}\""))?;
            v.horizon = Some(pts);
            if let Some(s) = a.f("sigma")? {
                v.horizon_sigma_deg = Some(s);
            }
            Ok(format!("horizon {view}"))
        }
        "measure" => {
            let kind = a.need(1, "kind")?.to_string();
            let m = MeasureSpec { name: a.get("name").map(String::from), kind, a: a.need(2, "A")?.into(), b: a.pos.get(3).cloned(), c: a.pos.get(4).cloned(), truth: a.f("truth")? };
            let label = m.label();
            sc.measures.retain(|x| x.label() != label);
            sc.measures.push(m);
            Ok(format!("measure {label}"))
        }
        "rm" => {
            let (kind, name) = (a.need(1, "kind")?, a.need(2, "name")?);
            match kind {
                "point" => {
                    sc.points.shift_remove(name);
                }
                "pick" => {
                    let (p, v) = name.split_once('@').ok_or("rm pick point@view")?;
                    if let Some(e) = sc.points.get_mut(p) {
                        e.shift_remove(v);
                    }
                }
                "view" => {
                    sc.views.shift_remove(name);
                    for e in sc.points.values_mut() {
                        e.shift_remove(name);
                    }
                }
                "circle" => {
                    sc.circles.shift_remove(name);
                }
                "cylinder" => {
                    sc.cylinders.shift_remove(name);
                }
                "shadow" => {
                    sc.shadows.retain(|s| format!("{}-{}", s.top, s.tip) != name && s.top != name && s.group.as_deref() != Some(name));
                }
                "curve" => {
                    sc.curves.retain(|c| c.name.as_deref() != Some(name));
                }
                "bay" => {
                    sc.bays.retain(|b| b.name.as_deref() != Some(name));
                }
                "plane" => {
                    sc.planes.retain(|p| p.name.as_deref() != Some(name) && p.through != name);
                }
                "level" => {
                    sc.level.shift_remove(name);
                }
                "bar" => sc.bars.retain(|b| b.name.as_deref() != Some(name) && format!("{}-{}", b.a, b.b) != name && format!("{} to {}", b.a, b.b) != name),
                "rect" => sc.rects.retain(|r| r.name.as_deref() != Some(name)),
                "coplanar" => sc.coplanar.retain(|c| c.name.as_deref() != Some(name)),
                "measure" => sc.measures.retain(|m| m.label() != name),
                _ => return Err("rm kinds: point, pick, view, circle, cylinder, shadow, curve, bay, plane, level, bar, rect, coplanar, measure".into()),
            }
            Ok(format!("removed {kind} {name}"))
        }
        "note" => {
            sc.note = Some(a.pos[1..].join(" "));
            Ok("note".into())
        }
        _ => Err(format!("unknown command \"{cmd}\" (sight help)")),
    }
}

fn solve_and_save(ctx: &Ctx, path: &str, sc: &mut Scene, changed: Option<String>) -> R<Value> {
    if let Some(c) = &changed {
        let st = sc.state.get_or_insert_with(Default::default);
        st.journal.push(c.clone());
    }
    if ctx.no_solve {
        save(path, sc)?;
        return Ok(json!({ "ok": true, "saved": path, "changed": changed }));
    }
    let sizes = match sizes(sc, path) {
        Ok(s) => s,
        Err(e) => {
            save(path, sc)?;
            return Ok(json!({ "ok": false, "saved": path, "changed": changed, "waiting": e, "next": next_step(ctx, sc, path, None) }));
        }
    };
    let (solved, snapped) = crate::snap::auto(sc, path);
    match solve::report(&solved, &sizes, &ctx.priors, ctx.full) {
        Ok(rep) => {
            sc.state = Some(rep.state);
            save(path, sc)?;
            let mut out = rep.json;
            if let Some(s) = snapped {
                out["snapped"] = s;
            }
            if let Some(c) = changed {
                out["changed"] = json!(c);
            }
            out["next"] = json!(next_step(ctx, sc, path, Some(&sizes)));
            Ok(out)
        }
        Err(e) => {
            save(path, sc)?;
            Ok(json!({ "ok": false, "saved": path, "changed": changed, "waiting": e, "next": next_step(ctx, sc, path, None) }))
        }
    }
}

pub fn next_step(ctx: &Ctx, sc: &Scene, path: &str, sizes: Option<&IndexMap<String, [f64; 2]>>) -> String {
    let Some(v0) = sc.views.keys().next() else {
        return format!("add a frame: sight view {path} a --frame <png|jpg>");
    };
    let picked = sc.points.values().filter(|e| e.keys().any(|k| sc.views.contains_key(k))).count();
    if picked == 0 {
        return format!("see the frame with a pixel grid, then pick: sight look {path} {v0}");
    }
    let scaled = !sc.bars.is_empty()
        || !sc.rects.is_empty()
        || sc.circles.values().any(|c| c.diameter.is_some())
        || sc.cylinders.values().any(|c| c.diameter.is_some())
        || !sc.control.is_empty();
    if !scaled {
        return format!("give a scale, a known length between two picked points: sight bar {path} A B <meters|object.dim> (sight priors lists objects of published size)");
    }
    if sc.measures.is_empty() {
        return format!("say what to measure: sight measure {path} distance A B (or rise, plan, z, diameter, angle)");
    }
    let Some(sizes) = sizes else {
        return format!("fix what \"waiting\" says, or see the frame: sight look {path} {v0}");
    };
    match solve::next(sc, sizes, &ctx.priors, None, path, 1) {
        Ok(v) => match v["next"].get(0) {
            Some(a) => format!("{} : {}", a["do"].as_str().unwrap_or(""), a["cmd"].as_str().unwrap_or("")),
            None => format!("sight explain {path}"),
        },
        Err(_) => format!("sight explain {path}"),
    }
}

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub fn run(argv: Vec<String>) -> R<Value> {
    if matches!(argv.first().map(|s| s.as_str()), Some("--version" | "-V" | "version")) {
        println!("sight {VERSION}");
        return Ok(Value::Null);
    }
    if argv.iter().any(|s| s == "--help" || s == "-h") {
        print!("{HELP}");
        return Ok(Value::Null);
    }
    let a = parse(&argv);
    let pri: Vec<String> = argv.windows(2).filter(|w| w[0] == "--priors").map(|w| w[1].clone()).collect();
    let ctx = Ctx { priors: Priors::load(&pri)?, no_solve: a.flags.contains_key("no-solve"), pretty: a.flags.contains_key("pretty"), full: a.flags.contains_key("full") };
    let cmd = a.pos.first().map(|s| s.as_str()).unwrap_or("help");
    let r = match cmd {
        "help" | "-h" => {
            print!("{HELP}");
            return Ok(Value::Null);
        }
        "priors" => {
            let q = a.pos.get(1).map(|s| s.to_lowercase());
            let list: Vec<Value> = ctx
                .priors
                .objects
                .iter()
                .filter(|(id, o)| {
                    q.as_ref().map_or(true, |q| {
                        id.contains(q.as_str())
                            || o.name.as_deref().unwrap_or("").to_lowercase().contains(q.as_str())
                            || o.category.as_deref().unwrap_or("").to_lowercase().contains(q.as_str())
                    })
                })
                .map(|(id, o)| json!({ "id": id, "category": o.category, "name": o.name, "dims": o.all_dims(), "sigma": o.sigma, "basis": o.basis, "source": o.source }))
                .collect();
            json!({ "ok": true, "count": list.len(), "priors": list, "use": "bar A B <id>.<dim>, e.g. bar a b container-20.length or pickup-f150-supercrew-55.wheelbase" })
        }
        "init" => {
            let path = a.need(1, "scene path")?;
            if Path::new(path).exists() {
                return Err(format!("{path} exists"));
            }
            let snap = match a.get("snap") {
                Some(s) => Some(crate::snap::SnapMode::parse(s)? != crate::snap::SnapMode::Off),
                None => None,
            };
            let sc = Scene { version: Some(1), click_px: a.f("click")?, snap, note: a.get("note").map(String::from), ..Default::default() };
            save(path, &sc)?;
            json!({ "ok": true, "saved": path, "next": format!("sight view {path} a --frame <png>") })
        }
        "solve" => {
            let path = a.need(1, "scene path")?.to_string();
            let mut sc = load(&path)?;
            let raw: Option<Value> = std::fs::read_to_string(&path).ok().and_then(|t| serde_json::from_str(crate::priors::strip_bom(&t)).ok());
            if a.flags.contains_key("dry") || raw.as_ref().map_or(false, crate::points::is_points_file) {
                let sizes = sizes(&sc, &path)?;
                let (solved, snapped) = crate::snap::auto(&sc, &path);
                let mut out = solve::report(&solved, &sizes, &ctx.priors, ctx.full)?.json;
                if let Some(s) = snapped {
                    out["snapped"] = s;
                }
                out
            } else {
                solve_and_save(&ctx, &path, &mut sc, None)?
            }
        }
        "explain" => {
            let path = a.need(1, "scene path")?;
            let sc = crate::snap::auto(&load(path)?, path).0;
            solve::explain(&sc, &sizes(&sc, path)?, &ctx.priors, a.pos.get(2).map(|s| s.as_str()))?
        }
        "next" => {
            let path = a.need(1, "scene path")?;
            let sc = crate::snap::auto(&load(path)?, path).0;
            let top = a.f("top")?.unwrap_or(5.0) as usize;
            solve::next(&sc, &sizes(&sc, path)?, &ctx.priors, a.pos.get(2).map(|s| s.as_str()), path, top)?
        }
        "batch" => {
            let path = a.need(1, "scene path")?.to_string();
            let src = a.need(2, "file or -")?;
            let text = if src == "-" {
                let mut s = String::new();
                std::io::Read::read_to_string(&mut std::io::stdin(), &mut s).map_err(|e| e.to_string())?;
                s
            } else {
                let raw = std::fs::read_to_string(src).map_err(|e| format!("{src}: {e}"))?;
                crate::priors::strip_bom(&raw).to_string()
            };
            let mut sc = if Path::new(&path).exists() { load(&path)? } else { Scene { version: Some(1), ..Default::default() } };
            let mut done = vec![];
            for (i, line) in text.lines().enumerate() {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let words = split_words(line);
                let la = parse(&words);
                let msg = apply(&mut sc, &la).map_err(|e| format!("line {}: {e}", i + 1))?;
                done.push(msg);
            }
            let n = done.len();
            solve_and_save(&ctx, &path, &mut sc, Some(format!("batch of {n}")))?
        }
        "auto" => {
            let args = crate::auto::parse_args(&a.flags)?;
            let mut out = crate::auto::run(&args)?;
            if a.flags.contains_key("tiles") {
                crate::auto::write_tiles(&args.out, &mut out);
            }
            out
        }
        "bench" => crate::bench::run(&argv[1..])?,
        "mesh" => crate::mesh::run_cli(a.need(1, "cloud .ply")?, &a.flags)?,
        "cad" => crate::cad::run(&crate::cad::parse_args(&a.pos, &a.flags, &argv)?)?,
        "tile" => crate::tiles::tile(&crate::tiles::parse_args(&a.flags)?)?,
        "eval" => crate::eval::run(&a.pos[1..], &ctx.priors)?,
        "eval-points" => crate::eval::points_case(a.need(1, "case file")?, &ctx.priors)?,
        "import" => {
            let (src, dst) = (a.need(1, "points file")?, a.need(2, "scene path")?);
            if Path::new(dst).exists() {
                return Err(format!("{dst} exists"));
            }
            let mut sc = load(src)?;
            if let Some(f) = sc.views.get_mut("a").and_then(|v| v.frame.as_mut()) {
                let base = Path::new(src).parent().map(Path::to_path_buf).unwrap_or_default();
                if !Path::new(f.as_str()).is_absolute() {
                    *f = base.join(&f).to_string_lossy().into_owned();
                }
            }
            save(dst, &sc)?;
            json!({ "ok": true, "saved": dst, "next": format!("sight solve {dst}") })
        }
        "snap" => crate::snap::run(&a, &ctx)?,
        "edge-pair" => {
            let target = a.need(1, "scene or frame")?.to_string();
            let lower = target.to_lowercase();
            let is_img = [".png", ".jpg", ".jpeg"].iter().any(|e| lower.ends_with(e));
            let (mut sc, view, rest) = if is_img {
                let mut sc = Scene::default();
                sc.views.insert("a".into(), ViewSpec { frame: Some(target.clone()), ..Default::default() });
                (sc, "a".to_string(), 2)
            } else {
                let sc = load(&target)?;
                match a.pos.get(2) {
                    Some(v) if sc.views.contains_key(v) => (sc, v.clone(), 3),
                    _ => {
                        let v = sc.views.keys().next().cloned().ok_or_else(|| format!("the scene has no views: sight view {target} a --frame <png|jpg>"))?;
                        (sc, v, 2)
                    }
                }
            };
            let tok_a = a.need(rest, "first edge point or X,Y")?.to_string();
            let tok_b = a.need(rest + 1, "second edge point or X,Y")?.to_string();
            let resolve_pt = |tok: &str| -> R<(Option<String>, [f64; 2])> {
                if let Ok(q) = xy(tok) {
                    Ok((None, q))
                } else if let Some(q) = sc.point_pixel(tok, &view) {
                    Ok((Some(tok.to_string()), q))
                } else {
                    Err(format!("\"{tok}\" is neither X,Y nor a point picked in view \"{view}\""))
                }
            };
            let (name_a, p0) = resolve_pt(&tok_a)?;
            let (name_b, p1) = resolve_pt(&tok_b)?;
            let frame = if is_img { target.clone() } else { crate::look::frame_path(&sc, &target, &view)? };
            let img = crate::image::load(&frame)?;
            let along_px = a.f("along")?.unwrap_or(140.0);
            let search_px = a.f("r")?.unwrap_or(6.0);
            let pol = match a.get("polarity") {
                Some(s) => crate::edge_pair::EdgePolarity::parse(s)?,
                None => crate::edge_pair::EdgePolarity::Auto,
            };
            let fit = crate::edge_pair::edge_pair_from_bar(&img, p0, p1, along_px, search_px, pol)?;
            let mid_a = [0.5 * (fit.edge_a[0][0] + fit.edge_a[1][0]), 0.5 * (fit.edge_a[0][1] + fit.edge_a[1][1])];
            let mid_b = [0.5 * (fit.edge_b[0][0] + fit.edge_b[1][0]), 0.5 * (fit.edge_b[0][1] + fit.edge_b[1][1])];
            let r3 = |x: f64| (x * 1000.0).round() / 1000.0;
            let r2p = |p: [f64; 2]| [(p[0] * 100.0).round() / 100.0, (p[1] * 100.0).round() / 100.0];
            let mut out = json!({
                "ok": true,
                "view": view,
                "separationPx": r3(fit.separation_px),
                "sigmaPx": r3(fit.sigma_px),
                "rmsPx": r3(fit.rms_px),
                "angleDeg": (fit.angle_rad * crate::geom::RAD * 100.0).round() / 100.0,
                "polarity": fit.polarity.as_str(),
                "pointA": r2p(mid_a),
                "pointB": r2p(mid_b),
                "edgeA": [r2p(fit.edge_a[0]), r2p(fit.edge_a[1])],
                "edgeB": [r2p(fit.edge_b[0]), r2p(fit.edge_b[1])],
                "inliersA": fit.inliers_a,
                "inliersB": fit.inliers_b,
            });
            if a.flags.contains_key("apply") {
                let (Some(na), Some(nb)) = (name_a, name_b) else {
                    return Err("--apply requires two named scene points (not raw X,Y)".into());
                };
                let sigma_each = (fit.sigma_px / std::f64::consts::SQRT_2).max(0.01);
                for (nm, original, mid, key) in [(&na, p0, mid_a, "pointA"), (&nb, p1, mid_b, "pointB")] {
                    let pick = EdgePick::from_fit(original, mid, fit.normal, sigma_each);
                    let e = sc.points.entry(nm.clone()).or_default();
                    e.insert(view.clone(), json!(pick));
                    out[key] = json!(r2p(pick.xy));
                }
                out["applied"] = json!([format!("{na}@{view}"), format!("{nb}@{view}")]);
                out["solve"] = solve_and_save(&ctx, &target, &mut sc, Some(format!("edge-pair {na}-{nb}")))?;
            }
            out
        }
        "look" => {
            let target = a.need(1, "scene or frame")?.to_string();
            let lower = target.to_lowercase();
            let is_img = [".png", ".jpg", ".jpeg"].iter().any(|e| lower.ends_with(e));
            let (sc, path, view, rest) = if is_img {
                let abs = std::fs::canonicalize(&target).map_err(|e| format!("{target}: {e}"))?.to_string_lossy().trim_start_matches(r"\\?\").to_string();
                let mut sc = Scene::default();
                sc.views.insert("a".into(), ViewSpec { frame: Some(abs), ..Default::default() });
                (sc, target.clone(), "a".to_string(), 2)
            } else {
                let sc = load(&target)?;
                let v = a.pos.get(2).cloned().or_else(|| sc.views.keys().next().cloned()).ok_or("the scene has no views: sight view <scene> a --frame <png|jpg>")?;
                (sc, target.clone(), v, 3)
            };
            if a.flags.contains_key("svg") {
                let solved = if !is_img {
                    sizes(&sc, &path).ok().and_then(|sz| {
                        let s = crate::snap::auto(&sc, &path).0;
                        solve::report(&s, &sz, &ctx.priors, true).ok().map(|r| r.json)
                    })
                } else {
                    None
                };
                crate::look::write_svg_if_requested(&sc, &path, &view, solved.as_ref(), &a)?.unwrap()
            } else {
                let want_plate = a.flags.contains_key("plate") || a.pos.len() > rest + 1;
                if want_plate {
                    let mut targets: Vec<(String, [f64; 2])> = vec![];
                    for tok in &a.pos[rest..] {
                        if let Ok(q) = xy(tok) {
                            targets.push((format!("{:.0},{:.0}", q[0], q[1]), q));
                        } else if let Some(q) = sc.point_pixel(tok, &view) {
                            targets.push((tok.clone(), q));
                        } else {
                            return Err(format!("\"{tok}\" is neither X,Y nor a point picked in view \"{view}\""));
                        }
                    }
                    if targets.is_empty() {
                        for nm in sc.points.keys() {
                            if let Some(q) = sc.point_pixel(nm, &view) {
                                targets.push((nm.clone(), q));
                            }
                        }
                    }
                    crate::look::look_plate(&sc, &path, &view, &targets, a.f("r")?.unwrap_or(28.0), a.get("out"))?
                } else {
                    let at = match a.pos.get(rest) {
                        None => None,
                        Some(tok) => match xy(tok) {
                            Ok(q) => Some(q),
                            Err(_) => Some(sc.point_pixel(tok, &view).ok_or_else(|| format!("\"{tok}\" is neither X,Y nor a point in view \"{view}\""))?),
                        },
                    };
                    crate::look::look(&sc, &path, &view, at, a.f("r")?, a.get("out"))?
                }
            }
        }
        "overlay" => {
            let path = a.need(1, "scene path")?;
            let sc = load(path)?;
            let view = a.pos.get(2).cloned().or_else(|| sc.views.keys().next().cloned()).ok_or("scene has no views")?;
            if a.flags.contains_key("svg") {
                let solved = sizes(&sc, path).ok().and_then(|sz| {
                    let s = crate::snap::auto(&sc, path).0;
                    solve::report(&s, &sz, &ctx.priors, true).ok().map(|r| r.json)
                });
                let svg_res = crate::look::write_svg_if_requested(&sc, path, &view, solved.as_ref(), &a)?.unwrap();
                if a.get("out").is_some() {
                    let mut png_res = crate::look::overlay(&sc, path, &view, &ctx.priors, a.get("out"), a.f("vec-scale")?)?;
                    png_res["svg"] = svg_res;
                    png_res
                } else {
                    svg_res
                }
            } else {
                crate::look::overlay(&sc, path, &view, &ctx.priors, a.get("out"), a.f("vec-scale")?)?
            }
        }
        "rectify" => {
            let path = a.need(1, "scene path")?;
            let view = a.need(2, "view")?;
            let plane = a.need(3, "plane name or A,B,C")?;
            let sc = load(path)?;
            let units = a.get("units").unwrap_or("both");
            crate::look::rectify(&sc, path, view, plane, &ctx.priors, a.f("ppm")?, a.f("pad")?, units, a.get("out"))?
        }
        "ortho" => {
            let path = a.need(1, "scene path")?;
            let sc = load(path)?;
            let view = a.pos.get(2).cloned().or_else(|| sc.views.keys().next().cloned()).ok_or("scene has no views")?;
            let units = a.get("units").unwrap_or("both");
            crate::look::ortho(&sc, path, &view, &ctx.priors, a.f("z")?, a.get("level"), a.f("ppm")?, a.f("pad")?, units, a.get("out"))?
        }
        "connect" => {
            let path = a.need(1, "scene path")?.to_string();
            let mut sc = load(&path)?;
            let pair = match (a.pos.get(2), a.pos.get(3)) {
                (Some(va), Some(vb)) => Some((va.as_str(), vb.as_str())),
                _ => None,
            };
            let wide = a.flags.contains_key("wide");
            let max_ties = a.f("max-ties")?.unwrap_or(24.0) as usize;
            let prefix = a.get("prefix").unwrap_or("tie");
            let apply_flag = a.flags.contains_key("apply");
            let mut res = crate::connect::connect_scene(&mut sc, &path, pair, wide, max_ties, prefix, apply_flag)?;
            if apply_flag {
                let srep = solve_and_save(&ctx, &path, &mut sc, Some("connect".into()))?;
                res["solve"] = srep;
            }
            res
        }
        "validate" => {
            let path = a.need(1, "scene path")?;
            let sc = load(path)?;
            crate::connect::validate_scene_correspondences(&sc).to_json()
        }
        "predict" => {
            let path = a.need(1, "scene path")?.to_string();
            let mut sc = load(&path)?;
            let target_v = a.pos.get(2).map(|s| s.as_str());
            let preds = crate::connect::predict_correspondences(&sc, &path, target_v)?;
            let apply_flag = a.flags.contains_key("apply");
            let mut added = vec![];
            if apply_flag {
                for p in &preds {
                    if p.confident {
                        let e = sc.points.entry(p.point.clone()).or_default();
                        e.insert(p.view.clone(), json!([(p.at[0] * 100.0).round() / 100.0, (p.at[1] * 100.0).round() / 100.0]));
                        added.push(format!("{}@{}", p.point, p.view));
                    }
                }
            }
            let mut out = json!({
                "ok": true,
                "count": preds.len(),
                "applied": added,
                "predictions": preds.iter().map(|p| json!({
                    "point": p.point,
                    "view": p.view,
                    "at": [(p.at[0] * 100.0).round() / 100.0, (p.at[1] * 100.0).round() / 100.0],
                    "initial": [(p.initial[0] * 100.0).round() / 100.0, (p.initial[1] * 100.0).round() / 100.0],
                    "method": p.method,
                    "zncc": p.zncc.map(|z| (z * 1000.0).round() / 1000.0),
                    "sigmaPx": p.sigma_px.map(|s| (s * 100.0).round() / 100.0),
                    "confident": p.confident,
                })).collect::<Vec<_>>(),
            });
            if apply_flag && !added.is_empty() {
                out["solve"] = solve_and_save(&ctx, &path, &mut sc, Some(format!("predicted {}", added.len())))?;
            }
            out
        }
        _ => {
            let path = a.need(1, "scene path")?.to_string();
            let mut sc = if Path::new(&path).exists() { load(&path)? } else { return Err(format!("{path}: no such scene (sight init {path})")) };
            let mut rest = a.pos.clone();
            rest.remove(1);
            let la = Args { pos: rest, flags: a.flags.clone() };
            let msg = apply(&mut sc, &la)?;
            solve_and_save(&ctx, &path, &mut sc, Some(msg))?
        }
    };
    emit(&ctx, &r);
    Ok(Value::Null)
}

pub fn split_words(s: &str) -> Vec<String> {
    let mut out = vec![];
    let mut cur = String::new();
    let mut q = false;
    for ch in s.chars() {
        match ch {
            '"' => q = !q,
            c if c.is_whitespace() && !q => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}
