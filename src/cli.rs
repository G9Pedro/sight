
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

  sight init <scene>                                  new empty scene
  sight view <scene> <name> --frame <png|jpg>          add or change a view
        [--size W,H] [--fov DEG [--fov-sigma DEG]] [--range M [--range-sigma LN]]
        [--tilt DEG --tilt-sigma DEG] [--lens <other view>] [--up X1,Y1,X2,Y2] [--video URL --t S]
  sight pick <scene> <point>@<view>=X,Y ...           pick points (X,Y in frame pixels); =- removes
        [--sigma PX]                                   pick precision (default 1.5 px, clickPx)
        every solve snaps picks within 6 px of a clear corner onto it; the scene keeps them as picked.
        "snap": false on a point, or on the scene, solves them as picked
  sight circle <scene> <name> <view> X,Y X,Y ...       a level circle's rim (6+ points, round >180 deg)
        [--diameter M|OBJECT.diameter] [--sigma M]
  sight bar <scene> A B <M|OBJECT.DIM> [--sigma M]     a known length (scale). OBJECT from `sight priors`
  sight level <scene> <group> P... [--z M --z-sigma M] points at one height (first group is the datum)
  sight vertical <scene> A B                           B straight above A
  sight right <scene> A B C                            right angle at B, in plan
  sight parallel <scene> A B C D [--sigma DEG]         AB parallel to CD, in plan
  sight equal <scene> A B C D [--sigma M]              |AB| = |CD|
  sight plane <scene> <through> <along1> <along2> P... vertical plane (a wall) through points
  sight horizon <scene> <view> X,Y X,Y ...             the sea-level or flat horizon
  sight measure <scene> <kind> A [B [C]] [--name N] [--truth M]
        kinds: distance, plan, rise, z, x, y, diameter, angle
  sight rm <scene> <point|pick|view|circle|bar|level|measure> <name>   (pick: point@view)
  sight solve <scene> [--full]                         solve and print (--full adds points, bars)
  sight explain <scene> [measure]                      what sets each error, share by share
  sight next <scene> [measure] [--top N]               actions ranked by predicted error drop
  sight batch <scene> <file|->                         many commands (one per line, without
                                                       "sight <scene>"), one solve at the end
  sight priors [query]                                 objects of published size
  sight eval <case.json>...                            check measures against known truth
  sight eval-points <case.json>                        measure a points file case blind: checks in order, value or lngLat, errorM
  sight auto --input <dir> --out <dir>                 automatic reconstruction: frames (and masks, intrinsics,
        [--requests <file>] [--footprints <file>]      footprints, measurement requests) in, result.json with
        [--masks <dir>] [--intrinsics <file>]          cameras, elements, dimensions with errorM and geometry out
        [--video <file>] [--max-frames N] [--mesh]     --mesh also writes mesh.glb, a coloured surface mesh
  sight mesh <cloud.ply> --out <mesh.glb|.ply|.stl|.obj>   surface mesh from an oriented coloured point cloud
        [--voxel SIZE | --depth N] [--target-tris N]   (x y z nx ny nz + rgb, as dense.ply): resolution from point
        [--density N] [--trim N] [--levels N]          density unless given (--density points per voxel); faces
        [--min-component N]                            under --trim points per voxel go, so unobserved regions stay
                                                       open; --levels coarser passes cover sparse areas; components
                                                       under --min-component triangles are dropped as floaters
  sight version | sight --version                     print the version

Global flags: --priors <file> (more known objects; repeatable), --no-solve, --pretty.

Getting a good number:
  1. Scale: a bar on an object of published size, both ends at one height, across the view.
  2. Tilt and lens: a level circle (tank top, ring) picked round >180 deg, the horizon, a rectangle
     with both sides as bars plus `right`, or a known --fov / --tilt. Warnings TILT NOT FIXED and
     LENS NOT FIXED say what is missing.
  3. More views from 15+ degrees aside fix depth and heights. Picks need the same feature in each.
  4. Read errorM as given. `explain` names the dominant source; `next` says what to add.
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
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    let inner = v.get("scene").or_else(|| v.get("bundle")).or_else(|| v.get("points").filter(|p| p.is_object() && v.get("views").is_none())).filter(|x| x.is_object()).cloned().unwrap_or(v);
    if crate::points::is_points_file(&inner) {
        return crate::points::to_scene(&inner).map_err(|e| format!("{path}: {e}"));
    }
    serde_json::from_value(inner).map_err(|e| format!("{path}: {e}"))
}

pub fn save(path: &str, sc: &Scene) -> R<()> {
    let old: Option<Value> = std::fs::read_to_string(path).ok().and_then(|t| serde_json::from_str(&t).ok());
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
const SWITCHES: &[&str] = &["no-solve", "pretty", "full", "rm", "dry", "mesh"];
pub fn parse(args: &[String]) -> Args {
    let mut pos = vec![];
    let mut flags = IndexMap::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if let Some(k) = a.strip_prefix("--") {
            if let Some((k, v)) = k.split_once('=') {
                flags.insert(k.to_string(), Some(v.to_string()));
            } else if SWITCHES.contains(&k) || i + 1 >= args.len() {
                flags.insert(k.to_string(), None);
            } else {
                flags.insert(k.to_string(), Some(args[i + 1].clone()));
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
                n += 1;
            }
            Ok(format!("{n} picks"))
        }
        "circle" => {
            let name = a.need(1, "circle name")?.to_string();
            let view = a.need(2, "view")?.to_string();
            let pts: Vec<[f64; 2]> = a.pos[3..].iter().map(|s| xy(s)).collect::<R<_>>()?;
            let c = sc.circles.entry(name.clone()).or_insert(CircleSpec { rim: IndexMap::new(), diameter: None, sigma: None });
            if !pts.is_empty() {
                c.rim.insert(view, pts);
            }
            if let Some(d) = a.get("diameter") {
                c.diameter = Some(length_value(d));
            }
            if let Some(s) = a.f("sigma")? {
                c.sigma = Some(s);
            }
            Ok(format!("circle {name}"))
        }
        "bar" => {
            let (x, y, l) = (a.need(1, "A")?, a.need(2, "B")?, a.need(3, "length (meters or OBJECT.DIM)")?);
            sc.bars.retain(|b| !((b.a == x && b.b == y) || (b.a == y && b.b == x)));
            sc.bars.push(BarSpec { name: a.get("name").map(String::from), a: x.into(), b: y.into(), length: length_value(l), sigma: a.f("sigma")? });
            Ok(format!("bar {x}-{y}"))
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
            sc.right_angles.push([a.need(1, "A")?.into(), a.need(2, "B")?.into(), a.need(3, "C")?.into()]);
            Ok("right angle".into())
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
                "level" => {
                    sc.level.shift_remove(name);
                }
                "bar" => sc.bars.retain(|b| b.name.as_deref() != Some(name) && format!("{}-{}", b.a, b.b) != name && format!("{} to {}", b.a, b.b) != name),
                "measure" => sc.measures.retain(|m| m.label() != name),
                _ => return Err("rm kinds: point, pick, view, circle, level, bar, measure".into()),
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
    let scaled = !sc.bars.is_empty() || sc.circles.values().any(|c| c.diameter.is_some()) || !sc.control.is_empty();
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
                .filter(|(id, o)| q.as_ref().map_or(true, |q| id.contains(q.as_str()) || o.name.as_deref().unwrap_or("").to_lowercase().contains(q.as_str())))
                .map(|(id, o)| {
                    let mut dims = serde_json::Map::new();
                    for (k, v) in [("length", o.length), ("width", o.width), ("height", o.height), ("diameter", o.diameter)] {
                        if let Some(v) = v {
                            dims.insert(k.into(), json!(v));
                        }
                    }
                    json!({ "id": id, "name": o.name, "dims": dims, "sigma": o.sigma, "basis": o.basis, "source": o.source })
                })
                .collect();
            json!({ "ok": true, "priors": list, "use": "bar A B <id>.<dim>, e.g. bar a b trailer-53.length" })
        }
        "init" => {
            let path = a.need(1, "scene path")?;
            if Path::new(path).exists() {
                return Err(format!("{path} exists"));
            }
            let sc = Scene { version: Some(1), click_px: a.f("click")?, note: a.get("note").map(String::from), ..Default::default() };
            save(path, &sc)?;
            json!({ "ok": true, "saved": path, "next": format!("sight view {path} a --frame <png>") })
        }
        "solve" => {
            let path = a.need(1, "scene path")?.to_string();
            let mut sc = load(&path)?;
            let raw: Option<Value> = std::fs::read_to_string(&path).ok().and_then(|t| serde_json::from_str(&t).ok());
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
                std::fs::read_to_string(src).map_err(|e| format!("{src}: {e}"))?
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
        "auto" => crate::auto::run(&crate::auto::parse_args(&a.flags)?)?,
        "mesh" => crate::mesh::run_cli(a.need(1, "cloud .ply")?, &a.flags)?,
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
            let at = a.pos.get(rest).map(|s| xy(s)).transpose()?;
            crate::look::look(&sc, &path, &view, at, a.f("r")?, a.get("out"))?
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
