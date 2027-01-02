use crate::json::IndexMap;
use crate::json::{json, Value};
use crate::priors::Priors;
use crate::scene::*;
use crate::solve;
use std::path::Path;

use crate::error::Result as R;

pub struct Ctx {
    pub priors: Priors,
    pub no_solve: bool,
    pub pretty: bool,
    pub full: bool,
}

fn xy(s: &str) -> R<[f64; 2]> {
    let (a, b) = s.split_once(',').ok_or_else(|| format!("\"{s}\": give X,Y"))?;
    Ok([num(a.trim())?, num(b.trim())?])
}
fn num(s: &str) -> R<f64> {
    s.parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("\"{s}\" is not a finite number").into())
}

impl Args {
    fn get(&self, k: &str) -> Option<&str> {
        self.flags.get(k).and_then(|v| v.as_deref())
    }
    fn f(&self, k: &str) -> R<Option<f64>> {
        self.get(k).map(num).transpose()
    }
    fn count(&self, key: &str, default: usize) -> R<usize> {
        match self.flags.get(key) {
            None => Ok(default),
            Some(raw) => raw
                .as_deref()
                .and_then(|x| x.parse().ok())
                .ok_or_else(|| format!("--{key} needs a nonnegative integer").into()),
        }
    }
    fn need(&self, i: usize, what: &str) -> R<&str> {
        self.pos.get(i).map(String::as_str).ok_or_else(|| format!("missing {what}").into())
    }
}

mod args;
mod edit;
mod help;
mod model;
mod outcome;
mod process;
mod shared;
mod storage;
mod views;
pub use args::{parse, Args};
pub(crate) use edit::batch;
pub use edit::{apply, split_words};
pub use help::HELP;
pub use outcome::{exit_code, Execution, Failure, FailureKind, Outcome};
pub use process::{run, run_typed};
pub(crate) use shared::{prior_list, run_auto};
use storage::solve_and_save;
pub use storage::{load, next_step, save, sizes};
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub fn exec_value(argv: Vec<String>, ctx: &Ctx) -> R<Value> {
    dispatch(parse(&argv), &argv, ctx).map_err(Into::into)
}

fn dispatch(a: Args, argv: &[String], ctx: &Ctx) -> Result<Value, FailureKind> {
    if let Some(dev) = a.get("device") {
        crate::gpu::set_device_preference(dev)?;
    }
    let cmd = a.pos.first().map(|s| s.as_str()).unwrap_or("help");
    let r = match cmd {
        "prove" | "capture" | "motion" | "edge-cad" => {
            let path = a.need(1, "request.json or - for stdin")?;
            let raw = if path == "-" {
                std::io::read_to_string(std::io::stdin()).map_err(crate::Error::from)?
            } else {
                std::fs::read_to_string(path).map_err(|e| crate::Error::io(path, e))?
            };
            crate::kernel::dispatch(cmd, crate::json::from_str(crate::priors::strip_bom(&raw))?)?
        }
        "doctor" => crate::inspect::doctor(&ctx.priors),
        "schema" => crate::inspect::schema_json(a.pos.get(1).map(|s| s.as_str()))?,
        "guide" => crate::inspect::guide(a.pos.get(1).map(|s| s.as_str()), a.flags.contains_key("md")),
        "inspect" => crate::inspect::inspect_path(a.need(1, "path to inspect")?, ctx)?,
        "render" => crate::render::run(&crate::render::parse_args(&a.pos, &a.flags)?)?,
        "query" => crate::query::run(&a.pos, &a.flags, &ctx.priors)?,
        "report" => crate::report::run(&crate::report::parse_args(&a.pos, &a.flags)?)?,
        "splat" => crate::splat::run(&crate::splat::parse_args(&a.pos, &a.flags)?)?,
        "map" => crate::geomap::run_map(&a.pos, &a.flags)?,
        "model" => crate::geomap::run_model(&a.pos, &a.flags)?,
        "gpu-bench" => {
            let n = a.count("n", 2048)?;
            match crate::gpu::GpuContext::global() {
                Some(gpu) => gpu.benchmark_matcher(n.clamp(128, 8192))?,
                None => {
                    json!({ "ok": false, "error": "no GPU available (or --device cpu set)", "gpu": crate::gpu::GpuContext::probe_status() })
                }
            }
        }
        "priors" => prior_list(ctx, a.pos.get(1).map(String::as_str)),
        "init" => {
            let path = a.need(1, "scene path")?;
            if Path::new(path).exists() {
                return Err(format!("{path} exists").into());
            }
            let snap = match a.get("snap") {
                Some(s) => Some(crate::snap::SnapMode::parse(s)? != crate::snap::SnapMode::Off),
                None => None,
            };
            let sc = Scene {
                version: Some(1),
                click_px: a.f("click")?,
                snap,
                note: a.get("note").map(String::from),
                ..Default::default()
            };
            save(path, &sc)?;
            json!({ "ok": true, "saved": path, "next": format!("sight view {path} a --frame <png>") })
        }
        "solve" => {
            let path = a.need(1, "scene path")?.to_string();
            let (mut sc, imported) = storage::read_scene(&path)?;
            model::apply_flag(&mut sc, &path, &a)?;
            if a.flags.contains_key("dry") || imported {
                let sizes = sizes(&sc, &path)?;
                let (solved, snapped) = crate::snap::auto(&sc, &path);
                let mut out = solve::report(&solved, &sizes, &ctx.priors, ctx.full)?.json;
                if let Some(s) = snapped {
                    out["snapped"] = s;
                }
                out
            } else {
                solve_and_save(ctx, &path, &mut sc, None)?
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
            let top = a.count("top", 5)?;
            solve::next(&sc, &sizes(&sc, path)?, &ctx.priors, a.pos.get(2).map(|s| s.as_str()), path, top)?
        }
        "batch" => {
            let path = a.need(1, "scene path")?.to_string();
            let src = a.need(2, "file or -")?;
            let text = if src == "-" {
                let mut s = String::new();
                std::io::Read::read_to_string(&mut std::io::stdin(), &mut s).map_err(crate::Error::from)?;
                s
            } else {
                let raw = std::fs::read_to_string(src).map_err(|e| format!("{src}: {e}"))?;
                crate::priors::strip_bom(&raw).to_string()
            };
            batch(ctx, &path, &text)?
        }
        "auto" => run_auto(&a.flags, a.videos)?,
        "register" => crate::fusion::control::register_file(a.need(1, "model.json")?, &a.flags)?,
        "grab" => crate::ingest::run_grab_cli(a.need(1, "local video file")?, &a.flags)?,
        "bench" => crate::bench::run(&argv[1..])?,
        "mesh" => crate::mesh::run_cli(a.need(1, "cloud .ply")?, &a.flags)?,
        "cad" => crate::cad::run(&crate::cad::parse_args(&a.pos, &a.flags, argv)?)?,
        "tile" => crate::tiles::tile(&crate::tiles::parse_args(&a.flags)?)?,
        "eval" => crate::eval::run(&a.pos[1..], &ctx.priors)?,
        "eval-points" => crate::eval::points_case(a.need(1, "case file")?, &ctx.priors)?,
        "import" => {
            let (src, dst) = (a.need(1, "points file")?, a.need(2, "scene path")?);
            if Path::new(dst).exists() {
                return Err(format!("{dst} exists").into());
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
        "snap" => crate::snap::run(&a, ctx)?,
        "edge-pair" | "look" | "overlay" | "rectify" | "ortho" => views::run(cmd, &a, ctx)?,
        "connect" => {
            let path = a.need(1, "scene path")?.to_string();
            let mut sc = load(&path)?;
            let pair = match (a.pos.get(2), a.pos.get(3)) {
                (Some(va), Some(vb)) => Some((va.as_str(), vb.as_str())),
                _ => None,
            };
            let wide = a.flags.contains_key("wide");
            let max_ties = a.count("max-ties", 24)?;
            let prefix = a.get("prefix").unwrap_or("tie");
            let apply_flag = a.flags.contains_key("apply");
            let mut res =
                crate::connect::connect_scene(&mut sc, &path, pair, wide, max_ties, prefix, apply_flag)?;
            if apply_flag {
                let srep = solve_and_save(ctx, &path, &mut sc, Some("connect".into()))?;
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
                        e.insert(
                            p.view.clone(),
                            json!([(p.at[0] * 100.0).round() / 100.0, (p.at[1] * 100.0).round() / 100.0]),
                        );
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
                out["solve"] =
                    solve_and_save(ctx, &path, &mut sc, Some(format!("predicted {}", added.len())))?;
            }
            out
        }
        "view" | "pick" | "cylinder" | "shadow" | "curve" | "bay" | "circle" | "bar" | "rect"
        | "coplanar" | "level" | "vertical" | "right" | "parallel" | "equal" | "plane" | "horizon"
        | "measure" | "rm" | "note" => {
            let path = a.need(1, "scene path")?.to_string();
            let mut sc = if Path::new(&path).exists() {
                load(&path)?
            } else {
                return Err(FailureKind::MissingScene(path));
            };
            let mut rest = a.pos.clone();
            rest.remove(1);
            let la = Args { pos: rest, flags: a.flags.clone(), videos: vec![] };
            let msg = apply(&mut sc, &la)?;
            solve_and_save(ctx, &path, &mut sc, Some(msg))?
        }
        _ => return Err(FailureKind::UnknownCommand(cmd.into())),
    };
    Ok(r)
}
