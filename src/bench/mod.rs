//! Run engines against reference data and interleaved real captures.
mod control;
mod engine;
mod options;
mod report;
mod solids;
pub use engine::read_ply_xyz;
use engine::{list_frames, prepare_frames, run_engine, Calibration};
pub use options::USAGE;
use options::{parse_opts, BinSpec};
use report::{Card, Kind};

pub mod eth3d;
pub mod metrics;
pub mod real;
pub mod render;
use crate::geom::V3;
use crate::json::{json, Map, Value};
use metrics::{SceneTruth, Truth};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::error::Result as R;
type Metrics = Map<String, Value>;

fn put(m: &mut Metrics, k: &str, v: f64) {
    m.insert(k.into(), if v.is_finite() { json!(v) } else { Value::Null });
}

fn get(m: &Metrics, k: &str) -> Option<f64> {
    m.get(k).and_then(Value::as_f64)
}

fn stem(p: &Path) -> String {
    p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

fn plain(p: &Path) -> String {
    p.to_string_lossy().trim_start_matches(r"\\?\").to_string()
}

pub fn run(argv: &[String]) -> R<Value> {
    if argv.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return Ok(Value::Null);
    }
    let o = parse_opts(argv)?;
    let t0 = Instant::now();
    std::fs::create_dir_all(&o.out).map_err(|e| crate::Error::io(o.out.as_path(), e))?;
    let say = |s: String| eprintln!("[bench {:6.0}s] {s}", t0.elapsed().as_secs_f64());
    let run_dir = |data: &str, bin: &BinSpec, rep: usize, part: &str| {
        o.out
            .join("runs")
            .join(data.replace(['/', ' ', '+'], "_"))
            .join(&bin.label)
            .join(format!("r{}{part}", rep + 1))
    };
    let tidy = |dir: &Path| {
        if o.keep_runs {
            return;
        }
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                if !matches!(e.file_name().to_str(), Some("result.json" | "engine.log")) {
                    let _ = if e.path().is_dir() {
                        std::fs::remove_dir_all(e.path())
                    } else {
                        std::fs::remove_file(e.path())
                    };
                }
            }
        }
    };
    let mut cards: Vec<Card> = vec![];

    for dir in &o.eth3d {
        say(format!("eth3d: loading {}", dir.display()));
        let sc = eth3d::Eth3dScene::load(dir)?;
        let observed = |p: &V3| sc.observed(p);
        let px_m = sc.gsd_m * o.eth3d_divisor as f64;
        let truth = Truth {
            surface: &sc.scan,
            samples: &sc.samples,
            regions: None,
            cams: &sc.cams,
            px_m,
            thresholds_px: &o.thresholds,
            outlier_m: 0.1,
            observed: Some(&observed),
        };
        let about = format!("ETH3D `{}`: {} DSLR photos ({}x{}, fed at 1/{} size), laser scan of {} points in metres; {} scan cells (5 mm) seen by two or more photos are the completeness set. Mean pixel footprint on the surface {:.2} mm at full size.", sc.name, sc.images.len(), sc.intr[0], sc.intr[1], o.eth3d_divisor, sc.scan_points, sc.samples.len(), 1000.0 * sc.gsd_m);
        for with_k in [false, true] {
            let name = format!("eth3d/{}{}", sc.name, if with_k { " +K" } else { "" });
            let mut card = Card {
                name: name.clone(),
                kind: Kind::Eth3d,
                about: about.clone(),
                notes: sc.files.iter().map(|f| format!("file: {f}")).collect(),
                rows: vec![],
            };
            card.notes.insert(
                0,
                if with_k {
                    "engine given the dataset's intrinsics (`--intrinsics`), nothing else".to_string()
                } else {
                    "engine given the photos only: no intrinsics, no poses, no scale".to_string()
                },
            );
            for bin in &o.bins {
                let d = o.eth3d_divisor * bin.divisor;
                let base = o.cache.join("eth3d-frames").join(&sc.name).join(format!("div{d}"));
                prepare_frames(
                    &sc.images,
                    &base.join("frames"),
                    d,
                    Some([sc.intr[0] as usize, sc.intr[1] as usize]),
                )?;
                let kfile = base.join("intrinsics.json");
                std::fs::write(&kfile, sc.intrinsics_json(d).to_string())
                    .map_err(|e| format!("{}: {e}", kfile.display()))?;
                let extra = if with_k { vec!["--intrinsics".to_string(), plain(&kfile)] } else { vec![] };
                let mut runs = vec![];
                for rep in 0..o.repeats {
                    say(format!("{name}: {} repeat {}", bin.label, rep + 1));
                    let out = run_dir(&name, bin, rep, "");
                    let run = run_engine(bin, &base.join("frames"), &out, &extra);
                    let m = run.score(
                        &truth,
                        Calibration {
                            gsd_mm: 1000.0 * sc.gsd_m * d as f64,
                            focal_px: 0.5 * (sc.intr[2] + sc.intr[3]) / d as f64,
                        },
                    );
                    tidy(&out);
                    runs.push(m);
                }
                card.rows.push((bin.label.clone(), runs));
            }
            cards.push(card);
        }
    }

    for name in &o.scenes {
        let frames = o.frames.unwrap_or_else(|| render::default_frames(name));
        let scene = render::build(name, o.seed, o.width, frames)?;
        let dir = o.cache.join("scenes").join(format!(
            "{name}-seed{}-w{}-n{frames}-v{}",
            o.seed,
            o.width,
            render::RENDER_VERSION
        ));
        let t = Instant::now();
        let cached = dir
            .join("done")
            .is_file()
            .then(|| render::read_samples_ply(&dir.join("gt_surface.ply")))
            .flatten();
        let samples = cached.unwrap_or_else(|| scene.surface_samples(scene.sample_spacing()));
        let native = render::ensure_rendered(&scene, &dir, &samples)?;
        say(format!(
            "synthetic/{name}: {} frames, {} truth samples ({:.1} s to render or find cached)",
            frames,
            samples.len(),
            t.elapsed().as_secs_f64()
        ));
        let st = SceneTruth::new(&scene, &samples);
        let truth = st.truth(&scene, scene.gsd(), &o.thresholds);
        let mut card = Card {
            name: format!("synthetic/{name}"),
            kind: Kind::Synthetic,
            about: scene.about.clone(),
            notes: vec![
                format!(
                    "{} frames of {}x{}, seed {}, lens f {:.0} px, k1 {}, k2 {}; engine given {}",
                    frames,
                    scene.intr.w,
                    scene.intr.h,
                    o.seed,
                    scene.intr.f,
                    scene.intr.k1,
                    scene.intr.k2,
                    if scene.masked {
                        "the frames, object masks and lens intrinsics"
                    } else {
                        "the frames only"
                    }
                ),
                format!(
                    "\"px\" is one pixel's footprint on the subject at the rendered size: {:.2} mm",
                    1000.0 * scene.gsd()
                ),
            ],
            rows: vec![],
        };
        let mut controlled = control::cards(&scene, &o.control);
        for bin in &o.bins {
            let fed = if bin.divisor > 1 {
                let d = dir.join(format!("frames_div{}", bin.divisor));
                prepare_frames(&list_frames(&native)?, &d, bin.divisor, None)?;
                d
            } else {
                native.clone()
            };
            let mut extra = vec![];
            if scene.masked {
                let (masks, kfile) = (
                    dir.join(format!("masks_div{}", bin.divisor)),
                    dir.join(format!("intrinsics_div{}.json", bin.divisor)),
                );
                if !kfile.is_file() {
                    render::write_masks(&scene, &masks, bin.divisor)?;
                    std::fs::write(&kfile, scene.intrinsics_json(bin.divisor).to_string())
                        .map_err(|e| format!("{}: {e}", kfile.display()))?;
                }
                extra = vec!["--masks".to_string(), plain(&masks), "--intrinsics".to_string(), plain(&kfile)];
            }
            let scored = name == render::TANKS;
            if scored && !bin.extra.iter().any(|a| a == "--cad") {
                extra.push("--cad".into());
            }
            let mut runs = vec![];
            for rep in 0..o.repeats {
                say(format!("synthetic/{name}: {} repeat {}", bin.label, rep + 1));
                let out = run_dir(&card.name, bin, rep, "");
                let mut run = run_engine(bin, &fed, &out, &extra);
                if scored {
                    solids::score(&scene, &truth, &out, &mut run);
                }
                let m = run.score(
                    &truth,
                    Calibration {
                        gsd_mm: 1000.0 * scene.gsd() * bin.divisor as f64,
                        focal_px: scene.intr.f / bin.divisor as f64,
                    },
                );
                for (c, &g) in controlled.iter_mut().zip(&o.control) {
                    say(format!("{}: {}", c.name, bin.label));
                    control::add(c, g, &scene, &samples, bin, &out);
                }
                tidy(&out);
                runs.push(m);
            }
            card.rows.push((bin.label.clone(), runs));
        }
        cards.push(card);
        cards.extend(controlled);
    }

    for dir in &o.real {
        let all = list_frames(dir)?;
        if all.len() < 12 {
            return Err(crate::Error::InvalidInput(format!(
                "{}: {} frames; the odd/even comparison needs at least 12",
                dir.display(),
                all.len()
            )));
        }
        let name = format!("real/{}", stem(dir));
        let index: std::collections::HashMap<String, usize> =
            all.iter().enumerate().map(|(i, p)| (stem(p), i)).collect();
        let mut card = Card { name: name.clone(), kind: Kind::Real, about: format!("{} frames from {}", all.len(), plain(dir)), notes: vec!["\"px at subject\" is one pixel's footprint at the median viewing distance, for the frames as fed to that binary".into()], rows: vec![] };
        for bin in &o.bins {
            let base = o.cache.join("real-frames").join(stem(dir)).join(format!("div{}", bin.divisor));
            let parts: Vec<(&str, Vec<PathBuf>)> = vec![
                ("all", all.clone()),
                ("even", all.iter().step_by(2).cloned().collect()),
                ("odd", all.iter().skip(1).step_by(2).cloned().collect()),
            ];
            for (part, files) in &parts {
                prepare_frames(files, &base.join(part), bin.divisor, None)?;
            }
            let size = crate::imgsize::image_size(&plain(&list_frames(&base.join("all"))?[0]))?;
            let mut runs = vec![];
            for rep in 0..o.repeats {
                say(format!("{name}: {} repeat {} (all frames, then each half)", bin.label, rep + 1));
                let out = run_dir(&name, bin, rep, "");
                let full = run_engine(bin, &base.join("all"), &out, &[]);
                tidy(&out);
                let mut m = full.m.clone();
                put(&mut m, "viewsRegistered", full.cams.len() as f64);
                put(&mut m, "viewsRegisteredShare", full.cams.len() as f64 / all.len() as f64);
                let mut halves = vec![];
                let mut registered = 0;
                for part in ["even", "odd"] {
                    let out = run_dir(&name, bin, rep, &format!("-{part}"));
                    let h = run_engine(bin, &base.join(part), &out, &[]);
                    tidy(&out);
                    registered += h.cams.len();
                    put(&mut m, &format!("wallSeconds.{part}"), get(&h.m, "wallSeconds").unwrap_or(f64::NAN));
                    halves.push(real::Half {
                        cams: h
                            .cams
                            .iter()
                            .filter_map(|c| index.get(&c.id).map(|i| (*i, c.center)))
                            .collect(),
                        cloud: h.cloud,
                    });
                }
                put(&mut m, "halfRegisteredShare", registered as f64 / all.len() as f64);
                let focal = full.focal.unwrap_or(1.2 * size[0].max(size[1]));
                match real::score_halves(&halves[0], &halves[1], focal, &o.thresholds) {
                    Ok(more) => m.extend(more),
                    Err(e) => {
                        m.insert("halvesProblem".into(), json!(e));
                    }
                }
                runs.push(m);
            }
            card.rows.push((bin.label.clone(), runs));
        }
        cards.push(card);
    }

    let seconds = t0.elapsed().as_secs_f64();

    report::write(&o, &cards, seconds)
}
