//! Command-line validation and per-binary configuration.
use super::{render, R};
use std::path::{Path, PathBuf};

pub const USAGE: &str = r#"sight bench: score sight binaries on accuracy, completeness and speed
  sight bench --bin [label=]<sight binary> [--engine-args "<flags>"] [--frame-scale 0.5]
              [--bin ...]                      more binaries: the first is the baseline of the deltas
              [--scenes tower,yard,model,mug,drum,strip|none] rendered scenes with exact ground truth
                                               (default: all but strip)
              [--control surveyed,coarse,map]  also compare post-hoc and joint registration to control
              [--eth3d <scene dir>]...         unpacked ETH3D scenes (laser-scan ground truth)
              [--eth3d-divisor 3]              ETH3D photos are fed shrunk by this whole factor
              [--real <frames dir>]...         frame sequences without ground truth (repeatability)
              [--repeats 2] [--width 1920] [--frames N] [--seed 7] [--thresholds 1,2,4]
              [--out <dir>] [--cache <dir>] [--keep-runs]
--engine-args and --frame-scale apply to the --bin before them. Scenes, runs and scorecards go
under the system temp directory unless --cache / --out say otherwise."#;

pub(super) struct BinSpec {
    pub(super) label: String,
    pub(super) path: PathBuf,
    pub(super) extra: Vec<String>,
    pub(super) divisor: usize,
}

pub(super) struct Opts {
    pub(super) bins: Vec<BinSpec>,
    pub(super) scenes: Vec<String>,
    pub(super) eth3d: Vec<PathBuf>,
    pub(super) eth3d_divisor: usize,
    pub(super) real: Vec<PathBuf>,
    pub(super) repeats: usize,
    pub(super) width: usize,
    pub(super) frames: Option<usize>,
    pub(super) seed: u64,
    pub(super) thresholds: Vec<f64>,
    pub(super) out: PathBuf,
    pub(super) cache: PathBuf,
    pub(super) keep_runs: bool,
    pub(super) control: Vec<super::control::Grade>,
}

pub(super) fn parse_opts(argv: &[String]) -> R<Opts> {
    let root = std::env::temp_dir().join("sight-bench");
    let mut o = Opts {
        bins: vec![],
        scenes: render::SCENES.iter().map(|s| s.to_string()).collect(),
        eth3d: vec![],
        eth3d_divisor: 3,
        real: vec![],
        repeats: 2,
        width: 1920,
        frames: None,
        seed: 7,
        thresholds: vec![1.0, 2.0, 4.0],
        out: PathBuf::new(),
        cache: root.clone(),
        keep_runs: false,
        control: vec![],
    };
    let mut out = None;
    let mut i = 0;
    while i < argv.len() {
        let flag = argv[i].as_str();
        if flag == "--keep-runs" {
            o.keep_runs = true;
            i += 1;
            continue;
        }
        let (flag, val) = match flag.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, v.to_string()),
            _ => {
                i += 1;
                (flag, argv.get(i).cloned().ok_or(format!("{flag} needs a value\n{USAGE}"))?)
            }
        };
        i += 1;
        let num = |what: &str| val.parse::<f64>().map_err(|_| format!("{flag}: \"{val}\" is not {what}"));
        match flag {
            "--bin" => {
                let (label, path) = match val.split_once('=') {
                    Some((l, p)) if !l.is_empty() && !l.contains(['/', '\\', ':']) => {
                        (l.to_string(), PathBuf::from(p))
                    }
                    _ => (
                        Path::new(&val)
                            .file_stem()
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or_default(),
                        PathBuf::from(&val),
                    ),
                };
                if !path.is_file() {
                    return Err(crate::Error::InvalidInput(format!(
                        "--bin {}: no such file",
                        path.display()
                    )));
                }
                if o.bins.iter().any(|b| b.label == label) {
                    return Err(crate::Error::InvalidInput(format!(
                        "--bin: two binaries are labelled \"{label}\"; give each its own (--bin name=path)"
                    )));
                }
                o.bins.push(BinSpec { label, path, extra: vec![], divisor: 1 });
            }
            "--engine-args" => {
                o.bins.last_mut().ok_or("--engine-args comes after the --bin it is for")?.extra =
                    crate::cli::split_words(&val)
            }
            "--frame-scale" => {
                let s = num("a scale")?;
                let d = (1.0 / s).round();
                if !(s > 0.0 && s <= 1.0) || (d * s - 1.0).abs() > 0.02 {
                    return Err(crate::Error::InvalidInput(format!(
                        "--frame-scale {val}: use 1, 0.5, 0.333 or 0.25 (frames shrink by a whole factor)"
                    )));
                }
                o.bins.last_mut().ok_or("--frame-scale comes after the --bin it is for")?.divisor =
                    d as usize;
            }
            "--scenes" => {
                o.scenes =
                    val.split(',').filter(|s| !s.is_empty() && *s != "none").map(str::to_string).collect();
                if let Some(bad) = o
                    .scenes
                    .iter()
                    .find(|s| !render::SCENES.contains(&s.as_str()) && s.as_str() != render::STRIP)
                {
                    return Err(crate::Error::InvalidInput(format!(
                        "--scenes: no scene \"{bad}\" (have {}, {})",
                        render::SCENES.join(", "),
                        render::STRIP
                    )));
                }
            }
            "--control" => o.control = super::control::parse_grades(&val)?,
            "--eth3d" => o.eth3d.push(PathBuf::from(&val)),
            "--eth3d-divisor" => o.eth3d_divisor = (num("a whole number")? as usize).max(1),
            "--real" => o.real.push(PathBuf::from(&val)),
            "--repeats" => o.repeats = (num("a count")? as usize).max(1),
            "--width" => o.width = num("a width")? as usize,
            "--frames" => o.frames = Some(num("a count")? as usize),
            "--seed" => o.seed = num("a seed")? as u64,
            "--thresholds" => {
                o.thresholds = val
                    .split(',')
                    .map(|s| {
                        s.trim().parse::<f64>().map_err(|_| {
                            crate::Error::InvalidInput(format!("--thresholds: \"{s}\" is not a number"))
                        })
                    })
                    .collect::<R<Vec<f64>>>()?;
                if o.thresholds.is_empty() || o.thresholds.iter().any(|t| t.is_nan() || *t <= 0.0) {
                    return Err("--thresholds: give positive pixel distances, e.g. 1,2,4".into());
                }
            }
            "--out" => out = Some(PathBuf::from(&val)),
            "--cache" => o.cache = PathBuf::from(&val),
            _ => return Err(crate::Error::InvalidInput(format!("unknown flag {flag}\n{USAGE}"))),
        }
    }
    if o.bins.is_empty() {
        return Err(crate::Error::InvalidInput(format!("no --bin given\n{USAGE}")));
    }
    if o.scenes.is_empty() && o.eth3d.is_empty() && o.real.is_empty() {
        return Err("nothing to run: --scenes none and no --eth3d or --real".into());
    }
    let stamp =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    o.out = out.unwrap_or_else(|| root.join("out").join(format!("run-{stamp}")));
    Ok(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_attach_to_the_binary_before_them() {
        let exe = std::env::current_exe().unwrap().to_string_lossy().into_owned();
        let argv: Vec<String> = [
            "--bin",
            &format!("main={exe}"),
            "--bin",
            &format!("half={exe}"),
            "--frame-scale",
            "0.5",
            "--engine-args",
            "--max-frames 40",
            "--scenes",
            "tower",
            "--repeats",
            "3",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let o = parse_opts(&argv).unwrap();
        assert_eq!((o.bins[0].label.as_str(), o.bins[0].divisor, o.bins[0].extra.len()), ("main", 1, 0));
        assert_eq!((o.bins[1].label.as_str(), o.bins[1].divisor), ("half", 2));
        assert_eq!(o.bins[1].extra, vec!["--max-frames", "40"]);
        assert_eq!((o.scenes.len(), o.repeats), (1, 3));
        let twice: Vec<String> = argv[..2].iter().chain(argv[..2].iter()).cloned().collect();
        assert!(parse_opts(&twice).is_err(), "duplicate labels");
        assert!(parse_opts(&["--scenes".to_string(), "tower".to_string()]).is_err(), "no binary");
    }
}
