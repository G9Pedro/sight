//! Score aggregation, comparisons and published scorecards.
use super::metrics::INCH_MM;
use super::options::Opts;
use super::{get, metrics, plain, render, Metrics, R};
use crate::json::{json, Value};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Eth3d,
    Synthetic,
    Real,
    Control,
}
impl Kind {
    fn key(self) -> &'static str {
        match self {
            Self::Eth3d => "eth3d",
            Self::Synthetic => "synthetic",
            Self::Real => "real",
            Self::Control => "control",
        }
    }
}

pub(super) struct Card {
    pub(super) name: String,
    pub(super) kind: Kind,
    pub(super) about: String,
    pub(super) notes: Vec<String>,
    pub(super) rows: Vec<(String, Vec<Metrics>)>,
}

struct Agg {
    mean: f64,
    min: f64,
    max: f64,
}

fn agg(runs: &[Metrics], key: &str) -> Option<Agg> {
    let v: Vec<f64> = runs.iter().filter_map(|m| get(m, key)).collect();
    if v.is_empty() {
        return None;
    }
    Some(Agg {
        mean: v.iter().sum::<f64>() / v.len() as f64,
        min: v.iter().cloned().fold(f64::INFINITY, f64::min),
        max: v.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
    })
}

struct Spec {
    key: String,
    label: String,
    dir: i8,
    rel: f64,
    abs: f64,
    digits: usize,
    scale: f64,
}

fn spec(key: &str, label: &str, dir: i8, rel: f64, abs: f64, digits: usize) -> Spec {
    Spec { key: key.into(), label: label.into(), dir, rel, abs, digits, scale: 1.0 }
}

fn pct(key: &str, label: &str, dir: i8) -> Spec {
    Spec { key: key.into(), label: label.into(), dir, rel: 0.0, abs: 0.3, digits: 1, scale: 100.0 }
}

fn specs(kind: Kind, thresholds: &[f64], runs: &[Metrics]) -> Vec<Spec> {
    let mut s = vec![];
    let stages = |s: &mut Vec<Spec>| {
        s.push(spec("wallSeconds", "total wall time (s)", -1, 0.05, 0.5, 1));
        for st in ["ingest", "features", "sfm", "ba", "fusion", "hull", "dense", "measure", "write"] {
            s.push(spec(&format!("stage.{st}"), &format!("stage {st} (s)"), -1, 0.1, 0.3, 1));
        }
    };
    if kind == Kind::Control {
        return super::control::METRICS.iter().map(|&(k, l, d, n)| spec(k, l, d, 0.05, 0.1, n)).collect();
    }
    if kind == Kind::Real {
        s.push(pct("viewsRegisteredShare", "views registered (%)", 1));
        s.push(spec("meanReprojPx", "mean reprojection (px)", -1, 0.03, 0.01, 3));
        s.push(spec("points", "points", 0, 0.0, 0.0, 0));
        s.push(pct("halfRegisteredShare", "views registered in the halves (%)", 1));
        s.push(spec("repeatMedianPx", "halves apart, median (px at subject)", -1, 0.05, 0.02, 3));
        s.push(spec("repeatP90Px", "halves apart, P90 (px at subject)", -1, 0.05, 0.05, 3));
        s.push(spec(
            "repeatMedianPermille",
            "halves apart, median (permille of distance)",
            -1,
            0.05,
            0.01,
            3,
        ));
        s.push(spec("repeatP90Permille", "halves apart, P90 (permille of distance)", -1, 0.05, 0.02, 3));
        for t in thresholds {
            s.push(pct(
                &format!("mutualCompleteness@{t}px"),
                &format!("mutual completeness at {t} px (%)"),
                1,
            ));
        }
        s.push(pct("overlapShare", "points in the commonly covered box (%)", 0));
        s.push(spec("pathResidualPermille", "camera paths apart, median (permille)", -1, 0.1, 0.02, 3));
        stages(&mut s);
        return s;
    }
    for (key, label, dir, share) in super::solids::ROWS {
        let digits = if key.ends_with('M') { 3 } else { 0 };
        s.push(if share { pct(key, label, dir) } else { spec(key, label, dir, 0.05, 0.01, digits) });
    }
    s.push(spec("gsdMm", "pixel footprint at subject, GSD (mm)", 0, 0.0, 0.0, 2));
    s.push(pct("viewsRegisteredShare", "views registered (%)", 1));
    s.push(spec("camPosMeanMm", "camera position error, mean (mm)", -1, 0.05, 0.1, 2));
    s.push(spec("camPosMaxMm", "camera position error, max (mm)", -1, 0.1, 0.2, 2));
    s.push(spec(
        "camPosMeanPermille",
        "camera position error, mean (permille of path radius)",
        -1,
        0.05,
        0.01,
        3,
    ));
    s.push(spec("camRotMeanDeg", "camera rotation error, mean (deg)", -1, 0.05, 0.005, 3));
    s.push(spec("focalAbsErrPct", "focal length error (%)", -1, 0.05, 0.03, 3));
    s.push(spec("accMeanMm", "accuracy, mean (mm)", -1, 0.03, 0.05, 2));
    s.push(spec("accMedianMm", "accuracy, median (mm)", -1, 0.03, 0.05, 2));
    s.push(spec("accP90Mm", "accuracy, P90 (mm)", -1, 0.03, 0.1, 2));
    s.push(spec("accP95Mm", "accuracy, P95 (mm)", -1, 0.03, 0.1, 2));
    s.push(pct("within25.4mm", "points within 1 inch (%)", 1));
    s.push(pct("within12.7mm", "points within 1/2 inch (%)", 1));
    for t in metrics::MM_THRESHOLDS {
        s.push(pct(&format!("completeness@{t}mm"), &format!("completeness at {t} mm (%)"), 1));
    }
    s.push(pct("fscore@25.4mm", "F-score at 1 inch (%)", 1));
    s.push(pct("outlierRate", "outlier rate (%)", -1));
    s.push(spec("points", "points", 0, 0.0, 0.0, 0));
    s.push(spec("accMedianPx", "accuracy, median (px at subject)", -1, 0.03, 0.01, 3));
    s.push(spec("accP90Px", "accuracy, P90 (px at subject)", -1, 0.03, 0.02, 3));
    s.push(spec("accMedianPermille", "accuracy, median (permille of path radius)", -1, 0.03, 0.005, 4));
    for t in thresholds {
        s.push(pct(&format!("fscore@{t}px"), &format!("F-score at {t} px (%)"), 1));
    }
    s.push(spec("icp.accMedianMm", "after ICP re-fit: accuracy, median (mm)", -1, 0.03, 0.05, 2));
    s.push(spec("icp.accP90Mm", "after ICP re-fit: accuracy, P90 (mm)", -1, 0.03, 0.1, 2));
    s.push(pct("icp.within25.4mm", "after ICP re-fit: within 1 inch (%)", 1));
    s.push(pct("icp.fscore@25.4mm", "after ICP re-fit: F-score at 1 inch (%)", 1));
    s.push(spec("cloudScaleBiasPct", "cloud scale bias found by ICP (%)", 0, 0.0, 0.0, 3));
    s.push(spec("icpShiftMedianMm", "cloud shift found by ICP, median (mm)", 0, 0.0, 0.0, 2));
    for r in render::Region::ALL {
        if runs.iter().any(|m| get(m, &format!("truthSamples.{}", r.key())).is_some_and(|n| n > 0.0)) {
            s.push(pct(
                &format!("completeness@25.4mm.{}", r.key()),
                &format!("{}: completeness at 1 inch (%)", r.key()),
                1,
            ));
            s.push(pct(
                &format!("within25.4mm.{}", r.key()),
                &format!("{}: points within 1 inch (%)", r.key()),
                1,
            ));
            s.push(spec(
                &format!("accP90Mm.{}", r.key()),
                &format!("{}: accuracy, P90 (mm)", r.key()),
                -1,
                0.03,
                0.1,
                2,
            ));
        }
    }
    s.push(spec("meanReprojPx", "mean reprojection (px)", -1, 0.03, 0.01, 3));
    stages(&mut s);
    s
}

fn cell(a: &Option<Agg>, sp: &Spec, repeats: usize) -> String {
    match a {
        None => "n/a".into(),
        Some(a) if repeats > 1 => {
            format!("{:.*} ±{:.*}", sp.digits, sp.scale * a.mean, sp.digits, sp.scale * (a.max - a.min) / 2.0)
        }
        Some(a) => format!("{:.*}", sp.digits, sp.scale * a.mean),
    }
}

fn judge(base: &Option<Agg>, other: &Option<Agg>, sp: &Spec) -> (String, &'static str) {
    let (Some(a), Some(b)) = (base, other) else { return ("".into(), "") };
    let delta = sp.scale * (b.mean - a.mean);
    let noise = (sp.scale * (a.max - a.min))
        .max(sp.scale * (b.max - b.min))
        .max(sp.rel * (sp.scale * a.mean).abs())
        .max(sp.abs);
    let word = if sp.dir == 0 {
        ""
    } else if delta.abs() <= noise {
        "within noise"
    } else if (delta > 0.0) == (sp.dir > 0) {
        "better"
    } else {
        "worse"
    };
    (format!("{:+.*}", sp.digits, delta), word)
}

fn inches(mm: f64) -> String {
    format!("{:.2} mm ({:.3} in)", mm, mm / INCH_MM)
}

fn verdict(runs: &[Metrics]) -> (String, Value) {
    let (Some(med), Some(p90), Some(within)) =
        (agg(runs, "accMedianMm"), agg(runs, "accP90Mm"), agg(runs, "within25.4mm"))
    else {
        return ("no result: nothing to score".into(), json!({ "subInch": "no result" }));
    };
    let (med, p90, within) = (med.max, p90.max, within.min);
    let (level, text) = if p90 <= INCH_MM {
        ("at 90%", "sub-inch at 90% of points".to_string())
    } else if med <= INCH_MM {
        ("at median only", format!("sub-inch at the median only: P90 misses by {:.1} mm", p90 - INCH_MM))
    } else {
        (
            "no",
            format!("NOT sub-inch: median misses by {:.1} mm, P90 by {:.1} mm", med - INCH_MM, p90 - INCH_MM),
        )
    };
    (
        text,
        json!({ "subInch": level, "within1InchWorst": within, "accMedianMmWorst": med, "accP90MmWorst": p90, "p90MissMm": (p90 - INCH_MM).max(0.0), "medianMissMm": (med - INCH_MM).max(0.0) }),
    )
}

fn worst_regions(runs: &[Metrics]) -> String {
    let mut v: Vec<(f64, String)> = render::Region::ALL
        .iter()
        .filter_map(|r| {
            let within = agg(runs, &format!("within25.4mm.{}", r.key()))?.min;
            let compl = agg(runs, &format!("completeness@25.4mm.{}", r.key())).map_or(f64::NAN, |a| a.min);
            Some((
                within.min(compl),
                format!("{} ({:.0}% within, {:.0}% complete)", r.key(), 100.0 * within, 100.0 * compl),
            ))
        })
        .collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    v.iter().take(2).map(|x| x.1.clone()).collect::<Vec<_>>().join("; ")
}

fn markdown(o: &Opts, cards: &[Card], seconds: f64) -> String {
    let mut md = String::from("# sight bench scorecard\n\n");
    for b in &o.bins {
        md += &format!(
            "- `{}`: {}{}{}\n",
            b.label,
            plain(&b.path),
            if b.extra.is_empty() {
                String::new()
            } else {
                format!(", engine flags `{}`", b.extra.join(" "))
            },
            if b.divisor > 1 { format!(", frames shrunk {}x", b.divisor) } else { String::new() }
        );
    }
    md += &format!("- {} repeat(s) of every run; cells are the mean ± half the range between repeats; whole suite took {:.0} s\n\n", o.repeats, seconds);
    let metric: Vec<&Card> =
        cards.iter().filter(|c| matches!(c.kind, Kind::Eth3d | Kind::Synthetic)).collect();
    if !metric.is_empty() {
        md += "## Sub-inch verdict (ground truth in millimetres)\n\nWorst repeat of each binary. A point's error is its distance to the true surface after aligning the reconstruction to the reference camera positions only (no fitting of the cloud to the truth).\n\n";
        md += "| scene | binary | GSD | within 1 in | within 1/2 in | median error | P90 error | complete at 1 in | verdict | weakest regions |\n|---|---|---|---|---|---|---|---|---|---|\n";
        for c in &metric {
            for (label, runs) in &c.rows {
                let f =
                    |k: &str, worst_low: bool| agg(runs, k).map(|a| if worst_low { a.min } else { a.max });
                let p = |v: Option<f64>| v.map_or("n/a".to_string(), |v| format!("{:.1}%", 100.0 * v));
                let mm = |v: Option<f64>| v.map_or("n/a".to_string(), inches);
                let fails: Vec<&str> =
                    runs.iter().filter_map(|m| m.get("failed").and_then(Value::as_str)).collect();
                let mut text = verdict(runs).0;
                if !fails.is_empty() {
                    text += &format!(" ({} of {} runs FAILED: {})", fails.len(), runs.len(), fails[0]);
                }
                md += &format!(
                    "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                    c.name,
                    label,
                    f("gsdMm", false).map_or("n/a".into(), |g| format!("{g:.1} mm/px")),
                    p(f("within25.4mm", true)),
                    p(f("within12.7mm", true)),
                    mm(f("accMedianMm", false)),
                    mm(f("accP90Mm", false)),
                    p(f("completeness@25.4mm", true)),
                    text,
                    worst_regions(runs)
                );
            }
        }
        md += "\n";
    }
    for c in cards {
        let kind = match c.kind {
            Kind::Eth3d => "laser-scan ground truth",
            Kind::Synthetic => "rendered, exact ground truth",
            Kind::Real => "no ground truth: repeatability",
            Kind::Control => "registration to control",
        };
        md += &format!("## {} ({kind})\n\n{}\n\n", c.name, c.about);
        for n in &c.notes {
            md += &format!("- {n}\n");
        }
        if c.kind == Kind::Real {
            md += "\n**This measures repeatability, not absolute accuracy.** Odd and even frames are reconstructed independently and compared; an error both halves share (a wrong focal length, a bowed model, a wrong scale) does not show here.\n";
        }
        let all: Vec<Metrics> = c.rows.iter().flat_map(|r| r.1.iter().cloned()).collect();
        md += "\n| metric |";
        let mut rule = String::from("|---|");
        for (i, (label, _)) in c.rows.iter().enumerate() {
            md += &format!(" {label} |");
            rule += "---|";
            if i > 0 {
                md += &format!(" Δ vs {} | |", c.rows[0].0);
                rule += "---|---|";
            }
        }
        md += &format!("\n{rule}\n");
        for sp in specs(c.kind, &o.thresholds, &all) {
            let aggs: Vec<Option<Agg>> = c.rows.iter().map(|r| agg(&r.1, &sp.key)).collect();
            if aggs.iter().all(Option::is_none) {
                continue;
            }
            md += &format!("| {} |", sp.label);
            for (i, a) in aggs.iter().enumerate() {
                md += &format!(" {} |", cell(a, &sp, o.repeats));
                if i > 0 {
                    let (d, w) = judge(&aggs[0], a, &sp);
                    md += &format!(" {d} | {w} |");
                }
            }
            md += "\n";
        }
        for (label, runs) in &c.rows {
            for (i, m) in runs.iter().enumerate() {
                for key in ["failed", "cloudProblem", "halvesProblem", "icpProblem", "solidsProblem"] {
                    if let Some(why) = m.get(key).and_then(Value::as_str) {
                        md += &format!("\n- `{label}` repeat {}: {key}: {why}", i + 1);
                    }
                }
                for line in super::solids::details(m) {
                    md += &format!("\n- `{label}` repeat {}: {line}", i + 1);
                }
            }
        }
        md += "\n\n";
    }
    md
}

impl Card {
    fn to_json(&self) -> Value {
        let rows: Vec<Value> = self
            .rows
            .iter()
            .map(|(label, runs)| {
                let mut keys: Vec<&String> = vec![];
                for m in runs {
                    for k in m.keys() {
                        if !keys.contains(&k) {
                            keys.push(k);
                        }
                    }
                }
                let summary: Metrics = keys
                    .iter()
                    .filter_map(|k| {
                        agg(runs, k)
                            .map(|a| ((*k).clone(), json!({ "mean": a.mean, "min": a.min, "max": a.max })))
                    })
                    .collect();
                let mut row = json!({ "bin": label, "summary": summary, "runs": runs });
                if matches!(self.kind, Kind::Eth3d | Kind::Synthetic) {
                    let (text, v) = verdict(runs);
                    row["verdict"] =
                        json!({ "text": text, "detail": v, "weakestRegions": worst_regions(runs) });
                }
                row
            })
            .collect();
        json!({ "scene": self.name, "kind": self.kind.key(), "about": self.about, "notes": self.notes, "measures": if self.kind == Kind::Real { "repeatability between interleaved halves, not absolute accuracy" } else { "distance to ground truth in millimetres" }, "rows": rows })
    }
}

pub(super) fn write(o: &Opts, cards: &[Card], seconds: f64) -> R<Value> {
    let md = markdown(o, cards, seconds);
    let card_json: Vec<Value> = cards.iter().map(Card::to_json).collect();
    let bins: Vec<Value> = o.bins.iter().map(|b| json!({ "label": b.label, "path": plain(&b.path), "engineArgs": b.extra, "frameDivisor": b.divisor })).collect();
    let card = json!({ "version": 1, "repeats": o.repeats, "seed": o.seed, "width": o.width, "thresholdsPx": o.thresholds, "inchMm": INCH_MM, "totalSeconds": seconds, "bins": bins, "scenes": card_json });
    let (jpath, mpath) = (o.out.join("scorecard.json"), o.out.join("scorecard.md"));
    std::fs::write(&jpath, crate::json::to_string_pretty(&card)?)
        .map_err(|e| format!("{}: {e}", jpath.display()))?;
    std::fs::write(&mpath, &md).map_err(|e| crate::Error::io(&mpath, e))?;
    eprintln!("\n{md}");
    Ok(json!({ "ok": true, "scorecard": plain(&jpath), "markdown": plain(&mpath), "seconds": seconds }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_reference_datasets_issue_accuracy_verdicts() {
        for (kind, key, has_truth) in
            [(Kind::Real, "real", false), (Kind::Eth3d, "eth3d", true), (Kind::Synthetic, "synthetic", true)]
        {
            let card = Card {
                name: "check".into(),
                kind,
                about: String::new(),
                notes: vec![],
                rows: vec![("engine".into(), runs(&[1.0, 3.0]))],
            };
            let value = card.to_json();
            assert_eq!(value["kind"], key);
            let row = &value["rows"][0];
            assert_eq!(row["verdict"].is_object(), has_truth);
            assert_eq!(row["summary"]["x"]["mean"].as_f64(), Some(2.));
        }
    }

    fn runs(vals: &[f64]) -> Vec<Metrics> {
        vals.iter().map(|v| [("x".to_string(), json!(v))].into_iter().collect()).collect()
    }

    #[test]
    fn differences_inside_the_spread_are_noise_and_the_direction_decides_better_or_worse() {
        let lower = spec("x", "x", -1, 0.05, 0.1, 2);
        let (a, slower, close) =
            (agg(&runs(&[10.0, 10.4]), "x"), agg(&runs(&[12.0, 12.2]), "x"), agg(&runs(&[10.5, 10.6]), "x"));
        assert_eq!(judge(&a, &slower, &lower).1, "worse");
        assert_eq!(judge(&slower, &a, &lower).1, "better");
        assert_eq!(judge(&a, &close, &lower).1, "within noise");
        let higher = spec("x", "x", 1, 0.0, 0.3, 1);
        assert_eq!(judge(&a, &slower, &higher).1, "better");
        assert_eq!(judge(&a, &None, &higher).1, "");
    }

    #[test]
    fn verdict_uses_the_worst_repeat_and_does_not_round_towards_a_pass() {
        let mk = |med: f64, p90: f64, within: f64| -> Metrics {
            [
                ("accMedianMm".to_string(), json!(med)),
                ("accP90Mm".to_string(), json!(p90)),
                ("within25.4mm".to_string(), json!(within)),
            ]
            .into_iter()
            .collect()
        };
        assert_eq!(verdict(&[mk(4.0, 20.0, 0.95), mk(4.0, 25.4, 0.9)]).1["subInch"], "at 90%");
        assert_eq!(verdict(&[mk(4.0, 20.0, 0.95), mk(4.0, 25.41, 0.9)]).1["subInch"], "at median only");
        let (text, v) = verdict(&[mk(30.0, 90.0, 0.4)]);
        assert_eq!(v["subInch"], "no");
        assert!(text.contains("median misses by 4.6 mm"), "{text}");
        assert_eq!(verdict(&[Metrics::new()]).1["subInch"], "no result");
    }
}
