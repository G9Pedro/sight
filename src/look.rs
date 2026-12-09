use crate::image::{line, load, save_png, text, text_width, Img};
use crate::scene::Scene;
use serde_json::{json, Value};
use std::path::Path;

const PICK: [u8; 3] = [255, 40, 200];
const PRED: [u8; 3] = [40, 230, 255];
const GRID: [u8; 3] = [255, 230, 0];

fn nice_step(span: f64, lines: f64) -> f64 {
    let raw = span / lines;
    let p = 10f64.powf(raw.log10().floor());
    for m in [1.0, 2.0, 5.0, 10.0] {
        if m * p >= raw {
            return m * p;
        }
    }
    10.0 * p
}

pub fn frame_path(sc: &Scene, scene_path: &str, view: &str) -> Result<String, String> {
    let v = sc.views.get(view).ok_or_else(|| format!("no view \"{view}\" (views: {})", sc.views.keys().cloned().collect::<Vec<_>>().join(", ")))?;
    let f = v.frame.as_ref().ok_or_else(|| format!("view \"{view}\" has no frame: sight view {scene_path} {view} --frame <png|jpg>"))?;
    let dir = Path::new(scene_path).parent().map(Path::to_path_buf).unwrap_or_default();
    Ok(if Path::new(f).is_absolute() { f.clone() } else { dir.join(f).to_string_lossy().into_owned() })
}

pub fn look(sc: &Scene, scene_path: &str, view: &str, at: Option<[f64; 2]>, radius: Option<f64>, out: Option<&str>) -> Result<Value, String> {
    let img = load(&frame_path(sc, scene_path, view)?)?;
    let (fw, fh) = (img.w as f64, img.h as f64);
    let (x0, y0, x1, y1) = match at {
        Some([x, y]) => {
            let r = radius.unwrap_or(40.0).max(4.0);
            (x - r, y - r, x + r, y + r)
        }
        None => (0.0, 0.0, fw, fh),
    };
    let target = if at.is_some() { 900.0 } else { 1600.0 };
    let s = (target / (x1 - x0).max(y1 - y0)).min(if at.is_some() { 40.0 } else { 1.0 });
    let (ow, oh) = (((x1 - x0) * s).round() as usize, ((y1 - y0) * s).round() as usize);
    let mut o = Img::new(ow, oh, [0, 0, 0]);
    let to_out = |fx: f64, fy: f64| [(fx - x0 + 0.5) * s - 0.5, (fy - y0 + 0.5) * s - 0.5];
    for v in 0..oh {
        for u in 0..ow {
            let fx = x0 + (u as f64 + 0.5) / s - 0.5;
            let fy = y0 + (v as f64 + 0.5) / s - 0.5;
            let c = if fx < -0.5 || fy < -0.5 || fx > fw - 0.5 || fy > fh - 0.5 {
                [30, 30, 30]
            } else if s >= 4.0 {
                img.get(fx.round().clamp(0.0, fw - 1.0) as usize, fy.round().clamp(0.0, fh - 1.0) as usize)
            } else {
                img.sample(fx, fy)
            };
            let i = (v * ow + u) * 3;
            o.px[i..i + 3].copy_from_slice(&c);
        }
    }
    let step = nice_step(x1 - x0, if at.is_some() { 10.0 } else { 16.0 });
    let k = 2;
    let mut g = (x0 / step).ceil() * step;
    while g <= x1 {
        let u = to_out(g, 0.0)[0];
        line(&mut o, [u, 0.0], [u, oh as f64 - 1.0], GRID, 0.45);
        let lab = format!("{}", g);
        if u > 60.0 && u < ow as f64 - 60.0 {
            text(&mut o, (u - text_width(&lab, k) as f64 / 2.0) as i64, 3, &lab, k, GRID, [0, 0, 0]);
            text(&mut o, (u - text_width(&lab, k) as f64 / 2.0) as i64, oh as i64 - 6 * k - 3, &lab, k, GRID, [0, 0, 0]);
        }
        g += step;
    }
    let mut g = (y0 / step).ceil() * step;
    while g <= y1 {
        let v = to_out(0.0, g)[1];
        line(&mut o, [0.0, v], [ow as f64 - 1.0, v], GRID, 0.45);
        let lab = format!("{}", g);
        if v > 20.0 && v < oh as f64 - 20.0 {
            text(&mut o, 3, (v - 2.5 * k as f64) as i64, &lab, k, GRID, [0, 0, 0]);
            text(&mut o, ow as i64 - text_width(&lab, k) - 3, (v - 2.5 * k as f64) as i64, &lab, k, GRID, [0, 0, 0]);
        }
        g += step;
    }
    let mut marks = vec![];
    let mut n = 0;
    let arm = if at.is_some() { (s * 1.5).clamp(8.0, 30.0) } else { 9.0 };
    let mut mark = |o: &mut Img, name: &str, q: [f64; 2], c: [u8; 3], pred: bool, marks: &mut Vec<Value>| {
        if q[0] < x0 || q[1] < y0 || q[0] > x1 || q[1] > y1 {
            return;
        }
        n += 1;
        let p = to_out(q[0], q[1]);
        if pred {
            for i in 0..48 {
                let a = i as f64 / 48.0 * std::f64::consts::TAU;
                let b = (i + 1) as f64 / 48.0 * std::f64::consts::TAU;
                line(o, [p[0] + arm * a.cos(), p[1] + arm * a.sin()], [p[0] + arm * b.cos(), p[1] + arm * b.sin()], c, 1.0);
            }
        } else {
            line(o, [p[0] - arm, p[1]], [p[0] - 3.0, p[1]], c, 1.0);
            line(o, [p[0] + 3.0, p[1]], [p[0] + arm, p[1]], c, 1.0);
            line(o, [p[0], p[1] - arm], [p[0], p[1] - 3.0], c, 1.0);
            line(o, [p[0], p[1] + 3.0], [p[0], p[1] + arm], c, 1.0);
        }
        text(o, (p[0] + arm * 0.7 + 2.0) as i64, (p[1] + arm * 0.7) as i64, &n.to_string(), 2, c, [0, 0, 0]);
        marks.push(json!({ "n": n, "name": name, "at": [(q[0] * 10.0).round() / 10.0, (q[1] * 10.0).round() / 10.0], "kind": if pred { "predicted" } else { "picked" } }));
    };
    for (name, e) in &sc.points {
        if e.contains_key(view) {
            if let Some(q) = sc.point_pixel(name, view) {
                mark(&mut o, name, q, PICK, false, &mut marks);
            }
        }
    }
    if let Some(st) = &sc.state {
        if let Some(cam) = st.cameras.get(view) {
            for (name, x) in &st.positions {
                if sc.point_pixel(name, view).is_some() {
                    continue;
                }
                let (q, d) = cam.project(x);
                if d > 0.0 {
                    mark(&mut o, name, q, PRED, true, &mut marks);
                }
            }
        }
    }
    let path = match out {
        Some(p) => p.to_string(),
        None => {
            let dir = Path::new(scene_path).parent().map(Path::to_path_buf).unwrap_or_default();
            let f = match at {
                Some([x, y]) => format!("{view}-{}-{}.png", x.round(), y.round()),
                None => format!("{view}.png"),
            };
            dir.join("look").join(f).to_string_lossy().into_owned()
        }
    };
    save_png(&o, &path)?;
    Ok(json!({
        "ok": true,
        "image": path,
        "frame": [fw, fh],
        "shows": [x0, y0, x1, y1],
        "zoom": (s * 100.0).round() / 100.0,
        "gridPx": step,
        "marks": marks,
        "read": "Yellow grid labels are frame pixels. Magenta crosses are picks; cyan circles are where the solve predicts unpicked points. Read a feature's X,Y against the grid.",
        "next": match at {
            None => format!("zoom where you will pick: sight look {scene_path} {view} X,Y --r 30"),
            Some(_) => format!("pick what you read: sight pick {scene_path} <name>@{view}=X,Y"),
        }
    }))
}
