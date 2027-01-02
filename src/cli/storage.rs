use super::*;
use crate::imgsize::image_size;
use std::path::PathBuf;

// A wrapper may contain unrelated application metadata. Locate the payload
// the same way when reading and writing, and never overwrite a points import.
fn payload_key(document: &Value) -> Option<&'static str> {
    ["scene", "bundle", "points"].into_iter().find(|key| {
        (*key != "points" || document.get("views").is_none())
            && document.get(*key).is_some_and(Value::is_object)
    })
}

fn read_document(path: &str) -> R<Value> {
    let text = std::fs::read_to_string(path).map_err(|e| crate::Error::io(path, e))?;
    crate::json::from_str(crate::priors::strip_bom(&text)).map_err(|e| crate::Error::json(path, e))
}

pub(super) fn read_scene(path: &str) -> R<(Scene, bool)> {
    let document = read_document(path)?;
    let data = payload_key(&document).map_or(&document, |key| &document[key]);
    if crate::points::is_points_file(data) {
        return crate::points::to_scene(data).map(|scene| (scene, true)).map_err(|e| e.context(path));
    }
    let mut scene = crate::json::Decode::decode(data).map_err(|e| crate::Error::json(path, e))?;
    super::model::anchor(&mut scene, path);
    Ok((scene, false))
}

pub fn load(path: &str) -> R<Scene> {
    read_scene(path).map(|(scene, _)| scene)
}

pub fn save(path: &str, sc: &Scene) -> R<()> {
    let old = match read_document(path) {
        Ok(doc) => Some(doc),
        Err(crate::Error::Io { source, .. }) if source.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(error),
    };
    let key = old.as_ref().and_then(payload_key);
    if old.as_ref().is_some_and(|doc| crate::points::is_points_file(key.map_or(doc, |k| &doc[k]))) {
        return Err(crate::Error::InvalidInput(format!(
            "{path} is a points file, which sight reads but does not rewrite: make a scene of it once with `sight import {path} scene.json`, then work on scene.json"
        )));
    }
    let text = match (old, key) {
        (Some(mut w), Some(k)) => {
            w[k] = crate::json::to_value(sc).map_err(|e| crate::Error::json(path, e))?;
            crate::json::to_string_pretty(&w)
        }
        _ => crate::json::to_string_pretty(sc),
    }
    .map_err(|e| crate::Error::json(path, e))?;
    if let Some(dir) = Path::new(path).parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir).map_err(|e| crate::Error::io(dir, e))?;
        }
    }
    std::fs::write(path, text).map_err(|e| crate::Error::io(path, e))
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
            _ => return Err(crate::Error::InvalidInput(format!("view \"{name}\" has no frame or size: `sight view <scene> {name} --frame <png>` or --size W,H"))),
        };
        out.insert(name.clone(), s);
    }
    Ok(out)
}

pub(super) fn solve_and_save(ctx: &Ctx, path: &str, sc: &mut Scene, changed: Option<String>) -> R<Value> {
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
            return Ok(
                json!({ "ok": false, "saved": path, "changed": changed, "waiting": e, "next": next_step(ctx, sc, path, None) }),
            );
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
            Ok(
                json!({ "ok": false, "saved": path, "changed": changed, "waiting": e, "next": next_step(ctx, sc, path, None) }),
            )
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
        return format!(
            "say what to measure: sight measure {path} distance A B (or rise, plan, z, diameter, angle)"
        );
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
