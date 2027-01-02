//! `sight solve --model`.
use super::*;
use crate::solve::model_start;
use std::path::{absolute, Component, PathBuf};

fn scene_dir(scene: &str) -> PathBuf {
    Path::new(scene).parent().map(Path::to_path_buf).unwrap_or_default()
}

/// Anchor a scene's relative model path at the scene file.
pub(super) fn anchor(sc: &mut Scene, scene: &str) {
    if let Some(model) = sc.model.as_mut() {
        model.base = scene_dir(scene);
    }
}

fn normalized(path: &Path) -> R<PathBuf> {
    let full = absolute(if path.as_os_str().is_empty() { Path::new(".") } else { path })?;
    let mut out = PathBuf::new();
    for part in full.components() {
        match part {
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    Ok(out)
}

/// `target` as seen from `dir`, or absolute when they share no root.
fn relative(target: &Path, dir: &Path) -> PathBuf {
    let (t, d): (Vec<_>, Vec<_>) = (target.components().collect(), dir.components().collect());
    let common = t.iter().zip(&d).take_while(|(a, b)| a == b).count();
    if common == 0 {
        return target.to_path_buf();
    }
    let mut out: PathBuf = d[common..].iter().map(|_| Component::ParentDir).collect();
    out.extend(&t[common..]);
    out
}

/// Apply `--model <path>` or `--model none` to the scene.
pub(super) fn apply_flag(sc: &mut Scene, scene: &str, a: &Args) -> R<()> {
    if !a.flags.contains_key("model") {
        return Ok(());
    }
    let given = a.get("model").filter(|g| !g.is_empty()).ok_or("--model needs a model.json path or none")?;
    if given == "none" {
        sc.model = None;
        return Ok(());
    }
    let file = model_start::model_file(Path::new(given));
    let doc = model_start::load(&file)?;
    let dir = scene_dir(scene);
    let stored = if file.is_absolute() { file } else { relative(&normalized(&file)?, &normalized(&dir)?) };
    let stored = stored.to_string_lossy().into_owned();
    let stored = if cfg!(windows) { stored.replace('\\', "/") } else { stored };
    let frames = match sc.model.take() {
        Some(old) if old.path == stored => old.frames,
        _ => IndexMap::new(),
    };
    sc.model = Some(ModelSpec { path: stored, frames, base: dir });
    // A failed solve still saves the scene, so refuse a foreign model here.
    match sizes(sc, scene) {
        Ok(sizes) if !sizes.is_empty() => model_start::check(sc, &doc, &sizes),
        _ => Ok(()),
    }
}
