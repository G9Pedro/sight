//! Convert documented MCP options to the same validated commands as the CLI.
//! Keep values opaque. A path beginning with "--" is still a positional path.
use super::{Ctx, Value, R};
use crate::json::{Decode, IndexMap};

struct Params<'a>(&'a Value);

impl<'a> Params<'a> {
    fn required(&self, key: &str) -> R<&'a str> {
        Ok(self.0[key]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("missing required argument: {key}"))?)
    }

    fn optional<T: Decode>(&self, key: &str) -> R<Option<T>> {
        Ok(self.0.get(key).map(T::decode).transpose().map_err(|e| format!("invalid argument {key}: {e}"))?)
    }

    fn scene(&self, ctx: &Ctx) -> R<Value> {
        let path = self.required("scene")?;
        let action = self.required("action")?;
        let local = Ctx {
            priors: ctx.priors.clone(),
            no_solve: false,
            pretty: false,
            full: self.optional("full")?.unwrap_or(false),
        };
        let mut argv = vec![action.to_owned()];
        match action {
            "batch" => {
                return crate::cli::batch(&local, path, crate::priors::strip_bom(self.required("commands")?))
            }
            "next" => {
                if let Some(top) = self.optional::<usize>("top")? {
                    argv.push(format!("--top={top}"));
                }
            }
            "solve" => {
                if let Some(model) = self.optional::<String>("model")? {
                    argv.push(format!("--model={model}"));
                }
            }
            "init" | "explain" | "validate" | "predict" => {}
            other => {
                return Err(crate::Error::InvalidInput(format!("unknown sight_scene action \"{other}\"")))
            }
        }
        argv.extend(["--".to_owned(), path.to_owned()]);
        crate::cli::exec_value(argv, &local)
    }

    fn query(&self, ctx: &Ctx) -> R<Value> {
        let mut pos = vec!["query".into(), self.required("input")?.into(), self.required("subquery")?.into()];
        pos.extend(self.optional::<Vec<String>>("args")?.unwrap_or_default());
        let mut flags = IndexMap::new();
        if let Some(raw) = self.0.get("flags") {
            for (key, value) in raw.as_object().ok_or("query flags must be an object")? {
                let text = match value {
                    Value::String(s) => s.clone(),
                    Value::Number(_) | Value::Bool(_) => value.to_string(),
                    _ => return Err(crate::Error::InvalidInput(format!("invalid scalar query flag {key}"))),
                };
                flags.insert(key.clone(), Some(text));
            }
        }
        crate::query::run(&pos, &flags, &ctx.priors)
    }

    fn command(&self, name: &str, ctx: &Ctx) -> R<Value> {
        use Kind::*;
        let mut positional = Vec::new();
        let mut argv = Vec::new();
        let (command, fields): (&str, &[(&str, &str, Kind)]) = match name {
            "sight_auto" => {
                argv.push(format!("--out={}", self.required("out")?));
                for video in self.optional::<Vec<String>>("video")?.unwrap_or_default() {
                    argv.push(format!("--video={video}"));
                }
                (
                    "auto",
                    &[
                        ("input", "input", Text),
                        ("quality", "quality", Text),
                        ("control", "control", Text),
                        ("roi", "roi", Text),
                        ("focalPrior", "focal-prior", Text),
                        ("frameLenses", "frame-lenses", Switch),
                        ("sparseOnly", "sparse-only", Switch),
                        ("maxFrames", "max-frames", Count),
                        ("mesh", "mesh", Switch),
                        ("cad", "cad", Switch),
                        ("tiles", "tiles", Switch),
                        ("render", "render", Switch),
                        ("report", "report", Switch),
                    ],
                )
            }
            "sight_render" => {
                positional.push(self.required("input")?);
                (
                    "render",
                    &[
                        ("out", "out", Text),
                        ("views", "views", Text),
                        ("color", "color", Text),
                        ("title", "title", Text),
                        ("width", "width", Count),
                        ("height", "height", Count),
                        ("az", "az", Number),
                        ("el", "el", Number),
                        ("zoom", "zoom", Number),
                        ("frames", "frames", Count),
                    ],
                )
            }
            "sight_mesh" => {
                positional.push(self.required("input")?);
                argv.push(format!("--out={}", self.required("out")?));
                ("mesh", &[("targetTris", "target-tris", Count), ("voxel", "voxel", Number)])
            }
            "sight_tile" => {
                argv.push(format!("--input={}", self.required("input")?));
                argv.push(format!("--out={}", self.required("out")?));
                ("tile", &[("normals", "normals", Switch)])
            }
            "sight_report" => {
                positional.push(self.required("input")?);
                (
                    "report",
                    &[("out", "out", Text), ("title", "title", Text), ("maxPoints", "max-points", Count)],
                )
            }
            "sight_splat" => {
                positional.push(self.required("input")?);
                (
                    "splat",
                    &[
                        ("frames", "frames", Text),
                        ("out", "out", Text),
                        ("steps", "steps", Count),
                        ("maxGaussians", "max-gaussians", Count),
                    ],
                )
            }
            "sight_gpu_bench" => ("gpu-bench", &[("n", "n", Count)]),
            "sight_map" => {
                positional.extend([self.required("action")?, self.required("input")?]);
                (
                    "map",
                    &[
                        ("footprints", "footprints", Text),
                        ("out", "out", Text),
                        ("crs", "crs", Text),
                        ("origin", "origin", Text),
                        ("originHeight", "origin-height", Number),
                    ],
                )
            }
            "sight_model" => {
                positional.push(self.required("input")?);
                argv.push(format!("--out={}", self.required("out")?));
                (
                    "model",
                    &[
                        ("formats", "formats", Text),
                        ("crs", "crs", Text),
                        ("origin", "origin", Text),
                        ("originHeight", "origin-height", Number),
                    ],
                )
            }
            "sight_grab" => {
                positional.push(self.required("source")?);
                argv.push(format!("--out={}", self.required("out")?));
                (
                    "grab",
                    &[
                        ("at", "at", Text),
                        ("start", "start", Text),
                        ("end", "end", Text),
                        ("res", "res", Text),
                        ("every", "every", Number),
                        ("maxFrames", "max-frames", Count),
                        ("select", "select", Text),
                        ("offset", "offset", Number),
                        ("parallax", "parallax", Number),
                        ("overlap", "overlap", Number),
                        ("minFrames", "min-frames", Count),
                        ("focal", "focal", Number),
                        ("review", "review", Text),
                        ("target", "target", Text),
                        ("mask", "mask", Text),
                        ("spec", "spec", Text),
                    ],
                )
            }
            "sight_look" => {
                positional.push(self.required("target")?);
                if self.0.get("view").is_some() {
                    positional.push(self.required("view")?);
                }
                let mode = match self.0.get("mode") {
                    None => "look",
                    Some(_) => self.required("mode")?,
                };
                match mode {
                    "look" | "overlay" => {}
                    "edge-pair" => positional.extend([self.required("pointA")?, self.required("pointB")?]),
                    _ => return Err(crate::Error::InvalidInput(format!("invalid sight_look mode: {mode}"))),
                }
                (mode, &[("out", "out", Text), ("svg", "svg", Text)])
            }
            _ => return Err(crate::Error::InvalidInput(format!("unknown MCP tool \"{name}\""))),
        };
        argv.insert(0, command.to_owned());
        for &(field, flag, kind) in fields {
            if let Some(value) = self.0.get(field) {
                let error = || format!("invalid {name} argument {field}");
                match kind {
                    Switch => {
                        if value.as_bool().ok_or_else(error)? {
                            argv.push(format!("--{flag}"));
                        }
                    }
                    Count => argv.push(format!("--{flag}={}", value.as_u64().ok_or_else(error)?)),
                    Number => argv.push(format!("--{flag}={}", value.as_f64().ok_or_else(error)?)),
                    Text => argv.push(format!("--{flag}={}", value.as_str().ok_or_else(error)?)),
                }
            }
        }
        argv.push("--".into());
        argv.extend(positional.into_iter().map(String::from));
        crate::cli::exec_value(argv, ctx)
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Switch,
    Count,
    Number,
    Text,
}

pub(super) fn call_tool(name: &str, args: &Value, ctx: &Ctx) -> R<Value> {
    if !args.is_object() {
        return Err("tool arguments must be an object".into());
    }
    let p = Params(args);
    match name {
        "sight_prove" | "sight_capture" | "sight_motion" | "sight_edge_cad" => {
            crate::kernel::dispatch(&name.trim_start_matches("sight_").replace('_', "-"), args.clone())
        }
        "sight_doctor" => Ok(crate::inspect::doctor(&ctx.priors)),
        "sight_guide" => Ok(crate::inspect::guide(
            p.optional::<String>("topic")?.as_deref(),
            p.optional("markdown")?.unwrap_or(false),
        )),
        "sight_schema" => crate::inspect::schema_json(p.optional::<String>("command")?.as_deref()),
        "sight_inspect" => crate::inspect::inspect_path(p.required("path")?, ctx),
        "sight_priors" => Ok(crate::cli::prior_list(ctx, p.optional::<String>("query")?.as_deref())),
        "sight_query" => p.query(ctx),
        "sight_cad" => crate::cli::exec_value(crate::command_spec::cad_argv(args)?, ctx),
        "sight_scene" => p.scene(ctx),
        _ => p.command(name, ctx),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::json;
    use crate::priors::Priors;
    #[test]
    fn reject_invalid_arguments_instead_of_silently_selecting_defaults() -> R<()> {
        let ctx = Ctx { priors: Priors::load(&[])?, no_solve: false, pretty: false, full: false };
        for (tool, args) in [
            ("sight_look", json!({"target":"scene.json","mode":"doctor"})),
            ("sight_guide", json!({"markdown":"false"})),
            ("sight_priors", json!({"query":42})),
            ("sight_auto", json!({"out":"ignored","video":true})),
            ("sight_doctor", json!([])),
        ] {
            let request =
                json!({"id":1,"jsonrpc":"2.0","method":"tools/call","params":{"name":tool,"arguments":args}});
            let reply = crate::mcp::handle_request(&request, &ctx).ok_or("missing tool response")?;
            assert_eq!(reply["result"]["isError"], true, "{tool}");
        }
        let guide = call_tool("sight_guide", &json!({"markdown":true}), &ctx)?;
        assert!(guide["markdown"].as_str().is_some());
        Ok(())
    }
}
