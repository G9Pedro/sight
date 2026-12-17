use super::*;
use std::path::PathBuf;

pub(crate) fn run_auto(flags: &IndexMap<String, Option<String>>, videos: Vec<PathBuf>) -> R<Value> {
    let args = crate::auto::parse_inputs(flags, videos)?;
    let mut out = crate::auto::run(&args)?;
    if flags.contains_key("tiles") {
        crate::auto::write_tiles(&args.out, &mut out);
    }
    if flags.contains_key("render") {
        crate::auto::write_renders(&args.out, &mut out);
    }
    if flags.contains_key("report") {
        crate::auto::write_report(&args.out, &mut out);
    }
    if flags.contains_key("splat") {
        crate::auto::write_splat(&args.out, args.input.as_deref(), &mut out);
    }
    Ok(out)
}

pub(crate) fn prior_list(ctx: &Ctx, query: Option<&str>) -> Value {
    let q = query.map(|s| s.to_lowercase());
    let list: Vec<Value> = ctx
                .priors
                .objects
                .iter()
                .filter(|(id, o)| {
                    q.as_ref().is_none_or(|q| {
                        id.contains(q.as_str())
                            || o.name.as_deref().unwrap_or("").to_lowercase().contains(q.as_str())
                            || o.category.as_deref().unwrap_or("").to_lowercase().contains(q.as_str())
                    })
                })
                .map(|(id, o)| json!({ "id": id, "category": o.category, "name": o.name, "dims": o.all_dims(), "sigma": o.sigma, "basis": o.basis, "source": o.source }))
                .collect();
    json!({ "ok": true, "count": list.len(), "priors": list, "use": "bar A B <id>.<dim>, e.g. bar a b container-20.length or pickup-f150-supercrew-55.wheelbase" })
}
