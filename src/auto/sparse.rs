//! `sight auto --sparse-only`: solve cameras and tracks without dense surfaces.
use crate::auto_types::{AutoArgs, IngestedPacket};

pub(super) fn check_args(args: &AutoArgs) -> crate::error::Result<()> {
    if !args.sparse_only {
        return Ok(());
    }
    let needs_dense = [
        ("--masks", args.masks.is_some()),
        ("--mesh", args.mesh),
        ("--cad", args.cad),
        ("--roi", args.roi.is_some()),
    ];
    match needs_dense.iter().find(|(_, on)| *on) {
        Some((flag, _)) => Err(format!("--sparse-only cannot be combined with {flag}").into()),
        None => Ok(()),
    }
}

/// Masked captures take cameras from outlines, so skipping that stage would change the solve.
/// A `--requests` file that only gives scale hints is accepted.
pub(super) fn check_packet(args: &AutoArgs, packet: &IngestedPacket) -> crate::error::Result<()> {
    check_args(args)?;
    if args.sparse_only && packet.has_masks {
        return Err("--sparse-only cannot solve masked captures".into());
    }
    if args.sparse_only && !packet.requests.is_empty() {
        return Err("--sparse-only cannot answer measurement requests".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(extra: &[&str]) -> crate::error::Result<crate::auto_types::AutoArgs> {
        let argv: Vec<String> = ["auto", "--sparse-only", "--input", "in", "--out", "o"]
            .iter()
            .chain(extra)
            .map(|s| s.to_string())
            .collect();
        crate::auto::parse_args(&crate::cli::parse(&argv).flags)
    }

    #[test]
    fn sparse_only_refuses_dense_outputs_and_masks() {
        let args = parse(&[]).unwrap();
        assert!(args.sparse_only);
        assert!(parse(&["--mesh"]).is_err() && parse(&["--cad"]).is_err());
        assert!(parse(&["--masks", "m"]).is_err());
        assert!(check_packet(&args, &IngestedPacket::default()).is_ok());
        let masked = IngestedPacket { has_masks: true, ..Default::default() };
        assert!(check_packet(&args, &masked).is_err());
        assert!(check_packet(&AutoArgs::default(), &masked).is_ok());
    }

    #[test]
    fn sparse_only_accepts_solve_options_and_refuses_measurements() {
        let args = parse(&["--quality", "draft", "--frame-lenses", "--requests", "r.json"]).unwrap();
        assert!(args.sparse_only && args.frame_lenses);
        let asked = IngestedPacket { requests: vec![Default::default()], ..Default::default() };
        assert!(check_packet(&args, &asked).is_err());
        assert!(check_packet(&AutoArgs::default(), &asked).is_ok());
    }
}
