//! Tokenization only. Preserve repeated path arguments, including embedded newlines.
use crate::json::IndexMap;
use std::path::PathBuf;

pub struct Args {
    pub pos: Vec<String>,
    pub flags: IndexMap<String, Option<String>>,
    pub videos: Vec<PathBuf>,
}
const SWITCHES: &[&str] = &[
    "no-solve",
    "help",
    "strict",
    "pretty",
    "full",
    "rm",
    "dry",
    "wide",
    "plate",
    "vertical",
    "3d",
    "embed-image",
    "mesh",
    "cad",
    "step",
    "dxf",
    "ply",
    "tiles",
    "normals",
    "render",
    "report",
    "progress",
    "frame-lenses",
    "sparse-only",
    "no-cameras",
    "no-cad",
    "no-grid",
    "md",
    "json",
    "apply",
    "splat",
    "joint",
    "ffmpeg",
];

pub fn parse(args: &[String]) -> Args {
    parse_with_priors(args).0
}

pub(super) fn parse_with_priors(args: &[String]) -> (Args, Vec<String>) {
    let mut priors = Vec::new();
    let mut parsed = Args { pos: Vec::new(), flags: IndexMap::new(), videos: Vec::new() };
    let mut tokens = args.iter().peekable();
    while let Some(token) = tokens.next() {
        if token == "--" {
            parsed.pos.extend(tokens.cloned());
            break;
        }
        let Some(flag) = token.strip_prefix("--") else {
            parsed.pos.push(token.clone());
            continue;
        };
        let (key, value) = if let Some((key, value)) = flag.split_once('=') {
            (key, Some(value.to_owned()))
        } else if SWITCHES.contains(&flag) || tokens.peek().is_none_or(|v| v.starts_with("--")) {
            (flag, None)
        } else {
            (flag, tokens.next().cloned())
        };
        if key == "priors" {
            if let Some(path) = &value {
                priors.push(path.clone());
            }
        } else if key == "video" {
            parsed.videos.push(PathBuf::from(value.as_deref().unwrap_or_default()));
        }
        parsed.flags.insert(key.to_owned(), value);
    }
    (parsed, priors)
}

#[test]
fn repeated_paths_are_opaque() {
    let args = parse(&["auto", "--video=a\nb", "--video", "c", "--", "--video"].map(String::from));
    assert_eq!(args.videos, [PathBuf::from("a\nb"), PathBuf::from("c")]);
    assert_eq!(args.pos, ["auto", "--video"]);
}

#[test]
fn priors_stop_at_positional_delimiter() {
    let (args, priors) = parse_with_priors(
        &["note", "--priors=first.json", "--priors", "second.json", "--", "--priors", "literal"]
            .map(String::from),
    );
    assert_eq!(priors, ["first.json", "second.json"]);
    assert_eq!(args.pos, ["note", "--priors", "literal"]);
}
