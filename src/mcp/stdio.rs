use super::{handle_request, json, Ctx, Priors, Value, R};
use std::io::{BufRead, BufReader, Read, Write};
pub fn serve_stdio() -> R<()> {
    let priors = Priors::load(&[])?;
    let ctx = Ctx { priors, no_solve: false, pretty: false, full: false };
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();

    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Support both Content-Length framed stdio and newline-delimited JSON
        let (parsed, framed) = if let Some((_, length)) =
            trimmed.split_once(':').filter(|(name, _)| name.eq_ignore_ascii_case("content-length"))
        {
            let len: usize = length
                .trim()
                .parse()
                .map_err(|_| crate::Error::Format("invalid Content-Length header".into()))?;
            // Consume remaining headers until empty line
            loop {
                line.clear();
                let hn = reader.read_line(&mut line)?;
                if hn == 0 || line.trim().is_empty() {
                    break;
                }
            }
            // Allocate only for bytes actually received, even if a frame is truncated.
            let mut buf = Vec::new();
            reader.by_ref().take(len as u64).read_to_end(&mut buf)?;
            if buf.len() != len {
                return Err(crate::Error::Format("truncated MCP frame".into()));
            }
            (crate::json::from_slice(&buf), true)
        } else {
            (crate::json::from_str(trimmed), false)
        };

        let req: Value = match parsed {
            Ok(v) => v,
            Err(e) => {
                let err = json!({ "jsonrpc": "2.0", "id": Value::Null, "error": { "code": -32700, "message": format!("parse error: {e}") } });
                write_response(&mut writer, &err, framed)?;
                continue;
            }
        };
        if let Some(resp) = handle_request(&req, &ctx) {
            write_response(&mut writer, &resp, framed)?;
        }
    }
    Ok(())
}

fn write_response(w: &mut impl Write, resp: &Value, framed: bool) -> R<()> {
    let body = crate::json::to_string(resp)?;
    if framed {
        write!(w, "Content-Length: {}\r\n\r\n{}", body.len(), body)?;
    } else {
        writeln!(w, "{body}")?;
    }
    Ok(w.flush()?)
}
