//! Document header, reusable arrow markers, frame backdrop and pixel rulers.
use super::{f2, resolve_frame_file, xml_escape, Drawing, SVG_NS};
use std::fmt::Write;
fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { TABLE[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[(n & 63) as usize] as char } else { '=' });
    }
    out
}

impl Drawing<'_> {
    pub(super) fn header(&self, out: &mut String) {
        let Self { palette: ref pal, size: [fw, fh], .. } = *self;

        let _ = writeln!(out, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>");
        let _ = writeln!(
        out,
        "<svg xmlns=\"{SVG_NS}\" width=\"{}\" height=\"{}\" viewBox=\"0 0 {} {}\" font-family=\"ui-monospace, SFMono-Regular, Menlo, Consolas, monospace\">",
        f2(fw), f2(fh), f2(fw), f2(fh)
    );

        let _ = writeln!(out, "  <defs>");
        for (id, col) in [
            ("arr-low", pal.resid_low),
            ("arr-med", pal.resid_med),
            ("arr-high", pal.resid_high),
            ("arr-cal-e", pal.caliper),
            ("arr-bar-e", pal.bar),
            ("arr-sun", pal.shadow),
        ] {
            let _ = writeln!(
            out,
            "    <marker id=\"{id}\" viewBox=\"0 0 8 8\" refX=\"7\" refY=\"4\" markerWidth=\"7\" markerHeight=\"7\" orient=\"auto\"><path d=\"M 0,1 L 8,4 L 0,7 Z\" fill=\"{col}\"/></marker>"
        );
        }
        for (id, col) in [("arr-cal-s", pal.caliper), ("arr-bar-s", pal.bar)] {
            let _ = writeln!(
            out,
            "    <marker id=\"{id}\" viewBox=\"0 0 8 8\" refX=\"1\" refY=\"4\" markerWidth=\"7\" markerHeight=\"7\" orient=\"auto\"><path d=\"M 8,1 L 0,4 L 8,7 Z\" fill=\"{col}\"/></marker>"
        );
        }
        let _ = writeln!(out, "  </defs>");
    }

    pub(super) fn backdrop(&self, out: &mut String) {
        let Self { spec: vs, options: opts, palette: ref pal, scene_path, size: [fw, fh], .. } = *self;

        if let Some(frame) = &vs.frame {
            let _ = writeln!(out, "  <g id=\"backdrop\" data-frame=\"{}\">", xml_escape(frame));
        } else {
            let _ = writeln!(out, "  <g id=\"backdrop\">");
        }
        let _ = writeln!(
            out,
            "    <rect x=\"0\" y=\"0\" width=\"{}\" height=\"{}\" fill=\"{}\"/>",
            f2(fw),
            f2(fh),
            pal.bg
        );
        if opts.embed_image {
            if let Some(frame) = &vs.frame {
                let fpath = resolve_frame_file(scene_path, frame);
                let href = match std::fs::read(&fpath) {
                    Ok(bytes) if bytes.starts_with(b"\x89PNG") => {
                        format!("data:image/png;base64,{}", base64_encode(&bytes))
                    }
                    Ok(bytes) if bytes.starts_with(&[0xFF, 0xD8]) => {
                        format!("data:image/jpeg;base64,{}", base64_encode(&bytes))
                    }
                    _ => xml_escape(frame),
                };
                let _ = writeln!(
                out,
                "    <image x=\"0\" y=\"0\" width=\"{}\" height=\"{}\" href=\"{}\" opacity=\"{}\" preserveAspectRatio=\"none\"/>",
                f2(fw), f2(fh), href, pal.img_opacity
            );
            }
        }
        let _ = writeln!(
        out,
        "    <rect x=\"0.5\" y=\"0.5\" width=\"{}\" height=\"{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.5\"/>",
        f2((fw - 1.0).max(1.0)), f2((fh - 1.0).max(1.0)), pal.border
    );
        let _ = writeln!(out, "  </g>");
    }

    pub(super) fn grid(&self, out: &mut String) {
        let Self { palette: ref pal, grid_step: step, size: [fw, fh], .. } = *self;

        let _ = writeln!(out, "  <g id=\"grid\">");
        let minor = if step >= 200.0 { step / 4.0 } else { step / 2.0 };
        if minor >= 5.0 {
            let mut x = minor;
            while x < fw {
                if (x % step).abs() > 1e-3 && (step - (x % step)).abs() > 1e-3 {
                    let _ = writeln!(
                    out,
                    "    <line x1=\"{}\" y1=\"0\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"0.6\" opacity=\"0.45\"/>",
                    f2(x), f2(x), f2(fh), pal.grid_minor
                );
                }
                x += minor;
            }
            let mut y = minor;
            while y < fh {
                if (y % step).abs() > 1e-3 && (step - (y % step)).abs() > 1e-3 {
                    let _ = writeln!(
                    out,
                    "    <line x1=\"0\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"0.6\" opacity=\"0.45\"/>",
                    f2(y), f2(fw), f2(y), pal.grid_minor
                );
                }
                y += minor;
            }
        }
        let mut x = 0.0;
        while x <= fw + 1e-6 {
            let cx = x.min(fw);
            if cx > 0.0 && cx < fw {
                let _ = writeln!(
                out,
                "    <line x1=\"{}\" y1=\"0\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"0.9\" opacity=\"0.70\"/>",
                f2(cx), f2(cx), f2(fh), pal.grid_major
            );
            }
            let _ = writeln!(
                out,
                "    <line x1=\"{}\" y1=\"0\" x2=\"{}\" y2=\"7\" stroke=\"{}\" stroke-width=\"1.2\"/>",
                f2(cx),
                f2(cx),
                pal.ruler_text
            );
            let _ = writeln!(
                out,
                "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.2\"/>",
                f2(cx),
                f2(fh - 7.0),
                f2(cx),
                f2(fh),
                pal.ruler_text
            );
            if cx > 18.0 && cx < fw - 18.0 {
                let _ = writeln!(
                out,
                "    <text x=\"{}\" y=\"17\" text-anchor=\"middle\" font-size=\"9.5\" fill=\"{}\">{}</text>",
                f2(cx), pal.ruler_text, x.round() as i64
            );
            }
            x += step;
        }
        let mut y = 0.0;
        while y <= fh + 1e-6 {
            let cy = y.min(fh);
            if cy > 0.0 && cy < fh {
                let _ = writeln!(
                out,
                "    <line x1=\"0\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"0.9\" opacity=\"0.70\"/>",
                f2(cy), f2(fw), f2(cy), pal.grid_major
            );
            }
            let _ = writeln!(
                out,
                "    <line x1=\"0\" y1=\"{}\" x2=\"7\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.2\"/>",
                f2(cy),
                f2(cy),
                pal.ruler_text
            );
            let _ = writeln!(
                out,
                "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.2\"/>",
                f2(fw - 7.0),
                f2(cy),
                f2(fw),
                f2(cy),
                pal.ruler_text
            );
            if cy > 18.0 && cy < fh - 18.0 {
                let _ = writeln!(
                out,
                "    <text x=\"10\" y=\"{}\" dominant-baseline=\"central\" font-size=\"9.5\" fill=\"{}\">{}</text>",
                f2(cy), pal.ruler_text, y.round() as i64
            );
            }
            y += step;
        }
        let _ = writeln!(out, "  </g>");
    }
}
