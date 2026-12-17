use std::{io::Read, path::Path};
#[derive(Debug, Default, Clone, Copy)]
pub struct Metadata {
    pub focal_mm: Option<f64>,
    pub focal_35mm: Option<f64>,
    pub calibrated_focal_px: Option<f64>,
}
impl Metadata {
    /// Assumes square pixels. A physical focal length alone cannot determine field of view.
    pub fn focal_px(&self, w: usize, h: usize) -> Option<f64> {
        if w == 0 || h == 0 {
            return None;
        }
        self.calibrated_focal_px
            .or_else(|| Some(self.focal_35mm? * (w as f64).hypot(h as f64) / 36f64.hypot(24.)))
    }
}
pub fn read_metadata(path: &Path) -> crate::error::Result<Metadata> {
    let mut buf = Vec::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(512 * 1024).read_to_end(&mut buf))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(metadata(&buf))
}
fn positive(v: f64) -> Option<f64> {
    (v.is_finite() && v > 0.).then_some(v)
}
fn xmp(bytes: &[u8], m: &mut Metadata) {
    let Ok(xml) = std::str::from_utf8(bytes) else {
        return;
    };
    for key in ["drone-dji:CalibratedFocalLength", "drone-dji:CalibratedFocalLengthInPixels"] {
        for suffix in xml.split(key).skip(1) {
            let s = suffix.trim_start();
            let value = if let Some(s) = s.strip_prefix('>') {
                s.split('<').next()
            } else if let Some(s) = s.strip_prefix('=') {
                let s = s.trim_start();
                match s.as_bytes().first() {
                    Some(b'"' | b'\'') => s[1..].split(s.as_bytes()[0] as char).next(),
                    _ => None,
                }
            } else {
                None
            };
            if let Some(f) = value.and_then(|s| s.trim().parse().ok()).and_then(positive) {
                m.calibrated_focal_px = Some(f);
                return;
            }
        }
    }
}
fn tiff(b: &[u8], m: &mut Metadata) -> Option<()> {
    let le = match b.get(..4)? {
        b"II*\0" => true,
        b"MM\0*" => false,
        _ => return None,
    };
    let short = |v: &[u8]| {
        let a = [v[0], v[1]];
        if le {
            u16::from_le_bytes(a)
        } else {
            u16::from_be_bytes(a)
        }
    };
    let long = |v: &[u8]| {
        let a = [v[0], v[1], v[2], v[3]];
        if le {
            u32::from_le_bytes(a)
        } else {
            u32::from_be_bytes(a)
        }
    };
    let mut offset = long(b.get(4..8)?) as usize;
    for _ in 0..2 {
        let dir = b.get(offset..)?;
        let count = short(dir.get(..2)?) as usize;
        let mut exif = None;
        for entry in dir[2..].chunks_exact(12).take(count) {
            let val = &entry[8..];
            if long(&entry[4..]) != 1 {
                continue;
            }
            match (short(entry), short(&entry[2..])) {
                (0x8769, 4) => exif = Some(long(val) as usize),
                (0xa405, 3) => m.focal_35mm = positive(short(val) as f64),
                (0x920a, 5) => {
                    if let Some(r) = b.get(long(val) as usize..).and_then(|v| v.get(..8)) {
                        m.focal_mm = positive(long(r) as f64 / long(&r[4..]) as f64)
                    }
                }
                _ => (),
            }
        }
        offset = exif?;
    }
    Some(())
}
/// Best effort. Corrupt or absent metadata never prevents decoding the image.
pub fn metadata(bytes: &[u8]) -> Metadata {
    let mut m = Metadata::default();
    if let Some(mut s) = bytes.strip_prefix(&[255, 216]) {
        while let Some(rest) = s.strip_prefix(&[255]) {
            s = rest;
            while s.first() == Some(&255) {
                s = &s[1..]
            }
            let Ok(marker) = super::byte(&mut s) else {
                break;
            };
            if matches!(marker, 217 | 218) {
                break;
            }
            let Ok(len) = super::word(&mut s) else { break };
            if len < 2 {
                break;
            }
            let Ok(data) = super::take(&mut s, len - 2) else {
                break;
            };
            if marker == 225 {
                if let Some(b) = data.strip_prefix(b"Exif\0\0") {
                    tiff(b, &mut m);
                } else if let Some(b) = data.strip_prefix(b"http://ns.adobe.com/xap/1.0/\0") {
                    xmp(b, &mut m)
                }
            }
        }
    } else if let Some(mut s) = bytes.strip_prefix(b"\x89PNG\r\n\x1a\n") {
        while let Ok(len) = super::long(&mut s) {
            let Ok(tag) = super::take(&mut s, 4) else {
                break;
            };
            let Ok(data) = super::take(&mut s, len) else {
                break;
            };
            if super::take(&mut s, 4).is_err() {
                break;
            }
            if tag == b"eXIf" {
                tiff(data, &mut m);
            }
            if tag == b"iTXt" && data.starts_with(b"XML:com.adobe.xmp\0\0") {
                xmp(data, &mut m)
            }
        }
    } else {
        tiff(bytes, &mut m);
    }
    m
}
