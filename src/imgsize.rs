use std::io::Read;

pub fn image_size(path: &str) -> crate::error::Result<[f64; 2]> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut buf = vec![0u8; 1 << 16];
    let n = f.read(&mut buf).map_err(|e| format!("{path}: {e}"))?;
    let b = &buf[..n];
    if b.len() >= 24 && &b[..8] == b"\x89PNG\r\n\x1a\n" {
        let w = u32::from_be_bytes([b[16], b[17], b[18], b[19]]);
        let h = u32::from_be_bytes([b[20], b[21], b[22], b[23]]);
        return Ok([w as f64, h as f64]);
    }
    if b.len() >= 4 && b[0] == 0xFF && b[1] == 0xD8 {
        let mut all = b.to_vec();
        f.read_to_end(&mut all).ok();
        let mut i = 2;
        while i + 9 < all.len() {
            if all[i] != 0xFF {
                i += 1;
                continue;
            }
            let m = all[i + 1];
            if m == 0xD8 || m == 0x01 || (0xD0..=0xD7).contains(&m) || m == 0xFF {
                i += if m == 0xFF { 1 } else { 2 };
                continue;
            }
            let len = u16::from_be_bytes([all[i + 2], all[i + 3]]) as usize;
            if (0xC0..=0xCF).contains(&m) && m != 0xC4 && m != 0xC8 && m != 0xCC {
                let h = u16::from_be_bytes([all[i + 5], all[i + 6]]);
                let w = u16::from_be_bytes([all[i + 7], all[i + 8]]);
                return Ok([w as f64, h as f64]);
            }
            i += 2 + len;
        }
        return Err(crate::Error::InvalidInput(format!("{path}: no frame header in the JPEG")));
    }
    Err(crate::Error::InvalidInput(format!("{path}: not a PNG or JPEG; give the view's --size W,H")))
}
