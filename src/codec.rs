//! In-memory codecs. All decoders return packed RGB8, ignoring alpha as in Img.
use crate::image::Img;
mod deflate;
mod jpeg;
mod metadata;
mod png;
pub use jpeg::encode as encode_jpeg;
pub use metadata::{metadata, read_metadata, Metadata};
pub use png::encode as encode_png;

type Result<T> = std::result::Result<T, &'static str>;
fn pixels(w: usize, h: usize) -> Result<usize> {
    w.checked_mul(h)
        .filter(|&n| n > 0 && n <= 100_000_000 && w <= 1_000_000 && h <= 1_000_000)
        .ok_or("invalid or oversized image")
}
fn take<'a>(s: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (head, tail) = s.split_at_checked(n).ok_or("truncated image")?;
    *s = tail;
    Ok(head)
}
fn byte(s: &mut &[u8]) -> Result<u8> {
    Ok(take(s, 1)?[0])
}
fn word(s: &mut &[u8]) -> Result<usize> {
    Ok(u16::from_be_bytes(take(s, 2)?.try_into().map_err(|_| "truncated image field")?) as usize)
}
fn long(s: &mut &[u8]) -> Result<usize> {
    Ok(u32::from_be_bytes(take(s, 4)?.try_into().map_err(|_| "truncated image field")?) as usize)
}

/// When requested, return normalized luma before rounding to RGB8.
pub fn decode(bytes: &[u8], luma: bool) -> Result<(Img, Vec<f32>)> {
    if let Some(s) = bytes.strip_prefix(b"\x89PNG\r\n\x1a\n") {
        png::decode(s, luma)
    } else if let Some(s) = bytes.strip_prefix(&[255, 216]) {
        jpeg::decode(s, luma)
    } else {
        Err("not a PNG or JPEG")
    }
}
#[cfg(test)]
mod tests;
