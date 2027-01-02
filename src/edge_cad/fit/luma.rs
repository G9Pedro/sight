//! Linear-light luma of a crop. NaN pixels are masked.
use super::math::median;
use crate::error::Result;
use crate::geom::V2;
use crate::image::Img;

/// `[x, y, w, h]` in full-frame pixels.
pub type Mask = [f64; 4];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Encoding {
    #[default]
    Srgb,
    Linear,
}
crate::json::strings!(Encoding { Srgb: "srgb", Linear: "linear" });

pub(super) fn srgb_to_linear(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

impl Encoding {
    pub(super) fn linear(self, v: f64) -> f64 {
        match self {
            Encoding::Srgb => srgb_to_linear(v),
            Encoding::Linear => v,
        }
    }

    /// Linear value of each 8-bit level, where `black` is 0 and `range` levels span 1.
    pub(super) fn table(self, black: f64, range: f64) -> [f32; 256] {
        std::array::from_fn(|i| self.linear(((i as f64 - black) / range).clamp(0.0, 1.0)) as f32)
    }
}

/// Full-frame pixel = `origin + i / scale`.
#[derive(Clone, Debug)]
pub struct Luma {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) data: Vec<f32>,
    pub(super) origin: V2,
    pub(super) scale: f64,
    /// Robust sigma of pixel-to-pixel differences.
    pub(super) noise: f64,
}

impl Luma {
    /// From linear-light values.
    pub fn new(
        width: usize,
        height: usize,
        mut data: Vec<f32>,
        origin: V2,
        scale: f64,
        masks: &[Mask],
    ) -> Result<Luma> {
        if width == 0 || height == 0 || width.checked_mul(height) != Some(data.len()) {
            return Err(format!("image of {width}x{height} holds {} values", data.len()).into());
        }
        if !(scale > 0.0 && scale.is_finite()) || !origin.iter().all(|v| v.is_finite()) {
            return Err("image needs a positive scale and a finite origin".into());
        }
        let cell = |v: f64, o: f64, n: usize| ((v - o) * scale).ceil().clamp(0.0, n as f64) as usize;
        for &[mx, my, mw, mh] in masks {
            let (x0, x1) = (cell(mx, origin[0], width), cell(mx + mw, origin[0], width));
            let (y0, y1) = (cell(my, origin[1], height), cell(my + mh, origin[1], height));
            if x1 > x0 {
                for y in y0..y1 {
                    data[y * width + x0..y * width + x1].fill(f32::NAN);
                }
            }
        }
        let noise = estimate_noise(&data, width, height);
        Ok(Luma { width, height, data, origin, scale, noise })
    }

    /// From an 8-bit grey crop.
    pub fn from_gray(
        px: &[u8],
        width: usize,
        height: usize,
        origin: V2,
        scale: f64,
        encoding: Encoding,
        masks: &[Mask],
    ) -> Result<Luma> {
        let t = encoding.table(0.0, 255.0);
        Luma::new(width, height, px.iter().map(|&v| t[usize::from(v)]).collect(), origin, scale, masks)
    }

    /// From the rectangle `[x, y, w, h]` of an RGB image whose first pixel lies at `origin`.
    pub fn from_rgb(
        img: &Img,
        rect: [usize; 4],
        origin: V2,
        scale: f64,
        encoding: Encoding,
        masks: &[Mask],
    ) -> Result<Luma> {
        let [x, y, w, h] = rect;
        if x.saturating_add(w) > img.w || y.saturating_add(h) > img.h || img.px.len() != img.w * img.h * 3 {
            return Err("crop lies outside the image".into());
        }
        let t = encoding.table(0.0, 255.0);
        let mut data = Vec::with_capacity(w * h);
        for row in y..y + h {
            let line = &img.px[3 * (row * img.w + x)..3 * (row * img.w + x + w)];
            data.extend(line.chunks_exact(3).map(|c| {
                0.2126 * t[usize::from(c[0])] + 0.7152 * t[usize::from(c[1])] + 0.0722 * t[usize::from(c[2])]
            }));
        }
        Luma::new(w, h, data, [origin[0] + x as f64 / scale, origin[1] + y as f64 / scale], scale, masks)
    }

    pub fn size(&self) -> [usize; 2] {
        [self.width, self.height]
    }

    pub fn origin(&self) -> V2 {
        self.origin
    }

    pub fn scale(&self) -> f64 {
        self.scale
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub(super) fn local(&self, p: V2) -> V2 {
        [(p[0] - self.origin[0]) * self.scale, (p[1] - self.origin[1]) * self.scale]
    }
}

fn estimate_noise(d: &[f32], w: usize, h: usize) -> f64 {
    if w < 3 || h < 3 {
        return 0.0;
    }
    let stride = (((w * h) as f64 / 4000.0).sqrt() as usize).max(1);
    let mut s = Vec::with_capacity(4200);
    for y in (1..h - 1).step_by(stride) {
        for x in (1..w - 1).step_by(stride) {
            let i = y * w + x;
            // Second difference: variance 6 sigma^2 for white noise.
            let v = 2.0 * f64::from(d[i]) - f64::from(d[i - 1]) - f64::from(d[i + 1]);
            if v.is_finite() {
                s.push(v.abs());
            }
        }
    }
    if s.is_empty() {
        0.0
    } else {
        1.4826 * median(&mut s) / 6f64.sqrt()
    }
}
