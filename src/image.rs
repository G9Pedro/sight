use std::io::BufReader;

#[derive(Clone)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
}

impl Img {
    pub fn new(w: usize, h: usize, c: [u8; 3]) -> Img {
        let mut px = Vec::with_capacity(w * h * 3);
        for _ in 0..w * h {
            px.extend_from_slice(&c);
        }
        Img { w, h, px }
    }
    pub fn get(&self, x: usize, y: usize) -> [u8; 3] {
        let i = (y * self.w + x) * 3;
        [self.px[i], self.px[i + 1], self.px[i + 2]]
    }
    pub fn set(&mut self, x: i64, y: i64, c: [u8; 3]) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let i = (y as usize * self.w + x as usize) * 3;
            self.px[i..i + 3].copy_from_slice(&c);
        }
    }
    pub fn blend(&mut self, x: i64, y: i64, c: [u8; 3], a: f64) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let i = (y as usize * self.w + x as usize) * 3;
            for k in 0..3 {
                self.px[i + k] = (self.px[i + k] as f64 * (1.0 - a) + c[k] as f64 * a).round() as u8;
            }
        }
    }
    pub fn gray(&self, x: f64, y: f64) -> f64 {
        let x = x.clamp(0.0, (self.w - 1) as f64);
        let y = y.clamp(0.0, (self.h - 1) as f64);
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(self.w - 1), (y0 + 1).min(self.h - 1));
        let (fx, fy) = (x - x0 as f64, y - y0 as f64);
        let g = |x: usize, y: usize| {
            let c = self.get(x, y);
            0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64
        };
        g(x0, y0) * (1.0 - fx) * (1.0 - fy) + g(x1, y0) * fx * (1.0 - fy) + g(x0, y1) * (1.0 - fx) * fy + g(x1, y1) * fx * fy
    }
    pub fn sample(&self, x: f64, y: f64) -> [u8; 3] {
        let x = x.clamp(0.0, (self.w - 1) as f64);
        let y = y.clamp(0.0, (self.h - 1) as f64);
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(self.w - 1), (y0 + 1).min(self.h - 1));
        let (fx, fy) = (x - x0 as f64, y - y0 as f64);
        let mut out = [0u8; 3];
        let (a, b, c, d) = (self.get(x0, y0), self.get(x1, y0), self.get(x0, y1), self.get(x1, y1));
        for k in 0..3 {
            out[k] = (a[k] as f64 * (1.0 - fx) * (1.0 - fy) + b[k] as f64 * fx * (1.0 - fy) + c[k] as f64 * (1.0 - fx) * fy + d[k] as f64 * fx * fy).round() as u8;
        }
        out
    }
}

pub fn load(path: &str) -> Result<Img, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if bytes.starts_with(b"\x89PNG") {
        let mut dec = png::Decoder::new(BufReader::new(std::io::Cursor::new(&bytes)));
        dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut r = dec.read_info().map_err(|e| format!("{path}: {e}"))?;
        let mut buf = vec![0; r.output_buffer_size().ok_or("png too large")?];
        let info = r.next_frame(&mut buf).map_err(|e| format!("{path}: {e}"))?;
        let (w, h) = (info.width as usize, info.height as usize);
        let ch = match info.color_type {
            png::ColorType::Grayscale => 1,
            png::ColorType::GrayscaleAlpha => 2,
            png::ColorType::Rgb => 3,
            png::ColorType::Rgba => 4,
            _ => return Err(format!("{path}: unsupported PNG colour type")),
        };
        let mut px = Vec::with_capacity(w * h * 3);
        for i in 0..w * h {
            let s = &buf[i * ch..i * ch + ch];
            if ch < 3 {
                px.extend_from_slice(&[s[0], s[0], s[0]]);
            } else {
                px.extend_from_slice(&s[..3]);
            }
        }
        return Ok(Img { w, h, px });
    }
    if bytes.starts_with(&[0xFF, 0xD8]) {
        let opts = zune_core::options::DecoderOptions::default().jpeg_set_out_colorspace(zune_core::colorspace::ColorSpace::RGB);
        let mut d = zune_jpeg::JpegDecoder::new_with_options(zune_core::bytestream::ZCursor::new(&bytes), opts);
        let px = d.decode().map_err(|e| format!("{path}: {e:?}"))?;
        let (w, h) = d.dimensions().ok_or_else(|| format!("{path}: no JPEG size"))?;
        return Ok(Img { w, h, px });
    }
    Err(format!("{path}: not a PNG or JPEG"))
}

pub fn save_png(img: &Img, path: &str) -> Result<(), String> {
    if let Some(d) = std::path::Path::new(path).parent() {
        if !d.as_os_str().is_empty() {
            std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
        }
    }
    let f = std::fs::File::create(path).map_err(|e| format!("{path}: {e}"))?;
    let mut e = png::Encoder::new(std::io::BufWriter::new(f), img.w as u32, img.h as u32);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    e.set_compression(png::Compression::Fast);
    let mut wr = e.write_header().map_err(|e| e.to_string())?;
    wr.write_image_data(&img.px).map_err(|e| e.to_string())
}

const GLYPHS: &[(char, [u8; 5])] = &[
    ('0', [7, 5, 5, 5, 7]),
    ('1', [2, 6, 2, 2, 7]),
    ('2', [7, 1, 7, 4, 7]),
    ('3', [7, 1, 3, 1, 7]),
    ('4', [5, 5, 7, 1, 1]),
    ('5', [7, 4, 7, 1, 7]),
    ('6', [7, 4, 7, 5, 7]),
    ('7', [7, 1, 1, 2, 2]),
    ('8', [7, 5, 7, 5, 7]),
    ('9', [7, 5, 7, 1, 7]),
    ('-', [0, 0, 7, 0, 0]),
    ('.', [0, 0, 0, 0, 2]),
    (',', [0, 0, 0, 2, 4]),
];

pub fn text_width(s: &str, k: i64) -> i64 {
    s.chars().count() as i64 * 4 * k
}

pub fn text(img: &mut Img, x: i64, y: i64, s: &str, k: i64, fg: [u8; 3], bg: [u8; 3]) {
    let w = text_width(s, k);
    for yy in y - k..y + 6 * k {
        for xx in x - k..x + w {
            img.blend(xx, yy, bg, 0.75);
        }
    }
    for (i, ch) in s.chars().enumerate() {
        let Some((_, g)) = GLYPHS.iter().find(|(c, _)| *c == ch) else { continue };
        for (r, bits) in g.iter().enumerate() {
            for c in 0..3 {
                if bits >> (2 - c) & 1 == 1 {
                    for dy in 0..k {
                        for dx in 0..k {
                            img.set(x + i as i64 * 4 * k + c * k + dx, y + r as i64 * k + dy, fg);
                        }
                    }
                }
            }
        }
    }
}

pub fn line(img: &mut Img, a: [f64; 2], b: [f64; 2], c: [u8; 3], alpha: f64) {
    let n = ((b[0] - a[0]).abs().max((b[1] - a[1]).abs()).ceil() as usize).max(1);
    for i in 0..=n {
        let t = i as f64 / n as f64;
        img.blend((a[0] + (b[0] - a[0]) * t).round() as i64, (a[1] + (b[1] - a[1]) * t).round() as i64, c, alpha);
    }
}
