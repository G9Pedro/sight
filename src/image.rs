use std::io::BufReader;

#[derive(Clone)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
}

fn catmull_rom(p0: f64, p1: f64, p2: f64, p3: f64, t: f64) -> f64 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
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
                self.px[i + k] = (self.px[i + k] as f64 * (1.0 - a) + c[k] as f64 * a).round().clamp(0.0, 255.0) as u8;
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
            out[k] = (a[k] as f64 * (1.0 - fx) * (1.0 - fy) + b[k] as f64 * fx * (1.0 - fy) + c[k] as f64 * (1.0 - fx) * fy + d[k] as f64 * fx * fy).round().clamp(0.0, 255.0) as u8;
        }
        out
    }
    pub fn sample_bicubic(&self, x: f64, y: f64) -> [u8; 3] {
        let ix = x.floor() as isize;
        let iy = y.floor() as isize;
        let fx = x - ix as f64;
        let fy = y - iy as f64;
        let wm = (self.w - 1) as isize;
        let hm = (self.h - 1) as isize;
        let mut rows = [[0.0f64; 3]; 4];
        for r in 0..4 {
            let yy = (iy + r as isize - 1).clamp(0, hm) as usize;
            let mut cols = [[0.0f64; 3]; 4];
            for c in 0..4 {
                let xx = (ix + c as isize - 1).clamp(0, wm) as usize;
                let p = self.get(xx, yy);
                cols[c] = [p[0] as f64, p[1] as f64, p[2] as f64];
            }
            for k in 0..3 {
                rows[r][k] = catmull_rom(cols[0][k], cols[1][k], cols[2][k], cols[3][k], fx);
            }
        }
        let mut out = [0u8; 3];
        for k in 0..3 {
            out[k] = catmull_rom(rows[0][k], rows[1][k], rows[2][k], rows[3][k], fy).round().clamp(0.0, 255.0) as u8;
        }
        out
    }
    pub fn mean_luma(&self) -> f64 {
        if self.w == 0 || self.h == 0 {
            return 128.0;
        }
        let step_x = (self.w / 64).max(1);
        let step_y = (self.h / 64).max(1);
        let mut sum = 0.0f64;
        let mut cnt = 0.0f64;
        let mut y = 0;
        while y < self.h {
            let mut x = 0;
            while x < self.w {
                let c = self.get(x, y);
                sum += 0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64;
                cnt += 1.0;
                x += step_x;
            }
            y += step_y;
        }
        sum / cnt.max(1.0)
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
    ('A', [2, 5, 7, 5, 5]),
    ('B', [6, 5, 6, 5, 6]),
    ('C', [7, 4, 4, 4, 7]),
    ('D', [6, 5, 5, 5, 6]),
    ('E', [7, 4, 6, 4, 7]),
    ('F', [7, 4, 6, 4, 4]),
    ('G', [7, 4, 5, 5, 7]),
    ('H', [5, 5, 7, 5, 5]),
    ('I', [7, 2, 2, 2, 7]),
    ('J', [1, 1, 1, 5, 7]),
    ('K', [5, 5, 6, 5, 5]),
    ('L', [4, 4, 4, 4, 7]),
    ('M', [5, 7, 7, 5, 5]),
    ('N', [5, 7, 7, 7, 5]),
    ('O', [7, 5, 5, 5, 7]),
    ('P', [7, 5, 7, 4, 4]),
    ('Q', [7, 5, 5, 7, 1]),
    ('R', [6, 5, 6, 5, 5]),
    ('S', [7, 4, 7, 1, 7]),
    ('T', [7, 2, 2, 2, 2]),
    ('U', [5, 5, 5, 5, 7]),
    ('V', [5, 5, 5, 5, 2]),
    ('W', [5, 5, 7, 7, 5]),
    ('X', [5, 5, 2, 5, 5]),
    ('Y', [5, 5, 2, 2, 2]),
    ('Z', [7, 1, 2, 4, 7]),
    ('-', [0, 0, 7, 0, 0]),
    ('+', [0, 2, 7, 2, 0]),
    ('.', [0, 0, 0, 0, 2]),
    (',', [0, 0, 0, 2, 4]),
    (':', [0, 2, 0, 2, 0]),
    ('/', [1, 1, 2, 4, 4]),
    ('=', [0, 7, 0, 7, 0]),
    ('|', [2, 2, 2, 2, 2]),
    ('%', [5, 1, 2, 4, 5]),
    ('(', [1, 2, 2, 2, 1]),
    (')', [4, 2, 2, 2, 4]),
    ('[', [3, 2, 2, 2, 3]),
    (']', [6, 2, 2, 2, 6]),
    ('@', [7, 5, 7, 4, 7]),
    ('_', [0, 0, 0, 0, 7]),
    ('!', [2, 2, 2, 0, 2]),
    (' ', [0, 0, 0, 0, 0]),
];

pub fn text_width(s: &str, k: i64) -> i64 {
    s.chars().count() as i64 * 4 * k
}

pub fn text(img: &mut Img, x: i64, y: i64, s: &str, k: i64, fg: [u8; 3], bg: [u8; 3]) {
    let w = text_width(s, k);
    for yy in y - k..y + 6 * k {
        for xx in x - k..x + w {
            img.blend(xx, yy, bg, 0.78);
        }
    }
    for (i, ch) in s.chars().enumerate() {
        let up = ch.to_ascii_uppercase();
        let Some((_, g)) = GLYPHS.iter().find(|(c, _)| *c == up) else { continue };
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

pub fn rect_fill(img: &mut Img, x0: i64, y0: i64, x1: i64, y1: i64, c: [u8; 3], alpha: f64) {
    let xa = x0.max(0);
    let ya = y0.max(0);
    let xb = x1.min(img.w as i64 - 1);
    let yb = y1.min(img.h as i64 - 1);
    for y in ya..=yb {
        for x in xa..=xb {
            img.blend(x, y, c, alpha);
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

pub fn thick_line(img: &mut Img, a: [f64; 2], b: [f64; 2], radius: i64, c: [u8; 3], alpha: f64) {
    let n = ((b[0] - a[0]).abs().max((b[1] - a[1]).abs()).ceil() as usize).max(1);
    for i in 0..=n {
        let t = i as f64 / n as f64;
        let px = (a[0] + (b[0] - a[0]) * t).round() as i64;
        let py = (a[1] + (b[1] - a[1]) * t).round() as i64;
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy <= radius * radius {
                    img.blend(px + dx, py + dy, c, alpha);
                }
            }
        }
    }
}

pub fn dashed_line(img: &mut Img, a: [f64; 2], b: [f64; 2], dash: f64, gap: f64, c: [u8; 3], alpha: f64) {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = dx.hypot(dy);
    if len < 1.0 {
        return;
    }
    let period = (dash + gap).max(2.0);
    let mut s = 0.0;
    while s < len {
        let e = (s + dash).min(len);
        let p0 = [a[0] + dx * (s / len), a[1] + dy * (s / len)];
        let p1 = [a[0] + dx * (e / len), a[1] + dy * (e / len)];
        line(img, p0, p1, c, alpha);
        s += period;
    }
}

pub fn arrow(img: &mut Img, a: [f64; 2], b: [f64; 2], c: [u8; 3], alpha: f64) {
    thick_line(img, a, b, 1, c, alpha);
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = dx.hypot(dy);
    if len < 4.0 {
        return;
    }
    let (ux, uy) = (dx / len, dy / len);
    let head = (len * 0.3).clamp(5.0, 12.0);
    let wing = head * 0.5;
    let p1 = [b[0] - head * ux + wing * uy, b[1] - head * uy - wing * ux];
    let p2 = [b[0] - head * ux - wing * uy, b[1] - head * uy + wing * ux];
    thick_line(img, b, p1, 1, c, alpha);
    thick_line(img, b, p2, 1, c, alpha);
}

pub fn crosshair(img: &mut Img, p: [f64; 2], inner: f64, outer: f64, c: [u8; 3], alpha: f64) {
    line(img, [p[0] - outer, p[1]], [p[0] - inner, p[1]], c, alpha);
    line(img, [p[0] + inner, p[1]], [p[0] + outer, p[1]], c, alpha);
    line(img, [p[0], p[1] - outer], [p[0], p[1] - inner], c, alpha);
    line(img, [p[0], p[1] + inner], [p[0], p[1] + outer], c, alpha);
}

pub fn ellipse_outline(img: &mut Img, center: [f64; 2], rx: f64, ry: f64, c: [u8; 3], alpha: f64) {
    let segs = 48usize;
    for i in 0..segs {
        let a = i as f64 / segs as f64 * std::f64::consts::TAU;
        let b = (i + 1) as f64 / segs as f64 * std::f64::consts::TAU;
        line(img, [center[0] + rx * a.cos(), center[1] + ry * a.sin()], [center[0] + rx * b.cos(), center[1] + ry * b.sin()], c, alpha);
    }
}
