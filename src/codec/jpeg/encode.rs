use super::*;
// ITU-T T.81 Annex K example quantization tables and luminance Huffman tables.
// Both chroma components share the same entropy tables as Y.
const Q: [[u8; 64]; 2] = [
    [
        16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14,
        17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49,
        64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
    ],
    [
        17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47,
        66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    ],
];
const DC: &[u8] = &[0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const AC: &[u8] = &[
    0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125, 1, 2, 3, 0, 4, 17, 5, 18, 33, 49, 65, 6, 19, 81, 97, 7,
    34, 113, 20, 50, 129, 145, 161, 8, 35, 66, 177, 193, 21, 82, 209, 240, 36, 51, 98, 114, 130, 9, 10, 22,
    23, 24, 25, 26, 37, 38, 39, 40, 41, 42, 52, 53, 54, 55, 56, 57, 58, 67, 68, 69, 70, 71, 72, 73, 74, 83,
    84, 85, 86, 87, 88, 89, 90, 99, 100, 101, 102, 103, 104, 105, 106, 115, 116, 117, 118, 119, 120, 121,
    122, 131, 132, 133, 134, 135, 136, 137, 138, 146, 147, 148, 149, 150, 151, 152, 153, 154, 162, 163, 164,
    165, 166, 167, 168, 169, 170, 178, 179, 180, 181, 182, 183, 184, 185, 186, 194, 195, 196, 197, 198, 199,
    200, 201, 202, 210, 211, 212, 213, 214, 215, 216, 217, 218, 225, 226, 227, 228, 229, 230, 231, 232, 233,
    234, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250,
];
type Table = [(u32, u32); 256];
fn codes(data: &[u8]) -> Table {
    let mut table = [(0, 0); 256];
    let mut code = 0;
    let mut i = 16;
    for (n, &count) in data[..16].iter().enumerate() {
        code *= 2;
        for _ in 0..count {
            table[data[i] as usize] = (code, n as u32 + 1);
            i += 1;
            code += 1
        }
    }
    table
}
struct Writer {
    out: Vec<u8>,
    bits: u32,
    n: u32,
    dc: Table,
    ac: Table,
}
impl Writer {
    fn segment(&mut self, tag: u8, bytes: &[u8]) {
        self.out.extend([255, tag]);
        self.out.extend(((bytes.len() + 2) as u16).to_be_bytes());
        self.out.extend(bytes)
    }
    fn put(&mut self, (v, n): (u32, u32)) {
        self.bits = self.bits << n | v;
        self.n += n;
        while self.n >= 8 {
            self.n -= 8;
            let x = (self.bits >> self.n) as u8;
            self.out.push(x);
            if x == 255 {
                self.out.push(0)
            }
        }
    }
    fn value(&mut self, dc: bool, run: usize, v: i32) {
        let n = 32 - v.unsigned_abs().leading_zeros();
        self.put(if dc { self.dc[n as usize] } else { self.ac[run * 16 + n as usize] });
        self.put((((v - (v < 0) as i32) as u32) & ((1 << n) - 1), n))
    }
    fn block(&mut self, m: &Matrix, b: &Matrix, q: &[u8; 64], pred: &mut i32) {
        let coeff = transform(&transform(m, b), b);
        let quant = |i: usize| (coeff[ZZ[i] / 8][ZZ[i] % 8] / q[i] as f32).round() as i32;
        let dc = quant(0);
        self.value(true, 0, dc - *pred);
        *pred = dc;
        let mut run = 0;
        for i in 1..64 {
            let v = quant(i);
            if v == 0 {
                run += 1;
                continue;
            }
            while run >= 16 {
                self.put(self.ac[240]);
                run -= 16
            }
            self.value(false, run, v);
            run = 0
        }
        if run != 0 {
            self.put(self.ac[0])
        }
    }
}
/// Baseline JFIF 4:2:0. Extend partial edge blocks with the last valid sample.
pub fn encode(img: &Img, quality: u8) -> Result<Vec<u8>> {
    let (w, h) = (img.w, img.h);
    if w > 65535 || h > 65535 || pixels(w, h)? * 3 != img.px.len() {
        return Err("invalid JPEG input");
    }
    let mut writer = Writer { out: vec![255, 216], bits: 0, n: 0, dc: codes(DC), ac: codes(AC) };
    writer.segment(224, b"JFIF\0\x01\x01\0\0\x01\0\x01\0\0");
    let quality = quality.clamp(1, 100) as u32;
    let scale = if quality < 50 { 5000 / quality } else { 200 - 2 * quality };
    let q = Q.map(|table| ZZ.map(|j| ((table[j] as u32 * scale + 50) / 100).clamp(1, 255) as u8));
    for (i, table) in q.iter().enumerate() {
        let mut seg = vec![i as u8];
        seg.extend(table);
        writer.segment(219, &seg)
    }
    writer.segment(
        192,
        &[8, (h >> 8) as u8, h as u8, (w >> 8) as u8, w as u8, 3, 1, 34, 0, 2, 17, 1, 3, 17, 1],
    );
    for (id, table) in [(0, DC), (16, AC)] {
        let mut seg = vec![id];
        seg.extend(table);
        writer.segment(196, &seg)
    }
    writer.segment(218, &[3, 1, 0, 2, 0, 3, 0, 0, 63, 0]);
    let b = basis();
    let bt = std::array::from_fn(|i| std::array::from_fn(|j| b[j][i]));
    let mut pred = [0; 3];
    for top in (0..h).step_by(16) {
        for left in (0..w).step_by(16) {
            let mut y = [[[0.; 8]; 8]; 4];
            let mut cb = [[0.; 8]; 8];
            let mut cr = [[0.; 8]; 8];
            for j in 0..16 {
                for i in 0..16 {
                    let [r, g, b] = img.get((left + i).min(w - 1), (top + j).min(h - 1)).map(|x| x as f32);
                    y[j / 8 * 2 + i / 8][j % 8][i % 8] = 0.299 * r + 0.587 * g + 0.114 * b - 128.;
                    cb[j / 2][i / 2] += 0.25 * (-0.168736 * r - 0.331264 * g + 0.5 * b);
                    cr[j / 2][i / 2] += 0.25 * (0.5 * r - 0.418688 * g - 0.081312 * b)
                }
            }
            for block in &y {
                writer.block(block, &bt, &q[0], &mut pred[0])
            }
            writer.block(&cb, &bt, &q[1], &mut pred[1]);
            writer.block(&cr, &bt, &q[1], &mut pred[2])
        }
    }
    writer.put((127, 7));
    writer.out.extend([255, 217]);
    Ok(writer.out)
}
