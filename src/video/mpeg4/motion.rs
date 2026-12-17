//! Half-sample prediction and direct/interpolated B-VOPs (§7.6).
use super::*;
pub(super) type Vector = [i32; 2];
type Vectors = [Vector; 4];

#[derive(Clone, Copy, Default)]
pub(super) struct Motion {
    pub(super) skip: bool,
    vectors: Vectors,
}

fn vector(b: &mut Bits, pred: Vector, fcode: u32) -> R<Vector> {
    let mut out = pred;
    let scale = 1 << (fcode - 1);
    for v in &mut out {
        let delta = i32::from(b.vlc(MVD)?) - 32;
        if delta != 0 {
            let residual = b.get((fcode - 1) as usize)? as i32;
            let diff = delta.signum() * ((delta.abs() - 1) * scale + 1 + residual);
            *v = (*v + diff + 32 * scale).rem_euclid(64 * scale) - 32 * scale;
        }
    }
    Ok(out)
}

fn chroma(mv: Vectors) -> Vector {
    // Table 7-10 also gives the one-vector rule when all four agree.
    std::array::from_fn(|c| {
        let sum = mv.iter().map(|v| v[c]).sum::<i32>();
        2 * sum.div_euclid(16) + [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2][sum.rem_euclid(16) as usize]
    })
}

impl Reconstruction<'_> {
    fn predict(&self, i: usize, k: usize) -> Vector {
        let w = (self.pic.stride / 16) as i32;
        let x = (i as i32 % w) * 2 + (k & 1) as i32;
        let y = (i as i32 / w) * 2 + (k >> 1) as i32;
        let at = |x: i32, y: i32| {
            if x < 0 || x >= w * 2 || y < 0 {
                return None;
            }
            let m = ((y / 2) * w + x / 2) as usize;
            if m < self.packet {
                return None;
            }
            Some(self.pic.motion[m].vectors[((x & 1) + 2 * (y & 1)) as usize])
        };
        let candidates = [at(x - 1, y), at(x, y - 1), at(x + [2, 1, 1, -1][k], y - 1)];
        if candidates.iter().flatten().count() == 1 {
            return candidates.into_iter().flatten().next().unwrap_or_default();
        }
        std::array::from_fn(|c| {
            let mut v = candidates.map(|m| m.unwrap_or_default()[c]);
            v.sort_unstable();
            v[1]
        })
    }

    pub(super) fn p_vectors(&mut self, b: &mut Bits, i: usize, four: bool) -> R<Vectors> {
        for k in 0..if four { 4 } else { 1 } {
            let v = vector(b, self.predict(i, k), self.h.fcode[0])?;
            if four {
                self.pic.motion[i].vectors[k] = v;
            } else {
                self.pic.motion[i].vectors = [v; 4];
            }
        }
        Ok(self.pic.motion[i].vectors)
    }

    pub(super) fn b_block(&mut self, b: &mut Bits, i: usize) -> R<()> {
        if i % (self.pic.stride / 16) == 0 {
            self.prev_mv = [[0; 2]; 2];
        }
        let [Some(past), Some(future)] = self.refs else {
            return Err("missing MPEG-4 B references".into());
        };
        let col = future.motion[i];
        if col.skip {
            return self.compensate(i, [Some([[0; 2]; 4]), None]);
        }
        let implicit = b.flag()?;
        let mut mode = 0;
        let mut cbp = 0;
        if !implicit {
            let has_cbp = !b.flag()?;
            while !b.flag()? {
                mode += 1;
                check(mode <= 3, "invalid MPEG-4 B prediction mode")?;
            }
            if has_cbp {
                cbp = b.get(6)? as u16;
            }
            if mode != 0 && cbp != 0 && b.flag()? {
                self.change_quant(if b.flag()? { 2 } else { -2 });
            }
        }
        let mut m = [None, None];
        if mode == 0 {
            let delta = if implicit { [0, 0] } else { vector(b, [0, 0], 1)? };
            let (trb, trd) = (self.h.time - past.time, future.time - past.time);
            check(trb > 0 && trd > trb, "invalid MPEG-4 direct prediction interval")?;
            let forward =
                col.vectors.map(|v| std::array::from_fn(|c| (i64::from(v[c]) * trb / trd) as i32 + delta[c]));
            let backward = std::array::from_fn(|k| {
                std::array::from_fn(|c| {
                    let v = col.vectors[k][c];
                    if delta[c] == 0 {
                        (i64::from(v) * (trb - trd) / trd) as i32
                    } else {
                        forward[k][c] - v
                    }
                })
            });
            m = [Some(forward), Some(backward)];
        } else {
            for (dir, slot) in m.iter_mut().enumerate() {
                if mode != dir + 2 {
                    let v = vector(b, self.prev_mv[dir], self.h.fcode[dir])?;
                    self.prev_mv[dir] = v;
                    *slot = Some([v; 4]);
                }
            }
        }
        self.compensate(i, m)?;
        self.blocks(b, i, cbp, false, false, false)
    }

    pub(super) fn compensate(&mut self, i: usize, mvs: [Option<Vectors>; 2]) -> R<()> {
        let mw = self.pic.stride / 16;
        let (mx, my) = (i % mw, i / mw);
        let round = i32::from(self.h.round);
        let mut average = false;
        for (dir, vectors) in mvs.into_iter().enumerate() {
            let Some(vectors) = vectors else { continue };
            let src = self.refs[dir].ok_or("missing prediction reference")?;
            for k in 0..6 {
                let (c, x, y, v) = if k < 4 {
                    (0, mx * 16 + k % 2 * 8, my * 16 + k / 2 * 8, vectors[k])
                } else {
                    (k - 3, mx * 8, my * 8, chroma(vectors))
                };
                let shift = usize::from(c != 0);
                let (stride, rows) = (src.stride >> shift, src.rows >> shift);
                let pixels = &src.planes[c];
                let sample = |x: i32, y: i32| {
                    i32::from(
                        pixels[y.clamp(0, rows as i32 - 1) as usize * stride
                            + x.clamp(0, stride as i32 - 1) as usize],
                    )
                };
                for j in y..y + 8 {
                    for u in x..x + 8 {
                        let (a, b) = (u as i32 + (v[0] >> 1), j as i32 + (v[1] >> 1));
                        let p = sample(a, b);
                        let value = match (v[0] & 1, v[1] & 1) {
                            (0, 0) => p,
                            (1, 0) => (p + sample(a + 1, b) + 1 - round) >> 1,
                            (0, 1) => (p + sample(a, b + 1) + 1 - round) >> 1,
                            _ => {
                                (p + sample(a + 1, b) + sample(a, b + 1) + sample(a + 1, b + 1) + 2 - round)
                                    >> 2
                            }
                        };
                        let dst = &mut self.pic.planes[c][j * stride + u];
                        *dst = if average { ((i32::from(*dst) + value + 1) >> 1) as u8 } else { value as u8 };
                    }
                }
            }
            average = true;
        }
        Ok(())
    }
}
