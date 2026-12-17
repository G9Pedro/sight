//! Partition the point lattice and choose deterministic representatives at each level.
use super::*;

#[derive(Debug, Default)]
pub(super) struct BuildNode {
    pub(super) points: Vec<Pt>,
    pub(super) children: Vec<(u8, BuildNode)>,
}

pub(super) struct BuildCtx {
    pub(super) cube: Cube,
    pub(super) node_points: usize,
    pub(super) grid_bits: u32,
}

impl BuildCtx {
    pub(super) fn max_inner_level(&self) -> u32 {
        COORD_BITS - self.grid_bits
    }
}

fn partition_by<F: Fn(&Pt) -> bool>(pts: &mut [Pt], hi: F) -> usize {
    let (mut i, mut j) = (0, pts.len());
    while i < j {
        if hi(&pts[i]) {
            j -= 1;
            pts.swap(i, j);
        } else {
            i += 1;
        }
    }
    i
}

fn partition_octants(pts: &mut [Pt], cube: &Cube, level: u32) -> [usize; 9] {
    let s = COORD_BITS - 1 - level;
    let bit = |p: &Pt, a: usize| (cube.lattice(&p.xyz)[a] >> s) & 1 == 1;
    let mut b = [0usize; 9];
    b[8] = pts.len();
    b[4] = partition_by(pts, |p| bit(p, 2));
    for h in [0, 4] {
        b[h + 2] = b[h] + partition_by(&mut pts[b[h]..b[h + 4]], |p| bit(p, 1));
        for q in [h, h + 2] {
            b[q + 1] = b[q] + partition_by(&mut pts[b[q]..b[q + 2]], |p| bit(p, 0));
        }
    }
    b
}

thread_local! {
    static SLOTS: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
fn mix(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^ (h >> 33)
}

pub(super) fn sample_children(ctx: &BuildCtx, level: u32, children: &mut [(u8, BuildNode)]) -> Vec<Pt> {
    let cell_shift = COORD_BITS - level - ctx.grid_bits;
    let half = ctx.grid_bits - 1;
    let half_mask = (1u32 << half) - 1;
    let slot_of = |l: [u32; 3]| -> usize {
        (((l[0] >> cell_shift) & half_mask)
            | (((l[1] >> cell_shift) & half_mask) << half)
            | (((l[2] >> cell_shift) & half_mask) << (2 * half))) as usize
    };
    let dist_of = |l: [u32; 3]| -> u64 {
        let mut d = 0u64;
        for &coordinate in &l {
            let f = if cell_shift >= 8 {
                (coordinate >> (cell_shift - 8)) & 255
            } else {
                (coordinate << (8 - cell_shift)) & 255
            };
            let e = 2 * f as i64 - 255;
            d += (e * e) as u64;
        }
        d
    };
    let mut winners: Vec<Vec<u32>> = Vec::with_capacity(children.len());
    SLOTS.with(|slots| {
        let mut slots = slots.borrow_mut();
        slots.resize(1usize << (3 * half), u64::MAX);
        for (_, child) in children.iter() {
            for (j, p) in child.points.iter().enumerate() {
                let l = ctx.cube.lattice(&p.xyz);
                let key = (dist_of(l) << 32) | j as u64;
                let s = &mut slots[slot_of(l)];
                if key < *s {
                    *s = key;
                }
            }
            let mut w = Vec::new();
            for (j, p) in child.points.iter().enumerate() {
                let s = &mut slots[slot_of(ctx.cube.lattice(&p.xyz))];
                if *s as u32 == j as u32 && *s != u64::MAX {
                    w.push(j as u32);
                    *s = u64::MAX;
                }
            }
            winners.push(w);
        }
    });
    let total: usize = winners.iter().map(Vec::len).sum();
    if total > ctx.node_points {
        let hash_of = |p: &Pt| -> u64 {
            let l = ctx.cube.lattice(&p.xyz);
            let cell = ((l[0] >> cell_shift) as u64)
                | (((l[1] >> cell_shift) as u64) << 21)
                | (((l[2] >> cell_shift) as u64) << 42);
            mix(cell ^ ((level as u64) << 58))
        };
        let mut hashes: Vec<u64> = children
            .iter()
            .zip(&winners)
            .flat_map(|((_, child), w)| w.iter().map(|&j| hash_of(&child.points[j as usize])))
            .collect();
        let (_, cut, _) = hashes.select_nth_unstable(ctx.node_points);
        let cut = *cut;
        for ((_, child), w) in children.iter().zip(winners.iter_mut()) {
            w.retain(|&j| hash_of(&child.points[j as usize]) < cut);
        }
    }
    let mut parent = Vec::with_capacity(winners.iter().map(Vec::len).sum());
    for ((_, child), w) in children.iter_mut().zip(&winners) {
        if w.is_empty() {
            continue;
        }
        let mut next = 0;
        let mut kept = 0;
        for j in 0..child.points.len() {
            if next < w.len() && w[next] as usize == j {
                parent.push(child.points[j]);
                next += 1;
            } else {
                child.points[kept] = child.points[j];
                kept += 1;
            }
        }
        child.points.truncate(kept);
        child.points.shrink_to_fit();
    }
    parent
}

fn drop_empty(children: &mut Vec<(u8, BuildNode)>) {
    children.retain(|(_, c)| !c.points.is_empty() || !c.children.is_empty());
}

pub(super) fn build_subtree(ctx: &BuildCtx, pts: &mut [Pt], level: u32) -> BuildNode {
    if pts.len() <= ctx.node_points || level >= ctx.max_inner_level() {
        return BuildNode { points: pts.to_vec(), children: vec![] };
    }
    let b = partition_octants(pts, &ctx.cube, level);
    let mut parts: Vec<(u8, &mut [Pt])> = Vec::with_capacity(8);
    let mut rest = pts;
    for c in 0..8 {
        let (head, tail) = rest.split_at_mut(b[c + 1] - b[c]);
        rest = tail;
        if !head.is_empty() {
            parts.push((c as u8, head));
        }
    }
    let mut children: Vec<(u8, BuildNode)> =
        parts.into_par_iter().map(|(c, part)| (c, build_subtree(ctx, part, level + 1))).collect();
    let points = sample_children(ctx, level, &mut children);
    drop_empty(&mut children);
    BuildNode { points, children }
}
