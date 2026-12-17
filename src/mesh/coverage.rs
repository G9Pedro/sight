//! Close small gaps and remove coarse faces covered by finer levels.

use super::*;

pub(super) fn fill_pinholes(surface: &mut LevelSurface) -> usize {
    let mut edges: Vec<u64> = surface
        .triangles
        .par_iter()
        .flat_map_iter(|t| (0..3).map(move |k| ((t[k] as u64) << 32) | t[(k + 1) % 3] as u64))
        .collect();
    edges.par_sort_unstable();
    let border: Vec<u64> =
        edges.par_iter().copied().filter(|&e| edges.binary_search(&e.rotate_right(32)).is_err()).collect();
    drop(edges);
    let mut next: std::collections::HashMap<u32, u32> =
        std::collections::HashMap::with_capacity(border.len());
    let mut pinched: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for &e in &border {
        if next.insert((e >> 32) as u32, e as u32).is_some() {
            pinched.insert((e >> 32) as u32);
        }
    }
    let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut filled = 0;
    for &e in &border {
        let start = (e >> 32) as u32;
        if seen.contains(&start) {
            continue;
        }
        let mut ring = vec![start];
        let mut at = e as u32;
        while at != start && ring.len() <= PINHOLE_EDGES && !ring.contains(&at) {
            ring.push(at);
            match next.get(&at) {
                Some(&n) => at = n,
                None => break,
            }
        }
        seen.extend(ring.iter().copied());
        if at != start
            || ring.len() < 3
            || ring.len() > PINHOLE_EDGES
            || ring.iter().any(|v| pinched.contains(v))
        {
            continue;
        }
        let n = ring.len() as f32;
        let mut pos = [0.0f32; 3];
        let mut nrm = [0.0f32; 3];
        let mut rgb = [0.0f32; 3];
        for &v in &ring {
            for k in 0..3 {
                pos[k] += surface.positions[v as usize][k] / n;
                nrm[k] += surface.normals[v as usize][k];
                rgb[k] += surface.colors[v as usize][k] as f32 / n;
            }
        }
        let l = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]).sqrt();
        let centre = surface.positions.len() as u32;
        surface.positions.push(pos);
        surface.normals.push(if l > 1e-6 {
            [nrm[0] / l, nrm[1] / l, nrm[2] / l]
        } else {
            surface.normals[ring[0] as usize]
        });
        surface.colors.push(rgb.map(|c| c.round() as u8));
        for i in 0..ring.len() {
            surface.triangles.push([ring[(i + 1) % ring.len()], ring[i], centre]);
        }
        filled += 1;
    }
    filled
}

pub(super) fn remove_covered(surface: &mut LevelSurface, finer: &[[f32; 3]], scale: f32) -> usize {
    if finer.is_empty() || surface.triangles.is_empty() {
        return 0;
    }
    let inv = 1.0 / scale;
    let cell = |p: &[f32; 3]| -> [i32; 3] { std::array::from_fn(|k| (p[k] * inv + MARGIN_CELLS) as i32) };
    let mut order: Vec<(u64, u32)> = finer
        .par_iter()
        .enumerate()
        .map(|(i, p)| {
            let c = cell(p);
            (pack(c[0], c[1], c[2]), i as u32)
        })
        .collect();
    order.par_sort_unstable();
    let mut runs = Runs { keys: vec![], spans: vec![] };
    let mut start = 0;
    for i in 1..=order.len() {
        if i == order.len() || order[i].0 != order[start].0 {
            runs.keys.push(order[start].0);
            runs.spans.push((start as u32, i as u32));
            start = i;
        }
    }
    let r2 = (COVER_RADIUS * scale).powi(2);
    let covered: Vec<bool> = surface
        .positions
        .par_iter()
        .map(|p| {
            let c = cell(p);
            for k in 0..27 {
                let Some((a, b)) =
                    runs.find(pack(c[0] + k % 3 - 1, c[1] + (k / 3) % 3 - 1, c[2] + k / 9 - 1))
                else {
                    continue;
                };
                if order[a..b].iter().any(|&(_, i)| dist2(finer[i as usize], *p) <= r2) {
                    return true;
                }
            }
            false
        })
        .collect();
    let mut deep = covered.clone();
    for t in &surface.triangles {
        if !t.iter().all(|&v| covered[v as usize]) {
            for &v in t {
                deep[v as usize] = false;
            }
        }
    }
    let before = surface.triangles.len();
    surface.triangles.retain(|t| !t.iter().all(|&v| deep[v as usize]));
    before - surface.triangles.len()
}
