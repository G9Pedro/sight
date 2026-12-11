use crate::geom::V2;
use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
pub struct Outline {
    /// Counter-clockwise.
    pub outer: Vec<V2>,
    /// Clockwise.
    pub holes: Vec<Vec<V2>>,
    pub area: f64,
    /// Raster cell the boundary was traced at; the boundary is good to about half of it.
    pub cell: f64,
}

pub fn signed_area(poly: &[V2]) -> f64 {
    let n = poly.len();
    (0..n).map(|i| poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1]).sum::<f64>() / 2.
}

pub fn inside(poly: &[V2], p: &V2) -> bool {
    let n = poly.len();
    let mut hit = false;
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]) {
            hit = !hit;
        }
    }
    hit
}

fn orient(a: &V2, b: &V2, c: &V2) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn crosses(a: &V2, b: &V2, c: &V2, d: &V2) -> bool {
    let (o1, o2, o3, o4) = (orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b));
    if (o1 > 0.) != (o2 > 0.) && (o3 > 0.) != (o4 > 0.) && o1 != 0. && o2 != 0. && o3 != 0. && o4 != 0. {
        return true;
    }
    let on = |p: &V2, q: &V2, r: &V2, o: f64| o == 0. && r[0] >= p[0].min(q[0]) && r[0] <= p[0].max(q[0]) && r[1] >= p[1].min(q[1]) && r[1] <= p[1].max(q[1]);
    on(a, b, c, o1) || on(a, b, d, o2) || on(c, d, a, o3) || on(c, d, b, o4)
}

pub fn is_simple(poly: &[V2]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    for i in 0..n {
        for j in i + 1..n {
            if j == i + 1 || (i == 0 && j == n - 1) {
                if poly[i] == poly[j] {
                    return false;
                }
                continue;
            }
            if crosses(&poly[i], &poly[(i + 1) % n], &poly[j], &poly[(j + 1) % n]) {
                return false;
            }
        }
    }
    true
}

pub fn loops_cross(a: &[V2], b: &[V2]) -> bool {
    (0..a.len()).any(|i| (0..b.len()).any(|j| crosses(&a[i], &a[(i + 1) % a.len()], &b[j], &b[(j + 1) % b.len()])))
}

fn segment_distance(p: &V2, a: &V2, b: &V2) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0. { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0., 1.) } else { 0. };
    (p[0] - a[0] - t * dx).hypot(p[1] - a[1] - t * dy)
}

pub fn simplify_open(points: &[V2], eps: f64) -> Vec<V2> {
    if points.len() < 3 {
        return points.to_vec();
    }
    let mut keep = vec![false; points.len()];
    keep[0] = true;
    keep[points.len() - 1] = true;
    let mut stack = vec![(0, points.len() - 1)];
    while let Some((a, b)) = stack.pop() {
        let (mut worst, mut at) = (eps, None);
        for i in a + 1..b {
            let d = segment_distance(&points[i], &points[a], &points[b]);
            if d > worst {
                worst = d;
                at = Some(i);
            }
        }
        if let Some(i) = at {
            keep[i] = true;
            stack.push((a, i));
            stack.push((i, b));
        }
    }
    points.iter().zip(&keep).filter(|(_, k)| **k).map(|(p, _)| *p).collect()
}

pub fn simplify_closed(poly: &[V2], eps: f64) -> Vec<V2> {
    let n = poly.len();
    if n < 5 {
        return poly.to_vec();
    }
    let far = (0..n).max_by(|a, b| dist(&poly[0], &poly[*a]).total_cmp(&dist(&poly[0], &poly[*b]))).unwrap_or(n / 2);
    if far == 0 {
        return poly.to_vec();
    }
    let mut first = simplify_open(&poly[..=far], eps);
    let mut tail: Vec<V2> = poly[far..].to_vec();
    tail.push(poly[0]);
    let second = simplify_open(&tail, eps);
    first.pop();
    first.extend_from_slice(&second[..second.len() - 1]);
    first
}

fn dist(a: &V2, b: &V2) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

pub fn distance_to_loop(poly: &[V2], p: &V2) -> f64 {
    let n = poly.len();
    (0..n).map(|i| segment_distance(p, &poly[i], &poly[(i + 1) % n])).fold(f64::INFINITY, f64::min)
}

struct Grid {
    w: usize,
    h: usize,
    on: Vec<bool>,
}

impl Grid {
    fn get(&self, x: i64, y: i64) -> bool {
        x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h && self.on[y as usize * self.w + x as usize]
    }
    fn morph(&mut self, grow: bool) {
        let mut next = self.on.clone();
        for y in 0..self.h as i64 {
            for x in 0..self.w as i64 {
                let mut any = false;
                let mut all = true;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let v = self.get(x + dx, y + dy);
                        any |= v;
                        all &= v;
                    }
                }
                next[y as usize * self.w + x as usize] = if grow { any } else { all };
            }
        }
        self.on = next;
    }
    /// 4-connected labels of cells whose state equals `state`; returns (labels, sizes).
    fn label(&self, state: bool) -> (Vec<u32>, Vec<usize>) {
        let mut labels = vec![u32::MAX; self.on.len()];
        let mut sizes = vec![];
        let mut stack = vec![];
        for start in 0..self.on.len() {
            if self.on[start] != state || labels[start] != u32::MAX {
                continue;
            }
            let id = sizes.len() as u32;
            let mut size = 0;
            labels[start] = id;
            stack.push(start);
            while let Some(i) = stack.pop() {
                size += 1;
                let (x, y) = (i % self.w, i / self.w);
                let mut visit = |j: usize| {
                    if self.on[j] == state && labels[j] == u32::MAX {
                        labels[j] = id;
                        stack.push(j);
                    }
                };
                if x > 0 {
                    visit(i - 1);
                }
                if x + 1 < self.w {
                    visit(i + 1);
                }
                if y > 0 {
                    visit(i - self.w);
                }
                if y + 1 < self.h {
                    visit(i + self.w);
                }
            }
            sizes.push(size);
        }
        (labels, sizes)
    }
}

/// Boundary of a planar point set: rasterise, close pinholes, keep the largest region, trace the
/// outer loop and the holes along boundary cell centres, then simplify.
pub fn trace(points: &[V2], cell: f64) -> Option<Outline> {
    if points.len() < 3 || !(cell > 0.) {
        return None;
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in points {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let mut cell = cell;
    while ((hi[0] - lo[0]) / cell + 7.) * ((hi[1] - lo[1]) / cell + 7.) > 6e6 {
        cell *= 1.5;
    }
    let margin = 3;
    let w = ((hi[0] - lo[0]) / cell) as usize + 1 + 2 * margin;
    let h = ((hi[1] - lo[1]) / cell) as usize + 1 + 2 * margin;
    let mut grid = Grid { w, h, on: vec![false; w * h] };
    for p in points {
        let x = ((p[0] - lo[0]) / cell) as usize + margin;
        let y = ((p[1] - lo[1]) / cell) as usize + margin;
        grid.on[y.min(h - 1) * w + x.min(w - 1)] = true;
    }
    grid.morph(true);
    grid.morph(false);
    // opening drops spurs under three cells wide, which would collapse to zero-width loops below
    let closed = grid.on.clone();
    grid.morph(false);
    grid.morph(true);
    if !grid.on.iter().any(|v| *v) {
        grid.on = closed;
    }
    let (labels, sizes) = grid.label(true);
    let keep = (0..sizes.len()).max_by_key(|i| sizes[*i])? as u32;
    for i in 0..grid.on.len() {
        grid.on[i] = labels[i] == keep;
    }
    let min_hole = 25.max(sizes[keep as usize] / 200);
    let (bg, bg_sizes) = grid.label(false);
    let outside = bg[0];
    for i in 0..grid.on.len() {
        if !grid.on[i] && bg[i] != outside && bg_sizes[bg[i] as usize] < min_hole {
            grid.on[i] = true;
        }
    }
    loop {
        let mut changed = false;
        for y in 0..h as i64 - 1 {
            for x in 0..w as i64 - 1 {
                let (a, b, c, d) = (grid.get(x, y), grid.get(x + 1, y), grid.get(x, y + 1), grid.get(x + 1, y + 1));
                if (a && d && !b && !c) || (b && c && !a && !d) {
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        grid.on[(y + dy) as usize * w + (x + dx) as usize] = true;
                    }
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut next: HashMap<(i64, i64), (i64, i64)> = HashMap::new();
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            if !grid.get(x, y) {
                continue;
            }
            if !grid.get(x, y - 1) {
                next.insert((x, y), (x + 1, y));
            }
            if !grid.get(x + 1, y) {
                next.insert((x + 1, y), (x + 1, y + 1));
            }
            if !grid.get(x, y + 1) {
                next.insert((x + 1, y + 1), (x, y + 1));
            }
            if !grid.get(x - 1, y) {
                next.insert((x, y + 1), (x, y));
            }
        }
    }
    let place = |v: (i64, i64)| -> V2 {
        let (mut sx, mut sy, mut m) = (0., 0., 0.);
        for (cx, cy) in [(v.0 - 1, v.1 - 1), (v.0, v.1 - 1), (v.0 - 1, v.1), (v.0, v.1)] {
            if grid.get(cx, cy) {
                sx += cx as f64 + 0.5;
                sy += cy as f64 + 0.5;
                m += 1.;
            }
        }
        [lo[0] + (sx / m - margin as f64) * cell, lo[1] + (sy / m - margin as f64) * cell]
    };
    let mut starts: Vec<(i64, i64)> = next.keys().copied().collect();
    starts.sort_unstable();
    let mut loops: Vec<Vec<V2>> = vec![];
    for start in starts {
        if !next.contains_key(&start) {
            continue;
        }
        let mut lattice = vec![];
        let mut at = start;
        while let Some(to) = next.remove(&at) {
            lattice.push(at);
            at = to;
        }
        if at != start || lattice.len() < 4 {
            continue;
        }
        let mut pts: Vec<V2> = vec![];
        for v in lattice {
            let p = place(v);
            if pts.last().map_or(true, |q| dist(q, &p) > 1e-9 * cell) {
                pts.push(p);
            }
        }
        while pts.len() > 1 && dist(&pts[0], &pts[pts.len() - 1]) <= 1e-9 * cell {
            pts.pop();
        }
        let raw_area = signed_area(&pts);
        if pts.len() < 3 || raw_area.abs() < 2. * cell * cell {
            continue;
        }
        let simple = simplify_closed(&pts, 0.75 * cell);
        let ok = simple.len() >= 3 && is_simple(&simple) && signed_area(&simple) * raw_area > 0.;
        loops.push(if ok { simple } else { pts });
    }
    let outer_at = (0..loops.len()).max_by(|a, b| signed_area(&loops[*a]).total_cmp(&signed_area(&loops[*b])))?;
    let outer = loops[outer_at].clone();
    if signed_area(&outer) <= 0. || !is_simple(&outer) {
        return None;
    }
    let mut holes: Vec<Vec<V2>> = vec![];
    for (i, l) in loops.iter().enumerate() {
        if i == outer_at || signed_area(l) >= 0. || !is_simple(l) {
            continue;
        }
        if l.iter().all(|p| inside(&outer, p)) && !loops_cross(l, &outer) && holes.iter().all(|h| !loops_cross(l, h)) {
            holes.push(l.clone());
        }
    }
    let area = signed_area(&outer) + holes.iter().map(|h| signed_area(h)).sum::<f64>();
    Some(Outline { outer, holes, area, cell })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn traces_a_rectangle_with_a_hole() {
        let mut pts = vec![];
        for i in 0..200 {
            for j in 0..120 {
                let p = [i as f64 * 0.01, j as f64 * 0.01];
                if (p[0] - 1.).hypot(p[1] - 0.6) > 0.3 {
                    pts.push(p);
                }
            }
        }
        let o = trace(&pts, 0.02).unwrap();
        assert_eq!(o.holes.len(), 1);
        let expect = 2. * 1.2 - std::f64::consts::PI * 0.09;
        assert!((o.area - expect).abs() < 0.03 * expect, "area {} vs {expect}", o.area);
        assert!(o.outer.len() <= 12, "outer has {} vertices", o.outer.len());
        assert!(signed_area(&o.outer) > 0. && signed_area(&o.holes[0]) < 0.);
    }

    #[test]
    fn simple_polygon_checks() {
        let square = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]];
        assert!(is_simple(&square));
        assert!(!is_simple(&[[0., 0.], [1., 1.], [1., 0.], [0., 1.]]));
        assert!(inside(&square, &[0.5, 0.5]) && !inside(&square, &[1.5, 0.5]));
    }
}
