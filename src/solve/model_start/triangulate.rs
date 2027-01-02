//! Intersect rays of fixed cameras.
use crate::geom::*;
use crate::linalg::solve_small;

/// Rays closer than this angle (radians) fix no depth.
const MIN_PARALLAX: f64 = 0.002;
/// Rays tried as the stray one.
const MAX_TRIES: usize = 12;

#[derive(Clone, Copy, Debug)]
pub(super) struct Ray {
    pub o: V3,
    pub d: V3,
}

impl Ray {
    fn depth(&self, x: &V3) -> f64 {
        dot(&sub(x, &self.o), &self.d)
    }

    /// Angle between the ray and the direction to `x`.
    pub fn miss(&self, x: &V3) -> f64 {
        norm(&cross(&unit(&sub(x, &self.o)), &self.d))
    }
}

fn parallax(rays: &[Ray]) -> f64 {
    let mut widest: f64 = 0.0;
    // The widest pair of a bundle includes one of its extremes; scanning
    // from two pivots finds it closely in linear time.
    let farthest = |from: &V3| {
        rays.iter().map(|r| r.d).min_by(|a, b| dot(a, from).total_cmp(&dot(b, from))).unwrap_or(*from)
    };
    if let Some(first) = rays.first() {
        let a = farthest(&first.d);
        let b = farthest(&a);
        widest = dot(&a, &b).clamp(-1.0, 1.0).acos();
    }
    widest
}

fn intersect(rays: &[Ray]) -> Option<V3> {
    if rays.len() < 2 || parallax(rays) < MIN_PARALLAX {
        return None;
    }
    let origin = rays[0].o;
    let mut a = vec![vec![0.0; 3]; 3];
    let mut b = vec![0.0; 3];
    for ray in rays {
        let o = sub(&ray.o, &origin);
        for i in 0..3 {
            for j in 0..3 {
                let m = f64::from(u8::from(i == j)) - ray.d[i] * ray.d[j];
                a[i][j] += m;
                b[i] += m * o[j];
            }
        }
    }
    let s = solve_small(&a, &b)?;
    let x = add(&origin, &[s[0], s[1], s[2]], 1.0);
    (x.iter().all(|v| v.is_finite()) && rays.iter().all(|r| r.depth(&x) > 0.0)).then_some(x)
}

/// Point nearest all rays. With three or more rays, one stray pick is left out.
pub(super) fn triangulate(rays: &[Ray], stray: f64) -> Option<V3> {
    let all = intersect(rays);
    if rays.len() < 3 {
        return all;
    }
    let worst = |x: &V3| rays.iter().map(|r| r.miss(x)).fold(0.0, f64::max);
    if all.is_some_and(|x| worst(&x) <= stray) {
        return all;
    }
    let mut order: Vec<usize> = (0..rays.len()).collect();
    if let Some(x) = all {
        order.sort_by(|&a, &b| rays[b].miss(&x).total_cmp(&rays[a].miss(&x)));
    } else {
        // Spread the candidates over the whole bundle.
        let step = rays.len().div_ceil(MAX_TRIES);
        order.sort_by_key(|i| i % step);
    }
    let mut best: Option<(f64, V3)> = None;
    for &skip in order.iter().take(MAX_TRIES) {
        let rest: Vec<Ray> = rays.iter().enumerate().filter(|(i, _)| *i != skip).map(|(_, r)| *r).collect();
        if let Some(x) = intersect(&rest) {
            let e = rest.iter().map(|r| r.miss(&x)).fold(0.0, f64::max);
            if e <= stray && best.is_none_or(|b| e < b.0) {
                best = Some((e, x));
            }
        }
    }
    best.map(|b| b.1).or(all)
}
