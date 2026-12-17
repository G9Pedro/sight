//! Reconcile plane patches split by the phase of the coarse connectivity grid.
//! The existence of a common plane is insufficient. Support must continue
//! across the seam at the sampling pitch measured on *both* sides.
use super::{fit_plane, positions, validate, Found, KeyMap, Params, Shape, Work};
use crate::cad::{build_plane, cloud::morton, outline};
use crate::geom::{dot, norm, sub, V3};

const REACH: f64 = 2.5;

struct Bounds {
    lo: V3,
    hi: V3,
}

impl Bounds {
    fn new(w: &Work, f: &Found) -> Self {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for &i in &f.idx {
            for k in 0..3 {
                lo[k] = lo[k].min(w.p[i as usize][k]);
                hi[k] = hi[k].max(w.p[i as usize][k]);
            }
        }
        Self { lo, hi }
    }

    fn near(&self, other: &Self, r: f64) -> bool {
        (0..3).all(|k| self.lo[k] <= other.hi[k] + r && other.lo[k] <= self.hi[k] + r)
    }
}

// Look behind a seam sample for the first point in the same sampling
// direction. Using the *nearest* continuation prevents skipping a row to
// explain away a real gap between densely sampled panels.
fn continued(w: &Work, i: usize, j: usize, members: &[u8]) -> bool {
    let d = sub(&w.p[i], &w.p[j]);
    let length = norm(&d);
    let c = w.ijk[i];
    let mut pitch = f64::INFINITY;
    for dx in -4..=4 {
        for dy in -4..=4 {
            for dz in -4..=4 {
                let Some(k) = w.find([c[0] + dx, c[1] + dy, c[2] + dz]) else {
                    continue;
                };
                let k = k as usize;
                if k == i || members[k] != members[i] {
                    continue;
                }
                let v = sub(&w.p[k], &w.p[i]);
                let l = norm(&v);
                if dot(&d, &v) >= 0.93 * length * l {
                    pitch = pitch.min(l);
                }
            }
        }
    }
    pitch.is_finite() && length <= 1.35 * pitch
}

fn seam(w: &Work, a: &Found, b: &Found, members: &mut [u8]) -> bool {
    let mut bins: KeyMap<Vec<usize>> = KeyMap::default();
    for &i in &a.idx {
        members[i as usize] = 1;
    }
    for &i in &b.idx {
        let i = i as usize;
        members[i] = 2;
        bins.entry(morton(w.ijk[i].map(|v| v >> 2))).or_default().push(i);
    }
    let mut anchors: Vec<V3> = vec![];
    let mut supported = false;
    for &i in &a.idx {
        let i = i as usize;
        let c = w.ijk[i].map(|v| v >> 2);
        let mut best = None;
        let mut dist = REACH * w.cell;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let q = [c[0] + dx, c[1] + dy, c[2] + dz];
                    if q.iter().any(|v| *v < 0) {
                        continue;
                    }
                    let Some(bin) = bins.get(&morton(q)) else {
                        continue;
                    };
                    for &j in bin {
                        let r = norm(&sub(&w.p[i], &w.p[j]));
                        if r < dist {
                            dist = r;
                            best = Some(j);
                        }
                    }
                }
            }
        }
        let Some(j) = best else { continue };
        if w.oriented && dot(&w.n[i], &w.n[j]) < 0.9 {
            continue;
        }
        if anchors.iter().any(|p| norm(&sub(p, &w.p[i])) < 1.9 * w.cell) {
            continue;
        }
        if continued(w, i, j, members) && continued(w, j, i, members) {
            anchors.push(w.p[i]);
            if anchors.len() >= 4 && anchors.iter().any(|p| norm(&sub(p, &anchors[0])) >= 6. * w.cell) {
                supported = true;
                break;
            }
        }
    }
    for &i in a.idx.iter().chain(&b.idx) {
        members[i as usize] = 0;
    }
    supported
}

fn join(w: &Work, par: &Params, a: &Found, b: &Found, members: &mut [u8]) -> Option<Found> {
    let (Shape::Plane { n: na, .. }, Shape::Plane { n: nb, .. }) = (a.fit.shape, b.fit.shape) else {
        return None;
    };
    // A generous user detection tolerance must not erase a smaller, but
    // well-resolved, step between clean panels. Allow for extrapolation of
    // each independently fitted plane to the other patch's centroid.
    let baseline = norm(&sub(&a.fit.center, &b.fit.center));
    let uncertainty = |f: &Found| f.inflation * f.fit.sigma_size.hypot(baseline * f.fit.sigma_angle);
    let offset_limit = (3. * uncertainty(a).hypot(uncertainty(b))).max(1e-6 * w.cell).min(0.5 * par.tol);
    if dot(&na, &nb).abs() < 1.0_f64.to_radians().cos()
        || a.fit.shape.at(&b.fit.center).0.abs() > offset_limit
        || b.fit.shape.at(&a.fit.center).0.abs() > offset_limit
        || !seam(w, a, b, members)
    {
        return None;
    }
    let mut idx: Vec<_> = a.idx.iter().chain(&b.idx).copied().collect();
    idx.sort_unstable();
    let fit = fit_plane(&positions(w, &idx))?;
    if !idx.iter().all(|&i| fit.shape.fits(&w.p[i as usize], &w.n[i as usize], par.tol, par.cos_loose)) {
        return None;
    }
    let merged = validate(w, par, fit, idx).ok()?;
    // Outline tracing keeps the largest connected region. Never allow it
    // to silently discard one of the joined support sets.
    let (plane, _) = build_plane(w, &merged).ok()?;
    for f in [a, b] {
        let mut covered = 0;
        let mut samples = 0;
        for &i in f.idx.iter().step_by(f.idx.len().div_ceil(128)) {
            let d = sub(&w.p[i as usize], &plane.point);
            let p = [dot(&d, &plane.u), dot(&d, &plane.v)];
            let outer = &plane.outline.outer;
            if outline::inside(outer, &p) || outline::distance_to_loop(outer, &p) <= 2. * w.cell {
                covered += 1;
            }
            samples += 1;
        }
        if covered * 10 < samples * 9 {
            return None;
        }
    }
    Some(merged)
}

pub(super) fn merge(w: &Work, par: &Params, found: &mut Vec<Found>) {
    if found.iter().filter(|f| f.fit.shape.kind() == 0).count() < 2 {
        return;
    }
    let mut bounds: Vec<_> = found.iter().map(|f| Bounds::new(w, f)).collect();
    let mut members = vec![0; w.len()];
    let mut i = 0;
    while i < found.len() {
        let mut j = i + 1;
        while j < found.len() {
            if bounds[i].near(&bounds[j], REACH * w.cell) {
                if let Some(combined) = join(w, par, &found[i], &found[j], &mut members) {
                    bounds[i] = Bounds::new(w, &combined);
                    found[i] = combined;
                    found.remove(j);
                    bounds.remove(j);
                    j = i + 1;
                    continue;
                }
            }
            j += 1;
        }
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auto_types::DensePoint;
    use crate::cad::{cloud, detect::largest_component, fit_cloud, CadOptions, Primitive};

    fn point(x: f32, y: f32, z: f32) -> DensePoint {
        DensePoint { xyz: [x, y, z], normal: [0., 0., 1.], rgb: [100; 3], sigma_m: 0. }
    }

    #[test]
    fn four_panels_survive_ten_coarse_grid_fragments() {
        // Pitch two, with a quarter-cell phase shift across strip boundaries.
        // A 2.25-cell sample interval can cross two coarse-grid boundaries.
        let mut pts = vec![];
        for (y0, strips) in [(0., 3), (21., 3), (42., 2), (68.75, 2)] {
            for strip in 0..strips {
                for col in 0..7 {
                    let shift = if strip > 0 && col == 0 { 0.25 } else { 0. };
                    let x = (14 * strip + 2 * col) as f32 + shift;
                    for y in 0..16 {
                        pts.push(point(x, y0 + y as f32, 0.));
                    }
                }
            }
        }
        let w = cloud::build(&pts, Some(1.), 10000).unwrap();
        let mut remaining: Vec<_> = (0..w.len() as u32).collect();
        let mut pieces = 0;
        while !remaining.is_empty() {
            let component = largest_component(&w, &remaining);
            assert!(!component.is_empty());
            remaining.retain(|i| component.binary_search(i).is_err());
            pieces += 1;
        }
        assert_eq!(pieces, 10);
        let opts = CadOptions { voxel: Some(1.), min_inliers: Some(30), ..Default::default() };
        let result = fit_cloud(&pts, &opts).unwrap();
        let planes: Vec<_> = result
            .model
            .primitives
            .iter()
            .filter_map(|p| match p {
                Primitive::Plane(p) => Some(p),
                _ => None,
            })
            .collect();
        assert_eq!(planes.len(), 4);
        assert_eq!(planes.iter().map(|p| p.inliers).sum::<usize>(), w.len());
        assert!(planes.iter().all(|p| p.size[0] > 23. && p.size[1] > 11.));
    }

    #[test]
    fn separated_stepped_and_corner_touching_panels_remain_distinct() {
        // Even a short empty stripe matters when rows on both sides are dense.
        for (dx, dy, dz) in [(2.25, 0., 0.), (6., 0., 0.), (1., 0., 0.2), (1., 0., 0.02), (1., 11., 0.)] {
            let mut pts = vec![];
            for x in 0..12 {
                for y in 0..12 {
                    pts.push(point(x as f32, y as f32, 0.));
                    pts.push(point(11. + dx + x as f32, dy + y as f32, dz));
                }
            }
            let w = cloud::build(&pts, Some(1.), 10000).unwrap();
            let par = Params { tol: 0.1, min_inliers: 30, cos_strict: 0.9, cos_loose: 0.75, seed: 1 };
            let mut found = vec![];
            for right in [false, true] {
                let idx: Vec<_> =
                    (0..w.len() as u32).filter(|&i| (w.p[i as usize][0] > 11.) == right).collect();
                let fit = fit_plane(&positions(&w, &idx)).unwrap();
                found.push(validate(&w, &par, fit, idx).unwrap());
            }
            merge(&w, &par, &mut found);
            assert_eq!(found.len(), 2, "offset {dx}, {dy}, {dz}");
        }
    }
}
