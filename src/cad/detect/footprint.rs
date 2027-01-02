//! Automatic silhouettes for noisy planar patches. A narrow distance band
//! can split one warped reconstruction into several residual layers. Extra
//! samples can extend its outline, never its fit, RMS or covariance.
use super::{Found, Params, Reason, Rejected, Shape, Work};
use crate::cad::{assemble::plane_with_boundary, outline, PlanePrim};
use crate::geom::{dot, norm, sub};

fn residual_candidate(parent: &Found, patch: &Found, band: f64) -> bool {
    let (Shape::Plane { n, .. }, Shape::Plane { n: other, .. }) = (parent.fit.shape, patch.fit.shape) else {
        return false;
    };
    // Preserve independently resolved features even if they fall within
    // the larger plane's noise envelope.
    patch.idx.len().saturating_mul(4) < parent.idx.len()
        && patch.fit.rms > 0.4 * parent.fit.rms
        && dot(&n, &other).abs() >= 3f64.to_radians().cos()
        && parent.fit.shape.at(&patch.fit.center).0.abs() <= band
}

fn grow(
    w: &Work,
    parent: &Found,
    band: f64,
    blocked: &[bool],
    reached: &mut [bool],
    owners: &[usize],
    sources: &mut [usize],
) -> Vec<u32> {
    let Shape::Plane { n, .. } = parent.fit.shape else {
        return vec![];
    };
    let mut queue = parent.idx.clone();
    for &i in &queue {
        reached[i as usize] = true;
    }
    let mut at = 0;
    while at < queue.len() {
        let i = queue[at] as usize;
        at += 1;
        let c = w.ijk[i];
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    let Some(j) = w.find([c[0] + x, c[1] + y, c[2] + z]) else {
                        continue;
                    };
                    let k = j as usize;
                    if reached[k] || blocked[k] || !parent.fit.shape.fits(&w.p[k], &w.n[k], band, 0.98) {
                        continue;
                    }
                    // Traversal must follow actual neighbouring samples. Stop
                    // at missing rows, abrupt depth jumps and folded edges.
                    let d = sub(&w.p[k], &w.p[i]);
                    let r = norm(&d);
                    if r > 1.7 * w.cell || dot(&d, &n).abs() > 1.25 * parent.fit.rms + 0.03 * r {
                        continue;
                    }
                    if owners[k] != owners[i] && owners[k] != usize::MAX {
                        sources[owners[k]] += 1;
                    }
                    reached[k] = true;
                    queue.push(j);
                }
            }
        }
    }
    queue
}

// A traced polygon can lose a disconnected island. Verify that the
// surviving loop covers each original fit, with one outline cell of slack.
fn represented(w: &Work, plane: &PlanePrim, f: &Found) -> bool {
    let mut covered = 0;
    let mut count = 0;
    for &i in f.idx.iter().step_by(f.idx.len().div_ceil(128)) {
        let d = sub(&w.p[i as usize], &plane.point);
        let p = [dot(&d, &plane.u), dot(&d, &plane.v)];
        let outer = &plane.outline.outer;
        let inside = outline::inside(outer, &p) || outline::distance_to_loop(outer, &p) <= 2. * w.cell;
        if inside
            && !plane
                .outline
                .holes
                .iter()
                .any(|hole| outline::inside(hole, &p) && outline::distance_to_loop(hole, &p) > 2. * w.cell)
        {
            covered += 1;
        }
        count += 1;
    }
    covered * 5 >= count * 4
}

pub(in crate::cad) fn footprints(
    w: &Work,
    par: &Params,
    found: &mut Vec<Found>,
    rejected: &mut Vec<Rejected>,
) -> Vec<Vec<u32>> {
    let mut out = vec![Vec::new(); found.len()];
    let mut reached = vec![false; w.len()];
    let mut blocked = vec![false; w.len()];
    let mut owners = vec![usize::MAX; w.len()];
    let mut remove = vec![false; found.len()];
    for (index, f) in found.iter().enumerate() {
        for &k in &f.idx {
            blocked[k as usize] = true;
            owners[k as usize] = index;
        }
    }
    let mut order: Vec<_> = (0..found.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(found[i].idx.len()));
    for i in order {
        let f = &found[i];
        if remove[i]
            || f.fit.shape.kind() != 0
            || f.idx.len() < par.min_inliers.saturating_mul(8)
            || f.fit.spread[1] < 4. * w.cell
            || f.fit.rms < 0.2 * par.tol
        {
            continue;
        }
        // The displacement from the fitted plane cannot exceed half a voxel,
        // the quantisation scale of the reported outline.
        let band = (5. * par.tol).min(10. * f.fit.rms).min(0.5 * w.cell);
        if band <= par.tol {
            continue;
        }
        let candidates: Vec<_> =
            found.iter().enumerate().filter(|(j, g)| !remove[*j] && residual_candidate(f, g, band)).collect();
        for (_, g) in &candidates {
            for &k in &g.idx {
                blocked[k as usize] = false;
            }
        }
        let mut sources = vec![0; found.len()];
        let mut queue = grow(w, f, band, &blocked, &mut reached, &owners, &mut sources);
        // An isolated bridge cannot establish a shared surface. Require
        // repeated independent crossings along with broad patch coverage.
        // If a distinct patch was touched, do not traverse it to claim
        // evidence on the far side.
        let mut absorbed = Vec::new();
        let mut conflict = false;
        for (j, g) in candidates {
            let cover = g.idx.iter().filter(|&&k| reached[k as usize]).count();
            if cover * 5 >= g.idx.len() * 4 && sources[j] >= g.idx.len().div_ceil(5).max(4) {
                absorbed.push(j);
            } else if cover != 0 {
                conflict = true;
            }
            for &k in &g.idx {
                blocked[k as usize] = true;
            }
        }
        for &k in &queue {
            reached[k as usize] = false;
        }
        if conflict || queue.len() == f.idx.len() {
            continue;
        }
        let boundary = queue.split_off(f.idx.len());
        let Ok((plane, _)) = plane_with_boundary(w, f, &boundary) else { continue };
        if !represented(w, &plane, f) || absorbed.iter().any(|&j| !represented(w, &plane, &found[j])) {
            continue;
        }
        for j in absorbed {
            remove[j] = true;
        }
        out[i] = boundary;
        for &k in &out[i] {
            blocked[k as usize] = true;
        }
    }
    for i in (0..found.len()).rev() {
        if remove[i] {
            let g = found.remove(i);
            rejected.push(Rejected {
                kind: "plane",
                code: Reason::ResidualLayer,
                reason: "residual support on an existing plane".into(),
                inliers: g.idx.len(),
                rms: g.fit.rms,
            });
            out.remove(i);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auto_types::DensePoint;
    use crate::cad::cloud;
    use crate::cad::detect::{fit_plane, positions, validate};

    fn panel(stripes: bool, gap: f32, offset: f32, noise: f32) -> (Work, Params, Vec<Found>) {
        let mut points = Vec::new();
        for x in 0..64 {
            for y in 0..64 {
                if (20..44).contains(&x) && (20..44).contains(&y) {
                    continue;
                }
                let tail = if stripes { x % 7 == 3 } else { x >= 54 };
                let sign = if (x + y) % 2 == 0 { 1. } else { -1. };
                let (x, z) =
                    if tail { (x as f32 + gap, offset + sign * noise) } else { (x as f32, sign * 0.025) };
                points.push(DensePoint {
                    xyz: [x, y as f32, z],
                    normal: [0., 0., 1.],
                    rgb: [128; 3],
                    sigma_m: 0.,
                });
            }
        }
        let w = cloud::build(&points, Some(1.), 10000).unwrap();
        let par = Params { tol: 0.1, min_inliers: 50, cos_strict: 0.9, cos_loose: 0.75, seed: 1 };
        let mut found = vec![];
        for tail in [false, true] {
            let idx: Vec<_> = (0..w.len() as u32)
                .filter(|&i| {
                    let x = w.p[i as usize][0];
                    tail == if stripes { x as i32 % 7 == 3 } else { x >= 54. }
                })
                .collect();
            let fit = fit_plane(&positions(&w, &idx)).unwrap();
            found.push(validate(&w, &par, fit, idx).unwrap());
        }
        (w, par, found)
    }

    #[test]
    fn noisy_boundary_does_not_move_the_fit_or_fill_the_cutout() {
        let (w, par, mut found) = panel(true, 0., 0.06, 0.02);
        let original = found[0].idx.clone();
        let shape = found[0].fit.shape;
        let rms = found[0].fit.rms;
        let mut rejected = vec![];
        let boundary = footprints(&w, &par, &mut found, &mut rejected);
        assert_eq!(found.len(), 1);
        assert_eq!(rejected.len(), 1);
        assert_eq!(found[0].idx, original);
        assert_eq!(found[0].fit.shape, shape);
        assert_eq!(found[0].fit.rms, rms);
        assert!(!boundary[0].is_empty());
        let (plane, _) = plane_with_boundary(&w, &found[0], &boundary[0]).unwrap();
        assert_eq!(plane.inliers, original.len());
        assert_eq!(plane.boundary_points, Some(boundary[0].len()));
        assert_eq!(plane.outline.holes.len(), 1);
    }

    #[test]
    fn gaps_steps_and_resolved_strips_are_not_residual_layers() {
        for (stripes, gap, offset, noise) in [
            (false, 2.5, 0.06, 0.02), // separated panels
            (false, 0., 0.06, 0.02),  // small contiguous ledge with one seam
            (false, 0., 0.18, 0.02),  // well-resolved step
            (true, 0., 0.06, 0.),     // clean relief within the noisy background
        ] {
            let (w, par, mut found) = panel(stripes, gap, offset, noise);
            let mut rejected = vec![];
            let boundary = footprints(&w, &par, &mut found, &mut rejected);
            assert_eq!(found.len(), 2);
            assert!(rejected.is_empty());
            assert!(boundary.iter().all(Vec::is_empty));
        }
    }
}
