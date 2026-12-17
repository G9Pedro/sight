//! Test a borderline plane against a wider neighbourhood before banning its patch.
//! Local PCA roughness can underestimate long-range variation across a flat panel.

use super::{
    collect, fit_plane, largest_component, positions, validate, Fit, Found, Params, Shape, Tolerance, Work,
};

pub(super) fn validate_patch(
    mode: Tolerance,
    work: &Work,
    params: &Params,
    pool: &[u32],
    banned: &[bool],
    fit: Fit,
    patch: &[u32],
) -> Result<Found, (String, usize, f64)> {
    let result = validate(work, params, fit, patch.to_vec());
    match mode {
        Tolerance::Explicit => result,
        Tolerance::Automatic => {
            result.or_else(|reason| plane(work, params, pool, banned, &fit, patch).ok_or(reason))
        }
    }
}

fn plane(
    work: &Work,
    params: &Params,
    pool: &[u32],
    banned: &[bool],
    fit: &Fit,
    patch: &[u32],
) -> Option<Found> {
    // Restrict the retry to broad, strongly supported planes that narrowly
    // failed the half-band RMS test. Never rescue a thin strip or curved fit.
    if !matches!(fit.shape, Shape::Plane { .. })
        || patch.len() < params.min_inliers.saturating_mul(8)
        || fit.spread[1] < 4. * work.cell
        || fit.rms <= 0.5 * params.tol
        || fit.rms > 0.55 * params.tol
    {
        return None;
    }

    // A uniform slab stays too thick when the sampling band grows. A surface
    // concentrated about a plane should pass all tests, including contrast
    // and the quadratic curvature comparison, at the broader scale.
    let broad = Params { tol: 1.4 * params.tol, ..*params };
    let neighbours = collect(work, pool, banned, &fit.shape, broad.tol, broad.cos_loose);
    let support = largest_component(work, &neighbours);
    let expanded = fit_plane(&positions(work, &support))?;
    let witness = validate(work, &broad, expanded, support).ok()?;

    // Only use points from the original connected patch for the reported
    // plane. Reserve ten percent of the distance budget for the final refit.
    let inner = collect(work, patch, banned, &witness.fit.shape, 0.9 * params.tol, params.cos_loose);
    let mut core = largest_component(work, &inner);
    // A refit may move a boundary point out of the distance or normal band.
    // Remove such points monotonically. Reject a patch that fails to settle.
    for _ in 0..4 {
        if core.len() < patch.len() - patch.len() / 5 {
            return None;
        }
        let refined = fit_plane(&positions(work, &core))?;
        let retained = collect(work, &core, banned, &refined.shape, params.tol, params.cos_loose);
        if retained.len() == core.len() {
            return validate(work, params, refined, core).ok();
        }
        core = largest_component(work, &retained);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auto_types::DensePoint;
    use crate::cad::cloud;

    fn panel() -> Work {
        // One in ten observations lies near the edge of the original band.
        // Signs alternate in both axes, so neither half becomes a second surface.
        let mut points = Vec::new();
        for x in 0..40 {
            for y in 0..40 {
                let sign = if (x + y) % 2 == 0 { 1. } else { -1. };
                let depth = if x % 10 == 0 { 0.095 } else { 0.044 };
                points.push(DensePoint {
                    xyz: [x as f32, y as f32, sign * depth],
                    normal: [0., 0., 1.],
                    rgb: [128; 3],
                    sigma_m: 0.,
                });
            }
        }
        cloud::build(&points, Some(1.), 10000).unwrap()
    }

    #[test]
    fn strong_plane_keeps_only_a_valid_core() {
        let work = panel();
        let ids: Vec<_> = (0..work.len() as u32).collect();
        let params = Params { tol: 0.1, min_inliers: 50, cos_strict: 0.9, cos_loose: 0.75, seed: 1 };
        let fit = fit_plane(&positions(&work, &ids)).unwrap();
        let banned = vec![false; ids.len()];
        assert!(validate_patch(Tolerance::Explicit, &work, &params, &ids, &banned, fit, &ids).is_err());
        let recovered =
            validate_patch(Tolerance::Automatic, &work, &params, &ids, &banned, fit, &ids).unwrap();
        assert!(recovered.fit.rms < 0.05);
        assert!(recovered.idx.len() < ids.len());
        assert!(recovered.idx.len() >= ids.len() * 8 / 10);
        let weak = Params { min_inliers: ids.len() / 4, ..params };
        assert!(plane(&work, &weak, &ids, &banned, &fit, &ids).is_none());
        let masked = vec![true; ids.len()];
        assert!(plane(&work, &params, &ids, &masked, &fit, &ids).is_none());
    }

    #[test]
    fn broader_support_must_be_flat_too() {
        let mut work = panel();
        // A second pair of layers outside the initial band defeats the
        // broad-plane test even though the selected middle patch looks good.
        let mut core = Vec::new();
        for (i, p) in work.p.iter_mut().enumerate() {
            if p[1] as usize % 4 == 0 {
                p[2] = p[2].signum() * 0.13;
            } else {
                core.push(i as u32);
            }
        }
        let pool: Vec<_> = (0..work.len() as u32).collect();
        let params = Params { tol: 0.1, min_inliers: 50, cos_strict: 0.9, cos_loose: 0.75, seed: 1 };
        let fit = fit_plane(&positions(&work, &core)).unwrap();
        let banned = vec![false; pool.len()];
        assert!(plane(&work, &params, &core, &banned, &fit, &core).is_some());
        assert!(plane(&work, &params, &pool, &banned, &fit, &core).is_none());
    }
}
