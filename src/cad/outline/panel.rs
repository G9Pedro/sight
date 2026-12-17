//! Stabilize a noisy, near-rectangular outer boundary in the plane's PCA frame.
//! Each scanline gets one vote per side, independent of contour tessellation.
use super::{distance_to_loop, signed_area, Outline, V2};

fn side(samples: &mut [f64], cell: f64) -> Option<f64> {
    // Select the innermost median: an edge can reach this far only
    // when a strict majority of scanlines support that extent.
    let mid = (samples.len() - 1) / 2;
    let bound = *samples.select_nth_unstable_by(mid, f64::total_cmp).1;
    // A median by itself would fit a box around arbitrary profiles. Require a
    // majority of parallel cross-sections to agree within two raster cells.
    let supported = samples.iter().filter(|&&x| (x - bound).abs() <= 2. * cell).count();
    (supported > samples.len() / 2).then_some(bound)
}

fn interval(ring: &[V2], axis: usize, cell: f64) -> Option<[f64; 2]> {
    let transverse = 1 - axis;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in ring {
        lo = lo.min(p[transverse]);
        hi = hi.max(p[transverse]);
    }
    let cuts = ((hi - lo) / cell).round() as usize;
    if cuts < 16 {
        return None;
    }
    let cuts = cuts.min(512);
    let mut lower = Vec::with_capacity(cuts);
    let mut upper = Vec::with_capacity(cuts);
    for i in 1..cuts {
        let at = lo + (hi - lo) * (i as f64 / cuts as f64);
        let (mut first, mut last) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut a = ring.last()?;
        for b in ring {
            if (a[transverse] > at) != (b[transverse] > at) {
                let t = (at - a[transverse]) / (b[transverse] - a[transverse]);
                let hit = a[axis] + t * (b[axis] - a[axis]);
                first = first.min(hit);
                last = last.max(hit);
            }
            a = b;
        }
        if first >= last {
            return None;
        }
        // Both medians use the outward sign so even sample counts resolve
        // symmetrically on opposite sides.
        lower.push(-first);
        upper.push(last);
    }
    Some([-side(&mut lower, cell)?, side(&mut upper, cell)?])
}

// A recessed right-angle corner is evidence of an intentional notch.
// Preserve even a shallow one instead of accepting the area test alone.
fn has_reentrant_corner(ring: &[V2]) -> bool {
    let mut a = ring[ring.len() - 2];
    let mut b = ring[ring.len() - 1];
    for &c in ring {
        let u = [b[0] - a[0], b[1] - a[1]];
        let v = [c[0] - b[0], c[1] - b[1]];
        let cross = u[0] * v[1] - u[1] * v[0];
        let dot = u[0] * v[0] + u[1] * v[1];
        if cross < 0. && dot <= -cross * 15f64.to_radians().tan() {
            return true;
        }
        a = b;
        b = c;
    }
    false
}

fn candidate(outline: &Outline) -> Option<[V2; 4]> {
    let ring = &outline.outer;
    let cell = outline.cell;
    if !(16..=1024).contains(&ring.len()) || has_reentrant_corner(ring) {
        return None;
    }
    let [left, right] = interval(ring, 0, cell)?;
    let [bottom, top] = interval(ring, 1, cell)?;
    let rect = [[left, bottom], [right, bottom], [right, top], [left, top]];
    let area = (right - left) * (top - bottom);
    // Preserve deep notches, missing corners and tabs. Trimming an outward
    // excursion has more latitude than filling absent interior support.
    let margin = |p: &V2| (p[0] - left).min(right - p[0]).min(p[1] - bottom).min(top - p[1]);
    if (area - signed_area(ring)).abs() > 0.05 * area
        || ring.iter().any(|p| margin(p) < -4.5 * cell || margin(p) > 2.5 * cell)
        || rect.iter().any(|p| distance_to_loop(ring, p) > 3. * cell)
        || outline.holes.iter().flatten().any(|p| margin(p) <= cell)
    {
        return None;
    }
    Some(rect)
}

pub(in crate::cad) fn stabilize(outline: &mut Outline) {
    if let Some(rect) = candidate(outline) {
        outline.outer = rect.to_vec();
        outline.area =
            signed_area(&outline.outer) + outline.holes.iter().map(|ring| signed_area(ring)).sum::<f64>();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noisy_panel() -> Outline {
        let mut outer =
            vec![[0., 0.], [20., 0.], [40., 0.], [60., 0.], [60., 10.], [60., 20.], [60., 30.], [60., 40.]];
        outer.extend([
            [52., 40.],
            [50., 41.],
            [47., 40.],
            [32., 40.],
            [26., 39.],
            [20., 40.],
            [10., 40.],
            [0., 40.],
            [0., 30.],
            [0., 20.],
            [0., 10.],
        ]);
        let hole = vec![[8., 8.], [8., 12.], [12., 12.], [12., 8.]];
        let area = signed_area(&outer) + signed_area(&hole);
        Outline { outer, cell: 1., holes: vec![hole], area }
    }

    #[test]
    fn rough_edges_recover_supported_extent_without_losing_a_hole() {
        let mut o = noisy_panel();
        let holes = o.holes.clone();
        stabilize(&mut o);
        assert_eq!(o.outer, [[0., 0.], [60., 0.], [60., 40.], [0., 40.]]);
        assert_eq!(o.holes, holes);
        assert_eq!(o.area, 2384.);
    }

    #[test]
    fn preserve_shallow_slots_deep_bays_and_holes_near_an_edge() {
        let mut slot = noisy_panel();
        slot.outer.splice(2..2, [[24., 0.], [24., 1.], [26., 1.], [26., 0.]]);
        let mut bay = noisy_panel();
        bay.outer[12][1] = 34.;
        let mut edge = noisy_panel();
        edge.holes[0][0][0] = 0.25;
        for mut o in [slot, bay, edge] {
            let original = o.outer.clone();
            stabilize(&mut o);
            assert_eq!(o.outer, original);
        }
    }
}
