mod missed;

use super::outline::{distance_to_loop, inside};
use super::reject::{Reason, Rejected};
use super::{BoxPrim, BoxSigma, CylinderPrim, Dimension, PlanePrim, Relationship, SpherePrim};
use crate::geom::{add, cross, dot, norm, sub, unit, V3};
use crate::linalg::solve_small;

const PERPENDICULAR_DEG: f64 = 6.;

fn angle_deg(a: &V3, b: &V3) -> f64 {
    dot(a, b).abs().min(1.).acos().to_degrees()
}

struct Corner {
    faces: [usize; 3],
    outward: [V3; 3],
    score: usize,
}

fn quantile_low(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    values[(values.len() as f64 * 0.005) as usize]
}

pub fn boxes(
    planes: &mut [PlanePrim],
    points: &[Vec<V3>],
    cell: f64,
    oriented: bool,
    up: &V3,
) -> Vec<BoxPrim> {
    assemble(planes, points, cell, oriented, up).0
}

/// Assemble boxes and explain the adjoining faces that did not form one.
pub(super) fn assemble(
    planes: &mut [PlanePrim],
    points: &[Vec<V3>],
    cell: f64,
    oriented: bool,
    up: &V3,
) -> (Vec<BoxPrim>, Vec<Rejected>) {
    let n = planes.len();
    let mut corners = vec![];
    let mut missed = missed::Missed::default();
    for i in 0..n {
        for j in i + 1..n {
            if (90. - angle_deg(&planes[i].normal, &planes[j].normal)).abs() > PERPENDICULAR_DEG {
                continue;
            }
            for k in j + 1..n {
                let f = [i, j, k];
                if (90. - angle_deg(&planes[i].normal, &planes[k].normal)).abs() > PERPENDICULAR_DEG
                    || (90. - angle_deg(&planes[j].normal, &planes[k].normal)).abs() > PERPENDICULAR_DEG
                {
                    continue;
                }
                let rows: Vec<Vec<f64>> = f.iter().map(|p| planes[*p].normal.to_vec()).collect();
                let rhs: Vec<f64> = f.iter().map(|p| planes[*p].offset).collect();
                let Some(x) = solve_small(&rows, &rhs) else { continue };
                let x = [x[0], x[1], x[2]];
                let gap = f.iter().find_map(|p| {
                    let pl = &planes[*p];
                    let d = sub(&x, &pl.point);
                    let uv = [dot(&d, &pl.u), dot(&d, &pl.v)];
                    let reach = (4. * cell).max(0.15 * pl.size[1]);
                    if inside(&pl.outline.outer, &uv) {
                        return None;
                    }
                    let away = distance_to_loop(&pl.outline.outer, &uv);
                    (!away.le(&reach)).then_some((*p, away, reach))
                });
                if let Some((p, away, reach)) = gap {
                    missed.note(f, Reason::CornerGap, || {
                        format!(
                            "their corner is {away:.4} from the outline of {} (limit {reach:.4})",
                            planes[p].id
                        )
                    });
                    continue;
                }
                let mut outward = [[0.; 3]; 3];
                let mut convex = true;
                for a in 0..3 {
                    let nrm = planes[f[a]].normal;
                    let sides: Vec<f64> = (0..3)
                        .filter(|b| *b != a)
                        .map(|b| dot(&nrm, &sub(&planes[f[b]].point, &x)))
                        .collect();
                    if oriented {
                        convex &= sides.iter().all(|s| *s < 0.);
                        outward[a] = nrm;
                    } else {
                        convex &= sides[0] * sides[1] > 0.;
                        outward[a] = if sides[0] < 0. { nrm } else { [-nrm[0], -nrm[1], -nrm[2]] };
                    }
                }
                if convex {
                    corners.push(Corner {
                        faces: f,
                        outward,
                        score: f.iter().map(|p| planes[*p].inliers).sum(),
                    });
                } else {
                    missed.note(f, Reason::ConcaveCorner, || "their corner is concave".into());
                }
            }
        }
    }
    corners.sort_by_key(|b| std::cmp::Reverse(b.score));
    let mut out: Vec<BoxPrim> = vec![];
    for corner in corners {
        if corner.faces.iter().any(|p| planes[*p].part_of.is_some()) {
            missed.note(corner.faces, Reason::FaceTaken, || "a face already belongs to another box".into());
            continue;
        }
        let a1 = corner.outward[0];
        let a2 = unit(&add(&corner.outward[1], &a1, -dot(&corner.outward[1], &a1)));
        let mut a3 = cross(&a1, &a2);
        if dot(&a3, &corner.outward[2]) < 0. {
            a3 = [-a3[0], -a3[1], -a3[2]];
        }
        let axes = [a1, a2, a3];
        let hi: [f64; 3] = std::array::from_fn(|m| dot(&axes[m], &planes[corner.faces[m]].point));
        let mut lo = [0.; 3];
        for m in 0..3 {
            let mut along: Vec<f64> = (0..3)
                .filter(|o| *o != m)
                .flat_map(|o| points[corner.faces[o]].iter().map(|p| dot(p, &axes[m])))
                .collect();
            lo[m] = quantile_low(&mut along);
        }
        let mut lo_sigma = [cell; 3];
        let mut source: [[String; 2]; 3] =
            std::array::from_fn(|m| ["extent".to_string(), planes[corner.faces[m]].id.clone()]);
        let mut members = corner.faces.to_vec();
        for m in 0..3 {
            let (o1, o2) = ((m + 1) % 3, (m + 2) % 3);
            let face_area = (hi[o1] - lo[o1]) * (hi[o2] - lo[o2]);
            let reach = (4. * cell).max(0.15 * (hi[m] - lo[m]));
            let mut best: Option<(f64, usize, bool)> = None;
            for (p, pl) in planes.iter().enumerate() {
                if corner.faces.contains(&p)
                    || pl.part_of.is_some()
                    || angle_deg(&pl.normal, &axes[m]) > PERPENDICULAR_DEG
                {
                    continue;
                }
                let at = dot(&axes[m], &pl.point);
                let gap = (at - lo[m]).abs();
                if gap > reach {
                    continue;
                }
                let facing = dot(&pl.normal, &axes[m]);
                let support = pl.area > 2. * face_area;
                if oriented && ((support && facing < 0.) || (!support && facing > 0.)) {
                    continue;
                }
                if !support {
                    let within = [o1, o2].iter().all(|o| {
                        let c = dot(&axes[*o], &pl.point);
                        let slack = 0.1 * (hi[*o] - lo[*o]);
                        c >= lo[*o] - slack && c <= hi[*o] + slack
                    });
                    if !within {
                        continue;
                    }
                }
                if best.is_none_or(|b| gap < b.0) {
                    best = Some((gap, p, support));
                }
            }
            if let Some((_, p, support)) = best {
                lo[m] = dot(&axes[m], &planes[p].point);
                lo_sigma[m] = planes[p].sigma.offset;
                source[m][0] =
                    if support { format!("support:{}", planes[p].id) } else { planes[p].id.clone() };
                if !support {
                    members.push(p);
                }
            }
        }
        let size: [f64; 3] = std::array::from_fn(|m| hi[m] - lo[m]);
        if size.iter().any(|s| !(*s).ge(&(3. * cell))) {
            let thin = size.iter().copied().fold(f64::INFINITY, f64::min);
            missed
                .note(corner.faces, Reason::BoxTooThin, || format!("one side is {thin:.4}, under 3 voxels"));
            continue;
        }
        let plausible = (0..3).all(|m| {
            let face = size[(m + 1) % 3] * size[(m + 2) % 3];
            let area = planes[corner.faces[m]].area;
            area >= 0.3 * face && area <= 1.6 * face
        });
        if !plausible {
            missed.note(corner.faces, Reason::FaceAreaMismatch, || {
                "a plane covers under 30% or over 160% of its box face".into()
            });
            continue;
        }
        let size_sigma: [f64; 3] =
            std::array::from_fn(|m| planes[corner.faces[m]].sigma.offset.hypot(lo_sigma[m]));
        let mut center = [0.; 3];
        for m in 0..3 {
            center = add(&center, &axes[m], (hi[m] + lo[m]) / 2.);
        }
        let tall =
            (0..3).max_by(|a, b| dot(&axes[*a], up).abs().total_cmp(&dot(&axes[*b], up).abs())).unwrap_or(2);
        let mut flat: Vec<usize> = (0..3).filter(|m| *m != tall).collect();
        flat.sort_by(|a, b| size[*b].total_cmp(&size[*a]));
        let order = [flat[0], flat[1], tall];
        let mut ordered: [V3; 3] = std::array::from_fn(|m| axes[order[m]]);
        if dot(&ordered[2], up) < 0. {
            ordered[2] = [-ordered[2][0], -ordered[2][1], -ordered[2][2]];
        }
        if dot(&cross(&ordered[0], &ordered[1]), &ordered[2]) < 0. {
            ordered[1] = [-ordered[1][0], -ordered[1][1], -ordered[1][2]];
        }
        let id = format!("box-{}", out.len() + 1);
        let inliers: usize = members.iter().map(|p| planes[*p].inliers).sum();
        let sse: f64 = members.iter().map(|p| planes[*p].rms.powi(2) * planes[*p].inliers as f64).sum();
        let squareness = (0..3)
            .map(|a| {
                (90. - angle_deg(&planes[corner.faces[a]].normal, &planes[corner.faces[(a + 1) % 3]].normal))
                    .abs()
            })
            .fold(0., f64::max);
        let axes_deg =
            (corner.faces.iter().map(|p| planes[*p].sigma.normal_deg.powi(2)).sum::<f64>() / 3.).sqrt();
        let face_ids = members.iter().map(|p| planes[*p].id.clone()).collect();
        let b = BoxPrim {
            id: id.clone(),
            inliers,
            source_points: members.iter().map(|p| planes[*p].source_points).sum(),
            rms: (sse / inliers.max(1) as f64).sqrt(),
            color: planes[corner.faces[0]].color,
            center,
            axes: ordered,
            size: std::array::from_fn(|m| size[order[m]]),
            faces: face_ids,
            bounds: std::array::from_fn(|m| source[order[m]].clone()),
            squareness_deg: squareness,
            sigma: BoxSigma {
                size: std::array::from_fn(|m| size_sigma[order[m]]),
                center: 0.5 * (size_sigma.iter().map(|s| s * s).sum::<f64>()).sqrt(),
                axes_deg,
            },
        };
        for p in members {
            planes[p].part_of = Some(id.clone());
        }
        out.push(b);
    }
    let rejected = missed.into_rejected(planes, cell, out.len());
    (out, rejected)
}

fn angle_tolerance(base: f64, a: f64, b: f64) -> f64 {
    base.max(2. * a.hypot(b)).min(2. * base)
}

pub fn relationships(
    planes: &[PlanePrim],
    cylinders: &[CylinderPrim],
    spheres: &[SpherePrim],
    angle_tol: f64,
    distance_tol: f64,
) -> Vec<Relationship> {
    let mut out = vec![];
    let mut push = |kind: &str, a: &str, b: &str, deviation: f64, tolerance: f64, unit: &str| {
        out.push(Relationship {
            kind: kind.into(),
            a: a.into(),
            b: b.into(),
            deviation,
            tolerance,
            unit: unit.into(),
        });
    };
    for (i, a) in planes.iter().enumerate() {
        for b in &planes[i + 1..] {
            let angle = angle_deg(&a.normal, &b.normal);
            let tol = angle_tolerance(angle_tol, a.sigma.normal_deg, b.sigma.normal_deg);
            if angle <= tol {
                let gap = (dot(&a.normal, &b.point) - a.offset)
                    .abs()
                    .max((dot(&b.normal, &a.point) - b.offset).abs());
                if gap <= distance_tol {
                    push("coplanar", &a.id, &b.id, gap, distance_tol, "length");
                } else {
                    push("parallel", &a.id, &b.id, angle, tol, "deg");
                }
            } else if (90. - angle).abs() <= tol {
                push("perpendicular", &a.id, &b.id, (90. - angle).abs(), tol, "deg");
            }
        }
        for c in cylinders {
            let angle = angle_deg(&a.normal, &c.axis);
            let tol = angle_tolerance(angle_tol, a.sigma.normal_deg, c.sigma.axis_deg);
            if angle <= tol {
                push("perpendicular", &a.id, &c.id, angle, tol, "deg");
            } else if (90. - angle).abs() <= tol {
                push("parallel", &a.id, &c.id, (90. - angle).abs(), tol, "deg");
            }
        }
    }
    for (i, a) in cylinders.iter().enumerate() {
        for b in &cylinders[i + 1..] {
            let angle = angle_deg(&a.axis, &b.axis);
            let tol = angle_tolerance(angle_tol, a.sigma.axis_deg, b.sigma.axis_deg);
            if angle <= tol {
                let d = sub(&b.center, &a.center);
                let gap = norm(&add(&d, &a.axis, -dot(&d, &a.axis)));
                if gap <= distance_tol {
                    push("coaxial", &a.id, &b.id, gap, distance_tol, "length");
                } else {
                    push("parallel", &a.id, &b.id, angle, tol, "deg");
                }
            } else if (90. - angle).abs() <= tol {
                push("perpendicular", &a.id, &b.id, (90. - angle).abs(), tol, "deg");
            }
        }
    }
    let mut round: Vec<(&str, f64, f64)> =
        cylinders.iter().map(|c| (c.id.as_str(), c.radius, c.sigma.radius)).collect();
    round.extend(spheres.iter().map(|s| (s.id.as_str(), s.radius, s.sigma.radius)));
    for (i, a) in round.iter().enumerate() {
        for b in &round[i + 1..] {
            let tol = distance_tol.max(2. * a.2.hypot(b.2));
            if (a.1 - b.1).abs() <= tol {
                push("equalRadius", a.0, b.0, (a.1 - b.1).abs(), tol, "length");
            }
        }
    }
    out
}

pub fn dimensions(
    planes: &[PlanePrim],
    cylinders: &[CylinderPrim],
    spheres: &[SpherePrim],
    boxes: &[BoxPrim],
    relations: &[Relationship],
) -> Vec<Dimension> {
    let mut out = vec![];
    let mut push = |kind: &str, value: f64, sigma: f64, refs: Vec<String>, line: [V3; 2]| {
        let id = format!("dim-{}", out.len() + 1);
        out.push(Dimension { id, kind: kind.into(), value, sigma, refs, line });
    };
    for r in relations.iter().filter(|r| r.kind == "parallel") {
        let (Some(a), Some(b)) = (planes.iter().find(|p| p.id == r.a), planes.iter().find(|p| p.id == r.b))
        else {
            continue;
        };
        let d = sub(&b.point, &a.point);
        let along = dot(&a.normal, &d);
        let lateral = norm(&add(&d, &a.normal, -along));
        let sigma = (a.sigma.offset.powi(2)
            + b.sigma.offset.powi(2)
            + (lateral * a.sigma.normal_deg.to_radians()).powi(2))
        .sqrt();
        push(
            "planeDistance",
            along.abs(),
            sigma,
            vec![a.id.clone(), b.id.clone()],
            [add(&b.point, &a.normal, -along), b.point],
        );
    }
    for c in cylinders {
        let e = super::fit::frame(&c.axis).0;
        push(
            "cylinderDiameter",
            2. * c.radius,
            2. * c.sigma.radius,
            vec![c.id.clone()],
            [add(&c.center, &e, -c.radius), add(&c.center, &e, c.radius)],
        );
        push("cylinderHeight", c.height, c.sigma.height, vec![c.id.clone()], [c.base, c.top]);
    }
    for s in spheres {
        push(
            "sphereDiameter",
            2. * s.radius,
            2. * s.sigma.radius,
            vec![s.id.clone()],
            [add(&s.center, &[1., 0., 0.], -s.radius), add(&s.center, &[1., 0., 0.], s.radius)],
        );
    }
    for b in boxes {
        let mut corner = b.center;
        for m in 0..3 {
            corner = add(&corner, &b.axes[m], -b.size[m] / 2.);
        }
        for (m, kind) in ["boxLength", "boxWidth", "boxHeight"].iter().enumerate() {
            push(
                kind,
                b.size[m],
                b.sigma.size[m],
                vec![b.id.clone()],
                [corner, add(&corner, &b.axes[m], b.size[m])],
            );
        }
    }
    out
}
