use crate::auto_types::{FrameKind, IngestedPacket, SparseModel};
use crate::geom::{add, dist2, dot, mul3, mv3, norm, sub, tr3, M3, V2, V3};
use crate::linalg::solve_small;
use crate::measure::{
    architectural_up, basis, calipers, convex_hull, median, planes, quantile, rig_up, sample, tolerance, Plane, UP,
};

fn grade(fitted: &[Plane], up: &V3, points: &[V3]) -> (f64, Option<usize>) {
    let mut z: Vec<_> = points.iter().map(|p| dot(p, up)).collect();
    z.sort_unstable_by(f64::total_cmp);
    let low = quantile(&z, 0.01);
    let range = quantile(&z, 0.99) - low;
    let plane = fitted
        .iter()
        .enumerate()
        .filter(|(_, p)| dot(&p.normal, up).abs() > 0.96 && dot(&p.center, up) <= low + 0.12 * range)
        .min_by(|(_, a), (_, b)| dot(&a.center, up).total_cmp(&dot(&b.center, up)));
    plane
        .map(|(i, p)| (dot(&p.center, up), Some(i)))
        .unwrap_or((quantile(&z, 0.001), None))
}

#[derive(Clone, Copy)]
struct Factor {
    scale: f64,
    sigma: f64,
}

impl Factor {
    fn distance(meters: f64, units: f64, sigma_m: f64) -> Option<Self> {
        let scale = meters / units;
        let sigma = sigma_m / units.abs();
        (units.abs() > 1e-12 && scale.is_finite() && scale > 0. && sigma.is_finite() && sigma >= 0.)
            .then_some(Self { scale, sigma })
    }
}

fn combine(factors: &[Factor]) -> Option<Factor> {
    if factors.is_empty() {
        return None;
    }
    let center = median(factors.iter().map(|f| f.scale).collect());
    let mut sum = 0.;
    let mut total = 0.;
    let mut sources = 0;
    for f in factors {
        let uncertainty = f.sigma.max(center * 1e-7);
        if (f.scale - center).abs() > 4. * uncertainty + 0.08 * center {
            continue;
        }
        let w = 1. / uncertainty.powi(2);
        sum += w * f.scale;
        total += w;
        sources += 1;
    }
    if total == 0. {
        return None;
    }
    let scale = sum / total;
    let chi: f64 = factors
        .iter()
        .filter(|f| (f.scale - center).abs() <= 4. * f.sigma.max(center * 1e-7) + 0.08 * center)
        .map(|f| ((f.scale - scale) / f.sigma.max(center * 1e-7)).powi(2))
        .sum();
    Some(Factor {
        scale,
        sigma: (chi / (sources as f64 - 1.).max(1.)).max(1.).sqrt() / total.sqrt(),
    })
}

fn indices(kind: &str) -> Vec<usize> {
    kind.split(|c: char| !c.is_ascii_digit())
        .filter_map(|s| s.parse().ok())
        .collect()
}

fn hint_factors(packet: &IngestedPacket, model: &SparseModel, pts: &[V3], up: &V3, fitted: &[Plane]) -> Vec<Factor> {
    let mut factors = Vec::new();
    let (u, v) = basis(up);
    let mut envelope = None;
    let mut elevation = None;
    for hint in &packet.scale_hints {
        let kind = hint.kind.trim().to_ascii_lowercase().replace(['_', ' '], "-");
        let ids = indices(&kind);
        let units = if matches!(
            kind.as_str(),
            "scale" | "meters-per-unit" | "metres-per-unit" | "m-per-unit"
        ) || kind.ends_with("-meters-per-unit")
            || kind.ends_with("-metres-per-unit")
        {
            Some(1.)
        } else if kind.contains("baseline") {
            let pair = match ids.as_slice() {
                [a, b] => model
                    .poses
                    .iter()
                    .find(|p| p.registered && p.frame_idx == *a)
                    .zip(model.poses.iter().find(|p| p.registered && p.frame_idx == *b)),
                [] => {
                    let registered: Vec<_> = model.poses.iter().filter(|p| p.registered).collect();
                    if registered.len() == 2 {
                        Some((registered[0], registered[1]))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            pair.map(|(a, b)| norm(&sub(&a.center(), &b.center())))
        } else if (kind.contains("distance")
            || kind.contains("scale-bar")
            || kind.contains("lidar")
            || kind.contains("ortho"))
            && ids.len() == 2
        {
            model.tracks.get(ids[0]).zip(model.tracks.get(ids[1])).map(|(a, b)| {
                let delta = sub(&a.xyz, &b.xyz);
                if kind.contains("ortho") {
                    norm(&add(&delta, up, -dot(&delta, up)))
                } else {
                    norm(&delta)
                }
            })
        } else if (kind.contains("elevation") || kind.contains("above-grade")) && ids.len() == 1 {
            let (level, index) = *elevation.get_or_insert_with(|| grade(fitted, up, pts));
            model
                .tracks
                .get(ids[0])
                .and_then(|t| {
                    index.map(|i| {
                        let p = &fitted[i];
                        dot(&sub(&t.xyz, &p.center), &p.normal) / dot(up, &p.normal)
                    })
                })
                .filter(|h| h.abs() > 1e-10 && level.is_finite())
        } else if kind == "height" || kind == "envelope-height" {
            let mut z: Vec<_> = pts.iter().map(|p| dot(p, up)).collect();
            z.sort_unstable_by(f64::total_cmp);
            Some(quantile(&z, 0.999) - quantile(&z, 0.001))
        } else if matches!(
            kind.as_str(),
            "longest-horizontal-span" | "minimum-horizontal-width" | "diameter"
        ) {
            let bounds = envelope
                .get_or_insert_with(|| calipers(&convex_hull(pts.iter().map(|p| [dot(p, &u), dot(p, &v)]).collect())));
            bounds.map(|(span, width)| {
                if kind == "minimum-horizontal-width" {
                    width
                } else {
                    span
                }
            })
        } else {
            None
        };
        if let Some(f) = units.and_then(|d| Factor::distance(hint.value_m, d, hint.sigma_m)) {
            factors.push(f);
        }
    }
    factors
}

pub(crate) fn hint_factor(
    packet: &IngestedPacket,
    model: &SparseModel,
    pts: &[V3],
    up: &V3,
    fitted: &[Plane],
) -> Option<(f64, f64)> {
    let f = combine(&hint_factors(packet, model, pts, up, fitted))?;
    Some((f.scale, f.sigma / f.scale))
}

fn enu(point: V2, origin: V2) -> V2 {
    let eccentricity_squared = 6.6943799901413165e-3;
    let ecef = |coordinate: V2| {
        let (slat, clat) = coordinate[1].to_radians().sin_cos();
        let (slon, clon) = coordinate[0].to_radians().sin_cos();
        let radius = 6378137. / (1. - eccentricity_squared * slat * slat).sqrt();
        [
            radius * clat * clon,
            radius * clat * slon,
            radius * (1. - eccentricity_squared) * slat,
        ]
    };
    let delta = sub(&ecef(point), &ecef(origin));
    let (slat, clat) = origin[1].to_radians().sin_cos();
    let (slon, clon) = origin[0].to_radians().sin_cos();
    [
        dot(&delta, &[-slon, clon, 0.]),
        dot(&delta, &[-slat * clon, -slat * slon, clat]),
    ]
}

#[derive(Clone, Copy)]
struct Segment(V2, V2);

impl Segment {
    fn at(self, t: f64) -> V2 {
        [
            self.0[0] + (self.1[0] - self.0[0]) * t,
            self.0[1] + (self.1[1] - self.0[1]) * t,
        ]
    }
    fn length(self) -> f64 {
        dist2(&self.0, &self.1)
    }
    fn squared_distance(self, p: V2) -> f64 {
        let x = self.1[0] - self.0[0];
        let y = self.1[1] - self.0[1];
        let t = (((p[0] - self.0[0]) * x + (p[1] - self.0[1]) * y) / (x * x + y * y)).clamp(0., 1.);
        let q = self.at(t);
        (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)
    }
}

#[derive(Clone, Copy)]
struct Map {
    a: f64,
    b: f64,
    t: V2,
}

impl Map {
    fn scale(self) -> f64 {
        self.a.hypot(self.b)
    }
    fn point(self, p: V2) -> V2 {
        [
            self.a * p[0] - self.b * p[1] + self.t[0],
            self.b * p[0] + self.a * p[1] + self.t[1],
        ]
    }
    fn inverse_point(self, p: V2) -> V2 {
        let x = p[0] - self.t[0];
        let y = p[1] - self.t[1];
        let d = self.a * self.a + self.b * self.b;
        [(self.a * x + self.b * y) / d, (-self.b * x + self.a * y) / d]
    }
    fn pair(s: Segment, t: Segment) -> Self {
        let x = s.1[0] - s.0[0];
        let y = s.1[1] - s.0[1];
        let d = x * x + y * y;
        let ex = t.1[0] - t.0[0];
        let ey = t.1[1] - t.0[1];
        let mut m = Self {
            a: (x * ex + y * ey) / d,
            b: (x * ey - y * ex) / d,
            t: [0.; 2],
        };
        let p = m.point(s.0);
        m.t = [t.0[0] - p[0], t.0[1] - p[1]];
        m
    }
}

fn wall_segments(fitted: &[Plane], up: &V3, u: &V3, v: &V3) -> Vec<Segment> {
    fitted
        .iter()
        .filter(|p| dot(&p.normal, up).abs() < 0.1)
        .filter_map(|plane| {
            let direction = crate::geom::unit(&crate::geom::cross(up, &plane.normal));
            let mut distances: Vec<_> = plane
                .points
                .iter()
                .map(|p| dot(&sub(p, &plane.center), &direction))
                .collect();
            distances.sort_unstable_by(f64::total_cmp);
            let endpoint = |d| {
                let p = add(&plane.center, &direction, d);
                [dot(&p, u), dot(&p, v)]
            };
            let seg = Segment(
                endpoint(quantile(&distances, 0.02)),
                endpoint(quantile(&distances, 0.98)),
            );
            (seg.length() > 1e-9).then_some(seg)
        })
        .collect()
}

fn nearest(p: V2, edges: &[Segment]) -> (Segment, f64) {
    edges
        .iter()
        .map(|e| (*e, e.squared_distance(p)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap()
}

fn score(map: Map, walls: &[Segment], edges: &[Segment], size: f64) -> f64 {
    let mut forward = 0.;
    let mut reverse = 0.;
    for s in walls {
        for t in [0.08, 0.5, 0.92] {
            forward += nearest(map.point(s.at(t)), edges).1 * s.length();
        }
    }
    for s in edges {
        for t in [0.15, 0.5, 0.85] {
            reverse += nearest(map.inverse_point(s.at(t)), walls).1 * s.length();
        }
    }
    let source_length: f64 = walls.iter().map(|s| s.length()).sum();
    let target_length: f64 = edges.iter().map(|s| s.length()).sum();
    ((forward / source_length + reverse / target_length * map.scale().powi(2)) / 6.).sqrt() / size
}

fn refine(mut map: Map, walls: &[Segment], edges: &[Segment]) -> Map {
    for _ in 0..12 {
        let mut h = vec![vec![0.; 4]; 4];
        let mut rhs = [0.; 4];
        for wall in walls {
            for t in [0.12, 0.35, 0.65, 0.88] {
                let p = wall.at(t);
                let (e, _) = nearest(map.point(p), edges);
                let l = e.length();
                let n = [(e.1[1] - e.0[1]) / l, (e.0[0] - e.1[0]) / l];
                let j = [n[0] * p[0] + n[1] * p[1], n[1] * p[0] - n[0] * p[1], n[0], n[1]];
                let d = n[0] * e.0[0] + n[1] * e.0[1];
                for i in 0..4 {
                    rhs[i] += j[i] * d * l;
                    for k in 0..4 {
                        h[i][k] += j[i] * j[k] * l;
                    }
                }
            }
        }
        let Some(x) = solve_small(&h, &rhs) else { break };
        let next = Map {
            a: x[0],
            b: x[1],
            t: [x[2], x[3]],
        };
        if !(0.75..1.25).contains(&(next.scale() / map.scale())) {
            break;
        }
        let step = (map.a - next.a).hypot(map.b - next.b) + dist2(&map.t, &next.t);
        map = next;
        if step < 1e-10 {
            break;
        }
    }
    map
}

fn match_footprint(packet: &IngestedPacket, walls: &[Segment], hint: Option<Factor>) -> Option<(Map, f64)> {
    if walls.len() < 3 {
        return None;
    }
    let origin = packet.location.as_ref()?.lng_lat?;
    if origin.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let mut matches = Vec::new();
    for footprint in &packet.footprints {
        let Some(ring) = footprint.rings.first() else { continue };
        let ring: Vec<_> = ring.iter().map(|p| enu(*p, origin)).collect();
        if ring.len() < 3 || ring.len() > 256 || ring.iter().flatten().any(|v| !v.is_finite()) {
            continue;
        }
        let edges: Vec<_> = ring
            .iter()
            .zip(ring.iter().cycle().skip(1))
            .take(ring.len())
            .map(|(a, b)| Segment(*a, *b))
            .filter(|s| s.length() > 0.01)
            .collect();
        if edges.len() < 3 {
            continue;
        }
        let Some((size, _)) = calipers(&convex_hull(ring)) else {
            continue;
        };
        if size <= 0. {
            continue;
        }
        let mut candidates = Vec::new();
        let mut anchors = edges.clone();
        anchors.sort_unstable_by(|a, b| b.length().total_cmp(&a.length()));
        for s in walls {
            for &e in anchors.iter().take(24) {
                for target in [e, Segment(e.1, e.0)] {
                    let map = Map::pair(*s, target);
                    if hint.is_some_and(|f| (map.scale() - f.scale).abs() > 0.12 * f.scale + 4. * f.sigma) {
                        continue;
                    }
                    let loss = score(map, walls, &edges, size);
                    if loss < 0.1 {
                        candidates.push((loss, map));
                    }
                }
            }
        }
        candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for (_, initial) in candidates.into_iter().take(4) {
            let map = refine(initial, walls, &edges);
            let loss = score(map, walls, &edges, size);
            if loss < 0.018 && hint.is_none_or(|f| (map.scale() - f.scale).abs() <= 0.04 * f.scale + 3. * f.sigma) {
                matches.push((loss, map));
            }
        }
    }
    matches.sort_by(|a, b| a.0.total_cmp(&b.0));
    let &(loss, best) = matches.first()?;
    if matches
        .iter()
        .skip(1)
        .take_while(|(cost, _)| *cost <= loss + 0.003)
        .any(|(_, m)| (m.scale() / best.scale() - 1.).abs() > 0.05)
    {
        return None;
    }
    Some((best, loss))
}

const SCALE_SIGMA_NOTE: &str = "Relative standard deviation of the fused metric scale = ";

pub(crate) fn relative_scale_sigma(model: &SparseModel) -> Option<f64> {
    model
        .notes
        .iter()
        .rev()
        .find_map(|note| note.strip_prefix(SCALE_SIGMA_NOTE)?.parse::<f64>().ok())
}
pub fn fuse_multimodal(packet: &IngestedPacket, model: &mut SparseModel) -> Result<(), String> {
    if model.frame == FrameKind::Reference
        || relative_scale_sigma(model).is_some()
        || (packet.footprints.is_empty() && (model.frame == FrameKind::Local || packet.scale_hints.is_empty()))
    {
        return Ok(());
    }
    let all: Vec<_> = model
        .tracks
        .iter()
        .map(|t| t.xyz)
        .filter(|p| p.iter().all(|x| x.is_finite()))
        .collect();
    let pts = sample(&all, 3072);
    let sigma = median(
        model
            .tracks
            .iter()
            .map(|t| ((t.cov[0] + t.cov[4] + t.cov[8]) / 3.).max(0.).sqrt())
            .collect(),
    );
    let fitted = planes(&pts, tolerance(&pts, sigma));
    let metric = model.frame == FrameKind::Local;
    let Some(up) = (if metric {
        Some(UP)
    } else {
        architectural_up(&fitted, rig_up(model))
    }) else {
        return Ok(());
    };
    let (u, v) = basis(&up);
    let mut factors = hint_factors(packet, model, &all, &up, &fitted);
    let walls = wall_segments(&fitted, &up, &u, &v);
    let metric_constraint = Factor { scale: 1., sigma: 0. };
    let prior = if metric {
        Some(metric_constraint)
    } else {
        combine(&factors)
    };
    let outline = match_footprint(packet, &walls, prior);
    if metric && outline.is_none() {
        return Ok(());
    }
    if let Some((map, loss)) = outline {
        factors.push(Factor {
            scale: map.scale(),
            sigma: map.scale() * loss.max(1e-7),
        });
    }
    let Some(factor) = (if metric {
        Some(metric_constraint)
    } else {
        combine(&factors)
    }) else {
        return Ok(());
    };
    let scale = factor.scale;
    let (c, s, mut offset) = if let Some((map, _)) = outline {
        let center = walls.iter().fold([0.; 2], |a, e| {
            let p = e.at(0.5);
            [a[0] + p[0] / walls.len() as f64, a[1] + p[1] / walls.len() as f64]
        });
        let anchor = map.point(center);
        let (c, s) = (map.a / map.scale(), map.b / map.scale());
        (
            c,
            s,
            [
                anchor[0] - scale * (c * center[0] - s * center[1]),
                anchor[1] - scale * (s * center[0] + c * center[1]),
                0.,
            ],
        )
    } else {
        (1., 0., [0.; 3])
    };
    let (level, ground) = grade(&fitted, &up, &pts);
    offset[2] = -scale * level;
    let east = add(&u.map(|x| c * x), &v, -s);
    let north = add(&u.map(|x| s * x), &v, c);
    let rot: M3 = [
        east[0], east[1], east[2], north[0], north[1], north[2], up[0], up[1], up[2],
    ];
    let rt = tr3(&rot);
    let transform = |p: &V3| add(&offset, &mv3(&rot, p), scale);
    let covariance = |cov: &M3| mul3(&mul3(&rot, cov), &rt).map(|x| x * scale * scale);
    for pose in &mut model.poses {
        let center = transform(&pose.center());
        pose.r_w2c = mul3(&pose.r_w2c, &rt);
        pose.t_w2c = mv3(&pose.r_w2c, &center).map(|x| -x);
        pose.cov_center = covariance(&pose.cov_center);
    }
    for track in &mut model.tracks {
        track.xyz = transform(&track.xyz);
        track.cov = covariance(&track.cov);
    }
    model.frame = FrameKind::Local;
    let source = if outline.is_some() {
        "footprint edges in the local tangent plane; repeated outlines can leave yaw ambiguous"
    } else {
        "packet scale hints; horizontal heading is arbitrary"
    };
    let datum = if ground.is_some() {
        "fitted grade plane"
    } else {
        "lower observed height"
    };
    model.notes.push(format!(
        "Metric local Z-up frame from {source}; scale {scale:.9} m/unit, {} fitted planes, vertical origin at {datum}.",
        fitted.len()
    ));
    model.notes.push(format!("{SCALE_SIGMA_NOTE}{}", factor.sigma / scale));
    Ok(())
}
