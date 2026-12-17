//! Check existing correspondences for inconsistent geometry and handedness.

use super::*;

fn split_seq_name(name: &str) -> Option<(String, i64)> {
    let bytes = name.as_bytes();
    let mut split = bytes.len();
    while split > 0 && bytes[split - 1].is_ascii_digit() {
        split -= 1;
    }
    if split == 0 || split == bytes.len() {
        return None;
    }
    let prefix = &name[..split];
    let num: i64 = name[split..].parse().ok()?;
    Some((prefix.to_string(), num))
}

#[inline]
fn cross2(a: &V2, b: &V2, c: &V2) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn triple_handedness_stats(pa: &[V2], pb: &[V2], subset: &[usize]) -> (usize, usize, Vec<usize>, Vec<usize>) {
    let n = pa.len();
    let mut pt_agree = vec![0usize; n];
    let mut pt_flip = vec![0usize; n];
    let mut agree = 0usize;
    let mut flip = 0usize;
    let m = subset.len();
    if m < 3 {
        return (0, 0, pt_agree, pt_flip);
    }
    let step = if m > 22 { (m / 18).max(1) } else { 1 };
    let sample: Vec<usize> = subset.iter().step_by(step).copied().collect();
    let k = sample.len();
    for ii in 0..k {
        let i = sample[ii];
        for jj in ii + 1..k {
            let j = sample[jj];
            let dab = dist2(&pa[i], &pa[j]);
            let dbb = dist2(&pb[i], &pb[j]);
            if dab < 6.0 || dbb < 6.0 {
                continue;
            }
            for &sample_id in &sample[jj + 1..k] {
                let l = sample_id;
                let ca = cross2(&pa[i], &pa[j], &pa[l]);
                let cb = cross2(&pb[i], &pb[j], &pb[l]);
                let min_h_a = ca.abs() / dab.max(dist2(&pa[j], &pa[l])).max(dist2(&pa[l], &pa[i])).max(1.0);
                let min_h_b = cb.abs() / dbb.max(dist2(&pb[j], &pb[l])).max(dist2(&pb[l], &pb[i])).max(1.0);
                if min_h_a < 4.0 || min_h_b < 4.0 {
                    continue;
                }
                if ca * cb > 0.0 {
                    agree += 1;
                    pt_agree[i] += 1;
                    pt_agree[j] += 1;
                    pt_agree[l] += 1;
                } else {
                    flip += 1;
                    pt_flip[i] += 1;
                    pt_flip[j] += 1;
                    pt_flip[l] += 1;
                }
            }
        }
    }
    (agree, flip, pt_agree, pt_flip)
}

fn homography_median_err(pa: &[V2], pb: &[V2]) -> f64 {
    if pa.len() < 4 {
        return f64::INFINITY;
    }
    let Some(h) = homography_dlt(pa, pb) else { return f64::INFINITY };
    if !homography_cheirality_ok(&h, pa) {
        return f64::INFINITY;
    }
    let Some(hi) = inv3_m3(&h) else { return f64::INFINITY };
    let mut errs: Vec<f64> =
        pa.iter().zip(pb).map(|(a, b)| (0.5 * homography_sym_err2(&h, &hi, a, b)).sqrt()).collect();
    errs.sort_by(|a, b| a.total_cmp(b));
    errs[errs.len() / 2]
}

fn epipolar_median_err(pa: &[V2], pb: &[V2]) -> f64 {
    if pa.len() < 8 {
        return f64::INFINITY;
    }
    let Some(f) = eight_point(pa, pb, false) else { return f64::INFINITY };
    let mut errs: Vec<f64> = pa.iter().zip(pb).map(|(a, b)| sampson2(&f, a, b).sqrt()).collect();
    errs.sort_by(|a, b| a.total_cmp(b));
    errs[errs.len() / 2]
}

#[derive(Clone, Debug)]
pub struct ValidationIssue {
    pub severity: String,
    pub kind: String,
    pub views: [String; 2],
    pub points: Vec<String>,
    pub message: String,
    pub suggested_remap: Vec<(String, String)>,
}

#[derive(Clone, Debug)]
pub struct ValidationReport {
    pub ok: bool,
    pub issues: Vec<ValidationIssue>,
}

impl ValidationReport {
    pub fn to_json(&self) -> Value {
        json!({
            "ok": self.ok,
            "issueCount": self.issues.len(),
            "issues": self.issues.iter().map(|is| json!({
                "severity": is.severity,
                "kind": is.kind,
                "views": is.views,
                "points": is.points,
                "message": is.message,
                "suggestedRemap": is.suggested_remap,
            })).collect::<Vec<_>>()
        })
    }
}

pub fn validate_scene_correspondences(sc: &Scene) -> ValidationReport {
    let views: Vec<String> = sc.views.keys().cloned().collect();
    let mut issues = vec![];
    let mut planar_groups: Vec<(String, HashSet<String>)> = vec![];
    for (name, lv) in &sc.level {
        planar_groups.push((format!("level \"{name}\""), lv.points().iter().cloned().collect()));
    }
    for (i, rc) in sc.rects.iter().enumerate() {
        let nm = rc.name.clone().unwrap_or_else(|| format!("rect {}", i + 1));
        planar_groups.push((format!("rect \"{nm}\""), rc.points.iter().cloned().collect()));
    }
    for (i, pl) in sc.planes.iter().enumerate() {
        let nm = pl.name.clone().unwrap_or_else(|| format!("plane {}", i + 1));
        let mut s: HashSet<String> = pl.points.iter().cloned().collect();
        s.insert(pl.through.clone());
        planar_groups.push((format!("plane \"{nm}\""), s));
    }
    for (i, cp) in sc.coplanar.iter().enumerate() {
        let nm = cp.name.clone().unwrap_or_else(|| format!("coplanar {}", i + 1));
        planar_groups.push((format!("coplanar \"{nm}\""), cp.points.iter().cloned().collect()));
    }

    for vi in 0..views.len() {
        for vj in vi + 1..views.len() {
            let va = &views[vi];
            let vb = &views[vj];
            let mut names = vec![];
            let mut pa = vec![];
            let mut pb = vec![];
            for (pt_name, _) in &sc.points {
                if let (Some(qa), Some(qb)) = (sc.point_pixel(pt_name, va), sc.point_pixel(pt_name, vb)) {
                    names.push(pt_name.clone());
                    pa.push(qa);
                    pb.push(qb);
                }
            }
            let n = names.len();
            if n < 4 {
                continue;
            }
            let all_idx: Vec<usize> = (0..n).collect();
            let (ag_all, fl_all, pt_ag, pt_fl) = triple_handedness_stats(&pa, &pb, &all_idx);

            let mut groups_by_prefix: BTreeMap<String, Vec<(i64, usize)>> = BTreeMap::new();
            for (idx, nm) in names.iter().enumerate() {
                if let Some((pref, num)) = split_seq_name(nm) {
                    groups_by_prefix.entry(pref).or_default().push((num, idx));
                }
            }
            let mut caught_seq_inversion = false;
            for (_pref, mut members) in groups_by_prefix {
                if members.len() < 3 {
                    continue;
                }
                members.sort_by_key(|x| x.0);
                let idxs: Vec<usize> = members.iter().map(|x| x.1).collect();
                let mut pb_rev = pb.clone();
                let m = idxs.len();
                for t in 0..m {
                    pb_rev[idxs[t]] = pb[idxs[m - 1 - t]];
                }
                let (ag_rev, fl_rev, _, _) = triple_handedness_stats(&pa, &pb_rev, &all_idx);
                let orig_ratio =
                    if ag_all + fl_all > 0 { ag_all as f64 / (ag_all + fl_all) as f64 } else { 1.0 };
                let rev_ratio =
                    if ag_rev + fl_rev > 0 { ag_rev as f64 / (ag_rev + fl_rev) as f64 } else { 1.0 };
                let h_orig = homography_median_err(&pa, &pb);
                let h_rev = homography_median_err(&pa, &pb_rev);
                let f_orig = epipolar_median_err(&pa, &pb);
                let f_rev = epipolar_median_err(&pa, &pb_rev);
                let orient_fixed = ag_all + fl_all >= 3
                    && orig_ratio < 0.72
                    && rev_ratio > 0.90
                    && rev_ratio >= orig_ratio + 0.18;
                let h_much_better = h_orig.is_finite()
                    && h_rev.is_finite()
                    && h_orig > 8.0
                    && h_rev < 0.35 * h_orig
                    && h_rev < 8.0;
                let f_much_better = f_orig.is_finite()
                    && f_rev.is_finite()
                    && f_orig > 6.0
                    && f_rev < 0.35 * f_orig
                    && f_rev < 5.0;
                if (orient_fixed && (!h_orig.is_finite() || !h_rev.is_finite() || h_rev < 0.7 * h_orig))
                    || (h_much_better && rev_ratio >= orig_ratio + 0.05)
                    || (f_much_better && rev_ratio >= orig_ratio)
                {
                    caught_seq_inversion = true;
                    let seq_names: Vec<String> = idxs.iter().map(|&i| names[i].clone()).collect();
                    let [first, .., last] = seq_names.as_slice() else { continue };
                    let remap: Vec<(String, String)> =
                        (0..m).map(|t| (names[idxs[t]].clone(), names[idxs[m - 1 - t]].clone())).collect();
                    issues.push(ValidationIssue {
                        severity: "error".into(),
                        kind: "mirror_order_inversion".into(),
                        views: [va.clone(), vb.clone()],
                        points: seq_names.clone(),
                        message: format!(
                            "MIRROR/ORDER INVERSION between views \"{va}\" and \"{vb}\": sequence {}..{} ({} points) is reversed (triple orientation agreement {:.0}% -> {:.0}%, homography error {:.1} px -> {:.1} px if reversed in \"{vb}\")",
                            first,
                            last,
                            m,
                            orig_ratio * 100.0,
                            rev_ratio * 100.0,
                            h_orig.min(999.9),
                            h_rev.min(999.9),
                        ),
                        suggested_remap: remap,
                    });
                }
            }

            if !caught_seq_inversion {
                for (gname, set) in &planar_groups {
                    let sub: Vec<usize> = (0..n).filter(|i| set.contains(&names[*i])).collect();
                    if sub.len() < 4 {
                        continue;
                    }
                    let (ag, fl, _, _) = triple_handedness_stats(&pa, &pb, &sub);
                    if ag + fl >= 2 && fl > ag && (fl as f64 / (ag + fl) as f64) > 0.7 {
                        let pts_in: Vec<String> = sub.iter().map(|&i| names[i].clone()).collect();
                        issues.push(ValidationIssue {
                            severity: "error".into(),
                            kind: "handedness_flip".into(),
                            views: [va.clone(), vb.clone()],
                            points: pts_in,
                            message: format!(
                                "HANDEDNESS FLIP between views \"{va}\" and \"{vb}\" on {gname}: {fl}/{} point triples invert cyclic orientation (mirrored/reversed picks or flipped image)",
                                ag + fl
                            ),
                            suggested_remap: vec![],
                        });
                    }
                }
            }

            if !caught_seq_inversion && n >= 5 {
                let mut suspects: Vec<(f64, usize)> = (0..n)
                    .filter_map(|i| {
                        let tot = pt_ag[i] + pt_fl[i];
                        if tot >= 3 {
                            let fr = pt_fl[i] as f64 / tot as f64;
                            (fr > 0.35).then_some((fr, i))
                        } else {
                            None
                        }
                    })
                    .collect();
                suspects.sort_by(|a, b| b.0.total_cmp(&a.0));
                if suspects.len() >= 2 {
                    let i = suspects[0].1;
                    let j = suspects[1].1;
                    let mut pb_swap = pb.clone();
                    pb_swap.swap(i, j);
                    let (ag_sw, fl_sw, _, _) = triple_handedness_stats(&pa, &pb_swap, &all_idx);
                    let orig_r =
                        if ag_all + fl_all > 0 { ag_all as f64 / (ag_all + fl_all) as f64 } else { 1.0 };
                    let sw_r = if ag_sw + fl_sw > 0 { ag_sw as f64 / (ag_sw + fl_sw) as f64 } else { 1.0 };
                    let h_o = homography_median_err(&pa, &pb);
                    let h_s = homography_median_err(&pa, &pb_swap);
                    if (sw_r > orig_r + 0.15 && sw_r > 0.85)
                        || (h_o.is_finite() && h_s.is_finite() && h_o > 8.0 && h_s < 0.35 * h_o)
                    {
                        issues.push(ValidationIssue {
                            severity: "error".into(),
                            kind: "swapped_tie_pair".into(),
                            views: [va.clone(), vb.clone()],
                            points: vec![names[i].clone(), names[j].clone()],
                            message: format!(
                                "SWAPPED TIES between views \"{va}\" and \"{vb}\": \"{}\" and \"{}\" appear swapped (swapping lifts orientation agreement {:.0}% -> {:.0}%)",
                                names[i],
                                names[j],
                                orig_r * 100.0,
                                sw_r * 100.0,
                            ),
                            suggested_remap: vec![(names[i].clone(), names[j].clone()), (names[j].clone(), names[i].clone())],
                        });
                    }
                }
            }

            if !caught_seq_inversion && n >= 10 {
                if let Some(ff) = ransac_epipolar(&pa, &pb, 6.0, 0x1234, false, 1000) {
                    if ff.count >= (n * 7) / 10 {
                        for i in 0..n {
                            if !ff.inliers[i] {
                                let e = sampson2(&ff.model, &pa[i], &pb[i]).sqrt();
                                if e > 15.0 {
                                    issues.push(ValidationIssue {
                                        severity: "warning".into(),
                                        kind: "epipolar_outlier".into(),
                                        views: [va.clone(), vb.clone()],
                                        points: vec![names[i].clone()],
                                        message: format!(
                                            "EPIPOLAR OUTLIER: \"{}\" between \"{va}\" and \"{vb}\" lies {:.1} px off the epipolar line",
                                            names[i], e
                                        ),
                                        suggested_remap: vec![],
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let ok = !issues.iter().any(|i| i.severity == "error");
    ValidationReport { ok, issues }
}
