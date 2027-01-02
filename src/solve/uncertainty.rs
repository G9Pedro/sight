//! Propagation, measurement functions, observability and scale diagnostics.
use super::*;

fn deviation(variance: f64) -> f64 {
    // A negative or non-finite variance is a failed uncertainty estimate.
    // Clamping it to zero would imply perfect measurement precision.
    if variance.is_finite() && variance >= 0. {
        variance.sqrt()
    } else {
        f64::NAN
    }
}

impl Fit {
    /// Numerical fallback for caller-supplied scalar functions. Preserve
    /// invalid differences so callers can distinguish them from zero slope.
    pub fn grad(&self, f: &dyn Fn(&[f64]) -> f64) -> Vec<f64> {
        let mut q = self.p.clone();
        (0..self.p.len())
            .map(|k| {
                let h = 1e-6 * self.p[k].abs().max(1.0);
                let v = q[k];
                q[k] = v + h;
                let a = f(&q);
                q[k] = v - h;
                let b = f(&q);
                q[k] = v;
                (a - b) / (2.0 * h)
            })
            .collect()
    }

    pub fn cov_mul(&self, g: &[f64]) -> Option<Vec<f64>> {
        if g.len() != self.p.len() || g.iter().any(|v| !v.is_finite()) {
            return None;
        }
        if let Some(sc) = &self.scov {
            return Some(sc.mul_vec(g));
        }
        self.cov.as_ref().map(|m| m.mul_vec(g))
    }

    pub fn error(&self, f: &dyn Fn(&[f64]) -> f64) -> f64 {
        self.gradient_error(&self.grad(f))
    }

    /// Variance of the functional with gradient `g`: the noise model scaled
    /// by the variance factor, plus the systematic error found after the fit.
    pub fn variance(&self, g: &[f64]) -> Option<f64> {
        let raw = match &self.scov {
            Some(sc) if g.len() == self.p.len() => sc.quad_form(g),
            _ => {
                let cg = self.cov_mul(g)?;
                g.iter().zip(&cg).map(|(a, b)| a * b).sum::<f64>()
            }
        };
        Some(self.with_systematic(g, self.vf * raw))
    }

    /// Add the systematic share to a nominal variance of `g`.
    pub(crate) fn with_systematic(&self, g: &[f64], nominal: f64) -> f64 {
        if nominal > 0.0 && nominal.is_finite() {
            nominal + self.systematic.variance(g, nominal)
        } else {
            nominal
        }
    }

    fn sparse_variance(&self, sc: &SchurCov, row: &[(usize, f64)]) -> f64 {
        let nominal = self.vf * sc.quad_sparse(row);
        if nominal > 0.0 && nominal.is_finite() {
            nominal + self.systematic.variance_sparse(row, nominal)
        } else {
            nominal
        }
    }

    fn gradient_error(&self, g: &[f64]) -> f64 {
        self.variance(g).map_or(f64::NAN, deviation)
    }

    pub fn parameter_error(&self, parameter: usize) -> f64 {
        if let Some(sc) = self.scov.as_ref().filter(|_| parameter < self.p.len()) {
            return deviation(self.sparse_variance(sc, &[(parameter, 1.0)]));
        }
        let mut g = vec![0.; self.p.len()];
        let Some(component) = g.get_mut(parameter) else { return f64::NAN };
        *component = 1.;
        self.gradient_error(&g)
    }

    pub(super) fn prediction(&self, v: usize, r: usize) -> Option<Reprojection> {
        if v >= self.c.nv() || r >= self.c.n() {
            return None;
        }
        let jl = so3_left_jac(&[self.p[7 * v], self.p[7 * v + 1], self.p[7 * v + 2]]);
        let frame = crate::problem::ProjectionFrame {
            camera: &self.cam(v),
            rotation_jacobian: &jl,
            range: self.p[7 * v + 6].exp(),
            view: v,
        };
        frame.linearize(&self.prob, &self.p, r, None).ok()
    }

    pub fn reproj_sigma_px(&self, v: usize, r: usize) -> Option<[f64; 2]> {
        self.prediction_sigma(&self.prediction(v, r)?)
    }

    pub(super) fn prediction_sigma(&self, projected: &Reprojection) -> Option<V2> {
        let sc = self.scov.as_ref()?;
        let mut sigma = [0.; 2];
        for (dst, row) in sigma.iter_mut().zip(&projected.rows) {
            let variance = self.sparse_variance(sc, row);
            if !variance.is_finite() || variance < 0.0 {
                return None;
            }
            *dst = variance.sqrt();
        }
        Some(sigma)
    }

    pub fn cam(&self, v: usize) -> Camera {
        self.prob.cam(&self.c, &self.p, v)
    }
    pub fn at(&self, r: usize) -> V3 {
        self.prob.at(&self.p, r)
    }

    pub fn contributions(&self, f: &dyn Fn(&[f64]) -> f64) -> Option<(f64, Vec<f64>)> {
        self.gradient_contributions(&self.grad(f))
    }

    pub(super) fn gradient_contributions(&self, gradient: &[f64]) -> Option<(f64, Vec<f64>)> {
        let u = self.cov_mul(gradient)?;
        let mut parts = Vec::with_capacity(self.rows.len());
        let mut total = 0.0;
        for row in &self.rows {
            let s: f64 = row.entries.iter().map(|&(k, v)| v * u[k]).sum();
            let v = (s * row.weight).powi(2) * self.vf;
            total += v;
            parts.push(v);
        }
        Some((total, parts))
    }

    pub fn dominant(&self, f: &dyn Fn(&[f64]) -> f64, top: usize) -> Vec<(String, String, f64)> {
        self.dominant_gradient(&self.grad(f), top)
    }

    pub(super) fn dominant_gradient(&self, gradient: &[f64], top: usize) -> Vec<(String, String, f64)> {
        let Some((total, parts)) = self.gradient_contributions(gradient) else { return vec![] };
        if total.is_nan() || total <= 0.0 {
            return vec![];
        }
        let mut by: IndexMap<(Class, String), f64> = IndexMap::new();
        for (l, v) in self.labels.iter().zip(&parts) {
            let item = match l.class {
                Class::Click => {
                    format!("clicks in view {}", l.item.rsplit_once('@').map(|x| x.1).unwrap_or(&l.item))
                }
                _ => l.item.clone(),
            };
            *by.entry((l.class, item)).or_insert(0.0) += v;
        }
        let added = self.systematic.variance(gradient, total);
        let mut v: Vec<(String, String, f64)> =
            by.into_iter().map(|((c, i), x)| (c.name().to_string(), i, x / (total + added))).collect();
        if added > 0.0 {
            v.push(("systematic".into(), self.systematic.source().into(), added / (total + added)));
        }
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v.truncate(top);
        v
    }

    pub fn tilt_error(&self, v: usize) -> f64 {
        if v >= self.c.nv() {
            return f64::NAN;
        }
        let i = 7 * v;
        let Some(tilt) = self.cam(v).tilt_gradient(&[self.p[i], self.p[i + 1], self.p[i + 2]]) else {
            return f64::NAN;
        };
        let mut g = vec![0.; self.p.len()];
        g[i..i + 3].copy_from_slice(&tilt);
        self.gradient_error(&g)
    }

    pub fn geometry_diagnostics(&self) -> (Vec<String>, Value) {
        let mut msgs = vec![];
        let mut rank_info = Value::Null;
        if let Some(sc) = &self.scov {
            if !sc.degenerate_blocks.is_empty() {
                let names: Vec<String> = sc
                    .degenerate_blocks
                    .iter()
                    .take(5)
                    .map(|&b| {
                        let k = sc.part.block_of[b][0];
                        let r = (k - self.prob.xo) / 3;
                        self.c.refs[r].clone()
                    })
                    .collect();
                msgs.push(format!("RANK DEFICIENCY (points): {} has poorly constrained 3D depth (parallel rays or single view)", names.join(", ")));
            }
            if let Some(rd) = &sc.rank_diag {
                let deficient = rd.rank < rd.dim;
                let mut modes = vec![];
                for (ev, vec) in rd.null_modes.iter().take(3) {
                    let mut top: Vec<(usize, f64)> =
                        vec.iter().enumerate().map(|(ia, v)| (sc.part.global_of[ia], v.abs())).collect();
                    top.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let names: Vec<String> = top
                        .iter()
                        .take(3)
                        .filter(|x| x.1 > 0.15)
                        .map(|(k, _)| self.prob.param_label(&self.c, *k))
                        .collect();
                    modes.push(json!({ "relEig": *ev, "params": names }));
                }
                if deficient && !modes.is_empty() {
                    let top_p: Vec<String> = modes[0]["params"]
                        .as_array()
                        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                        .unwrap_or_default();
                    if !top_p.is_empty() {
                        msgs.push(format!("RANK DEFICIENCY: reduced system rank {}/{} (cond {:.2e}); weakly constrained mode involves {}", rd.rank, rd.dim, rd.cond_norm, top_p.join(", ")));
                    }
                }
                rank_info = json!({
                    "rank": rd.rank,
                    "dim": rd.dim,
                    "schurBlocks": sc.part.n_b,
                    "condNorm": if rd.cond_norm.is_finite() { json!(rd.cond_norm) } else { Value::Null },
                    "ridge": sc.ridge,
                    "weakModes": modes,
                });
            }
        }
        let n = self.c.n();
        if n >= 3 {
            let pts: Vec<V3> = (0..n).map(|r| self.at(r)).collect();
            let mu = pts.iter().fold([0.0; 3], |a, p| add(&a, p, 1.0 / n as f64));
            let mut cov2 = vec![vec![0.0; 2]; 2];
            let mut cov3 = vec![vec![0.0; 3]; 3];
            for p in &pts {
                let d = sub(p, &mu);
                for i in 0..2 {
                    for j in 0..2 {
                        cov2[i][j] += d[i] * d[j];
                    }
                }
                for i in 0..3 {
                    for j in 0..3 {
                        cov3[i][j] += d[i] * d[j];
                    }
                }
            }
            let (v2, _) = sym_eig(&cov2);
            if v2[1] > 1e-6 && v2[0] / v2[1] < 1e-4 {
                msgs.push("COLLINEARITY WARNING: scene points are nearly collinear in plan; cross-axis angles, tilt, and lateral scale may be poorly constrained".into());
            }
            let (v3, _) = sym_eig(&cov3);
            if self.c.nv() >= 2
                && n >= 6
                && v3[2] > 1e-6
                && v3[0] / v3[2] < 1e-5
                && self.c.specs.iter().all(|s| s.firm_fov().is_none())
            {
                msgs.push("COPLANARITY NOTE: all 3D points are nearly coplanar with unfixed lenses; focal length may be coupled with range unless a known --fov, horizon, or out-of-plane point is added".into());
            }
        }
        let cams: Vec<Camera> = (0..self.c.nv()).map(|v| self.cam(v)).collect();
        let mut weak_pts = vec![];
        for r in 0..n {
            let vs: Vec<usize> = (0..self.c.nv()).filter(|&v| self.c.seen[v].contains_key(&r)).collect();
            if vs.len() < 2 {
                continue;
            }
            let x = self.at(r);
            let mut max_ang = 0.0f64;
            for i in 0..vs.len() {
                let di = unit(&sub(&x, &cams[vs[i]].center()));
                for j in i + 1..vs.len() {
                    let dj = unit(&sub(&x, &cams[vs[j]].center()));
                    let ang = dot(&di, &dj).clamp(-1.0, 1.0).acos() * RAD;
                    max_ang = max_ang.max(ang);
                }
            }
            if max_ang < 3.0 {
                weak_pts.push(format!("{} ({:.1} deg)", self.c.refs[r], max_ang));
            }
        }
        if !weak_pts.is_empty() {
            let shown: Vec<String> = weak_pts.into_iter().take(4).collect();
            msgs.push(format!("WEAK TRIANGULATION ANGLE: {} seen under < 3 deg parallax; add a wider-baseline view for sub-inch depth", shown.join(", ")));
        }
        (msgs, rank_info)
    }

    pub fn scale_fusion_json(&self) -> Value {
        let mut anchors = vec![];
        let mut chi2 = 0.0;
        let mut w_rel_sum = 0.0;
        for b in &self.c.bars {
            let fitted = norm(&sub(&self.at(b.a), &self.at(b.b)));
            let miss = fitted - b.l;
            let z = miss / b.sigma;
            chi2 += z * z;
            let rel_s = b.sigma / b.l.max(1e-9);
            w_rel_sum += 1.0 / (rel_s * rel_s);
            anchors.push(json!({ "kind": "bar", "name": b.name, "knownM": r3(b.l), "fittedM": r3(fitted), "missM": r3(miss), "sigmaM": r3(b.sigma), "z": r3(z), "source": b.source }));
        }
        for rc in &self.c.rects {
            let w_fit = 0.5
                * (norm(&sub(&self.at(rc.pts[1]), &self.at(rc.pts[0])))
                    + norm(&sub(&self.at(rc.pts[2]), &self.at(rc.pts[3]))));
            let h_fit = 0.5
                * (norm(&sub(&self.at(rc.pts[2]), &self.at(rc.pts[1])))
                    + norm(&sub(&self.at(rc.pts[3]), &self.at(rc.pts[0]))));
            let zw = (w_fit - rc.w) / rc.w_sigma;
            let zh = (h_fit - rc.h) / rc.h_sigma;
            chi2 += zw * zw + zh * zh;
            let rel_w = rc.w_sigma / rc.w.max(1e-9);
            let rel_h = rc.h_sigma / rc.h.max(1e-9);
            w_rel_sum += 2.0 / (rel_w * rel_w) + 2.0 / (rel_h * rel_h);
            anchors.push(json!({ "kind": "rect", "name": rc.name, "knownW": r3(rc.w), "fittedW": r3(w_fit), "knownH": r3(rc.h), "fittedH": r3(h_fit), "zW": r3(zw), "zH": r3(zh), "source": rc.source }));
        }
        for (i, ci) in self.c.circles.iter().enumerate() {
            if let Some(d) = ci.diameter {
                let fitted = 2.0 * self.p[self.prob.ro + i];
                let miss = fitted - d;
                let z = miss / ci.sigma;
                chi2 += z * z;
                let rel_s = ci.sigma / d.max(1e-9);
                w_rel_sum += 1.0 / (rel_s * rel_s);
                anchors.push(json!({ "kind": "circle", "name": ci.name, "knownM": r3(d), "fittedM": r3(fitted), "missM": r3(miss), "sigmaM": r3(ci.sigma), "z": r3(z), "source": ci.source }));
            }
        }
        for (i, cy) in self.c.cylinders.iter().enumerate() {
            if let Some(d) = cy.diameter {
                let fitted = 2.0 * self.p[self.prob.cyl_rad_idx[i]];
                let miss = fitted - d;
                let z = miss / cy.sigma;
                chi2 += z * z;
                let rel_s = cy.sigma / d.max(1e-9);
                w_rel_sum += 1.0 / (rel_s * rel_s);
                anchors.push(json!({ "kind": "cylinder", "name": cy.name, "knownM": r3(d), "fittedM": r3(fitted), "missM": r3(miss), "sigmaM": r3(cy.sigma), "z": r3(z), "source": cy.source }));
            }
        }
        for (bi, bay) in self.c.bays.iter().enumerate() {
            if let Some(pk) = bay.pitch {
                let fitted = self.p[self.prob.bayo + 6 * bi + 5];
                let miss = fitted - pk;
                let z = miss / bay.pitch_sigma;
                chi2 += z * z;
                let rel_s = bay.pitch_sigma / pk.max(1e-9);
                w_rel_sum += 1.0 / (rel_s * rel_s);
                anchors.push(json!({ "kind": "bay", "name": bay.name, "knownM": r3(pk), "fittedM": r3(fitted), "missM": r3(miss), "sigmaM": r3(bay.pitch_sigma), "z": r3(z), "source": bay.source }));
            }
        }
        let fused_rel = if w_rel_sum > 0.0 { (1.0 / w_rel_sum).sqrt() } else { f64::NAN };
        json!({ "anchors": anchors, "anchorCount": anchors.len(), "anchorChi2": r3(chi2), "fusedScaleRelSigma": r3(fused_rel) })
    }
}
