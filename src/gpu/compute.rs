//! Dispatch image and matching operations on device buffers.

pub type DescriptorMatches = (Vec<(f32, f32, u32)>, Vec<(f32, f32, u32)>);

use super::*;

fn descriptor_count(data: &[f32]) -> crate::error::Result<usize> {
    if data.len() % 128 != 0 || data.len() > i32::MAX as usize {
        return Err("invalid 128-D descriptor buffer length".into());
    }
    Ok(data.len() / 128)
}

impl GpuContext {
    // =========================================================================
    // Public High-Level GPU Compute Primitives
    // =========================================================================

    /// GPU 128-D descriptor exhaustive matcher: returns `(rows, cols)` of `(s1, s2, best_idx)`.
    pub fn match_descriptors_128(&self, a: &[f32], b: &[f32]) -> crate::error::Result<DescriptorMatches> {
        let na = descriptor_count(a)?;
        let nb = descriptor_count(b)?;
        if na == 0 || nb == 0 {
            return Ok((vec![], vec![]));
        }
        let _guard = self.lock.lock().map_err(|_| "gpu lock poisoned")?;
        let buf_a = self.alloc_copy(a, CL_MEM_READ_ONLY)?;
        let buf_b = self.alloc_copy(b, CL_MEM_READ_ONLY)?;
        let r_s1 = self.alloc_empty(na * 4, CL_MEM_WRITE_ONLY)?;
        let r_s2 = self.alloc_empty(na * 4, CL_MEM_WRITE_ONLY)?;
        let r_j = self.alloc_empty(na * 4, CL_MEM_WRITE_ONLY)?;
        let c_s1 = self.alloc_empty(nb * 4, CL_MEM_WRITE_ONLY)?;
        let c_s2 = self.alloc_empty(nb * 4, CL_MEM_WRITE_ONLY)?;
        let c_i = self.alloc_empty(nb * 4, CL_MEM_WRITE_ONLY)?;

        let k = self.create_kernel("match_128_rows")?;
        // Pass 1: A -> B (rows)
        let (na_i, nb_i, zero_i) = (kernel_int(na)?, kernel_int(nb)?, 0i32);
        self.set_arg_buf(&k, 0, &buf_a)?;
        self.set_arg_buf(&k, 1, &buf_b)?;
        self.set_arg_val(&k, 2, &na_i)?;
        self.set_arg_val(&k, 3, &nb_i)?;
        self.set_arg_val(&k, 4, &zero_i)?;
        self.set_arg_buf(&k, 5, &r_s1)?;
        self.set_arg_buf(&k, 6, &r_s2)?;
        self.set_arg_buf(&k, 7, &r_j)?;
        self.run_1d(&k, na)?;

        // Pass 2: B -> A (cols)
        self.set_arg_buf(&k, 0, &buf_b)?;
        self.set_arg_buf(&k, 1, &buf_a)?;
        self.set_arg_val(&k, 2, &nb_i)?;
        self.set_arg_val(&k, 3, &na_i)?;
        self.set_arg_val(&k, 4, &zero_i)?;
        self.set_arg_buf(&k, 5, &c_s1)?;
        self.set_arg_buf(&k, 6, &c_s2)?;
        self.set_arg_buf(&k, 7, &c_i)?;
        self.run_1d(&k, nb)?;

        let mut rs1 = vec![0f32; na];
        let mut rs2 = vec![0f32; na];
        let mut rj = vec![0u32; na];
        let mut cs1 = vec![0f32; nb];
        let mut cs2 = vec![0f32; nb];
        let mut ci = vec![0u32; nb];
        self.read_buf(&r_s1, &mut rs1)?;
        self.read_buf(&r_s2, &mut rs2)?;
        self.read_buf(&r_j, &mut rj)?;
        self.read_buf(&c_s1, &mut cs1)?;
        self.read_buf(&c_s2, &mut cs2)?;
        self.read_buf(&c_i, &mut ci)?;

        let rows = (0..na).map(|i| (rs1[i], rs2[i], rj[i])).collect();
        let cols = (0..nb).map(|j| (cs1[j], cs2[j], ci[j])).collect();
        Ok((rows, cols))
    }

    /// Upload each view once and queue every pair before reading the three result arrays.
    pub fn match_pairs_batch_128(
        &self,
        descs: &[Vec<f32>],
        pairs: &[(usize, usize)],
    ) -> crate::error::Result<Vec<DescriptorMatches>> {
        let _guard = self.lock.lock().map_err(|_| "gpu lock poisoned")?;
        let counts = descs.iter().map(|d| descriptor_count(d)).collect::<crate::error::Result<Vec<_>>>()?;
        // Each pair occupies two consecutive ranges in the output buffers.
        let mut offsets: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(pairs.len());
        let mut total_out = 0usize;
        for &(i, j) in pairs {
            let (&na, &nb) = (
                counts.get(i).ok_or("invalid descriptor pair index")?,
                counts.get(j).ok_or("invalid descriptor pair index")?,
            );
            if na == 0 || nb == 0 {
                offsets.push((0, 0, 0, 0));
            } else {
                let roff = total_out;
                total_out = total_out
                    .checked_add(na + nb)
                    .filter(|&count| count <= i32::MAX as usize)
                    .ok_or("descriptor batch exceeds kernel offsets")?;
                let coff = roff + na;
                offsets.push((roff, na, coff, nb));
            }
        }
        if total_out == 0 {
            return Ok(vec![(vec![], vec![]); pairs.len()]);
        }

        let bytes = buffer_bytes::<f32>(total_out)?;
        buffer_bytes::<(f32, f32, u32)>(total_out)?;
        let bufs = descs
            .iter()
            .map(|d| (!d.is_empty()).then(|| self.alloc_copy(d, CL_MEM_READ_ONLY)).transpose())
            .collect::<crate::error::Result<Vec<_>>>()?;
        let b_s1 = self.alloc_empty(bytes, CL_MEM_WRITE_ONLY)?;
        let b_s2 = self.alloc_empty(bytes, CL_MEM_WRITE_ONLY)?;
        let b_j = self.alloc_empty(bytes, CL_MEM_WRITE_ONLY)?;
        let k = self.create_kernel("match_128_rows")?;
        self.set_arg_buf(&k, 5, &b_s1)?;
        self.set_arg_buf(&k, 6, &b_s2)?;
        self.set_arg_buf(&k, 7, &b_j)?;

        for (p_idx, &(i, j)) in pairs.iter().enumerate() {
            let (roff, na, coff, nb) = offsets[p_idx];
            if na == 0 || nb == 0 {
                continue;
            }
            let ba = bufs[i].as_ref().ok_or("missing first descriptor buffer")?;
            let bb = bufs[j].as_ref().ok_or("missing second descriptor buffer")?;
            let (na_i, nb_i) = (kernel_int(na)?, kernel_int(nb)?);
            let (roff_i, coff_i) = (kernel_int(roff)?, kernel_int(coff)?);

            self.set_arg_buf(&k, 0, ba)?;
            self.set_arg_buf(&k, 1, bb)?;
            self.set_arg_val(&k, 2, &na_i)?;
            self.set_arg_val(&k, 3, &nb_i)?;
            self.set_arg_val(&k, 4, &roff_i)?;
            self.run_1d(&k, na)?;

            self.set_arg_buf(&k, 0, bb)?;
            self.set_arg_buf(&k, 1, ba)?;
            self.set_arg_val(&k, 2, &nb_i)?;
            self.set_arg_val(&k, 3, &na_i)?;
            self.set_arg_val(&k, 4, &coff_i)?;
            self.run_1d(&k, nb)?;
        }

        let mut all_s1 = vec![0f32; total_out];
        let mut all_s2 = vec![0f32; total_out];
        let mut all_j = vec![0u32; total_out];
        self.read_buf(&b_s1, &mut all_s1)?;
        self.read_buf(&b_s2, &mut all_s2)?;
        self.read_buf(&b_j, &mut all_j)?;

        let mut out = Vec::with_capacity(pairs.len());
        for &(roff, na, coff, nb) in &offsets {
            if na == 0 || nb == 0 {
                out.push((vec![], vec![]));
            } else {
                let rows = (roff..roff + na).map(|u| (all_s1[u], all_s2[u], all_j[u])).collect();
                let cols = (coff..coff + nb).map(|u| (all_s1[u], all_s2[u], all_j[u])).collect();
                out.push((rows, cols));
            }
        }
        Ok(out)
    }

    /// GPU PatchMatch MVS Solver for one view (parallel init + red-black checkerboard propagation + planar-prior low-texture fill).
    #[allow(clippy::too_many_arguments)]
    pub fn solve_patchmatch_view(
        &self,
        texels_all: &[f32],
        ref_off: usize,
        rw: usize,
        rh: usize,
        rfocal: f32,
        rcx: f32,
        rcy: f32,
        src_params: &[f32], // n_src * 18 floats
        n_src: usize,
        d_min: f32,
        d_max: f32,
        init_steps: i32,
        iters: i32,
        dil: i32,
        seed: u32,
        init_planes: Option<&[[f32; 4]]>,
    ) -> crate::error::Result<PlaneCostMap> {
        if n_src > 8 || src_params.len() != n_src * 18 {
            return Err("expected up to eight sources of 18 parameters each".into());
        }
        let job = PmViewJob {
            ref_off,
            rw,
            rh,
            rfocal,
            rcx,
            rcy,
            src_params: src_params.to_vec(),
            n_src,
            d_min,
            d_max,
            init_steps,
            iters,
            dil,
            seed,
            init_planes,
        };
        self.solve_patchmatch_level(texels_all, &[job], true)?
            .pop()
            .ok_or_else(|| "missing PatchMatch result".into())
    }

    /// GPU 3D Gaussian Splatting: project Gaussians -> host tile-bin sort -> GPU render -> optional backward + Adam step.
    #[allow(clippy::too_many_arguments)]
    pub fn splat_render_and_optionally_step(
        &self,
        pos_xyz: &[f32],
        scales: &mut [f32],
        opacities: &mut [f32],
        colors: &mut [f32],
        m_col: &mut [f32],
        v_col: &mut [f32],
        m_opa: &mut [f32],
        v_opa: &mut [f32],
        m_scl: &mut [f32],
        v_scl: &mut [f32],
        r_w2c: &[f32; 9],
        t_w2c: &[f32; 3],
        fx: f32,
        fy: f32,
        cx: f32,
        cy: f32,
        w: usize,
        h: usize,
        target_rgb: Option<&[f32]>,
        step_idx: usize,
        lr: f32,
    ) -> crate::error::Result<Vec<[f32; 4]>> {
        let _guard = self.lock.lock().map_err(|_| "gpu lock poisoned")?;
        let n = scales.len();
        let pixel_channels = w
            .checked_mul(h)
            .and_then(|v| v.checked_mul(3))
            .filter(|&count| count > 0 && count <= i32::MAX as usize)
            .ok_or("invalid render dimensions")?;
        if n == 0
            || n > i32::MAX as usize / 3
            || pos_xyz.len() != 3 * n
            || colors.len() != 3 * n
            || opacities.len() != n
        {
            return Err("invalid Gaussian attribute lengths".into());
        }
        let t_pow = if let Some(target) = target_rgb {
            if target.len() != pixel_channels
                || m_col.len() != 3 * n
                || v_col.len() != 3 * n
                || [m_opa.len(), v_opa.len(), m_scl.len(), v_scl.len()] != [n; 4]
            {
                return Err("invalid target image or optimizer lengths".into());
            }
            kernel_int(step_idx)?.checked_add(1).ok_or("optimizer step overflow")?
        } else {
            0
        };
        // 3*n and 3*w*h fit signed kernel indices above. The host also
        // materializes four-channel results, including on 32-bit targets.
        let geom_bytes = buffer_bytes::<[f32; 4]>(n)?;
        let image_bytes = buffer_bytes::<[f32; 4]>(w * h)?;
        let b_pos = self.alloc_copy(pos_xyz, CL_MEM_READ_ONLY)?;
        let b_scl = self.alloc_copy(scales, CL_MEM_READ_WRITE)?;
        let b_opa = self.alloc_copy(opacities, CL_MEM_READ_WRITE)?;
        let b_col = self.alloc_copy(colors, CL_MEM_READ_WRITE)?;
        let b_pg = self.alloc_empty(geom_bytes, CL_MEM_READ_WRITE)?;
        let b_pc = self.alloc_empty(geom_bytes, CL_MEM_READ_WRITE)?;

        let (n_i, w_i, h_i) = (kernel_int(n)?, kernel_int(w)?, kernel_int(h)?);
        let k_proj = self.create_kernel("gs_project")?;
        self.set_arg_buf(&k_proj, 0, &b_pos)?;
        self.set_arg_buf(&k_proj, 1, &b_scl)?;
        self.set_arg_buf(&k_proj, 2, &b_opa)?;
        self.set_arg_buf(&k_proj, 3, &b_col)?;
        self.set_arg_val(&k_proj, 4, &n_i)?;
        for (j, &coefficient) in r_w2c.iter().enumerate() {
            self.set_arg_val(&k_proj, 5 + j as u32, &coefficient)?;
        }
        self.set_arg_val(&k_proj, 14, &t_w2c[0])?;
        self.set_arg_val(&k_proj, 15, &t_w2c[1])?;
        self.set_arg_val(&k_proj, 16, &t_w2c[2])?;
        self.set_arg_val(&k_proj, 17, &fx)?;
        self.set_arg_val(&k_proj, 18, &fy)?;
        self.set_arg_val(&k_proj, 19, &cx)?;
        self.set_arg_val(&k_proj, 20, &cy)?;
        self.set_arg_val(&k_proj, 21, &w_i)?;
        self.set_arg_val(&k_proj, 22, &h_i)?;
        self.set_arg_buf(&k_proj, 23, &b_pg)?;
        self.set_arg_buf(&k_proj, 24, &b_pc)?;
        self.run_1d(&k_proj, n)?;

        let mut pg = vec![[0f32; 4]; n];
        self.read_buf(&b_pg, &mut pg)?;

        // Fast 16x16 screen-tile binning + front-to-back depth sort
        let tiles_x = w.div_ceil(16);
        let tiles_y = h.div_ceil(16);
        let n_tiles = tiles_x * tiles_y;
        buffer_bytes::<Vec<(f32, u32)>>(n_tiles)?;
        let mut bins: Vec<Vec<(f32, u32)>> = vec![Vec::new(); n_tiles];
        for (i, g) in pg.iter().enumerate() {
            if g[2] <= 0.0 || g[3] <= 0.0 || !g.iter().all(|v| v.is_finite()) {
                continue;
            }
            let rad = (1.0 / g[3]).sqrt() * 2.5;
            let tx0 = (((g[0] - rad) / 16.0).floor() as isize).clamp(0, tiles_x as isize - 1) as usize;
            let tx1 = (((g[0] + rad) / 16.0).floor() as isize).clamp(0, tiles_x as isize - 1) as usize;
            let ty0 = (((g[1] - rad) / 16.0).floor() as isize).clamp(0, tiles_y as isize - 1) as usize;
            let ty1 = (((g[1] + rad) / 16.0).floor() as isize).clamp(0, tiles_y as isize - 1) as usize;
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    bins[ty * tiles_x + tx].push((g[2], i as u32));
                }
            }
        }
        let mut tile_offsets = Vec::with_capacity(n_tiles + 1);
        let mut sorted_ids: Vec<u32> = Vec::new();
        tile_offsets.push(0u32);
        for bin in &mut bins {
            bin.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            // Cap per-tile depth layers cleanly (640 prevents tile-edge seams)
            if bin.len() > 640 {
                bin.truncate(640);
            }
            let end = sorted_ids.len().checked_add(bin.len()).ok_or("tile index overflow")?;
            buffer_bytes::<u32>(end)?;
            tile_offsets.push(u32::try_from(end).map_err(|_| "tile index exceeds OpenCL uint")?);
            sorted_ids.extend(bin.iter().map(|&(_, id)| id));
        }

        let b_ids = self.alloc_copy(&sorted_ids, CL_MEM_READ_ONLY)?;
        let b_off = self.alloc_copy(&tile_offsets, CL_MEM_READ_ONLY)?;
        let b_img = self.alloc_empty(image_bytes, CL_MEM_READ_WRITE)?;

        let k_ren = self.create_kernel("gs_render_tiles")?;
        let tx_i = kernel_int(tiles_x)?;
        self.set_arg_buf(&k_ren, 0, &b_pg)?;
        self.set_arg_buf(&k_ren, 1, &b_pc)?;
        self.set_arg_buf(&k_ren, 2, &b_ids)?;
        self.set_arg_buf(&k_ren, 3, &b_off)?;
        self.set_arg_val(&k_ren, 4, &w_i)?;
        self.set_arg_val(&k_ren, 5, &h_i)?;
        self.set_arg_val(&k_ren, 6, &tx_i)?;
        self.set_arg_buf(&k_ren, 7, &b_img)?;
        self.run_2d(&k_ren, w, h)?;

        let mut img_out = vec![[0f32; 4]; w * h];
        self.read_buf(&b_img, &mut img_out)?;

        if let Some(tgt) = target_rgb {
            let b_tgt = self.alloc_copy(tgt, CL_MEM_READ_ONLY)?;
            let b_gcol = self.alloc_empty(n * 12, CL_MEM_READ_WRITE)?;
            let b_gopa = self.alloc_empty(n * 4, CL_MEM_READ_WRITE)?;
            let b_gscl = self.alloc_empty(n * 4, CL_MEM_READ_WRITE)?;

            let k_bw = self.create_kernel("gs_backward_gauss")?;
            self.set_arg_buf(&k_bw, 0, &b_pg)?;
            self.set_arg_buf(&k_bw, 1, &b_pc)?;
            self.set_arg_buf(&k_bw, 2, &b_img)?;
            self.set_arg_buf(&k_bw, 3, &b_tgt)?;
            self.set_arg_val(&k_bw, 4, &n_i)?;
            self.set_arg_val(&k_bw, 5, &w_i)?;
            self.set_arg_val(&k_bw, 6, &h_i)?;
            self.set_arg_buf(&k_bw, 7, &b_gcol)?;
            self.set_arg_buf(&k_bw, 8, &b_gopa)?;
            self.set_arg_buf(&k_bw, 9, &b_gscl)?;
            self.run_1d(&k_bw, n)?;

            let (beta1, beta2) = (0.9f32, 0.999f32);
            let bc1 = 1.0 - beta1.powi(t_pow);
            let bc2 = 1.0 - beta2.powi(t_pow);
            let k_adam = self.create_kernel("gs_adam_step")?;

            // Update colors (3*N)
            let b_mc = self.alloc_copy(m_col, CL_MEM_READ_WRITE)?;
            let b_vc = self.alloc_copy(v_col, CL_MEM_READ_WRITE)?;
            let n3_i = kernel_int(n * 3)?;
            self.set_arg_buf(&k_adam, 0, &b_col)?;
            self.set_arg_buf(&k_adam, 1, &b_gcol)?;
            self.set_arg_buf(&k_adam, 2, &b_mc)?;
            self.set_arg_buf(&k_adam, 3, &b_vc)?;
            self.set_arg_val(&k_adam, 4, &n3_i)?;
            self.set_arg_val(&k_adam, 5, &(lr * 1.4))?;
            self.set_arg_val(&k_adam, 6, &beta1)?;
            self.set_arg_val(&k_adam, 7, &beta2)?;
            self.set_arg_val(&k_adam, 8, &bc1)?;
            self.set_arg_val(&k_adam, 9, &bc2)?;
            self.set_arg_val(&k_adam, 10, &-6.0f32)?;
            self.set_arg_val(&k_adam, 11, &6.0f32)?;
            self.run_1d(&k_adam, n * 3)?;

            // Update opacities (N)
            let b_mo = self.alloc_copy(m_opa, CL_MEM_READ_WRITE)?;
            let b_vo = self.alloc_copy(v_opa, CL_MEM_READ_WRITE)?;
            self.set_arg_buf(&k_adam, 0, &b_opa)?;
            self.set_arg_buf(&k_adam, 1, &b_gopa)?;
            self.set_arg_buf(&k_adam, 2, &b_mo)?;
            self.set_arg_buf(&k_adam, 3, &b_vo)?;
            self.set_arg_val(&k_adam, 4, &n_i)?;
            self.set_arg_val(&k_adam, 5, &(lr * 0.8))?;
            self.set_arg_val(&k_adam, 10, &-4.5f32)?;
            self.set_arg_val(&k_adam, 11, &4.5f32)?;
            self.run_1d(&k_adam, n)?;

            // Update scales (N)
            let b_ms = self.alloc_copy(m_scl, CL_MEM_READ_WRITE)?;
            let b_vs = self.alloc_copy(v_scl, CL_MEM_READ_WRITE)?;
            self.set_arg_buf(&k_adam, 0, &b_scl)?;
            self.set_arg_buf(&k_adam, 1, &b_gscl)?;
            self.set_arg_buf(&k_adam, 2, &b_ms)?;
            self.set_arg_buf(&k_adam, 3, &b_vs)?;
            self.set_arg_val(&k_adam, 4, &n_i)?;
            self.set_arg_val(&k_adam, 5, &(lr * 0.25))?;
            self.set_arg_val(&k_adam, 10, &-8.0f32)?;
            self.set_arg_val(&k_adam, 11, &1.5f32)?;
            self.run_1d(&k_adam, n)?;

            self.finish()?;

            self.read_buf(&b_col, colors)?;
            self.read_buf(&b_opa, opacities)?;
            self.read_buf(&b_scl, scales)?;
            self.read_buf(&b_mc, m_col)?;
            self.read_buf(&b_vc, v_col)?;
            self.read_buf(&b_mo, m_opa)?;
            self.read_buf(&b_vo, v_opa)?;
            self.read_buf(&b_ms, m_scl)?;
            self.read_buf(&b_vs, v_scl)?;
        }
        Ok(img_out)
    }
}
