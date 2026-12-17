//! Pack pyramid levels and source transforms for batched GPU PatchMatch.

use super::{Plane, Source, View, MAX_COST};

pub(super) fn solve_levels_gpu(
    gpu: &crate::gpu::GpuContext,
    views: &[View<'_>],
    sources: &[Vec<Source>],
    ranges: &[Option<([f32; 2], f32)>],
    last_level: usize,
) -> crate::error::Result<Vec<Vec<Plane>>> {
    let mut prev_maps: Option<Vec<Vec<Plane>>> = None;
    for level in 0..=last_level {
        let mut offsets = Vec::with_capacity(views.len());
        let mut total_px = 0usize;
        for v in views {
            offsets.push(total_px);
            total_px += v.levels[level].tex.len();
        }
        let mut texels_all = Vec::with_capacity(total_px * 6);
        for v in views {
            let lv = &v.levels[level];
            for (t, &val) in lv.tex.iter().zip(&lv.valid) {
                texels_all.push(t.y);
                texels_all.push(t.c1);
                texels_all.push(t.c2);
                texels_all.push(t.gx);
                texels_all.push(t.gy);
                texels_all.push(if val != 0 { 1.0 } else { 0.0 });
            }
        }

        let init_storage: Vec<Option<Vec<[f32; 4]>>> = (0..views.len())
            .map(|i| {
                let pm = prev_maps.as_ref()?;
                let cur = &views[i].levels[level];
                let prev_lv = &views[i].levels[level - 1];
                let prev_p = &pm[i];
                let mut seeded = vec![[0.0f32, 0.0, 0.0, 1.0]; cur.width * cur.height];
                for y in 0..cur.height {
                    let py = ((y as f32 + 0.5) * prev_lv.height as f32 / cur.height as f32 - 0.5)
                        .clamp(0.0, (prev_lv.height - 1) as f32) as usize;
                    for x in 0..cur.width {
                        let px = ((x as f32 + 0.5) * prev_lv.width as f32 / cur.width as f32 - 0.5)
                            .clamp(0.0, (prev_lv.width - 1) as f32) as usize;
                        let p = prev_p[py * prev_lv.width + px];
                        if p.inverse_depth > 0.0 && p.cost < 1.5 {
                            seeded[y * cur.width + x] =
                                [p.inverse_depth, p.normal[0], p.normal[1], p.normal[2]];
                        }
                    }
                }
                Some(seeded)
            })
            .collect();

        let dil = if level > 0 && views[0].levels[level].width.max(views[0].levels[level].height) >= 220 {
            2
        } else {
            1
        };
        let init_steps = [12, 4, 3][level];
        let iters = [4, 3, 3][level];

        let mut jobs = Vec::with_capacity(views.len());
        for i in 0..views.len() {
            let lv = &views[i].levels[level];
            let (d_min, d_max) = ranges[i].map(|(r, _)| (r[0], r[1])).unwrap_or((0.0, 0.0));
            let mut src_params = Vec::with_capacity(sources[i].len().min(8) * 18);
            let n_src = sources[i].len().min(8);
            for s in sources[i].iter().take(n_src) {
                let slv = &views[s.index].levels[level];
                src_params.extend_from_slice(&s.rotation);
                src_params.extend_from_slice(&s.translation);
                src_params.push(slv.focal);
                src_params.push(slv.cx);
                src_params.push(slv.cy);
                src_params.push(slv.width as f32);
                src_params.push(slv.height as f32);
                // The kernel interface stores offsets alongside camera coefficients.
                // An inexact cast would silently shift the source image.
                let offset = offsets[s.index];
                if offset as f32 as usize != offset {
                    return Err("GPU source offset loses integer precision".into());
                }
                src_params.push(offset as f32);
            }
            jobs.push(crate::gpu::PmViewJob {
                ref_off: offsets[i],
                rw: lv.width,
                rh: lv.height,
                rfocal: lv.focal,
                rcx: lv.cx,
                rcy: lv.cy,
                src_params,
                n_src,
                d_min,
                d_max,
                init_steps,
                iters,
                dil,
                seed: ((i * 17 + level * 131 + 1) as u32),
                init_planes: init_storage[i].as_deref(),
            });
        }

        let solved = gpu.solve_patchmatch_level(&texels_all, &jobs, level == last_level)?;
        let maps: Vec<Vec<Plane>> = solved
            .into_iter()
            .map(|(ps, cs)| {
                ps.into_iter()
                    .zip(cs)
                    .map(|(p, c)| {
                        if p[0] > 0.0 && c < MAX_COST {
                            Plane { inverse_depth: p[0], normal: [p[1], p[2], p[3]], cost: c }
                        } else {
                            Plane::INVALID
                        }
                    })
                    .collect()
            })
            .collect();
        prev_maps = Some(maps);
    }
    Ok(prev_maps.unwrap_or_default())
}
