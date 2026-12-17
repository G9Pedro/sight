
// 1. High-throughput shared-memory tiled 128-D descriptor matcher (Row-major & Col-major top-2)
// Collaboratively caches 16 target descriptors (8 KB) in __local SRAM per tile (128x less VRAM traffic!).
#define MATCH_TB 16
__kernel void match_128_rows(
    __global const float4* A,
    __global const float4* B,
    const int na,
    const int nb,
    const int out_off,
    __global float* out_s1,
    __global float* out_s2,
    __global uint* out_j
) {
    __local float4 tb[MATCH_TB * 32];
    int lid = (int)get_local_id(0);
    int lsz = (int)get_local_size(0);
    int i = (int)get_global_id(0);
    int valid = (i < na);

    float4 a[32];
    if (valid) {
        int base_a = i * 32;
        for (int k = 0; k < 32; ++k) a[k] = A[base_a + k];
    }

    float s1 = -2.0f;
    float s2 = -2.0f;
    uint best_j = 0;

    for (int jb = 0; jb < nb; jb += MATCH_TB) {
        int tile_n = min(MATCH_TB, nb - jb);
        int total_f4 = tile_n * 32;
        for (int idx = lid; idx < total_f4; idx += lsz) {
            int jj = jb + (idx >> 5);
            int kk = idx & 31;
            tb[idx] = B[jj * 32 + kk];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (valid) {
            for (int tj = 0; tj < tile_n; ++tj) {
                int tbase = tj * 32;
                float4 acc0 = (float4)(0.0f);
                float4 acc1 = (float4)(0.0f);
                for (int k = 0; k < 32; k += 2) {
                    acc0 = fma(a[k],     tb[tbase + k],     acc0);
                    acc1 = fma(a[k + 1], tb[tbase + k + 1], acc1);
                }
                float4 sum = acc0 + acc1;
                float d = sum.x + sum.y + sum.z + sum.w;
                if (d > s1) {
                    s2 = s1;
                    s1 = d;
                    best_j = (uint)(jb + tj);
                } else if (d > s2) {
                    s2 = d;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (valid) {
        int o = out_off + i;
        out_s1[o] = s1;
        out_s2[o] = s2;
        out_j[o] = best_j;
    }
}

// 2. GPU Dense MVS Multi-View Slanted-Plane Photometric Cost & Checkerboard PatchMatch
// Packed texel per pixel: float4(y, c1, c2, gx), float2(gy, valid) -> stored as 6 floats/texel
// Camera params per source: 18 floats:
//   [0..8]: R_rel (3x3 row-major), [9..11]: t_rel (3), [12]: focal, [13]: cx, [14]: cy, [15]: width, [16]: height, [17]: texel offset
static inline float eval_photo_cost_src(
    __global const float* texels,
    const int ref_off, const int rw, const int rh,
    const float rfocal, const float rcx, const float rcy,
    const int src_off, const int sw, const int sh,
    const float sfocal, const float scx, const float scy,
    const float r0, const float r1, const float r2,
    const float r3, const float r4, const float r5,
    const float r6, const float r7, const float r8,
    const float tx, const float ty, const float tz,
    const int px, const int py,
    const float inv_d, const float nx, const float ny, const float nz,
    const int dil
) {
    float rx = ((float)px - rcx) / rfocal;
    float ry = ((float)py - rcy) / rfocal;
    float denom = nx * rx + ny * ry + nz;
    if (denom < 0.15f) return 2.0f;
    float qx = r0 * rx + r1 * ry + r2 + tx * inv_d;
    float qy = r3 * rx + r4 * ry + r5 + ty * inv_d;
    float qz = r6 * rx + r7 * ry + r8 + tz * inv_d;
    if (qz <= 1e-5f) return 2.0f;

    float inv_sz = 1.0f / qz;
    float sc0 = sfocal * inv_sz;
    float u0 = scx + sc0 * qx;
    float v0 = scy + sc0 * qy;

    // Exact slanted-plane local homography Jacobian matching sight::dense::photo_cost
    float plane_scale = inv_d / denom;
    float scx_p = nx * plane_scale;
    float scy_p = ny * plane_scale;
    float dx0 = r0 + tx * scx_p, dx1 = r3 + ty * scx_p, dx2 = r6 + tz * scx_p;
    float dy0 = r1 + tx * scy_p, dy1 = r4 + ty * scy_p, dy2 = r7 + tz * scy_p;
    float jf = (sc0 * inv_sz) / rfocal;
    float j00 = jf * (dx0 * qz - qx * dx2);
    float j10 = jf * (dx1 * qz - qy * dx2);
    float j01 = jf * (dy0 * qz - qx * dy2);
    float j11 = jf * (dy1 * qz - qy * dy2);
    float det = fabs(j00 * j11 - j01 * j10);
    if (det < 0.06f || det > 16.0f) return 2.0f;

    int rad = 2 * dil;
    float du_max = (float)rad * (fabs(j00) + fabs(j01));
    float dv_max = (float)rad * (fabs(j10) + fabs(j11));
    if (sw < 2 || sh < 2 || u0 - du_max < 1.0f || v0 - dv_max < 1.0f || u0 + du_max >= (float)(sw - 2) || v0 + dv_max >= (float)(sh - 2)) {
        return 2.0f;
    }

    int c_idx = (ref_off + py * rw + px) * 6;
    float ry0 = texels[c_idx];
    float rc1_0 = texels[c_idx + 1];
    float rc2_0 = texels[c_idx + 2];

    float w_sum = 0.0f;
    float ay = 0.0f, ac1 = 0.0f, ac2 = 0.0f, aa = 0.0f;
    float by = 0.0f, bc1 = 0.0f, bc2 = 0.0f, bb = 0.0f, ab = 0.0f;
    float gaa = 0.0f, gbb = 0.0f, gab = 0.0f;
    float census = 0.0f;

    // Sample center in source for Census
    // A floating footprint may round at an edge. Saturate conversion and bound
    // the integer addresses of both 2x2 reads independently of the fractions.
    int su0 = convert_int_sat_rtn(u0), sv0 = convert_int_sat_rtn(v0);
    float fu0 = u0 - (float)su0, fv0 = v0 - (float)sv0;
    int s00 = (src_off + clamp(sv0, 0, sh - 2) * sw + clamp(su0, 0, sw - 2)) * 6;
    float sy0_val =
        (texels[s00] * (1.0f - fu0) + texels[s00 + 6] * fu0) * (1.0f - fv0) +
        (texels[s00 + sw * 6] * (1.0f - fu0) + texels[s00 + (sw + 1) * 6] * fu0) * fv0;

    for (int dy = -2; dy <= 2; ++dy) {
        int ryy = py + dy * dil;
        if (ryy < 0 || ryy >= rh) continue;
        for (int dx = -2; dx <= 2; ++dx) {
            if (abs(dx) == 2 && abs(dy) == 2) continue; // 21-tap octagonal patch
            int rxx = px + dx * dil;
            if (rxx < 0 || rxx >= rw) continue;
            int ri = (ref_off + ryy * rw + rxx) * 6;
            if (texels[ri + 5] < 0.5f) continue;

            float ryv = texels[ri], rc1 = texels[ri + 1], rc2 = texels[ri + 2];
            float rgx = texels[ri + 3], rgy = texels[ri + 4];
            float dcol = fabs(ryv - ry0) + fabs(rc1 - rc1_0) + fabs(rc2 - rc2_0);
            float w = 1.0f / (1.0f + 6.5f * dcol + 0.12f * (float)(dx * dx + dy * dy));

            float fx_off = (float)(dx * dil);
            float fy_off = (float)(dy * dil);
            float u = u0 + j00 * fx_off + j01 * fy_off;
            float v = v0 + j10 * fx_off + j11 * fy_off;
            int iu = convert_int_sat_rtn(u), iv = convert_int_sat_rtn(v);
            float fu = u - (float)iu, fv = v - (float)iv;
            int b00 = (src_off + clamp(iv, 0, sh - 2) * sw + clamp(iu, 0, sw - 2)) * 6;
            int b10 = b00 + 6;
            int b01 = b00 + sw * 6;
            int b11 = b01 + 6;
            float w00 = (1.0f - fu) * (1.0f - fv);
            float w10 = fu * (1.0f - fv);
            float w01 = (1.0f - fu) * fv;
            float w11 = fu * fv;
            if (texels[b00 + 5] + texels[b10 + 5] + texels[b01 + 5] + texels[b11 + 5] < 3.5f) continue;

            float syv = w00 * texels[b00] + w10 * texels[b10] + w01 * texels[b01] + w11 * texels[b11];
            float sc1 = w00 * texels[b00 + 1] + w10 * texels[b10 + 1] + w01 * texels[b01 + 1] + w11 * texels[b11 + 1];
            float sc2 = w00 * texels[b00 + 2] + w10 * texels[b10 + 2] + w01 * texels[b01 + 2] + w11 * texels[b11 + 2];
            float sgx_raw = w00 * texels[b00 + 3] + w10 * texels[b10 + 3] + w01 * texels[b01 + 3] + w11 * texels[b11 + 3];
            float sgy_raw = w00 * texels[b00 + 4] + w10 * texels[b10 + 4] + w01 * texels[b01 + 4] + w11 * texels[b11 + 4];
            float sgx = j00 * sgx_raw + j10 * sgy_raw;
            float sgy = j01 * sgx_raw + j11 * sgy_raw;

            w_sum += w;
            ay += w * ryv; ac1 += w * rc1; ac2 += w * rc2;
            aa += w * (ryv * ryv + rc1 * rc1 + rc2 * rc2);
            by += w * syv; bc1 += w * sc1; bc2 += w * sc2;
            bb += w * (syv * syv + sc1 * sc1 + sc2 * sc2);
            ab += w * (ryv * syv + rc1 * sc1 + rc2 * sc2);
            gaa += w * (rgx * rgx + rgy * rgy);
            gbb += w * (sgx * sgx + sgy * sgy);
            gab += w * (rgx * sgx + rgy * sgy);

            float sr = clamp((ryv - ry0) * 11.55f, -1.0f, 1.0f);
            float ss = clamp((syv - sy0_val) * 11.55f, -1.0f, 1.0f);
            float dc = sr - ss;
            census += w * dc * dc;
        }
    }

    if (w_sum < 1.5f) return 2.0f;
    float inv_w = 1.0f / w_sum;
    float va = aa - (ay * ay + ac1 * ac1 + ac2 * ac2) * inv_w;
    float vb = bb - (by * by + bc1 * bc1 + bc2 * bc2) * inv_w;
    if (va < 0.00018f * w_sum || vb < 0.00018f * w_sum) return 2.0f;
    float zncc = clamp((ab - (ay * by + ac1 * bc1 + ac2 * bc2) * inv_w) / sqrt(va * vb), -1.0f, 1.0f);
    float zncc_cost = 1.0f - zncc;
    float gden = sqrt(gaa * gbb);
    float graw = (gden > 1e-7f) ? (1.0f - clamp(gab / gden, -1.0f, 1.0f)) : zncc_cost;
    float gconf = gden / (gden + 0.0003f * w_sum);
    float grad_cost = gconf * graw + (1.0f - gconf) * zncc_cost;
    float census_cost = clamp(0.5f * census * inv_w, 0.0f, 2.0f);
    return 0.66f * zncc_cost + 0.22f * grad_cost + 0.12f * census_cost;
}

static inline float score_multi_view(
    __global const float* texels,
    __global const float* src_params,
    const int n_src,
    const int ref_off, const int rw, const int rh,
    const float rfocal, const float rcx, const float rcy,
    const int px, const int py,
    const float inv_d, const float nx, const float ny, const float nz,
    const int dil
) {
    // Specular-robust multi-view trimmed top-K cost (takes best half of views, rejecting glare/occlusions!)
    float best[8];
    int cnt = 0;
    int lim = n_src < 8 ? n_src : 8;
    for (int s = 0; s < lim; ++s) {
        int o = s * 18;
        int sw = (int)src_params[o + 15];
        int sh = (int)src_params[o + 16];
        int soff = (int)src_params[o + 17];
        float c = eval_photo_cost_src(
            texels, ref_off, rw, rh, rfocal, rcx, rcy,
            soff, sw, sh, src_params[o + 12], src_params[o + 13], src_params[o + 14],
            src_params[o + 0], src_params[o + 1], src_params[o + 2],
            src_params[o + 3], src_params[o + 4], src_params[o + 5],
            src_params[o + 6], src_params[o + 7], src_params[o + 8],
            src_params[o + 9], src_params[o + 10], src_params[o + 11],
            px, py, inv_d, nx, ny, nz, dil
        );
        if (c < 1.99f) {
            best[cnt++] = c;
        }
    }
    if (cnt == 0) return 2.0f;
    // Partial insertion sort to pick the best K specular-free views
    for (int i = 1; i < cnt; ++i) {
        float key = best[i];
        int j = i - 1;
        while (j >= 0 && best[j] > key) { best[j + 1] = best[j]; j--; }
        best[j + 1] = key;
    }
    int keep = (cnt >= 4) ? 3 : ((cnt >= 2) ? 2 : 1);
    float sum = 0.0f;
    for (int i = 0; i < keep; ++i) sum += best[i];
    float avg = sum / (float)keep;
    return (cnt == 1 && lim >= 2) ? (avg + 0.14f) : avg;
}

static inline uint wang_hash(uint s) {
    s = (s ^ 61u) ^ (s >> 16u);
    s *= 9u;
    s = s ^ (s >> 4u);
    s *= 0x27d4eb2du;
    s = s ^ (s >> 15u);
    return s;
}

static inline float rand01(uint* state) {
    *state = wang_hash(*state);
    return (float)(*state & 0x00FFFFFFu) / 16777216.0f;
}

static inline float transfer_inv_depth(
    const float inv_d_nb, const float nx, const float ny, const float nz,
    const float r0x, const float r0y, const float r1x, const float r1y
) {
    float num = nx * r1x + ny * r1y + nz;
    float den = nx * r0x + ny * r0y + nz;
    if (fabs(den) < 1e-4f || num * den <= 0.0f) return inv_d_nb;
    return inv_d_nb * (num / den);
}

// 2a. GPU PatchMatch Depth Initialization Sweep (evaluates K depth strata per pixel in parallel!)
__kernel void pm_init(
    __global const float* texels,
    __global const float* src_params,
    const int n_src,
    const int ref_off, const int rw, const int rh,
    const float rfocal, const float rcx, const float rcy,
    const float d_min, const float d_max,
    const int steps, const int dil, const uint seed,
    __global float4* planes, // (inv_d, nx, ny, nz)
    __global float* costs
) {
    int px = get_global_id(0);
    int py = get_global_id(1);
    if (px >= rw || py >= rh) return;
    int idx = py * rw + px;
    if (texels[(ref_off + idx) * 6 + 5] < 0.5f) {
        planes[idx] = (float4)(0.0f, 0.0f, 0.0f, 1.0f);
        costs[idx] = 2.0f;
        return;
    }
    uint rng = seed ^ ((uint)idx * 747796405u + 2891336453u);
    float best_c = costs[idx];
    float4 best_p = planes[idx];

    // If pre-seeded from coarse level, re-evaluate it first
    if (best_p.x >= d_min && best_p.x <= d_max) {
        best_c = score_multi_view(texels, src_params, n_src, ref_off, rw, rh, rfocal, rcx, rcy, px, py, best_p.x, best_p.y, best_p.z, best_p.w, dil);
    } else {
        best_c = 2.0f;
        best_p = (float4)(0.0f, 0.0f, 0.0f, 1.0f);
    }

    if (best_c > 0.28f) {
        for (int s = 0; s < steps; ++s) {
            float t = ((float)s + rand01(&rng)) / (float)steps;
            float inv_d = d_min + (d_max - d_min) * t;
            float nx = (rand01(&rng) - 0.5f) * 0.7f;
            float ny = (rand01(&rng) - 0.5f) * 0.7f;
            float nz = 1.0f;
            float nl = rsqrt(nx * nx + ny * ny + nz * nz);
            nx *= nl; ny *= nl; nz *= nl;
            float c = score_multi_view(texels, src_params, n_src, ref_off, rw, rh, rfocal, rcx, rcy, px, py, inv_d, nx, ny, nz, dil);
            if (c < best_c) {
                best_c = c;
                best_p = (float4)(inv_d, nx, ny, nz);
            }
        }
    }
    planes[idx] = best_p;
    costs[idx] = best_c;
}

// 2b. GPU Red-Black Checkerboard PatchMatch Propagation + Perturbation Step (ACMH-style 8-star!)
__kernel void pm_checkerboard(
    __global const float* texels,
    __global const float* src_params,
    const int n_src,
    const int ref_off, const int rw, const int rh,
    const float rfocal, const float rcx, const float rcy,
    const float d_min, const float d_max,
    const int parity, const int iter, const int dil, const uint seed,
    __global float4* planes,
    __global float* costs
) {
    int px = get_global_id(0);
    int py = get_global_id(1);
    if (px >= rw || py >= rh) return;
    if (((px + py) & 1) != parity) return;
    int idx = py * rw + px;
    if (texels[(ref_off + idx) * 6 + 5] < 0.5f) return;

    float4 best_p = planes[idx];
    float best_c = costs[idx];
    float rx = ((float)px - rcx) / rfocal;
    float ry = ((float)py - rcy) / rfocal;

    // 8-direction ACMH star propagation: 4 near (1 px) + 4 far (5 px)
    int offs[16] = { -1,0, 1,0, 0,-1, 0,1, -5,0, 5,0, 0,-5, 0,5 };
    for (int k = 0; k < 8; ++k) {
        int nx_i = px + offs[k * 2];
        int ny_i = py + offs[k * 2 + 1];
        if (nx_i < 0 || ny_i < 0 || nx_i >= rw || ny_i >= rh) continue;
        int nidx = ny_i * rw + nx_i;
        float4 np = planes[nidx];
        if (np.x <= 0.0f || costs[nidx] >= 1.8f) continue;
        float nrx = ((float)nx_i - rcx) / rfocal;
        float nry = ((float)ny_i - rcy) / rfocal;
        float cand_d = transfer_inv_depth(np.x, np.y, np.z, np.w, nrx, nry, rx, ry);
        if (cand_d < d_min || cand_d > d_max) continue;
        float c = score_multi_view(texels, src_params, n_src, ref_off, rw, rh, rfocal, rcx, rcy, px, py, cand_d, np.y, np.z, np.w, dil);
        if (c < best_c) {
            best_c = c;
            best_p = (float4)(cand_d, np.y, np.z, np.w);
        }
    }

    // Random multi-scale depth + normal refinement
    if (best_p.x > 0.0f) {
        uint rng = seed ^ ((uint)idx * 31u + (uint)iter * 997u + (uint)parity * 131u);
        float span = (d_max - d_min) * (iter == 0 ? 0.12f : (iter == 1 ? 0.04f : 0.015f));
        float nspan = (iter == 0 ? 0.30f : (iter == 1 ? 0.14f : 0.06f));
        for (int r = 0; r < 2; ++r) {
            float cd = clamp(best_p.x + (rand01(&rng) - 0.5f) * 2.0f * span, d_min, d_max);
            float cnx = best_p.y + (rand01(&rng) - 0.5f) * 2.0f * nspan;
            float cny = best_p.z + (rand01(&rng) - 0.5f) * 2.0f * nspan;
            float cnz = fmax(best_p.w + (rand01(&rng) - 0.5f) * nspan, 0.15f);
            float nl = rsqrt(cnx * cnx + cny * cny + cnz * cnz);
            cnx *= nl; cny *= nl; cnz *= nl;
            float c = score_multi_view(texels, src_params, n_src, ref_off, rw, rh, rfocal, rcx, rcy, px, py, cd, cnx, cny, cnz, dil);
            if (c < best_c) {
                best_c = c;
                best_p = (float4)(cd, cnx, cny, cnz);
            }
        }
    }
    planes[idx] = best_p;
    costs[idx] = best_c;
}

// 2c. GPU Planar-Prior Low-Texture Wall Completion Pass
// Propagates confident surrounding plane hypotheses across low-texture interior pixels
// when opposing neighbors agree on plane normal & depth (eliminates blank-wall holes!).
__kernel void pm_planar_prior_fill(
    __global const float* texels,
    const int ref_off, const int rw, const int rh,
    const float rfocal, const float rcx, const float rcy,
    const float d_min, const float d_max,
    const int radius,
    __global const float4* in_planes,
    __global const float* in_costs,
    __global float4* out_planes,
    __global float* out_costs
) {
    int px = get_global_id(0);
    int py = get_global_id(1);
    if (px >= rw || py >= rh) return;
    int idx = py * rw + px;
    out_planes[idx] = in_planes[idx];
    out_costs[idx] = in_costs[idx];
    if (texels[(ref_off + idx) * 6 + 5] < 0.5f) return;
    if (in_planes[idx].x > 0.0f && in_costs[idx] < 0.42f) return;

    float rx = ((float)px - rcx) / rfocal;
    float ry = ((float)py - rcy) / rfocal;

    // Gather confident plane hypotheses along 8 radial rays up to `radius`
    int dirs[16] = { -1,0, 1,0, 0,-1, 0,1, -1,-1, 1,1, -1,1, 1,-1 };
    float cand_d[8];
    float3 cand_n[8];
    float cand_w[8];
    int found = 0;

    for (int d = 0; d < 8; ++d) {
        int dx = dirs[d * 2], dy = dirs[d * 2 + 1];
        for (int step = 2; step <= radius; step += 2) {
            int nx_i = px + dx * step;
            int ny_i = py + dy * step;
            if (nx_i < 0 || ny_i < 0 || nx_i >= rw || ny_i >= rh) break;
            int nidx = ny_i * rw + nx_i;
            float nc = in_costs[nidx];
            float4 np = in_planes[nidx];
            if (np.x > 0.0f && nc < 0.34f) {
                float nrx = ((float)nx_i - rcx) / rfocal;
                float nry = ((float)ny_i - rcy) / rfocal;
                float td = transfer_inv_depth(np.x, np.y, np.z, np.w, nrx, nry, rx, ry);
                if (td >= d_min && td <= d_max) {
                    cand_d[found] = td;
                    cand_n[found] = (float3)(np.y, np.z, np.w);
                    cand_w[found] = 1.0f / ((float)step * (0.1f + nc));
                    found++;
                }
                break;
            }
        }
    }
    if (found < 4) return;

    // Find largest consensus cluster of coplanar hypotheses (normal cos > 0.96, relative depth < 3%)
    int best_cluster = 0;
    float best_d = 0.0f;
    float3 best_n = (float3)(0.0f, 0.0f, 1.0f);
    for (int i = 0; i < found; ++i) {
        int agree = 0;
        float wsum = 0.0f, dsum = 0.0f;
        float3 nsum = (float3)(0.0f);
        for (int j = 0; j < found; ++j) {
            float ncos = dot(cand_n[i], cand_n[j]);
            float drel = fabs(cand_d[i] - cand_d[j]) / fmax(cand_d[i], 1e-5f);
            if (ncos > 0.96f && drel < 0.035f) {
                agree++;
                wsum += cand_w[j];
                dsum += cand_w[j] * cand_d[j];
                nsum += cand_w[j] * cand_n[j];
            }
        }
        if (agree > best_cluster) {
            best_cluster = agree;
            best_d = dsum / fmax(wsum, 1e-6f);
            best_n = normalize(nsum);
        }
    }
    if (best_cluster >= 4) {
        out_planes[idx] = (float4)(best_d, best_n.x, best_n.y, best_n.z);
        out_costs[idx] = 0.36f;
    }
}

// 3. GPU 3D Gaussian Splatting Differentiable Forward Render & Backward Gradient Kernels
// Projects each 3D Gaussian into camera screen space -> (sx, sy, depth, radius_px, alpha, r, g, b)
__kernel void gs_project(
    __global const float* pos_xyz,     // N * 3
    __global const float* scales,      // N * 1 (isotropic / max radius in world units)
    __global const float* opacities,   // N * 1 (logit)
    __global const float* colors,      // N * 3 (logit)
    const int n,
    const float r0, const float r1, const float r2,
    const float r3, const float r4, const float r5,
    const float r6, const float r7, const float r8,
    const float tx, const float ty, const float tz,
    const float fx, const float fy, const float cx, const float cy,
    const int w, const int h,
    __global float4* proj_geom,        // (sx, sy, depth, inv_rad2)
    __global float4* proj_col          // (r, g, b, alpha)
) {
    int i = get_global_id(0);
    if (i >= n) return;
    float X = pos_xyz[i * 3 + 0];
    float Y = pos_xyz[i * 3 + 1];
    float Z = pos_xyz[i * 3 + 2];
    float cz = r6 * X + r7 * Y + r8 * Z + tz;
    if (cz <= 0.05f) {
        proj_geom[i] = (float4)(-1e6f, -1e6f, -1.0f, 0.0f);
        proj_col[i] = (float4)(0.0f);
        return;
    }
    float cx_v = r0 * X + r1 * Y + r2 * Z + tx;
    float cy_v = r3 * X + r4 * Y + r5 * Z + ty;
    float inv_z = 1.0f / cz;
    float sx = cx + fx * cx_v * inv_z;
    float sy = cy + fy * cy_v * inv_z;
    float rad_px = clamp(exp(scales[i]) * fx * inv_z, 0.9f, 5.5f);
    if (sx + rad_px * 3.0f < 0.0f || sy + rad_px * 3.0f < 0.0f || sx - rad_px * 3.0f >= (float)w || sy - rad_px * 3.0f >= (float)h) {
        proj_geom[i] = (float4)(-1e6f, -1e6f, -1.0f, 0.0f);
        proj_col[i] = (float4)(0.0f);
        return;
    }
    float alpha = 1.0f / (1.0f + exp(-opacities[i]));
    float cr = 1.0f / (1.0f + exp(-colors[i * 3 + 0]));
    float cg = 1.0f / (1.0f + exp(-colors[i * 3 + 1]));
    float cb = 1.0f / (1.0f + exp(-colors[i * 3 + 2]));
    proj_geom[i] = (float4)(sx, sy, cz, 1.0f / (rad_px * rad_px));
    proj_col[i] = (float4)(cr, cg, cb, alpha);
}

// Forward alpha-compositing per pixel from tile-binned depth-sorted Gaussian index list
__kernel void gs_render_tiles(
    __global const float4* proj_geom,
    __global const float4* proj_col,
    __global const uint* sorted_ids,
    __global const uint* tile_offsets, // (n_tiles + 1)
    const int w, const int h, const int tiles_x,
    __global float4* out_img           // (r, g, b, final_T)
) {
    int px = get_global_id(0);
    int py = get_global_id(1);
    if (px >= w || py >= h) return;
    int tx_i = px / 16;
    int ty_i = py / 16;
    int tid = ty_i * tiles_x + tx_i;
    uint start = tile_offsets[tid];
    uint end = tile_offsets[tid + 1];

    float3 C = (float3)(0.0f);
    float T = 1.0f;
    float fx = (float)px + 0.5f;
    float fy = (float)py + 0.5f;

    for (uint k = start; k < end; ++k) {
        uint gid = sorted_ids[k];
        float4 g = proj_geom[gid];
        float dx = fx - g.x;
        float dy = fy - g.y;
        float power = -0.5f * (dx * dx + dy * dy) * g.w;
        if (power < -4.5f) continue;
        float4 col = proj_col[gid];
        float a = fmin(0.99f, col.w * exp(power));
        if (a < 0.004f) continue;
        float wgt = T * a;
        C += wgt * col.xyz;
        T *= (1.0f - a);
        if (T < 0.002f) break;
    }
    // Dark sky background composite
    C += T * (float3)(0.04f, 0.06f, 0.10f);
    out_img[py * w + px] = (float4)(C.x, C.y, C.z, T);
}

// Per-Gaussian backward gradient accumulation (zero-atomic! Each thread owns one Gaussian i)
__kernel void gs_backward_gauss(
    __global const float4* proj_geom,
    __global const float4* proj_col,
    __global const float4* rendered,
    __global const float* target_rgb,  // w * h * 3 in [0, 1]
    const int n, const int w, const int h,
    __global float* grad_col,          // N * 3
    __global float* grad_opa,          // N * 1
    __global float* grad_scale         // N * 1
) {
    int i = get_global_id(0);
    if (i >= n) return;
    float4 g = proj_geom[i];
    if (g.z <= 0.0f || g.w <= 0.0f) {
        grad_col[i * 3 + 0] = 0.0f;
        grad_col[i * 3 + 1] = 0.0f;
        grad_col[i * 3 + 2] = 0.0f;
        grad_opa[i] = 0.0f;
        grad_scale[i] = 0.0f;
        return;
    }
    float4 col = proj_col[i];
    float rad = rsqrt(g.w);
    int r_pix = clamp(convert_int_sat_rtp(rad * 2.5f), 0, 28);
    int x0 = max(0, sub_sat(convert_int_sat_rtn(g.x), r_pix));
    int x1 = min(w - 1, add_sat(convert_int_sat_rtp(g.x), r_pix));
    int y0 = max(0, sub_sat(convert_int_sat_rtn(g.y), r_pix));
    int y1 = min(h - 1, add_sat(convert_int_sat_rtp(g.y), r_pix));

    float3 gc = (float3)(0.0f);
    float go = 0.0f;
    float gs = 0.0f;
    float cover = 0.0f;

    for (int py = y0; py <= y1; ++py) {
        float dy = (float)py + 0.5f - g.y;
        for (int px = x0; px <= x1; ++px) {
            float dx = (float)px + 0.5f - g.x;
            float dist2_norm = (dx * dx + dy * dy) * g.w;
            if (dist2_norm > 6.5f) continue;
            float gauss = exp(-0.5f * dist2_norm);
            float a = fmin(0.99f, col.w * gauss);
            if (a < 0.008f) continue;
            int pidx = py * w + px;
            float4 ren = rendered[pidx];
            if (ren.w > 0.92f) continue;
            float3 tgt = (float3)(target_rgb[pidx * 3], target_rgb[pidx * 3 + 1], target_rgb[pidx * 3 + 2]);
            float3 diff = ren.xyz - tgt;
            // Surface-weighted photometric gradient
            float w_vis = a * (1.0f - ren.w);
            gc += diff * (2.0f * w_vis);
            float dL_da = dot(diff, col.xyz - ren.xyz) * 0.35f;
            go += dL_da * gauss * col.w * (1.0f - col.w);
            gs += dL_da * a * dist2_norm * 0.25f;
            cover += 1.0f;
        }
    }
    float inv_c = 1.0f / fmax(cover, 1.0f);
    grad_col[i * 3 + 0] = gc.x * inv_c * col.x * (1.0f - col.x);
    grad_col[i * 3 + 1] = gc.y * inv_c * col.y * (1.0f - col.y);
    grad_col[i * 3 + 2] = gc.z * inv_c * col.z * (1.0f - col.z);
    grad_opa[i] = go * inv_c;
    grad_scale[i] = gs * inv_c;
}

// Fused Adam optimizer update on GPU
__kernel void gs_adam_step(
    __global float* param,
    __global const float* grad,
    __global float* m_buf,
    __global float* v_buf,
    const int n,
    const float lr,
    const float beta1,
    const float beta2,
    const float bc1,
    const float bc2,
    const float lo,
    const float hi
) {
    int i = get_global_id(0);
    if (i >= n) return;
    float g = grad[i];
    float m = beta1 * m_buf[i] + (1.0f - beta1) * g;
    float v = beta2 * v_buf[i] + (1.0f - beta2) * g * g;
    m_buf[i] = m;
    v_buf[i] = v;
    float m_hat = m / bc1;
    float v_hat = v / bc2;
    param[i] = clamp(param[i] - lr * m_hat / (sqrt(v_hat) + 1e-3f), lo, hi);
}
