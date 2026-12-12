#![forbid(unsafe_code)]

//! Real `wgpu` Metal/hardware parity for `readout_downsample_256` (`2,560 B` SRAM: `24`-feature
//! `Phi` assembly, pre-downsample `W_ro * Phi` contraction with `HB31_LIVE` / `HB63` / `HB23`,
//! and exact FIR-transpose adjoint) and `4,096 B` `ozaki_gram_rhs_i32` (`0-ULP` across SONA v5.0
//! tier column counts `D in {26, 50, 98, 194} <= 256`, readback `<= 1.2 MiB`; `ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`, `ref[arch.bounce.oversampling]`).

use super::harness::{
    GpuContext, ShaderVariant, as_byte_slice, dispatch_kernel, f32_ulp_dist, read_f32_vec,
    read_i32_vec, read_u32_vec, read_vec4_vec,
};
use dnam_kernels::{
    Decim47Downsampler1Ch, Decim47Downsampler2Ch, Decim63Downsampler2Ch, HbFir23Downsampler2Ch,
    accum_ozaki_chunk_i32, pow2_ceil_fp32, reconstruct_ozaki_dot_f64,
};
use sona_shaders::abi::{
    GPU_VARPRO_COLUMNS, OZAKI_FLAG_ACCUMULATE_SPLIT64, OZAKI_PAIR_TILE_ROWS_DEFAULT,
    OZAKI_SPLIT64_WORDS_PER_PAIR, OZAKI_WORDS_PER_PAIR, OzakiGramUniforms,
    READOUT_DIR_ASSEMBLE_PHI, READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD,
    READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ, READOUT_FILTER_BYPASS_1X, READOUT_FILTER_HB23_4X_TO_2X,
    READOUT_FILTER_HB31_LIVE_2X, READOUT_FILTER_HB63_2X, READOUT_FLAG_INCLUDE_DRY_G_DI,
    READOUT_FLAG_MONO_4LANE, READOUT_PARAMS_VEC4_STRIDE, ReadoutDownsampleUniforms,
};
use sona_shaders::manifest::KernelId;
use zerocopy::IntoBytes;

fn split64_from_chunks(chunks: &[[i32; 6]]) -> [u32; 4] {
    let mut total_hi: i64 = 0;
    let mut total_lo: i64 = 0;
    for c in chunks {
        total_hi = total_hi
            .wrapping_add((i64::from(c[0]) << 16) + (i64::from(c[1]) << 8) + i64::from(c[2]));
        total_lo = total_lo.wrapping_add((i64::from(c[3]) << 8) + i64::from(c[4]));
    }
    let hi_u = total_hi as u64;
    let lo_u = total_lo as u64;
    [
        hi_u as u32,
        (hi_u >> 32) as u32,
        lo_u as u32,
        (lo_u >> 32) as u32,
    ]
}

fn ozaki_2d_wg(total_pairs: usize, rows: u32) -> (u32, u32) {
    let r = rows.max(1) as usize;
    ((total_pairs.min(r)) as u32, total_pairs.div_ceil(r) as u32)
}

fn dot12_ref(taps: &[[f32; 4]], base: usize, w: &[[f32; 4]], w_base: usize) -> f32 {
    let mut acc = [0.0_f32; 4];
    for lane in 0..4 {
        acc[lane] = taps[base][lane] * w[w_base][lane]
            + taps[base + 1][lane] * w[w_base + 1][lane]
            + taps[base + 2][lane] * w[w_base + 2][lane];
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

pub fn verify_readout_downsample_fwd_phi_and_adj(ctx: &GpuContext, variant: ShaderVariant) {
    let label = variant.label();
    let num_core = 512_usize; // 2 core tiles -> tests 64-frame halo across tile 0 -> tile 1!
    let num_strips = 2_usize;

    let mut l2_taps = vec![[0.0_f32; 4]; num_strips * num_core * 6];
    let mut l4_taps = vec![[0.0_f32; 4]; num_strips * num_core * 6];
    let mut dry_audio = vec![[0.0_f32; 4]; num_core];
    for s in 0..num_strips {
        for m in 0..num_core {
            let ph = (m as f32) * 0.071 + (s as f32) * 0.6;
            let b = (s * num_core + m) * 6;
            for g in 0..6 {
                let gf = (g + 1) as f32;
                l2_taps[b + g] = [
                    0.3 * (ph * gf).sin(),
                    -0.25 * (ph * 0.7 + gf).cos(),
                    0.2 * (ph * 1.3 - gf).sin(),
                    0.18 * (ph * 0.5 + gf).cos(),
                ];
                l4_taps[b + g] = [
                    0.28 * (ph * 1.1 + gf).cos(),
                    0.22 * (ph * 0.9 - gf).sin(),
                    -0.19 * (ph * 1.4 + gf).cos(),
                    0.24 * (ph * 0.6 - gf).sin(),
                ];
            }
        }
    }
    for (m, dst) in dry_audio.iter_mut().enumerate() {
        let ph = (m as f32) * 0.053;
        *dst = [0.5 * ph.sin(), -0.4 * (1.2 * ph).cos(), 0.0, 0.0];
    }

    let mut ro_params = vec![[0.0_f32; 4]; num_strips * READOUT_PARAMS_VEC4_STRIDE];
    for s in 0..num_strips {
        let pb = s * READOUT_PARAMS_VEC4_STRIDE;
        for slot in 0..12 {
            let k = (s * 12 + slot + 1) as f32;
            ro_params[pb + slot] = [
                0.22 * k.sin(),
                -0.18 * (1.3 * k).cos(),
                0.25 * (0.7 * k).sin(),
                -0.15 * (1.7 * k).cos(),
            ];
        }
        ro_params[pb + 12] = [0.85 - 0.1 * (s as f32), 0.0, 0.0, 0.0];
    }

    // 1. CONTRACT_DOWNSAMPLE_FWD vs CPU dnam-kernels downsamplers across HB31_LIVE, HB63, HB23, BYPASS_1X.
    for &filter in &[
        READOUT_FILTER_BYPASS_1X,
        READOUT_FILTER_HB31_LIVE_2X,
        READOUT_FILTER_HB63_2X,
        READOUT_FILTER_HB23_4X_TO_2X,
    ] {
        let is_decim = filter != READOUT_FILTER_BYPASS_1X;
        let num_out = if is_decim { num_core / 2 } else { num_core };
        let is_master4x = filter == READOUT_FILTER_HB23_4X_TO_2X;

        let u_fwd = ReadoutDownsampleUniforms {
            num_core_frames: num_core as u32,
            num_out_frames: num_out as u32,
            num_strips: num_strips as u32,
            num_stems: 1,
            dir_mode: READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD,
            filter_mode: filter,
            mode_flags: 0,
            feature_dim: (num_strips * 24 + 2) as u32,
        };
        let primary_init = vec![0.0_f32; num_out * 2];
        let dummy_v4 = vec![[0.0_f32; 4]; 1];
        let (res_fwd, _) = dispatch_kernel(
            ctx,
            KernelId::ReadoutDownsample256,
            variant,
            ((num_core / 256) as u32, 1, 1),
            u_fwd.as_bytes(),
            &[
                (false, as_byte_slice(&l2_taps)),
                (false, as_byte_slice(&l4_taps)),
                (false, as_byte_slice(&ro_params)),
                (false, as_byte_slice(&dry_audio)),
                (true, as_byte_slice(&primary_init)),
                (true, as_byte_slice(&dummy_v4)),
                (true, as_byte_slice(&dummy_v4)),
            ],
        );
        let gpu_y = read_f32_vec(&res_fwd[0]);

        // CPU reference: pre-contract strips at core rate with binomial L_2, then run dnam-kernels downsampler.
        let mut core_sum = vec![[0.0_f32; 2]; num_core];
        for (m, dst) in core_sum.iter_mut().enumerate() {
            for s in 0..num_strips {
                let pb = s * READOUT_PARAMS_VEC4_STRIDE;
                let g = ro_params[pb + 12][0];
                let f4 = (s * num_core + m) * 6;
                let l4_l = dot12_ref(&l4_taps, f4, &ro_params, pb + 3);
                let l4_r = dot12_ref(&l4_taps, f4 + 3, &ro_params, pb + 9);
                let l2_at = |lag: usize| -> (f32, f32) {
                    if m >= lag {
                        let f2 = (s * num_core + (m - lag)) * 6;
                        (
                            dot12_ref(&l2_taps, f2, &ro_params, pb),
                            dot12_ref(&l2_taps, f2 + 3, &ro_params, pb + 6),
                        )
                    } else {
                        (0.0, 0.0)
                    }
                };
                let (l2_l, l2_r) = if is_master4x {
                    let (a0, b0) = l2_at(0);
                    let (a1, b1) = l2_at(1);
                    let (a2, b2) = l2_at(2);
                    let (a3, b3) = l2_at(3);
                    let (a4, b4) = l2_at(4);
                    (
                        0.0625 * ((a0 + a4) + 4.0 * (a1 + a3) + 6.0 * a2),
                        0.0625 * ((b0 + b4) + 4.0 * (b1 + b3) + 6.0 * b2),
                    )
                } else {
                    let (a0, b0) = l2_at(0);
                    let (a1, b1) = l2_at(1);
                    let (a2, b2) = l2_at(2);
                    (0.25 * ((a0 + a2) + 2.0 * a1), 0.25 * ((b0 + b2) + 2.0 * b1))
                };
                dst[0] += g * (l2_l + l4_l);
                dst[1] += g * (l2_r + l4_r);
            }
        }
        let mut dn47 = Decim47Downsampler2Ch::new();
        let mut dn63 = Decim63Downsampler2Ch::new();
        let mut dn23 = HbFir23Downsampler2Ch::new();
        let mut max_abs_err = 0.0_f32;
        let mut peak = 1.0_f32;
        for n in 0..num_out {
            let exp = match filter {
                READOUT_FILTER_BYPASS_1X => core_sum[n],
                READOUT_FILTER_HB31_LIVE_2X => {
                    dn47.step_with_table(core_sum[2 * n], core_sum[2 * n + 1], 1)
                }
                READOUT_FILTER_HB63_2X => {
                    dn63.step_with_table(core_sum[2 * n], core_sum[2 * n + 1], 1)
                }
                READOUT_FILTER_HB23_4X_TO_2X => dn23.step(core_sum[2 * n], core_sum[2 * n + 1]),
                _ => unreachable!(),
            };
            peak = peak.max(exp[0].abs()).max(exp[1].abs());
            max_abs_err = max_abs_err
                .max((gpu_y[2 * n] - exp[0]).abs())
                .max((gpu_y[2 * n + 1] - exp[1]).abs());
        }
        assert!(
            max_abs_err <= 1.0e-5 * peak,
            "readout_downsample FWD filter={filter} err={max_abs_err} peak={peak} ({label})"
        );

        // 2. DOWNSAMPLE_CONTRACT_ADJ exact adjoint inner-product check:
        //    <F(l2, l4), adj_y> == <l2, adj_l2> + <l4, adj_l4> AND d/dg_strip matches <y_strip, adj_y>!
        let mut up_y = vec![[0.0_f32; 4]; num_out];
        for (n, dst) in up_y.iter_mut().enumerate() {
            let ph = (n as f32) * 0.13;
            *dst = [0.4 * ph.cos(), -0.35 * (1.1 * ph).sin(), 0.0, 0.0];
        }
        let adj_l2_init = vec![0.0_f32; num_strips * num_core * 6 * 4];
        let adj_l4_init = vec![[0.0_f32; 4]; num_strips * num_core * 6];
        let num_tiles = num_core / 256;
        let wgrad_init = vec![[0.0_f32; 4]; num_strips * num_tiles * READOUT_PARAMS_VEC4_STRIDE];
        let u_adj = ReadoutDownsampleUniforms {
            dir_mode: READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ,
            ..u_fwd
        };
        let (res_adj, _) = dispatch_kernel(
            ctx,
            KernelId::ReadoutDownsample256,
            variant,
            (num_tiles as u32, num_strips as u32, 1),
            u_adj.as_bytes(),
            &[
                (false, as_byte_slice(&l2_taps)),
                (false, as_byte_slice(&l4_taps)),
                (false, as_byte_slice(&ro_params)),
                (false, as_byte_slice(&up_y)),
                (true, as_byte_slice(&adj_l2_init)),
                (true, as_byte_slice(&adj_l4_init)),
                (true, as_byte_slice(&wgrad_init)),
            ],
        );
        let adj_l2_f32 = read_f32_vec(&res_adj[0]);
        let adj_l4 = read_vec4_vec(&res_adj[1]);
        let wgrads = read_vec4_vec(&res_adj[2]);

        let lhs: f64 = (0..num_out)
            .map(|n| {
                f64::from(gpu_y[2 * n]) * f64::from(up_y[n][0])
                    + f64::from(gpu_y[2 * n + 1]) * f64::from(up_y[n][1])
            })
            .sum();
        let mut rhs_taps = 0.0_f64;
        for (idx, v) in l2_taps.iter().enumerate() {
            for lane in 0..4 {
                rhs_taps += f64::from(v[lane]) * f64::from(adj_l2_f32[idx * 4 + lane]);
            }
        }
        for (v, av) in l4_taps.iter().zip(adj_l4.iter()) {
            for lane in 0..4 {
                rhs_taps += f64::from(v[lane]) * f64::from(av[lane]);
            }
        }
        let rel_ip = (lhs - rhs_taps).abs() / lhs.abs().max(1.0);
        assert!(
            rel_ip < 1.0e-5,
            "readout_downsample adjoint inner-product filter={filter} ({label}): lhs={lhs} rhs={rhs_taps} rel={rel_ip}"
        );

        // Also check Euler homogeneous identity: sum_s g_strip_s * dL/dg_strip_s == lhs!
        let mut euler_g = 0.0_f64;
        for s in 0..num_strips {
            let g_s = f64::from(ro_params[s * READOUT_PARAMS_VEC4_STRIDE + 12][0]);
            let dg_s: f64 = (0..num_tiles)
                .map(|ti| {
                    f64::from(wgrads[(s * num_tiles + ti) * READOUT_PARAMS_VEC4_STRIDE + 12][0])
                })
                .sum();
            euler_g += g_s * dg_s;
        }
        let rel_g = (lhs - euler_g).abs() / lhs.abs().max(1.0);
        assert!(
            rel_g < 1.0e-5,
            "readout_downsample dL/dg_strip Euler identity filter={filter} ({label}): lhs={lhs} euler={euler_g} rel={rel_g}"
        );
    }

    // 3. ASSEMBLE_PHI (D = 50 for Full 2-strip + 2 G_di dry cols) + Mono 1Ch HB31_LIVE parity.
    let feat_dim = num_strips * 24 + 2;
    let num_out = num_core / 2;
    let phi_init = vec![0.0_f32; 2 * feat_dim * num_out];
    let dummy_v4 = vec![[0.0_f32; 4]; 1];
    let u_phi = ReadoutDownsampleUniforms {
        num_core_frames: num_core as u32,
        num_out_frames: num_out as u32,
        num_strips: num_strips as u32,
        num_stems: 1,
        dir_mode: READOUT_DIR_ASSEMBLE_PHI,
        filter_mode: READOUT_FILTER_HB31_LIVE_2X,
        mode_flags: READOUT_FLAG_INCLUDE_DRY_G_DI,
        feature_dim: feat_dim as u32,
    };
    let (res_phi, _) = dispatch_kernel(
        ctx,
        KernelId::ReadoutDownsample256,
        variant,
        ((num_core / 256) as u32, (num_strips + 1) as u32, 1),
        u_phi.as_bytes(),
        &[
            (false, as_byte_slice(&l2_taps)),
            (false, as_byte_slice(&l4_taps)),
            (false, as_byte_slice(&ro_params)),
            (false, as_byte_slice(&dry_audio)),
            (true, as_byte_slice(&phi_init)),
            (true, as_byte_slice(&dummy_v4)),
            (true, as_byte_slice(&dummy_v4)),
        ],
    );
    let phi = read_f32_vec(&res_phi[0]);
    // Verify dry column 48 (u_L decimated via DECIM47_LIVE 48k) matches Decim47Downsampler1Ch!
    let mut dn1 = Decim47Downsampler1Ch::new();
    let mut max_dry_err = 0.0_f32;
    let mut max_steady_ulp = 0_u32;
    for n in 0..num_out {
        let exp = dn1.step_with_table(dry_audio[2 * n][0], dry_audio[2 * n + 1][0], 1);
        let got = phi[48 * num_out + n];
        max_dry_err = max_dry_err.max((got - exp).abs());
        if exp.abs() > 1.0e-2 {
            max_steady_ulp = max_steady_ulp.max(f32_ulp_dist(got, exp));
        }
    }
    assert!(
        max_dry_err <= 1.0e-6 && max_steady_ulp <= 8,
        "ASSEMBLE_PHI dry col 48 err={max_dry_err} steady_ulp={max_steady_ulp} ({label})"
    );

    // Mono 1Ch HB31_LIVE readout contraction parity against HbFir31Downsampler1Ch.
    let mut l2_mo = vec![[0.0_f32; 4]; num_core * 3];
    let mut l4_mo = vec![[0.0_f32; 4]; num_core * 3];
    for m in 0..num_core {
        for g in 0..3 {
            l2_mo[m * 3 + g] = l2_taps[m * 6 + g];
            l4_mo[m * 3 + g] = l4_taps[m * 6 + g];
        }
    }
    let u_mo = ReadoutDownsampleUniforms {
        num_core_frames: num_core as u32,
        num_out_frames: num_out as u32,
        num_strips: 1,
        num_stems: 1,
        dir_mode: READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD,
        filter_mode: READOUT_FILTER_HB31_LIVE_2X,
        mode_flags: READOUT_FLAG_MONO_4LANE,
        feature_dim: 26,
    };
    let mo_init = vec![0.0_f32; num_out];
    let (res_mo, _) = dispatch_kernel(
        ctx,
        KernelId::ReadoutDownsample256,
        variant,
        ((num_core / 256) as u32, 1, 1),
        u_mo.as_bytes(),
        &[
            (false, as_byte_slice(&l2_mo)),
            (false, as_byte_slice(&l4_mo)),
            (
                false,
                as_byte_slice(&ro_params[..READOUT_PARAMS_VEC4_STRIDE]),
            ),
            (false, as_byte_slice(&dry_audio)),
            (true, as_byte_slice(&mo_init)),
            (true, as_byte_slice(&dummy_v4)),
            (true, as_byte_slice(&dummy_v4)),
        ],
    );
    let gpu_mo = read_f32_vec(&res_mo[0]);
    let mut dn1_mo = Decim47Downsampler1Ch::new();
    let g0 = ro_params[12][0];
    let mut core_mo = vec![0.0_f32; num_core];
    for (m, dst) in core_mo.iter_mut().enumerate() {
        let l4_v = dot12_ref(&l4_mo, m * 3, &ro_params, 3);
        let l2_at = |lag: usize| -> f32 {
            if m >= lag {
                dot12_ref(&l2_mo, (m - lag) * 3, &ro_params, 0)
            } else {
                0.0
            }
        };
        let l2_v = 0.25 * ((l2_at(0) + l2_at(2)) + 2.0 * l2_at(1));
        *dst = g0 * (l2_v + l4_v);
    }
    let mut max_mo_err = 0.0_f32;
    let mut mo_peak = 1.0_f32;
    for n in 0..num_out {
        let exp = dn1_mo.step_with_table(core_mo[2 * n], core_mo[2 * n + 1], 1);
        mo_peak = mo_peak.max(exp.abs());
        max_mo_err = max_mo_err.max((gpu_mo[n] - exp).abs());
    }
    assert!(
        max_mo_err <= 1.0e-5 * mo_peak,
        "Mono 1Ch HB31_LIVE readout err={max_mo_err} peak={mo_peak} ({label})"
    );
}

pub fn verify_ozaki_4kib_v5_tiers_0ulp(ctx: &GpuContext, variant: ShaderVariant) {
    let label = variant.label();

    // 1. Extreme dynamic-range cancellation probe [+1e4, -1e4, +1e-3, NaN, Inf] -> 0-ULP.
    let probe_frames = 128_usize;
    let mut probe_feat = vec![0.0_f32; 2 * probe_frames];
    let mut probe_tgt = vec![0.0_f32; probe_frames];
    for t in 0..probe_frames {
        probe_feat[t] = match t {
            0 => 1.0e4,
            1 => -1.0e4,
            2 => 1.0e-3,
            3 => f32::NAN,
            4 => f32::INFINITY,
            _ => ((t as f32) * 0.13).sin() * 0.5,
        };
        probe_feat[probe_frames + t] = 1.0;
        probe_tgt[t] = if t == 2 { 1.0 } else { 0.0 };
    }
    let probe_scales = [
        [pow2_ceil_fp32(1.0e4).0, pow2_ceil_fp32(1.0e4).1],
        [1.0_f32, 1.0_f32],
        [1.0_f32, 0.0_f32],
    ];
    let probe_pairs = 5_usize;
    let probe_tail = probe_pairs * OZAKI_SPLIT64_WORDS_PER_PAIR;
    let probe_init = vec![0_i32; probe_tail + probe_pairs * OZAKI_WORDS_PER_PAIR];
    let mut pu = OzakiGramUniforms {
        num_frames: probe_frames as u32,
        feature_dim: 2,
        target_channels: 1,
        chunk_len: 1024,
        num_chunks: 1,
        pair_tile_rows: OZAKI_PAIR_TILE_ROWS_DEFAULT,
        reduce_pass: 0,
        _pad: 0,
    };
    let (p0, _) = dispatch_kernel(
        ctx,
        KernelId::OzakiGramRhsI32,
        variant,
        (probe_pairs as u32, 1, 1),
        pu.as_bytes(),
        &[
            (false, as_byte_slice(&probe_feat)),
            (false, as_byte_slice(&probe_tgt)),
            (false, as_byte_slice(&probe_scales)),
            (true, as_byte_slice(&probe_init)),
        ],
    );
    pu.reduce_pass = 1;
    let (p1, _) = dispatch_kernel(
        ctx,
        KernelId::OzakiGramRhsI32,
        variant,
        (probe_pairs as u32, 1, 1),
        pu.as_bytes(),
        &[
            (false, as_byte_slice(&probe_feat)),
            (false, as_byte_slice(&probe_tgt)),
            (false, as_byte_slice(&probe_scales)),
            (true, &p0[0]),
        ],
    );
    let ref_c = accum_ozaki_chunk_i32(
        &probe_feat[..probe_frames],
        &probe_feat[probe_frames..],
        probe_scales[0][1],
        probe_scales[1][1],
    );
    let got_i32 = read_i32_vec(&p1[0]);
    let got_u32 = read_u32_vec(&p1[0]);
    assert_eq!(
        &got_i32[probe_tail + OZAKI_WORDS_PER_PAIR..probe_tail + 2 * OZAKI_WORDS_PER_PAIR],
        &ref_c
    );
    assert_eq!(
        &got_u32[OZAKI_SPLIT64_WORDS_PER_PAIR..2 * OZAKI_SPLIT64_WORDS_PER_PAIR],
        &split64_from_chunks(&[ref_c])
    );
    assert!(reconstruct_ozaki_dot_f64(&ref_c, probe_scales[0][0], probe_scales[1][0]).is_finite());

    // 2. Verify all 4 SONA v5.0 tier column counts D in {26, 50, 98, 194} <= 256 & <= 1.2 MiB readback.
    //    Run full 0-ULP GPU verification on Lite (D=26, multi-chunk) and Ultra (D=194, single chunk).
    for &dim in &GPU_VARPRO_COLUMNS {
        let pairs = dim * (dim + 1) / 2 + dim * 2;
        let readback_bytes = pairs * OZAKI_SPLIT64_WORDS_PER_PAIR * 4;
        assert!(
            readback_bytes <= 1_200_000,
            "Ozaki D={dim} readback {readback_bytes} B > 1.2 MiB"
        );
    }

    for &(feature_dim, num_frames, num_chunks) in &[(26_usize, 1400_usize, 2_usize), (194, 256, 1)]
    {
        let target_channels = 2_usize;
        let chunk_len = 1024_usize;
        let total_pairs = feature_dim * (feature_dim + 1) / 2 + feature_dim * target_channels;
        let mut features = vec![0.0_f32; feature_dim * num_frames];
        let mut targets = vec![0.0_f32; target_channels * num_frames];
        let mut scales = vec![[0.0_f32; 2]; feature_dim + target_channels];
        for c in 0..feature_dim {
            let mut mx = 0.0_f32;
            for t in 0..num_frames {
                let v = ((t as f32) * 0.031 * ((c % 17 + 1) as f32)).sin()
                    * (1.0 + 0.05 * ((c % 11) as f32));
                features[c * num_frames + t] = v;
                mx = mx.max(v.abs());
            }
            let (s, inv) = pow2_ceil_fp32(mx);
            scales[c] = if c % 2 == 0 { [s, inv] } else { [mx, 0.0] };
        }
        for ch in 0..target_channels {
            let mut mx = 0.0_f32;
            for t in 0..num_frames {
                let v = ((t as f32) * 0.067 + (ch as f32)).cos() * 1.75;
                targets[ch * num_frames + t] = v;
                mx = mx.max(v.abs());
            }
            scales[feature_dim + ch] = [mx, 0.0];
        }

        let (wg_x, wg_y) = ozaki_2d_wg(total_pairs, OZAKI_PAIR_TILE_ROWS_DEFAULT);
        let tail_base = total_pairs * OZAKI_SPLIT64_WORDS_PER_PAIR;
        let init = vec![0_i32; tail_base + total_pairs * num_chunks * OZAKI_WORDS_PER_PAIR];
        let mut u = OzakiGramUniforms {
            num_frames: num_frames as u32,
            feature_dim: feature_dim as u32,
            target_channels: target_channels as u32,
            chunk_len: chunk_len as u32,
            num_chunks: num_chunks as u32,
            pair_tile_rows: OZAKI_PAIR_TILE_ROWS_DEFAULT,
            reduce_pass: 0,
            _pad: 0,
        };
        let (out0, _) = dispatch_kernel(
            ctx,
            KernelId::OzakiGramRhsI32,
            variant,
            (wg_x, wg_y, num_chunks as u32),
            u.as_bytes(),
            &[
                (false, as_byte_slice(&features)),
                (false, as_byte_slice(&targets)),
                (false, as_byte_slice(&scales)),
                (true, as_byte_slice(&init)),
            ],
        );
        u.reduce_pass = 1;
        let (out1, _) = dispatch_kernel(
            ctx,
            KernelId::OzakiGramRhsI32,
            variant,
            (wg_x, wg_y, 1),
            u.as_bytes(),
            &[
                (false, as_byte_slice(&features)),
                (false, as_byte_slice(&targets)),
                (false, as_byte_slice(&scales)),
                (true, &out0[0]),
            ],
        );
        let got_u32 = read_u32_vec(&out1[0]);

        // Spot-check all pairs for D=26 and stratified corners/diagonals/RHS for D=194 at 0-ULP.
        let mut pair = 0_usize;
        for i in 0..feature_dim {
            let isx = pow2_ceil_fp32(scales[i][0]).1;
            for j in i..feature_dim {
                if feature_dim == 26 || i == j || (i % 48 == 0 && j % 48 == 0) {
                    let isy = pow2_ceil_fp32(scales[j][0]).1;
                    let mut ref_chunks = Vec::with_capacity(num_chunks);
                    for ch in 0..num_chunks {
                        let s = ch * chunk_len;
                        let e = (s + chunk_len).min(num_frames);
                        ref_chunks.push(accum_ozaki_chunk_i32(
                            &features[i * num_frames + s..i * num_frames + e],
                            &features[j * num_frames + s..j * num_frames + e],
                            isx,
                            isy,
                        ));
                    }
                    let b = pair * OZAKI_SPLIT64_WORDS_PER_PAIR;
                    assert_eq!(
                        &got_u32[b..b + OZAKI_SPLIT64_WORDS_PER_PAIR],
                        &split64_from_chunks(&ref_chunks),
                        "Ozaki D={feature_dim} Gram 0-ULP mismatch ({label}) i={i} j={j}"
                    );
                }
                pair += 1;
            }
        }
        for i in 0..feature_dim {
            let isx = pow2_ceil_fp32(scales[i][0]).1;
            for tc in 0..target_channels {
                if feature_dim == 26 || i % 32 == 0 || i == feature_dim - 1 {
                    let isy = pow2_ceil_fp32(scales[feature_dim + tc][0]).1;
                    let mut ref_chunks = Vec::with_capacity(num_chunks);
                    for ch in 0..num_chunks {
                        let s = ch * chunk_len;
                        let e = (s + chunk_len).min(num_frames);
                        ref_chunks.push(accum_ozaki_chunk_i32(
                            &features[i * num_frames + s..i * num_frames + e],
                            &targets[tc * num_frames + s..tc * num_frames + e],
                            isx,
                            isy,
                        ));
                    }
                    let b = pair * OZAKI_SPLIT64_WORDS_PER_PAIR;
                    assert_eq!(
                        &got_u32[b..b + OZAKI_SPLIT64_WORDS_PER_PAIR],
                        &split64_from_chunks(&ref_chunks),
                        "Ozaki D={feature_dim} RHS 0-ULP mismatch ({label}) i={i} tc={tc}"
                    );
                }
                pair += 1;
            }
        }

        // Verify OZAKI_FLAG_ACCUMULATE_SPLIT64 on D = 26.
        if feature_dim == 26 {
            u._pad = OZAKI_FLAG_ACCUMULATE_SPLIT64;
            let (out_acc, _) = dispatch_kernel(
                ctx,
                KernelId::OzakiGramRhsI32,
                variant,
                (wg_x, wg_y, 1),
                u.as_bytes(),
                &[
                    (false, as_byte_slice(&features)),
                    (false, as_byte_slice(&targets)),
                    (false, as_byte_slice(&scales)),
                    (true, &out1[0]),
                ],
            );
            let got_acc = read_u32_vec(&out_acc[0]);
            for p in 0..total_pairs {
                let b = p * OZAKI_SPLIT64_WORDS_PER_PAIR;
                let s_hi = ((got_u32[b + 1] as u64) << 32) | (got_u32[b] as u64);
                let s_lo = ((got_u32[b + 3] as u64) << 32) | (got_u32[b + 2] as u64);
                let d_hi = ((got_acc[b + 1] as u64) << 32) | (got_acc[b] as u64);
                let d_lo = ((got_acc[b + 3] as u64) << 32) | (got_acc[b + 2] as u64);
                assert_eq!(d_hi, s_hi.wrapping_mul(2));
                assert_eq!(d_lo, s_lo.wrapping_mul(2));
            }
        }
    }
}
