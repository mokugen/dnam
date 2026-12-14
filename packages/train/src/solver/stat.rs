//! `< 0.2 ms` Block-Triangular Residual `STAT` contraction (`Wide192` CPU / `Ozaki` `wgpu`)
//! and nested readout emission (`ADR-0030`, `REQ-5.3`, `REQ-5.6`, `ref[container.proj.stat-uplo-u]`).

mod block_triangular;

use dnam_kernels::pow2_ceil_fp32;
use dnam_vm::Tier;

use crate::error::TrainError;
use crate::runner::TrainRunner;
use crate::solver::model::SonaV5ModelF64;
use crate::solver::varpro::{
    SONA_V5_TIER_BLOCK_DIMS, SonaV5BasisMatrix, tier_basis_dim, unpack_readout_weights_into_model,
};
use crate::wide_gram::{contract_col_major_gram_tiled_wide192, hash_gram_input_v3_f32};

pub use block_triangular::{
    BlockTriangularStatPayload, STAT_MAX_DIM, STAT_SONA_V5_BLOCK_DIMS, StatStemSufficientStats,
    merge_stat_stems_and_solve, solve_block_triangular_stat_1ch,
};

/// Returns the nested block widths slice for `tier` (`[30]`, `[30, 28]`, `[30, 28, 56]`, or
/// `[30, 28, 56, 112]`).
#[inline]
#[must_use]
pub fn stat_block_dims_for_tier(tier: Tier) -> Vec<usize> {
    SONA_V5_TIER_BLOCK_DIMS[..=tier.index()].to_vec()
}

/// Contracts frozen `1x` acoustic-filtered basis `psi` and stereo targets `(target_l, target_r)`
/// into an exact `uplo='U'` [`BlockTriangularStatPayload`] via `TrainRunner` (`Ozaki` GPU or
/// deterministic SIMD CPU) or direct `Wide192` tiled contraction, paired with the canonical
/// `DNAM-GRAM-INPUT-V3` digest.
pub fn contract_v5_stat_from_basis(
    psi: &SonaV5BasisMatrix,
    target_l: &[f64],
    target_r: &[f64],
    warmup_frames: usize,
    runner: Option<&TrainRunner>,
) -> Result<BlockTriangularStatPayload, TrainError> {
    let n_total = psi.num_frames.min(target_l.len()).min(target_r.len());
    let w_start = warmup_frames.min(n_total);
    let n = n_total.saturating_sub(w_start);
    if n == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "contract_v5_stat_from_basis: active frames",
            expected: 1,
            actual: 0,
        });
    }
    let dim = psi.dim;
    if dim == 0 || dim > STAT_MAX_DIM {
        return Err(TrainError::InvalidDimensions {
            context: "contract_v5_stat_from_basis: dim",
            expected: STAT_MAX_DIM,
            actual: dim,
        });
    }
    let block_dims = stat_block_dims_for_tier(psi.tier);
    let expected_dim = tier_basis_dim(psi.tier);
    if dim != expected_dim {
        return Err(TrainError::InvalidDimensions {
            context: "contract_v5_stat_from_basis: tier dim",
            expected: expected_dim,
            actual: dim,
        });
    }

    // Pack active frame slice `w_start..n_total` into contiguous column-major `f32` buffers matching
    // `Wide192` & `Ozaki` (`<= 256` dims, wire-snapped feature precision).
    let mut feat_l_f32 = vec![0.0_f32; dim * n];
    for c in 0..dim {
        let src = &psi.col_l(c)[w_start..n_total];
        let dst = &mut feat_l_f32[c * n..(c + 1) * n];
        for i in 0..n {
            dst[i] = src[i] as f32;
        }
    }
    let targ_l_f32: Vec<f32> = target_l[w_start..n_total]
        .iter()
        .map(|&v| v as f32)
        .collect();
    let targ_r_f32: Vec<f32> = target_r[w_start..n_total]
        .iter()
        .map(|&v| v as f32)
        .collect();
    let unit_w = vec![1.0_f64; n];
    let mut row_major_f32 = vec![0.0_f32; n * dim];
    for i in 0..n {
        for c in 0..dim {
            row_major_f32[i * dim + c] = feat_l_f32[c * n + i];
        }
    }
    let digest = hash_gram_input_v3_f32(dim, &row_major_f32, &unit_w, 1);

    let (gram_l, rhs_l) = contract_single_channel_stat(&feat_l_f32, &targ_l_f32, n, dim, runner)?;
    let (gram_r, rhs_r, mono_shared) = if psi.mono_4lane {
        let rhs_r_vec = if targ_l_f32 == targ_r_f32 {
            rhs_l.clone()
        } else {
            contract_single_channel_stat(&feat_l_f32, &targ_r_f32, n, dim, runner)?.1
        };
        (gram_l.clone(), rhs_r_vec, true)
    } else {
        let mut feat_r_f32 = vec![0.0_f32; dim * n];
        for c in 0..dim {
            let src = &psi.col_r(c)[w_start..n_total];
            let dst = &mut feat_r_f32[c * n..(c + 1) * n];
            for i in 0..n {
                dst[i] = src[i] as f32;
            }
        }
        let (gr, rr) = contract_single_channel_stat(&feat_r_f32, &targ_r_f32, n, dim, runner)?;
        (gr, rr, false)
    };

    Ok(BlockTriangularStatPayload {
        dim,
        block_dims,
        gram_l,
        gram_r,
        rhs_l,
        rhs_r,
        input_digest_v3: digest,
        mono_shared_gram: mono_shared,
    })
}

fn contract_single_channel_stat(
    features_col_f32: &[f32],
    target_f32: &[f32],
    num_frames: usize,
    dim: usize,
    runner: Option<&TrainRunner>,
) -> Result<(Vec<f64>, Vec<f64>), TrainError> {
    if let Some(r) = runner {
        let mut col_scales = Vec::with_capacity(dim + 1);
        for c in 0..dim {
            let max_abs = features_col_f32[c * num_frames..(c + 1) * num_frames]
                .iter()
                .fold(0.0_f32, |m, &v| m.max(v.abs()));
            let (s, inv_s) = pow2_ceil_fp32(max_abs.max(1.0e-12));
            col_scales.push([s, inv_s]);
        }
        let max_t = target_f32.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let (st, inv_st) = pow2_ceil_fp32(max_t.max(1.0e-12));
        col_scales.push([st, inv_st]);

        let s64 = r.ozaki_gram_rhs_split64(
            features_col_f32,
            target_f32,
            num_frames,
            dim,
            1,
            &col_scales,
        )?;
        let (gram, rhs_cols) = r.reconstruct_ozaki_split64_f64(&s64, dim, 1, &col_scales)?;
        let rhs: Vec<f64> = rhs_cols.into_iter().map(|row| row[0]).collect();
        return Ok((gram, rhs));
    }
    let (gram, rhs_cols) =
        contract_col_major_gram_tiled_wide192(features_col_f32, target_f32, num_frames, dim, 1);
    let rhs: Vec<f64> = rhs_cols.into_iter().map(|row| row[0]).collect();
    Ok((gram, rhs))
}

/// Solves `payload` via Block-Triangular Residual `STAT` and writes the nested readout weights
/// `[w_ro_lr, g_di_lr]` directly into `model` (`0` lower-tier mutations across tiers).
pub fn apply_block_triangular_stat_to_model(
    model: &mut SonaV5ModelF64,
    payload: &BlockTriangularStatPayload,
    tier: Tier,
    ridge_rel: f64,
) -> Result<(Vec<f64>, Vec<f64>), TrainError> {
    let (wl, wr) = payload.solve_stereo(ridge_rel)?;
    unpack_readout_weights_into_model(model, tier, &wl, &wr, 0);
    Ok((wl, wr))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::bin::strip_dnam_bin_to_tier;
    use zerocopy::IntoBytes;

    use crate::linalg::cholesky::solve_uplo_u_cholesky;
    use crate::solver::eval::SonaV5EvalConfig;
    use crate::solver::model::{encode_v5_model_to_arenas, encode_v5_model_to_dnam_bin};
    use crate::solver::varpro::{
        SONA_V5_TIER_CUMULATIVE_DIMS, extract_v5_basis_matrix_1x, filter_basis_by_t_reflections,
    };
    use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

    use super::*;

    #[test]
    fn test_block_triangular_stat_matches_direct_residual_varpro_under_1e10() {
        let sr = 48_000.0;
        let n = 1_024;
        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 1;
        for s in 0..8 {
            let f_scale = 1.0 + 0.17 * (s as f64);
            model.strips[s].w_in_mid = [0.55, 0.42, 0.31, 0.24];
            model.strips[s].w_in_side = [0.20, -0.15, 0.12, -0.08];
            for c in 0..4 {
                model.strips[s].stages_l[c].log2_fc_hz = [
                    (180.0 * f_scale).log2(),
                    (520.0 * f_scale).log2(),
                    (1_400.0 * f_scale).log2(),
                    (3_200.0 * f_scale).log2(),
                ];
                model.strips[s].stages_s[c].drive = [1.2 + 0.2 * (s as f64); 4];
                model.strips[s].stages_s[c].lin_mix = [0.35; 4];
            }
            model.strips[s].stages_l[4].log2_fc_hz = [
                (240.0 * f_scale).log2(),
                (680.0 * f_scale).log2(),
                (1_850.0 * f_scale).log2(),
                (4_100.0 * f_scale).log2(),
            ];
            model.strips[s].stages_l[5].log2_fc_hz = [
                (310.0 * f_scale).log2(),
                (890.0 * f_scale).log2(),
                (2_350.0 * f_scale).log2(),
                (5_200.0 * f_scale).log2(),
            ];
        }
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.4 * (TAU * 170.0 * t).sin()
                    + 0.3 * (TAU * 630.0 * t).cos()
                    + 0.2 * (TAU * 1_910.0 * t).sin()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.35 * (TAU * 210.0 * t).cos() - 0.28 * (TAU * 810.0 * t).sin()
                    + 0.22 * (TAU * 2_330.0 * t).cos()
            })
            .collect();
        let target_l: Vec<f64> = (0..n)
            .map(|i| (in_l[i] * 1.4).tanh() + 0.15 * in_l[i.saturating_sub(3)])
            .collect();
        let target_r: Vec<f64> = (0..n)
            .map(|i| (in_r[i] * 1.3).tanh() - 0.12 * in_r[i.saturating_sub(5)])
            .collect();

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Ultra,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let phi = extract_v5_basis_matrix_1x(&model, &in_l, &in_r, &eval_cfg).unwrap();
        let psi = filter_basis_by_t_reflections(&phi, &model, &eval_cfg);
        let warmup = 64;
        let payload =
            contract_v5_stat_from_basis(&psi, &target_l, &target_r, warmup, None).unwrap();
        assert_eq!(payload.dim, 226);
        assert_eq!(payload.block_dims, vec![30, 28, 56, 112]);

        let ridge_rel = 1.0e-5;
        let (w_stat_l, w_stat_r) = payload.solve_stereo(ridge_rel).unwrap();

        // Independently run direct sequential residual VarPro on the exact same f32-snapped features!
        let n_act = n - warmup;
        let mut res_l: Vec<f64> = target_l[warmup..n]
            .iter()
            .map(|&v| f64::from(v as f32))
            .collect();
        let mut res_r: Vec<f64> = target_r[warmup..n]
            .iter()
            .map(|&v| f64::from(v as f32))
            .collect();
        let mut w_ref_l = vec![0.0_f64; 226];
        let mut w_ref_r = vec![0.0_f64; 226];
        let mut offset = 0_usize;
        for &d_t in &STAT_SONA_V5_BLOCK_DIMS {
            for is_right in [false, true] {
                let mut g = vec![0.0_f64; uplo_u_packed_len(d_t)];
                let mut rhs = vec![0.0_f64; d_t];
                let res = if is_right { &mut res_r } else { &mut res_l };
                for c in 0..d_t {
                    let col_c: Vec<f64> = (if is_right {
                        psi.col_r(offset + c)
                    } else {
                        psi.col_l(offset + c)
                    })[warmup..n]
                        .iter()
                        .map(|&v| f64::from(v as f32))
                        .collect();
                    rhs[c] = (0..n_act).map(|i| col_c[i] * res[i]).sum();
                    for r in 0..=c {
                        let col_r = if is_right {
                            psi.col_r(offset + r)
                        } else {
                            psi.col_l(offset + r)
                        };
                        g[uplo_u_index(r, c)] = (0..n_act)
                            .map(|i| f64::from(col_r[warmup + i] as f32) * col_c[i])
                            .sum();
                    }
                }
                let dmax = (0..d_t)
                    .map(|c| g[uplo_u_index(c, c)])
                    .fold(0.0_f64, f64::max);
                let ridge = if dmax > 0.0 {
                    (dmax * ridge_rel).max(1.0e-12)
                } else {
                    1.0
                };
                let wt = solve_uplo_u_cholesky(&g, &rhs, ridge).unwrap();
                for c in 0..d_t {
                    let col_c = if is_right {
                        psi.col_r(offset + c)
                    } else {
                        psi.col_l(offset + c)
                    };
                    for i in 0..n_act {
                        res[i] -= wt[c] * f64::from(col_c[warmup + i] as f32);
                    }
                }
                let dst = if is_right { &mut w_ref_r } else { &mut w_ref_l };
                dst[offset..offset + d_t].copy_from_slice(&wt);
            }
            offset += d_t;
        }

        let mut max_diff = 0.0_f64;
        for i in 0..226 {
            max_diff = max_diff
                .max((w_stat_l[i] - w_ref_l[i]).abs())
                .max((w_stat_r[i] - w_ref_r[i]).abs());
        }
        assert!(
            max_diff < 1.0e-10,
            "Block-Triangular STAT vs direct residual VarPro max_diff={max_diff:.3e} >= 1e-10"
        );

        // Verify 0 lower-tier Arena 0..2 byte mutations (REQ-5.6): solving Lite..Pro prefixes yields
        // byte-for-byte identical Arena 0..2 wire bytes AND valid stripped `.dnam-bin` containers!
        let mut model_ultra = model.clone();
        apply_block_triangular_stat_to_model(&mut model_ultra, &payload, Tier::Ultra, ridge_rel)
            .unwrap();
        let arenas_ultra = encode_v5_model_to_arenas(&model_ultra, Tier::Ultra);
        let bin_ultra = encode_v5_model_to_dnam_bin(&model_ultra, Tier::Ultra).unwrap();

        for (t_idx, tier) in [Tier::Lite, Tier::Full, Tier::Pro].into_iter().enumerate() {
            let d_prefix = SONA_V5_TIER_CUMULATIVE_DIMS[t_idx];
            let sub_payload = BlockTriangularStatPayload {
                dim: d_prefix,
                block_dims: stat_block_dims_for_tier(tier),
                gram_l: payload.gram_l[..uplo_u_packed_len(d_prefix)].to_vec(),
                gram_r: payload.gram_r[..uplo_u_packed_len(d_prefix)].to_vec(),
                rhs_l: payload.rhs_l[..d_prefix].to_vec(),
                rhs_r: payload.rhs_r[..d_prefix].to_vec(),
                input_digest_v3: payload.input_digest_v3,
                mono_shared_gram: payload.mono_shared_gram,
            };
            let mut model_sub = model.clone();
            apply_block_triangular_stat_to_model(&mut model_sub, &sub_payload, tier, ridge_rel)
                .unwrap();
            let arenas_sub = encode_v5_model_to_arenas(&model_sub, Tier::Ultra);
            assert_eq!(
                arenas_ultra.arena0.as_bytes(),
                arenas_sub.arena0.as_bytes(),
                "Tier {tier:?}: Arena 0 (Lite) MUST have 0 mutated bytes"
            );
            if t_idx >= 1 {
                assert_eq!(
                    arenas_ultra.arena1.as_bytes(),
                    arenas_sub.arena1.as_bytes(),
                    "Tier {tier:?}: Arena 1 (Full) MUST have 0 mutated bytes"
                );
            }
            if t_idx >= 2 {
                assert_eq!(
                    arenas_ultra.arena2.as_bytes(),
                    arenas_sub.arena2.as_bytes(),
                    "Tier {tier:?}: Arena 2 (Pro) MUST have 0 mutated bytes"
                );
            }
            let stripped_ultra = strip_dnam_bin_to_tier(&bin_ultra, tier).unwrap();
            let bin_sub = encode_v5_model_to_dnam_bin(&model_sub, tier).unwrap();
            assert_eq!(stripped_ultra.len(), bin_sub.len());
            // Verify 0-ULP bit-exact audio invariance through SonaVm after strip_dnam_bin_to_tier!
            let mut vm_stripped =
                dnam_vm::SonaVm::<crate::math::DefaultMathBackend>::open_dnam_bin_owned(
                    stripped_ultra,
                    tier,
                    sr as f32,
                )
                .unwrap();
            let mut vm_sub =
                dnam_vm::SonaVm::<crate::math::DefaultMathBackend>::open_dnam_bin_owned(
                    &bin_sub, tier, sr as f32,
                )
                .unwrap();
            let mut out_s = ([0.0_f32; 64], [0.0_f32; 64]);
            let mut out_b = ([0.0_f32; 64], [0.0_f32; 64]);
            let x_l: [f32; 64] = core::array::from_fn(|i| in_l[i] as f32);
            let x_r: [f32; 64] = core::array::from_fn(|i| in_r[i] as f32);
            vm_stripped
                .process_block(&x_l, &x_r, &mut out_s.0, &mut out_s.1)
                .unwrap();
            vm_sub
                .process_block(&x_l, &x_r, &mut out_b.0, &mut out_b.1)
                .unwrap();
            assert_eq!(
                out_s.0, out_b.0,
                "Tier {tier:?} Left VM audio must be 0-ULP bit-exact after strip_dnam_bin_to_tier"
            );
            assert_eq!(
                out_s.1, out_b.1,
                "Tier {tier:?} Right VM audio must be 0-ULP bit-exact after strip_dnam_bin_to_tier"
            );
        }
    }

    #[test]
    fn test_zero_wav_stem_toggle_stat_resolve_exact() {
        let sr = 48_000.0;
        let n = 512;
        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 1;
        model.strips[0].w_in_mid = [0.6, 0.4, 0.3, 0.2];
        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };

        let make_stem = |f0: f64, f1: f64| -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
            let il: Vec<f64> = (0..n)
                .map(|i| 0.4 * (TAU * f0 * (i as f64) / sr).sin())
                .collect();
            let ir: Vec<f64> = (0..n)
                .map(|i| 0.35 * (TAU * f1 * (i as f64) / sr).cos())
                .collect();
            let tl: Vec<f64> = il.iter().map(|&x| (1.5 * x).tanh()).collect();
            let tr: Vec<f64> = ir.iter().map(|&x| (1.3 * x).tanh()).collect();
            (il, ir, tl, tr)
        };
        let s0 = make_stem(180.0, 240.0);
        let s1 = make_stem(520.0, 610.0);
        let s2 = make_stem(1_320.0, 1_580.0);

        let mut stems = Vec::new();
        for (idx, (il, ir, tl, tr)) in [&s0, &s1, &s2].into_iter().enumerate() {
            let phi = extract_v5_basis_matrix_1x(&model, il, ir, &eval_cfg).unwrap();
            let psi = filter_basis_by_t_reflections(&phi, &model, &eval_cfg);
            let payload = contract_v5_stat_from_basis(&psi, tl, tr, 32, None).unwrap();
            stems.push(StatStemSufficientStats {
                payload,
                weight: 1.0,
                enabled: idx != 1, // toggle stem #1 OFF!
            });
        }

        let (_, wl_merged, wr_merged) = merge_stat_stems_and_solve(&stems, 1.0e-5).unwrap();
        let (_, wl_direct, wr_direct) =
            merge_stat_stems_and_solve(&[stems[0].clone(), stems[2].clone()], 1.0e-5).unwrap();
        assert_eq!(wl_merged, wl_direct);
        assert_eq!(wr_merged, wr_direct);

        // Also verify Ozaki split-64 runner path matches Wide192 STAT within fp32 Ozaki precision!
        let cpu_runner = TrainRunner::cpu();
        let phi0 = extract_v5_basis_matrix_1x(&model, &s0.0, &s0.1, &eval_cfg).unwrap();
        let psi0 = filter_basis_by_t_reflections(&phi0, &model, &eval_cfg);
        let ozaki_p =
            contract_v5_stat_from_basis(&psi0, &s0.2, &s0.3, 32, Some(&cpu_runner)).unwrap();
        for (&a, &b) in ozaki_p.gram_l.iter().zip(&stems[0].payload.gram_l) {
            assert!(
                (a - b).abs() <= 1.0e-5 * b.abs().max(1.0),
                "Ozaki vs Wide192 Gram mismatch: a={a:.6e}, b={b:.6e}"
            );
        }
    }
}
