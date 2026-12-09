//! Conditioned Ozaki normal-equation solver and progressive L2 diagonal ridge scaling for
//! upper-tier `FIR` delta taps (`tap >= 32`), suppressing `L1` HF noise overfitting while
//! keeping `Lite`'s `32`-tap primary impulse unpenalized.

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_adaptive_ridge;
use crate::linalg::varpro::assemble_ozaki_normal_equations;
use crate::runner::{ActiveComputeBackend, TrainRunner};
use crate::wide_gram::uplo_u_index;

use super::{VARPRO_MAX_READOUT_ABS, VARPRO_MAX_READOUT_L1_NORM};

const FIR_CORE_PRIMARY_TAPS: usize = 32;
const FIR_TAIL_SPAN_F64: f64 = 96.0;
const FIR_TAIL_BASE_RIDGE: f64 = 0.01;
const FIR_TAIL_QUADRATIC_RIDGE: f64 = 0.19;
pub(in super::super) const CORE_PRE_ODD_EXTRA_RIDGE_REL: f64 = 5.0e-4;
pub(in super::super) const CORE_ODD_EXTRA_RIDGE_REL: f64 = 0.0;
pub(in super::super) const CORE_EVEN_VEFF_EXTRA_RIDGE_REL: f64 = 2.0e-3;

const _: () = assert!(FIR_CORE_PRIMARY_TAPS == 32);
const _: () = assert!(FIR_TAIL_SPAN_F64 == 96.0);
const _: () = assert!(FIR_TAIL_BASE_RIDGE > 0.0 && FIR_TAIL_QUADRATIC_RIDGE > 0.0);
const _: () = assert!(
    CORE_ODD_EXTRA_RIDGE_REL >= 0.0
        && CORE_PRE_ODD_EXTRA_RIDGE_REL >= CORE_ODD_EXTRA_RIDGE_REL
        && CORE_EVEN_VEFF_EXTRA_RIDGE_REL > CORE_PRE_ODD_EXTRA_RIDGE_REL
        && CORE_EVEN_VEFF_EXTRA_RIDGE_REL < FIR_TAIL_BASE_RIDGE
);

fn is_within_readout_bounds(sol: &[f64]) -> bool {
    let mut l1_norm = 0.0_f64;
    for &v in sol {
        if !v.is_finite() || v.abs() > VARPRO_MAX_READOUT_ABS {
            return false;
        }
        l1_norm += v.abs();
    }
    l1_norm <= VARPRO_MAX_READOUT_L1_NORM
}

/// Builds per-column extra relative diagonal ridge weights for `FIR` taps `>= 32` (`Full/Pro/Ultra`),
/// returning an empty vector when `active_fir <= 32` (`Lite`) for zero overhead.
#[must_use]
fn build_fir_tail_ridge_rel(fir_offset: usize, total_dim: usize, active_fir: usize) -> Vec<f64> {
    if active_fir <= FIR_CORE_PRIMARY_TAPS || fir_offset >= total_dim {
        return Vec::new();
    }
    let mut out = vec![0.0_f64; total_dim];
    let taps_cap = active_fir.min(total_dim - fir_offset);
    for tap in FIR_CORE_PRIMARY_TAPS..taps_cap {
        let frac = ((tap - (FIR_CORE_PRIMARY_TAPS - 1)) as f64) / FIR_TAIL_SPAN_F64;
        out[fir_offset + tap] = FIR_TAIL_BASE_RIDGE + FIR_TAIL_QUADRATIC_RIDGE * frac * frac;
    }
    out
}

/// Builds per-column extra relative diagonal ridge weights for direct `CoreQuad` readout
/// triplets (`[odd, even, v_eff]`) plus `FIR` taps `>= 32`, keeping `direct_s2_u`,
/// `direct_s2_hp`, and primary `FIR[0..32]` at base `1.0e-5` conditioning.
#[must_use]
pub(in super::super) fn build_core_and_fir_tail_ridge_rel(
    base_dim: usize,
    total_dim: usize,
    n_rows: usize,
    active_fir: usize,
) -> Vec<f64> {
    let mut out = build_fir_tail_ridge_rel(base_dim, total_dim, active_fir);
    let core_end = (2 + 3 * n_rows).min(base_dim).min(total_dim);
    if core_end <= 2 {
        return out;
    }
    if out.is_empty() {
        out.resize(total_dim, 0.0);
    }
    for col in 2..core_end {
        let slot_idx = (col - 2) % 3;
        out[col] = if slot_idx == 0 {
            CORE_ODD_EXTRA_RIDGE_REL
        } else {
            CORE_EVEN_VEFF_EXTRA_RIDGE_REL
        };
    }
    out
}

pub(crate) fn solve_ls_column_system(
    runner: &TrainRunner,
    feats: &[f32],
    tgts_f32: &[f32],
    anchors: &[(usize, f64)],
    m: usize,
    feat_dim: usize,
) -> Result<Vec<f64>, TrainError> {
    solve_ls_column_system_with_per_col_ridge(
        runner,
        feats,
        tgts_f32,
        anchors,
        &[],
        m,
        feat_dim,
        0.0,
    )
}

#[cfg(test)]
fn solve_ls_column_system_conditioned(
    runner: &TrainRunner,
    feats: &[f32],
    tgts_f32: &[f32],
    anchors: &[(usize, f64)],
    m: usize,
    feat_dim: usize,
) -> Result<Vec<f64>, TrainError> {
    solve_ls_column_system_with_per_col_ridge(
        runner,
        feats,
        tgts_f32,
        anchors,
        &[],
        m,
        feat_dim,
        1.0e-5,
    )
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn solve_ls_column_system_with_tail_ridge(
    runner: &TrainRunner,
    feats: &[f32],
    tgts_f32: &[f32],
    anchors: &[(usize, f64)],
    col_extra_rel: &[f64],
    m: usize,
    feat_dim: usize,
) -> Result<Vec<f64>, TrainError> {
    solve_ls_column_system_with_per_col_ridge(
        runner,
        feats,
        tgts_f32,
        anchors,
        col_extra_rel,
        m,
        feat_dim,
        1.0e-5,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_ls_column_system_with_per_col_ridge(
    runner: &TrainRunner,
    feats: &[f32],
    tgts_f32: &[f32],
    anchors: &[(usize, f64)],
    col_extra_rel: &[f64],
    m: usize,
    feat_dim: usize,
    per_col_rel: f64,
) -> Result<Vec<f64>, TrainError> {
    let force_wide192 = matches!(
        runner.active_backend(),
        ActiveComputeBackend::CpuSimd { .. }
    );
    let (gram, rhs_v) =
        assemble_ozaki_normal_equations(runner, feats, tgts_f32, m, feat_dim, 1, force_wide192)?;
    let rhs: Vec<f64> = rhs_v.into_iter().map(|v| v[0]).collect();

    let has_tail_ridge = col_extra_rel.iter().any(|&v| v > 0.0);
    let mut pos_diags = Vec::with_capacity(feat_dim);
    for j in 0..feat_dim {
        let d = gram[uplo_u_index(j, j)];
        if d.is_finite() && d > 1.0e-12 {
            pos_diags.push(d);
        }
    }
    pos_diags.sort_by(f64::total_cmp);
    let med_diag = if pos_diags.is_empty() {
        1.0e-12
    } else {
        pos_diags[pos_diags.len() / 2]
    };
    let floor_diag = (1.0e-6 * med_diag).max(1.0e-12);

    let add_tail_ridge = |g_dst: &mut [f64]| {
        if !has_tail_ridge {
            return;
        }
        for (j, &extra_j) in col_extra_rel.iter().enumerate().take(feat_dim) {
            if extra_j > 0.0 {
                let d = g_dst[uplo_u_index(j, j)].max(0.0);
                g_dst[uplo_u_index(j, j)] += (extra_j * d.max(floor_diag)).max(1.0e-12);
            }
        }
    };

    let mut last_sol = vec![0.0_f64; feat_dim];
    if per_col_rel > 0.0 && m >= 12 * feat_dim {
        for &rel in &[per_col_rel, 1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 1.0, 10.0] {
            let mut g_reg = gram.clone();
            for j in 0..feat_dim {
                let extra_j = col_extra_rel.get(j).copied().unwrap_or(0.0).max(0.0);
                let d = g_reg[uplo_u_index(j, j)].max(0.0);
                g_reg[uplo_u_index(j, j)] += ((rel + extra_j) * d.max(floor_diag)).max(1.0e-12);
            }
            if let Ok((sol, _)) = solve_uplo_adaptive_ridge(
                feat_dim,
                &g_reg,
                &rhs,
                &[],
                Some((anchors, 1.0e-6)),
                1.0e-12,
            ) {
                let within = is_within_readout_bounds(&sol);
                last_sol = sol;
                if within {
                    return Ok(last_sol);
                }
            }
        }
    } else {
        let mut g_base = gram.clone();
        add_tail_ridge(&mut g_base);
        if let Ok((sol, _)) = solve_uplo_adaptive_ridge(
            feat_dim,
            &g_base,
            &rhs,
            &[],
            Some((anchors, 1.0e-6)),
            1.0e-8,
        ) {
            if is_within_readout_bounds(&sol) {
                return Ok(sol);
            }
            last_sol = sol;
        }

        let mut trace = 0.0_f64;
        for j in 0..feat_dim {
            trace += g_base[uplo_u_index(j, j)].max(0.0);
        }
        let mean_diag = (trace / (feat_dim.max(1) as f64)).max(1.0e-12);

        for &rel in &[1.0e-5_f64, 1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 1.0, 10.0] {
            let ridge = (rel * mean_diag).max(1.0e-5);
            if let Ok((sol, _)) = solve_uplo_adaptive_ridge(
                feat_dim,
                &g_base,
                &rhs,
                &[],
                Some((anchors, 1.0e-6)),
                ridge,
            ) {
                let within = is_within_readout_bounds(&sol);
                last_sol = sol;
                if within {
                    return Ok(last_sol);
                }
            }
        }
    }

    let mut max_abs = 0.0_f64;
    let mut l1_norm = 0.0_f64;
    for v in &mut last_sol {
        if !v.is_finite() {
            *v = 0.0;
        } else {
            let av = v.abs();
            max_abs = max_abs.max(av);
            l1_norm += av;
        }
    }
    let scale = (VARPRO_MAX_READOUT_ABS / max_abs.max(1.0e-12))
        .min(VARPRO_MAX_READOUT_L1_NORM / l1_norm.max(1.0e-12))
        .min(1.0);
    for v in &mut last_sol {
        *v *= scale;
    }
    Ok(last_sol)
}

#[cfg(test)]
mod tests {
    use super::super::{compute_inverse_rms_sample_weights_f32, scale_cols_in_place};
    use super::*;

    #[test]
    fn test_solve_ls_column_system_collinear_direct_and_hf_starved() {
        use core::f64::consts::TAU;

        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let m = 24_000_usize;
        let n_total = 48_000_usize;
        let active_fir = 64_usize;
        let feat_dim = 2 + active_fir;

        let mut dry = vec![0.0_f64; n_total];
        let mut prn_state = 0x1234_5678_9abc_def0_u64;
        for (i, slot) in dry.iter_mut().enumerate() {
            if i < 12_000 {
                let note = i / 4_000;
                let t = ((i % 4_000) as f64) / sr;
                let f0 = [82.41, 146.83, 246.94][note];
                let gain = [0.42, 0.68, 0.92][note];
                let env = (1.0 - (-t / 0.0007).exp()) * (-t / 0.032).exp();
                let mut s = 0.0_f64;
                for h in 1..=14 {
                    let hf = f0 * (h as f64);
                    s += (1.0 / (h as f64).powf(0.75))
                        * (-t * (h as f64) * 3.5).exp()
                        * (TAU * hf * t).sin();
                }
                *slot = gain * env * s;
            } else if i < 24_000 {
                let chug = (i - 12_000) / 4_000;
                let t = (((i - 12_000) % 4_000) as f64) / sr;
                let gain = [0.88, 0.32, 0.09][chug];
                let env = (1.0 - (-t / 0.0005).exp()) * (-t / 0.014).exp();
                prn_state = prn_state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let nu = ((prn_state >> 16) as f64) / ((1u64 << 48) as f64) - 0.5;
                let snap = nu * (-t / 0.003).exp();
                *slot = gain * env * (0.72 * (TAU * 92.5 * t).sin() + 0.45 * snap);
            } else {
                let t = ((i - 24_000) as f64) / sr;
                let dur = 24_000.0 / sr;
                let f0 = 25.0_f64;
                let f1 = 17_500.0_f64;
                let ln_r = (f1 / f0).ln();
                let phase = (TAU * f0 * dur / ln_r) * ((ln_r * (t / dur)).exp() - 1.0);
                *slot = 0.5 * phase.sin();
            }
        }

        let mut h_true = vec![0.0_f64; 160];
        h_true[0] = 0.20;
        for (k, slot) in h_true.iter_mut().enumerate().take(64).skip(1) {
            let kf = k as f64;
            *slot = 0.08 * (-kf / 12.0).exp() * (0.18 * kf).cos();
        }
        h_true[89] = 0.05;
        h_true[144] = -0.03;
        let apply_fir = |ir: &[f64]| -> Vec<f64> {
            (0..n_total)
                .map(|t| {
                    ir.iter()
                        .enumerate()
                        .take(t + 1)
                        .map(|(k, &hk)| hk * dry[t - k])
                        .sum()
                })
                .collect()
        };
        let wet = apply_fir(&h_true);
        let pre_conv: Vec<f64> = dry
            .iter()
            .map(|&u| 0.9966 * u + 0.002 * (2.0 * u).tanh())
            .collect();
        let mut feats = Vec::with_capacity(feat_dim * m);
        feats.extend(dry[..m].iter().map(|&u| u as f32));
        feats.extend(core::iter::repeat_n(0.0_f32, m));
        for k in 0..active_fir {
            feats.extend((0..m).map(|t| if t >= k { pre_conv[t - k] as f32 } else { 0.0 }));
        }
        let tgts_f32: Vec<f32> = wet[..m].iter().map(|&v| v as f32).collect();
        let anchors: Vec<(usize, f64)> = (0..feat_dim).map(|j| (j, 0.0)).collect();

        assert!(compute_inverse_rms_sample_weights_f32(&[], &[], sr).is_empty());
        assert_eq!(
            compute_inverse_rms_sample_weights_f32(&[0.5; 8], &[0.5; 8], sr).len(),
            8
        );
        let sw_f32 = compute_inverse_rms_sample_weights_f32(&wet[..m], &wet[..m], sr);
        let mut w_feats = feats.clone();
        scale_cols_in_place(&mut w_feats, 0, &sw_f32);
        let w_tgts: Vec<f32> = tgts_f32.iter().zip(&sw_f32).map(|(&y, &w)| y * w).collect();

        let sol_unif =
            solve_ls_column_system(&runner, &feats, &tgts_f32, &anchors, m, feat_dim).unwrap();
        let sol =
            solve_ls_column_system_conditioned(&runner, &w_feats, &w_tgts, &anchors, m, feat_dim)
                .unwrap();
        let eval_heldout = |s: &[f64], ref_sig: &[f64]| -> f64 {
            let (mut err, mut den) = (0.0_f64, 0.0_f64);
            for t in 24_000..n_total {
                let mut pred = s[0] * dry[t];
                for k in 0..active_fir {
                    pred += s[2 + k] * pre_conv[t - k];
                }
                err += (pred - ref_sig[t]) * (pred - ref_sig[t]);
                den += ref_sig[t] * ref_sig[t];
            }
            err / den.max(1.0e-12)
        };
        let unif_sum_sq: f64 = sol_unif[2..].iter().map(|v| v * v).sum();
        let fir_sum_sq: f64 = sol[2..].iter().map(|v| v * v).sum();
        let (esr_unif, esr_heldout) = (eval_heldout(&sol_unif, &wet), eval_heldout(&sol, &wet));
        assert!(
            sol[0].abs() < 0.30
                && fir_sum_sq < 0.10
                && fir_sum_sq < 0.25 * unif_sum_sq
                && esr_heldout < 0.12
                && esr_heldout < esr_unif
        );

        let wet_in = apply_fir(&h_true[..active_fir]);
        let sw_in = compute_inverse_rms_sample_weights_f32(&wet_in[..m], &wet_in[..m], sr);
        let mut in_feats = feats;
        scale_cols_in_place(&mut in_feats, 0, &sw_in);
        let in_tgts: Vec<f32> = wet_in[..m]
            .iter()
            .zip(&sw_in)
            .map(|(&y, &w)| (y as f32) * w)
            .collect();
        let sol_in =
            solve_ls_column_system_conditioned(&runner, &in_feats, &in_tgts, &anchors, m, feat_dim)
                .unwrap();
        let esr_in = eval_heldout(&sol_in, &wet_in);
        assert!(esr_in < 1.0e-3 && sol_in[0].abs() < 0.25);
    }

    #[test]
    fn test_fir_tail_ridge_suppresses_upper_tier_hf_ringing() {
        use core::f64::consts::TAU;

        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let m = 2_048_usize;
        let active_fir = 128_usize;
        let base_dim = 2_usize;
        let feat_dim = base_dim + active_fir;

        let centers = crate::losses::canonical_ltas_33_centers_hz();
        let dry: Vec<f64> = (0..m)
            .map(|t| {
                let sec = (t as f64) / sr;
                centers
                    .iter()
                    .enumerate()
                    .map(|(b, &fc)| 0.025 * (TAU * fc * sec + 0.31 * (b as f64)).sin())
                    .sum()
            })
            .collect();
        let hf_noise: Vec<f64> = (0..m)
            .map(|t| {
                let sec = (t as f64) / sr;
                0.015 * (TAU * 13_500.0 * sec).sin() + 0.012 * (TAU * 16_200.0 * sec).cos()
            })
            .collect();
        let mut tgt = vec![0.0_f64; m];
        for t in 0..m {
            let x0 = dry[t];
            let x4 = if t >= 4 { dry[t - 4] } else { 0.0 };
            tgt[t] = 0.60 * x0 + 0.18 * x4 + hf_noise[t];
        }

        let mut feats = Vec::with_capacity(feat_dim * m);
        feats.extend(core::iter::repeat_n(0.0_f32, 2 * m));
        for k in 0..active_fir {
            feats.extend((0..m).map(|t| if t >= k { dry[t - k] as f32 } else { 0.0 }));
        }
        let tgts_f32: Vec<f32> = tgt.iter().map(|&v| v as f32).collect();
        let anchors: Vec<(usize, f64)> = (0..feat_dim).map(|j| (j, 0.0)).collect();

        let sol_flat =
            solve_ls_column_system_conditioned(&runner, &feats, &tgts_f32, &anchors, m, feat_dim)
                .unwrap();
        let tail_ridge = build_fir_tail_ridge_rel(base_dim, feat_dim, active_fir);
        assert_eq!(tail_ridge.len(), feat_dim);
        assert_eq!(tail_ridge[base_dim + 31], 0.0);
        assert!(tail_ridge[base_dim + 32] > 0.0);
        assert!(tail_ridge[base_dim + 127] > tail_ridge[base_dim + 48]);

        let sol_reg = solve_ls_column_system_with_tail_ridge(
            &runner,
            &feats,
            &tgts_f32,
            &anchors,
            &tail_ridge,
            m,
            feat_dim,
        )
        .unwrap();

        let tail_energy = |s: &[f64]| -> f64 { s[(base_dim + 32)..].iter().map(|v| v * v).sum() };
        assert!(
            tail_energy(&sol_reg) < 0.25 * tail_energy(&sol_flat),
            "tail ridge must suppress spurious FIR[32..128] noise energy: flat={:.6}, reg={:.6}",
            tail_energy(&sol_flat),
            tail_energy(&sol_reg)
        );
        assert!((sol_reg[base_dim] - 0.60).abs() < 0.05);
        assert!((sol_reg[base_dim + 4] - 0.18).abs() < 0.05);
    }

    #[test]
    fn test_core_and_fir_tail_ridge_recovers_asymmetric_even_and_suppresses_collinear_odd_leakage()
    {
        use core::f64::consts::TAU;

        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let m = 2_048_usize;
        let n_rows = 2_usize;
        let active_fir = 32_usize;
        let base_dim = 2 + 3 * n_rows;
        let feat_dim = base_dim + active_fir;

        let ridge = build_core_and_fir_tail_ridge_rel(base_dim, feat_dim, n_rows, active_fir);
        assert_eq!(ridge.len(), feat_dim);
        assert_eq!(ridge[0], 0.0);
        assert_eq!(ridge[1], 0.0);
        assert_eq!(ridge[2], CORE_ODD_EXTRA_RIDGE_REL);
        assert_eq!(ridge[3], CORE_EVEN_VEFF_EXTRA_RIDGE_REL);
        assert_eq!(ridge[4], CORE_EVEN_VEFF_EXTRA_RIDGE_REL);
        assert_eq!(ridge[5], CORE_ODD_EXTRA_RIDGE_REL);
        assert_eq!(ridge[6], CORE_EVEN_VEFF_EXTRA_RIDGE_REL);
        assert_eq!(ridge[7], CORE_EVEN_VEFF_EXTRA_RIDGE_REL);
        assert!(ridge[base_dim..].iter().all(|&v| v == 0.0));

        let ridge_ext = build_core_and_fir_tail_ridge_rel(base_dim, base_dim + 64, n_rows, 64);
        assert_eq!(ridge_ext[base_dim + 31], 0.0);
        assert!(ridge_ext[base_dim + 32] >= FIR_TAIL_BASE_RIDGE);

        let centers = crate::losses::canonical_ltas_33_centers_hz();
        let dry: Vec<f64> = (0..m)
            .map(|t| {
                let sec = (t as f64) / sr;
                centers
                    .iter()
                    .enumerate()
                    .map(|(b, &fc)| 0.03 * (TAU * fc * sec + 0.19 * (b as f64)).sin())
                    .sum()
            })
            .collect();
        let hp: Vec<f64> = (0..m)
            .map(|t| dry[t] - if t > 0 { 0.85 * dry[t - 1] } else { 0.0 })
            .collect();
        let odd0: Vec<f64> = dry.iter().map(|&x| (3.0 * x).tanh()).collect();
        let even0_true: Vec<f64> = dry.iter().map(|&x| (2.5 * x).tanh().powi(2)).collect();
        let veff0: Vec<f64> = dry.iter().map(|&x| 0.999 * x + 0.002 * x * x * x).collect();
        let odd1: Vec<f64> = dry.iter().map(|&x| 0.998 * (3.0 * x).tanh()).collect();
        let even1_collinear: Vec<f64> = (0..m)
            .map(|t| {
                let sec = (t as f64) / sr;
                odd0[t] + 0.0008 * (TAU * 11_700.0 * sec).sin()
            })
            .collect();
        let veff1: Vec<f64> = dry.iter().map(|&x| 0.997 * x - 0.001 * x * x * x).collect();

        let make_feats = |even0_col: &[f64]| -> Vec<f32> {
            let mut feats = Vec::with_capacity(feat_dim * m);
            for col_slice in [
                &dry[..],
                &hp[..],
                &odd0[..],
                even0_col,
                &veff0[..],
                &odd1[..],
                &even1_collinear[..],
                &veff1[..],
            ] {
                feats.extend(col_slice.iter().map(|&v| v as f32));
            }
            for k in 0..active_fir {
                feats.extend((0..m).map(|t| if t >= k { dry[t - k] as f32 } else { 0.0 }));
            }
            feats
        };
        let anchors: Vec<(usize, f64)> = (0..feat_dim).map(|j| (j, 0.0)).collect();

        // 1) Purely odd target with near-collinear even/v_eff columns: stays strongly suppressed.
        let mut odd_even0 = even1_collinear.clone();
        for (t, v) in odd_even0.iter_mut().enumerate() {
            *v = 0.999 * odd0[t] + 0.0005 * (((t as f64) * 0.37).cos());
        }
        let feats_odd = make_feats(&odd_even0);
        let odd_tgts: Vec<f32> = (0..m)
            .map(|t| (0.55 * dry[t] + 0.40 * odd0[t] + 0.0003 * ((t as f64) * 0.71).sin()) as f32)
            .collect();
        let sol_odd = solve_ls_column_system_with_tail_ridge(
            &runner, &feats_odd, &odd_tgts, &anchors, &ridge, m, feat_dim,
        )
        .unwrap();
        let max_even_odd_tgt = sol_odd[3].abs().max(sol_odd[6].abs());
        assert!(
            max_even_odd_tgt < 0.05,
            "purely odd target must keep collinear even weights small (got max={max_even_odd_tgt:.6})"
        );

        // 2) True asymmetric even target: recovers > 99.5% of the true even readout weight.
        let feats_asym = make_feats(&even0_true);
        let asym_w_even = 0.35_f64;
        let asym_tgts: Vec<f32> = (0..m)
            .map(|t| (0.60 * dry[t] + 0.25 * odd0[t] + asym_w_even * even0_true[t]) as f32)
            .collect();
        let sol_asym = solve_ls_column_system_with_tail_ridge(
            &runner,
            &feats_asym,
            &asym_tgts,
            &anchors,
            &ridge,
            m,
            feat_dim,
        )
        .unwrap();
        let rec_ratio = sol_asym[3] / asym_w_even;
        assert!(
            rec_ratio > 0.995 && rec_ratio < 1.005,
            "asymmetric target must recover > 99.5% true even weight (got ratio={rec_ratio:.6}, sol={:.6})",
            sol_asym[3]
        );
    }
}
