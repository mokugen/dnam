//! Bounded adaptive-ridge Cholesky solving, stopband-safe EMR `MM-Cholesky`, 36-band stereo
//! ERB `LTAS` KKT/SQP refinement, and Gram coordinate snapping for Pass-3 `VarPro`
//! (`ref[train.pipeline.nested-varpro-schur]`, `ref[qual.tiers.floors-not-stopping-criteria]`).

mod ridge_solve;
mod welch_kkt;

use core::cell::RefCell;

#[cfg(test)]
use ridge_solve::within_6db_and_bounds;
pub(super) use ridge_solve::{
    LinearFirCheck, fir_nyquist_band_within_6db, solve_bounded_uplo_u_with_fir,
    solve_diag_ridge_uplo_u,
};
use ridge_solve::{
    MAX_CANDIDATE_ABS_BEFORE_SNAP, MIN_RIDGE_ABS_FLOOR, build_scale_invariant_diag_ridge,
    within_6db_and_bounds_with_fir,
};
use welch_kkt::{
    ErbSqpParams, eval_total_pred_uatt_metrics, polish_weights_erb36_sqp_kkt,
    preserves_dyn_and_coherent_phase_lock,
};
pub(super) use welch_kkt::{eval_total_pred_erb36_tilt_db, reconstruct_total_pred};

use crate::control::clamp::{MAX_GAIN_6DB_LIN, evaluate_readout_spectral_magnitudes};
use crate::linalg::spectral_kkt::{
    EmrMmConfig, EmrSpectralProblem, LtasKktConfig, solve_emr_mm_cholesky, solve_ltas_newton_kkt,
};
use crate::losses::canonical_ltas_33_centers_hz;
use crate::perceptual::is_phase_coherent;
use crate::perceptual::uatt::{UattCertTargetCache, UattFastCertMetrics};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::gram_snap::{
    ColWireSpec, build_tier_col_wire_specs, snap_fp16_val, snap_weights_direct,
    snap_weights_gram_coordinate,
};

/// Canonical per-tier 36-ERB LTAS max tilt short-circuit budgets `[Lite, Full, Pro, Ultra]` in dB
/// (`ref[qual.tiers.floors-not-stopping-criteria]`).
pub(super) const TIER_LTAS_TILT_BUDGET_DB: [f64; 4] = [0.20, 0.05, 0.03, 0.02];
/// Aspiration per-tier ERB-LTAS KKT polish targets so upper tiers actively polish HF droop.
const TIER_LTAS_POLISH_TARGET_DB: [f64; 4] = [0.10, 0.04, 0.025, 0.015];

const _: () = assert!(
    TIER_LTAS_POLISH_TARGET_DB[0] > TIER_LTAS_POLISH_TARGET_DB[1]
        && TIER_LTAS_POLISH_TARGET_DB[1] > TIER_LTAS_POLISH_TARGET_DB[2]
        && TIER_LTAS_POLISH_TARGET_DB[2] > TIER_LTAS_POLISH_TARGET_DB[3]
        && TIER_LTAS_POLISH_TARGET_DB[3] > 0.0
        && TIER_LTAS_POLISH_TARGET_DB[0] < TIER_LTAS_TILT_BUDGET_DB[0]
        && TIER_LTAS_POLISH_TARGET_DB[1] < TIER_LTAS_TILT_BUDGET_DB[1]
        && TIER_LTAS_POLISH_TARGET_DB[2] < TIER_LTAS_TILT_BUDGET_DB[2]
        && TIER_LTAS_POLISH_TARGET_DB[3] < TIER_LTAS_TILT_BUDGET_DB[3]
);

pub(super) struct ChannelSpectralCtx<'a> {
    pub gram: &'a [f64],
    pub rhs: &'a [f64],
    pub feats_post: &'a [f32],
    pub tgts_post: &'a [f32],
    pub raw_target_post: Option<&'a [f32]>,
    pub erb_cache: Option<&'a RefCell<UattCertTargetCache>>,
    pub phase_coherence: f64,
    pub reg_coherent: [bool; 3],
    pub sr_hz: f64,
    pub ro_pole_48k: f64,
    pub active_fir_taps: usize,
    pub pre_conv_u_gain: f64,
    pub emit_prefix_overrides: bool,
    pub used_rel: f64,
}

struct KktResnapCtx<'a> {
    ctx: &'a ChannelSpectralCtx<'a>,
    scalar_ridge: f64,
    tier_idx: usize,
    dim: usize,
    n_act: usize,
    gram_sub: &'a [f64],
    rhs_sub: &'a [f64],
    act_rows: &'a [f64],
    act_amps: &'a [f64],
    act_re: &'a [f64],
    act_im: &'a [f64],
    lambda_diag: &'a [f64],
    col_specs: &'a [ColWireSpec],
    base_uatt: Option<&'a UattFastCertMetrics>,
    best_quad: f64,
    tgt_energy_half: f64,
    tilt_budget: f64,
    base_within_6db: bool,
}

/// Evaluates `0.5 ||F w - y||^2 = 0.5 w^T G w - w^T rhs + 0.5 ||y||^2` (`O(dim^2)`).
#[inline]
fn eval_gram_quad_surrogate(
    w: &[f64],
    gram_sub: &[f64],
    rhs_sub: &[f64],
    tgt_energy_half: f64,
    dim: usize,
) -> f64 {
    let mut dot = 0.0_f64;
    let mut quad = 0.0_f64;
    for j in 0..dim {
        let wj = w[j];
        dot += wj * rhs_sub[j];
        quad += 0.5 * wj * wj * gram_sub[uplo_u_index(j, j)];
        for i in 0..j {
            quad += w[i] * wj * gram_sub[uplo_u_index(i, j)];
        }
    }
    (quad - dot + tgt_energy_half).max(0.0)
}

fn eval_act_max_tilt_db(
    w: &[f64],
    act_re: &[f64],
    act_im: &[f64],
    act_amps: &[f64],
    dim: usize,
) -> f64 {
    let mut mx = 0.0_f64;
    for (b_loc, &t_amp_raw) in act_amps.iter().enumerate() {
        let (mut pr, mut pi) = (0.0_f64, 0.0_f64);
        for (col, &wc) in w.iter().enumerate().take(dim) {
            pr += wc * act_re[b_loc * dim + col];
            pi += wc * act_im[b_loc * dim + col];
        }
        let p_amp = (pr * pr + pi * pi).sqrt().max(1.0e-12);
        let t_amp = t_amp_raw.max(1.0e-9);
        mx = mx.max((20.0 * (p_amp / t_amp).log10()).abs());
    }
    mx
}

fn try_damped_kkt_resnap(
    p: &KktResnapCtx<'_>,
    snap_tilt: f64,
    fallback_tilt: f64,
) -> Option<Vec<f64>> {
    let ridge = p.scalar_ridge.max(MIN_RIDGE_ABS_FLOOR);
    let target_tilt = (TIER_LTAS_TILT_BUDGET_DB[p.tier_idx] * 0.85).max(0.015);
    let kkt2 = solve_ltas_newton_kkt(
        p.dim,
        p.n_act,
        p.gram_sub,
        p.rhs_sub,
        p.act_rows,
        p.act_amps,
        LtasKktConfig {
            ridge,
            max_outer_iters: 6,
            max_tilt_db: target_tilt,
            penalty_rho: 4.0,
        },
    )
    .ok()?;
    let fir_check = Some(LinearFirCheck {
        tier_idx: p.tier_idx,
        active_fir_taps: p.ctx.active_fir_taps,
        pre_conv_u_gain: p.ctx.pre_conv_u_gain,
    });
    if !kkt2.weights.iter().all(|v| v.is_finite())
        || !within_6db_and_bounds_with_fir(
            &kkt2.weights,
            p.ctx.ro_pole_48k,
            p.ctx.sr_hz,
            MAX_CANDIDATE_ABS_BEFORE_SNAP,
            fir_check,
        )
    {
        return None;
    }
    let resnapped =
        snap_weights_gram_coordinate(&kkt2.weights, p.gram_sub, p.lambda_diag, p.col_specs);
    let within = !p.base_within_6db
        || within_6db_and_bounds_with_fir(
            &resnapped,
            p.ctx.ro_pole_48k,
            p.ctx.sr_hz,
            MAX_CANDIDATE_ABS_BEFORE_SNAP,
            fir_check,
        );
    if !resnapped.iter().all(|v| v.is_finite()) || !within {
        return None;
    }
    if let (Some(base_m), Some(raw_post), Some(erb_cell)) =
        (p.base_uatt, p.ctx.raw_target_post, p.ctx.erb_cache)
    {
        let cand_m = eval_total_pred_uatt_metrics(
            &mut erb_cell.borrow_mut(),
            raw_post,
            p.ctx.tgts_post,
            p.ctx.feats_post,
            &resnapped,
            p.ctx.phase_coherence,
            p.ctx.reg_coherent,
        )?;
        if preserves_dyn_and_coherent_phase_lock(
            &cand_m,
            base_m,
            p.ctx.phase_coherence,
            p.ctx.reg_coherent,
        ) && (cand_m.tone_ltas_db <= p.tilt_budget
            || cand_m.tone_ltas_db < snap_tilt.min(fallback_tilt))
        {
            return Some(resnapped);
        }
        return None;
    }
    let resnap_tilt = eval_act_max_tilt_db(&resnapped, p.act_re, p.act_im, p.act_amps, p.dim);
    let resnap_quad =
        eval_gram_quad_surrogate(&resnapped, p.gram_sub, p.rhs_sub, p.tgt_energy_half, p.dim);
    let quad_slack = p.best_quad * 0.5 + 1.0e-12;
    if (resnap_tilt <= p.tilt_budget || resnap_tilt < snap_tilt.min(fallback_tilt))
        && resnap_quad <= p.best_quad + quad_slack
    {
        Some(resnapped)
    } else {
        None
    }
}

fn eval_cand_uatt(ctx: &ChannelSpectralCtx<'_>, weights: &[f64]) -> Option<UattFastCertMetrics> {
    let (Some(raw_post), Some(erb_cell)) = (ctx.raw_target_post, ctx.erb_cache) else {
        return None;
    };
    if raw_post.len() != ctx.tgts_post.len() {
        return None;
    }
    eval_total_pred_uatt_metrics(
        &mut erb_cell.borrow_mut(),
        raw_post,
        ctx.tgts_post,
        ctx.feats_post,
        weights,
        ctx.phase_coherence,
        ctx.reg_coherent,
    )
}

/// Applies early-exit ERB short-circuit, stopband-safe EMR `MM-Cholesky`, active-band Newton/SQP
/// `LTAS` KKT refinement, and Gram coordinate `fp16`/`f32` snapping for one channel/tier.
pub(super) fn refine_channel_tier_emr_and_ltas_kkt(
    base_weights: &[f64],
    dim: usize,
    tier_idx: usize,
    ctx: &ChannelSpectralCtx<'_>,
) -> Vec<f64> {
    let m = ctx.tgts_post.len();
    let packed_sub = uplo_u_packed_len(dim);
    let gram_sub = &ctx.gram[..packed_sub];
    let rhs_sub = &ctx.rhs[..dim];
    let (lambda_diag, scalar_ridge) = build_scale_invariant_diag_ridge(gram_sub, dim, ctx.used_rel);
    let col_specs =
        build_tier_col_wire_specs(tier_idx, ctx.active_fir_taps, ctx.emit_prefix_overrides);
    let fir_check = Some(LinearFirCheck {
        tier_idx,
        active_fir_taps: ctx.active_fir_taps,
        pre_conv_u_gain: ctx.pre_conv_u_gain,
    });
    let within_6db = |w: &[f64]| -> bool {
        within_6db_and_bounds_with_fir(
            w,
            ctx.ro_pole_48k,
            ctx.sr_hz,
            MAX_CANDIDATE_ABS_BEFORE_SNAP,
            fir_check,
        )
    };
    let base_within_6db = within_6db(base_weights);

    // Fast short-circuit: when G_ERB + fp16 snap already satisfies TIER_LTAS_TILT_BUDGET_DB[ti]
    // and coherent phase_lock_db <= -55 dB, return immediately without launching EMR/SQP.
    let coherent = is_phase_coherent(ctx.phase_coherence) && ctx.reg_coherent.iter().any(|&r| r);
    let init_snapped =
        snap_weights_gram_coordinate(base_weights, gram_sub, &lambda_diag, &col_specs);
    if init_snapped.iter().all(|v| v.is_finite())
        && (!base_within_6db || within_6db(&init_snapped))
        && let Some(snap_m) = eval_cand_uatt(ctx, &init_snapped)
        && snap_m.tone_ltas_db <= TIER_LTAS_TILT_BUDGET_DB[tier_idx]
        && (!coherent || (snap_m.phase_lock_db.is_finite() && snap_m.phase_lock_db <= -55.0))
    {
        return init_snapped;
    }

    let dft_len = m.min(2_048);
    let centers = canonical_ltas_33_centers_hz();
    let n_bands = centers.len();
    let mut basis_re_all = vec![0.0_f64; n_bands * dim];
    let mut basis_im_all = vec![0.0_f64; n_bands * dim];
    let mut tgt_re_all = vec![0.0_f64; n_bands];
    let mut tgt_im_all = vec![0.0_f64; n_bands];
    let mut band_rows_all = vec![0.0_f64; n_bands * dim];
    let mut band_amps_all = vec![0.0_f64; n_bands];
    let mut basis_amps_all = vec![0.0_f64; n_bands];
    let hann_denom = dft_len.saturating_sub(1).max(1) as f64;
    let hann_win: Vec<f64> = (0..dft_len)
        .map(|t| {
            if dft_len > 1 {
                0.5 * (1.0 - (core::f64::consts::TAU * (t as f64) / hann_denom).cos())
            } else {
                1.0
            }
        })
        .collect();

    for (b, &fc_hz) in centers.iter().enumerate() {
        let omega = core::f64::consts::TAU * fc_hz / ctx.sr_hz.max(8_000.0);
        let (mut yr, mut yi) = (0.0_f64, 0.0_f64);
        for t in 0..dft_len {
            let win_t = hann_win[t];
            let (s, c) = (omega * (t as f64)).sin_cos();
            let yt = win_t * f64::from(ctx.tgts_post[t]);
            yr += yt * c;
            yi -= yt * s;
            for col in 0..dim {
                let fv = win_t * f64::from(ctx.feats_post[col * m + t]);
                basis_re_all[b * dim + col] += fv * c;
                basis_im_all[b * dim + col] -= fv * s;
            }
        }
        let amp = (yr * yr + yi * yi).sqrt();
        tgt_re_all[b] = yr;
        tgt_im_all[b] = yi;
        band_amps_all[b] = amp;
        let (ur, ui) = if amp > 1.0e-9 {
            (yr / amp, yi / amp)
        } else {
            (1.0, 0.0)
        };
        let mut basis_sq = 0.0_f64;
        for col in 0..dim {
            let br = basis_re_all[b * dim + col];
            let bi = basis_im_all[b * dim + col];
            basis_sq += br * br + bi * bi;
            band_rows_all[b * dim + col] = ur * br + ui * bi;
        }
        basis_amps_all[b] = basis_sq.sqrt();
    }

    let max_band_amp = band_amps_all.iter().copied().fold(0.0_f64, f64::max);
    let max_basis_amp = basis_amps_all.iter().copied().fold(0.0_f64, f64::max);
    let passband_floor = (1.0e-2 * max_band_amp).max(1.0e-6);
    let active_indices: Vec<usize> = (0..n_bands)
        .filter(|&b| band_amps_all[b] >= passband_floor)
        .collect();
    let stop_indices: Vec<usize> = (0..n_bands)
        .filter(|&b| {
            band_amps_all[b] < passband_floor
                && max_basis_amp > 1.0e-6
                && basis_amps_all[b] >= 0.05 * max_basis_amp
        })
        .collect();

    let n_act = active_indices.len();
    let mut act_freqs = Vec::with_capacity(n_act);
    let mut act_re = Vec::with_capacity(n_act * dim);
    let mut act_im = Vec::with_capacity(n_act * dim);
    let mut act_tgt_re = Vec::with_capacity(n_act);
    let mut act_tgt_im = Vec::with_capacity(n_act);
    let mut act_rows = Vec::with_capacity(n_act * dim);
    let mut act_amps = Vec::with_capacity(n_act);
    for &b in &active_indices {
        act_freqs.push(centers[b]);
        act_re.extend_from_slice(&basis_re_all[b * dim..(b + 1) * dim]);
        act_im.extend_from_slice(&basis_im_all[b * dim..(b + 1) * dim]);
        act_tgt_re.push(tgt_re_all[b]);
        act_tgt_im.push(tgt_im_all[b]);
        act_rows.extend_from_slice(&band_rows_all[b * dim..(b + 1) * dim]);
        act_amps.push(band_amps_all[b]);
    }

    let eval_stopband_power = |w: &[f64]| -> f64 {
        let mut pwr = 0.0_f64;
        for &b in &stop_indices {
            let (mut pr, mut pi) = (0.0_f64, 0.0_f64);
            for (col, &wc) in w.iter().enumerate().take(dim) {
                pr += wc * basis_re_all[b * dim + col];
                pi += wc * basis_im_all[b * dim + col];
            }
            pwr += pr * pr + pi * pi;
        }
        pwr
    };

    let tgt_energy_half = 0.5
        * ctx
            .tgts_post
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>();
    let base_uatt = eval_cand_uatt(ctx, base_weights);
    let mut best_w = base_weights[..dim].to_vec();
    let mut best_quad = eval_gram_quad_surrogate(&best_w, gram_sub, rhs_sub, tgt_energy_half, dim);
    let mut best_uatt = base_uatt;
    let mut best_tilt = base_uatt.map_or_else(
        || eval_act_max_tilt_db(&best_w, &act_re, &act_im, &act_amps, dim),
        |m_u| m_u.tone_ltas_db,
    );
    let mut best_phase = base_uatt.map_or(f64::INFINITY, |m_u| m_u.phase_lock_db);
    let mut best_stop_pwr = eval_stopband_power(&best_w);

    if !stop_indices.is_empty() && dft_len >= 64 {
        let mut g_stop = gram_sub.to_vec();
        let stop_w = 0.5 * ((1 + 2 * tier_idx) as f64) / (dft_len as f64);
        for &b in &stop_indices {
            let bre = &basis_re_all[b * dim..(b + 1) * dim];
            let bim = &basis_im_all[b * dim..(b + 1) * dim];
            for j in 0..dim {
                let (rj, ij) = (bre[j], bim[j]);
                for i in 0..=j {
                    g_stop[uplo_u_index(i, j)] += stop_w * (bre[i] * rj + bim[i] * ij);
                }
            }
        }
        if let Ok((cand, _)) = solve_bounded_uplo_u_with_fir(
            &g_stop,
            rhs_sub,
            dim,
            ctx.ro_pole_48k,
            ctx.sr_hz,
            fir_check,
        ) && within_6db(&cand)
        {
            let cand_stop_pwr = eval_stopband_power(&cand);
            if cand_stop_pwr < best_stop_pwr {
                let cand_u = eval_cand_uatt(ctx, &cand);
                let uatt_ok = match (cand_u, base_uatt) {
                    (Some(cm), Some(bm)) => {
                        preserves_dyn_and_coherent_phase_lock(
                            &cm,
                            &bm,
                            ctx.phase_coherence,
                            ctx.reg_coherent,
                        ) && (active_indices.is_empty()
                            || cm.tone_ltas_db
                                <= best_tilt.max(TIER_LTAS_TILT_BUDGET_DB[tier_idx]) + 0.05)
                    }
                    _ => {
                        let cand_t = eval_act_max_tilt_db(&cand, &act_re, &act_im, &act_amps, dim);
                        active_indices.is_empty()
                            || cand_t <= best_tilt.max(TIER_LTAS_TILT_BUDGET_DB[tier_idx]) + 0.05
                    }
                };
                if uatt_ok {
                    best_w = cand;
                    best_quad =
                        eval_gram_quad_surrogate(&best_w, gram_sub, rhs_sub, tgt_energy_half, dim);
                    best_uatt = cand_u;
                    best_tilt = cand_u.map_or_else(
                        || eval_act_max_tilt_db(&best_w, &act_re, &act_im, &act_amps, dim),
                        |cm| cm.tone_ltas_db,
                    );
                    best_phase = cand_u.map_or(f64::INFINITY, |cm| cm.phase_lock_db);
                    best_stop_pwr = cand_stop_pwr;
                }
            }
        }
    }

    if n_act >= 2
        && let Ok(emr) = solve_emr_mm_cholesky(
            &EmrSpectralProblem {
                num_bands: n_act,
                feature_dim: dim,
                band_freqs_hz: &act_freqs,
                basis_re: &act_re,
                basis_im: &act_im,
                target_re: &act_tgt_re,
                target_im: &act_tgt_im,
            },
            EmrMmConfig {
                ridge: scalar_ridge.clamp(1.0e-8, 1.0e-2),
                ..EmrMmConfig::default()
            },
        )
        && within_6db(&emr.weights)
    {
        let emr_stop_pwr = eval_stopband_power(&emr.weights);
        let stop_ok = stop_indices.is_empty() || emr_stop_pwr <= best_stop_pwr * 1.05 + 1.0e-12;
        if stop_ok {
            let emr_u = eval_cand_uatt(ctx, &emr.weights);
            let accept = match (emr_u, base_uatt) {
                (Some(cm), Some(bm)) => {
                    preserves_dyn_and_coherent_phase_lock(
                        &cm,
                        &bm,
                        ctx.phase_coherence,
                        ctx.reg_coherent,
                    ) && (cm.tone_ltas_db < best_tilt
                        || (coherent
                            && cm.phase_lock_db.is_finite()
                            && (!best_phase.is_finite() || cm.phase_lock_db < best_phase - 0.5)
                            && cm.tone_ltas_db
                                <= best_tilt.max(TIER_LTAS_TILT_BUDGET_DB[tier_idx])))
                }
                _ => {
                    let emr_t =
                        eval_act_max_tilt_db(&emr.weights, &act_re, &act_im, &act_amps, dim);
                    let emr_q = eval_gram_quad_surrogate(
                        &emr.weights,
                        gram_sub,
                        rhs_sub,
                        tgt_energy_half,
                        dim,
                    );
                    emr_t < best_tilt && emr_q <= best_quad * 1.25 + 1.0e-12
                }
            };
            if accept {
                best_w = emr.weights;
                best_quad =
                    eval_gram_quad_surrogate(&best_w, gram_sub, rhs_sub, tgt_energy_half, dim);
                best_uatt = emr_u;
                best_tilt = emr_u.map_or_else(
                    || eval_act_max_tilt_db(&best_w, &act_re, &act_im, &act_amps, dim),
                    |cm| cm.tone_ltas_db,
                );
                best_phase = emr_u.map_or(f64::INFINITY, |cm| cm.phase_lock_db);
                best_stop_pwr = emr_stop_pwr;
            }
        }
    }

    let kkt_target = TIER_LTAS_POLISH_TARGET_DB[tier_idx];
    let over_budget = best_tilt > TIER_LTAS_TILT_BUDGET_DB[tier_idx];
    if n_act >= 2
        && best_tilt > kkt_target
        && let Ok(kkt) = solve_ltas_newton_kkt(
            dim,
            n_act,
            gram_sub,
            rhs_sub,
            &act_rows,
            &act_amps,
            LtasKktConfig {
                ridge: scalar_ridge.max(MIN_RIDGE_ABS_FLOOR),
                max_outer_iters: 8,
                max_tilt_db: if over_budget {
                    TIER_LTAS_TILT_BUDGET_DB[tier_idx]
                } else {
                    kkt_target
                },
                penalty_rho: 2.0,
            },
        )
        && within_6db(&kkt.weights)
    {
        let kkt_stop_pwr = eval_stopband_power(&kkt.weights);
        let stop_ok = stop_indices.is_empty() || kkt_stop_pwr <= best_stop_pwr * 1.05 + 1.0e-12;
        if stop_ok {
            let kkt_u = eval_cand_uatt(ctx, &kkt.weights);
            let accept = match (kkt_u, base_uatt) {
                (Some(cm), Some(bm)) => {
                    preserves_dyn_and_coherent_phase_lock(
                        &cm,
                        &bm,
                        ctx.phase_coherence,
                        ctx.reg_coherent,
                    ) && cm.tone_ltas_db < best_tilt
                }
                _ => {
                    let kkt_t =
                        eval_act_max_tilt_db(&kkt.weights, &act_re, &act_im, &act_amps, dim);
                    let kkt_q = eval_gram_quad_surrogate(
                        &kkt.weights,
                        gram_sub,
                        rhs_sub,
                        tgt_energy_half,
                        dim,
                    );
                    let slack = if over_budget {
                        best_quad * 0.5 + 1.0e-12
                    } else {
                        best_quad * 0.08 + 1.0e-12
                    };
                    kkt_t < best_tilt && kkt_q <= best_quad + slack
                }
            };
            if accept {
                best_w = kkt.weights;
                best_quad =
                    eval_gram_quad_surrogate(&best_w, gram_sub, rhs_sub, tgt_energy_half, dim);
                best_uatt = kkt_u;
                best_tilt = kkt_u.map_or_else(
                    || eval_act_max_tilt_db(&best_w, &act_re, &act_im, &act_amps, dim),
                    |cm| cm.tone_ltas_db,
                );
                best_phase = kkt_u.map_or(f64::INFINITY, |cm| cm.phase_lock_db);
            }
        }
    }

    if let (Some(raw_post), Some(erb_cell)) = (ctx.raw_target_post, ctx.erb_cache)
        && raw_post.len() == ctx.tgts_post.len()
        && let Some((w_sqp, sqp_tilt)) = polish_weights_erb36_sqp_kkt(&ErbSqpParams {
            base_w: &best_w,
            gram_sub,
            rhs_sub,
            lambda_diag: &lambda_diag,
            feats_post: ctx.feats_post,
            tgts_post: ctx.tgts_post,
            raw_target_post: raw_post,
            erb_cache: erb_cell,
            phase_coherence: ctx.phase_coherence,
            reg_coherent: ctx.reg_coherent,
            sr_hz: ctx.sr_hz,
            ro_pole_48k: ctx.ro_pole_48k,
            fir_check,
            budget_db: TIER_LTAS_TILT_BUDGET_DB[tier_idx],
            polish_target_db: kkt_target,
        })
    {
        best_w = w_sqp;
        best_quad = eval_gram_quad_surrogate(&best_w, gram_sub, rhs_sub, tgt_energy_half, dim);
        best_uatt = eval_cand_uatt(ctx, &best_w);
        best_tilt = best_uatt.map_or(sqp_tilt, |cm| cm.tone_ltas_db);
        best_phase = best_uatt.map_or(best_phase, |cm| cm.phase_lock_db);
    }
    let _ = best_phase;

    let mut fallback = snap_weights_direct(&best_w, &col_specs);
    if base_within_6db && !within_6db(&fallback) {
        let (b0, b1) = (fallback[0], fallback[1]);
        for &scale_k in &[0.98_f64, 0.90, 0.75, 0.5, 0.0] {
            let mags =
                evaluate_readout_spectral_magnitudes(&[b0, b1], ctx.ro_pole_48k, ctx.sr_hz, 16);
            let peak = mags.iter().copied().fold(0.0_f64, f64::max);
            let adj = if peak > MAX_GAIN_6DB_LIN && peak.is_finite() {
                scale_k * (MAX_GAIN_6DB_LIN / peak)
            } else {
                scale_k
            };
            fallback[0] = snap_fp16_val(b0 * adj, -8.0, 8.0);
            fallback[1] = snap_fp16_val(b1 * adj, -8.0, 8.0);
            if within_6db(&fallback) {
                break;
            }
        }
        if !within_6db(&fallback) {
            for &scale_all in &[0.98_f64, 0.90, 0.75, 0.5, 0.25, 0.0] {
                let scaled: Vec<f64> = best_w.iter().map(|&v| v * scale_all).collect();
                fallback = snap_weights_direct(&scaled, &col_specs);
                if within_6db(&fallback) {
                    break;
                }
            }
        }
    }

    let snapped = snap_weights_gram_coordinate(&best_w, gram_sub, &lambda_diag, &col_specs);
    let tilt_budget = if best_tilt <= TIER_LTAS_TILT_BUDGET_DB[tier_idx] {
        (best_tilt + 0.05).min(TIER_LTAS_TILT_BUDGET_DB[tier_idx])
    } else {
        best_tilt + 0.05
    };
    if snapped.iter().all(|v| v.is_finite()) && (!base_within_6db || within_6db(&snapped)) {
        if let Some(bm) = best_uatt {
            let snap_m = eval_cand_uatt(ctx, &snapped);
            let fb_m = eval_cand_uatt(ctx, &fallback);
            if let Some(sm) = snap_m
                && preserves_dyn_and_coherent_phase_lock(
                    &sm,
                    &bm,
                    ctx.phase_coherence,
                    ctx.reg_coherent,
                )
            {
                let fb_tilt = fb_m.map_or(f64::INFINITY, |fm| fm.tone_ltas_db);
                if sm.tone_ltas_db <= tilt_budget || sm.tone_ltas_db <= fb_tilt + 0.01 {
                    return snapped;
                }
                if n_act >= 2
                    && let Some(resnapped) = try_damped_kkt_resnap(
                        &KktResnapCtx {
                            ctx,
                            scalar_ridge,
                            tier_idx,
                            dim,
                            n_act,
                            gram_sub,
                            rhs_sub,
                            act_rows: &act_rows,
                            act_amps: &act_amps,
                            act_re: &act_re,
                            act_im: &act_im,
                            lambda_diag: &lambda_diag,
                            col_specs: &col_specs,
                            base_uatt: Some(&bm),
                            best_quad,
                            tgt_energy_half,
                            tilt_budget,
                            base_within_6db,
                        },
                        sm.tone_ltas_db,
                        fb_tilt,
                    )
                {
                    return resnapped;
                }
            }
            return fallback;
        }
        let snap_tilt = eval_act_max_tilt_db(&snapped, &act_re, &act_im, &act_amps, dim);
        let snap_quad = eval_gram_quad_surrogate(&snapped, gram_sub, rhs_sub, tgt_energy_half, dim);
        let fb_quad = eval_gram_quad_surrogate(&fallback, gram_sub, rhs_sub, tgt_energy_half, dim);
        if snap_tilt <= tilt_budget
            && snap_quad <= best_quad * 1.15 + 1.0e-12
            && snap_quad <= fb_quad * 1.05 + 1.0e-12
        {
            return snapped;
        }
        if n_act >= 2 && snap_tilt > tilt_budget {
            let fallback_tilt = eval_act_max_tilt_db(&fallback, &act_re, &act_im, &act_amps, dim);
            let resnap_ctx = KktResnapCtx {
                ctx,
                scalar_ridge,
                tier_idx,
                dim,
                n_act,
                gram_sub,
                rhs_sub,
                act_rows: &act_rows,
                act_amps: &act_amps,
                act_re: &act_re,
                act_im: &act_im,
                lambda_diag: &lambda_diag,
                col_specs: &col_specs,
                base_uatt: None,
                best_quad,
                tgt_energy_half,
                tilt_budget,
                base_within_6db,
            };
            if let Some(resnapped) = try_damped_kkt_resnap(&resnap_ctx, snap_tilt, fallback_tilt) {
                return resnapped;
            }
        }
    }

    fallback
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::varpro::assemble_ozaki_normal_equations;
    use crate::runner::TrainRunner;

    #[test]
    fn test_post_snap_damped_kkt_resnap_short_circuit_and_budget_guards() {
        let m = 512_usize;
        let dim = 250_usize;
        let sr = 48_000.0_f64;
        let runner = TrainRunner::cpu();
        let mut feats = vec![0.0_f32; dim * m];
        let mut tgts = vec![0.0_f32; m];
        for t in 0..m {
            let th = core::f64::consts::TAU * (t as f64) / sr;
            let s_low = (th * 125.0).sin() + 0.6 * (th * 500.0).cos();
            let s_hi = (th * 2_500.0).sin() + 0.5 * (th * 6_300.0).cos();
            let f0 = (0.5 * s_low + 0.05 * s_hi) as f32;
            let f1 = (0.04 * s_low + 0.45 * s_hi) as f32;
            feats[t] = f0;
            feats[m + t] = f1;
            for c in 2..dim {
                feats[c * m + t] = if t >= (c % 8) {
                    0.02 * feats[(c % 2) * m + (t - (c % 8))]
                } else {
                    0.0
                };
            }
            tgts[t] = (1.800_7 * f64::from(f0) - 0.900_6 * f64::from(f1)) as f32;
        }
        let (gram, rhs_v) =
            assemble_ozaki_normal_equations(&runner, &feats, &tgts, m, dim, 1, false).unwrap();
        let rhs: Vec<f64> = rhs_v.into_iter().map(|v| v[0]).collect();

        // Fast short-circuit returns exact fp16/f32 snap when G_ERB already clears TIER_LTAS_TILT_BUDGET_DB.
        let raw64: Vec<f64> = tgts.iter().map(|&v| f64::from(v)).collect();
        let erb = RefCell::new(UattCertTargetCache::new(&raw64, &raw64, &raw64, sr, 0.0).unwrap());
        let mut exact_w = vec![0.0_f64; dim];
        exact_w[0] = 1.800_7;
        exact_w[1] = -0.900_6;
        let ctx_fast = ChannelSpectralCtx {
            gram: &gram,
            rhs: &rhs,
            feats_post: &feats,
            tgts_post: &tgts,
            raw_target_post: Some(&tgts),
            erb_cache: Some(&erb),
            phase_coherence: 1.0,
            reg_coherent: [true; 3],
            sr_hz: sr,
            ro_pole_48k: 0.0,
            active_fir_taps: 128,
            pre_conv_u_gain: 0.0,
            emit_prefix_overrides: true,
            used_rel: 1.0e-5,
        };
        let fast_out = refine_channel_tier_emr_and_ltas_kkt(&exact_w, dim, 0, &ctx_fast);
        assert_eq!(fast_out.len(), dim);
        assert!(within_6db_and_bounds(&fast_out, 0.0, sr, 8.0));

        // Skewed weights trigger EMR + KKT + damped resnap cleanly without Welch33 or MSE gates.
        let mut skewed = vec![0.0_f64; dim];
        skewed[0] = 1.92;
        skewed[1] = -0.82;
        let ctx = ChannelSpectralCtx {
            raw_target_post: None,
            erb_cache: None,
            ..ctx_fast
        };
        let refined = refine_channel_tier_emr_and_ltas_kkt(&skewed, dim, 3, &ctx);
        assert_eq!(refined.len(), dim);
        assert!(refined.iter().all(|v| v.is_finite()));
        assert!(within_6db_and_bounds(&refined, 0.0, sr, 8.0));

        let col_specs = build_tier_col_wire_specs(3, 128, true);
        let lambda_diag = vec![1.0e-5; dim];
        let act_rows = vec![1.0_f64; 2 * dim];
        let act_re = act_rows.clone();
        let act_im = vec![0.0_f64; 2 * dim];
        let act_amps = vec![1.0_f64; 2];
        let mut p_test = KktResnapCtx {
            ctx: &ctx,
            scalar_ridge: 1.0e-5,
            tier_idx: 3,
            dim,
            n_act: 2,
            gram_sub: &gram,
            rhs_sub: &rhs,
            act_rows: &act_rows,
            act_amps: &act_amps,
            act_re: &act_re,
            act_im: &act_im,
            lambda_diag: &lambda_diag,
            col_specs: &col_specs,
            base_uatt: None,
            best_quad: 0.0,
            tgt_energy_half: 0.0,
            tilt_budget: 0.15,
            base_within_6db: true,
        };
        let accepted = try_damped_kkt_resnap(&p_test, 5.0, 5.0)
            .expect("expected valid damped KKT resnap within quad budget");
        assert!(within_6db_and_bounds(&accepted, 0.0, sr, 8.0));

        p_test.best_quad = -1.0e9;
        assert!(try_damped_kkt_resnap(&p_test, 5.0, 5.0).is_none());

        let rhs_nan = vec![f64::NAN; dim];
        p_test.best_quad = 0.0;
        p_test.rhs_sub = &rhs_nan;
        assert!(try_damped_kkt_resnap(&p_test, 5.0, 5.0).is_none());

        // UATT-guarded EMR + KKT + SQP + damped resnap path (`erb_cache: Some(&erb)`).
        let refined_uatt = refine_channel_tier_emr_and_ltas_kkt(&skewed, dim, 3, &ctx_fast);
        assert_eq!(refined_uatt.len(), dim);
        assert!(within_6db_and_bounds(&refined_uatt, 0.0, sr, 8.0));

        let base_m = eval_cand_uatt(&ctx_fast, &skewed).unwrap();
        let p_uatt = KktResnapCtx {
            ctx: &ctx_fast,
            base_uatt: Some(&base_m),
            tilt_budget: 5.0,
            ..p_test
        };
        let _ = try_damped_kkt_resnap(&p_uatt, 6.0, 6.0);
        let p_uatt_tight = KktResnapCtx {
            tilt_budget: 0.0,
            ..p_uatt
        };
        let _ = try_damped_kkt_resnap(&p_uatt_tight, 0.0, 0.0);

        // Trigger `base_within_6db && !within_6db(&fallback)` fp16 boundary scaling (`1.99526`).
        let mut edge_6db = vec![0.0_f64; dim];
        edge_6db[0] = MAX_GAIN_6DB_LIN - 1.0e-5;
        let scaled_out = refine_channel_tier_emr_and_ltas_kkt(&edge_6db, dim, 3, &ctx);
        assert!(within_6db_and_bounds(&scaled_out, 0.0, sr, 8.0));
    }
}
