//! Single-tier constructive boosting stage (`find_top_erb_residual_peaks`, `K <= 4` deterministic
//! `0-ULP` parallel candidate evaluation via `runner::parallel`, Empirical-Fisher `L-BFGS` +
//! wire-snapped `STE` polish, and JND-guarded `is_uatt_pair_monotone` acceptance; `ADR-0030`,
//! `ref[train.pipeline.joint-qat-monotone-and-stat]`).

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::losses::fft::Radix2FftPlan;
use crate::perceptual::erblet::{N_ERB_BANDS, erb_to_hz};
use crate::perceptual::loss::{UattLossConfig, UattLossEvaluator, UattLossWeights};
use crate::perceptual::uatt::{UattEvaluator, UattTierSummary, is_uatt_pair_monotone};
use crate::runner::parallel::{ParallelRunnerConfig, deterministic_map_ordered};
use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_chunked_bptt, eval_v5_model_forward};
use crate::solver::model::{SonaV5ModelF64, SonaV5StripF64, StereoTrainingPairs};
use crate::solver::varpro::{
    VarProConfig, extract_v5_basis_matrix_1x, solve_alternating_monic_varpro, tier_basis_dim,
};
use crate::solver::vector_fit::hz_to_erb;

use super::params::{
    EmpiricalFisherLbfgs, TierParamMask, pack_tier_grads, pack_tier_params, unpack_tier_params,
};
use super::wire_snap::{
    enforce_lower_tier_lock, snap_tier_to_exact_wire, tier_new_strip_range, zero_init_additive_tier,
};

/// Finds the top `4` ERB-band spectral peak frequencies (Hz) of the exact wire residual
/// $r_t = y - \hat{y}_{t-1,\text{wire}}$ to seed new strips' `L_0` pre-filters cleanly.
#[must_use]
pub fn find_top_erb_residual_peaks(
    res_l: &[f64],
    res_r: &[f64],
    sample_rate_hz: f64,
    warmup: usize,
) -> [f64; 4] {
    let fallback = [220.0_f64, 720.0, 2_100.0, 5_400.0];
    let n_total = res_l.len().min(res_r.len());
    let w_start = warmup.min(n_total);
    let n_act = n_total.saturating_sub(w_start);
    if n_act < 64 {
        return fallback;
    }
    let n_fft = n_act.next_power_of_two().clamp(256, 16_384);
    let Ok(plan) = Radix2FftPlan::new(n_fft) else {
        return fallback;
    };
    let len_use = n_act.min(n_fft);
    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    re[..len_use].copy_from_slice(&res_l[w_start..w_start + len_use]);
    im[..len_use].copy_from_slice(&res_r[w_start..w_start + len_use]);
    plan.fft_in_place(&mut re, &mut im);

    let df = sample_rate_hz / (n_fft as f64);
    let f_hi = 16_000.0_f64.min(0.45 * sample_rate_hz);
    let erb_lo = hz_to_erb(50.0);
    let erb_hi = hz_to_erb(f_hi.max(1_000.0));
    let erb_step = (erb_hi - erb_lo) / ((N_ERB_BANDS - 1) as f64);
    let mut band_e = [0.0_f64; N_ERB_BANDS];
    let half = n_fft / 2;
    for k in 1..half {
        let f = (k as f64) * df;
        if f < 40.0 || f > f_hi {
            continue;
        }
        let km = n_fft - k;
        let xl_r = 0.5 * (re[k] + re[km]);
        let xl_i = 0.5 * (im[k] - im[km]);
        let xr_r = 0.5 * (im[k] + im[km]);
        let xr_i = 0.5 * (re[km] - re[k]);
        let p = xl_r * xl_r + xl_i * xl_i + xr_r * xr_r + xr_i * xr_i;
        let b = (((hz_to_erb(f) - erb_lo) / erb_step).round() as isize)
            .clamp(0, (N_ERB_BANDS - 1) as isize) as usize;
        band_e[b] += p;
    }

    let mut ranked: Vec<(usize, f64)> = band_e.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Greedily pick 4 well-separated ERB peaks (>= 3 ERB bands apart).
    let mut chosen: Vec<usize> = Vec::with_capacity(4);
    for (b, e) in ranked {
        if e <= 0.0 {
            continue;
        }
        if chosen.iter().all(|&cb| cb.abs_diff(b) >= 3) {
            chosen.push(b);
            if chosen.len() == 4 {
                break;
            }
        }
    }
    let mut out = fallback;
    for (i, &b) in chosen.iter().enumerate() {
        let fc = erb_to_hz(erb_lo + (b as f64) * erb_step).clamp(60.0, f_hi);
        out[i] = fc;
    }
    out
}

/// Initializes a strip's `L_0..L_4`, `M`, `D`, `S` parameters around target peak frequency `fc_hz`
/// and drive profile `seed_idx`, with exact **`w_ro_lr = 0`** (`0.000 dB` step-0 identity).
pub(super) fn seed_strip_at_erb_peak(
    strip: &mut SonaV5StripF64,
    fc_hz: f64,
    seed_idx: usize,
    sample_rate_hz: f64,
) {
    *strip = SonaV5StripF64::identity();
    let max_fc = (0.42 * sample_rate_hz).max(2_000.0);
    let ratios = [0.5_f64, 1.0, 1.85, 3.2];
    let drive_profiles = [
        [1.25_f64, 2.10, 0.85, 1.60],
        [2.60, 3.40, 1.40, 2.20],
        [0.55, 0.90, 0.40, 0.70],
        [1.80, 1.40, 2.80, 1.10],
    ];
    let lin_profiles = [
        [0.45_f64, 0.25, 0.65, 0.35],
        [0.15, 0.10, 0.35, 0.20],
        [0.75, 0.60, 0.85, 0.70],
        [0.30, 0.50, 0.20, 0.40],
    ];
    let dp = drive_profiles[seed_idx % drive_profiles.len()];
    let lp = lin_profiles[seed_idx % lin_profiles.len()];
    let g_even_sign = if seed_idx.is_multiple_of(2) {
        0.04
    } else {
        -0.04
    };

    strip.w_in_mid = [0.75, 0.60, 0.50, 0.40];
    strip.w_in_side = [0.75, 0.60, 0.50, 0.40];
    for stage in 0..5 {
        for l in 0..4 {
            let f = (fc_hz * ratios[l] * (1.0 + 0.12 * (stage as f64))).clamp(45.0, max_fc);
            strip.stages_l[stage].log2_fc_hz[l] = f.log2();
            strip.stages_l[stage].k[l] = 0.72 + 0.15 * (l as f64);
            if stage < 4 {
                strip.stages_l[stage].c_u[l] = 0.70;
                strip.stages_l[stage].c_lp[l] = 0.25;
                strip.stages_l[stage].c_bp[l] = 0.15;
            }
        }
    }
    for c in 0..4 {
        let stage_scale = if c == 0 { 1.0 } else { 0.65 };
        for l in 0..4 {
            strip.stages_s[c].drive[l] = dp[l] * stage_scale;
            strip.stages_s[c].g_even[l] = if c == 0 { g_even_sign } else { 0.0 };
            strip.stages_s[c].wf_mix[l] = 0.0;
            strip.stages_s[c].lin_mix[l] = lp[l];
        }
    }
    // Strictly zero readout at step 0 (`0.000 dB` exact parity with tier t - 1).
    strip.w_ro_lr = [[0.0; 24]; 2];
}

/// Context passed into single-candidate Empirical-Fisher `L-BFGS` + STE wire polish.
pub(super) struct TierCandidateCtx<'a> {
    pub locked_base: &'a SonaV5ModelF64,
    pub dry_guide: &'a [f64],
    pub dry_l: &'a [f64],
    pub dry_r: &'a [f64],
    pub target_l: &'a [f64],
    pub target_r: &'a [f64],
    pub eval_cfg: SonaV5EvalConfig,
    pub warmup: usize,
    pub is_stereo: bool,
    pub opt_acoustic: bool,
    pub lbfgs_steps: usize,
    pub ste_polish_steps: usize,
    pub ridge_rel: f64,
    pub mean_gamma_phase_sq: f64,
}

/// Evaluates one candidate seed for `tier`, returning the wire-snapped model and its `UattTierSummary`.
pub(super) fn optimize_single_tier_candidate(
    mut cand: SonaV5ModelF64,
    ctx: &TierCandidateCtx<'_>,
    uatt_eval: &UattEvaluator,
) -> Result<(SonaV5ModelF64, UattTierSummary), TrainError> {
    let tier = ctx.eval_cfg.tier;
    let unlock_col = match tier {
        Tier::Lite => 0,
        Tier::Full => tier_basis_dim(Tier::Lite),
        Tier::Pro => tier_basis_dim(Tier::Full),
        Tier::Ultra => tier_basis_dim(Tier::Pro),
    };

    // 1. Immediate closed-form Zone/ERB VarPro readout projection on newly unlocked columns.
    let phi0 = extract_v5_basis_matrix_1x(&cand, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)?;
    let vp_cfg = VarProConfig {
        warmup_frames: ctx.warmup,
        ridge_rel: ctx.ridge_rel,
        mean_gamma_phase_sq: ctx.mean_gamma_phase_sq,
        alternating_rounds: 1,
        gauss_seidel_polish: true,
        unlock_from_col: unlock_col,
    };
    let _ = solve_alternating_monic_varpro(
        &mut cand,
        &phi0,
        StereoTrainingPairs {
            in_l: ctx.dry_l,
            in_r: ctx.dry_r,
            target_l: ctx.target_l,
            target_r: ctx.target_r,
        },
        &ctx.eval_cfg,
        &vp_cfg,
        false,
    )?;
    enforce_lower_tier_lock(&mut cand, ctx.locked_base, tier);

    // 2. Empirical-Fisher L-BFGS minimizing coherence-gated 8-Domain UATT perceptual objective
    //    (w_mse = 0.0 per ref[train.pipeline.control-projection-fit]), followed by STE fp16 polish.
    let loss_cfg = UattLossConfig {
        sample_rate_hz: ctx.eval_cfg.sample_rate_hz,
        warmup: ctx.warmup,
        is_stereo: ctx.is_stereo,
        ..UattLossConfig::default()
    };
    let mut loss_eval =
        UattLossEvaluator::new(ctx.dry_guide, ctx.target_l, ctx.target_r, loss_cfg)?;
    let loss_weights = UattLossWeights {
        w_mse: 0.0,
        w_phase_lock: if ctx.mean_gamma_phase_sq > 0.15 {
            1.0
        } else {
            0.0
        },
        w_ltas_erb: 1.5,
        w_harm_fine: 0.6,
        w_dyn_env: 0.5,
        w_rba: 0.4,
        w_stereo: if ctx.is_stereo { 0.4 } else { 0.0 },
        w_skew_5view: 0.15,
        ..UattLossWeights::zero()
    };

    let mask = TierParamMask {
        tier,
        is_stereo: ctx.is_stereo,
        opt_acoustic: ctx.opt_acoustic,
    };
    let (mut x, lo, hi) = pack_tier_params(&cand, mask);
    let dim = x.len();
    let n = ctx.target_l.len();
    let mut gl_buf = vec![0.0_f64; n];
    let mut gr_buf = vec![0.0_f64; n];

    let total_steps = ctx.lbfgs_steps + ctx.ste_polish_steps;
    if dim > 0 && total_steps > 0 {
        let template = cand.clone();
        let eval_fwd = |x_vec: &[f64],
                        ste_snap: bool|
         -> Result<(SonaV5ModelF64, Vec<f64>, Vec<f64>), TrainError> {
            let mut m_tmp = template.clone();
            unpack_tier_params(&mut m_tmp, mask, x_vec);
            enforce_lower_tier_lock(&mut m_tmp, ctx.locked_base, tier);
            if ste_snap {
                snap_tier_to_exact_wire(&mut m_tmp, tier)?;
            }
            let fwd = eval_v5_model_forward(&m_tmp, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)?;
            Ok((m_tmp, fwd.out_l, fwd.out_r))
        };

        let eval_grad_from_fwd = |m_tmp: &SonaV5ModelF64,
                                  out_l: &[f64],
                                  out_r: &[f64],
                                  loss_ev: &mut UattLossEvaluator,
                                  gl: &mut [f64],
                                  gr: &mut [f64]|
         -> Result<(f64, Vec<f64>), TrainError> {
            let bd = loss_ev.eval_and_adjoint(out_l, out_r, &loss_weights, Some(gl), Some(gr))?;
            let bptt =
                eval_v5_model_chunked_bptt(m_tmp, ctx.dry_l, ctx.dry_r, gl, gr, &ctx.eval_cfg)?;
            let grad = pack_tier_grads(m_tmp, &bptt.grads, mask);
            Ok((bd.total, grad))
        };

        let mut opt = EmpiricalFisherLbfgs::new(dim);
        let (m0, ol0, or0) = eval_fwd(&x, false)?;
        let (mut cur_loss, mut cur_grad) =
            eval_grad_from_fwd(&m0, &ol0, &or0, &mut loss_eval, &mut gl_buf, &mut gr_buf)?;
        let mut best_x = x.clone();
        let mut best_loss = cur_loss;

        for step in 0..total_steps {
            let ste = step >= ctx.lbfgs_steps;
            let dir = opt.compute_direction(&cur_grad);
            let mut alpha = if ste { 0.35 } else { 1.0 };
            let mut accepted = false;
            let mut x_next = vec![0.0_f64; dim];
            for _ls in 0..5 {
                for k in 0..dim {
                    x_next[k] = (x[k] + alpha * dir[k]).clamp(lo[k], hi[k]);
                }
                let (m_tr, ol_tr, or_tr) = eval_fwd(&x_next, ste)?;
                let trial = loss_eval
                    .eval_and_adjoint(&ol_tr, &or_tr, &loss_weights, None, None)?
                    .total;
                if trial.is_finite() && trial < cur_loss {
                    let (new_loss, new_grad) = eval_grad_from_fwd(
                        &m_tr,
                        &ol_tr,
                        &or_tr,
                        &mut loss_eval,
                        &mut gl_buf,
                        &mut gr_buf,
                    )?;
                    let s_vec: Vec<f64> = (0..dim).map(|k| x_next[k] - x[k]).collect();
                    let y_vec: Vec<f64> = (0..dim).map(|k| new_grad[k] - cur_grad[k]).collect();
                    opt.record_curvature(s_vec, y_vec);
                    x = x_next;
                    cur_loss = new_loss;
                    cur_grad = new_grad;
                    if cur_loss < best_loss {
                        best_loss = cur_loss;
                        best_x = x.clone();
                    }
                    accepted = true;
                    break;
                }
                alpha *= 0.35;
            }
            if !accepted {
                // Re-project linear readouts via exact VarPro and break if stalled.
                unpack_tier_params(&mut cand, mask, &best_x);
                enforce_lower_tier_lock(&mut cand, ctx.locked_base, tier);
                let phi_p = extract_v5_basis_matrix_1x(&cand, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)?;
                let _ = solve_alternating_monic_varpro(
                    &mut cand,
                    &phi_p,
                    StereoTrainingPairs {
                        in_l: ctx.dry_l,
                        in_r: ctx.dry_r,
                        target_l: ctx.target_l,
                        target_r: ctx.target_r,
                    },
                    &ctx.eval_cfg,
                    &vp_cfg,
                    false,
                )?;
                enforce_lower_tier_lock(&mut cand, ctx.locked_base, tier);
                let (x_proj, _, _) = pack_tier_params(&cand, mask);
                let (m_pr, ol_pr, or_pr) = eval_fwd(&x_proj, ste)?;
                let proj_loss = loss_eval
                    .eval_and_adjoint(&ol_pr, &or_pr, &loss_weights, None, None)?
                    .total;
                if proj_loss.is_finite() && proj_loss < best_loss {
                    best_loss = proj_loss;
                    best_x = x_proj.clone();
                    x = x_proj;
                    let (nl, ng) = eval_grad_from_fwd(
                        &m_pr,
                        &ol_pr,
                        &or_pr,
                        &mut loss_eval,
                        &mut gl_buf,
                        &mut gr_buf,
                    )?;
                    cur_loss = nl;
                    cur_grad = ng;
                } else {
                    break;
                }
            }
        }
        unpack_tier_params(&mut cand, mask, &best_x);
        enforce_lower_tier_lock(&mut cand, ctx.locked_base, tier);
    }

    // 3. Final closed-form VarPro readout lock + exact wire-snap + UattSummary evaluation.
    let mut cand_vp = cand.clone();
    let phi_fin = extract_v5_basis_matrix_1x(&cand_vp, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)?;
    let _ = solve_alternating_monic_varpro(
        &mut cand_vp,
        &phi_fin,
        StereoTrainingPairs {
            in_l: ctx.dry_l,
            in_r: ctx.dry_r,
            target_l: ctx.target_l,
            target_r: ctx.target_r,
        },
        &ctx.eval_cfg,
        &vp_cfg,
        false,
    )?;
    enforce_lower_tier_lock(&mut cand_vp, ctx.locked_base, tier);
    snap_tier_to_exact_wire(&mut cand, tier)?;
    snap_tier_to_exact_wire(&mut cand_vp, tier)?;

    let fwd_a = eval_v5_model_forward(&cand, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)?;
    let sum_a = uatt_eval.evaluate(tier, &fwd_a.out_l, &fwd_a.out_r, false)?;
    let fwd_b = eval_v5_model_forward(&cand_vp, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)?;
    let sum_b = uatt_eval.evaluate(tier, &fwd_b.out_l, &fwd_b.out_r, false)?;

    if sum_b.composite_score(ctx.is_stereo, false) < sum_a.composite_score(ctx.is_stereo, false) {
        Ok((cand_vp, sum_b))
    } else {
        Ok((cand, sum_a))
    }
}

/// Evaluates `K <= 4` residual-seeded candidates in parallel with exact `0-ULP` `1`-thread ==
/// `N`-thread parity via [`deterministic_map_ordered`], returning the best JND-monotone wire-snapped
/// model and summary (or exact zero-delta fallback if no candidate improves monotonically).
pub(super) fn run_incremental_tier_stage(
    prev_summary: &UattTierSummary,
    res_l: &[f64],
    res_r: &[f64],
    ctx: &TierCandidateCtx<'_>,
    uatt_eval: &UattEvaluator,
    num_candidates: usize,
    parallel_cfg: ParallelRunnerConfig,
) -> Result<(SonaV5ModelF64, UattTierSummary), TrainError> {
    let locked_base = ctx.locked_base;
    let tier = ctx.eval_cfg.tier;
    let k_cand = num_candidates.clamp(1, 4);
    let peaks = find_top_erb_residual_peaks(res_l, res_r, ctx.eval_cfg.sample_rate_hz, ctx.warmup);
    let new_strips = tier_new_strip_range(tier);

    // Step-0 exact zero-delta baseline (guaranteed 0.000000 dB / 0-ULP parity with tier t - 1).
    let mut zero_fallback = locked_base.clone();
    zero_init_additive_tier(&mut zero_fallback, tier);
    snap_tier_to_exact_wire(&mut zero_fallback, tier)?;
    let fwd_zero = eval_v5_model_forward(&zero_fallback, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)?;
    let sum_zero = uatt_eval.evaluate(tier, &fwd_zero.out_l, &fwd_zero.out_r, false)?;

    // Build K <= 4 deterministic candidates targeting distinct ERB residual peaks.
    let results = deterministic_map_ordered(k_cand, parallel_cfg, |c_idx| {
        let mut cand = zero_fallback.clone();
        for (local_i, s) in new_strips.clone().enumerate() {
            let peak_fc = peaks[(c_idx + local_i) % peaks.len()];
            seed_strip_at_erb_peak(
                &mut cand.strips[s],
                peak_fc,
                c_idx + local_i,
                ctx.eval_cfg.sample_rate_hz,
            );
        }
        optimize_single_tier_candidate(cand, ctx, uatt_eval)
    })?;

    let mut best_model = zero_fallback;
    let mut best_summary = sum_zero;
    for (m, s) in results {
        if is_uatt_pair_monotone(prev_summary, &s)
            && s.composite_score(ctx.is_stereo, false) + 1.0e-6
                < best_summary.composite_score(ctx.is_stereo, false)
        {
            best_model = m;
            best_summary = s;
        }
    }
    enforce_lower_tier_lock(&mut best_model, locked_base, tier);
    Ok((best_model, best_summary))
}
