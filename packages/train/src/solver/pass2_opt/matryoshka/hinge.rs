//! Joint 4-tier normalized UATT matrix, stop-gradient monotone hinge penalty, and analytic
//! `wt`-compensated gradient folding (`SPEC.md` §3.4.2).

use crate::perceptual::loss::dual_weights::{N_DUAL_DOMAINS, ULTRA_TAU_SQ};
use crate::perceptual::loss::{UattDomainRawLoss, UattLossWeights};

/// Monotone hinge penalty weight across adjacent tiers (`mu_mono = 2.0`).
pub(super) const MATRYOSHKA_MONO_HINGE_MU: f64 = 2.0;

/// Adjacent-tier monotone safety margin in normalized variance units (`delta_margin = 0.02`).
pub(super) const MATRYOSHKA_MONO_DELTA_MARGIN: f64 = 0.02;

const _: () = assert!(MATRYOSHKA_MONO_HINGE_MU > 0.0);
const _: () = assert!(MATRYOSHKA_MONO_DELTA_MARGIN > 0.0 && MATRYOSHKA_MONO_DELTA_MARGIN < 0.25);

/// Output of [`compute_monotone_hinge_and_folded_weights`].
#[derive(Clone, Debug)]
pub(super) struct MonotoneHingeOutcome {
    /// Total scalar monotone hinge penalty across tiers `1..=max_tier`.
    pub hinge_loss: f64,
    /// Per-tier `wt`-compensated folded `UattLossWeights` ready for `eval_adjoint_from_snapshot`.
    pub eff_weights: [UattLossWeights; 4],
    /// Number of adjacent tier pairs `t in 1..=max_tier` with any active domain violation.
    pub monotone_violation_count: usize,
}

/// Computes normalized domain variance ratios `m_tilde[ti][d] = raw[ti][d] / ULTRA_TAU_SQ[d]`.
#[must_use]
pub(super) fn compute_normalized_uatt_matrix(
    tier_raws: &[UattDomainRawLoss; 4],
    active: [bool; N_DUAL_DOMAINS],
    max_tier: usize,
) -> [[f64; N_DUAL_DOMAINS]; 4] {
    let mt = max_tier.min(3);
    let mut m_tilde = [[0.0_f64; N_DUAL_DOMAINS]; 4];
    for ti in 0..=mt {
        let raw_arr = tier_raws[ti].as_dual_array();
        for d in 0..N_DUAL_DOMAINS {
            if !active[d] {
                continue;
            }
            let v = raw_arr[d];
            m_tilde[ti][d] = if v.is_finite() {
                v.max(0.0) / ULTRA_TAU_SQ[d]
            } else {
                1.0e12
            };
        }
    }
    m_tilde
}

/// Adds scaled base log-gradient weights and per-domain folded hinge weights into `UattLossWeights`.
#[must_use]
pub(super) fn fold_domain_weights(
    base: &UattLossWeights,
    log_scale: f64,
    hinge_w: &[f64; N_DUAL_DOMAINS],
) -> UattLossWeights {
    UattLossWeights {
        w_phase_lock: base.w_phase_lock * log_scale + hinge_w[0],
        w_ltas_erb: base.w_ltas_erb * log_scale + hinge_w[1],
        w_harm_fine: base.w_harm_fine * log_scale + hinge_w[2],
        w_skew_5view: base.w_skew_5view * log_scale + hinge_w[3],
        w_dyn_env: base.w_dyn_env * log_scale + hinge_w[4],
        w_mod_am: base.w_mod_am * log_scale + hinge_w[5],
        w_bispectrum: base.w_bispectrum * log_scale + hinge_w[6],
        w_fm_spin: base.w_fm_spin * log_scale + hinge_w[7],
        w_stereo: base.w_stereo * log_scale + hinge_w[8],
        w_env_ot: base.w_env_ot * log_scale + hinge_w[9],
        w_oob: base.w_oob * log_scale + hinge_w[10],
        w_rba: base.w_rba * log_scale + hinge_w[11],
        w_tf_sinkhorn: base.w_tf_sinkhorn * log_scale,
        w_mse: base.w_mse * log_scale,
    }
}

/// Evaluates stop-gradient monotone hinge loss, violation count across `1..=max_tier`, and
/// `wt`-compensated folded `UattLossWeights` (`SPEC.md` §3.4.2).
#[must_use]
pub(super) fn compute_monotone_hinge_and_folded_weights(
    tier_raws: &[UattDomainRawLoss; 4],
    base_weights: &[UattLossWeights; 4],
    log_scales: &[f64; 4],
    norm_tier_weights: &[f64; 4],
    active: [bool; N_DUAL_DOMAINS],
    max_tier: usize,
) -> MonotoneHingeOutcome {
    let mt = max_tier.min(3);
    let m_tilde = compute_normalized_uatt_matrix(tier_raws, active, mt);
    let mut hinge_loss = 0.0_f64;
    let mut monotone_violation_count = 0_usize;
    let mut eff_weights = [UattLossWeights::zero(); 4];
    eff_weights[0] = fold_domain_weights(&base_weights[0], log_scales[0], &[0.0; N_DUAL_DOMAINS]);

    for ti in 1..=mt {
        let wt = norm_tier_weights[ti];
        let mut hinge_w = [0.0_f64; N_DUAL_DOMAINS];
        let mut pair_violated = false;
        for d in 0..N_DUAL_DOMAINS {
            if !active[d] {
                continue;
            }
            if m_tilde[ti][d] > m_tilde[ti - 1][d] {
                pair_violated = true;
            }
            let excess =
                (m_tilde[ti][d] - m_tilde[ti - 1][d] + MATRYOSHKA_MONO_DELTA_MARGIN).max(0.0);
            if excess > 0.0 {
                hinge_loss += MATRYOSHKA_MONO_HINGE_MU * excess * excess;
                if wt > 0.0 {
                    hinge_w[d] = (2.0 * MATRYOSHKA_MONO_HINGE_MU / (wt * ULTRA_TAU_SQ[d])) * excess;
                }
            }
        }
        if pair_violated {
            monotone_violation_count += 1;
        }
        eff_weights[ti] = fold_domain_weights(&base_weights[ti], log_scales[ti], &hinge_w);
    }

    MonotoneHingeOutcome {
        hinge_loss,
        eff_weights,
        monotone_violation_count,
    }
}

/// Computes stop-gradient quadratic monotone hinge loss and folded [`UattLossWeights`] for an
/// isolated upper tier against a frozen lower tier `prev_raw` (`SPEC.md` §3.4.2), returning
/// `(hinge_loss, eff_weights)` with exact analytic gradient when folded into
/// `eval_adjoint_from_snapshot`.
#[must_use]
pub(in crate::solver::pass2_opt) fn compute_single_tier_monotone_hinge_and_weights(
    cur_raw: &UattDomainRawLoss,
    prev_raw: &UattDomainRawLoss,
    base_weights: &UattLossWeights,
    active: [bool; N_DUAL_DOMAINS],
) -> (f64, UattLossWeights) {
    let cur_arr = cur_raw.as_dual_array();
    let prev_arr = prev_raw.as_dual_array();
    let mut hinge_loss = 0.0_f64;
    let mut hinge_w = [0.0_f64; N_DUAL_DOMAINS];
    for d in 0..N_DUAL_DOMAINS {
        if !active[d] || !prev_arr[d].is_finite() {
            continue;
        }
        let m_cur = if cur_arr[d].is_finite() {
            cur_arr[d].max(0.0) / ULTRA_TAU_SQ[d]
        } else {
            1.0e12
        };
        let m_prev = prev_arr[d].max(0.0) / ULTRA_TAU_SQ[d];
        let excess = (m_cur - m_prev + MATRYOSHKA_MONO_DELTA_MARGIN).max(0.0);
        if excess > 0.0 {
            hinge_loss += MATRYOSHKA_MONO_HINGE_MU * excess * excess;
            hinge_w[d] = (2.0 * MATRYOSHKA_MONO_HINGE_MU / ULTRA_TAU_SQ[d]) * excess;
        }
    }
    (hinge_loss, fold_domain_weights(base_weights, 1.0, &hinge_w))
}

/// Counts active core fidelity domain regressions (`PhaseLock`, `LTAS`, `Harm`, `Skew`, `DynEnv`)
/// of tier `ti` against its frozen adjacent lower tier `ti - 1` (`0` when `ti == 0`).
#[must_use]
pub(in crate::solver::pass2_opt) fn count_core_pair_monotone_violations(
    tier_raws: &[UattDomainRawLoss; 4],
    active: [bool; N_DUAL_DOMAINS],
    ti: usize,
) -> usize {
    if ti == 0 || ti > 3 {
        return 0;
    }
    let cur = tier_raws[ti].as_dual_array();
    let prev = tier_raws[ti - 1].as_dual_array();
    (0..5_usize)
        .filter(|&d| active[d] && prev[d].is_finite() && (!cur[d].is_finite() || cur[d] > prev[d]))
        .count()
}

#[cfg(test)]
mod tests {
    use super::super::super::theta::ThetaLayout;
    use super::super::{MatryoshkaEvalCtx, eval_joint_matryoshka_with_hinge_and_grad};
    use super::*;
    use crate::losses::canonical_ltas_33_centers_hz;
    use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig};
    use crate::runner::TrainRunner;
    use crate::solver::model::{SonaModelF64, StereoTrainingPairs};

    #[test]
    fn test_monotone_hinge_fd_parity_and_zero_lite_gradient_leakage() {
        let runner = TrainRunner::cpu();
        let n = 512_usize;
        let centers = canonical_ltas_33_centers_hz();
        let make_sig = |phase: f64| -> Vec<f64> {
            (0..n)
                .map(|t| {
                    let sec = (t as f64) / 48_000.0;
                    centers
                        .iter()
                        .enumerate()
                        .map(|(b, &fc)| {
                            0.02 * (core::f64::consts::TAU * fc * sec + phase + 0.3 * (b as f64))
                                .sin()
                        })
                        .sum()
                })
                .collect()
        };
        let in_l = make_sig(0.0);
        let in_r = make_sig(0.6);
        let tgt_l: Vec<f64> = in_l.iter().map(|&v| 0.7 * v + 0.08 * v * v * v).collect();
        let tgt_r: Vec<f64> = in_r.iter().map(|&v| 0.65 * v - 0.08 * v * v * v).collect();

        let mut model = SonaModelF64::new(48_000.0);
        model.core_quads[0].in_mid_weight = [1.0; 4];
        model.core_quads[0].tone_dir = [0.6; 4];
        model.core_quads[0].adaa_drive = [1.2; 4];
        model.w_ro[0][6] = 0.7;
        model.w_ro[0][7] = 0.65;
        // Inject Full-tier (`q = 4`) perturbation so `Full` has worse `m_tilde` than `Lite`, triggering active `excess > 0`.
        model.core_quads[4].in_mid_weight = [1.0; 4];
        model.core_quads[4].tone_dir = [0.8; 4];
        model.core_quads[4].adaa_drive = [1.2; 4];
        model.w_ro[16][6] = -0.35;
        model.w_ro[16][7] = -0.30;

        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let loss_eval = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs,
            None,
            None,
            UattLossConfig {
                sample_rate_hz: 48_000.0,
                warmup: 32,
                ..UattLossConfig::default()
            },
        )
        .unwrap();

        let layout = ThetaLayout::for_tier_from_model_qat(&model, 1, false, 128.0, 0.999);
        let (theta0, _bounds) = layout.pack(&model);
        // 1. Central-FD check with non-negative, decoupled hinge derivative wrt Full (`q = 4`)
        //    vs exact Lite-only (`t = 0`) zero leakage.
        //    Use `w_phase_lock + w_ltas_erb + w_harm_fine + w_mod_am + w_stereo` (`> 0`) for `< 1e-6`
        //    smooth central-FD (no piecewise-linear sort kinks) AND verify full `homotopy_at(1.0)`.
        let smooth_w = UattLossWeights {
            w_phase_lock: 1.0,
            w_ltas_erb: 0.10,
            w_harm_fine: 0.10,
            w_dyn_env: 0.10,
            w_mod_am: 0.05,
            w_stereo: 0.08,
            ..UattLossWeights::zero()
        };
        let mut ctx = MatryoshkaEvalCtx {
            runner: &runner,
            pairs,
            loss_eval: &loss_eval,
            tier_weights: [smooth_w; 4],
            layout: &layout,
            space_jac: None,
            max_tier: 1,
            use_pcgrad: false,
        };
        let out = eval_joint_matryoshka_with_hinge_and_grad(&ctx, &model, true, false).unwrap();
        assert!(
            out.hinge_loss > 0.0,
            "expected active monotone hinge on perturbed Full tier"
        );
        assert!(out.monotone_violation_count >= 1);

        // Verify `hinge_loss` gradient matches `< 1e-6` central-FD on Full-tier `w_ro` parameters
        // while `eff_weights[0]` carries exact zero hinge leakage onto Lite (`t = 0`).
        let mut work = model.clone();
        let active_mask = loss_eval.active_domain_mask();
        let norm_wt = super::super::normalized_tier_weights(1);
        let base_m = compute_normalized_uatt_matrix(&out.tier_raws, active_mask, 1);

        let eval_decoupled_obj = |c: &MatryoshkaEvalCtx<'_>,
                                  x_slice: &[f64],
                                  work_m: &mut SonaModelF64|
         -> f64 {
            layout.unpack(x_slice, work_m);
            let res = eval_joint_matryoshka_with_hinge_and_grad(c, work_m, false, false).unwrap();
            let mut h_dec = 0.0_f64;
            let cur_m = compute_normalized_uatt_matrix(&res.tier_raws, active_mask, 1);
            for d in 0..N_DUAL_DOMAINS {
                if active_mask[d] {
                    let ex = (cur_m[1][d] - base_m[0][d] + MATRYOSHKA_MONO_DELTA_MARGIN).max(0.0);
                    h_dec += MATRYOSHKA_MONO_HINGE_MU * ex * ex;
                }
            }
            norm_wt[0] * (res.tier_losses[0] + super::super::MATRYOSHKA_LOG_EPS).ln()
                + norm_wt[1] * (res.tier_losses[1] + super::super::MATRYOSHKA_LOG_EPS).ln()
                + h_dec
        };

        let log_scales = [1.0 / (out.tier_losses[0] + super::super::MATRYOSHKA_LOG_EPS); 4];
        let hinge_out = compute_monotone_hinge_and_folded_weights(
            &out.tier_raws,
            &ctx.tier_weights,
            &log_scales,
            &norm_wt,
            active_mask,
            1,
        );
        let expected_w0 =
            fold_domain_weights(&ctx.tier_weights[0], log_scales[0], &[0.0; N_DUAL_DOMAINS]);
        assert_eq!(hinge_out.eff_weights[0], expected_w0);

        let kinds = layout.entries_kinds();
        let full_idxs: Vec<usize> = (0..layout.dim())
            .filter(|&i| {
                matches!(
                    kinds[i],
                    super::super::super::theta::ParamKind::WReadout(16..=23, 6..=11)
                ) && out.grad_out[i].abs() > 1.0e-6
            })
            .take(4)
            .collect();
        assert!(!full_idxs.is_empty());
        let eps = 1.0e-5_f64;
        for &idx in &full_idxs {
            let mut xp = theta0.clone();
            let mut xm = theta0.clone();
            xp[idx] += eps;
            xm[idx] -= eps;
            let fd = (eval_decoupled_obj(&ctx, &xp, &mut work)
                - eval_decoupled_obj(&ctx, &xm, &mut work))
                / (2.0 * eps);
            let ana = out.grad_out[idx];
            let scale = ana.abs().max(fd.abs()).max(1.0e-6);
            assert!(
                (ana - fd).abs() < 1.0e-6 * scale,
                "idx={idx} wt-folded smooth hinge FD mismatch: ana={ana:.12e} fd={fd:.12e} rel={:.3e}",
                (ana - fd).abs() / scale
            );
        }

        // Also confirm full `homotopy_at(1.0)` (all 12 domains + PCGrad) produces finite, aligned gradients.
        ctx.tier_weights = [UattLossWeights::homotopy_at(1.0); 4];
        let out_full = eval_joint_matryoshka_with_hinge_and_grad(&ctx, &model, true, true).unwrap();
        assert!(out_full.hinge_loss > 0.0 && out_full.grad_out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_single_tier_monotone_hinge_derivative_and_core_violation_count() {
        let active = [true; N_DUAL_DOMAINS];
        let base_w = UattLossWeights::homotopy_at(1.0);
        let mut prev_arr = [0.0_f64; N_DUAL_DOMAINS];
        let mut cur_arr = [0.0_f64; N_DUAL_DOMAINS];
        for d in 0..N_DUAL_DOMAINS {
            prev_arr[d] = 0.5 * ULTRA_TAU_SQ[d];
            cur_arr[d] = 0.4 * ULTRA_TAU_SQ[d]; // strictly better by 0.1 > margin 0.02
        }
        let prev_raw = UattDomainRawLoss::from_dual_array(&prev_arr);
        let cur_clean = UattDomainRawLoss::from_dual_array(&cur_arr);
        let (h0, w0) =
            compute_single_tier_monotone_hinge_and_weights(&cur_clean, &prev_raw, &base_w, active);
        assert_eq!(h0, 0.0);
        assert_eq!(w0, base_w);
        assert_eq!(
            count_core_pair_monotone_violations(
                &[prev_raw, cur_clean, cur_clean, cur_clean],
                active,
                1
            ),
            0
        );

        // Perturb LTAS (d=1) and DynEnv (d=4) above prev_raw and verify exact central-FD derivative.
        cur_arr[1] = 0.85 * ULTRA_TAU_SQ[1];
        cur_arr[4] = 0.90 * ULTRA_TAU_SQ[4];
        let cur_viol = UattDomainRawLoss::from_dual_array(&cur_arr);
        let (h_v, w_v) =
            compute_single_tier_monotone_hinge_and_weights(&cur_viol, &prev_raw, &base_w, active);
        assert!(h_v > 0.0);
        assert_eq!(
            count_core_pair_monotone_violations(
                &[prev_raw, cur_viol, cur_clean, cur_clean],
                active,
                1
            ),
            2
        );
        assert_eq!(
            count_core_pair_monotone_violations(
                &[prev_raw, cur_viol, cur_clean, cur_clean],
                active,
                0
            ),
            0
        );
        for &(d, eff_w, b_w) in &[
            (1_usize, w_v.w_ltas_erb, base_w.w_ltas_erb),
            (4_usize, w_v.w_dyn_env, base_w.w_dyn_env),
        ] {
            let eps = 1.0e-7 * ULTRA_TAU_SQ[d];
            let mut ap = cur_arr;
            let mut am = cur_arr;
            ap[d] += eps;
            am[d] -= eps;
            let (hp, _) = compute_single_tier_monotone_hinge_and_weights(
                &UattDomainRawLoss::from_dual_array(&ap),
                &prev_raw,
                &base_w,
                active,
            );
            let (hm, _) = compute_single_tier_monotone_hinge_and_weights(
                &UattDomainRawLoss::from_dual_array(&am),
                &prev_raw,
                &base_w,
                active,
            );
            let fd = (hp - hm) / (2.0 * eps);
            let ana = eff_w - b_w;
            let scale = ana.abs().max(fd.abs()).max(1.0e-6);
            assert!(
                (ana - fd).abs() < 1.0e-7 * scale,
                "d={d}: ana={ana:.12e} fd={fd:.12e}"
            );
        }
    }
}
