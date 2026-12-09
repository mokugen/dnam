//! Multi-domain unweighted `UATT_Score` capsule evaluation and non-regression acceptance gates
//! (`ADR-0029`, `ref[train.pipeline.backbone-trajectory-opt]`).

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::perceptual::loss::dual_weights::{
    MAX_ULTRA_UATT_SCORE_REGRESSION_DB, N_DUAL_DOMAINS, ULTRA_DOMAIN_NON_REGRESSION_RATIO_CAP,
    domain_ratios, uatt_max_ratio, uatt_score_db,
};
use crate::perceptual::loss::{UattDomainRawLoss, UattLossWeights};

use super::HybridCtx;
use crate::solver::model::SonaModelF64;
use crate::solver::pass2_opt::eval::eval_model_pass2_audio_pred_only;
use crate::solver::pass2_opt::matryoshka::{
    MatryoshkaEvalCtx, eval_joint_matryoshka_and_grad, normalized_tier_weights,
};
use crate::solver::pass2_opt::theta::{TIER_QUADS, ThetaLayout};
use crate::solver::pass2_opt::varpro_sync::materialize_tier_view;

/// Multi-domain capsule metrics evaluated from unweighted per-domain UATT residuals.
#[derive(Clone, Copy, Debug)]
pub(in crate::solver::pass2_opt) struct UattCapsuleMetrics {
    pub accept_obj: f64,
    pub top_tier_loss: f64,
    pub top_tier_phase_lock_db: f64,
    pub top_tier_uatt_score_db: f64,
    pub top_tier_max_ratio: f64,
    pub top_tier_raw: UattDomainRawLoss,
    pub all_tier_raws: [UattDomainRawLoss; 4],
    pub active_mask: [bool; N_DUAL_DOMAINS],
    pub top_tier: Tier,
}

#[inline]
#[must_use]
pub(in crate::solver::pass2_opt) const fn tier_for_index(ti: usize) -> Tier {
    match ti {
        0 => Tier::Lite,
        1 => Tier::Full,
        2 => Tier::Pro,
        _ => Tier::Ultra,
    }
}

const AUXILIARY_OOB_CONVERGING_RATIO_CAP: f64 = 2.5;
const CONVERGING_COMP_GAIN_MIN_DB: f64 = 0.05;
const CONVERGING_TIER_SCORE_THRESHOLD_DB: f64 = 1.0;

#[inline]
const fn is_core_fidelity_domain(d: usize) -> bool {
    matches!(d, 0 | 1 | 2 | 4)
}

/// Returns `true` when candidate [`UattCapsuleMetrics`] satisfy:
/// 1. Composite unweighted nested Matryoshka `UattScore` improvement (or non-regression),
/// 2. Top-tier (and, when `use_joint` is active, every lower tier `0..top_tier`) `UattScore`
///    regression bounded by [`MAX_ULTRA_UATT_SCORE_REGRESSION_DB`] (`0.25 dB`), and
/// 3. Single-domain non-regression guard across evaluated tiers: no previously passing
///    (`ratio <= 1.0`) domain blows out past [`ULTRA_DOMAIN_NON_REGRESSION_RATIO_CAP`] (`1.25`)
///    when near budget, or bounded auxiliary slack (`2.5`, plus `Rba` skip when `LTAS`/`DynEnv`
///    improve) while still far out of budget (`> 1.0 dB`) and gaining `>= 0.05 dB`.
#[inline]
#[must_use]
pub(in crate::solver::pass2_opt) fn is_pass2_metrics_acceptable(
    baseline: UattCapsuleMetrics,
    cand: UattCapsuleMetrics,
    use_joint: bool,
    strict_obj: bool,
) -> bool {
    if !cand.accept_obj.is_finite()
        || !cand.top_tier_loss.is_finite()
        || !cand.top_tier_uatt_score_db.is_finite()
        || !cand.top_tier_max_ratio.is_finite()
    {
        return false;
    }
    let obj_ok = !baseline.accept_obj.is_finite()
        || if strict_obj {
            cand.accept_obj < baseline.accept_obj
        } else {
            cand.accept_obj <= baseline.accept_obj
        };
    let top_uatt_ok = !baseline.top_tier_uatt_score_db.is_finite()
        || cand.top_tier_uatt_score_db
            <= baseline.top_tier_uatt_score_db + MAX_ULTRA_UATT_SCORE_REGRESSION_DB;
    let comp_gain = if baseline.accept_obj.is_finite() && cand.accept_obj.is_finite() {
        (baseline.accept_obj - cand.accept_obj).clamp(0.0, 4.0)
    } else {
        0.0
    };

    let domain_non_regression_ok_with_cap = |tier: Tier,
                                             base_raw: &UattDomainRawLoss,
                                             cand_raw: &UattDomainRawLoss,
                                             base_score_db: f64,
                                             core_ratio_cap: f64|
     -> bool {
        let base_ratios = domain_ratios(tier, base_raw, baseline.active_mask);
        let cand_ratios = domain_ratios(tier, cand_raw, cand.active_mask);
        let allow_aux_slack = base_score_db.is_finite()
            && base_score_db > CONVERGING_TIER_SCORE_THRESHOLD_DB
            && comp_gain >= CONVERGING_COMP_GAIN_MIN_DB;
        let ltas_or_dyn_improved =
            cand_raw.ltas_erb < base_raw.ltas_erb || cand_raw.dyn_env < base_raw.dyn_env;
        for d in 0..N_DUAL_DOMAINS {
            if cand.active_mask[d] && !cand_ratios[d].is_finite() {
                return false;
            }
            if baseline.active_mask[d]
                && cand.active_mask[d]
                && base_ratios[d].is_finite()
                && base_ratios[d] <= 1.0
            {
                if allow_aux_slack && d == 11 && ltas_or_dyn_improved {
                    continue;
                }
                let ratio_cap = if allow_aux_slack && !is_core_fidelity_domain(d) {
                    AUXILIARY_OOB_CONVERGING_RATIO_CAP.max(core_ratio_cap)
                } else {
                    core_ratio_cap
                };
                if cand_ratios[d] > ratio_cap {
                    return false;
                }
            }
        }
        true
    };

    if !obj_ok
        || !top_uatt_ok
        || !domain_non_regression_ok_with_cap(
            cand.top_tier,
            &baseline.top_tier_raw,
            &cand.top_tier_raw,
            baseline.top_tier_uatt_score_db,
            ULTRA_DOMAIN_NON_REGRESSION_RATIO_CAP,
        )
    {
        return false;
    }

    if use_joint {
        let top_idx = cand.top_tier.index().min(baseline.top_tier.index());
        for t in 0..top_idx {
            let tier_t = tier_for_index(t);
            let base_t = uatt_score_db(tier_t, &baseline.all_tier_raws[t], baseline.active_mask);
            let cand_t = uatt_score_db(tier_t, &cand.all_tier_raws[t], cand.active_mask);
            let base_over_budget = base_t.is_finite() && base_t > 0.0;
            let tier_slack = if (base_over_budget || cand_t <= 0.0) && comp_gain > 0.0 {
                MAX_ULTRA_UATT_SCORE_REGRESSION_DB + 0.5 * comp_gain
            } else {
                MAX_ULTRA_UATT_SCORE_REGRESSION_DB
            };
            if !cand_t.is_finite() || (base_t.is_finite() && cand_t > base_t + tier_slack) {
                return false;
            }
            let ratio_cap = if base_over_budget && comp_gain >= 1.0 {
                (ULTRA_DOMAIN_NON_REGRESSION_RATIO_CAP + 0.25 * (comp_gain - 1.0)).min(2.0)
            } else {
                ULTRA_DOMAIN_NON_REGRESSION_RATIO_CAP
            };
            if !domain_non_regression_ok_with_cap(
                tier_t,
                &baseline.all_tier_raws[t],
                &cand.all_tier_raws[t],
                base_t,
                ratio_cap,
            ) {
                return false;
            }
        }
    }

    true
}

/// Evaluates unweighted multi-domain metrics across tier prefix `0..=eval_ti`.
/// When `use_joint` is active and `eval_ti > 0`, `accept_obj` is the unweighted nested Matryoshka
/// composite $\sum_t \tilde{w}_t \mathrm{UattScore}_t$ (invariant to dual multiplier changes).
pub(in crate::solver::pass2_opt) fn eval_tier_prefix_metrics(
    ctx: &HybridCtx<'_>,
    model: &SonaModelF64,
    eval_ti: usize,
    use_joint: bool,
    tier_weights: [UattLossWeights; 4],
) -> Result<UattCapsuleMetrics, TrainError> {
    let ti = eval_ti.min(3);
    let top_tier = tier_for_index(ti);
    let active_mask = ctx.full_loss.active_domain_mask();

    if use_joint && ti > 0 {
        let layout = ThetaLayout::for_tier_from_model(model, ti, false, false, ctx.max_tau);
        let out = eval_joint_matryoshka_and_grad(
            &MatryoshkaEvalCtx {
                runner: ctx.runner,
                pairs: ctx.pairs,
                loss_eval: ctx.full_loss,
                tier_weights,
                layout: &layout,
                space_jac: None,
                max_tier: ti,
                use_pcgrad: false,
            },
            model,
            false,
        )?;
        let nwt = normalized_tier_weights(ti);
        let mut accept_obj = 0.0_f64;
        for t in 0..=ti {
            let wt = nwt[t];
            if wt <= 0.0 {
                continue;
            }
            let sc = uatt_score_db(tier_for_index(t), &out.tier_raws[t], active_mask);
            if !sc.is_finite() {
                accept_obj = f64::INFINITY;
                break;
            }
            accept_obj += wt * sc;
        }
        let top_raw = out.tier_raws[ti];
        let top_loss = if out.tier_losses[ti].is_finite() {
            out.tier_losses[ti]
        } else {
            f64::INFINITY
        };
        let top_score = uatt_score_db(top_tier, &top_raw, active_mask);
        let top_ratio = uatt_max_ratio(top_tier, &top_raw, active_mask);
        return Ok(UattCapsuleMetrics {
            accept_obj,
            top_tier_loss: top_loss,
            top_tier_phase_lock_db: out.tier_phase_lock_db[ti],
            top_tier_uatt_score_db: top_score,
            top_tier_max_ratio: top_ratio,
            top_tier_raw: top_raw,
            all_tier_raws: out.tier_raws,
            active_mask,
            top_tier,
        });
    }

    let n = ctx.pairs.aligned_len();
    let q_t = TIER_QUADS[ti];
    let view = materialize_tier_view(model, ti);
    let (pred_l, pred_r) = eval_model_pass2_audio_pred_only(
        ctx.runner,
        &view,
        &ctx.pairs.in_l[..n],
        &ctx.pairs.in_r[..n],
        q_t,
    )?;
    let bd = ctx
        .full_loss
        .eval_and_adjoint(&pred_l, &pred_r, &tier_weights[ti], None, None)?;
    let total = if bd.total.is_finite() {
        bd.total
    } else {
        f64::INFINITY
    };
    let top_score = uatt_score_db(top_tier, &bd.raw, active_mask);
    let top_ratio = uatt_max_ratio(top_tier, &bd.raw, active_mask);
    let mut all_tier_raws = [UattDomainRawLoss::default(); 4];
    all_tier_raws[ti] = bd.raw;
    Ok(UattCapsuleMetrics {
        accept_obj: top_score,
        top_tier_loss: total,
        top_tier_phase_lock_db: bd.phase_lock_db(),
        top_tier_uatt_score_db: top_score,
        top_tier_max_ratio: top_ratio,
        top_tier_raw: bd.raw,
        all_tier_raws,
        active_mask,
        top_tier,
    })
}

/// Evaluates full-capsule unweighted multi-domain metrics across `0..=ctx.max_tier`.
pub(in crate::solver::pass2_opt) fn eval_full_capsule_metrics(
    ctx: &HybridCtx<'_>,
    model: &SonaModelF64,
    use_joint: bool,
    tier_weights: [UattLossWeights; 4],
) -> Result<UattCapsuleMetrics, TrainError> {
    eval_tier_prefix_metrics(ctx, model, ctx.max_tier, use_joint, tier_weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perceptual::loss::dual_weights::tier_budget_variances;

    fn make_metrics(
        accept_obj: f64,
        top_loss: f64,
        domain_ratio_overrides: &[(usize, f64)],
    ) -> UattCapsuleMetrics {
        let mask = [true; N_DUAL_DOMAINS];
        let vars = tier_budget_variances(Tier::Ultra);
        let mut arr = [0.1_f64; N_DUAL_DOMAINS];
        for (d, v) in arr.iter_mut().enumerate() {
            *v *= vars[d];
        }
        for &(d, ratio) in domain_ratio_overrides {
            arr[d] = ratio * vars[d];
        }
        let raw = UattDomainRawLoss::from_dual_array(&arr);
        let score = uatt_score_db(Tier::Ultra, &raw, mask);
        let max_ratio = uatt_max_ratio(Tier::Ultra, &raw, mask);
        UattCapsuleMetrics {
            accept_obj,
            top_tier_loss: top_loss,
            top_tier_phase_lock_db: 10.0 * raw.phase_lock.max(1.0e-12).log10(),
            top_tier_uatt_score_db: score,
            top_tier_max_ratio: max_ratio,
            top_tier_raw: raw,
            all_tier_raws: [raw; 4],
            active_mask: mask,
            top_tier: Tier::Ultra,
        }
    }

    #[test]
    fn test_acceptance_pareto_tradeoff_vs_single_domain_and_score_collapse() {
        // Baseline: PhaseLock deep inside Ultra budget (ratio 0.02, ~-41 dB), LTAS slightly over (ratio 2.0).
        let base = make_metrics(-2.0, 10.0, &[(0, 0.02), (1, 2.0)]);

        // Genuine Pareto tradeoff: LTAS drops from 2.0 -> 0.25, PhaseLock trades 0.02 -> 0.50 (<= 1.25).
        let pareto_ok = make_metrics(-4.0, 6.0, &[(0, 0.50), (1, 0.25)]);
        assert!(is_pass2_metrics_acceptable(base, pareto_ok, true, true));

        // Single-domain collapse: previously passing domain PhaseLock (ratio <= 1.0) jumps to 1.40 (> 1.25).
        let domain_collapse = make_metrics(-3.0, 7.0, &[(0, 1.40), (1, 0.10)]);
        assert!(!is_pass2_metrics_acceptable(
            base,
            domain_collapse,
            true,
            false
        ));

        // Composite UattScore regression > 0.25 dB rejected even when accept_obj improves.
        let score_regress = make_metrics(
            -2.5,
            8.0,
            &[(1, 3.0), (2, 1.5), (3, 1.5), (4, 1.5), (5, 1.5)],
        );
        assert!(
            score_regress.top_tier_uatt_score_db
                > base.top_tier_uatt_score_db + MAX_ULTRA_UATT_SCORE_REGRESSION_DB
        );
        assert!(!is_pass2_metrics_acceptable(
            base,
            score_regress,
            true,
            false
        ));

        // Non-finite candidate rejected; equal accept_obj obeys strict_obj flag.
        let mut nan_cand = pareto_ok;
        nan_cand.top_tier_loss = f64::NAN;
        assert!(!is_pass2_metrics_acceptable(base, nan_cand, true, false));
        assert!(is_pass2_metrics_acceptable(base, base, false, false));
        assert!(!is_pass2_metrics_acceptable(base, base, false, true));

        // Lower-tier (Lite/Full) UattScore collapse (> +0.25 dB) or single-domain blowup (> 1.25)
        // rejects joint acceptance even when Ultra and composite accept_obj improve.
        let mut lower_score_collapse = pareto_ok;
        let lite_vars = tier_budget_variances(Tier::Lite);
        let mut lite_bad = [0.1_f64; N_DUAL_DOMAINS];
        for (d, v) in lite_bad.iter_mut().enumerate() {
            *v *= lite_vars[d];
        }
        lite_bad[4] = 3.0 * lite_vars[4];
        lite_bad[5] = 2.0 * lite_vars[5];
        lower_score_collapse.all_tier_raws[0] = UattDomainRawLoss::from_dual_array(&lite_bad);
        assert!(!is_pass2_metrics_acceptable(
            base,
            lower_score_collapse,
            true,
            true
        ));
        assert!(is_pass2_metrics_acceptable(
            base,
            lower_score_collapse,
            false,
            true
        ));

        let mut lower_domain_collapse = pareto_ok;
        let full_vars = tier_budget_variances(Tier::Full);
        let mut full_bad = [0.05_f64; N_DUAL_DOMAINS];
        for (d, v) in full_bad.iter_mut().enumerate() {
            *v *= full_vars[d];
        }
        full_bad[0] = 1.40 * full_vars[0];
        lower_domain_collapse.all_tier_raws[1] = UattDomainRawLoss::from_dual_array(&full_bad);
        assert!(!is_pass2_metrics_acceptable(
            base,
            lower_domain_collapse,
            true,
            true
        ));

        // In-budget lower-tier Pareto slack: Lite stays deeply within budget (cand_t <= 0.0 dB)
        // while composite accept_obj improves by 4.0 dB (+2.25 dB slack) -> accepted.
        let mut lite_base = pareto_ok;
        let mut lite_in_budget_ok = pareto_ok;
        let mut lite_base_arr = [0.03_f64; N_DUAL_DOMAINS];
        let mut lite_cand_arr = [0.042_f64; N_DUAL_DOMAINS];
        for d in 0..N_DUAL_DOMAINS {
            lite_base_arr[d] *= lite_vars[d];
            lite_cand_arr[d] *= lite_vars[d];
        }
        lite_base.all_tier_raws[0] = UattDomainRawLoss::from_dual_array(&lite_base_arr);
        lite_in_budget_ok.all_tier_raws[0] = UattDomainRawLoss::from_dual_array(&lite_cand_arr);
        lite_in_budget_ok.accept_obj = lite_base.accept_obj - 4.0;
        assert!(is_pass2_metrics_acceptable(
            lite_base,
            lite_in_budget_ok,
            true,
            true
        ));

        // Out-of-budget lower-tier regression: even with comp_gain = 4.0 dB, if cand_t > 0.0 dB
        // (regression crosses repeatability budget), slack stays capped at +0.25 dB -> rejected.
        let mut lite_near_zero_base = lite_base;
        let mut lite_over_budget_cand = lite_in_budget_ok;
        let mut near_arr = [0.88_f64; N_DUAL_DOMAINS];
        let mut over_arr = [1.05_f64; N_DUAL_DOMAINS];
        for d in 0..N_DUAL_DOMAINS {
            near_arr[d] *= lite_vars[d];
            over_arr[d] *= lite_vars[d];
        }
        lite_near_zero_base.all_tier_raws[0] = UattDomainRawLoss::from_dual_array(&near_arr);
        lite_over_budget_cand.all_tier_raws[0] = UattDomainRawLoss::from_dual_array(&over_arr);
        assert!(
            uatt_score_db(
                Tier::Lite,
                &lite_over_budget_cand.all_tier_raws[0],
                lite_over_budget_cand.active_mask
            ) > 0.0
        );
        assert!(!is_pass2_metrics_acceptable(
            lite_near_zero_base,
            lite_over_budget_cand,
            true,
            true
        ));

        // Out-of-budget base lower tier (base_t > 0.0 dB): bounded Pareto slack + domain slack
        // lets a multi-dB Full/Pro breakthrough advance instead of being vetoed by Lite jitter.
        let mut oob_base = lite_base;
        let mut oob_cand = lite_in_budget_ok;
        let mut oob_base_arr = [1.10_f64; N_DUAL_DOMAINS];
        let mut oob_cand_arr = [1.15_f64; N_DUAL_DOMAINS];
        oob_cand_arr[0] = 1.65;
        for d in 0..N_DUAL_DOMAINS {
            oob_base_arr[d] *= lite_vars[d];
            oob_cand_arr[d] *= lite_vars[d];
        }
        oob_base.all_tier_raws[0] = UattDomainRawLoss::from_dual_array(&oob_base_arr);
        oob_cand.all_tier_raws[0] = UattDomainRawLoss::from_dual_array(&oob_cand_arr);
        oob_cand.accept_obj = oob_base.accept_obj - 4.0;
        assert!(uatt_score_db(Tier::Lite, &oob_base.all_tier_raws[0], oob_base.active_mask) > 0.0);
        assert!(is_pass2_metrics_acceptable(oob_base, oob_cand, true, true));
    }

    fn make_raw_with_ratios(
        tier: Tier,
        base_ratio: f64,
        overrides: &[(usize, f64)],
    ) -> UattDomainRawLoss {
        let vars = tier_budget_variances(tier);
        let mut arr = [base_ratio; N_DUAL_DOMAINS];
        for &(d, ratio) in overrides {
            arr[d] = ratio;
        }
        for d in 0..N_DUAL_DOMAINS {
            arr[d] *= vars[d];
        }
        UattDomainRawLoss::from_dual_array(&arr)
    }

    #[test]
    fn test_acceptance_out_of_budget_auxiliary_slack_vs_strict_core_and_in_budget() {
        let mask = [true; N_DUAL_DOMAINS];
        // Out-of-budget baseline across all 4 tiers (score > 1.0 dB):
        // LTAS=20, DynEnv=3, FmSpin=0.99, Oob=0.55, Rba=0.23.
        let mut base_all = [UattDomainRawLoss::default(); 4];
        for ti in 0..4 {
            base_all[ti] = make_raw_with_ratios(
                tier_for_index(ti),
                2.0,
                &[(1, 20.0), (4, 3.0), (7, 0.99), (10, 0.55), (11, 0.23)],
            );
        }
        let base = UattCapsuleMetrics {
            accept_obj: 8.0,
            top_tier_loss: 12.0,
            top_tier_phase_lock_db: -16.6,
            top_tier_uatt_score_db: uatt_score_db(Tier::Ultra, &base_all[3], mask),
            top_tier_max_ratio: uatt_max_ratio(Tier::Ultra, &base_all[3], mask),
            top_tier_raw: base_all[3],
            all_tier_raws: base_all,
            active_mask: mask,
            top_tier: Tier::Ultra,
        };
        assert!(base.top_tier_uatt_score_db > 1.0);

        // Converging improvement (comp_gain = 0.22 >= 0.05): LTAS 20->14, DynEnv 3->2,
        // FmSpin 0.99->1.35, Oob 0.55->1.37, and Rba 0.23->4.76 on Lite and Ultra -> ACCEPTED.
        let mut aux_ok_all = [UattDomainRawLoss::default(); 4];
        for ti in 0..4 {
            aux_ok_all[ti] = make_raw_with_ratios(
                tier_for_index(ti),
                1.8,
                &[(1, 14.0), (4, 2.0), (7, 1.35), (10, 1.37), (11, 4.76)],
            );
        }
        let aux_ok = UattCapsuleMetrics {
            accept_obj: 7.78,
            top_tier_loss: 10.5,
            top_tier_phase_lock_db: -17.2,
            top_tier_uatt_score_db: uatt_score_db(Tier::Ultra, &aux_ok_all[3], mask),
            top_tier_max_ratio: uatt_max_ratio(Tier::Ultra, &aux_ok_all[3], mask),
            top_tier_raw: aux_ok_all[3],
            all_tier_raws: aux_ok_all,
            active_mask: mask,
            top_tier: Tier::Ultra,
        };
        assert!(is_pass2_metrics_acceptable(base, aux_ok, true, true));

        // Core fidelity domain blowup (d=0 PhaseLock jumps 0.50 -> 1.40 on Ultra) -> REJECTED.
        let mut core_base = base;
        core_base.all_tier_raws[3] =
            make_raw_with_ratios(Tier::Ultra, 2.0, &[(0, 0.50), (1, 20.0), (4, 3.0)]);
        core_base.top_tier_raw = core_base.all_tier_raws[3];
        core_base.top_tier_uatt_score_db =
            uatt_score_db(Tier::Ultra, &core_base.top_tier_raw, mask);
        let mut core_blowup = aux_ok;
        core_blowup.all_tier_raws[3] =
            make_raw_with_ratios(Tier::Ultra, 1.8, &[(0, 1.40), (1, 14.0), (4, 2.0)]);
        core_blowup.top_tier_raw = core_blowup.all_tier_raws[3];
        core_blowup.top_tier_uatt_score_db =
            uatt_score_db(Tier::Ultra, &core_blowup.top_tier_raw, mask);
        assert!(!is_pass2_metrics_acceptable(
            core_base,
            core_blowup,
            true,
            true
        ));

        // Excessive auxiliary blowup (d=7 FmSpin jumps 0.99 -> 2.80 > 2.5) -> REJECTED.
        let mut aux_blowup = aux_ok;
        aux_blowup.all_tier_raws[3] =
            make_raw_with_ratios(Tier::Ultra, 1.8, &[(1, 14.0), (4, 2.0), (7, 2.80)]);
        aux_blowup.top_tier_raw = aux_blowup.all_tier_raws[3];
        aux_blowup.top_tier_uatt_score_db =
            uatt_score_db(Tier::Ultra, &aux_blowup.top_tier_raw, mask);
        assert!(!is_pass2_metrics_acceptable(base, aux_blowup, true, true));

        // In-budget tier (tier_uatt_score_db <= 0.0): auxiliary jitter FmSpin 0.99->1.35 (> 1.25)
        // remains strictly REJECTED.
        let in_budget_base = make_metrics(0.0, 2.0, &[(7, 0.99), (1, 0.50)]);
        assert!(in_budget_base.top_tier_uatt_score_db <= 0.0);
        let in_budget_aux_jitter = make_metrics(-0.5, 1.5, &[(7, 1.35), (1, 0.10)]);
        assert!(!is_pass2_metrics_acceptable(
            in_budget_base,
            in_budget_aux_jitter,
            true,
            true
        ));
    }
}
