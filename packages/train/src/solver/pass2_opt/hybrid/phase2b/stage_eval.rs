//! Stage-boundary evaluation helpers and mono L/R parameter tying for [`super`].

use crate::error::TrainError;
use crate::perceptual::loss::UattLossWeights;
use crate::perceptual::loss::dual_weights::AdaptiveDualWeights;

use super::super::super::super::model::SonaModelF64;
use super::super::super::matryoshka::expand_model_to_tier;
use super::super::windows::{
    HybridCtx, UattCapsuleMetrics, eval_full_capsule_metrics, is_pass2_metrics_acceptable,
    refresh_active_tiers_varpro_per_tier, sync_top_level_from_tier_override,
};

const LINEAR_ONLY_EARLY_EXIT_PHASE_LOCK_DB: f64 = -40.0;
const _: () = assert!(LINEAR_ONLY_EARLY_EXIT_PHASE_LOCK_DB <= -40.0);

#[inline]
pub(super) fn maybe_update_stage_best(
    cand_loss: f64,
    work_model: &SonaModelF64,
    best_stage_loss: &mut f64,
    best_stage_model: &mut SonaModelF64,
) {
    if cand_loss.is_finite() && cand_loss < *best_stage_loss {
        *best_stage_loss = cand_loss;
        *best_stage_model = work_model.clone();
    }
}

#[inline]
#[must_use]
pub(super) fn should_skip_linear_phase2b(
    linear_only: bool,
    phase_lock_db: f64,
    uatt_score_db: f64,
) -> bool {
    linear_only
        && phase_lock_db.is_finite()
        && phase_lock_db <= LINEAR_ONLY_EARLY_EXIT_PHASE_LOCK_DB
        && uatt_score_db.is_finite()
        && uatt_score_db <= 0.0
}

#[inline]
pub(super) fn dual_tier_weights(dual_tiers: &[AdaptiveDualWeights; 4]) -> [UattLossWeights; 4] {
    [
        dual_tiers[0].to_uatt_weights(),
        dual_tiers[1].to_uatt_weights(),
        dual_tiers[2].to_uatt_weights(),
        dual_tiers[3].to_uatt_weights(),
    ]
}

#[inline]
fn sym_pair(p: &mut [f64; 2]) {
    let avg = 0.5 * (p[0] + p[1]);
    p[0] = avg;
    p[1] = avg;
}

/// Symmetrizes all L/R readout pairs on `model` and `model.tier_overrides` so single-input
/// mono-output captures never accumulate destructive `L != R` cancellation across Pass 2.
pub(in super::super) fn symmetrize_mono_model_in_pass2(model: &mut SonaModelF64) {
    sym_pair(&mut model.pre_conv_u_gain);
    sym_pair(&mut model.pre_conv_hp_gain);
    sym_pair(&mut model.direct_s2_u_gain);
    sym_pair(&mut model.direct_s2_hp_gain);
    for row in &mut model.w_ro {
        for p in 0..6 {
            let avg = 0.5 * (row[2 * p] + row[2 * p + 1]);
            row[2 * p] = avg;
            row[2 * p + 1] = avg;
        }
    }
    for (l, r) in model.fir_l.iter_mut().zip(model.fir_r.iter_mut()) {
        let avg = 0.5 * (*l + *r);
        *l = avg;
        *r = avg;
    }
    for kz in &mut model.kautz {
        let re = 0.5 * (kz.c_re_l + kz.c_re_r);
        let im = 0.5 * (kz.c_im_l + kz.c_im_r);
        kz.c_re_l = re;
        kz.c_re_r = re;
        kz.c_im_l = im;
        kz.c_im_r = im;
    }
    for tq in &mut model.transport_quads {
        for lane in 0..4 {
            let avg = 0.5 * (tq.wet_tap_l[lane] + tq.wet_tap_r[lane]);
            tq.wet_tap_l[lane] = avg;
            tq.wet_tap_r[lane] = avg;
        }
    }
    for ov in model.tier_overrides.iter_mut().flatten() {
        sym_pair(&mut ov.pre_conv_u_gain);
        sym_pair(&mut ov.pre_conv_hp_gain);
        sym_pair(&mut ov.direct_s2_u_gain);
        sym_pair(&mut ov.direct_s2_hp_gain);
        for row in &mut ov.w_ro {
            for p in 0..6 {
                let avg = 0.5 * (row[2 * p] + row[2 * p + 1]);
                row[2 * p] = avg;
                row[2 * p + 1] = avg;
            }
        }
        for (l, r) in ov.fir_l.iter_mut().zip(ov.fir_r.iter_mut()) {
            let avg = 0.5 * (*l + *r);
            *l = avg;
            *r = avg;
        }
        for k in 0..ov.kautz_c_re_l.len() {
            let re = 0.5 * (ov.kautz_c_re_l[k] + ov.kautz_c_re_r[k]);
            let im = 0.5 * (ov.kautz_c_im_l[k] + ov.kautz_c_im_r[k]);
            ov.kautz_c_re_l[k] = re;
            ov.kautz_c_re_r[k] = re;
            ov.kautz_c_im_l[k] = im;
            ov.kautz_c_im_r[k] = im;
        }
    }
}

pub(super) fn expand_with_guarded_varpro_full(
    ctx: &HybridCtx<'_>,
    base_stage: &SonaModelF64,
    from_ti: usize,
    use_joint: bool,
    weights: [UattLossWeights; 4],
) -> Result<(UattCapsuleMetrics, SonaModelF64), TrainError> {
    let mut cand = base_stage.clone();
    for rem in (from_ti + 1)..=ctx.max_tier {
        expand_model_to_tier(&mut cand, rem - 1, rem);
    }
    let pre_ref = cand.clone();
    let pre_m = eval_full_capsule_metrics(ctx, &pre_ref, use_joint, weights)?;
    refresh_active_tiers_varpro_per_tier(ctx, None, weights, &mut cand, ctx.max_tier, use_joint)?;
    sync_top_level_from_tier_override(&mut cand, ctx.max_tier);
    if ctx.config.single_input && !ctx.config.is_stereo {
        symmetrize_mono_model_in_pass2(&mut cand);
    }
    let post_m = eval_full_capsule_metrics(ctx, &cand, use_joint, weights)?;
    if is_pass2_metrics_acceptable(pre_m, post_m, use_joint, false) {
        Ok((post_m, cand))
    } else {
        Ok((pre_m, pre_ref))
    }
}
