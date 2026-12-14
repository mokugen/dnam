//! Stationary control-stem evaluator & reverse-mode adjoint from [`UattLossEvaluator`] through
//! `ctrl_latch` into [`GraParamsF64`], [`SonaV5ModelF64`], and per-strip modulation weights
//! (`ADR-0030`, `ref[train.pipeline.control-projection-fit]`).

use dnam_vm::control::gra::{GRA_MAX_XI, GRA_OUT_DELTA_DIM};

use crate::error::TrainError;
use crate::perceptual::loss::{UattLossBreakdown, UattLossEvaluator, UattLossWeights};
use crate::solver::eval::{
    LowerTierStripCache, SonaV5EvalConfig, SonaV5EvalGrads, eval_v5_model_chunked_bptt_cached,
    eval_v5_model_forward_cached,
};
use crate::solver::model::{SONA_V5_STRIPS_ULTRA, SonaV5ModelF64};

use super::super::ctrl_latch::{apply_gra_81_ctrl_latch_into, pullback_gra_81_ctrl_latch};
use super::super::forward_bwd::{eval_gra_static_forward_f64, eval_gra_static_reverse_f64};
use super::super::{GraGradsF64, GraParamsF64, StripCtrlGradsF64};

/// Output of [`eval_v5_gra_stationary_uatt_and_grads`].
#[derive(Clone, Debug)]
pub struct GraStationaryOutput {
    /// Rendered Left channel output (`1x` host rate).
    pub out_l: Vec<f64>,
    /// Rendered Right channel output (`1x` host rate).
    pub out_r: Vec<f64>,
    /// Evaluated `8-Domain UATT` loss breakdown (`w_mse == 0.0`).
    pub loss: UattLossBreakdown,
    /// `81`-target `GRA(u)` output vector for this stationary stem.
    pub gra_81: [f64; GRA_OUT_DELTA_DIM],
    /// Exact reverse-mode gradient `dL / d(gra_81)` (`81`-D) used by `"GRAS"` summaries.
    pub adj_gra_81: [f64; GRA_OUT_DELTA_DIM],
    /// Exact reverse-mode gradients wrt every `ControlBusV5Wire` parameter.
    pub gra_grads: GraGradsF64,
    /// Exact reverse-mode gradients wrt base [`SonaV5ModelF64`] parameters.
    pub base_model_grads: SonaV5EvalGrads,
    /// Exact reverse-mode gradients wrt per-strip `z_stage_*` and `W_ro_head` modulation weights.
    pub strip_ctrl_grads: Box<[StripCtrlGradsF64; SONA_V5_STRIPS_ULTRA]>,
}

/// Precomputes the frozen lower-tier (`< base_cfg.tier`) [`LowerTierStripCache`] for a stationary
/// control stem `(in_l, in_r)` at basis coordinates `xi` under frozen `(locked_base, frozen_gra)`
/// (`t >= 1`, `Full..Ultra`; returns `Ok(None)` when `base_cfg.tier == Tier::Lite`).
pub fn build_stationary_lower_tier_strip_cache(
    locked_base: &SonaV5ModelF64,
    frozen_gra: &GraParamsF64,
    xi: &[f64; GRA_MAX_XI],
    in_l: &[f64],
    in_r: &[f64],
    base_cfg: &SonaV5EvalConfig,
) -> Result<Option<LowerTierStripCache>, TrainError> {
    let (_, gra_81) = eval_gra_static_forward_f64(frozen_gra, xi);
    let mut latched_base = locked_base.clone();
    let mut latched_cfg = *base_cfg;
    apply_gra_81_ctrl_latch_into(
        locked_base,
        base_cfg,
        &gra_81,
        &mut latched_base,
        &mut latched_cfg,
    );
    LowerTierStripCache::build(&latched_base, in_l, in_r, &latched_cfg)
}

/// Evaluates a stationary control stem `(in_l, in_r)` at basis coordinates `xi` through
/// `GRA(u)` -> `ctrl_latch` -> [`eval_v5_model_chunked_bptt_cached`] -> [`UattLossEvaluator`],
/// returning exact reverse-mode gradients into `GraParamsF64`, `SonaV5ModelF64`, and `Strip`
/// modulation weights (`0-ULP` identical outputs and active-tier gradients vs. uncached replay;
/// `ref[train.pipeline.control-projection-fit]`).
#[allow(clippy::too_many_arguments)]
pub fn eval_v5_gra_stationary_uatt_and_grads_cached(
    base_model: &SonaV5ModelF64,
    gra: &GraParamsF64,
    xi: &[f64; GRA_MAX_XI],
    in_l: &[f64],
    in_r: &[f64],
    base_cfg: &SonaV5EvalConfig,
    uatt_loss: &mut UattLossEvaluator,
    loss_weights: &UattLossWeights,
    lower_cache: Option<&LowerTierStripCache>,
) -> Result<GraStationaryOutput, TrainError> {
    let (gra_tape, gra_81) = eval_gra_static_forward_f64(gra, xi);
    let mut eff_model = base_model.clone();
    let mut eff_cfg = *base_cfg;
    apply_gra_81_ctrl_latch_into(base_model, base_cfg, &gra_81, &mut eff_model, &mut eff_cfg);

    let fwd = eval_v5_model_forward_cached(&eff_model, in_l, in_r, &eff_cfg, lower_cache)?;
    let n = fwd.out_l.len();
    let mut adj_l = vec![0.0_f64; n];
    let mut adj_r = vec![0.0_f64; n];
    let loss = uatt_loss.eval_and_adjoint(
        &fwd.out_l,
        &fwd.out_r,
        loss_weights,
        Some(&mut adj_l),
        Some(&mut adj_r),
    )?;
    let bptt = eval_v5_model_chunked_bptt_cached(
        &eff_model,
        in_l,
        in_r,
        &adj_l,
        &adj_r,
        &eff_cfg,
        lower_cache,
    )?;

    let mut base_model_grads = SonaV5EvalGrads::zero();
    let mut strip_ctrl_grads = Box::new([StripCtrlGradsF64::zero(); SONA_V5_STRIPS_ULTRA]);
    let mut adj_gra_81 = [0.0_f64; GRA_OUT_DELTA_DIM];
    pullback_gra_81_ctrl_latch(
        base_model,
        base_cfg,
        &gra_81,
        &bptt.grads,
        &mut base_model_grads,
        &mut strip_ctrl_grads,
        &mut adj_gra_81,
    );

    let mut gra_grads = GraGradsF64::zero();
    eval_gra_static_reverse_f64(gra, &gra_tape, &adj_gra_81, &[0.0; 16], &mut gra_grads);

    Ok(GraStationaryOutput {
        out_l: bptt.out_l,
        out_r: bptt.out_r,
        loss,
        gra_81,
        adj_gra_81,
        gra_grads,
        base_model_grads,
        strip_ctrl_grads,
    })
}

/// Evaluates a stationary control stem `(in_l, in_r)` at basis coordinates `xi` through
/// `GRA(u)` -> `ctrl_latch` -> [`eval_v5_model_chunked_bptt_cached`] (`None`) -> [`UattLossEvaluator`],
/// returning exact reverse-mode gradients into `GraParamsF64`, `SonaV5ModelF64`, and `Strip`
/// modulation weights (`ref[train.pipeline.control-projection-fit]`).
#[allow(clippy::too_many_arguments)]
pub fn eval_v5_gra_stationary_uatt_and_grads(
    base_model: &SonaV5ModelF64,
    gra: &GraParamsF64,
    xi: &[f64; GRA_MAX_XI],
    in_l: &[f64],
    in_r: &[f64],
    base_cfg: &SonaV5EvalConfig,
    uatt_loss: &mut UattLossEvaluator,
    loss_weights: &UattLossWeights,
) -> Result<GraStationaryOutput, TrainError> {
    eval_v5_gra_stationary_uatt_and_grads_cached(
        base_model,
        gra,
        xi,
        in_l,
        in_r,
        base_cfg,
        uatt_loss,
        loss_weights,
        None,
    )
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;

    use crate::perceptual::loss::{UattLossConfig, build_dry_guide_signal};
    use crate::solver::booster::tier_new_strip_range;
    use crate::solver::gra::row_mask::GraRowPartitionMask;
    use crate::solver::model::SparseErTapF64;

    use super::*;

    #[test]
    fn test_stationary_gra_cached_lower_tier_replay_0ulp_parity_across_full_pro_ultra() {
        let sr = 48_000.0;
        let n = 512;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.40 * (TAU * 205.0 * t).sin() + 0.25 * (TAU * 870.0 * t).cos()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.36 * (TAU * 255.0 * t).cos() - 0.22 * (TAU * 1_140.0 * t).sin()
            })
            .collect();
        let tgt_l: Vec<f64> = in_l.iter().map(|&x| (2.0 * x).tanh() * 0.68).collect();
        let tgt_r: Vec<f64> = in_r.iter().map(|&x| (1.9 * x).tanh() * 0.65).collect();
        let dry_guide = build_dry_guide_signal(&in_l, &in_r, false);

        let mut model = SonaV5ModelF64::new(sr);
        model.pooled_p.crossbar_op_gains = [0.2, 0.5];
        model.transport_quads[0].delay_samples = [19.0, 29.5, 41.0, 53.5];
        model.transport_quads[0].input_gains = [0.4, 0.3, 0.2, 0.15];
        model.transport_quads[0].wet_tap_l = [0.3, 0.2, 0.15, 0.1];
        model.transport_quads[0].wet_tap_r = [0.2, 0.25, 0.15, 0.1];
        model.transport_quads[0].g_loop = 0.4;
        for q in 1..4 {
            model.transport_quads[q] = model.transport_quads[0];
            model.transport_quads[q].delay_samples = [24.0 + (q as f64) * 5.0, 35.0, 46.5, 59.0];
        }
        model.temporal_route.opt_to_lr[4] = [0.45, -0.30];
        for s in 0..8 {
            model.strips[s].w_in_mid = [0.45, -0.30, 0.22, 0.15];
            if s >= 1 {
                model.strips[s].w_hwy_mid = [0.28, -0.20, 0.14, -0.10];
            }
            if s >= 2 {
                model.strips[s].w_vt_mid = [0.25, -0.15, 0.12, 0.08];
            }
            model.strips[s].stages_s[0].drive = [1.5 + 0.1 * (s as f64); 4];
            model.strips[s].z_stage_s_drive[0] = [0.3, -0.2, 0.25, -0.15];
            model.strips[s].w_ro_lr[0][16] = 0.22;
            model.strips[s].w_ro_lr[1][17] = 0.20;
            model.strips[s].w_ro_head[0][0][16] = 0.12;
            model.strips[s].w_ro_head[1][1][17] = -0.11;
        }
        for r in 0..64 {
            model.t_reflections[r] = SparseErTapF64 {
                delay_samples_48k: 12.5 + 2.0 * (r as f64),
                gain_l: 0.03,
                gain_r: -0.025,
                damp_log2_fc_hz: 11.5,
            };
        }

        let mut gra = GraParamsF64::identity_conditioned(6);
        for o in 0..GRA_OUT_DELTA_DIM {
            for k in 1..16 {
                gra.mat.v_proto[k][o] = 0.04 * ((((k * 5 + o * 3) & 7) as f64) - 3.5);
            }
        }
        gra.enforce_anchor_invariant();
        let mut xi = [0.0_f64; GRA_MAX_XI];
        xi[0] = 0.45;
        xi[1] = -0.35;
        xi[2] = 0.25;

        let lw = UattLossWeights::default();
        for tier in [Tier::Full, Tier::Pro, Tier::Ultra] {
            let cfg = SonaV5EvalConfig {
                tier,
                sample_rate_hz: sr,
                oversample_factor: 2,
                chunk_frames: 128,
                ..SonaV5EvalConfig::default()
            };
            let cache =
                build_stationary_lower_tier_strip_cache(&model, &gra, &xi, &in_l, &in_r, &cfg)
                    .unwrap()
                    .expect("upper-tier stationary cache");

            // Perturb tier-exclusive GRA rows and tier-exclusive strips, leaving lower tiers frozen.
            let mask = GraRowPartitionMask::for_tier(tier);
            let mut gra_step = gra.clone();
            for (o, &active) in mask.active_rows.iter().enumerate() {
                if active {
                    gra_step.mat.v_proto[2][o] += 0.07;
                    gra_step.mat.w_rat_direct[o][1] -= 0.03;
                }
            }
            let mut model_step = model.clone();
            for s in tier_new_strip_range(tier) {
                model_step.strips[s].stages_s[0].drive[0] += 0.35;
                model_step.strips[s].w_ro_lr[0][16] += 0.09;
            }

            let mut uatt_uncached = UattLossEvaluator::new(
                &dry_guide,
                &tgt_l,
                &tgt_r,
                UattLossConfig {
                    sample_rate_hz: sr,
                    is_stereo: true,
                    ..UattLossConfig::default()
                },
            )
            .unwrap();
            let mut uatt_cached = uatt_uncached.clone();

            let unc = eval_v5_gra_stationary_uatt_and_grads(
                &model_step,
                &gra_step,
                &xi,
                &in_l,
                &in_r,
                &cfg,
                &mut uatt_uncached,
                &lw,
            )
            .unwrap();
            let cac = eval_v5_gra_stationary_uatt_and_grads_cached(
                &model_step,
                &gra_step,
                &xi,
                &in_l,
                &in_r,
                &cfg,
                &mut uatt_cached,
                &lw,
                Some(&cache),
            )
            .unwrap();

            assert_eq!(cac.loss.total.to_bits(), unc.loss.total.to_bits());
            for i in 0..n {
                assert_eq!(cac.out_l[i].to_bits(), unc.out_l[i].to_bits());
                assert_eq!(cac.out_r[i].to_bits(), unc.out_r[i].to_bits());
            }
            let mut gg_unc = unc.gra_grads;
            let mut gg_cac = cac.gra_grads;
            mask.mask_gra_grads(&mut gg_unc);
            mask.mask_gra_grads(&mut gg_cac);
            assert_eq!(gg_cac, gg_unc);
            for s in tier_new_strip_range(tier) {
                assert_eq!(cac.strip_ctrl_grads[s], unc.strip_ctrl_grads[s]);
                assert_eq!(
                    cac.base_model_grads.strips[s],
                    unc.base_model_grads.strips[s]
                );
            }
            assert_eq!(
                cac.base_model_grads.t_reflections,
                unc.base_model_grads.t_reflections
            );
            assert_eq!(
                cac.base_model_grads.transport_quads[tier.index()],
                unc.base_model_grads.transport_quads[tier.index()]
            );
        }
    }
}
