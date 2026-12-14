//! Stationary control-stem evaluator & reverse-mode adjoint from [`UattLossEvaluator`] through
//! `ctrl_latch` into [`GraParamsF64`], [`SonaV5ModelF64`], and per-strip modulation weights
//! (`ADR-0030`, `ref[train.pipeline.control-projection-fit]`).

use dnam_vm::control::gra::{GRA_MAX_XI, GRA_OUT_DELTA_DIM};

use crate::error::TrainError;
use crate::perceptual::loss::{UattLossBreakdown, UattLossEvaluator, UattLossWeights};
use crate::solver::eval::{
    SonaV5EvalConfig, SonaV5EvalGrads, eval_v5_model_chunked_bptt, eval_v5_model_forward,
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

/// Evaluates a stationary control stem `(in_l, in_r)` at basis coordinates `xi` through
/// `GRA(u)` -> `ctrl_latch` -> [`eval_v5_model_chunked_bptt`] -> [`UattLossEvaluator`], returning
/// exact reverse-mode gradients into `GraParamsF64`, `SonaV5ModelF64`, and `Strip` modulation
/// weights (`ref[train.pipeline.control-projection-fit]`).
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
    let (gra_tape, gra_81) = eval_gra_static_forward_f64(gra, xi);
    let mut eff_model = base_model.clone();
    let mut eff_cfg = *base_cfg;
    apply_gra_81_ctrl_latch_into(base_model, base_cfg, &gra_81, &mut eff_model, &mut eff_cfg);

    let fwd = eval_v5_model_forward(&eff_model, in_l, in_r, &eff_cfg)?;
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
    let bptt = eval_v5_model_chunked_bptt(&eff_model, in_l, in_r, &adj_l, &adj_r, &eff_cfg)?;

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
