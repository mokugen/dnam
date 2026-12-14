//! Multi-stem & `MODE_A_SWEEP` end-to-end `8-Domain UATT` hypernetwork backpropagation for
//! unified Arena 0 `ControlBus` v5 (`GRA(u)`), sharded deterministically via
//! [`deterministic_map_ordered`] (`0-ULP` `1`-vs-`N`-worker parity) with `V_0 == 0` `StarCenter`
//! lock and `< 5 us` `O(P + M)` convex-hull BIBO projection (`ADR-0030`, `REQ-5.6`,
//! `ref[train.pipeline.control-projection-fit]`).

use dnam_vm::Tier;
use dnam_vm::bin::{CTRL_BUS_V5_FLAG_ACTIVE, ControlBusV5Wire};
use dnam_vm::control::gra::{GRA_MAX_XI, GRA_OUT_DELTA_DIM};

use crate::control::gra_bibo::{
    GraBiboProjectionBounds, GraBiboProjectionReport, project_control_bus_v5_wire_bibo,
};
use crate::error::TrainError;
use crate::linalg::adamw::{AdamWConfig, AdamWState, cosine_lr_with_warmup};
use crate::perceptual::loss::{
    UattLossConfig, UattLossEvaluator, UattLossWeights, build_dry_guide_signal,
};
use crate::perceptual::uatt::{UattEvaluator, UattTierSummary};
use crate::runner::parallel::{ParallelRunnerConfig, deterministic_map_ordered};
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::model::{SONA_V5_STRIPS_ULTRA, SonaV5ModelF64};

use super::anchor::{
    GraControlStem, compute_audio_only_stem_uatt_weights, seed_strip_ctrl_modulation_basis,
};
use super::forward_bwd::{eval_gra_static_forward_f64, fill_xi_from_controls_f64};
use super::packing::{
    pack_gra_static_grads, pack_gra_static_params, pack_strip_ctrl_grads, pack_strip_ctrl_params,
    scale_add_gra_grads, scale_add_strip_ctrl_grads, unpack_gra_static_params,
    unpack_strip_ctrl_params,
};
use super::row_mask::{GraRowPartitionMask, preserve_full_rank_strip0_latent_basis};
use super::trajectory::{
    eval_v5_gra_3khz_trajectory_forward, eval_v5_gra_3khz_trajectory_uatt_and_grads,
    eval_v5_gra_stationary_uatt_and_grads,
};
use super::{GraGradsF64, GraParamsF64, StripCtrlGradsF64};

/// Configuration for multi-stem & `MODE_A_SWEEP` end-to-end `GRA(u)` hypernetwork training.
#[derive(Clone, Copy, Debug)]
pub struct GraTrainConfig {
    /// Active evaluation tier (`Tier::Lite..Tier::Ultra`).
    pub tier: Tier,
    /// Host `1x` sample rate in Hz (`48_000.0` canonical).
    pub sample_rate_hz: f64,
    /// Core oversampling factor (`2` = direct `HB31_LIVE` `2x`; `1` = `1x` bypass).
    pub oversample_factor: u16,
    /// Stereo output mode (`false` enables `1 -> 1` mono fast path).
    pub is_stereo: bool,
    /// Optimization iterations across all active non-center stems.
    pub steps: usize,
    /// Peak AdamW learning rate (`3.0e-2` default).
    pub lr: f64,
    /// Decoupled weight decay (`1e-4` default).
    pub weight_decay: f64,
    /// Also optimize per-strip `z_stage_*` and `W_ro_head` modulation weights (`true` default).
    pub optimize_strip_ctrl_weights: bool,
    /// Weight off-center stems strictly by audio-only `UATT(y_s, y_star)` divergence (`REQ-1.6`/`1.9`).
    pub use_audio_only_divergence_weights: bool,
    /// Deterministic multi-core parallel runner configuration (`0-ULP` `1`-vs-`N`-thread).
    pub parallel: ParallelRunnerConfig,
    /// Optional tier-partitioned `81`-row `ControlBusV5Wire` mask (`t = 0` full-rank `z_stage` /
    /// `z_head` preservation + upper-row zero-lock; `t >= 1` frozen trunk/lower rows + tier-exclusive
    /// `g_strip` & `op_t_q[4t..4t+4]` fitting).
    pub row_mask: Option<GraRowPartitionMask>,
}

impl Default for GraTrainConfig {
    fn default() -> Self {
        Self {
            tier: Tier::Lite,
            sample_rate_hz: 48_000.0,
            oversample_factor: 2,
            is_stereo: true,
            steps: 36,
            lr: 3.0e-2,
            weight_decay: 1.0e-4,
            optimize_strip_ctrl_weights: true,
            use_audio_only_divergence_weights: true,
            parallel: ParallelRunnerConfig::default(),
            row_mask: None,
        }
    }
}

/// Complete output of [`train_gra_hypernetwork_end_to_end`].
#[derive(Clone, Debug)]
pub struct GraTrainResult {
    /// Trained double-precision unified Arena 0 `GRA(u)` parameters (`V_0 == 0` locked).
    pub gra: GraParamsF64,
    /// Validated `fp16` [`ControlBusV5Wire`] verified BIBO-safe after wire quantization.
    pub control_bus_wire: ControlBusV5Wire,
    /// Final `O(P + M)` `81`-row convex-hull BIBO projection report (`vm_audit_safe == true`).
    pub bibo_report: GraBiboProjectionReport,
    /// Initial mean weighted `8-Domain UATT` loss across active non-center stems.
    pub initial_loss: f64,
    /// Final mean weighted `8-Domain UATT` loss across active non-center stems.
    pub final_loss: f64,
    /// Solved `81`-D `GRA` target vectors per input stem (in canonical input stem order).
    pub per_stem_gra_81: Vec<[f64; GRA_OUT_DELTA_DIM]>,
    /// Terminal exact `81`-D `dL / d(gra_81)` gradients per input stem (feeds `"GRAS"`).
    pub per_stem_adj_81: Vec<[f64; GRA_OUT_DELTA_DIM]>,
    /// Evaluated `8-Domain UATT` summaries per input stem at final wire-quantized `ControlBusV5Wire`.
    pub per_stem_uatt: Vec<UattTierSummary>,
}

/// Trains unified Arena 0 `ControlBusV5Wire` (`GRA(u)`, `D = 16, H = 16, M = 16, R = 8`,
/// `GRA_MAX_XI = 64`) end-to-end against `8-Domain UATT` (`w_mse == 0.0`) across stationary
/// multi-stem and `MODE_A_SWEEP` captures while freezing the `StarCenter` core at `0-ULP`
/// (`V_0 == 0` locked) and projecting onto `< 5 us` `O(P + M)` convex-hull BIBO bounds
/// (`ADR-0030`, `REQ-5.6`, `ref[train.pipeline.control-projection-fit]`).
pub fn train_gra_hypernetwork_end_to_end(
    model: &mut SonaV5ModelF64,
    stems: &[GraControlStem<'_>],
    cfg: &GraTrainConfig,
) -> Result<GraTrainResult, TrainError> {
    if stems.is_empty() {
        return Err(TrainError::InvalidDimensions {
            context: "train_gra_hypernetwork_end_to_end: stems",
            expected: 1,
            actual: 0,
        });
    }
    let active_strips = SonaV5ModelF64::tier_strip_count(cfg.tier);
    let strip_opt_range = cfg.row_mask.map_or(0..active_strips, |m| {
        m.strip_ctrl_range().start.min(active_strips)..m.strip_ctrl_range().end.min(active_strips)
    });
    if cfg.optimize_strip_ctrl_weights {
        for s in strip_opt_range.clone() {
            seed_strip_ctrl_modulation_basis(&mut model.strips[s]);
        }
        if strip_opt_range.contains(&0) {
            preserve_full_rank_strip0_latent_basis(&mut model.strips[0]);
        }
    }

    let (_, xi_dim) = fill_xi_from_controls_f64(&model.controls, &[]);
    let frozen_wire_opt =
        ((model.control_bus.flags & CTRL_BUS_V5_FLAG_ACTIVE) != 0).then_some(*model.control_bus);
    let mut gra = if (model.control_bus.flags & CTRL_BUS_V5_FLAG_ACTIVE) != 0 {
        let mut g = GraParamsF64::from_wire(&model.control_bus)?;
        g.xi_dim = xi_dim;
        g.active = xi_dim > 0;
        g
    } else {
        GraParamsF64::identity_conditioned(xi_dim)
    };
    gra.has_rat_direct = true;
    gra.enforce_anchor_invariant();
    let frozen_base_gra = gra.clone();
    let frozen_base_strips: Vec<_> = (0..active_strips).map(|s| model.strips[s]).collect();
    if let Some(ref mask) = cfg.row_mask {
        mask.restore_frozen_params(&mut gra, &frozen_base_gra);
    }

    let star_ref = stems.iter().find(|s| s.is_star_center);
    let active_indices: Vec<usize> = stems
        .iter()
        .enumerate()
        .filter(|(_, s)| !s.is_star_center && s.stem_weight > 0.0)
        .map(|(i, _)| i)
        .collect();

    let bounds = GraBiboProjectionBounds::from_v5_model(model);
    let eval_cfg = SonaV5EvalConfig {
        tier: cfg.tier,
        sample_rate_hz: cfg.sample_rate_hz,
        oversample_factor: cfg.oversample_factor,
        allow_mono_4lane: !cfg.is_stereo,
        ..SonaV5EvalConfig::default()
    };

    // Precompute basis coordinates and audio-only divergence weights for active off-center stems.
    let mut active_xis = Vec::with_capacity(active_indices.len());
    let mut active_sweeps = Vec::with_capacity(active_indices.len());
    let mut active_uatt_w = Vec::with_capacity(active_indices.len());
    for &idx in &active_indices {
        let s = &stems[idx];
        let (xi, _) = fill_xi_from_controls_f64(&model.controls, s.phys_controls);
        let sw = s.sweep_phys_ticks.map(|ticks| {
            ticks
                .iter()
                .map(|u_t| fill_xi_from_controls_f64(&model.controls, u_t).0)
                .collect::<Vec<_>>()
        });
        let lw = if cfg.use_audio_only_divergence_weights
            && let Some(sr_stem) = star_ref
        {
            compute_audio_only_stem_uatt_weights(
                sr_stem.target_l,
                sr_stem.target_r,
                s.target_l,
                s.target_r,
                cfg.sample_rate_hz,
                cfg.is_stereo,
            )
        } else {
            UattLossWeights::default()
        };
        active_xis.push(xi);
        active_sweeps.push(sw);
        active_uatt_w.push(lw);
    }

    let mut initial_loss = 0.0_f64;
    let mut best_loss = f64::INFINITY;
    let mut best_gra = gra.clone();
    let mut best_strips: Vec<_> = (0..active_strips).map(|s| model.strips[s]).collect();

    if !active_indices.is_empty() && xi_dim > 0 {
        // Prebuild per-stem UattLossEvaluator caches once across all optimization steps (`0-ULP`).
        let active_uatt_evals: Vec<std::sync::Mutex<UattLossEvaluator>> =
            deterministic_map_ordered(active_indices.len(), cfg.parallel, |k| {
                let s = &stems[active_indices[k]];
                let n = s
                    .dry_l
                    .len()
                    .min(s.dry_r.len())
                    .min(s.target_l.len())
                    .min(s.target_r.len());
                let dl = &s.dry_l[..n];
                let dr = &s.dry_r[..n];
                let tl = &s.target_l[..n];
                let tr = &s.target_r[..n];
                let dry_guide = build_dry_guide_signal(dl, dr, dl == dr);
                let uatt = UattLossEvaluator::new(
                    &dry_guide,
                    tl,
                    tr,
                    UattLossConfig {
                        sample_rate_hz: cfg.sample_rate_hz,
                        is_stereo: cfg.is_stereo,
                        ..UattLossConfig::default()
                    },
                )?;
                Ok(std::sync::Mutex::new(uatt))
            })?;

        let has_long_sweep = active_indices.iter().any(|&idx| {
            let s = &stems[idx];
            s.is_sweep && s.target_l.len() >= 16_384
        });
        let total_steps = cfg.steps.max(1);
        let lite_phase_end = if has_long_sweep
            && cfg.tier != Tier::Lite
            && total_steps >= 12
            && cfg.row_mask.is_none_or(|m| !m.freeze_shared_trunk)
        {
            ((total_steps * 2) / 3).clamp(2, total_steps.saturating_sub(4))
        } else {
            1
        };
        let lite_eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            ..eval_cfg
        };
        let mut best_lite_loss = f64::INFINITY;
        let mut best_lite_gra = gra.clone();
        let mut best_lite_strip0 = model.strips[0];

        let mut theta = Vec::new();
        pack_gra_static_params(&gra, &mut theta);
        if cfg.optimize_strip_ctrl_weights {
            for s in 0..active_strips {
                pack_strip_ctrl_params(&model.strips[s], &mut theta);
            }
        }
        let mut adam = AdamWState::new(theta.len());
        let adam_cfg = AdamWConfig {
            beta1: 0.9,
            beta2: 0.99,
            eps: 1.0e-8,
            lr_max: cfg.lr,
            lr_min: cfg.lr * 0.1,
            warmup_steps: (total_steps / 8).min(3),
            weight_decay: cfg.weight_decay,
            grad_clip_norm: 10.0,
        };
        let mut grad_buf = Vec::with_capacity(theta.len());

        for step in 0..total_steps {
            if step == lite_phase_end && lite_phase_end > 1 && best_lite_loss.is_finite() {
                gra = best_lite_gra.clone();
                model.strips[0] = best_lite_strip0;
                theta.clear();
                pack_gra_static_params(&gra, &mut theta);
                if cfg.optimize_strip_ctrl_weights {
                    for s in 0..active_strips {
                        pack_strip_ctrl_params(&model.strips[s], &mut theta);
                    }
                }
                adam = AdamWState::new(theta.len());
            }
            let in_lite_phase = step > 0 && step < lite_phase_end;
            let step_eval_cfg = if in_lite_phase {
                &lite_eval_cfg
            } else {
                &eval_cfg
            };
            let step_strips = SonaV5ModelF64::tier_strip_count(step_eval_cfg.tier);

            let per_stem = deterministic_map_ordered(active_indices.len(), cfg.parallel, |k| {
                let s = &stems[active_indices[k]];
                let n = s
                    .dry_l
                    .len()
                    .min(s.dry_r.len())
                    .min(s.target_l.len())
                    .min(s.target_r.len());
                let dl = &s.dry_l[..n];
                let dr = &s.dry_r[..n];
                let mut uatt = active_uatt_evals[k]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let lw = &active_uatt_w[k];
                if s.is_sweep
                    && let Some(ref xi_ticks) = active_sweeps[k]
                {
                    let out = eval_v5_gra_3khz_trajectory_uatt_and_grads(
                        model,
                        &gra,
                        xi_ticks,
                        dl,
                        dr,
                        step_eval_cfg,
                        true,
                        &mut uatt,
                        lw,
                    )?;
                    Ok((out.loss.total, out.gra_grads, out.strip_ctrl_grads))
                } else {
                    let out = eval_v5_gra_stationary_uatt_and_grads(
                        model,
                        &gra,
                        &active_xis[k],
                        dl,
                        dr,
                        step_eval_cfg,
                        &mut uatt,
                        lw,
                    )?;
                    Ok((out.loss.total, out.gra_grads, out.strip_ctrl_grads))
                }
            })?;

            let mut total_loss = 0.0_f64;
            let mut total_w = 0.0_f64;
            let mut agg_gra = GraGradsF64::zero();
            let mut agg_ctrl = Box::new([StripCtrlGradsF64::zero(); SONA_V5_STRIPS_ULTRA]);

            // Strict canonical ascending order guarantees 0-ULP 1-vs-N-thread parity.
            for (k, (loss_k, gg, scg)) in per_stem.into_iter().enumerate() {
                let w = stems[active_indices[k]].stem_weight;
                total_loss += w * loss_k;
                total_w += w;
                scale_add_gra_grads(&mut agg_gra, &gg, w);
                if cfg.optimize_strip_ctrl_weights {
                    for s in 0..step_strips {
                        scale_add_strip_ctrl_grads(&mut agg_ctrl[s], &scg[s], w);
                    }
                }
            }
            let inv_w = if total_w > 0.0 { 1.0 / total_w } else { 1.0 };
            let mean_loss = total_loss * inv_w;
            if step == 0 {
                initial_loss = mean_loss;
            }
            if in_lite_phase {
                if mean_loss < best_lite_loss {
                    best_lite_loss = mean_loss;
                    best_lite_gra = gra.clone();
                    best_lite_strip0 = model.strips[0];
                }
            } else if mean_loss < best_loss {
                best_loss = mean_loss;
                best_gra = gra.clone();
                for s in 0..active_strips {
                    best_strips[s] = model.strips[s];
                }
            }
            if step + 1 == total_steps {
                break;
            }

            if let Some(ref mask) = cfg.row_mask {
                mask.mask_gra_grads(&mut agg_gra);
                for s in 0..active_strips {
                    if !strip_opt_range.contains(&s) {
                        agg_ctrl[s] = StripCtrlGradsF64::zero();
                    }
                }
            }
            grad_buf.clear();
            pack_gra_static_grads(&agg_gra, gra.xi_dim, gra.has_rat_direct, &mut grad_buf);
            if cfg.optimize_strip_ctrl_weights {
                for s in 0..active_strips {
                    pack_strip_ctrl_grads(&agg_ctrl[s], &mut grad_buf);
                }
            }
            for g in &mut grad_buf {
                *g = if g.is_finite() { *g * inv_w } else { 0.0 };
            }
            let lr_t = cosine_lr_with_warmup(step, total_steps, &adam_cfg);
            adam.step_u(&mut theta, &mut grad_buf, lr_t, &adam_cfg, None);

            let mut cursor = 0_usize;
            unpack_gra_static_params(&mut gra, &theta, &mut cursor);
            if cfg.optimize_strip_ctrl_weights {
                for s in 0..active_strips {
                    unpack_strip_ctrl_params(&mut model.strips[s], &theta, &mut cursor);
                }
                if strip_opt_range.contains(&0) && cfg.row_mask.is_some() {
                    preserve_full_rank_strip0_latent_basis(&mut model.strips[0]);
                }
            }
            if let Some(ref mask) = cfg.row_mask {
                mask.restore_frozen_params(&mut gra, &frozen_base_gra);
                for (s, &frozen_st) in frozen_base_strips.iter().enumerate() {
                    if !strip_opt_range.contains(&s) {
                        model.strips[s] = frozen_st;
                    }
                }
            }
            let _ = gra.project_bibo_in_place(&bounds, Some(&model.controls));
            if let Some(ref mask) = cfg.row_mask {
                mask.restore_frozen_params(&mut gra, &frozen_base_gra);
            }

            theta.clear();
            pack_gra_static_params(&gra, &mut theta);
            if cfg.optimize_strip_ctrl_weights {
                for s in 0..active_strips {
                    pack_strip_ctrl_params(&model.strips[s], &mut theta);
                }
            }
        }
    } else {
        best_loss = 0.0;
    }

    // Restore best checkpoint, project onto O(P+M) BIBO bounds, encode & post-fp16 verify wire.
    gra = best_gra;
    for s in 0..active_strips {
        model.strips[s] = if strip_opt_range.contains(&s) {
            best_strips[s]
        } else {
            frozen_base_strips[s]
        };
    }
    if cfg.optimize_strip_ctrl_weights && strip_opt_range.contains(&0) && cfg.row_mask.is_some() {
        preserve_full_rank_strip0_latent_basis(&mut model.strips[0]);
    }
    if let Some(ref mask) = cfg.row_mask {
        mask.restore_frozen_params(&mut gra, &frozen_base_gra);
    }
    let _ = gra.project_bibo_in_place(&bounds, Some(&model.controls));
    if let Some(ref mask) = cfg.row_mask {
        mask.restore_frozen_params(&mut gra, &frozen_base_gra);
    }
    let mut wire = gra.to_wire()?;
    let mut bibo_report =
        project_control_bus_v5_wire_bibo(&mut wire, &bounds, Some(&model.controls))?;
    if let Some(ref mask) = cfg.row_mask {
        let base_w = frozen_wire_opt.unwrap_or(wire);
        mask.restore_frozen_wire(&mut wire, &base_w);
        bibo_report = project_control_bus_v5_wire_bibo(&mut wire, &bounds, Some(&model.controls))?;
        if mask.freeze_shared_trunk
            && let Some(ref fw) = frozen_wire_opt
        {
            mask.restore_frozen_wire(&mut wire, fw);
        }
    }
    gra = GraParamsF64::from_wire(&wire)?;
    *model.control_bus = wire;

    // Collect canonical per-stem 81-D targets, terminal gradients, and wire-quantized UATT summaries.
    let eval_results = deterministic_map_ordered(stems.len(), cfg.parallel, |idx| {
        let s = &stems[idx];
        let n = s
            .dry_l
            .len()
            .min(s.dry_r.len())
            .min(s.target_l.len())
            .min(s.target_r.len());
        let dl = &s.dry_l[..n];
        let dr = &s.dry_r[..n];
        let tl = &s.target_l[..n];
        let tr = &s.target_r[..n];
        let dry_guide = build_dry_guide_signal(dl, dr, dl == dr);
        let uatt_eval =
            UattEvaluator::new(&dry_guide, tl, tr, cfg.sample_rate_hz, 0.0, cfg.is_stereo)?;

        if s.is_sweep
            && let Some(ticks) = s.sweep_phys_ticks
        {
            let xi_ticks: Vec<[f64; GRA_MAX_XI]> = ticks
                .iter()
                .map(|u_t| fill_xi_from_controls_f64(&model.controls, u_t).0)
                .collect();
            let mid_xi = xi_ticks
                .get(xi_ticks.len() / 2)
                .copied()
                .unwrap_or([0.0; GRA_MAX_XI]);
            let (_, g81_mid) = eval_gra_static_forward_f64(&gra, &mid_xi);
            let (ol, or) = eval_v5_gra_3khz_trajectory_forward(
                model, &gra, &xi_ticks, dl, dr, &eval_cfg, true,
            )?;
            let summary = uatt_eval.evaluate(cfg.tier, &ol, &or, false)?;
            Ok((g81_mid, [0.0; GRA_OUT_DELTA_DIM], summary))
        } else {
            let (xi, _) = if s.is_star_center {
                ([0.0; GRA_MAX_XI], xi_dim)
            } else {
                fill_xi_from_controls_f64(&model.controls, s.phys_controls)
            };
            let mut uatt_loss = UattLossEvaluator::new(
                &dry_guide,
                tl,
                tr,
                UattLossConfig {
                    sample_rate_hz: cfg.sample_rate_hz,
                    is_stereo: cfg.is_stereo,
                    ..UattLossConfig::default()
                },
            )?;
            let out = eval_v5_gra_stationary_uatt_and_grads(
                model,
                &gra,
                &xi,
                dl,
                dr,
                &eval_cfg,
                &mut uatt_loss,
                &UattLossWeights::default(),
            )?;
            let summary = uatt_eval.evaluate(cfg.tier, &out.out_l, &out.out_r, false)?;
            Ok((out.gra_81, out.adj_gra_81, summary))
        }
    })?;

    let mut per_stem_gra_81 = Vec::with_capacity(stems.len());
    let mut per_stem_adj_81 = Vec::with_capacity(stems.len());
    let mut per_stem_uatt = Vec::with_capacity(stems.len());
    for (g81, a81, sum) in eval_results {
        per_stem_gra_81.push(g81);
        per_stem_adj_81.push(a81);
        per_stem_uatt.push(sum);
    }

    Ok(GraTrainResult {
        gra,
        control_bus_wire: wire,
        bibo_report,
        initial_loss,
        final_loss: best_loss,
        per_stem_gra_81,
        per_stem_adj_81,
        per_stem_uatt,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::bin::ControlClampDescriptorWire;
    use dnam_vm::control::descriptor::compute_scale_offset_norm;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::F32;

    use crate::solver::gra::anchor::{
        AnchorCoTrainConfig, build_panama_rows_from_gra_81, decode_sweep_knots_to_3khz_ticks,
        run_anchor_co_training,
    };

    use super::*;

    fn make_range_desc(min: f32, max: f32, def: f32) -> ControlClampDescriptorWire {
        let (scale, offset) = compute_scale_offset_norm(min, max);
        let mut w = ControlClampDescriptorWire::new_zeroed();
        w.ctrl_kind = 0;
        w.lobatto_degree = 3;
        w.default_val = F32::new(def);
        w.safe_min_base = F32::new(min);
        w.safe_max_base = F32::new(max);
        w.scale_norm = F32::new(scale);
        w.offset_norm = F32::new(offset);
        w.anchor_nodes_norm = [F32::new(0.0), F32::new(-1.0), F32::new(1.0)];
        w
    }

    #[test]
    fn test_anchor_co_train_and_multi_stem_gra_1_vs_4_thread_0ulp_parity() {
        let sr = 48_000.0;
        let n = 1_024_usize;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.35 * (TAU * 220.0 * t).sin() + 0.25 * (TAU * 910.0 * t).cos()
            })
            .collect();

        // Base model with unity-like Strip 0 and 2 controls.
        let mut base = SonaV5ModelF64::new(sr);
        base.oversample_factor = 1;
        base.controls = vec![
            make_range_desc(0.0, 1.0, 0.5),
            make_range_desc(0.0, 1.0, 0.5),
        ];
        base.strips[0].w_in_mid = [0.6, 0.5, 0.4, 0.3];
        for c in 0..4 {
            base.strips[0].stages_s[c].drive = [1.2; 4];
            base.strips[0].stages_s[c].lin_mix = [0.35; 4];
        }
        base.strips[0].w_ro_lr[0][12] = 0.65;
        base.strips[0].w_ro_lr[1][12] = 0.65;

        // Synthesize 4 stems: StarCenter (0.5, 0.5) + 3 off-center gain/drive variations.
        let synth = |u0: f64, u1: f64| -> Vec<f64> {
            let drv = 1.0 + 1.8 * u0;
            let gain = 0.45 + 0.45 * u1;
            dry.iter().map(|&x| (drv * x).tanh() * gain).collect()
        };
        let t_star = synth(0.5, 0.5);
        let t_lo = synth(0.1, 0.2);
        let t_hi = synth(0.9, 0.85);
        let t_mix = synth(0.85, 0.2);

        let u_star = [0.5, 0.5];
        let u_lo = [0.1, 0.2];
        let u_hi = [0.9, 0.85];
        let u_mix = [0.85, 0.2];
        let stems = [
            GraControlStem {
                stem_id: "s0_star",
                is_star_center: true,
                is_sweep: false,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &t_star,
                target_r: &t_star,
                phys_controls: &u_star,
                sweep_phys_ticks: None,
                stem_weight: 1.0,
            },
            GraControlStem {
                stem_id: "s1_lo",
                is_star_center: false,
                is_sweep: false,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &t_lo,
                target_r: &t_lo,
                phys_controls: &u_lo,
                sweep_phys_ticks: None,
                stem_weight: 1.0,
            },
            GraControlStem {
                stem_id: "s2_hi",
                is_star_center: false,
                is_sweep: false,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &t_hi,
                target_r: &t_hi,
                phys_controls: &u_hi,
                sweep_phys_ticks: None,
                stem_weight: 1.0,
            },
            GraControlStem {
                stem_id: "s3_mix",
                is_star_center: false,
                is_sweep: false,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &t_mix,
                target_r: &t_mix,
                phys_controls: &u_mix,
                sweep_phys_ticks: None,
                stem_weight: 1.0,
            },
        ];

        // 1. Anchor co-training 1-thread == 4-thread 0-ULP parity.
        let ac_cfg_1 = AnchorCoTrainConfig {
            sample_rate_hz: sr,
            oversample_factor: 1,
            is_stereo: false,
            k_anchor: 6,
            steps: 5,
            lr: 4.0e-2,
            parallel: ParallelRunnerConfig::with_threads(1),
            ..AnchorCoTrainConfig::default()
        };
        let ac_cfg_4 = AnchorCoTrainConfig {
            parallel: ParallelRunnerConfig::with_threads(4),
            ..ac_cfg_1
        };
        let ac1 = run_anchor_co_training(&base, &stems, &ac_cfg_1).unwrap();
        let ac4 = run_anchor_co_training(&base, &stems, &ac_cfg_4).unwrap();
        assert_eq!(ac1.control_bus_wire, ac4.control_bus_wire);
        assert!(ac1.bibo_report.vm_audit_safe);
        assert!(
            ac1.final_loss < ac1.initial_loss,
            "anchor co-training must reduce loss"
        );

        // 2. Multi-stem GRA end-to-end 1-thread == 4-thread 0-ULP parity + NW-PANAMA row bridge.
        let mut m1 = ac1.model.clone();
        let mut m4 = ac1.model.clone();
        let tr_cfg_1 = GraTrainConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            is_stereo: false,
            steps: 6,
            lr: 3.0e-2,
            parallel: ParallelRunnerConfig::with_threads(1),
            ..GraTrainConfig::default()
        };
        let tr_cfg_4 = GraTrainConfig {
            parallel: ParallelRunnerConfig::with_threads(4),
            ..tr_cfg_1
        };
        let r1 = train_gra_hypernetwork_end_to_end(&mut m1, &stems, &tr_cfg_1).unwrap();
        let r4 = train_gra_hypernetwork_end_to_end(&mut m4, &stems, &tr_cfg_4).unwrap();
        assert_eq!(r1.control_bus_wire, r4.control_bus_wire);
        assert!(r1.bibo_report.vm_audit_safe);
        assert!(r1.per_stem_gra_81[0].iter().all(|&v| v.to_bits() == 0));

        let panama_rows = build_panama_rows_from_gra_81(&stems, &r1.per_stem_gra_81);
        assert_eq!(panama_rows.len(), 4);

        // Verify knot decoding for both continuous range and discrete switch controls.
        let knots = vec![vec![0.0, 0.0], vec![1.0, 1.0]];
        let ticks = decode_sweep_knots_to_3khz_ticks(&knots, &[0, 1], 128, sr);
        assert_eq!(ticks.len(), 8);
        assert_eq!(ticks[0][1], 0.0);
        assert_eq!(ticks[ticks.len() - 1][1], 1.0);
        assert!(ticks[4][0] > 0.4 && ticks[4][0] < 0.7);
    }
}
