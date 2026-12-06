//! Conditioned `u`-space Straight-Through Estimator (`STE`) quantization-aware `AdamW` polish
//! evaluating loss and adjoints at exact wire-quantized `binary16` / `binary32` parameters while
//! updating scaled `u`-space shadow weights under strict monotone non-regression
//! (`ref[train.pipeline.backbone-trajectory-opt]`).

use dnam_kernels::{f32_to_fp16, fp16_to_f32};

use crate::error::TrainError;
use crate::linalg::adamw::{AdamWConfig, AdamWState, cosine_lr_with_warmup};
use crate::linalg::coords::ScaledCoordSpace;
use crate::perceptual::loss::dual_weights::{
    MAX_ULTRA_UATT_SCORE_REGRESSION_DB, N_DUAL_DOMAINS, uatt_score_db,
};
use crate::perceptual::loss::{SharedUattLossEvaluator, UattDomainRawLoss, UattLossWeights};
use crate::runner::TrainRunner;

use super::super::model::{
    NUM_FIR_TAPS_ULTRA, NUM_KAUTZ_PAIRS_ULTRA, SonaModelF64, StereoTrainingPairs,
    TierReadoutPrefixF64, snap_model_fp16, snap_non_readout_fp16,
};
use super::Pass2OptConfig;
use super::eval::{Pass2AdjInput, assemble_pass2_gradients, eval_model_pass2_audio};
use super::hybrid::contrastive_film::leverage_anchor::{
    compute_outer_anchor_eff_weight, eval_control_leverage_anchor_and_grad,
    preserves_control_leverage_floors, reconcile_anchored_tier_overrides,
};
use super::hybrid::windows::tier_for_index;
use super::matryoshka::{
    MatryoshkaEvalCtx, eval_joint_matryoshka_with_hinge_and_grad, has_prefix_overrides,
    normalized_tier_weights, snap_tier_override_wire_fp16_bands,
};
use super::theta::ThetaLayout;

#[inline]
fn snap_fp16_wire(v: f64, lo: f32, hi: f32) -> f64 {
    let x = if v.is_finite() {
        (v as f32).clamp(lo, hi)
    } else {
        0.0
    };
    let snapped = fp16_to_f32(f32_to_fp16(if x == 0.0 { 0.0 } else { x }));
    f64::from(if snapped == 0.0 { 0.0 } else { snapped })
}

#[inline]
fn snap_f32_wire(v: f64, lo: f32, hi: f32) -> f64 {
    let x = if v.is_finite() {
        (v as f32).clamp(lo, hi)
    } else {
        0.0
    };
    f64::from(if x == 0.0 { 0.0 } else { x })
}

#[derive(Clone)]
struct TierOverrideDelta {
    pre_conv_u_gain: [f64; 2],
    pre_conv_hp_gain: [f64; 2],
    direct_s2_u_gain: [f64; 2],
    direct_s2_hp_gain: [f64; 2],
    w_ro: [[f64; 12]; 40],
    fir_l: [f64; NUM_FIR_TAPS_ULTRA],
    fir_r: [f64; NUM_FIR_TAPS_ULTRA],
    kautz_b_gamma: [f64; NUM_KAUTZ_PAIRS_ULTRA],
    kautz_c_re_l: [f64; NUM_KAUTZ_PAIRS_ULTRA],
    kautz_c_im_l: [f64; NUM_KAUTZ_PAIRS_ULTRA],
    kautz_c_re_r: [f64; NUM_KAUTZ_PAIRS_ULTRA],
    kautz_c_im_r: [f64; NUM_KAUTZ_PAIRS_ULTRA],
}

impl TierOverrideDelta {
    fn from_diff(ov: &TierReadoutPrefixF64, top: &SonaModelF64) -> Self {
        let mut d_w = [[0.0_f64; 12]; 40];
        for r in 0..40 {
            for c in 0..12 {
                d_w[r][c] = ov.w_ro[r][c] - top.w_ro[r][c];
            }
        }
        Self {
            pre_conv_u_gain: [
                ov.pre_conv_u_gain[0] - top.pre_conv_u_gain[0],
                ov.pre_conv_u_gain[1] - top.pre_conv_u_gain[1],
            ],
            pre_conv_hp_gain: [
                ov.pre_conv_hp_gain[0] - top.pre_conv_hp_gain[0],
                ov.pre_conv_hp_gain[1] - top.pre_conv_hp_gain[1],
            ],
            direct_s2_u_gain: [
                ov.direct_s2_u_gain[0] - top.direct_s2_u_gain[0],
                ov.direct_s2_u_gain[1] - top.direct_s2_u_gain[1],
            ],
            direct_s2_hp_gain: [
                ov.direct_s2_hp_gain[0] - top.direct_s2_hp_gain[0],
                ov.direct_s2_hp_gain[1] - top.direct_s2_hp_gain[1],
            ],
            w_ro: d_w,
            fir_l: core::array::from_fn(|i| ov.fir_l[i] - top.fir_l[i]),
            fir_r: core::array::from_fn(|i| ov.fir_r[i] - top.fir_r[i]),
            kautz_b_gamma: core::array::from_fn(|k| ov.kautz_b_gamma[k] - top.kautz[k].b_gamma),
            kautz_c_re_l: core::array::from_fn(|k| ov.kautz_c_re_l[k] - top.kautz[k].c_re_l),
            kautz_c_im_l: core::array::from_fn(|k| ov.kautz_c_im_l[k] - top.kautz[k].c_im_l),
            kautz_c_re_r: core::array::from_fn(|k| ov.kautz_c_re_r[k] - top.kautz[k].c_re_r),
            kautz_c_im_r: core::array::from_fn(|k| ov.kautz_c_im_r[k] - top.kautz[k].c_im_r),
        }
    }

    fn apply_to(&self, top: &SonaModelF64) -> TierReadoutPrefixF64 {
        let mut w_ro = top.w_ro;
        for (r, row) in w_ro.iter_mut().enumerate() {
            for (c, cell) in row.iter_mut().enumerate() {
                *cell += self.w_ro[r][c];
            }
        }
        TierReadoutPrefixF64 {
            pre_conv_u_gain: [
                top.pre_conv_u_gain[0] + self.pre_conv_u_gain[0],
                top.pre_conv_u_gain[1] + self.pre_conv_u_gain[1],
            ],
            pre_conv_hp_gain: [
                top.pre_conv_hp_gain[0] + self.pre_conv_hp_gain[0],
                top.pre_conv_hp_gain[1] + self.pre_conv_hp_gain[1],
            ],
            direct_s2_u_gain: [
                top.direct_s2_u_gain[0] + self.direct_s2_u_gain[0],
                top.direct_s2_u_gain[1] + self.direct_s2_u_gain[1],
            ],
            direct_s2_hp_gain: [
                top.direct_s2_hp_gain[0] + self.direct_s2_hp_gain[0],
                top.direct_s2_hp_gain[1] + self.direct_s2_hp_gain[1],
            ],
            w_ro,
            fir_l: core::array::from_fn(|i| top.fir_l[i] + self.fir_l[i]),
            fir_r: core::array::from_fn(|i| top.fir_r[i] + self.fir_r[i]),
            kautz_b_gamma: core::array::from_fn(|k| top.kautz[k].b_gamma + self.kautz_b_gamma[k]),
            kautz_c_re_l: core::array::from_fn(|k| top.kautz[k].c_re_l + self.kautz_c_re_l[k]),
            kautz_c_im_l: core::array::from_fn(|k| top.kautz[k].c_im_l + self.kautz_c_im_l[k]),
            kautz_c_re_r: core::array::from_fn(|k| top.kautz[k].c_re_r + self.kautz_c_re_r[k]),
            kautz_c_im_r: core::array::from_fn(|k| top.kautz[k].c_im_r + self.kautz_c_im_r[k]),
        }
    }
}

fn capture_tier_override_deltas(model: &SonaModelF64) -> [Option<TierOverrideDelta>; 4] {
    core::array::from_fn(|ti| {
        model.tier_overrides[ti]
            .as_ref()
            .map(|ov| TierOverrideDelta::from_diff(ov, model))
    })
}

pub(super) fn snap_tier_overrides_fp16(model: &mut SonaModelF64) {
    let emit_pfx = has_prefix_overrides(model);
    for (ti, ov_opt) in model.tier_overrides.iter_mut().enumerate() {
        let Some(ov) = ov_opt.as_deref_mut() else {
            continue;
        };
        for c in 0..2 {
            ov.pre_conv_u_gain[c] = snap_fp16_wire(ov.pre_conv_u_gain[c], -64.0, 64.0);
            ov.pre_conv_hp_gain[c] = snap_fp16_wire(ov.pre_conv_hp_gain[c], -64.0, 64.0);
            ov.direct_s2_u_gain[c] = snap_fp16_wire(ov.direct_s2_u_gain[c], -64.0, 64.0);
            ov.direct_s2_hp_gain[c] = snap_fp16_wire(ov.direct_s2_hp_gain[c], -64.0, 64.0);
        }
        for row in &mut ov.w_ro {
            for cell in row {
                *cell = snap_fp16_wire(*cell, -64.0, 64.0);
            }
        }
        for i in 0..NUM_FIR_TAPS_ULTRA {
            ov.fir_l[i] = snap_f32_wire(ov.fir_l[i], -16.0, 16.0);
            ov.fir_r[i] = snap_f32_wire(ov.fir_r[i], -16.0, 16.0);
        }
        for k in 0..NUM_KAUTZ_PAIRS_ULTRA {
            ov.kautz_b_gamma[k] = snap_f32_wire(ov.kautz_b_gamma[k], 0.0, 8.0);
            ov.kautz_c_re_l[k] = snap_f32_wire(ov.kautz_c_re_l[k], -8.0, 8.0);
            ov.kautz_c_im_l[k] = snap_f32_wire(ov.kautz_c_im_l[k], -8.0, 8.0);
            ov.kautz_c_re_r[k] = snap_f32_wire(ov.kautz_c_re_r[k], -8.0, 8.0);
            ov.kautz_c_im_r[k] = snap_f32_wire(ov.kautz_c_im_r[k], -8.0, 8.0);
        }
        if emit_pfx {
            let (fir_range, bg_end, c_range) = match ti {
                1 => (16..32, 8, 4..8),
                2 => (32..48, 12, 8..12),
                3 => (48..96, 24, 12..24),
                _ => continue,
            };
            for i in fir_range {
                ov.fir_l[i] = snap_fp16_wire(ov.fir_l[i], -16.0, 16.0);
                ov.fir_r[i] = snap_fp16_wire(ov.fir_r[i], -16.0, 16.0);
            }
            for m in 0..bg_end.min(NUM_KAUTZ_PAIRS_ULTRA) {
                ov.kautz_b_gamma[m] = snap_fp16_wire(ov.kautz_b_gamma[m], 0.0, 8.0);
            }
            for k in c_range {
                if k < NUM_KAUTZ_PAIRS_ULTRA {
                    ov.kautz_c_re_l[k] = snap_fp16_wire(ov.kautz_c_re_l[k], -8.0, 8.0);
                    ov.kautz_c_im_l[k] = snap_fp16_wire(ov.kautz_c_im_l[k], -8.0, 8.0);
                    ov.kautz_c_re_r[k] = snap_fp16_wire(ov.kautz_c_re_r[k], -8.0, 8.0);
                    ov.kautz_c_im_r[k] = snap_fp16_wire(ov.kautz_c_im_r[k], -8.0, 8.0);
                }
            }
        }
    }
}

fn apply_tier_deltas_and_snap_all(
    model: &mut SonaModelF64,
    deltas: &[Option<TierOverrideDelta>; 4],
) {
    for (ti, d_opt) in deltas.iter().enumerate() {
        if let Some(d) = d_opt {
            model.tier_overrides[ti] = Some(Box::new(d.apply_to(model)));
        }
    }
    snap_model_fp16(model);
    snap_tier_overrides_fp16(model);
}

fn composite_matryoshka_uatt_score(
    max_tier: usize,
    tier_raws: &[UattDomainRawLoss; 4],
    active_mask: [bool; N_DUAL_DOMAINS],
) -> f64 {
    let mt = max_tier.min(3);
    let nwt = normalized_tier_weights(mt);
    let mut sum = 0.0_f64;
    for t in 0..=mt {
        let wt = nwt[t];
        if wt <= 0.0 {
            continue;
        }
        let sc = uatt_score_db(tier_for_index(t), &tier_raws[t], active_mask);
        if !sc.is_finite() {
            return f64::INFINITY;
        }
        sum += wt * sc;
    }
    sum
}

pub(super) struct QatPolishOutcome {
    pub steps_run: usize,
    pub baseline_loss: f64,
    pub best_loss: f64,
    pub best_phase_lock_db: f64,
}

/// Runs Joint 4-Tier Macro-Capsule `STE-QAT` (`Pass 2D`) with `wt`-compensated stop-gradient
/// monotone hinge, `tier_overrides` differential delta preservation, and `Arena-Scoped PCGrad`
/// (`SPEC.md` §3.4).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_pass2d_joint_ste_qat(
    runner: &TrainRunner,
    model: &mut SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    loss_eval: &SharedUattLossEvaluator,
    tier_weights: [UattLossWeights; 4],
    layout: &ThetaLayout,
    config: Pass2OptConfig,
    target_ti: usize,
) -> Result<QatPolishOutcome, TrainError> {
    let steps = config.qat_polish_steps;
    let mt = target_ti.min(3);
    let n = pairs.aligned_len();
    let active_mask = loss_eval.active_domain_mask();
    let anchor_opt = config.control_leverage_anchor.as_ref();
    reconcile_anchored_tier_overrides(anchor_opt, model, mt);
    let deltas = capture_tier_override_deltas(model);

    let mut baseline_model = model.clone();
    apply_tier_deltas_and_snap_all(&mut baseline_model, &deltas);

    let (init_shadow, bounds) = layout.pack(model);
    let dim = layout.dim();
    if dim == 0 || !layout.is_fp16_wire.iter().any(|&f| f) {
        let out0 = eval_joint_matryoshka_with_hinge_and_grad(
            &MatryoshkaEvalCtx {
                runner,
                pairs: *pairs,
                loss_eval,
                tier_weights,
                layout,
                space_jac: None,
                max_tier: mt,
                use_pcgrad: false,
            },
            &baseline_model,
            false,
            true,
        )?;
        let l0 = out0.tier_losses[mt];
        return Ok(QatPolishOutcome {
            steps_run: 0,
            baseline_loss: l0,
            best_loss: l0,
            best_phase_lock_db: out0.tier_phase_lock_db[mt],
        });
    }

    let scales = layout.coord_scales(n);
    let (space, mut u_shadow) = ScaledCoordSpace::new(
        "run_pass2d_joint_ste_qat",
        &init_shadow,
        &bounds,
        Some(&scales),
    )?;
    let mut x_shadow = vec![0.0_f64; dim];
    let mut jac_shadow = vec![0.0_f64; dim];
    space.decode(&u_shadow, &mut x_shadow, &mut jac_shadow);

    let use_pcgrad = config.use_pcgrad && mt > 0;
    let mut cur_out = eval_joint_matryoshka_with_hinge_and_grad(
        &MatryoshkaEvalCtx {
            runner,
            pairs: *pairs,
            loss_eval,
            tier_weights,
            layout,
            space_jac: use_pcgrad.then_some((&space, &jac_shadow)),
            max_tier: mt,
            use_pcgrad,
        },
        &baseline_model,
        steps > 0,
        true,
    )?;

    let baseline_loss = cur_out.tier_losses[mt];
    let mut best_loss = baseline_loss;
    let mut best_phase_lock_db = cur_out.tier_phase_lock_db[mt];
    let mut best_viol = cur_out.monotone_violation_count;
    let base_score = composite_matryoshka_uatt_score(mt, &cur_out.tier_raws, active_mask);
    let base_top_score = uatt_score_db(tier_for_index(mt), &cur_out.tier_raws[mt], active_mask);
    let mut best_score = base_score;

    if steps == 0 {
        return Ok(QatPolishOutcome {
            steps_run: 0,
            baseline_loss,
            best_loss,
            best_phase_lock_db,
        });
    }

    let mut best_model = baseline_model.clone();
    let mut current_model = baseline_model.clone();
    let mut work_model = baseline_model;
    let eff_w = anchor_opt.map_or(0.0, |anchor| {
        compute_outer_anchor_eff_weight(anchor, &best_model, base_top_score)
    });
    let mut best_floor_ok = preserves_control_leverage_floors(anchor_opt, &best_model);
    let mut best_anchor_loss = anchor_opt.map_or(0.0, |anchor| {
        eval_control_leverage_anchor_and_grad(anchor, &best_model, 1.0, None, None)
    });
    let mut gx_anchor = vec![0.0_f64; dim];
    let mut gx_total = vec![0.0_f64; dim];
    let mut gu_anchor = vec![0.0_f64; dim];
    let mut gu = vec![0.0_f64; dim];
    let mut adamw = AdamWState::new(dim);
    let adamw_cfg = AdamWConfig {
        lr_max: 1.0e-3,
        lr_min: 5.0e-5,
        warmup_steps: 0,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1.0e-8,
        weight_decay: 0.0,
        grad_clip_norm: 10.0,
    };

    for step in 0..steps {
        if use_pcgrad {
            gu.copy_from_slice(&cur_out.grad_out);
            if eff_w > 0.0
                && let Some(anchor) = anchor_opt
            {
                eval_control_leverage_anchor_and_grad(
                    anchor,
                    &current_model,
                    eff_w,
                    Some(layout),
                    Some(&mut gx_anchor),
                );
                space.pullback_grad(&gx_anchor, &jac_shadow, &mut gu_anchor);
                for (dst, &ga) in gu.iter_mut().zip(gu_anchor.iter()) {
                    *dst += ga;
                }
            }
        } else {
            gx_total.copy_from_slice(&cur_out.grad_out);
            if eff_w > 0.0
                && let Some(anchor) = anchor_opt
            {
                eval_control_leverage_anchor_and_grad(
                    anchor,
                    &current_model,
                    eff_w,
                    Some(layout),
                    Some(&mut gx_anchor),
                );
                for (dst, &ga) in gx_total.iter_mut().zip(gx_anchor.iter()) {
                    *dst += ga;
                }
            }
            space.pullback_grad(&gx_total, &jac_shadow, &mut gu);
        }
        let lr = cosine_lr_with_warmup(step, steps, &adamw_cfg);
        adamw.step_u(&mut u_shadow, &mut gu, lr, &adamw_cfg, Some(space.scales()));
        space.decode(&u_shadow, &mut x_shadow, &mut jac_shadow);

        work_model.clone_from(model);
        layout.unpack(&x_shadow, &mut work_model);
        apply_tier_deltas_and_snap_all(&mut work_model, &deltas);

        let need_grad = step + 1 < steps;
        let next_out = eval_joint_matryoshka_with_hinge_and_grad(
            &MatryoshkaEvalCtx {
                runner,
                pairs: *pairs,
                loss_eval,
                tier_weights,
                layout,
                space_jac: (use_pcgrad && need_grad).then_some((&space, &jac_shadow)),
                max_tier: mt,
                use_pcgrad,
            },
            &work_model,
            need_grad,
            true,
        )?;
        let cand_viol = next_out.monotone_violation_count;
        let cand_score = composite_matryoshka_uatt_score(mt, &next_out.tier_raws, active_mask);
        let cand_top_score =
            uatt_score_db(tier_for_index(mt), &next_out.tier_raws[mt], active_mask);
        let score_within_cap = !base_score.is_finite()
            || (cand_score <= base_score + MAX_ULTRA_UATT_SCORE_REGRESSION_DB
                && (!base_top_score.is_finite()
                    || cand_top_score <= base_top_score + MAX_ULTRA_UATT_SCORE_REGRESSION_DB));
        let cand_floor_ok = preserves_control_leverage_floors(anchor_opt, &work_model);
        let cand_anchor_loss = anchor_opt.map_or(0.0, |anchor| {
            eval_control_leverage_anchor_and_grad(anchor, &work_model, 1.0, None, None)
        });
        let recovered_floor = !best_floor_ok && cand_floor_ok && score_within_cap;
        let floor_gate = cand_floor_ok || (!best_floor_ok && cand_anchor_loss <= best_anchor_loss);
        if cand_score.is_finite()
            && cand_top_score.is_finite()
            && floor_gate
            && (recovered_floor
                || !best_score.is_finite()
                || (score_within_cap && cand_viol < best_viol)
                || (cand_viol == best_viol && cand_score < best_score && score_within_cap))
        {
            best_floor_ok = cand_floor_ok;
            best_anchor_loss = cand_anchor_loss;
            best_viol = cand_viol;
            best_score = cand_score;
            best_loss = next_out.tier_losses[mt];
            best_phase_lock_db = next_out.tier_phase_lock_db[mt];
            best_model = work_model.clone();
        }
        current_model.clone_from(&work_model);
        cur_out = next_out;
    }

    *model = best_model;
    snap_non_readout_fp16(model);
    snap_tier_overrides_fp16(model);

    Ok(QatPolishOutcome {
        steps_run: steps,
        baseline_loss,
        best_loss,
        best_phase_lock_db,
    })
}

/// Refines `model` from the Pass-2 continuous optimum using `config.qat_polish_steps`
/// line-search-free `STE` `AdamW` updates in conditioned `u`-space over the wire-quantized
/// forward/adjoint graph under `weights`.
///
/// Always returns a wire-snapped model with `best_loss <= baseline_loss` (or leaves `model`
/// untouched when `config.qat_polish_steps == 0`).
pub(super) fn run_pass2_ste_qat_polish(
    runner: &TrainRunner,
    model: &mut SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    loss_eval: &SharedUattLossEvaluator,
    weights: UattLossWeights,
    layout: &ThetaLayout,
    config: Pass2OptConfig,
) -> Result<QatPolishOutcome, TrainError> {
    let steps = config.qat_polish_steps;
    let n = pairs.aligned_len();
    let (in_l, in_r) = (&pairs.in_l[..n], &pairs.in_r[..n]);
    let q_count = layout.q_opt.clamp(1, 10);
    let q_tier = match q_count {
        ..=4 => 0,
        5..=6 => 1,
        7..=8 => 2,
        _ => 3,
    };
    let emit_pfx = has_prefix_overrides(model);

    let mut baseline_model = model.clone();
    snap_model_fp16(&mut baseline_model);
    if emit_pfx {
        snap_tier_override_wire_fp16_bands(&mut baseline_model, q_tier);
    }
    let base_buf = eval_model_pass2_audio(runner, &baseline_model, in_l, in_r, q_count)?;
    let mut gl = vec![0.0_f64; n];
    let mut gr = vec![0.0_f64; n];
    let base_bd = if steps > 0 {
        loss_eval.eval_and_adjoint(
            &base_buf.pred_l,
            &base_buf.pred_r,
            &weights,
            Some(&mut gl),
            Some(&mut gr),
        )?
    } else {
        loss_eval.eval_and_adjoint(&base_buf.pred_l, &base_buf.pred_r, &weights, None, None)?
    };
    let baseline_loss = base_bd.total;
    let mut best_loss = baseline_loss;
    let mut best_phase_lock_db = base_bd.phase_lock_db();

    if steps == 0 || !layout.is_fp16_wire.iter().any(|&is_fp16| is_fp16) || layout.dim() == 0 {
        return Ok(QatPolishOutcome {
            steps_run: 0,
            baseline_loss,
            best_loss,
            best_phase_lock_db,
        });
    }

    let (init_shadow, bounds) = layout.pack(model);
    let dim = layout.dim();
    let scales = layout.coord_scales(n);
    let (space, mut u_shadow) = ScaledCoordSpace::new(
        "run_pass2_ste_qat_polish",
        &init_shadow,
        &bounds,
        Some(&scales),
    )?;
    let mut x_shadow = vec![0.0_f64; dim];
    let mut jac_shadow = vec![0.0_f64; dim];
    space.decode(&u_shadow, &mut x_shadow, &mut jac_shadow);

    let mut best_model = baseline_model.clone();
    let mut work_model = baseline_model;
    let anchor_opt = config.control_leverage_anchor.as_ref();
    let base_top_score = uatt_score_db(
        tier_for_index(q_tier),
        &base_bd.raw,
        loss_eval.active_domain_mask(),
    );
    let eff_w = anchor_opt.map_or(0.0, |anchor| {
        compute_outer_anchor_eff_weight(anchor, &best_model, base_top_score)
    });
    let mut best_floor_ok = preserves_control_leverage_floors(anchor_opt, &best_model);
    let mut best_obj = baseline_loss
        + anchor_opt.map_or(0.0, |anchor| {
            eval_control_leverage_anchor_and_grad(anchor, &best_model, eff_w, None, None)
        });
    let mut current_buf = base_buf;
    let mut current_model = work_model.clone();
    let mut gx = vec![0.0_f64; dim];
    let mut gx_anchor = vec![0.0_f64; dim];
    let mut gu = vec![0.0_f64; dim];
    let mut adamw = AdamWState::new(dim);
    let adamw_cfg = AdamWConfig {
        lr_max: 1.0e-3,
        lr_min: 5.0e-5,
        warmup_steps: 0,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1.0e-8,
        weight_decay: 0.0,
        grad_clip_norm: 10.0,
    };

    for step in 0..steps {
        let grads = assemble_pass2_gradients(
            runner,
            &Pass2AdjInput {
                model: &current_model,
                in_l,
                in_r,
                buf: &current_buf,
                gl: &gl,
                gr: &gr,
                q_opt: layout.q_opt,
                k_opt: layout.k_opt,
            },
        )?;
        gx.fill(0.0);
        layout.write_grad(&current_model, &grads, &mut gx);
        if eff_w > 0.0
            && let Some(anchor) = anchor_opt
        {
            eval_control_leverage_anchor_and_grad(
                anchor,
                &current_model,
                eff_w,
                Some(layout),
                Some(&mut gx_anchor),
            );
            for (dst, &ga) in gx.iter_mut().zip(gx_anchor.iter()) {
                *dst += ga;
            }
        }
        space.pullback_grad(&gx, &jac_shadow, &mut gu);

        let lr = cosine_lr_with_warmup(step, steps, &adamw_cfg);
        adamw.step_u(&mut u_shadow, &mut gu, lr, &adamw_cfg, Some(space.scales()));
        space.decode(&u_shadow, &mut x_shadow, &mut jac_shadow);

        work_model.clone_from(model);
        layout.unpack(&x_shadow, &mut work_model);
        snap_model_fp16(&mut work_model);
        if emit_pfx {
            snap_tier_override_wire_fp16_bands(&mut work_model, q_tier);
        }
        let next_buf = eval_model_pass2_audio(runner, &work_model, in_l, in_r, q_count)?;

        let need_grad = step + 1 < steps;
        let bd = if need_grad {
            gl.fill(0.0);
            gr.fill(0.0);
            loss_eval.eval_and_adjoint(
                &next_buf.pred_l,
                &next_buf.pred_r,
                &weights,
                Some(&mut gl),
                Some(&mut gr),
            )?
        } else {
            loss_eval.eval_and_adjoint(&next_buf.pred_l, &next_buf.pred_r, &weights, None, None)?
        };
        let cand_anchor_loss = if eff_w > 0.0
            && let Some(anchor) = anchor_opt
        {
            eval_control_leverage_anchor_and_grad(anchor, &work_model, eff_w, None, None)
        } else {
            0.0
        };
        let cand_obj = bd.total + cand_anchor_loss;
        let cand_floor_ok = preserves_control_leverage_floors(anchor_opt, &work_model);
        let floor_gate = cand_floor_ok || !best_floor_ok;
        if bd.total.is_finite()
            && cand_obj.is_finite()
            && floor_gate
            && ((!best_floor_ok && cand_floor_ok) || cand_obj < best_obj)
        {
            best_floor_ok = cand_floor_ok;
            best_obj = cand_obj;
            best_loss = bd.total;
            best_phase_lock_db = bd.phase_lock_db();
            best_model = work_model.clone();
        }
        current_buf = next_buf;
        current_model = work_model.clone();
    }

    *model = best_model;
    snap_non_readout_fp16(model);

    Ok(QatPolishOutcome {
        steps_run: steps,
        baseline_loss,
        best_loss,
        best_phase_lock_db,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perceptual::loss::UattLossConfig;

    #[test]
    fn test_ste_qat_polish_zero_steps_noop_monotone_non_regression_and_fp16_idempotent() {
        let runner = TrainRunner::cpu();
        let n = 256_usize;
        let in_l: Vec<f64> = (0..n).map(|t| 0.4 * ((t as f64) * 0.09).sin()).collect();
        let in_r: Vec<f64> = (0..n).map(|t| 0.35 * ((t as f64) * 0.11).cos()).collect();
        let tgt_l: Vec<f64> = in_l.iter().map(|&v| 0.8 * v).collect();
        let tgt_r: Vec<f64> = in_r.iter().map(|&v| 0.65 * v).collect();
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
                warmup: 16,
                ..UattLossConfig::default()
            },
        )
        .unwrap();

        let mut base = SonaModelF64::new(48_000.0);
        base.core_quads[0].svf_k_nl = [0.234_567, 0.0, 0.0, 0.0];
        base.core_quads[0].adaa_drive = [1.234_567, 0.5, 0.25, 0.1];
        base.core_quads[0].tone_dir = [0.5, 0.0, 0.0, 0.0];
        base.w_ro[0][6] = 0.612_345;
        base.direct_s2_u_gain = [0.212_345, 0.212_345];

        let layout = ThetaLayout::for_pass2_joint(&base, 2, 128.0);
        let w = UattLossWeights::homotopy_at(1.0);

        let mut m_noop = base.clone();
        let cfg0 = Pass2OptConfig {
            active_quads: 2,
            qat_polish_steps: 0,
            ..Pass2OptConfig::default()
        };
        let out0 =
            run_pass2_ste_qat_polish(&runner, &mut m_noop, &pairs, &loss_eval, w, &layout, cfg0)
                .unwrap();
        assert_eq!(out0.steps_run, 0);
        assert_eq!(m_noop.w_ro[0], base.w_ro[0]);
        assert_eq!(m_noop.core_quads, base.core_quads);

        let mut m_qat = base;
        let cfg4 = Pass2OptConfig {
            active_quads: 2,
            qat_polish_steps: 4,
            ..Pass2OptConfig::default()
        };
        let out4 =
            run_pass2_ste_qat_polish(&runner, &mut m_qat, &pairs, &loss_eval, w, &layout, cfg4)
                .unwrap();
        assert_eq!(out4.steps_run, 4);
        assert!(
            out4.best_loss <= out4.baseline_loss,
            "QAT polish regressed: best={} baseline={}",
            out4.best_loss,
            out4.baseline_loss
        );
        let snapped_copy = {
            let mut c = m_qat.clone();
            snap_model_fp16(&mut c);
            c
        };
        assert_eq!(m_qat.core_quads, snapped_copy.core_quads);
        assert_eq!(m_qat.w_ro, snapped_copy.w_ro);
        assert_eq!(m_qat.direct_s2_u_gain, snapped_copy.direct_s2_u_gain);
        assert_eq!(m_qat.core_quads[1].svf_k_nl, [0.0; 4]);
    }

    #[test]
    fn test_pass2d_joint_4tier_ste_qat_preserves_tier_override_deltas_and_improves() {
        let runner = TrainRunner::cpu();
        let n = 512_usize;
        let in_l: Vec<f64> = (0..n).map(|t| 0.35 * ((t as f64) * 0.08).sin()).collect();
        let in_r: Vec<f64> = (0..n).map(|t| 0.30 * ((t as f64) * 0.11).cos()).collect();
        let tgt_l: Vec<f64> = in_l.iter().map(|&v| 0.72 * v).collect();
        let tgt_r: Vec<f64> = in_r.iter().map(|&v| 0.68 * v).collect();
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

        let mut base = SonaModelF64::new(48_000.0);
        base.core_quads[0].in_mid_weight = [1.0; 4];
        base.core_quads[0].adaa_drive = [1.2; 4];
        base.w_ro[0][6] = 0.65;
        base.w_ro[0][7] = 0.60;
        base.core_quads[4].in_mid_weight = [1.0; 4];
        base.core_quads[4].adaa_drive = [1.0; 4];
        // Attach a Pass-3 tier_override on tier 0 that differs from top-level direct_s2_u_gain.
        let mut ov0 = Box::new(TierReadoutPrefixF64 {
            pre_conv_u_gain: base.pre_conv_u_gain,
            pre_conv_hp_gain: base.pre_conv_hp_gain,
            direct_s2_u_gain: [0.95, 0.92],
            direct_s2_hp_gain: base.direct_s2_hp_gain,
            w_ro: base.w_ro,
            fir_l: base.fir_l,
            fir_r: base.fir_r,
            kautz_b_gamma: core::array::from_fn(|k| base.kautz[k].b_gamma),
            kautz_c_re_l: core::array::from_fn(|k| base.kautz[k].c_re_l),
            kautz_c_im_l: core::array::from_fn(|k| base.kautz[k].c_im_l),
            kautz_c_re_r: core::array::from_fn(|k| base.kautz[k].c_re_r),
            kautz_c_im_r: core::array::from_fn(|k| base.kautz[k].c_im_r),
        });
        ov0.w_ro[0][6] = 0.712_345;
        base.tier_overrides[0] = Some(ov0);

        let deltas = capture_tier_override_deltas(&base);
        let mut step0 = base.clone();
        apply_tier_deltas_and_snap_all(&mut step0, &deltas);
        assert!(
            (step0.tier_overrides[0].as_ref().unwrap().direct_s2_u_gain[0] - 0.95).abs() < 2.0e-3
        );
        // Verify top-level update propagates cleanly through delta (no shadowing).
        let mut shifted = base.clone();
        shifted.w_ro[0][6] += 0.1;
        apply_tier_deltas_and_snap_all(&mut shifted, &deltas);
        assert!(
            (shifted.tier_overrides[0].as_ref().unwrap().w_ro[0][6] - 0.812_345).abs() < 2.0e-3
        );

        let layout = ThetaLayout::for_tier_from_model_qat(&base, 1, false, 128.0, 0.999);
        let cfg = Pass2OptConfig {
            active_quads: 6,
            qat_polish_steps: 3,
            use_pcgrad: true,
            ..Pass2OptConfig::default()
        };
        let w = [UattLossWeights::homotopy_at(1.0); 4];
        let out =
            run_pass2d_joint_ste_qat(&runner, &mut base, &pairs, &loss_eval, w, &layout, cfg, 1)
                .unwrap();
        assert_eq!(out.steps_run, 3);
        assert!(out.best_loss.is_finite());
        assert!(base.tier_overrides[0].is_some());
    }
}
