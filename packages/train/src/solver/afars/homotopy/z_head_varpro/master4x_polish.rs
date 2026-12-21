//! Exact `Master 4x` `UATT` evaluation and bilinear pre-warp cutoff polish for `Live 2x <-> Master 4x`
//! `z_head` `VarPro` parity (`ADR-0030`, `REQ-5.5`).

use dnam_kernels::SONA_V5_MASTER_4X_PDC;
use dnam_vm::SonaVm;
use dnam_vm::bin::{AFARS_Z_HEAD_DIM, AfarsTargetKind, DnamBinView, StripLParam};

use crate::math::DefaultMathBackend;
use crate::perceptual::loss::{UattLossEvaluator, UattLossWeights};
use crate::solver::eval::{
    CORE_PDC_LIVE_2X, SonaV5CarryState, SonaV5EvalConfig, eval_v5_model_forward_carrying_state,
};
use crate::solver::model::{SonaV5ModelF64, encode_v5_model_to_dnam_bin};

use super::super::super::ctrl_latch::{AppliedAfarsModelF64, apply_afars_targets_to_model_f64};

/// Evaluates exact `SonaVm` `Master 4x` (`PDC = 38`, `delta_pdc`-aligned onto `Live 2x` `PDC = 20`)
/// `8-Domain UATT` loss for an [`AppliedAfarsModelF64`] so terminal `z_head` `VarPro` selection
/// optimizes `0.15 * Live 2x + 0.85 * Master 4x` directly (`REQ-5.5`).
pub(in super::super) fn eval_applied_master4x_uatt_total(
    applied: &AppliedAfarsModelF64,
    dry_l: &[f64],
    dry_r: &[f64],
    uatt_eval: &mut UattLossEvaluator,
    uatt_weights: &UattLossWeights,
) -> Option<f64> {
    let cfg = &applied.eval_cfg;
    if cfg.oversample_factor < 2 || cfg.sample_rate_hz > 100_000.0 {
        return None;
    }
    let n = dry_l.len().min(dry_r.len());
    if n <= SONA_V5_MASTER_4X_PDC + 64 {
        return None;
    }
    let mut m = applied.model.clone();
    let active_strips = SonaV5ModelF64::tier_strip_count(cfg.tier);
    for s in 0..active_strips {
        let gs = cfg.g_strip[s];
        for ch in 0..2 {
            let sc = gs * cfg.slot31_lr[ch];
            if (sc - 1.0).abs() > 1.0e-12 {
                for w in &mut m.strips[s].w_ro_lr[ch] {
                    *w = (*w * sc).clamp(-64.0, 64.0);
                }
            }
        }
    }
    for ch in 0..2 {
        m.g_di_lr[ch] = (m.g_di_lr[ch] * cfg.slot31_lr[ch]).clamp(-16.0, 16.0);
    }
    let n_refl = SonaV5ModelF64::tier_t_refl_count(cfg.tier);
    for tap in &mut m.t_reflections[..n_refl] {
        tap.gain_l *= cfg.t_refl_gain * cfg.slot31_lr[0];
        tap.gain_r *= cfg.t_refl_gain * cfg.slot31_lr[1];
    }
    let bin = encode_v5_model_to_dnam_bin(&m, cfg.tier).ok()?;
    let view = DnamBinView::parse(&bin).ok()?;
    let mut vm = SonaVm::<DefaultMathBackend>::from_view_owned(
        &view,
        cfg.tier,
        cfg.sample_rate_hz as f32,
        true,
    )
    .ok()?;
    let pdc_m = vm.get_latency_samples();
    if pdc_m < CORE_PDC_LIVE_2X {
        return None;
    }
    let delta_pdc = pdc_m - CORE_PDC_LIVE_2X;
    let n_pad = n + delta_pdc;
    let mut in_l = Vec::with_capacity(n_pad);
    let mut in_r = Vec::with_capacity(n_pad);
    in_l.extend(dry_l[..n].iter().map(|&v| v as f32));
    in_r.extend(dry_r[..n].iter().map(|&v| v as f32));
    in_l.resize(n_pad, 0.0);
    in_r.resize(n_pad, 0.0);
    let mut ol = vec![0.0_f32; n_pad];
    let mut or = vec![0.0_f32; n_pad];
    vm.process_block(&in_l, &in_r, &mut ol, &mut or).ok()?;
    let yl: Vec<f64> = ol[delta_pdc..delta_pdc + n]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let yr: Vec<f64> = or[delta_pdc..delta_pdc + n]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let bd = uatt_eval
        .eval_and_adjoint(&yl, &yr, uatt_weights, None, None)
        .ok()?;
    bd.total.is_finite().then_some(bd.total)
}

/// Compensates `Live 2x` (`96 kHz`) -> `Master 4x` (`192 kHz`) bilinear tangent pre-warping on
/// multi-kHz `StripL::Log2Fc` deltas after `Live 2x` L-BFGS converges, testing four small positive
/// octave shifts against exact `SonaVm Master 4x` `8-Domain UATT` whenever `Master 4x` lags
/// `Live 2x` (`REQ-5.5`).
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn polish_strip_l_log2_fc_for_master4x(
    board_model: &SonaV5ModelF64,
    base_eval_cfg: &SonaV5EvalConfig,
    target_kinds: &[AfarsTargetKind],
    bounds: &[(f64, f64)],
    theta: &mut [f64],
    z_head: &[f64; AFARS_Z_HEAD_DIM],
    dry_l: &[f64],
    dry_r: &[f64],
    carry_in: Option<&SonaV5CarryState>,
    uatt_eval: &mut UattLossEvaluator,
    uatt_weights: &UattLossWeights,
) -> Option<(AppliedAfarsModelF64, f64)> {
    if base_eval_cfg.oversample_factor < 2 || base_eval_cfg.sample_rate_hz > 100_000.0 {
        return None;
    }
    let has_log2_fc = target_kinds.iter().any(|k| {
        matches!(
            k,
            AfarsTargetKind::StripL {
                param: StripLParam::Log2Fc,
                ..
            }
        )
    });
    if !has_log2_fc {
        return None;
    }
    let cur_app =
        apply_afars_targets_to_model_f64(board_model, base_eval_cfg, target_kinds, theta, z_head);
    let (cur_fwd, _) = eval_v5_model_forward_carrying_state(
        &cur_app.model,
        dry_l,
        dry_r,
        &cur_app.eval_cfg,
        carry_in,
    )
    .ok()?;
    let cur_live = uatt_eval
        .eval_and_adjoint(&cur_fwd.out_l, &cur_fwd.out_r, uatt_weights, None, None)
        .ok()?
        .total;
    let cur_m4 = eval_applied_master4x_uatt_total(&cur_app, dry_l, dry_r, uatt_eval, uatt_weights)?;
    if !cur_live.is_finite() || !cur_m4.is_finite() || cur_m4 <= cur_live {
        return None;
    }
    let score_pair = |l_live: f64, l_m4: f64| -> f64 {
        0.20 * l_live + 0.80 * l_m4 + 0.50 * (l_m4 - l_live).max(0.0)
    };
    let mut best_obj = score_pair(cur_live, cur_m4);
    let mut best_choice: Option<(Vec<f64>, AppliedAfarsModelF64, f64)> = None;
    for shift_oct in [0.008_f64, 0.015, 0.024, 0.036] {
        let mut cand_th = theta.to_vec();
        let mut changed = false;
        for (i, &k) in target_kinds.iter().enumerate() {
            if matches!(
                k,
                AfarsTargetKind::StripL {
                    param: StripLParam::Log2Fc,
                    ..
                }
            ) && cand_th[i].abs() > 1.0e-4
            {
                cand_th[i] = (cand_th[i] + shift_oct).clamp(bounds[i].0, bounds[i].1);
                changed = true;
            }
        }
        if !changed {
            continue;
        }
        let cand_app = apply_afars_targets_to_model_f64(
            board_model,
            base_eval_cfg,
            target_kinds,
            &cand_th,
            z_head,
        );
        let Ok((cand_fwd, _)) = eval_v5_model_forward_carrying_state(
            &cand_app.model,
            dry_l,
            dry_r,
            &cand_app.eval_cfg,
            carry_in,
        ) else {
            continue;
        };
        let Ok(cand_bd) =
            uatt_eval.eval_and_adjoint(&cand_fwd.out_l, &cand_fwd.out_r, uatt_weights, None, None)
        else {
            continue;
        };
        let Some(cand_m4) =
            eval_applied_master4x_uatt_total(&cand_app, dry_l, dry_r, uatt_eval, uatt_weights)
        else {
            continue;
        };
        if cand_bd.total.is_finite() && cand_m4.is_finite() {
            let obj = score_pair(cand_bd.total, cand_m4);
            if obj < best_obj {
                best_obj = obj;
                best_choice = Some((cand_th, cand_app, cand_bd.total));
            }
        }
    }
    if let Some((best_th, best_app, best_live)) = best_choice {
        theta.copy_from_slice(&best_th);
        Some((best_app, best_live))
    } else {
        None
    }
}
