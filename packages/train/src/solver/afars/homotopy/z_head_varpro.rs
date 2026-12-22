//! Dual-mode (`Live 2x` + `Master 4x`, `0.25 / 0.75`) closed-form `8 x 8` `VarPro` projection of
//! `Strip 0` `SO(8)` `z_head[0..8]` readout coordinates (`ADR-0030`, `REQ-5.5`, `REQ-5.6`).

mod dora_radial;
mod master4x_polish;

use dnam_kernels::{SONA_V5_FEATURES_PER_STRIP, SONA_V5_MASTER_4X_PDC};
use dnam_vm::bin::{AFARS_Z_HEAD_DIM, AfarsTargetKind};

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::perceptual::loss::{UattLossEvaluator, UattLossWeights};
use crate::solver::eval::{
    CORE_PDC_LIVE_2X, SonaV5CarryState, SonaV5EvalConfig, SonaV5ForwardOutput,
    eval_v5_model_forward_carrying_state,
};
use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::is_op_t_quad_active;
use crate::solver::varpro::{
    DryGuideZoneWeights, Erb36WhiteningFilter, SonaV5BasisMatrix, extract_v5_basis_matrix_1x,
    extract_v5_basis_matrix_master4x, filter_basis_by_t_reflections,
};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::ctrl_latch::{AppliedAfarsModelF64, apply_afars_targets_to_model_f64};

pub use dora_radial::{RADIAL_GATE_LOCK_DB, RADIAL_GATE_UNLOCK_DB};
use dora_radial::{absorb_radial_z0_into_strip0_gain, relative_target_db, stereo_slice_rms};
pub(super) use dora_radial::{
    find_strip0_log2_gain_index, has_scalar_gain_target, head0_base_alignment_ratio,
};
pub(super) use master4x_polish::{
    eval_applied_master4x_uatt_total, polish_strip_l_log2_fc_for_master4x,
};

const MAX_Z_HEAD_ABS_F64: f64 = 15.5;
const DUAL_LIVE_WEIGHT: f64 = 0.15;
const DUAL_MASTER_WEIGHT: f64 = 0.85;

const _: () = assert!((DUAL_LIVE_WEIGHT + DUAL_MASTER_WEIGHT) == 1.0);

#[inline]
fn has_active_post_nl_for_m4_stack(model: &SonaV5ModelF64, cfg: &SonaV5EvalConfig) -> bool {
    if model.pooled_q.post_mix > 0.0 || model.pooled_p.crossbar_op_gains[1].abs() > 1.0e-12 {
        return true;
    }
    if cfg.wet_scale != 0.0 {
        let n_q = SonaV5ModelF64::tier_transport_quad_count(cfg.tier);
        if (0..n_q).any(|q| is_op_t_quad_active(&model.transport_quads[q])) {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn accumulate_mode_z_head_normal_eq(
    phi: &SonaV5BasisMatrix,
    model: &SonaV5ModelF64,
    slot31_lr: [f64; 2],
    base_l: &[f64],
    base_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    zone: &DryGuideZoneWeights,
    erb: Option<&Erb36WhiteningFilter>,
    w_start: usize,
    n_end: usize,
    mode_weight: f64,
    gram: &mut [f64],
    rhs: &mut [f64; AFARS_Z_HEAD_DIM],
) -> f64 {
    let n = n_end.min(phi.num_frames);
    if n <= w_start + 32 {
        return 0.0;
    }
    let mut h_l = vec![0.0_f64; AFARS_Z_HEAD_DIM * n];
    let mut h_r = vec![0.0_f64; AFARS_Z_HEAD_DIM * n];
    let strip0 = &model.strips[0];
    let s31_l = slot31_lr[0];
    let s31_r = slot31_lr[1];
    for k in 0..AFARS_Z_HEAD_DIM {
        let hl_k = &mut h_l[k * n..(k + 1) * n];
        let hr_k = &mut h_r[k * n..(k + 1) * n];
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            let wl = strip0.w_ro_head[k][0][f] * s31_l;
            let wr = strip0.w_ro_head[k][1][f] * s31_r;
            if wl == 0.0 && wr == 0.0 {
                continue;
            }
            let col_l = &phi.cols_l[f * phi.num_frames..f * phi.num_frames + n];
            let col_r = &phi.cols_r[f * phi.num_frames..f * phi.num_frames + n];
            for i in 0..n {
                hl_k[i] += wl * col_l[i];
                hr_k[i] += wr * col_r[i];
            }
        }
    }

    let mut res_l = vec![0.0_f64; n];
    let mut res_r = vec![0.0_f64; n];
    for i in 0..n {
        res_l[i] = target_l[i] - base_l[i];
        res_r[i] = target_r[i] - base_r[i];
    }

    let mut tw_l = vec![0.0_f64; n];
    let mut tw_r = vec![0.0_f64; n];
    if let Some(ef) = erb.filter(|e| e.is_active) {
        let mut tmp_l = vec![0.0_f64; n];
        let mut tmp_r = vec![0.0_f64; n];
        ef.apply_pair(&res_l, &res_r, &mut tmp_l, &mut tmp_r);
        res_l.copy_from_slice(&tmp_l);
        res_r.copy_from_slice(&tmp_r);
        ef.apply_pair(&target_l[..n], &target_r[..n], &mut tw_l, &mut tw_r);
        for k in 0..AFARS_Z_HEAD_DIM {
            let hl_k = &mut h_l[k * n..(k + 1) * n];
            let hr_k = &mut h_r[k * n..(k + 1) * n];
            ef.apply_pair(hl_k, hr_k, &mut tmp_l, &mut tmp_r);
            hl_k.copy_from_slice(&tmp_l);
            hr_k.copy_from_slice(&tmp_r);
        }
    } else {
        tw_l.copy_from_slice(&target_l[..n]);
        tw_r.copy_from_slice(&target_r[..n]);
    }

    let mut target_e = 0.0_f64;
    for i in w_start..n {
        let wz = zone.frame_weights[i].max(0.0);
        let sw = wz.sqrt();
        res_l[i] *= sw;
        res_r[i] *= sw;
        target_e += wz * (tw_l[i] * tw_l[i] + tw_r[i] * tw_r[i]);
        for k in 0..AFARS_Z_HEAD_DIM {
            h_l[k * n + i] *= sw;
            h_r[k * n + i] *= sw;
        }
    }

    for c in 0..AFARS_Z_HEAD_DIM {
        let hlc = &h_l[c * n + w_start..(c + 1) * n];
        let hrc = &h_r[c * n + w_start..(c + 1) * n];
        let mut r_dot = 0.0_f64;
        for (i, (&hl, &hr)) in hlc.iter().zip(hrc).enumerate() {
            r_dot += hl * res_l[w_start + i] + hr * res_r[w_start + i];
        }
        rhs[c] += mode_weight * r_dot;
        for r in 0..=c {
            let hlr = &h_l[r * n + w_start..(r + 1) * n];
            let hrr = &h_r[r * n + w_start..(r + 1) * n];
            let dot: f64 = hlr.iter().zip(hlc).map(|(&a, &b)| a * b).sum::<f64>()
                + hrr.iter().zip(hrc).map(|(&a, &b)| a * b).sum::<f64>();
            gram[uplo_u_index(r, c)] += mode_weight * dot;
        }
    }
    mode_weight * target_e
}

/// Closed-form proximal `8 x 8` `VarPro` projection of `z_head[0..8]` onto `Strip 0`'s frozen
/// `w_ro_head` basis anchored to `z_head_pred`. When `oversample_factor >= 2` and `sr <= 100 kHz`,
/// stacks `0.25 * Live 2x + 0.75 * Master 4x` normal equations so `Pro@Master4x` stays strictly
/// monotone against `Full@Live2x` (`REQ-5.5`).
/// Closed-form proximal `z_head` `VarPro` projection across `Live 2x` + `Master 4x` without
/// radial-gate locking (`ADR-0030`, `REQ-5.5`).
#[allow(clippy::too_many_arguments)]
pub fn project_z_head_varpro_closed_form(
    applied_zero_z: &AppliedAfarsModelF64,
    dry_l: &[f64],
    dry_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    warmup: usize,
    z_head_pred: &[f64; AFARS_Z_HEAD_DIM],
) -> ([f64; AFARS_Z_HEAD_DIM], [f32; AFARS_Z_HEAD_DIM]) {
    project_z_head_varpro_with_radial_gate(
        applied_zero_z,
        dry_l,
        dry_r,
        target_l,
        target_r,
        warmup,
        z_head_pred,
        None,
        false,
    )
}

/// Closed-form proximal `z_head` `VarPro` projection with optional `-12 dB` `PiSSA-DoRA` radial
/// gate on Head `0`: when `enable_radial_gate` is `true` and target RMS sits within `-12 dB` of
/// `pivot_rms_opt`, Head `0` is locked exactly to `z_head_pred[0]` while solving the `7 x 7`
/// directional timbre Cholesky over `z_head[1..8]`, smoothly unlocking over `[-12, -18 dB]` for
/// exact linear-mute cancellation (`ADR-0030`, `ref[train.pipeline.control-projection-fit]`).
#[allow(clippy::too_many_arguments)]
pub fn project_z_head_varpro_with_radial_gate(
    applied_zero_z: &AppliedAfarsModelF64,
    dry_l: &[f64],
    dry_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    warmup: usize,
    z_head_pred: &[f64; AFARS_Z_HEAD_DIM],
    pivot_rms_opt: Option<f64>,
    enable_radial_gate: bool,
) -> ([f64; AFARS_Z_HEAD_DIM], [f32; AFARS_Z_HEAD_DIM]) {
    let n = dry_l
        .len()
        .min(dry_r.len())
        .min(target_l.len())
        .min(target_r.len());
    let w_start = warmup.min(n.saturating_sub(64));
    let m = n.saturating_sub(w_start);
    if m < 64 {
        return (*z_head_pred, [1.0; AFARS_Z_HEAD_DIM]);
    }
    let Ok(fwd0) = eval_v5_model_forward_carrying_state(
        &applied_zero_z.model,
        &dry_l[..n],
        &dry_r[..n],
        &applied_zero_z.eval_cfg,
        None,
    ) else {
        return (*z_head_pred, [1.0; AFARS_Z_HEAD_DIM]);
    };
    let Ok(phi_raw) = extract_v5_basis_matrix_1x(
        &applied_zero_z.model,
        &dry_l[..n],
        &dry_r[..n],
        &applied_zero_z.eval_cfg,
    ) else {
        return (*z_head_pred, [1.0; AFARS_Z_HEAD_DIM]);
    };
    let phi_live =
        filter_basis_by_t_reflections(&phi_raw, &applied_zero_z.model, &applied_zero_z.eval_cfg);

    let delta_pdc = SONA_V5_MASTER_4X_PDC.saturating_sub(CORE_PDC_LIVE_2X);
    let can_stack_m4 = applied_zero_z.eval_cfg.oversample_factor >= 2
        && applied_zero_z.eval_cfg.sample_rate_hz <= 100_000.0
        && n > w_start + delta_pdc + 64
        && !has_active_post_nl_for_m4_stack(&applied_zero_z.model, &applied_zero_z.eval_cfg);

    let m4_bundle = if can_stack_m4 {
        extract_v5_basis_matrix_master4x(
            &applied_zero_z.model,
            &dry_l[..n],
            &dry_r[..n],
            &applied_zero_z.eval_cfg,
        )
        .ok()
        .map(|phi_m4_raw| {
            let phi_m4 = filter_basis_by_t_reflections(
                &phi_m4_raw,
                &applied_zero_z.model,
                &applied_zero_z.eval_cfg,
            );
            let (mut bl, mut br) = phi_m4.contract_model_readout(&applied_zero_z.model);
            let s31 = applied_zero_z.eval_cfg.slot31_lr;
            for i in 0..n {
                bl[i] *= s31[0];
                br[i] *= s31[1];
            }
            if (applied_zero_z.model.header_flags & dnam_vm::bin::DNBN_FLAG_STEREO_OUT) == 0 {
                for i in 0..n {
                    let avg = 0.5 * (bl[i] + br[i]);
                    bl[i] = avg;
                    br[i] = avg;
                }
            }
            (phi_m4, bl, br)
        })
    } else {
        None
    };

    let (w_live, w_m4) = if m4_bundle.is_some() {
        (DUAL_LIVE_WEIGHT, DUAL_MASTER_WEIGHT)
    } else {
        (1.0, 0.0)
    };

    let sr = applied_zero_z.eval_cfg.sample_rate_hz.max(44_100.0);
    let zone_live = DryGuideZoneWeights::build(
        &dry_l[..n],
        &dry_r[..n],
        &target_l[..n],
        &target_r[..n],
        w_start,
        sr,
    );
    let erb_live = Erb36WhiteningFilter::build(&target_l[..n], &target_r[..n], None, 0.95, sr).ok();

    let mut gram = vec![0.0_f64; uplo_u_packed_len(AFARS_Z_HEAD_DIM)];
    let mut rhs = [0.0_f64; AFARS_Z_HEAD_DIM];
    let mut target_energy = 1.0e-12_f64;
    target_energy += accumulate_mode_z_head_normal_eq(
        &phi_live,
        &applied_zero_z.model,
        applied_zero_z.eval_cfg.slot31_lr,
        &fwd0.0.out_l,
        &fwd0.0.out_r,
        &target_l[..n],
        &target_r[..n],
        &zone_live,
        erb_live.as_ref(),
        w_start,
        n,
        w_live,
        &mut gram,
        &mut rhs,
    );
    if let Some((ref phi_m4, ref bl_m4, ref br_m4)) = m4_bundle {
        let mut tl_sh = vec![0.0_f64; n];
        let mut tr_sh = vec![0.0_f64; n];
        tl_sh[delta_pdc..n].copy_from_slice(&target_l[..n - delta_pdc]);
        tr_sh[delta_pdc..n].copy_from_slice(&target_r[..n - delta_pdc]);
        let mut dl_sh = vec![0.0_f64; n];
        let mut dr_sh = vec![0.0_f64; n];
        dl_sh[delta_pdc..n].copy_from_slice(&dry_l[..n - delta_pdc]);
        dr_sh[delta_pdc..n].copy_from_slice(&dry_r[..n - delta_pdc]);
        let w_m4_start = w_start + delta_pdc;
        let zone_m4 = DryGuideZoneWeights::build(&dl_sh, &dr_sh, &tl_sh, &tr_sh, w_m4_start, sr);
        let erb_m4 = Erb36WhiteningFilter::build(&tl_sh, &tr_sh, None, 0.95, sr).ok();
        target_energy += accumulate_mode_z_head_normal_eq(
            phi_m4,
            &applied_zero_z.model,
            applied_zero_z.eval_cfg.slot31_lr,
            bl_m4,
            br_m4,
            &tl_sh,
            &tr_sh,
            &zone_m4,
            erb_m4.as_ref(),
            w_m4_start,
            n,
            w_m4,
            &mut gram,
            &mut rhs,
        );
    }

    // Scale-invariant per-head diagonal ridge anchored to whitened `target_energy`, keeping
    // well-excited perceptual heads sharp (`1e-4`) while anchoring genuinely unexcited modes.
    let d0_raw = gram[uplo_u_index(0, 0)];
    let mut prec = [1.0_f32; AFARS_Z_HEAD_DIM];
    for c in 0..AFARS_Z_HEAD_DIM {
        let d = gram[uplo_u_index(c, c)];
        prec[c] = ((d / target_energy).clamp(1.0e-3, 1.0e4)) as f32;
        let rel_c = if d < 1.0e-3 * target_energy {
            1.0e-2
        } else {
            1.0e-5
        };
        let ridge_c = (d * rel_c).max(target_energy * 1.0e-7).max(1.0e-12);
        gram[uplo_u_index(c, c)] = d + ridge_c;
        rhs[c] += ridge_c * z_head_pred[c];
    }

    let mut z = *z_head_pred;
    let is_stereo_out =
        (applied_zero_z.model.header_flags & dnam_vm::bin::DNBN_FLAG_STEREO_OUT) != 0;
    let gate_db_rel = if enable_radial_gate
        && let Some(pivot_rms) = pivot_rms_opt
        && pivot_rms.is_finite()
        && pivot_rms > 1.0e-9
    {
        let tgt_rms = stereo_slice_rms(&target_l[w_start..n], &target_r[w_start..n], is_stereo_out);
        Some(relative_target_db(tgt_rms, pivot_rms))
    } else {
        None
    };

    if let Some(db_rel) = gate_db_rel
        && db_rel >= RADIAL_GATE_LOCK_DB
    {
        // Hard-lock `z_head[0] = z_head_pred[0]` and solve the 7x7 directional timbre Cholesky.
        let z0_lock = z_head_pred[0].clamp(-MAX_Z_HEAD_ABS_F64, MAX_Z_HEAD_ABS_F64);
        z[0] = z0_lock;
        let dim7 = AFARS_Z_HEAD_DIM - 1;
        let mut g7 = vec![0.0_f64; uplo_u_packed_len(dim7)];
        let mut rhs7 = [0.0_f64; AFARS_Z_HEAD_DIM - 1];
        for c in 1..AFARS_Z_HEAD_DIM {
            rhs7[c - 1] = rhs[c] - gram[uplo_u_index(0, c)] * z0_lock;
            for r in 1..=c {
                g7[uplo_u_index(r - 1, c - 1)] = gram[uplo_u_index(r, c)];
            }
        }
        if let Ok(sol7) = solve_uplo_u_cholesky(&g7, &rhs7, 1.0e-12) {
            for k in 0..dim7 {
                if sol7[k].is_finite() {
                    z[1 + k] = sol7[k].clamp(-MAX_Z_HEAD_ABS_F64, MAX_Z_HEAD_ABS_F64);
                }
            }
        }
        return (z, prec);
    }

    if let Some(db_rel) = gate_db_rel
        && db_rel > RADIAL_GATE_UNLOCK_DB
    {
        // Smooth unlock transition over `(-18 dB, -12 dB)`: proximal lock `((1 - t) / t)^2 * d0`.
        let span = RADIAL_GATE_LOCK_DB - RADIAL_GATE_UNLOCK_DB;
        let t = ((RADIAL_GATE_LOCK_DB - db_rel) / span).clamp(1.0e-3, 1.0);
        let lock_pen = ((1.0 - t) / t).powi(2) * d0_raw.max(target_energy * 1.0e-6);
        gram[uplo_u_index(0, 0)] += lock_pen;
        rhs[0] += lock_pen * z_head_pred[0];
    }

    if let Ok(sol) = solve_uplo_u_cholesky(&gram, &rhs, 1.0e-12) {
        for k in 0..AFARS_Z_HEAD_DIM {
            if sol[k].is_finite() {
                z[k] = sol[k].clamp(-MAX_Z_HEAD_ABS_F64, MAX_Z_HEAD_ABS_F64);
            }
        }
    }
    (z, prec)
}

pub(super) struct DampedZHeadResult {
    pub(super) theta: Vec<f64>,
    pub(super) z_head: [f64; AFARS_Z_HEAD_DIM],
    pub(super) applied: AppliedAfarsModelF64,
    pub(super) fwd: SonaV5ForwardOutput,
    pub(super) carry: SonaV5CarryState,
    pub(super) uatt_total: f64,
}

/// Evaluates closed-form `z_head` `VarPro` projection with damped backtracking
/// (`alpha in [1.0, 0.5, 0.25, 0.125]`) toward `(theta_vp, z_vp)` under `UATT`, ranking under
/// `0.15 * Live 2x + 0.85 * Master 4x` when `allow_dual_mode_slack` locks terminal
/// `Live 2x <-> Master 4x` parity (`REQ-5.5`). When `StripLog2Gain { strip: 0 }` is routed and
/// target RMS is within `-12 dB` of `ReferencePivot`, transfers Head `0`'s positive radial
/// component into `StripLog2Gain` (`DoRA` magnitude-direction decoupling) so `z_head[0]` stays
/// zero without distorting spectral switches.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_damped_z_head_varpro_update(
    board_model: &SonaV5ModelF64,
    base_eval_cfg: &SonaV5EvalConfig,
    target_kinds: &[AfarsTargetKind],
    theta: &[f64],
    cur_z_head: &[f64; AFARS_Z_HEAD_DIM],
    baseline_uatt: f64,
    dry_l: &[f64],
    dry_r: &[f64],
    tgt_l: &[f64],
    tgt_r: &[f64],
    warmup: usize,
    carry_in: Option<&SonaV5CarryState>,
    uatt_eval: &mut UattLossEvaluator,
    uatt_weights: &UattLossWeights,
    allow_dual_mode_slack: bool,
) -> ([f32; AFARS_Z_HEAD_DIM], Option<DampedZHeadResult>) {
    let app_z0 = apply_afars_targets_to_model_f64(
        board_model,
        base_eval_cfg,
        target_kinds,
        theta,
        &[0.0; AFARS_Z_HEAD_DIM],
    );
    let head0_ratio_opt = head0_base_alignment_ratio(board_model);
    let enable_gate = has_scalar_gain_target(target_kinds) && head0_ratio_opt.is_some();
    let is_stereo_out = (board_model.header_flags & dnam_vm::bin::DNBN_FLAG_STEREO_OUT) != 0;
    let n_eval = dry_l
        .len()
        .min(dry_r.len())
        .min(tgt_l.len())
        .min(tgt_r.len());
    let w_eval = warmup.min(n_eval.saturating_sub(64));
    let pivot_rms_opt = if enable_gate {
        eval_v5_model_forward_carrying_state(
            board_model,
            &dry_l[..n_eval],
            &dry_r[..n_eval],
            base_eval_cfg,
            None,
        )
        .ok()
        .map(|(fp, _)| {
            stereo_slice_rms(
                &fp.out_l[w_eval..n_eval],
                &fp.out_r[w_eval..n_eval],
                is_stereo_out,
            )
        })
    } else {
        None
    };
    let db_rel_opt = pivot_rms_opt
        .filter(|&p| p.is_finite() && p > 1.0e-9)
        .map(|pivot_rms| {
            let tgt_rms = stereo_slice_rms(
                &tgt_l[w_eval..n_eval],
                &tgt_r[w_eval..n_eval],
                is_stereo_out,
            );
            relative_target_db(tgt_rms, pivot_rms)
        });
    let (theta_vp, z_vp, prec_vp) = if let (Some(ratio), Some(g0_idx), Some(db_rel)) = (
        head0_ratio_opt,
        find_strip0_log2_gain_index(target_kinds),
        db_rel_opt,
    ) && db_rel >= RADIAL_GATE_LOCK_DB
    {
        let (z_free, prec_vp) = project_z_head_varpro_with_radial_gate(
            &app_z0, dry_l, dry_r, tgt_l, tgt_r, warmup, cur_z_head, None, false,
        );
        let (th_dora, z_dora) = absorb_radial_z0_into_strip0_gain(theta, g0_idx, ratio, &z_free);
        (th_dora, z_dora, prec_vp)
    } else {
        let (z_vp, prec_vp) = project_z_head_varpro_with_radial_gate(
            &app_z0,
            dry_l,
            dry_r,
            tgt_l,
            tgt_r,
            warmup,
            cur_z_head,
            pivot_rms_opt,
            enable_gate,
        );
        (theta.to_vec(), z_vp, prec_vp)
    };
    let base_dual_m4 = if allow_dual_mode_slack && carry_in.is_none() {
        let cur_app = apply_afars_targets_to_model_f64(
            board_model,
            base_eval_cfg,
            target_kinds,
            theta,
            cur_z_head,
        );
        eval_applied_master4x_uatt_total(&cur_app, dry_l, dry_r, uatt_eval, uatt_weights)
    } else {
        None
    };
    let dual_obj = |l: f64, m4: f64| 0.15 * l + 0.85 * m4 + 0.35 * (m4 - l).max(0.0);
    let mut best_loss = base_dual_m4.map_or(baseline_uatt, |m4| dual_obj(baseline_uatt, m4));
    let mut best: Option<DampedZHeadResult> = None;
    for alpha in [1.0_f64, 0.5, 0.25, 0.125] {
        let theta_cand: Vec<f64> = theta
            .iter()
            .zip(&theta_vp)
            .map(|(&cur, &tgt)| (1.0 - alpha) * cur + alpha * tgt)
            .collect();
        let mut z_cand = [0.0_f64; AFARS_Z_HEAD_DIM];
        for k in 0..AFARS_Z_HEAD_DIM {
            z_cand[k] = ((1.0 - alpha) * cur_z_head[k] + alpha * z_vp[k])
                .clamp(-MAX_Z_HEAD_ABS_F64, MAX_Z_HEAD_ABS_F64);
        }
        let cand_applied = apply_afars_targets_to_model_f64(
            board_model,
            base_eval_cfg,
            target_kinds,
            &theta_cand,
            &z_cand,
        );
        let Ok((cand_fwd, cand_carry)) = eval_v5_model_forward_carrying_state(
            &cand_applied.model,
            dry_l,
            dry_r,
            &cand_applied.eval_cfg,
            carry_in,
        ) else {
            continue;
        };
        let Ok(cand_bd) =
            uatt_eval.eval_and_adjoint(&cand_fwd.out_l, &cand_fwd.out_r, uatt_weights, None, None)
        else {
            continue;
        };
        if !cand_bd.total.is_finite() {
            continue;
        }
        let cand_obj = if base_dual_m4.is_some() {
            if let Some(m4) = eval_applied_master4x_uatt_total(
                &cand_applied,
                dry_l,
                dry_r,
                uatt_eval,
                uatt_weights,
            ) {
                dual_obj(cand_bd.total, m4)
            } else {
                cand_bd.total
            }
        } else {
            cand_bd.total
        };
        if cand_obj < best_loss {
            best_loss = cand_obj;
            best = Some(DampedZHeadResult {
                theta: theta_cand,
                z_head: z_cand,
                applied: cand_applied,
                fwd: cand_fwd,
                carry: cand_carry,
                uatt_total: cand_bd.total,
            });
            if base_dual_m4.is_none() && alpha == 1.0 && cand_bd.total < baseline_uatt * 0.85 {
                break;
            }
        }
    }
    (prec_vp, best)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;
    use dnam_vm::bin::DNBN_FLAG_SINGLE_INPUT;

    use crate::solver::afars::ctrl_latch::apply_afars_targets_to_model_f64;
    use crate::solver::afars::ro_head_svd::seed_strip_w_ro_head_orthogonal_fallback;
    use crate::solver::booster::set_strip_unity_passthrough;
    use crate::solver::eval::eval_v5_model_forward;

    use super::*;

    #[test]
    fn test_dual_mode_z_head_varpro_recovers_exact_head_across_live2x_and_master4x() {
        let sr = 48_000.0;
        let n = 2_048;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.35 * (TAU * 220.0 * t).sin()
                    + 0.25 * (TAU * 910.0 * t).cos()
                    + 0.18 * (TAU * 3_400.0 * t).sin()
            })
            .collect();

        let mut board = SonaV5ModelF64::new(sr);
        board.oversample_factor = 2;
        board.header_flags = DNBN_FLAG_SINGLE_INPUT;
        set_strip_unity_passthrough(&mut board.strips[0]);
        board.strips[0].stages_l[4].log2_fc_hz = [
            300.0_f64.log2(),
            900.0_f64.log2(),
            2_500.0_f64.log2(),
            6_500.0_f64.log2(),
        ];
        board.strips[0].stages_l[5].log2_fc_hz = [
            420.0_f64.log2(),
            1_200.0_f64.log2(),
            3_400.0_f64.log2(),
            8_200.0_f64.log2(),
        ];
        seed_strip_w_ro_head_orthogonal_fallback(&mut board.strips[0]);

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 2,
            ..SonaV5EvalConfig::default()
        };
        let z_true = [0.0, 0.0, 0.35, -0.20, 0.45, -0.15, 0.10, -0.05];
        let app_true = apply_afars_targets_to_model_f64(&board, &eval_cfg, &[], &[], &z_true);
        let y_true = eval_v5_model_forward(&app_true.model, &dry, &dry, &eval_cfg).unwrap();

        let app_zero =
            apply_afars_targets_to_model_f64(&board, &eval_cfg, &[], &[], &[0.0; AFARS_Z_HEAD_DIM]);
        let (z_hat, prec) = project_z_head_varpro_closed_form(
            &app_zero,
            &dry,
            &dry,
            &y_true.out_l,
            &y_true.out_r,
            128,
            &[0.0; AFARS_Z_HEAD_DIM],
        );
        assert!(prec.iter().all(|&p| p.is_finite() && p > 0.0));
        let app_hat = apply_afars_targets_to_model_f64(&board, &eval_cfg, &[], &[], &z_hat);
        let y_hat = eval_v5_model_forward(&app_hat.model, &dry, &dry, &eval_cfg).unwrap();
        let mut err = 0.0_f64;
        let mut ref_e = 1.0e-12_f64;
        for i in 128..n {
            let d = y_hat.out_l[i] - y_true.out_l[i];
            err += d * d;
            ref_e += y_true.out_l[i] * y_true.out_l[i];
        }
        let pl_db = 10.0 * (err / ref_e).max(1.0e-12).log10();
        assert!(
            pl_db < -28.0,
            "dual-mode z_head VarPro recovery expected < -28 dB, got {pl_db:.2} dB"
        );
    }

    #[test]
    fn test_pissa_dora_radial_gate_locks_normal_levels_and_unlocks_mute() {
        let sr = 48_000.0;
        let n = 1_536;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.35 * (TAU * 240.0 * t).sin()
                    + 0.25 * (TAU * 1_150.0 * t).cos()
                    + 0.18 * (TAU * 3_400.0 * t).sin()
            })
            .collect();

        let mut board = SonaV5ModelF64::new(sr);
        board.oversample_factor = 2;
        board.header_flags = DNBN_FLAG_SINGLE_INPUT;
        set_strip_unity_passthrough(&mut board.strips[0]);
        board.strips[0].stages_l[4].log2_fc_hz = [
            300.0_f64.log2(),
            900.0_f64.log2(),
            2_500.0_f64.log2(),
            6_500.0_f64.log2(),
        ];
        board.strips[0].stages_l[5].log2_fc_hz = [
            420.0_f64.log2(),
            1_200.0_f64.log2(),
            3_400.0_f64.log2(),
            8_200.0_f64.log2(),
        ];

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 2,
            ..SonaV5EvalConfig::default()
        };
        let y_pivot = eval_v5_model_forward(&board, &dry, &dry, &eval_cfg).unwrap();
        let mut off_m = board.clone();
        off_m.strips[0].w_ro_lr[0][20] = 0.4;
        off_m.strips[0].w_ro_lr[1][20] = 0.4;
        let y_off = eval_v5_model_forward(&off_m, &dry, &dry, &eval_cfg).unwrap();
        let stems = [
            crate::solver::afars::stem::AfarsControlStem {
                stem_index: 0,
                is_reference_pivot: true,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_pivot.out_l,
                target_r: &y_pivot.out_r,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            crate::solver::afars::stem::AfarsControlStem {
                stem_index: 1,
                is_reference_pivot: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [1.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_off.out_l,
                target_r: &y_off.out_r,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
        ];
        // Build true G_0-whitened PiSSA-DoRA heads: Head 0 = w_base, Heads 1..8 perp_{G_0} w_base.
        crate::solver::afars::ro_head_svd::seed_strip0_w_ro_head_from_off_center_svd(
            &mut board, &stems, 0, &eval_cfg, 128, false, 1.0e-6,
        )
        .unwrap();
        assert_eq!(board.strips[0].w_ro_head[0], board.strips[0].w_ro_lr);

        let app_zero =
            apply_afars_targets_to_model_f64(&board, &eval_cfg, &[], &[], &[0.0; AFARS_Z_HEAD_DIM]);
        let pivot_rms = stereo_slice_rms(&y_pivot.out_l[128..n], &y_pivot.out_r[128..n], false);

        // At -6 dB (above -12 dB lock), Head 0 must remain locked to z_head_pred[0] = 0.0
        // even though target amplitude is half of pivot, preventing radial-gain collinearity.
        let y_half: Vec<f64> = y_pivot.out_l.iter().map(|&v| 0.5 * v).collect();
        let (z_locked, _) = project_z_head_varpro_with_radial_gate(
            &app_zero,
            &dry,
            &dry,
            &y_half,
            &y_half,
            128,
            &[0.0; AFARS_Z_HEAD_DIM],
            Some(pivot_rms),
            true,
        );
        assert_eq!(
            z_locked[0], 0.0,
            "Head 0 must hard-lock to z_head_pred[0] at -6 dB (>= -12 dB)"
        );

        // At -15 dB (inside (-18 dB, -12 dB) transition), Head 0 smoothly unlocks partially.
        let g_mid = 10.0_f64.powf(-15.0 / 20.0);
        let y_mid: Vec<f64> = y_pivot.out_l.iter().map(|&v| g_mid * v).collect();
        let (z_mid, _) = project_z_head_varpro_with_radial_gate(
            &app_zero,
            &dry,
            &dry,
            &y_mid,
            &y_mid,
            128,
            &[0.0; AFARS_Z_HEAD_DIM],
            Some(pivot_rms),
            true,
        );
        assert!(
            z_mid[0] < -0.10 && z_mid[0] > -0.90,
            "Head 0 should partially unlock at -15 dB, got {}",
            z_mid[0]
        );

        // At digital silence (<= -18 dB), Head 0 unlocks completely to exact linear mute z[0] ~ -1.
        let y_mute = vec![0.0_f64; n];
        let (z_mute, _) = project_z_head_varpro_with_radial_gate(
            &app_zero,
            &dry,
            &dry,
            &y_mute,
            &y_mute,
            128,
            &[0.0; AFARS_Z_HEAD_DIM],
            Some(pivot_rms),
            true,
        );
        assert!(
            (z_mute[0] + 1.0).abs() < 1.0e-3,
            "Head 0 must unlock to exact linear mute z[0] ~ -1.0, got {}",
            z_mute[0]
        );
    }
}
