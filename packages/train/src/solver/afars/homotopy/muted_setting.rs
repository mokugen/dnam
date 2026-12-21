//! Closed-form `< 0.1 ms` exact mute-setting solver (`RMS < -80 dBFS`, e.g., `Master = 0%`)
//! for Stage 2B per-setting homotopy (`ADR-0030`, `REQ-1.6`).
//!
//! Cancels additive output paths (`GDi`, `ReflTap::GainL/R`, `GlobalReflGainMod`), holds
//! multiplicative `StripLog2Gain` at `0.0` (avoiding `-6.0` saturation and `-36 dB` noise floor),
//! and projects `-w_ro_board[0]` onto `w_ro_head[0..8]` (`z_head[0] = -1.0 -> w_ro_lr === 0.0`).

use dnam_kernels::{SONA_V5_FEATURES_PER_STRIP, SONA_V5_MAX_STRIPS};
use dnam_vm::bin::{
    AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind, ReflTapParam, T_REFL_BANK_TAPS,
};

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::solver::eval::{
    SonaV5CarryState, SonaV5EvalConfig, eval_v5_model_forward_carrying_state,
};
use crate::solver::model::SonaV5ModelF64;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::ctrl_latch::apply_afars_targets_to_model_f64;
use super::super::stem::AfarsControlStem;
use super::PerSettingSolveResult;

/// RMS threshold (`-80 dBFS`) below which a target setting is treated as true `-inf dBFS` mute.
pub(super) const MUTED_SETTING_RMS_THRESHOLD: f64 = 1.0e-4;

/// Attempts an exact `< 0.1 ms` closed-form linear-mute solution for a true silent setting.
/// Returns `Some(...)` only when the verified forward output RMS falls below `-80 dBFS`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_solve_muted_setting_closed_form(
    board_model: &SonaV5ModelF64,
    base_eval_cfg: &SonaV5EvalConfig,
    stem: &AfarsControlStem<'_>,
    target_ids: &[AfarsTargetId],
    target_kinds: &[AfarsTargetKind],
    dry_l: &[f64],
    dry_r: &[f64],
    warmup: usize,
    carry_in: Option<&SonaV5CarryState>,
    is_switch_flip: bool,
) -> Option<(PerSettingSolveResult, SonaV5CarryState)> {
    let n_coords = target_ids.len().min(target_kinds.len());
    let mut theta = vec![0.0_f64; n_coords];
    let mut hess_diag = vec![1.0_f64; n_coords];
    let has_active_refl = board_model
        .t_reflections
        .iter()
        .any(|t| t.gain_l.abs() + t.gain_r.abs() > 1.0e-6);
    for (i, &kind) in target_kinds.iter().enumerate().take(n_coords) {
        match kind {
            AfarsTargetKind::GDi { ch }
                if usize::from(ch) < 2 && board_model.g_di_lr[usize::from(ch)].abs() > 1.0e-6 =>
            {
                theta[i] = -board_model.g_di_lr[usize::from(ch)];
                hess_diag[i] = 4.0;
            }
            AfarsTargetKind::GlobalReflGainMod if has_active_refl => {
                theta[i] = -1.0;
                hess_diag[i] = 4.0;
            }
            AfarsTargetKind::ReflTap { bank, tap, param } => {
                let idx = usize::from(bank) * T_REFL_BANK_TAPS + usize::from(tap);
                if let Some(t) = board_model.t_reflections.get(idx) {
                    match param {
                        ReflTapParam::GainL if t.gain_l.abs() > 1.0e-6 => {
                            theta[i] = -t.gain_l;
                            hess_diag[i] = 4.0;
                        }
                        ReflTapParam::GainR if t.gain_r.abs() > 1.0e-6 => {
                            theta[i] = -t.gain_r;
                            hess_diag[i] = 4.0;
                        }
                        _ => {}
                    }
                }
            }
            AfarsTargetKind::StripLog2Gain { .. } => {
                theta[i] = 0.0;
                hess_diag[i] = 2.0;
            }
            _ => {}
        }
    }

    let st0 = &board_model.strips[0];
    let mut gram = vec![0.0_f64; uplo_u_packed_len(AFARS_Z_HEAD_DIM)];
    let mut rhs = [0.0_f64; AFARS_Z_HEAD_DIM];
    let mut max_d = 0.0_f64;
    for c in 0..AFARS_Z_HEAD_DIM {
        let mut r_dot = 0.0_f64;
        for ch in 0..2 {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                r_dot -= st0.w_ro_head[c][ch][f] * st0.w_ro_lr[ch][f];
            }
        }
        rhs[c] = r_dot;
        for r in 0..=c {
            let mut dot = 0.0_f64;
            for ch in 0..2 {
                for f in 0..SONA_V5_FEATURES_PER_STRIP {
                    dot += st0.w_ro_head[r][ch][f] * st0.w_ro_head[c][ch][f];
                }
            }
            gram[uplo_u_index(r, c)] = dot;
            if r == c {
                max_d = max_d.max(dot);
            }
        }
    }
    let mut z_head = [0.0_f64; AFARS_Z_HEAD_DIM];
    if max_d > 1.0e-12
        && let Ok(sol) = solve_uplo_u_cholesky(&gram, &rhs, (max_d * 1.0e-8).max(1.0e-12))
    {
        for k in 0..AFARS_Z_HEAD_DIM {
            if sol[k].is_finite() {
                z_head[k] = sol[k].clamp(-15.5, 15.5);
            }
        }
    }

    let applied =
        apply_afars_targets_to_model_f64(board_model, base_eval_cfg, target_kinds, &theta, &z_head);
    let (fwd, carry_out) = eval_v5_model_forward_carrying_state(
        &applied.model,
        dry_l,
        dry_r,
        &applied.eval_cfg,
        carry_in,
    )
    .ok()?;
    let active_len = fwd.out_l.len().saturating_sub(warmup).max(1);
    let res_rms = (fwd.out_l[warmup..]
        .iter()
        .zip(&fwd.out_r[warmup..])
        .map(|(&l, &r)| 0.5 * (l * l + r * r))
        .sum::<f64>()
        / (active_len as f64))
        .sqrt();
    if res_rms >= MUTED_SETTING_RMS_THRESHOLD {
        return None;
    }

    let mut z_hat = [[0.0_f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
    let mut z_prec = [[0.0_f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
    for m in 0..AFARS_Z_HEAD_DIM {
        z_hat[0][m] = z_head[m] as f32;
        z_prec[0][m] = 4.0;
    }
    Some((
        PerSettingSolveResult {
            stem_index: stem.stem_index,
            is_reference_pivot: stem.is_reference_pivot,
            is_sweep: stem.is_sweep,
            is_switch_flip,
            enabled: stem.enabled,
            stem_weight: stem.stem_weight,
            switch_opts: stem.switch_opts,
            u_norm: stem.u_norm,
            uatt_loss: 0.0,
            target_ids: target_ids[..n_coords].to_vec(),
            theta_hat_delta: theta,
            z_head_hat_per_strip: z_hat,
            z_head_prec: z_prec,
            hess_diag,
            pullback_b_rows: Vec::new(),
        },
        carry_out,
    ))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;
    use dnam_vm::bin::{AfarsTargetId, AfarsTargetKind, ReflTapParam};

    use super::*;
    use crate::solver::afars::assemble::origin_shift::ensure_strip_linear_mute_head_span;
    use crate::solver::booster::set_strip_unity_passthrough;

    #[test]
    fn test_try_solve_muted_setting_closed_form_cancels_all_paths_and_rejects_unspanned() {
        let sr = 48_000.0;
        let n = 512;
        let dry: Vec<f64> = (0..n)
            .map(|i| 0.25 * (TAU * 440.0 * (i as f64) / sr).sin())
            .collect();
        let zero = vec![0.0_f64; n];

        let mut board = SonaV5ModelF64::new(sr);
        board.oversample_factor = 1;
        set_strip_unity_passthrough(&mut board.strips[0]);
        board.strips[0].w_ro_lr[0][16] = 0.6;
        board.strips[0].w_ro_lr[1][16] = 0.6;
        ensure_strip_linear_mute_head_span(&mut board.strips[0]);
        board.g_di_lr = [0.35, -0.25];
        board.t_reflections[0].delay_samples_48k = 16.0;
        board.t_reflections[0].gain_l = 0.15;
        board.t_reflections[0].gain_r = 0.12;

        let kinds = [
            AfarsTargetKind::GDi { ch: 0 },
            AfarsTargetKind::GDi { ch: 1 },
            AfarsTargetKind::GlobalReflGainMod,
            AfarsTargetKind::ReflTap {
                bank: 0,
                tap: 0,
                param: ReflTapParam::GainL,
            },
            AfarsTargetKind::ReflTap {
                bank: 0,
                tap: 0,
                param: ReflTapParam::GainR,
            },
            AfarsTargetKind::StripLog2Gain { strip: 0 },
            AfarsTargetKind::Slot31 { ch: 0 },
        ];
        let ids: Vec<AfarsTargetId> = kinds
            .iter()
            .map(|&k| AfarsTargetId::encode(k).expect("valid target id"))
            .collect();
        let stem = AfarsControlStem {
            stem_index: 1,
            is_reference_pivot: false,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: [-1.0; 16],
            dry_l: &dry,
            dry_r: &dry,
            target_l: &zero,
            target_r: &zero,
            sweep_windows: &[],
            freeze_hold_window: None,
        };
        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };

        let (res, _carry) = try_solve_muted_setting_closed_form(
            &board, &eval_cfg, &stem, &ids, &kinds, &dry, &dry, 64, None, false,
        )
        .expect("closed-form mute must cancel GDi, reflections, and Strip 0 readout");
        assert!((res.theta_hat_delta[0] + 0.35).abs() < 1.0e-9);
        assert!((res.theta_hat_delta[1] - 0.25).abs() < 1.0e-9);
        assert!((res.theta_hat_delta[2] + 1.0).abs() < 1.0e-9);
        assert!((res.theta_hat_delta[3] + 0.15).abs() < 1.0e-9);
        assert!((res.theta_hat_delta[4] + 0.12).abs() < 1.0e-9);
        assert_eq!(res.theta_hat_delta[5], 0.0);
        assert!((res.z_head_hat_per_strip[0][0] + 1.0).abs() < 1.0e-4);
        assert_eq!(res.z_head_prec[0][0], 4.0);

        // Without head span (`w_ro_head = 0`), Strip 0 cannot mute -> returns `None`.
        let mut unspanned = board;
        unspanned.strips[0].w_ro_head = [[[0.0; 28]; 2]; 8];
        assert!(
            try_solve_muted_setting_closed_form(
                &unspanned, &eval_cfg, &stem, &ids, &kinds, &dry, &dry, 64, None, true,
            )
            .is_none()
        );
    }
}
