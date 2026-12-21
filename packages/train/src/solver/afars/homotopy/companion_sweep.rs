//! Companion-baseline-shifted single-axis V-fold sweep solver for `P >= 3` hub-free Halton
//! companion poses (`ADR-0030`, `REQ-1.6`, `ref[train.pipeline.control-projection-fit]`).
//!
//! When a 1D V-fold sweep on `axis_c` has nonzero non-factored Halton companion controls
//! `u_{-c} != pivot_u[-c]`, solves the constant companion baseline `(comp_th, comp_z)` once on
//! the broadband anchor window nearest `pivot_u[axis_c]`, shifts `board_model` to that companion
//! baseline, fits `axis_c` strictly over `axis_c`'s own routed slots `axis_slots`, and adds
//! `(comp_th, comp_z)` back onto the emitted knots while preserving `hess_diag = 1e-4` on all
//! slots outside `axis_slots` so Joint Helmert-ANOVA's per-target sparsity mask stays exact.

use dnam_kernels::{SONA_V5_FEATURES_PER_STRIP, SONA_V5_MAX_STRIPS};
use dnam_vm::bin::{AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind};

use crate::error::TrainError;
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::model::SonaV5ModelF64;

use super::super::ctrl_latch::apply_afars_targets_to_model_f64;
use super::super::router::AfarsRoutingPlan;
use super::super::stem::{AfarsControlMeta, AfarsControlStem};
use super::mst::controls_differing_from_pose;
use super::pure_gain_gauge::{
    OneDimAxisCurve, PureGainCurve1D, demodulate_targets_by_slot31, has_nonzero_pure_gain,
    strip_factored_pure_controls,
};
use super::single_setting::solve_single_setting_with_carry;
use super::sweep_rollout::{SweepDynamicSummary, solve_mode_a_sweep_stem_warm_state_with_anchor};
use super::{
    AfarsHomotopyConfig, PerSettingSolveResult, expand_subset_result, routed_slots_for_moved,
};

/// Applies a solved constant companion baseline `(comp_th, comp_z)` onto `board_model` cleanly,
/// folding `StripLog2Gain` into `w_ro_lr` / `w_ro_head` and returning the absorbed `Slot31`
/// octave offset `[s31_l, s31_r]` for exact target demodulation.
fn build_companion_shifted_board(
    board_model: &SonaV5ModelF64,
    target_kinds: &[AfarsTargetKind],
    comp_th: &[f64],
    comp_z: &[f64; AFARS_Z_HEAD_DIM],
    cfg: &AfarsHomotopyConfig,
) -> (SonaV5ModelF64, [f64; 2]) {
    let base_eval = SonaV5EvalConfig {
        tier: cfg.tier,
        sample_rate_hz: cfg.sample_rate_hz,
        oversample_factor: cfg.oversample_factor.max(1),
        ..SonaV5EvalConfig::default()
    };
    let mut applied =
        apply_afars_targets_to_model_f64(board_model, &base_eval, target_kinds, comp_th, comp_z);
    for s in 0..SONA_V5_MAX_STRIPS {
        let g = applied.eval_cfg.g_strip[s];
        if (g - 1.0).abs() > 1.0e-9 {
            for ch in 0..2 {
                for f in 0..SONA_V5_FEATURES_PER_STRIP {
                    applied.model.strips[s].w_ro_lr[ch][f] *= g;
                }
            }
            for head in 0..AFARS_Z_HEAD_DIM {
                for ch in 0..2 {
                    for f in 0..SONA_V5_FEATURES_PER_STRIP {
                        applied.model.strips[s].w_ro_head[head][ch][f] *= g;
                    }
                }
            }
        }
    }
    let mut s31 = [0.0_f64; 2];
    for (i, &k) in target_kinds.iter().enumerate().take(comp_th.len()) {
        if let AfarsTargetKind::Slot31 { ch } = k
            && usize::from(ch) < 2
        {
            s31[usize::from(ch)] = comp_th[i].clamp(-4.0, 4.0);
        }
    }
    (applied.model, s31)
}

/// Result of solving a companion-shifted 1D V-fold sweep prior to final Wave-1 global-gauge
/// companion recomposition (`wave_dispatch.rs`).
pub(super) struct CompanionSweepSolveOutput {
    pub(super) axis_c: usize,
    pub(super) pure_knot_results: Vec<PerSettingSolveResult>,
    pub(super) fallback_comp_th: Vec<f64>,
    pub(super) fallback_comp_z: [f64; AFARS_Z_HEAD_DIM],
    pub(super) g_pure_comp: [f64; 2],
    pub(super) dynamic_summary: SweepDynamicSummary,
    pub(super) axis_curve: OneDimAxisCurve,
}

/// Solves a single-axis V-fold sweep whose non-factored Halton companion controls depart from
/// `pivot_u` (`companion_matches_pivot == false`), isolating `axis_c` strictly onto its own
/// routed slots `axis_slots` while keeping `hess_diag = 1.0e-4` on all companion-only slots.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_companion_shifted_1d_sweep(
    board_model: &SonaV5ModelF64,
    stem: &AfarsControlStem<'_>,
    axis_c: usize,
    pivot_sw: &[u8; 16],
    pivot_u: &[f32; 16],
    init_th: &[f64],
    init_z: &[f64; AFARS_Z_HEAD_DIM],
    g_pure_comp: [f64; 2],
    pure_curves: &[PureGainCurve1D],
    meta: &AfarsControlMeta,
    routing: &AfarsRoutingPlan,
    cfg: &AfarsHomotopyConfig,
) -> Result<CompanionSweepSolveOutput, TrainError> {
    let n_coords = routing.target_ids.len().min(AFARS_MAX_TARGETS);
    let n_al = stem.aligned_len();
    let anchor_u = pivot_u[axis_c];

    // 1. Pick the sweep window closest to `axis_c == anchor_u` with active signal to estimate the
    //    constant companion baseline `(comp_th, comp_z)`.
    let anc_win = stem
        .sweep_windows
        .iter()
        .filter(|w| {
            w.end_frame
                .min(n_al)
                .saturating_sub(w.start_frame.min(n_al))
                >= 512
        })
        .min_by(|a, b| {
            (a.u_norm[axis_c] - anchor_u)
                .abs()
                .total_cmp(&(b.u_norm[axis_c] - anchor_u).abs())
        });

    let mut comp_th = vec![0.0_f64; n_coords];
    let mut comp_z = [0.0_f64; AFARS_Z_HEAD_DIM];
    if let Some(w_anc) = anc_win {
        let st = w_anc.start_frame.min(n_al);
        let en = w_anc.end_frame.min(n_al);
        let mut comp_moved = controls_differing_from_pose(
            &w_anc.switch_opts,
            &w_anc.u_norm,
            pivot_sw,
            pivot_u,
            meta,
        );
        comp_moved.retain(|&c| c != axis_c);
        let comp_moved = strip_factored_pure_controls(&comp_moved, pure_curves, routing);
        if !comp_moved.is_empty() {
            let comp_slots = routed_slots_for_moved(routing, &comp_moved, init_th, n_coords);
            let sub_ids: Vec<AfarsTargetId> =
                comp_slots.iter().map(|&i| routing.target_ids[i]).collect();
            let sub_kinds: Vec<_> = comp_slots
                .iter()
                .map(|&i| routing.target_kinds[i])
                .collect();
            let sub_pred: Vec<f64> = comp_slots.iter().map(|&i| init_th[i]).collect();

            // If `axis_c` itself has a Phase-0 PureOutputGain curve, demodulate `w_anc`'s slight
            // `u_anc - anchor_u` centroid offset so `w_anc` sits cleanly at `axis_c == anchor_u`.
            let self_g = pure_curves
                .iter()
                .find(|pc| pc.ctrl_idx == axis_c)
                .map_or([0.0, 0.0], |pc| pc.eval(w_anc.u_norm[axis_c]));
            let (anc_tl, anc_tr) = if has_nonzero_pure_gain(self_g) {
                demodulate_targets_by_slot31(&stem.target_l[st..en], &stem.target_r[st..en], self_g)
            } else {
                (
                    stem.target_l[st..en].to_vec(),
                    stem.target_r[st..en].to_vec(),
                )
            };
            let is_sw = (0..meta.num_controls.min(16))
                .any(|c| meta.is_switch(c) && w_anc.switch_opts[c] != pivot_sw[c]);
            let mut anc_u = w_anc.u_norm;
            anc_u[axis_c] = anchor_u;
            let anc_stem = AfarsControlStem {
                stem_index: stem.stem_index,
                is_reference_pivot: false,
                is_sweep: false,
                enabled: true,
                stem_weight: stem.stem_weight,
                switch_opts: w_anc.switch_opts,
                u_norm: anc_u,
                dry_l: &stem.dry_l[st..en],
                dry_r: &stem.dry_r[st..en],
                target_l: &anc_tl,
                target_r: &anc_tr,
                sweep_windows: &[],
                freeze_hold_window: None,
            };
            let mut anc_cfg = *cfg;
            anc_cfg.max_iters_per_setting = cfg.max_iters_per_setting.clamp(1, 16);
            if let Ok((res_c, _)) = solve_single_setting_with_carry(
                board_model,
                &anc_stem,
                &sub_ids,
                &sub_kinds,
                &sub_pred,
                init_z,
                None,
                is_sw,
                &anc_cfg,
            ) {
                let exp_c =
                    expand_subset_result(res_c, &comp_slots, &routing.target_ids[..n_coords]);
                comp_th = exp_c.theta_hat_delta;
                for m in 0..AFARS_Z_HEAD_DIM {
                    comp_z[m] = f64::from(exp_c.z_head_hat_per_strip[0][m]);
                }
            }
        }
    }

    // 2. Shift `board_model` to `(comp_th, comp_z)` and demodulate `Slot31` baseline.
    let (comp_board, comp_s31) = build_companion_shifted_board(
        board_model,
        &routing.target_kinds[..n_coords],
        &comp_th,
        &comp_z,
        cfg,
    );
    let axis_slots = routed_slots_for_moved(routing, &[axis_c], &[], n_coords);
    let sub_ids: Vec<AfarsTargetId> = axis_slots.iter().map(|&i| routing.target_ids[i]).collect();
    let sub_kinds: Vec<_> = axis_slots
        .iter()
        .map(|&i| routing.target_kinds[i])
        .collect();
    let zero_sub = vec![0.0_f64; axis_slots.len()];
    let zero_z = [0.0_f64; AFARS_Z_HEAD_DIM];

    // 3. Solve `axis_c` strictly over `axis_slots` with `pin_anchor_zero = true`.
    let out = if has_nonzero_pure_gain(comp_s31) {
        let (dl, dr) = demodulate_targets_by_slot31(stem.target_l, stem.target_r, comp_s31);
        let mut s_demod = *stem;
        s_demod.target_l = &dl;
        s_demod.target_r = &dr;
        solve_mode_a_sweep_stem_warm_state_with_anchor(
            &comp_board,
            &s_demod,
            meta,
            &sub_ids,
            &sub_kinds,
            &zero_sub,
            &zero_z,
            true,
            Some(anchor_u),
            cfg,
        )?
    } else {
        solve_mode_a_sweep_stem_warm_state_with_anchor(
            &comp_board,
            stem,
            meta,
            &sub_ids,
            &sub_kinds,
            &zero_sub,
            &zero_z,
            true,
            Some(anchor_u),
            cfg,
        )?
    };

    // 4. Return pure 1D knot deltas (with `hess_diag = 1.0e-4` outside `axis_slots`) and the
    //    `OneDimAxisCurve` so `wave_dispatch` recomposes ALL companion-shifted sweeps in one
    //    order-independent global Wave-1 additive gauge once all 1D axes complete.
    let mut pure_knot_results = Vec::with_capacity(out.window_results.len());
    let mut pure_deltas: Vec<(f32, Vec<f64>, [f64; AFARS_Z_HEAD_DIM])> =
        Vec::with_capacity(out.window_results.len());
    for r in out.window_results {
        let expanded = expand_subset_result(r, &axis_slots, &routing.target_ids[..n_coords]);
        let mut dz = [0.0_f64; AFARS_Z_HEAD_DIM];
        for m in 0..AFARS_Z_HEAD_DIM {
            dz[m] = f64::from(expanded.z_head_hat_per_strip[0][m]);
        }
        pure_deltas.push((
            expanded.u_norm[axis_c],
            expanded.theta_hat_delta.clone(),
            dz,
        ));
        pure_knot_results.push(expanded);
    }
    let axis_curve =
        OneDimAxisCurve::from_pure_deltas(axis_c, pivot_u[axis_c], &pure_deltas, n_coords);

    Ok(CompanionSweepSolveOutput {
        axis_c,
        pure_knot_results,
        fallback_comp_th: comp_th,
        fallback_comp_z: comp_z,
        g_pure_comp,
        dynamic_summary: out.dynamic_summary,
        axis_curve,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_kernels::SONA_V5_MAX_STRIPS;
    use dnam_vm::Tier;
    use dnam_vm::bin::{ControlClampDescriptorWire, DNBN_FLAG_STEREO_OUT};
    use dnam_vm::control::ControlClampDescriptor;
    use dnam_vm::control::afars::eval_afars_wire_point_f32;

    use super::*;
    use crate::solver::afars::assemble::{
        AfarsAssemblyConfig, assemble_afars_from_solved_settings,
    };
    use crate::solver::afars::board::{CircuitUnionBoardConfig, build_simo_circuit_union_board};
    use crate::solver::afars::ctrl_latch::eval_v5_afars_stationary_forward;
    use crate::solver::afars::homotopy::solve_stems_two_wave_homotopy;
    use crate::solver::afars::router::route_controls_from_audio_observables;
    use crate::solver::afars::stem::SweepWindowSlice;
    use crate::solver::booster::set_strip_unity_passthrough;

    #[test]
    fn test_p3_halton_nonzero_companion_vfold_pure_gain_and_tone_drive_holdout() {
        let sr = 48_000.0;
        let n = 16_000;
        let freqs = [
            63.0, 110.0, 196.0, 330.0, 587.0, 1_046.0, 1_864.0, 3_322.0, 5_919.0, 10_548.0,
            15_800.0,
        ];
        let mut dry = vec![0.0_f64; n];
        let mut st = 0x5151_2026_0003_u64;
        for &f in &freqs {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            let phi = ((st >> 33) as f64 / (u32::MAX as f64)) * TAU;
            for (i, dst) in dry.iter_mut().enumerate() {
                *dst += 0.045 * (TAU * f * (i as f64) / sr + phi).sin();
            }
        }
        // 3-range-knob rig: u0 = Drive (cubic), u1 = Tone (shelf/LP tilt, flat at ReferencePivot u1=0),
        // u2 = Master Trim (`k=2`, PureOutputGain with nonzero Halton companions u0=-0.275, u1=+0.183).
        let synth = |x_buf: &[f64],
                     u0_fn: &dyn Fn(usize) -> f64,
                     u1_fn: &dyn Fn(usize) -> f64,
                     u2_fn: &dyn Fn(usize) -> f64| {
            let pdc = crate::CORE_PDC_BYPASS_1X;
            let mut out = vec![0.0_f64; x_buf.len()];
            let mut lp = 0.0_f64;
            for (i, &x) in x_buf.iter().enumerate() {
                let d = (0.65 + 0.25 * u0_fn(i)) * x;
                let nl = d - 0.04 * d * d * d;
                lp = 0.55 * nl + 0.45 * lp;
                let hp = nl - lp;
                let tone = nl - 0.35 * u1_fn(i) * hp;
                let trim = 0.85 + 0.15 * u2_fn(i);
                if i + pdc < out.len() {
                    out[i + pdc] = trim * tone;
                }
            }
            out
        };
        let vfold_at = |i: usize| -> f64 {
            let frac = (i as f64) / ((n - 1) as f64);
            if frac <= 0.5 {
                -1.0 + 4.0 * frac
            } else {
                3.0 - 4.0 * frac
            }
        };

        // Nonzero Halton companion poses for ALL THREE sweeps (k=0, k=1, k=2)!
        let mut comp0 = [0.0_f32; 16];
        comp0[1] = -0.183_333_34;
        comp0[2] = -0.33;
        let mut comp1 = [0.0_f32; 16];
        comp1[0] = -0.25;
        comp1[2] = 0.33;
        let mut comp2 = [0.0_f32; 16];
        comp2[0] = -0.275;
        comp2[1] = 0.183_333_34;

        let y_star = synth(&dry[..4_096], &|_| 0.0, &|_| 0.0, &|_| 0.0);
        let y_swp0 = synth(&dry, &vfold_at, &|_| f64::from(comp0[1]), &|_| {
            f64::from(comp0[2])
        });
        let y_swp1 = synth(&dry, &|_| f64::from(comp1[0]), &vfold_at, &|_| {
            f64::from(comp1[2])
        });
        let y_swp2 = synth(
            &dry,
            &|_| f64::from(comp2[0]),
            &|_| f64::from(comp2[1]),
            &vfold_at,
        );
        let y_dopt0 = synth(&dry[..4_096], &|_| 0.75, &|_| 0.75, &|_| -0.75);
        let y_dopt1 = synth(&dry[..4_096], &|_| 0.75, &|_| -0.75, &|_| 0.75);

        let mk_wins = |ctrl_idx: usize, comp_u: [f32; 16]| -> Vec<SweepWindowSlice> {
            let win_w = 1_536_usize;
            let max_s = n - win_w;
            (0..9)
                .map(|k| {
                    let s = (k * max_s) / 8;
                    let e = s + win_w;
                    let sample_f = s + (win_w * 27) / 40;
                    let mut u = comp_u;
                    u[ctrl_idx] = vfold_at(sample_f) as f32;
                    SweepWindowSlice {
                        start_frame: s,
                        end_frame: e,
                        switch_opts: [0; 16],
                        u_norm: u,
                        weight: 1.0,
                    }
                })
                .collect()
        };
        let wins0 = mk_wins(0, comp0);
        let wins1 = mk_wins(1, comp1);
        let wins2 = mk_wins(2, comp2);

        let mk_range = || -> ControlClampDescriptorWire {
            ControlClampDescriptor {
                ctrl_kind: 0,
                lobatto_degree: 2,
                safe_min_base: -1.0,
                safe_max_base: 1.0,
                scale_norm: 1.0,
                ..ControlClampDescriptor::default()
            }
            .to_wire()
        };
        let descs = vec![mk_range(), mk_range(), mk_range()];
        let meta = AfarsControlMeta::from_descriptors(&descs);

        let mut seed = SonaV5ModelF64::new(sr);
        seed.oversample_factor = 1;
        seed.header_flags &= !DNBN_FLAG_STEREO_OUT;
        set_strip_unity_passthrough(&mut seed.strips[0]);
        seed.strips[0].w_ro_lr = [[0.0; 28]; 2];
        seed.g_di_lr = [0.5525, 0.5525];
        seed.controls = descs;

        let stems = [
            AfarsControlStem {
                stem_index: 0,
                is_reference_pivot: true,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry[..4_096],
                dry_r: &dry[..4_096],
                target_l: &y_star,
                target_r: &y_star,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 1,
                is_reference_pivot: false,
                is_sweep: true,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: comp0,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_swp0,
                target_r: &y_swp0,
                sweep_windows: &wins0,
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 2,
                is_reference_pivot: false,
                is_sweep: true,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: comp1,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_swp1,
                target_r: &y_swp1,
                sweep_windows: &wins1,
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 3,
                is_reference_pivot: false,
                is_sweep: true,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: comp2,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_swp2,
                target_r: &y_swp2,
                sweep_windows: &wins2,
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 4,
                is_reference_pivot: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: {
                    let mut u = [0.0; 16];
                    u[0] = 0.75;
                    u[1] = 0.75;
                    u[2] = -0.75;
                    u
                },
                dry_l: &dry[..4_096],
                dry_r: &dry[..4_096],
                target_l: &y_dopt0,
                target_r: &y_dopt0,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 5,
                is_reference_pivot: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: {
                    let mut u = [0.0; 16];
                    u[0] = 0.75;
                    u[1] = -0.75;
                    u[2] = 0.75;
                    u
                },
                dry_l: &dry[..4_096],
                dry_r: &dry[..4_096],
                target_l: &y_dopt1,
                target_r: &y_dopt1,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
        ];

        // Verify 36-ERB Phase-0 PureOutputGain extraction directly on nonzero Halton companion (`k=2`).
        let erb_curve = super::super::pure_gain_gauge::extract_pure_gain_curve_from_erb_transfer(
            &stems[3], 2, 0.0, sr, false,
        )
        .expect("36-ERB PureOutputGain curve on nonzero Halton companion");
        let g_hi = erb_curve.eval(1.0)[0];
        let g_lo = erb_curve.eval(-1.0)[0];
        let exp_hi = (1.0_f64 / 0.85).log2();
        let exp_lo = (0.70_f64 / 0.85).log2();
        assert!(
            (g_hi - exp_hi).abs() < 0.04 && (g_lo - exp_lo).abs() < 0.04,
            "36-ERB PureOutputGain recovery drifted: got ({g_lo:.4}, {g_hi:.4}) vs expected ({exp_lo:.4}, {exp_hi:.4})"
        );

        let board = build_simo_circuit_union_board(
            Some(&seed),
            &stems,
            &meta,
            CircuitUnionBoardConfig {
                tier: Tier::Lite,
                sample_rate_hz: sr,
                oversample_factor: 1,
                is_stereo: false,
                target_pdc_samples: crate::CORE_PDC_BYPASS_1X,
                ..CircuitUnionBoardConfig::default()
            },
        )
        .unwrap();
        let routing =
            route_controls_from_audio_observables(&board, &stems, &meta, Tier::Lite, false);
        assert!(
            routing.per_ctrl_effects[2].pure_output_gain,
            "k=2 Master Trim on nonzero Halton companion must classify as PureOutputGain"
        );
        let h_cfg = AfarsHomotopyConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            is_stereo: false,
            max_iters_per_setting: 24,
            ..AfarsHomotopyConfig::default()
        };
        let mut h_res =
            solve_stems_two_wave_homotopy(&board.board_model, &stems, &meta, &routing, &h_cfg)
                .unwrap();
        for s in &mut h_res.settings {
            if s.is_reference_pivot {
                s.theta_hat_delta.fill(0.0);
                s.z_head_hat_per_strip = [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
            }
        }
        let asm = assemble_afars_from_solved_settings(
            &board.board_model,
            &h_res.settings,
            &meta,
            &h_res.sweep_summaries,
            &AfarsAssemblyConfig {
                tier: Tier::Lite,
                verify_board_digest: true,
                enable_cliques: true,
                enable_origin_shift: false,
            },
        )
        .unwrap();

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let cases: &[(&str, f32, f32, f32, f64)] = &[
            ("l4_trim_hi", 0.0, 0.0, 1.0, -24.0),
            ("l4_trim_lo", 0.0, 0.0, -1.0, -24.0),
            ("l4_drive_hi", 1.0, 0.0, 0.0, -22.0),
            ("l4_tone_hi", 0.0, 1.0, 0.0, -20.0),
            ("l6_all_hi", 0.8, 0.8, 0.8, -20.0),
        ];
        let mut diag = String::new();
        let mut any_fail = false;
        for &(name, u0, u1, u2, gate_db) in cases {
            let tgt = synth(
                &dry[..4_096],
                &|_| f64::from(u0),
                &|_| f64::from(u1),
                &|_| f64::from(u2),
            );
            let mut u = [0.0_f32; 16];
            u[0] = u0;
            u[1] = u1;
            u[2] = u2;
            let fwd = eval_v5_afars_stationary_forward(
                &asm.model,
                &[0; 16],
                &u,
                &dry[..4_096],
                &dry[..4_096],
                &eval_cfg,
            )
            .unwrap();
            let mut err = 0.0_f64;
            let mut ref_e = 1.0e-12_f64;
            for (&p, &t) in fwd.out_l[256..].iter().zip(&tgt[256..]) {
                err += (p - t) * (p - t);
                ref_e += t * t;
            }
            let pl = 10.0 * (err / ref_e).max(1.0e-12).log10();
            let (th_ev, z_ev) =
                eval_afars_wire_point_f32(&asm.wire, 0, &[0; 16], &u, &[0.0; 8], &[0.0; 4]);
            let s31_slot = routing
                .target_kinds
                .iter()
                .position(|k| matches!(k, AfarsTargetKind::Slot31 { ch: 0 }));
            let s31_ev = s31_slot.map_or(0.0, |i| th_ev[i]);
            diag.push_str(&format!(
                "{name}={pl:.2}dB(s31={s31_ev:.4},z0={:.4}) ",
                z_ev[0]
            ));
            if u0 == 0.0 && u1 == 0.0 && u2 != 0.0 {
                assert!(
                    z_ev[0].abs() <= 1.0e-5,
                    "k=2 PureOutputGain must keep z_head === 0 (got {:.6})",
                    z_ev[0]
                );
            }
            if pl > gate_db {
                any_fail = true;
            }
        }
        let s31_slot = routing
            .target_kinds
            .iter()
            .position(|k| matches!(k, AfarsTargetKind::Slot31 { ch: 0 }));
        let mut s3_diag = String::new();
        if let Some(si) = s31_slot {
            for r in &h_res.settings {
                if r.stem_index == 3 {
                    s3_diag.push_str(&format!(
                        "(u2={:.2}:th={:.4},h={:.2e}) ",
                        r.u_norm[2], r.theta_hat_delta[si], r.hess_diag[si]
                    ));
                }
            }
        }
        assert!(
            !any_fail,
            "P=3 Halton companion holdout failed: {diag} | s31_slot={s31_slot:?} slots2={:?} stem3=[{s3_diag}]",
            routing.per_ctrl_slots[2]
        );
    }
}
