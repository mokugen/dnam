//! Dual within-stem partial-difference and adaptive-ridge multivariate harmonic-scaling router
//! (`ADR-0030`, `REQ-1.6`, `REQ-1.9`, `ref[train.pipeline.control-projection-fit]`).
//!
//! Combines exact within-stem single-axis sweep partial differences with rank-safe linear + hinge
//! adaptive-ridge regression over the `10-D` per-window acoustic invariants from
//! [`super::invariants`], plus a fail-open active-knob floor so arbitrary hub-free space-filling
//! designs route every control without star-ray filtering or control-name heuristics.

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::board::CircuitUnionBoardResult;
use super::super::stem::{AfarsControlMeta, AfarsControlStem};
use super::ControlEffectMask;
use super::invariants::{
    DB_PER_OCTAVE, MIN_CTRL_SPAN, NUM_ACOUSTIC_INVARIANTS, WindowInvariants, band16_shape_diff_db,
    detect_single_varying_sweep_axis,
};
use super::wasserstein::{
    WASSERSTEIN_MIN_COHERENCE, WASSERSTEIN_MIN_SHIFT_OCT, compute_band16_wasserstein_transport,
};

/// Relative ridge weight `lambda = RIDGE_REL * tr(D^T W D) / rank` for multivariate regression.
const MULTIVARIATE_RIDGE_REL: f64 = 1.0e-3;

/// Aggregated per-control effect amplitudes combining within-stem partial differences and
/// multivariate ridge regression estimates.
#[derive(Clone, Copy, Debug, Default)]
struct ControlEffectAmplitudes {
    delta_gain_db: f64,
    delta_thd_ratio: f64,
    delta_log2_thd: f64,
    delta_tilt_oct: f64,
    delta_mid_oct: f64,
    delta_erb_shape_db: f64,
    delta_wasserstein_oct: f64,
    wasserstein_coherence: f64,
    delta_crest_oct: f64,
    delta_crest_raw: f64,
    delta_env_slope_oct: f64,
    delta_tail_oct: f64,
    delta_delay_samp: f64,
    delta_lfo_hz: f64,
    delta_lfo_depth: f64,
    delta_lfo_oct: f64,
    delta_zoh_raw: f64,
    delta_alias_oct: f64,
    delta_dry_r2: f64,
    delta_dry_coh: f64,
    has_active_observation: bool,
    under_determined: bool,
}

fn accumulate_pair_diff(
    a: &WindowInvariants,
    b: &WindowInvariants,
    sample_rate_hz: f64,
    dst: &mut ControlEffectAmplitudes,
) {
    dst.has_active_observation = true;
    dst.delta_gain_db = dst.delta_gain_db.max((a.rms_gain_db - b.rms_gain_db).abs());
    if a.is_muted || b.is_muted {
        return;
    }
    dst.delta_thd_ratio = dst
        .delta_thd_ratio
        .max((a.nonlinear_ratio - b.nonlinear_ratio).abs());
    dst.delta_log2_thd = dst.delta_log2_thd.max((a.feat[1] - b.feat[1]).abs());
    dst.delta_tilt_oct = dst.delta_tilt_oct.max((a.feat[2] - b.feat[2]).abs());
    dst.delta_mid_oct = dst.delta_mid_oct.max((a.feat[3] - b.feat[3]).abs());
    if let Some(shape_db) = band16_shape_diff_db(a, b) {
        dst.delta_erb_shape_db = dst.delta_erb_shape_db.max(shape_db);
    }
    if let Some(tr) = compute_band16_wasserstein_transport(a, b, sample_rate_hz)
        && tr.delta_log2_fc_oct.abs() > dst.delta_wasserstein_oct
        && tr.coherence >= dst.wasserstein_coherence.min(WASSERSTEIN_MIN_COHERENCE)
    {
        dst.delta_wasserstein_oct = tr.delta_log2_fc_oct.abs();
        dst.wasserstein_coherence = dst.wasserstein_coherence.max(tr.coherence);
    }
    dst.delta_crest_oct = dst.delta_crest_oct.max((a.feat[4] - b.feat[4]).abs());
    dst.delta_crest_raw = dst
        .delta_crest_raw
        .max((a.crest_ratio - b.crest_ratio).abs());
    dst.delta_env_slope_oct = dst.delta_env_slope_oct.max((a.feat[5] - b.feat[5]).abs());
    if a.tail_valid && b.tail_valid && (a.delay_strength > 6.5 || b.delay_strength > 6.5) {
        dst.delta_tail_oct = dst.delta_tail_oct.max((a.feat[6] - b.feat[6]).abs());
        dst.delta_delay_samp = dst
            .delta_delay_samp
            .max((a.peak_delay_48k - b.peak_delay_48k).abs())
            .max((a.delay_strength - b.delay_strength).abs() * 4.0);
    }
    if a.lfo_valid && b.lfo_valid {
        dst.delta_lfo_hz = dst.delta_lfo_hz.max((a.lfo_rate_hz - b.lfo_rate_hz).abs());
        dst.delta_lfo_depth = dst
            .delta_lfo_depth
            .max((a.lfo_depth_score - b.lfo_depth_score).abs());
        dst.delta_lfo_oct = dst.delta_lfo_oct.max((a.feat[7] - b.feat[7]).abs());
    }
    dst.delta_zoh_raw = dst
        .delta_zoh_raw
        .max((a.zoh_staircase_score - b.zoh_staircase_score).abs());
    dst.delta_alias_oct = dst.delta_alias_oct.max((a.feat[8] - b.feat[8]).abs());
    dst.delta_dry_r2 = dst.delta_dry_r2.max((a.dry_corr_r2 - b.dry_corr_r2).abs());
    dst.delta_dry_coh = dst.delta_dry_coh.max((a.feat[9] - b.feat[9]).abs());
}

/// Exact within-stem partial differences on single-axis sweeps (works for arbitrary interior
/// companion poses) plus exact 1-control-difference stationary stem pairs.
fn apply_within_stem_partial_differences(
    stems: &[AfarsControlStem<'_>],
    meta: &AfarsControlMeta,
    windows: &[WindowInvariants],
    sample_rate_hz: f64,
    amps: &mut [ControlEffectAmplitudes],
) {
    let p = meta.num_controls.min(16);
    for (stem_pos, stem) in stems.iter().enumerate() {
        let Some(axis) = detect_single_varying_sweep_axis(stem, meta) else {
            continue;
        };
        if axis >= p {
            continue;
        }
        let mut stem_wins: Vec<&WindowInvariants> =
            windows.iter().filter(|w| w.stem_pos == stem_pos).collect();
        stem_wins.sort_by(|a, b| a.u_norm[axis].total_cmp(&b.u_norm[axis]));

        // Accumulate adjacent-knot V-fold 1-D Wasserstein CDF pole transport along the sorted axis.
        let mut net_w_delta = 0.0_f64;
        let mut min_adj_coh = 1.0_f64;
        let mut any_adj_w = false;
        for pair in stem_wins.windows(2) {
            if !pair[0].is_muted
                && !pair[1].is_muted
                && let Some(tr) =
                    compute_band16_wasserstein_transport(pair[0], pair[1], sample_rate_hz)
            {
                net_w_delta += tr.delta_log2_fc_oct;
                if tr.w1_distance_oct > 0.05 {
                    min_adj_coh = min_adj_coh.min(tr.coherence);
                    any_adj_w = true;
                }
            }
        }
        if any_adj_w
            && net_w_delta.abs() > amps[axis].delta_wasserstein_oct
            && min_adj_coh >= WASSERSTEIN_MIN_COHERENCE
        {
            amps[axis].delta_wasserstein_oct = net_w_delta.abs();
            amps[axis].wasserstein_coherence = amps[axis].wasserstein_coherence.max(min_adj_coh);
        }

        for (i, wa) in stem_wins.iter().enumerate() {
            for wb in stem_wins.iter().skip(i + 1) {
                let du = if meta.is_switch(axis) {
                    usize::from(wa.switch_opts[axis] != wb.switch_opts[axis]) as f64
                } else {
                    f64::from((wa.u_norm[axis] - wb.u_norm[axis]).abs())
                };
                if du > 0.10 {
                    accumulate_pair_diff(wa, wb, sample_rate_hz, &mut amps[axis]);
                }
            }
        }
    }

    let stat_wins: Vec<&WindowInvariants> = windows
        .iter()
        .filter(|w| !stems[w.stem_pos].is_sweep)
        .collect();
    for (i, wa) in stat_wins.iter().enumerate() {
        for wb in stat_wins.iter().skip(i + 1) {
            let mut diff_ctrl: Option<usize> = None;
            let mut multi = false;
            for c in 0..p {
                let differs = if meta.is_switch(c) {
                    wa.switch_opts[c] != wb.switch_opts[c]
                } else {
                    (wa.u_norm[c] - wb.u_norm[c]).abs() > 1.0e-3
                };
                if differs {
                    if diff_ctrl.is_some() {
                        multi = true;
                        break;
                    }
                    diff_ctrl = Some(c);
                }
            }
            if !multi && let Some(c) = diff_ctrl {
                accumulate_pair_diff(wa, wb, sample_rate_hz, &mut amps[c]);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum DesignCol {
    Intercept,
    Linear {
        ctrl: usize,
        mean: f64,
        span: f64,
    },
    Hinge {
        ctrl: usize,
        center: f64,
        mean: f64,
        span: f64,
    },
    SwitchOpt {
        ctrl: usize,
        opt: u8,
        mean: f64,
    },
}

fn eval_design_col(col: DesignCol, w: &WindowInvariants) -> f64 {
    match col {
        DesignCol::Intercept => 1.0,
        DesignCol::Linear { ctrl, mean, .. } => f64::from(w.u_norm[ctrl]) - mean,
        DesignCol::Hinge {
            ctrl, center, mean, ..
        } => (f64::from(w.u_norm[ctrl]) - center).abs() - mean,
        DesignCol::SwitchOpt { ctrl, opt, mean } => {
            if w.switch_opts[ctrl] == opt {
                1.0 - mean
            } else {
                -mean
            }
        }
    }
}

fn build_design_columns(
    rows: &[&WindowInvariants],
    meta: &AfarsControlMeta,
) -> (Vec<DesignCol>, Vec<bool>) {
    let p = meta.num_controls.min(16);
    let mut cols = vec![DesignCol::Intercept];
    let mut active_ctrl = vec![false; p];
    let n = rows.len().max(1) as f64;

    let mut linear_count = 0_usize;
    let mut switch_col_count = 0_usize;
    let mut cont_stats: Vec<(usize, f64, f64)> = Vec::new();
    for c in 0..p {
        if meta.is_switch(c) {
            let mut opts: Vec<u8> = rows.iter().map(|r| r.switch_opts[c]).collect();
            opts.sort_unstable();
            opts.dedup();
            if opts.len() >= 2 {
                active_ctrl[c] = true;
                for &opt in opts.iter().skip(1) {
                    let mean = rows.iter().filter(|r| r.switch_opts[c] == opt).count() as f64 / n;
                    cols.push(DesignCol::SwitchOpt { ctrl: c, opt, mean });
                    switch_col_count += 1;
                }
            }
        } else {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            let mut sum = 0.0_f64;
            for r in rows {
                let u = f64::from(r.u_norm[c]);
                lo = lo.min(u);
                hi = hi.max(u);
                sum += u;
            }
            let span = hi - lo;
            if span > MIN_CTRL_SPAN {
                active_ctrl[c] = true;
                let mean = sum / n;
                cols.push(DesignCol::Linear {
                    ctrl: c,
                    mean,
                    span,
                });
                linear_count += 1;
                cont_stats.push((c, mean, span));
            }
        }
    }

    let base_cols = 1 + linear_count + switch_col_count;
    if rows.len() >= base_cols + 2 {
        for (c, center, span) in cont_stats {
            if cols.len() + 1 > rows.len() {
                break;
            }
            let h_mean = rows
                .iter()
                .map(|r| (f64::from(r.u_norm[c]) - center).abs())
                .sum::<f64>()
                / n;
            let h_var = rows
                .iter()
                .map(|r| {
                    let d = (f64::from(r.u_norm[c]) - center).abs() - h_mean;
                    d * d
                })
                .sum::<f64>()
                / n;
            if h_var > 1.0e-5 {
                cols.push(DesignCol::Hinge {
                    ctrl: c,
                    center,
                    mean: h_mean,
                    span,
                });
            }
        }
    }
    (cols, active_ctrl)
}

/// Rank-safe adaptive-ridge multivariate linear + hinge regression over all valid windows for
/// each of the `10` acoustic invariants (`f_0` retains muted windows; `f_1..f_9` exclude muted
/// `< -70 dBFS` windows).
fn apply_adaptive_ridge_multivariate(
    meta: &AfarsControlMeta,
    windows: &[WindowInvariants],
    amps: &mut [ControlEffectAmplitudes],
) {
    let p = meta.num_controls.min(16);
    if windows.len() < 2 || p == 0 {
        for a in amps.iter_mut().take(p) {
            a.under_determined = true;
        }
        return;
    }

    let mut row_buf = Vec::with_capacity(windows.len());
    for feat_idx in 0..NUM_ACOUSTIC_INVARIANTS {
        row_buf.clear();
        for w in windows {
            let keep = match feat_idx {
                0 => true,
                6 => w.tail_valid,
                7 => w.lfo_valid,
                _ => !w.is_muted,
            };
            if keep {
                row_buf.push(w);
            }
        }
        if row_buf.len() < 2 {
            continue;
        }
        let (cols, active_ctrl) = build_design_columns(&row_buf, meta);
        let m = cols.len();
        if m <= 1 {
            continue;
        }
        if feat_idx == 1 && row_buf.len() < m {
            for c in 0..p {
                if active_ctrl[c] {
                    amps[c].under_determined = true;
                }
            }
        }

        let mut gram = vec![0.0_f64; uplo_u_packed_len(m)];
        let mut rhs = vec![0.0_f64; m];
        let mut phi = vec![0.0_f64; m];
        for r in &row_buf {
            let wt = r.weight;
            let y = r.feat[feat_idx];
            for j in 0..m {
                phi[j] = eval_design_col(cols[j], r);
            }
            for c in 0..m {
                let w_pc = wt * phi[c];
                rhs[c] += w_pc * y;
                for rr in 0..=c {
                    gram[uplo_u_index(rr, c)] += phi[rr] * w_pc;
                }
            }
        }

        let mut max_diag = 0.0_f64;
        let mut trace = 0.0_f64;
        for j in 1..m {
            let d = gram[uplo_u_index(j, j)];
            max_diag = max_diag.max(d);
            trace += d;
        }
        if max_diag <= 1.0e-12 {
            continue;
        }
        let eff_rank = (1..m)
            .filter(|&j| gram[uplo_u_index(j, j)] > 1.0e-8 * max_diag)
            .count()
            .max(1);
        let lambda = (MULTIVARIATE_RIDGE_REL * trace / (eff_rank as f64)).max(1.0e-8);
        for j in 1..m {
            gram[uplo_u_index(j, j)] += lambda;
        }
        gram[uplo_u_index(0, 0)] += 1.0e-12;
        let Ok(beta) = solve_uplo_u_cholesky(&gram, &rhs, 0.0) else {
            continue;
        };

        let mut ctrl_effect = vec![0.0_f64; p];
        let mut sw_betas: Vec<Vec<f64>> = vec![Vec::new(); p];
        for (j, &col) in cols.iter().enumerate() {
            let b = beta[j];
            if !b.is_finite() {
                continue;
            }
            match col {
                DesignCol::Intercept => {}
                DesignCol::Linear { ctrl, span, .. } => {
                    ctrl_effect[ctrl] += b.abs() * span;
                }
                DesignCol::Hinge { ctrl, span, .. } => {
                    ctrl_effect[ctrl] += b.abs() * 0.5 * span;
                }
                DesignCol::SwitchOpt { ctrl, .. } => {
                    sw_betas[ctrl].push(b);
                }
            }
        }
        for c in 0..p {
            if !sw_betas[c].is_empty() {
                let mut lo = 0.0_f64;
                let mut hi = 0.0_f64;
                for &b in &sw_betas[c] {
                    lo = lo.min(b);
                    hi = hi.max(b);
                }
                ctrl_effect[c] = hi - lo;
            }
            if active_ctrl[c] {
                amps[c].has_active_observation = true;
            }
            let e = ctrl_effect[c];
            match feat_idx {
                0 => amps[c].delta_gain_db = amps[c].delta_gain_db.max(e * DB_PER_OCTAVE),
                1 => amps[c].delta_log2_thd = amps[c].delta_log2_thd.max(e),
                2 => amps[c].delta_tilt_oct = amps[c].delta_tilt_oct.max(e),
                3 => amps[c].delta_mid_oct = amps[c].delta_mid_oct.max(e),
                4 => amps[c].delta_crest_oct = amps[c].delta_crest_oct.max(e),
                5 => amps[c].delta_env_slope_oct = amps[c].delta_env_slope_oct.max(e),
                6 => amps[c].delta_tail_oct = amps[c].delta_tail_oct.max(e),
                7 => amps[c].delta_lfo_oct = amps[c].delta_lfo_oct.max(e),
                8 => amps[c].delta_alias_oct = amps[c].delta_alias_oct.max(e),
                9 => amps[c].delta_dry_coh = amps[c].delta_dry_coh.max(e),
                _ => {}
            }
        }
    }
}

/// Runs the dual within-stem + adaptive-ridge multivariate classifier across all `0..P` controls
/// and converts effect amplitudes + fail-open active floor into [`ControlEffectMask`]s.
#[must_use]
pub(super) fn classify_controls_dual_multivariate(
    board: &CircuitUnionBoardResult,
    stems: &[AfarsControlStem<'_>],
    meta: &AfarsControlMeta,
    windows: &[WindowInvariants],
) -> Vec<ControlEffectMask> {
    let p = meta.num_controls.min(16);
    let mut amps = vec![ControlEffectAmplitudes::default(); p];
    apply_within_stem_partial_differences(
        stems,
        meta,
        windows,
        board.board_model.sample_rate_hz,
        &mut amps,
    );
    apply_adaptive_ridge_multivariate(meta, windows, &mut amps);

    let mut masks = Vec::with_capacity(p);
    for a in &amps {
        let pre_nonlinear = a.delta_thd_ratio > 0.04
            || (board.has_active_nonlinear && (a.delta_log2_thd > 0.45 || a.delta_gain_db > 3.0));
        let pole_translation = a.delta_wasserstein_oct >= WASSERSTEIN_MIN_SHIFT_OCT
            && a.wasserstein_coherence >= WASSERSTEIN_MIN_COHERENCE;
        let spectral_eq_changed = pole_translation
            || a.delta_erb_shape_db > 0.35
            || a.delta_tilt_oct > 0.18
            || a.delta_mid_oct > 0.18;
        let mut eff = ControlEffectMask {
            pre_nonlinear,
            post_nonlinear: spectral_eq_changed || (!pre_nonlinear && a.delta_gain_db > 0.5),
            dynamic: board.has_active_dynamics
                && (a.delta_crest_raw > 0.06
                    || a.delta_crest_oct > 0.09
                    || a.delta_env_slope_oct > 0.18
                    || a.delta_thd_ratio > 0.03),
            temporal: board.has_active_transport
                && (a.delta_delay_samp > 1.5
                    || a.delta_tail_oct > 0.35
                    || a.delta_erb_shape_db > 1.0
                    || a.delta_tilt_oct > 0.30),
            carrier_lfo: board.has_active_pooled_p
                && (a.delta_lfo_hz > 0.15 || a.delta_lfo_depth > 0.08 || a.delta_lfo_oct > 0.45),
            quantizer: a.delta_zoh_raw > 0.04
                || (board.has_active_quantizer
                    && (a.delta_alias_oct > 0.45 || a.delta_thd_ratio > 0.04)),
            parallel_dry: board.needs_parallel_gdi
                && (a.delta_dry_r2 > 0.10 || a.delta_dry_coh > 0.25),
            pole_translation,
            pure_output_gain: false,
        };

        // Fail-open active-knob floor: if a control is under-determined or triggers no specific
        // class despite measurable activity, unlock safe board-active classes rather than starving.
        if a.under_determined || (!eff.any() && a.has_active_observation) {
            eff.pre_nonlinear |= board.has_active_nonlinear;
            eff.post_nonlinear = true;
            eff.dynamic |= board.has_active_dynamics;
            eff.temporal |= board.has_active_transport;
            eff.carrier_lfo |= board.has_active_pooled_p;
            eff.quantizer |= board.has_active_quantizer;
            eff.parallel_dry |= board.needs_parallel_gdi;
        }
        if !eff.any() {
            eff.post_nonlinear = true;
        }
        masks.push(eff);
    }
    masks
}

#[cfg(test)]
mod tests {
    use dnam_vm::Tier;

    use super::*;
    use crate::solver::afars::board::{CircuitUnionBoardConfig, build_simo_circuit_union_board};
    use crate::solver::afars::router::invariants::extract_all_window_invariants;
    use crate::solver::afars::router::route_controls_from_audio_observables;
    use crate::solver::afars::stem::SweepWindowSlice;

    #[test]
    fn test_dual_multivariate_router_handles_scattered_stems_hinge_and_muted_default() {
        let n = 4_096;
        let mut rng = 0x1234_5678_9ABC_DEF0_u64;
        let dry: Vec<f64> = (0..n)
            .map(|_| {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (((rng >> 33) as f64) / ((1_u64 << 31) as f64) - 1.0) * 0.45
            })
            .collect();

        // Scattered 3-control system with zero star-rays:
        // ctrl 0 = Master (0.0 at u=-1 muted, 1.0 at u=+1),
        // ctrl 1 = Drive (nonlinear tanh),
        // ctrl 2 = Symmetric hinge EQ (strongest LPF at |u2| == 1).
        let render = |u0: f64, u1: f64, u2: f64| -> Vec<f64> {
            let gain = (0.5 * (u0 + 1.0)).max(0.0);
            let drive = 1.0 + 7.0 * (0.5 * (u1 + 1.0));
            let alpha = 0.08 + 0.72 * u2.abs();
            let mut lp = 0.0_f64;
            dry.iter()
                .map(|&x| {
                    let s = (drive * x).tanh() / drive.max(1.0);
                    lp = alpha * lp + (1.0 - alpha) * s;
                    gain * lp
                })
                .collect()
        };

        let poses = [
            [-1.0_f64, -1.0, 0.0], // Muted default (-inf dBFS)
            [0.0, 0.0, 0.0],       // Active pivot
            [0.6, 0.8, 0.0],
            [0.6, -0.8, 0.0],
            [0.4, 0.2, -1.0],
            [0.4, 0.2, 1.0],
            [-0.4, 0.6, 0.5],
            [0.8, -0.4, -0.6],
        ];
        let wets: Vec<Vec<f64>> = poses.iter().map(|p| render(p[0], p[1], p[2])).collect();
        let stems: Vec<AfarsControlStem<'_>> = poses
            .iter()
            .zip(&wets)
            .enumerate()
            .map(|(idx, (p, w))| {
                let mut u = [0.0_f32; 16];
                u[0] = p[0] as f32;
                u[1] = p[1] as f32;
                u[2] = p[2] as f32;
                AfarsControlStem {
                    stem_index: idx as u16,
                    is_reference_pivot: idx == 1,
                    is_sweep: false,
                    enabled: true,
                    stem_weight: 1.0,
                    switch_opts: [0; 16],
                    u_norm: u,
                    dry_l: &dry,
                    dry_r: &dry,
                    target_l: w,
                    target_r: w,
                    sweep_windows: &[],
                    freeze_hold_window: None,
                }
            })
            .collect();
        let meta = AfarsControlMeta {
            num_controls: 3,
            ..AfarsControlMeta::default()
        };
        let board = build_simo_circuit_union_board(
            None,
            &stems,
            &meta,
            CircuitUnionBoardConfig {
                is_stereo: false,
                ..CircuitUnionBoardConfig::default()
            },
        )
        .unwrap();
        let windows = extract_all_window_invariants(&board, &stems, false);
        assert!(windows[0].is_muted, "u0 = -1.0 muted pose must be masked");
        assert!(
            !windows[1].is_muted,
            "active pivot pose must remain unmasked"
        );

        let plan = route_controls_from_audio_observables(&board, &stems, &meta, Tier::Lite, false);
        assert!(plan.per_ctrl_effects[0].any());
        assert!(
            !plan.per_ctrl_effects[0].pure_output_gain,
            "deep-mute Master=0% control must NOT lock to Slot31-only PureOutputGain"
        );
        assert!(
            plan.per_ctrl_effects[1].pre_nonlinear,
            "Drive must classify pre_nonlinear across scattered stems without star-rays"
        );
        assert!(
            plan.per_ctrl_effects[2].post_nonlinear,
            "Symmetric hinge EQ must classify post_nonlinear via hinge regression"
        );
    }

    #[test]
    fn test_interior_anchored_vfold_sweep_pure_gain_and_single_axis_detection() {
        let sr = 48_000.0;
        let n = 8_192;
        // Deterministic broadband multisine (matching Schoukens R1 excitation across V-fold legs).
        let freqs = [
            95.0, 145.0, 220.0, 340.0, 520.0, 810.0, 1_240.0, 1_910.0, 2_950.0, 4_540.0, 6_980.0,
            10_700.0,
        ];
        let mut dry = vec![0.0_f64; n];
        for (idx, &f) in freqs.iter().enumerate() {
            let phi = (idx as f64) * 1.37;
            for (i, d) in dry.iter_mut().enumerate() {
                *d += 0.06 * (core::f64::consts::TAU * f * (i as f64) / sr + phi).sin();
            }
        }

        // Reference pivot at u=[0, 0]; trim sweep of ctrl 1 at interior companion pose u0=0.45,
        // plus drive sweep of ctrl 0 at interior companion pose u1=-0.35.
        let pivot_wet: Vec<f64> = dry.iter().map(|&x| (2.0 * x).tanh()).collect();
        let trim_sweep_wet: Vec<f64> = dry
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let u1 = if i < 4_096 { -0.8 } else { 0.8 };
                let g = 1.0 + 0.5 * u1; // 0.6x .. 1.4x (non-muted pure scalar trim)
                g * (3.5 * x).tanh()
            })
            .collect();
        let drive_sweep_wet: Vec<f64> = dry
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let u0 = if i < 4_096 { -0.8 } else { 0.8 };
                let drv = 1.5 + 3.5 * (0.5 * (u0 + 1.0));
                (drv * x).tanh()
            })
            .collect();
        let wins_trim = [
            SweepWindowSlice {
                start_frame: 256,
                end_frame: 3_840,
                switch_opts: [0; 16],
                u_norm: {
                    let mut u = [0.0_f32; 16];
                    u[0] = 0.45;
                    u[1] = -0.8;
                    u
                },
                weight: 1.0,
            },
            SweepWindowSlice {
                start_frame: 4_352,
                end_frame: 7_936,
                switch_opts: [0; 16],
                u_norm: {
                    let mut u = [0.0_f32; 16];
                    u[0] = 0.45;
                    u[1] = 0.8;
                    u
                },
                weight: 1.0,
            },
        ];
        let wins_drive = [
            SweepWindowSlice {
                start_frame: 256,
                end_frame: 3_840,
                switch_opts: [0; 16],
                u_norm: {
                    let mut u = [0.0_f32; 16];
                    u[0] = -0.8;
                    u[1] = -0.35;
                    u
                },
                weight: 1.0,
            },
            SweepWindowSlice {
                start_frame: 4_352,
                end_frame: 7_936,
                switch_opts: [0; 16],
                u_norm: {
                    let mut u = [0.0_f32; 16];
                    u[0] = 0.8;
                    u[1] = -0.35;
                    u
                },
                weight: 1.0,
            },
        ];
        let stems = [
            AfarsControlStem {
                stem_index: 0,
                is_reference_pivot: true,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &pivot_wet,
                target_r: &pivot_wet,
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
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &drive_sweep_wet,
                target_r: &drive_sweep_wet,
                sweep_windows: &wins_drive,
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 2,
                is_reference_pivot: false,
                is_sweep: true,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &trim_sweep_wet,
                target_r: &trim_sweep_wet,
                sweep_windows: &wins_trim,
                freeze_hold_window: None,
            },
        ];
        let meta = AfarsControlMeta {
            num_controls: 2,
            ..AfarsControlMeta::default()
        };
        assert_eq!(detect_single_varying_sweep_axis(&stems[1], &meta), Some(0));
        assert_eq!(detect_single_varying_sweep_axis(&stems[2], &meta), Some(1));
        let board = build_simo_circuit_union_board(
            None,
            &stems,
            &meta,
            CircuitUnionBoardConfig {
                is_stereo: false,
                ..CircuitUnionBoardConfig::default()
            },
        )
        .unwrap();
        let plan = route_controls_from_audio_observables(&board, &stems, &meta, Tier::Lite, false);
        assert!(
            !plan.per_ctrl_effects[0].pure_output_gain && plan.per_ctrl_effects[0].pre_nonlinear,
            "interior-anchored drive sweep must NOT classify as PureOutputGain"
        );
        assert!(
            plan.per_ctrl_effects[1].pure_output_gain,
            "interior-anchored single-axis pure output trim sweep must detect PureOutputGain"
        );
    }
}
