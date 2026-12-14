#![forbid(unsafe_code)]
//! `MODE_A_SWEEP` uniform-knot schedule decoding and synchronous `M_max` Pass-4 sampling
//! (`solver::stage_c_knobs::sweep_windows`).
//!
//! Canonical References:
//! - `docs/specs/training/webgpu_and_varpro_solver.md` (`ref[train.pipeline.dispatch-solve]`)
//! - `docs/specs/containers/project_container_format.md` (`ref[container.proj.stmc-capsule]`)

use crate::proj::directory::StmcTrajectoryWindow;

/// Decoded uniform-knot continuous control schedule for an enabled `MODE_A_SWEEP` stem
/// (`ref[train.pipeline.dispatch-solve]`, `ref[container.proj.stmc-capsule]`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ModeASweepSchedule {
    /// Maximum positive-weight record count `M_max = max_c M_c >= 1` across controls.
    pub(crate) m_max: usize,
    /// Ordered positive-weight physical/option knots per schema control (`len == P`).
    pub(crate) per_ctrl_knots: Vec<Vec<f32>>,
    /// True iff positive-weight records on control `p` represent discrete switch indices.
    pub(crate) per_ctrl_is_switch: Vec<bool>,
}

/// Decodes positive-weight `STMC` trajectory records per control `c in 0..P`, holding controls
/// with `<= 1` positive-weight records static at `base_meta_ctrls[c]`.
#[must_use]
pub(crate) fn build_mode_a_sweep_schedule(
    windows: &[StmcTrajectoryWindow],
    base_meta_ctrls: &[f32],
) -> ModeASweepSchedule {
    let p_count = base_meta_ctrls.len();
    let mut per_ctrl_knots: Vec<Vec<f32>> = vec![Vec::new(); p_count];
    let mut per_ctrl_is_switch = vec![false; p_count];

    for w in windows {
        let p = usize::from(w.control_id);
        if p >= p_count || !w.window_weight.is_finite() || w.window_weight <= 0.0 {
            continue;
        }
        if w.ctrl_kind == 1 {
            per_ctrl_is_switch[p] = true;
            per_ctrl_knots[p].push(f32::from(w.active_opt));
        } else if w.ctrl_kind == 0 && w.u_phys.is_finite() {
            per_ctrl_knots[p].push(w.u_phys);
        }
    }

    for (p, knots) in per_ctrl_knots.iter_mut().enumerate() {
        if knots.is_empty() {
            let v = base_meta_ctrls[p];
            knots.push(if v.is_finite() { v } else { 0.0 });
        }
    }
    let m_max = per_ctrl_knots
        .iter()
        .map(Vec::len)
        .max()
        .unwrap_or(1)
        .max(1);
    ModeASweepSchedule {
        m_max,
        per_ctrl_knots,
        per_ctrl_is_switch,
    }
}

/// Evaluates `u(frame_idx)` across exact integer knot positions
/// `t_j = floor(j * (n_active - 1) / (M_c - 1))`, interpolating continuous `ctrl_kind == 0`
/// controls linearly over `[t_j, t_{j+1}]` and flipping discrete `ctrl_kind == 1` switches
/// piecewise-constantly at integer `midpoint = floor((t_j + t_{j+1}) / 2)` (`t < midpoint => j`,
/// `t >= midpoint => j + 1`) (`ref[container.proj.stmc-capsule]`).
#[must_use]
pub(crate) fn eval_sweep_schedule_at_frame(
    sched: &ModeASweepSchedule,
    frame_idx: usize,
    n_active: usize,
) -> Vec<f32> {
    let last = n_active.saturating_sub(1);
    let t = frame_idx.min(last);
    sched
        .per_ctrl_knots
        .iter()
        .enumerate()
        .map(|(p, knots)| {
            let m = knots.len();
            if m == 0 {
                0.0
            } else if m == 1 || last == 0 {
                knots[0]
            } else {
                let knot_t = |j: usize| -> usize { (j * last) / (m - 1) };
                let mut j = 0_usize;
                while j + 1 < m - 1 && t >= knot_t(j + 1) {
                    j += 1;
                }
                let t_j = knot_t(j);
                let t_next = knot_t(j + 1);
                if sched.per_ctrl_is_switch[p] {
                    let midpoint = (t_j + t_next) / 2;
                    if t < midpoint { knots[j] } else { knots[j + 1] }
                } else if t_next <= t_j {
                    knots[j + 1]
                } else {
                    let alpha = ((t - t_j) as f64 / (t_next - t_j) as f64).clamp(0.0, 1.0);
                    (f64::from(knots[j]) + alpha * (f64::from(knots[j + 1]) - f64::from(knots[j])))
                        as f32
                }
            }
        })
        .collect()
}

/// Decodes `STMC` trajectory windows into `3 kHz` (`tick_stride` samples/tick) physical control
/// vectors across `0..n_active` audio frames.
#[must_use]
pub(crate) fn decode_sweep_windows_to_3khz_ticks(
    windows: &[StmcTrajectoryWindow],
    base_meta_ctrls: &[f32],
    n_active: usize,
    tick_stride: usize,
) -> Vec<Vec<f64>> {
    let sched = build_mode_a_sweep_schedule(windows, base_meta_ctrls);
    let stride = tick_stride.max(4);
    let n_ticks = n_active.div_ceil(stride).max(1);
    (0..n_ticks)
        .map(|tk| {
            let frame = (tk * stride).min(n_active.saturating_sub(1));
            eval_sweep_schedule_at_frame(&sched, frame, n_active)
                .into_iter()
                .map(f64::from)
                .collect()
        })
        .collect()
}

/// Samples canonical `M_max` synchronous Pass-4 rows (`window_idx = 0..M_max`) at
/// `t_k = 0` when `M_max == 1` else `floor(window_idx * (N_active - 1) / (M_max - 1))`.
#[must_use]
pub(super) fn sample_synchronous_m_max_controls(
    sched: &ModeASweepSchedule,
    n_active: usize,
) -> Vec<(usize, Vec<f32>)> {
    let m_max = sched.m_max.max(1);
    let mut rows = Vec::with_capacity(m_max);
    for window_idx in 0..m_max {
        let t_k = if m_max == 1 || n_active <= 1 {
            0
        } else {
            (window_idx * (n_active - 1)) / (m_max - 1)
        };
        rows.push((
            window_idx,
            eval_sweep_schedule_at_frame(sched, t_k, n_active),
        ));
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_win(control_id: u16, u_phys: f32) -> StmcTrajectoryWindow {
        StmcTrajectoryWindow {
            control_id,
            ctrl_kind: 0,
            active_opt: 0,
            u_phys,
            window_weight: 1.0,
            emr_velocity: 0.1,
        }
    }

    #[test]
    fn test_mode_a_schedule_linear_interpolation_and_switch_midpoints() {
        let windows = vec![
            mk_win(0, -1.0),
            mk_win(0, 1.0),
            StmcTrajectoryWindow {
                control_id: 1,
                ctrl_kind: 1,
                active_opt: 0,
                u_phys: 0.0,
                window_weight: 1.0,
                emr_velocity: 0.0,
            },
            StmcTrajectoryWindow {
                control_id: 1,
                ctrl_kind: 1,
                active_opt: 2,
                u_phys: 0.0,
                window_weight: 1.0,
                emr_velocity: 0.0,
            },
            // Ignored invalid records (zero weight, out-of-range id, NaN)
            StmcTrajectoryWindow {
                control_id: 0,
                ctrl_kind: 0,
                active_opt: 0,
                u_phys: 9.0,
                window_weight: 0.0,
                emr_velocity: 0.0,
            },
            mk_win(99, 1.0),
            mk_win(0, f32::NAN),
        ];
        let sched = build_mode_a_sweep_schedule(&windows, &[0.0, 0.0, 0.5]);
        assert_eq!(sched.m_max, 2);
        assert_eq!(sched.per_ctrl_is_switch, vec![false, true, false]);

        let u_start = eval_sweep_schedule_at_frame(&sched, 0, 101);
        assert!((u_start[0] - (-1.0)).abs() < 1e-6);
        assert_eq!(u_start[1], 0.0);
        assert!((u_start[2] - 0.5).abs() < 1e-6);

        let u_mid = eval_sweep_schedule_at_frame(&sched, 50, 101);
        assert!(u_mid[0].abs() < 1e-5);
        assert_eq!(u_mid[1], 2.0);

        let rows = sample_synchronous_m_max_controls(&sched, 101);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].0, 0);
        assert_eq!(rows[1].0, 1);
        assert!((rows[1].1[0] - 1.0).abs() < 1e-6);

        // Edge cases: single-frame schedule & static fallback on non-finite base
        let static_sched = build_mode_a_sweep_schedule(&[], &[f32::NAN]);
        assert_eq!(static_sched.m_max, 1);
        let static_rows = sample_synchronous_m_max_controls(&static_sched, 1);
        assert_eq!(static_rows, vec![(0, vec![0.0])]);
    }
}
