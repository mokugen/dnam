//! Synchronous `MODE_A_SWEEP` trajectory knot decoding (`3 kHz` tick grid) and audio-only stem
//! divergence weighting (`ADR-0030`, `ref[container.proj.stmc-capsule]`).

/// Minimum base stem weight floor (`1.0`).
pub const STEM_DIV_WEIGHT_BASE: f64 = 1.0;
/// Divergence scaling slope (`2.0`) boosting informative off-center stems.
pub const STEM_DIV_WEIGHT_KAPPA: f64 = 2.0;

/// One control trajectory knot parsed from a `.dnam-proj` `STMC` `MODE_A_SWEEP` window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweepKnotSpec {
    /// Control index (`0..16`).
    pub ctrl_idx: usize,
    /// Control kind (`0` = continuous range, `1` = discrete switch).
    pub ctrl_kind: u8,
    /// Discrete switch option index (`ctrl_kind == 1`).
    pub active_opt: u8,
    /// Physical control value (`ctrl_kind == 0`).
    pub u_phys: f32,
    /// Window confidence weight (`<= 0.0` filtered out).
    pub window_weight: f32,
}

/// Decodes ordered `STMC` `MODE_A_SWEEP` window knots onto a uniform `3 kHz` control tick grid
/// (`n_ticks` ticks spanning `n_active_frames` host frames; `ref[container.proj.stmc-capsule]`).
///
/// Continuous controls (`ctrl_kind == 0`) interpolate linearly between uniformly spaced knots
/// `t_j = floor(j * (N_active - 1) / (M_c - 1))`; discrete switches (`ctrl_kind == 1`) step
/// piecewise-constantly at integer midpoint `floor((t_j + t_{j+1}) / 2)`.
#[must_use]
pub fn decode_sweep_knots_to_3khz_ticks(
    knots: &[SweepKnotSpec],
    defaults_phys: &[f32],
    n_active_frames: usize,
    tick_stride_frames: usize,
) -> Vec<Vec<f32>> {
    let n_ctrls = defaults_phys.len();
    let stride = tick_stride_frames.max(1);
    let n_ticks = n_active_frames.div_ceil(stride).max(1);
    let mut grid = vec![defaults_phys.to_vec(); n_ticks];
    if n_ctrls == 0 || n_active_frames == 0 {
        return grid;
    }

    let mut per_ctrl: Vec<Vec<SweepKnotSpec>> = vec![Vec::new(); n_ctrls];
    for &k in knots {
        if k.ctrl_idx < n_ctrls && k.window_weight.is_finite() && k.window_weight > 0.0 {
            per_ctrl[k.ctrl_idx].push(k);
        }
    }

    let last_frame = n_active_frames.saturating_sub(1);
    for (c, c_knots) in per_ctrl.iter().enumerate() {
        let m = c_knots.len();
        if m == 0 {
            continue;
        }
        if m == 1 {
            let val = if c_knots[0].ctrl_kind == 1 {
                f32::from(c_knots[0].active_opt)
            } else {
                c_knots[0].u_phys
            };
            for tick in &mut grid {
                tick[c] = val;
            }
            continue;
        }

        let knot_frames: Vec<usize> = (0..m).map(|j| (j * last_frame) / (m - 1)).collect();
        for (tick_idx, tick) in grid.iter_mut().enumerate() {
            let t = (tick_idx * stride).min(last_frame);
            let mut seg = 0_usize;
            while seg + 1 < m && t > knot_frames[seg + 1] {
                seg += 1;
            }
            if seg + 1 >= m {
                let last = c_knots[m - 1];
                tick[c] = if last.ctrl_kind == 1 {
                    f32::from(last.active_opt)
                } else {
                    last.u_phys
                };
            } else {
                let k0 = c_knots[seg];
                let k1 = c_knots[seg + 1];
                let t0 = knot_frames[seg];
                let t1 = knot_frames[seg + 1];
                if k0.ctrl_kind == 1 || k1.ctrl_kind == 1 {
                    let mid = (t0 + t1) / 2;
                    tick[c] = if t < mid {
                        f32::from(k0.active_opt)
                    } else {
                        f32::from(k1.active_opt)
                    };
                } else if t1 <= t0 {
                    tick[c] = k1.u_phys;
                } else {
                    let alpha = ((t - t0) as f64) / ((t1 - t0) as f64);
                    tick[c] = (f64::from(k0.u_phys) * (1.0 - alpha) + f64::from(k1.u_phys) * alpha)
                        as f32;
                }
            }
        }
    }

    grid
}

/// Computes strictly audio-only (zero control-label heuristic) stem divergence weights from
/// per-stem `ReferencePivot`-residual UATT loss ratios (`w_s = 1 + kappa * sqrt(d_s / mean_d)`).
#[must_use]
pub fn compute_audio_only_stem_uatt_weights(stem_divergences: &[f64]) -> Vec<f64> {
    if stem_divergences.is_empty() {
        return Vec::new();
    }
    let clean: Vec<f64> = stem_divergences
        .iter()
        .map(|&d| if d.is_finite() { d.max(0.0) } else { 0.0 })
        .collect();
    let mean = (clean.iter().sum::<f64>() / (clean.len() as f64)).max(1.0e-12);
    clean
        .into_iter()
        .map(|d| STEM_DIV_WEIGHT_BASE + STEM_DIV_WEIGHT_KAPPA * (d / mean).sqrt().min(4.0))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decode_sweep_knots_linear_and_switch_midpoint_rules() {
        let knots = [
            SweepKnotSpec {
                ctrl_idx: 0,
                ctrl_kind: 0,
                active_opt: 0,
                u_phys: 0.0,
                window_weight: 1.0,
            },
            SweepKnotSpec {
                ctrl_idx: 0,
                ctrl_kind: 0,
                active_opt: 0,
                u_phys: 10.0,
                window_weight: 1.0,
            },
            SweepKnotSpec {
                ctrl_idx: 1,
                ctrl_kind: 1,
                active_opt: 0,
                u_phys: 99.0,
                window_weight: 1.0,
            },
            SweepKnotSpec {
                ctrl_idx: 1,
                ctrl_kind: 1,
                active_opt: 2,
                u_phys: 99.0,
                window_weight: 1.0,
            },
            // Zero-weight knot must be ignored.
            SweepKnotSpec {
                ctrl_idx: 0,
                ctrl_kind: 0,
                active_opt: 0,
                u_phys: 999.0,
                window_weight: 0.0,
            },
        ];
        let grid = decode_sweep_knots_to_3khz_ticks(&knots, &[5.0, 0.0], 160, 16);
        assert_eq!(grid.len(), 10);
        assert!((grid[0][0] - 0.0).abs() < 1.0e-5);
        assert!((grid[9][0] - 10.0 * (144.0 / 159.0)).abs() < 1.0e-4);
        // Switch midpoint = floor((0 + 159) / 2) = 79 -> frames 0..=64 are opt 0, frames >= 80 are opt 2.
        assert_eq!(grid[4][1], 0.0);
        assert_eq!(grid[5][1], 2.0);

        let w = compute_audio_only_stem_uatt_weights(&[0.0, 1.0, 4.0]);
        assert_eq!(w.len(), 3);
        assert!((w[0] - STEM_DIV_WEIGHT_BASE).abs() < 1.0e-12);
        assert!(w[2] > w[1] && w[1] > w[0]);
    }
}
