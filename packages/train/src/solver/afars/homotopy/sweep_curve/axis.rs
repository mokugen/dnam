//! Single-axis `MODE_A_SWEEP` trajectory detection, canonical `AFARS` knot placement, and causal
//! multi-window `UATT` / `Op-T` carry preparation (`ADR-0030`, `REQ-1.6`).

use crate::error::TrainError;
use crate::losses::fft::{Radix2FftPlan, build_hann_window};
use crate::perceptual::loss::{
    UattLossConfig, UattLossEvaluator, UattLossWeights, build_dry_guide_signal,
};
use crate::solver::eval::{
    SonaV5CarryState, SonaV5EvalConfig, eval_v5_model_forward_carrying_state,
};
use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::is_op_t_quad_active;

use super::super::super::stem::{AfarsControlMeta, AfarsControlStem, SweepWindowSlice};
use super::super::AfarsHomotopyConfig;

const WINDOW_CAUSAL_LEAD_FRAMES: usize = 256;

/// Detected single continuous axis swept across `MODE_A_SWEEP` windows.
pub(in super::super) struct SweepAxis1D {
    pub(in super::super) ctrl_idx: usize,
    pub(super) switch_opts: [u8; 16],
    pub(super) base_u_norm: [f32; 16],
    pub(super) u_lo: f64,
    pub(super) anchor_u: f64,
    pub(super) u_hi: f64,
}

/// Detects whether `windows` form a clean single-axis continuous knob sweep on constant switches.
pub(in super::super) fn detect_1d_sweep_axis(
    windows: &[SweepWindowSlice],
    meta: &AfarsControlMeta,
) -> Option<SweepAxis1D> {
    if windows.len() < 2 {
        return None;
    }
    let sw0 = windows[0].switch_opts;
    if windows.iter().any(|w| w.switch_opts != sw0) {
        return None;
    }
    let p = meta.num_controls.min(16);
    let mut varying: Option<(usize, f64, f64)> = None;
    for c in 0..p {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for w in windows {
            let v = f64::from(w.u_norm[c]);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        if hi - lo > 1.0e-3 {
            if meta.is_switch(c) || varying.is_some() {
                return None;
            }
            varying = Some((c, lo, hi));
        }
    }
    let (ctrl_idx, obs_lo, obs_hi) = varying?;
    if obs_hi - obs_lo < 0.05 {
        return None;
    }
    let anchor_u = f64::from(meta.default_u_norm[ctrl_idx]).clamp(-1.0, 1.0);
    let (mut u_lo, mut u_hi) = if let Some(desc) = meta.descriptors.get(ctrl_idx)
        && desc.ctrl_kind == 0
    {
        let sc = f64::from(desc.scale_norm.get());
        let off = f64::from(desc.offset_norm.get());
        let lo = (f64::from(desc.safe_min_base.get()) * sc + off).clamp(-1.0, 1.0);
        let hi = (f64::from(desc.safe_max_base.get()) * sc + off).clamp(-1.0, 1.0);
        if hi > lo + 0.05 {
            (lo, hi)
        } else {
            (obs_lo.min(anchor_u), obs_hi.max(anchor_u))
        }
    } else {
        (obs_lo.min(anchor_u), obs_hi.max(anchor_u))
    };
    u_lo = u_lo.min(obs_lo).min(anchor_u).clamp(-1.0, 1.0);
    u_hi = u_hi.max(obs_hi).max(anchor_u).clamp(-1.0, 1.0);

    Some(SweepAxis1D {
        ctrl_idx,
        switch_opts: sw0,
        base_u_norm: windows[0].u_norm,
        u_lo,
        anchor_u,
        u_hi,
    })
}

/// Builds up to `5` canonical ascending `AFARS` knots spanning `[u_lo, u_hi]` and containing `anchor_u`.
pub(super) fn build_canonical_knots(u_lo: f64, anchor_u: f64, u_hi: f64) -> (Vec<f64>, usize) {
    let mut knots = Vec::with_capacity(5);
    if u_lo < anchor_u - 0.05 {
        knots.push(u_lo);
        if anchor_u - u_lo > 0.35 {
            knots.push(0.5 * (u_lo + anchor_u));
        }
    }
    let anchor_idx = knots.len();
    knots.push(anchor_u);
    if u_hi > anchor_u + 0.05 {
        if u_hi - anchor_u > 0.35 {
            knots.push(0.5 * (anchor_u + u_hi));
        }
        knots.push(u_hi);
    }
    (knots, anchor_idx)
}

/// Prepared causal sweep window with pre-built `UattLossEvaluator` and knot interpolation weights.
pub(super) struct PreparedSweepWindow<'a> {
    pub(super) opt_start: usize,
    pub(super) end: usize,
    pub(super) dry_l: &'a [f64],
    pub(super) dry_r: &'a [f64],
    pub(super) u_val: f64,
    pub(super) du: f64,
    pub(super) seg_lo: usize,
    pub(super) seg_hi: usize,
    pub(super) seg_alpha: f64,
    pub(super) norm_weight: f64,
    /// Fraction of `16` log-spaced frequency bands (`80 Hz..16 kHz`) excited within `-35 dB` of
    /// peak dry power (`~1.0` broadband multisine, `~0.125` 2-tone narrowband segment).
    pub(super) bw_score: f64,
    pub(super) carry_in: Option<SonaV5CarryState>,
    pub(super) uatt_eval: UattLossEvaluator,
}

/// Computes dry spectral bandwidth coverage in `[0.0, 1.0]` across `16` log-spaced bands
/// (`80 Hz..16 kHz`) from the active tail of one sweep window (`0` regime/index heuristics).
pub(super) fn compute_dry_window_bandwidth_score(
    dry_l: &[f64],
    dry_r: &[f64],
    warmup: usize,
    sample_rate_hz: f64,
) -> f64 {
    let n = dry_l.len().min(dry_r.len());
    let start = warmup.min(n);
    let act = n.saturating_sub(start);
    if act < 256 {
        return 0.5;
    }
    let n_fft = act.min(1_024).next_power_of_two().min(1_024);
    let n_fft = if n_fft > act { n_fft / 2 } else { n_fft };
    if n_fft < 256 {
        return 0.5;
    }
    let Ok(plan) = Radix2FftPlan::new(n_fft) else {
        return 0.5;
    };
    let (win, _) = build_hann_window(n_fft);
    let off = start + (act - n_fft) / 2;
    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    for i in 0..n_fft {
        re[i] = 0.5 * (dry_l[off + i] + dry_r[off + i]) * win[i];
    }
    plan.fft_in_place(&mut re, &mut im);

    let sr = sample_rate_hz.max(8_000.0);
    let f_min = 80.0_f64;
    let f_max = (16_000.0_f64).min(0.45 * sr);
    let log_span = (f_max / f_min).ln().max(1.0);
    let mut bands = [0.0_f64; 16];
    for k in 1..(n_fft / 2) {
        let f = (k as f64) * sr / (n_fft as f64);
        if f < f_min || f > f_max {
            continue;
        }
        let b = ((((f / f_min).ln() / log_span) * 16.0).floor() as usize).min(15);
        bands[b] += re[k] * re[k] + im[k] * im[k];
    }
    let peak = bands.iter().copied().fold(0.0_f64, f64::max);
    if peak <= 1.0e-18 {
        return 0.0;
    }
    // `-35 dB` power threshold = `10^(-3.5) ~= 3.162e-4`.
    let floor = peak * 3.162_277_66e-4;
    let active_bands = bands.iter().filter(|&&p| p >= floor).count();
    (active_bands as f64) / 16.0
}

fn locate_knot_segment(knots: &[f64], u: f64) -> (usize, usize, f64) {
    let last = knots.len().saturating_sub(1);
    if last == 0 {
        return (0, 0, 0.0);
    }
    let uc = u.clamp(knots[0], knots[last]);
    let mut lo = 0_usize;
    while lo + 1 < last && uc >= knots[lo + 1] {
        lo += 1;
    }
    let hi = lo + 1;
    let h = (knots[hi] - knots[lo]).max(1.0e-9);
    let alpha = ((uc - knots[lo]) / h).clamp(0.0, 1.0);
    (lo, hi, alpha)
}

/// Prepares active sweep windows with causal pre-roll, normalized weights, `UattLossEvaluator`s,
/// and optional warm-state `Op-T` carry snapshots.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_sweep_windows<'a>(
    board_model: &SonaV5ModelF64,
    stem: &AfarsControlStem<'a>,
    windows: &[SweepWindowSlice],
    axis: &SweepAxis1D,
    knots: &[f64],
    base_eval_cfg: &SonaV5EvalConfig,
    uatt_weights: &UattLossWeights,
    cfg: &AfarsHomotopyConfig,
) -> Result<Vec<PreparedSweepWindow<'a>>, TrainError> {
    let n_total = stem.aligned_len();
    let mut prep_windows: Vec<PreparedSweepWindow<'a>> = Vec::with_capacity(windows.len());
    let mut raw_w_sum = 0.0_f64;
    for win in windows {
        let start = win.start_frame.min(n_total);
        let end = win.end_frame.min(n_total);
        if end.saturating_sub(start) < 256 {
            continue;
        }
        let lead = start.min(WINDOW_CAUSAL_LEAD_FRAMES);
        let opt_start = start - lead;
        let opt_len = end - opt_start;
        let win_len = end - start;
        let settled_skip = ((win_len as f64) * 0.25).round() as usize;
        let warmup = (lead + settled_skip).min(opt_len.saturating_sub(256));
        let dry_l = &stem.dry_l[opt_start..end];
        let dry_r = &stem.dry_r[opt_start..end];
        let tgt_l = &stem.target_l[opt_start..end];
        let tgt_r = &stem.target_r[opt_start..end];
        let dry_guide = build_dry_guide_signal(dry_l, dry_r, !cfg.is_stereo);
        let uatt_eval = UattLossEvaluator::new(
            &dry_guide,
            tgt_l,
            tgt_r,
            UattLossConfig {
                sample_rate_hz: cfg.sample_rate_hz,
                warmup,
                is_stereo: cfg.is_stereo,
                weights: *uatt_weights,
                ..UattLossConfig::default()
            },
        )?;
        let u_val = f64::from(win.u_norm[axis.ctrl_idx]);
        let du = u_val - axis.anchor_u;
        let (seg_lo, seg_hi, seg_alpha) = locate_knot_segment(knots, u_val);
        let w_raw = win.weight.max(1.0e-3);
        let bw_score = compute_dry_window_bandwidth_score(dry_l, dry_r, warmup, cfg.sample_rate_hz);
        raw_w_sum += w_raw;
        prep_windows.push(PreparedSweepWindow {
            opt_start,
            end,
            dry_l,
            dry_r,
            u_val,
            du,
            seg_lo,
            seg_hi,
            seg_alpha,
            norm_weight: w_raw,
            bw_score,
            carry_in: None,
            uatt_eval,
        });
    }
    if prep_windows.is_empty() {
        return Ok(prep_windows);
    }
    for pw in &mut prep_windows {
        pw.norm_weight /= raw_w_sum.max(1.0e-9);
    }

    // Populate warm-state causal delay carry once when `Op-T` transport is active on the board.
    if board_model.transport_quads.iter().any(is_op_t_quad_active) {
        let mut cursor = 0_usize;
        let mut carry: Option<SonaV5CarryState> = None;
        for pw in &mut prep_windows {
            if pw.opt_start > cursor {
                let (_, next_c) = eval_v5_model_forward_carrying_state(
                    board_model,
                    &stem.dry_l[cursor..pw.opt_start],
                    &stem.dry_r[cursor..pw.opt_start],
                    base_eval_cfg,
                    carry.as_ref(),
                )?;
                carry = Some(next_c);
                cursor = pw.opt_start;
            }
            pw.carry_in = carry.clone();
            if pw.end > cursor {
                let (_, next_c) = eval_v5_model_forward_carrying_state(
                    board_model,
                    &stem.dry_l[cursor..pw.end],
                    &stem.dry_r[cursor..pw.end],
                    base_eval_cfg,
                    carry.as_ref(),
                )?;
                carry = Some(next_c);
                cursor = pw.end;
            }
        }
    }
    Ok(prep_windows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_canonical_knot_grid_and_segment_locator() {
        let (knots, anchor_idx) = build_canonical_knots(-1.0, 0.0, 1.0);
        assert_eq!(knots, vec![-1.0, -0.5, 0.0, 0.5, 1.0]);
        assert_eq!(anchor_idx, 2);

        let (lo, hi, alpha) = locate_knot_segment(&knots, 0.25);
        assert_eq!((lo, hi), (2, 3));
        assert!((alpha - 0.5).abs() < 1.0e-9);

        let (u_knots, u_anc) = build_canonical_knots(0.0, 0.0, 1.0);
        assert_eq!(u_knots, vec![0.0, 0.5, 1.0]);
        assert_eq!(u_anc, 0);
    }
}
