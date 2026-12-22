//! Single-axis `MODE_A_SWEEP` trajectory detection, canonical `AFARS` knot placement, and causal
//! multi-window `UATT` / `Op-T` carry preparation (`ADR-0030`, `REQ-1.6`).

use dnam_vm::bin::AfarsTargetKind;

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
const MUTED_WINDOW_RMS_THRESHOLD: f64 = 1.0e-4;
const SILENT_DRY_WINDOW_RMS_THRESHOLD: f64 = 5.0e-4;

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
    anchor_override: Option<f32>,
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
    let anchor_u =
        f64::from(anchor_override.unwrap_or(meta.default_u_norm[ctrl_idx])).clamp(-1.0, 1.0);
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
/// When `anchor_u` sits near an endpoint on a full `[-1, +1]` span (`u_hi - u_lo > 1.2`), subdivides
/// into quarter intervals so all `5` canonical knots (`[-1, -0.5, 0, +0.5, +1]`) are represented.
pub(super) fn build_canonical_knots(u_lo: f64, anchor_u: f64, u_hi: f64) -> (Vec<f64>, usize) {
    let mut knots = Vec::with_capacity(5);
    let span = u_hi - u_lo;
    let has_left = u_lo < anchor_u - 0.05;
    let has_right = u_hi > anchor_u + 0.05;
    if has_left {
        knots.push(u_lo);
        let d_left = anchor_u - u_lo;
        if !has_right && span > 1.2 {
            knots.push(u_lo + 0.25 * d_left);
            knots.push(u_lo + 0.50 * d_left);
            knots.push(u_lo + 0.75 * d_left);
        } else if d_left > 0.35 {
            knots.push(0.5 * (u_lo + anchor_u));
        }
    }
    let anchor_idx = knots.len();
    knots.push(anchor_u);
    if has_right {
        let d_right = u_hi - anchor_u;
        if !has_left && span > 1.2 {
            knots.push(anchor_u + 0.25 * d_right);
            knots.push(anchor_u + 0.50 * d_right);
            knots.push(anchor_u + 0.75 * d_right);
        } else if d_right > 0.35 {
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
    pub(super) win_lead: usize,
    pub(super) warmup: usize,
    pub(super) is_muted: bool,
    pub(super) is_stereo: bool,
    pub(super) mute_ref_energy: f64,
    pub(super) dry_l: &'a [f64],
    pub(super) dry_r: &'a [f64],
    pub(super) tgt_l: &'a [f64],
    pub(super) tgt_r: &'a [f64],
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

impl PreparedSweepWindow<'_> {
    /// Evaluates window loss and optional time-domain adjoint, using smooth normalized output
    /// energy `0.5 * ||y||^2 / (N * ref_energy)` on true muted (`< -80 dBFS`) sweep windows so
    /// zero-target STFT normalization cannot destabilize `Master = 0%` sweep knots.
    pub(super) fn eval_window_loss_and_adjoint(
        &mut self,
        out_l: &[f64],
        out_r: &[f64],
        uatt_weights: &UattLossWeights,
        adj_l: Option<&mut [f64]>,
        adj_r: Option<&mut [f64]>,
    ) -> Result<f64, TrainError> {
        if !self.is_muted {
            let bd = self
                .uatt_eval
                .eval_and_adjoint(out_l, out_r, uatt_weights, adj_l, adj_r)?;
            return Ok(bd.total);
        }
        let n = out_l.len().min(out_r.len());
        let w = self.warmup.min(n);
        let act = n.saturating_sub(w).max(1) as f64;
        let denom = act * self.mute_ref_energy.max(1.0e-6) * if self.is_stereo { 2.0 } else { 1.0 };
        let inv_denom = 1.0 / denom;
        let mut energy = 0.0_f64;
        if let Some(gl) = adj_l {
            let gl_len = gl.len();
            let w_l = w.min(gl_len);
            let n_l = n.min(gl_len);
            gl[..w_l].fill(0.0);
            for i in w_l..n_l {
                let y = out_l[i];
                energy += y * y;
                gl[i] = y * inv_denom;
            }
        } else {
            for &y in &out_l[w..n] {
                energy += y * y;
            }
        }
        if let Some(gr) = adj_r {
            let gr_len = gr.len();
            let w_r = w.min(gr_len);
            let n_r = n.min(gr_len);
            gr[..w_r].fill(0.0);
            if self.is_stereo {
                for i in w_r..n_r {
                    let y = out_r[i];
                    energy += y * y;
                    gr[i] = y * inv_denom;
                }
            } else {
                gr[w_r..].fill(0.0);
            }
        } else if self.is_stereo {
            for &y in &out_r[w..n] {
                energy += y * y;
            }
        }
        Ok(0.5 * energy * inv_denom)
    }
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
        let act_n = tgt_l.len().saturating_sub(warmup).max(1) as f64;
        let dry_sq: f64 = dry_l[warmup..]
            .iter()
            .zip(&dry_r[warmup..])
            .map(|(&l, &r)| {
                if cfg.is_stereo {
                    0.5 * (l * l + r * r)
                } else {
                    l * l
                }
            })
            .sum::<f64>()
            / act_n;
        if dry_sq.sqrt() < SILENT_DRY_WINDOW_RMS_THRESHOLD {
            continue;
        }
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
        let tgt_sq: f64 = tgt_l[warmup..]
            .iter()
            .zip(&tgt_r[warmup..])
            .map(|(&l, &r)| {
                if cfg.is_stereo {
                    0.5 * (l * l + r * r)
                } else {
                    l * l
                }
            })
            .sum::<f64>()
            / act_n;
        let is_muted = tgt_sq.sqrt() < MUTED_WINDOW_RMS_THRESHOLD;
        raw_w_sum += w_raw;
        prep_windows.push(PreparedSweepWindow {
            opt_start,
            end,
            win_lead: lead,
            warmup,
            is_muted,
            is_stereo: cfg.is_stereo,
            mute_ref_energy: dry_sq.max(1.0e-4),
            dry_l,
            dry_r,
            tgt_l,
            tgt_r,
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

/// Estimates closed-form per-window `Slot31` linear amplitude gain ratios `r = dot(y0, yt) / dot(y0, y0)`
/// over each window's settled tail (`[win_lead + 0.35 * win_len .. opt_len]`, exact same slice
/// whose energy centroid defines `pw.u_val`) and seeds Pass A's global linear tangent.
#[allow(clippy::too_many_arguments)]
pub(super) fn estimate_closed_form_slot31_windows(
    board_model: &SonaV5ModelF64,
    prep_windows: &[PreparedSweepWindow<'_>],
    base_eval_cfg: &SonaV5EvalConfig,
    target_kinds: &[AfarsTargetKind],
    bounds: &[(f64, f64)],
    is_stereo: bool,
    lin_x: &mut [f64],
) -> Vec<(f64, [f64; 2])> {
    let mut wins = Vec::with_capacity(prep_windows.len());
    let mut sum_du2 = 0.0_f64;
    let mut sum_du_oct = [0.0_f64; 2];
    for pw in prep_windows {
        if pw.is_muted {
            continue;
        }
        if let Ok((fwd0, _)) = eval_v5_model_forward_carrying_state(
            board_model,
            pw.dry_l,
            pw.dry_r,
            base_eval_cfg,
            pw.carry_in.as_ref(),
        ) {
            let n_out = fwd0.out_l.len().min(pw.tgt_l.len());
            let lead = pw.win_lead.min(n_out);
            let win_len = n_out.saturating_sub(lead);
            // Match `board_prep.rs` `tail_off = (win_len * 7) / 20` so `r(pw.u_val)` is
            // co-located bit-for-bit with the window's energy centroid `pw.u_val` on both
            // forward and return V-fold legs (canceling opposite-slope centroid drift).
            let tail_off = (win_len * 7) / 20;
            let i_lo = (lead + tail_off).min(n_out);
            let i_hi = n_out;
            let mut r_lr = [1.0_f64; 2];
            for ch in 0..2 {
                let (y0, yt) = if ch == 0 || !is_stereo {
                    (&fwd0.out_l[i_lo..i_hi], &pw.tgt_l[i_lo..i_hi])
                } else {
                    (&fwd0.out_r[i_lo..i_hi], &pw.tgt_r[i_lo..i_hi])
                };
                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                for (&a, &b) in y0.iter().zip(yt) {
                    num += a * b;
                    den += a * a;
                }
                if den > 1.0e-12 && num > 1.0e-12 {
                    r_lr[ch] = (num / den).clamp(0.0625, 16.0);
                }
            }
            wins.push((pw.u_val, r_lr));
            sum_du2 += pw.norm_weight * pw.du * pw.du;
            sum_du_oct[0] += pw.norm_weight * pw.du * r_lr[0].log2().clamp(-3.0, 3.0);
            sum_du_oct[1] += pw.norm_weight * pw.du * r_lr[1].log2().clamp(-3.0, 3.0);
        }
    }
    if sum_du2 > 1.0e-8 {
        for (i, &kind) in target_kinds.iter().enumerate() {
            if let AfarsTargetKind::Slot31 { ch } = kind {
                let c = usize::from(ch).min(1);
                lin_x[i] = (sum_du_oct[c] / sum_du2).clamp(bounds[i].0, bounds[i].1);
            }
        }
    }
    wins
}

/// Normalized linear-fit RMSE of `(u_i, y_i)` used to choose data-driven linear-amplitude vs.
/// log2-octave interpolation/extrapolation for pure `Slot31` gain tapers (`REQ-1.6`).
pub(super) fn normalized_linear_fit_rmse(pts: &[(f64, f64)]) -> f64 {
    let n = pts.len() as f64;
    if pts.len() < 3 {
        return 0.0;
    }
    let mu = pts.iter().map(|&(u, _)| u).sum::<f64>() / n;
    let my = pts.iter().map(|&(_, y)| y).sum::<f64>() / n;
    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;
    let (mut y_lo, mut y_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(u, y) in pts {
        sxx += (u - mu) * (u - mu);
        sxy += (u - mu) * (y - my);
        y_lo = y_lo.min(y);
        y_hi = y_hi.max(y);
    }
    let span = (y_hi - y_lo).max(1.0e-6);
    if sxx <= 1.0e-12 {
        return 0.0;
    }
    let slope = sxy / sxx;
    let mse = pts
        .iter()
        .map(|&(u, y)| {
            let e = y - (my + slope * (u - mu));
            e * e
        })
        .sum::<f64>()
        / n;
    mse.sqrt() / span
}

/// Merges near-identical symmetric V-fold forward and return window pairs (within `0.04`) by
/// averaging their linear amplitude ratios `[r_l, r_r]`, canceling first-order `-du/dt * tau` slew
/// bias while preserving distinct outer-edge abscissae for exact collinear extrapolation.
fn merge_symmetric_vfold_slot31_windows(wins: &mut Vec<(f64, [f64; 2])>) {
    if wins.len() < 2 {
        return;
    }
    wins.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, [f64; 2], usize)> = Vec::with_capacity(wins.len());
    for &(u, r) in wins.iter() {
        if let Some(last) = merged.last_mut()
            && (u - last.0).abs() <= 0.04
        {
            let cnt = last.2 as f64;
            last.0 = (last.0 * cnt + u) / (cnt + 1.0);
            last.1[0] = (last.1[0] * cnt + r[0]) / (cnt + 1.0);
            last.1[1] = (last.1[1] * cnt + r[1]) / (cnt + 1.0);
            last.2 += 1;
        } else {
            merged.push((u, r, 1));
        }
    }
    wins.clear();
    wins.extend(merged.into_iter().map(|(u, r, _)| (u, r)));
}

/// Computes Pass B's initial (and exact closed-form) `Slot31` free-knot octave gains from
/// per-window linear amplitude ratios `(u_val, [r_l, r_r])`, selecting linear-amplitude vs.
/// log2-octave taper interpolation strictly from observed-window collinearity (`REQ-1.6`).
/// When `anchor_u_pin` is `Some(anchor_u)` and `wins` brackets `anchor_u`, normalizes `r(u)` by
/// interpolated `r(anchor_u)` so the anchor-pinned curve stays `C^0`/`C^1` continuous at
/// `anchor_u` (`r_rel(anchor_u) === 1.0`) regardless of window-centroid or companion offset.
#[allow(clippy::too_many_arguments)]
pub(super) fn seed_slot31_knots_from_windows(
    wins: &mut Vec<(f64, [f64; 2])>,
    knots: &[f64],
    free_knot_idxs: &[usize],
    anchor_u_pin: Option<f64>,
    target_kinds: &[AfarsTargetKind],
    bounds: &[(f64, f64)],
    per_knot_dim: usize,
    sp_x: &mut [f64],
    sp_anchor: &mut [f64],
) {
    merge_symmetric_vfold_slot31_windows(wins);
    if wins.len() < 2 {
        return;
    }
    let mut use_linear_r = [true; 2];
    for c in 0..2 {
        if wins.len() >= 3 {
            let pts_r: Vec<(f64, f64)> = wins.iter().map(|&(u, r)| (u, r[c])).collect();
            let pts_o: Vec<(f64, f64)> = wins
                .iter()
                .map(|&(u, r)| (u, r[c].max(0.0625).log2()))
                .collect();
            use_linear_r[c] =
                normalized_linear_fit_rmse(&pts_r) <= normalized_linear_fit_rmse(&pts_o);
        }
    }
    if let Some(anc_u) = anchor_u_pin
        && wins[0].0 <= anc_u + 1.0e-3
        && wins[wins.len() - 1].0 >= anc_u - 1.0e-3
    {
        for c in 0..2 {
            let mut r_anc = 1.0_f64;
            for w in wins.windows(2) {
                if anc_u >= w[0].0 - 1.0e-3 && anc_u <= w[1].0 + 1.0e-3 {
                    let t = ((anc_u - w[0].0) / (w[1].0 - w[0].0).max(1.0e-6)).clamp(0.0, 1.0);
                    r_anc = if use_linear_r[c] {
                        w[0].1[c] + t * (w[1].1[c] - w[0].1[c])
                    } else {
                        let o0 = w[0].1[c].max(0.0625).log2();
                        let o1 = w[1].1[c].max(0.0625).log2();
                        (o0 + t * (o1 - o0)).exp2()
                    };
                    break;
                }
            }
            if (0.5..=2.0).contains(&r_anc) {
                let inv = 1.0 / r_anc;
                for (_, r) in wins.iter_mut() {
                    r[c] = (r[c] * inv).clamp(0.0625, 16.0);
                }
            }
        }
    }
    for (fi, &ki) in free_knot_idxs.iter().enumerate() {
        let uk = knots[ki];
        let base = fi * per_knot_dim;
        for (i, &kind) in target_kinds.iter().enumerate() {
            if let AfarsTargetKind::Slot31 { ch } = kind {
                let c = usize::from(ch).min(1);
                let map_y = |r: f64| -> f64 {
                    if use_linear_r[c] {
                        r
                    } else {
                        r.max(0.0625).log2()
                    }
                };
                let y_est = if uk <= wins[0].0 {
                    let (u0, r0) = (wins[0].0, map_y(wins[0].1[c]));
                    let (u1, r1) = (wins[1].0, map_y(wins[1].1[c]));
                    r0 + ((r1 - r0) / (u1 - u0).max(1.0e-3)) * (uk - u0)
                } else if let Some(&(ul, rl)) = wins.last()
                    && uk >= ul
                {
                    let (up, rp) = (wins[wins.len() - 2].0, map_y(wins[wins.len() - 2].1[c]));
                    let yl = map_y(rl[c]);
                    yl + ((yl - rp) / (ul - up).max(1.0e-3)) * (uk - ul)
                } else {
                    let mut val = map_y(1.0);
                    for w in wins.windows(2) {
                        if uk >= w[0].0 && uk <= w[1].0 {
                            let t = ((uk - w[0].0) / (w[1].0 - w[0].0).max(1.0e-6)).clamp(0.0, 1.0);
                            let y0 = map_y(w[0].1[c]);
                            let y1 = map_y(w[1].1[c]);
                            val = y0 + t * (y1 - y0);
                            break;
                        }
                    }
                    val
                };
                let oct = if use_linear_r[c] {
                    y_est.clamp(0.0625, 16.0).log2()
                } else {
                    y_est
                };
                let clamped = oct.clamp(bounds[i].0, bounds[i].1);
                sp_x[base + i] = clamped;
                sp_anchor[base + i] = clamped;
            }
        }
    }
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

        // Full `[-1, +1]` span with endpoint default `u_0 = -1.0` still yields all 5 canonical knots.
        let (ep_knots, ep_anc) = build_canonical_knots(-1.0, -1.0, 1.0);
        assert_eq!(ep_knots, vec![-1.0, -0.5, 0.0, 0.5, 1.0]);
        assert_eq!(ep_anc, 0);

        // 9-knot symmetric V-fold forward+return legs with opposite-sign slew lag cancel to 0 bias.
        let vfold_u = [-1.0_f64, -0.5, 0.0, 0.5, 1.0, 0.5, 0.0, -0.5, -1.0];
        let mut vfold_wins: Vec<(f64, [f64; 2])> = vfold_u
            .iter()
            .enumerate()
            .map(|(idx, &u)| {
                let slew = if idx < 4 {
                    -0.08
                } else if idx > 4 {
                    0.08
                } else {
                    0.0
                };
                let r = (1.0 + 0.4 * u + slew).max(0.1);
                (u, [r, r])
            })
            .collect();
        merge_symmetric_vfold_slot31_windows(&mut vfold_wins);
        assert_eq!(vfold_wins.len(), 5);
        assert!((vfold_wins[1].1[0] - (1.0 + 0.4 * -0.5)).abs() < 1.0e-12);
        assert!((vfold_wins[3].1[0] - (1.0 + 0.4 * 0.5)).abs() < 1.0e-12);

        // Linear amplitude taper `(0.85 + 0.15 * u) / 0.85` must extrapolate to `u = +1.0` with
        // `< 1e-6` octave error, while log2 taper `2^(0.4 * u)` must also recover `< 1e-6` error.
        let mut lin_wins: Vec<(f64, [f64; 2])> = [-0.8333_f64, -0.5, -0.1667, 0.1667, 0.5, 0.8333]
            .into_iter()
            .map(|u| {
                let r = (0.85 + 0.15 * u) / 0.85;
                (u, [r, r])
            })
            .collect();
        let kinds = [
            AfarsTargetKind::Slot31 { ch: 0 },
            AfarsTargetKind::Slot31 { ch: 1 },
        ];
        let bounds = [(-3.0, 3.0), (-3.0, 3.0)];
        let free = [0_usize, 1, 3, 4];
        let mut sp_x = vec![0.0_f64; 8];
        let mut sp_anc = vec![0.0_f64; 8];
        seed_slot31_knots_from_windows(
            &mut lin_wins,
            &knots,
            &free,
            Some(0.0),
            &kinds,
            &bounds,
            2,
            &mut sp_x,
            &mut sp_anc,
        );
        let expected_hi = (1.0_f64 / 0.85).log2();
        assert!(
            (sp_x[6] - expected_hi).abs() < 1.0e-5,
            "linear-r taper knot u=+1.0 mismatch: got {} vs {}",
            sp_x[6],
            expected_hi
        );

        let mut log_wins: Vec<(f64, [f64; 2])> = [-0.8333_f64, -0.5, -0.1667, 0.1667, 0.5, 0.8333]
            .into_iter()
            .map(|u| {
                let r = (0.4 * u).exp2();
                (u, [r, r])
            })
            .collect();
        seed_slot31_knots_from_windows(
            &mut log_wins,
            &knots,
            &free,
            Some(0.0),
            &kinds,
            &bounds,
            2,
            &mut sp_x,
            &mut sp_anc,
        );
        assert!(
            (sp_x[6] - 0.4).abs() < 1.0e-5,
            "log2-r taper knot u=+1.0 mismatch: got {} vs 0.4",
            sp_x[6]
        );

        // Exercise prepare_sweep_windows (active Op-T carry) and estimate_closed_form_slot31_windows.
        let sr = 48_000.0;
        let mut board = SonaV5ModelF64::new(sr);
        crate::solver::booster::set_strip_unity_passthrough(&mut board.strips[0]);
        board.strips[0].w_ro_lr[0][16] = 0.6;
        board.strips[0].w_ro_lr[1][16] = 0.6;
        board.transport_quads[0].g_loop = 0.25;
        board.transport_quads[0].input_gains = [0.2; 4];
        board.transport_quads[0].delay_samples = [32.0; 4];
        let n = 2_048;
        let dry: Vec<f64> = (0..n)
            .map(|i| 0.3 * (core::f64::consts::TAU * 330.0 * (i as f64) / sr).sin())
            .collect();
        let eval_cfg = SonaV5EvalConfig {
            tier: dnam_vm::Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let y0 = crate::solver::eval::eval_v5_model_forward(&board, &dry, &dry, &eval_cfg).unwrap();
        let tgt: Vec<f64> = y0
            .out_l
            .iter()
            .enumerate()
            .map(|(i, &v)| v * if i < 1_024 { 0.8 } else { 1.25 })
            .collect();
        let wins = [
            SweepWindowSlice {
                start_frame: 384,
                end_frame: 1_024,
                switch_opts: [0; 16],
                u_norm: [
                    -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
                weight: 1.0,
            },
            SweepWindowSlice {
                start_frame: 1_152,
                end_frame: 2_048,
                switch_opts: [0; 16],
                u_norm: [
                    0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
                weight: 1.0,
            },
        ];
        let stem = AfarsControlStem {
            stem_index: 1,
            is_reference_pivot: false,
            is_sweep: true,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: [0.0; 16],
            dry_l: &dry,
            dry_r: &dry,
            target_l: &tgt,
            target_r: &tgt,
            sweep_windows: &wins,
            freeze_hold_window: None,
        };
        let axis = SweepAxis1D {
            ctrl_idx: 0,
            switch_opts: [0; 16],
            base_u_norm: [0.0; 16],
            u_lo: -1.0,
            anchor_u: 0.0,
            u_hi: 1.0,
        };
        let h_cfg = AfarsHomotopyConfig {
            tier: dnam_vm::Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            max_eval_frames: 640,
            ..AfarsHomotopyConfig::default()
        };
        let prep = prepare_sweep_windows(
            &board,
            &stem,
            &wins,
            &axis,
            &knots,
            &eval_cfg,
            &UattLossWeights::default(),
            &h_cfg,
        )
        .unwrap();
        assert_eq!(prep.len(), 2);
        assert!(prep[0].carry_in.is_some());
        let mut lin_x = [0.0_f64; 2];
        let est = estimate_closed_form_slot31_windows(
            &board, &prep, &eval_cfg, &kinds, &bounds, false, &mut lin_x,
        );
        assert_eq!(est.len(), 2);
        assert!(lin_x[0] > 0.3);
    }
}
