//! Wire-snapped `[L_4 -> M_4 -> L_5]` analytical strip transfer evaluation and exact causal
//! time-domain reflection delta-gain polish on unused tier reflection slots (`ADR-0030`,
//! `REQ-5.5`, `REQ-5.6`).

use core::f64::consts::{PI, TAU};

use dnam_kernels::{
    MAX_PARALRU_R_F32, MIN_TPT_G, SONA_V5_L4_READOUT_OFFSET, SONA_V5_L5_READOUT_OFFSET,
};
use dnam_vm::Tier;
use dnam_vm::bin::{DNBN_FLAG_STEREO_OUT, DNBN_FLAG_WET_POLARITY_INV};

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky_2ch;
use crate::solver::eval::{CORE_PDC_LIVE_2X, eval_v5_model_forward};
use crate::solver::model::{SonaV5ModelF64, SonaV5StripF64, SparseErTapF64};
use crate::solver::vector_fit::sk_solver::{POST_MODAL_MAX_K, POST_MODAL_MIN_K};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::super::wire_snap::{enforce_lower_tier_lock, snap_tier_to_exact_wire};
use super::super::AcousticTierSelectionCtx;
use super::eval_vm_master4x_ir;

const T_REFL_MAX_DELAY_48K: f64 = 4_096.0;
const T_REFL_MAX_TAU_HOST: f64 = 32_764.0;
const MIN_DAMP_LOG2_FC: f64 = core::f32::consts::LOG2_10 as f64;
const MAX_DAMP_LOG2_FC: f64 = 18.5;

/// Progressive `Master 4x` relative energy weight in dual-mode ERB/time-domain acoustic solves:
/// `Full` balances `Live 2x` (`0.30`) and `Master 4x` (`0.70`), while `Pro` (`0.86`) and `Ultra`
/// (`0.95`) prioritize `Master 4x` certification accuracy without breaking `Live 2x` JND bounds.
#[inline]
pub(super) const fn tier_acoustic_master_weight(tier: Tier) -> f64 {
    match tier {
        Tier::Lite | Tier::Full => 0.70,
        Tier::Pro => 0.86,
        Tier::Ultra => 0.95,
    }
}

/// Returns `true` when `locked_taps` already holds at least one active room/cabinet reflection
/// with host delay `>= 8.0` samples.
pub(in crate::solver::booster::cert_gate) fn has_locked_primary_reflections(
    locked_taps: &[SparseErTapF64],
    sample_rate_hz: f64,
) -> bool {
    let rate_scale = sample_rate_hz.max(8_000.0) / 48_000.0;
    locked_taps
        .iter()
        .any(|t| t.delay_samples_48k * rate_scale >= 8.0 && (t.gain_l != 0.0 || t.gain_r != 0.0))
}

/// Evaluates the exact discrete-time frequency transfer `(H_l, H_r)` of a wire-snapped unity-pre
/// `[L_4 -> M_4 -> L_5]` modal strip (`stages_l[4..6]`, `post_s3_b_modal`, `w_ro_lr[0..2][8..28]`)
/// across `freqs_hz` at `core_sr_hz`.
pub(super) fn eval_wire_snapped_l45_strip_at_freqs(
    strip: &SonaV5StripF64,
    freqs_hz: &[f64],
    core_sr_hz: f64,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let n = freqs_hz.len();
    let sr_c = core_sr_hz.max(8_000.0);
    let mut out_l = vec![[0.0_f64; 2]; n];
    let mut out_r = vec![[0.0_f64; 2]; n];
    let omegas: Vec<f64> = freqs_hz
        .iter()
        .map(|&f| (PI * f.clamp(1.0, 0.49 * sr_c) / sr_c).tan())
        .collect();

    let l4 = &strip.stages_l[4];
    let l5 = &strip.stages_l[5];
    for lane in 0..4 {
        let fc4 = 2.0_f64.powf(l4.log2_fc_hz[lane]).clamp(10.0, 0.48 * sr_c);
        let g4 = (PI * fc4 / sr_c).tan().clamp(f64::from(MIN_TPT_G), 64.0);
        let k4 = l4.k[lane].clamp(f64::from(POST_MODAL_MIN_K), f64::from(POST_MODAL_MAX_K));
        let g4_sq = g4 * g4;

        let fc5 = 2.0_f64.powf(l5.log2_fc_hz[lane]).clamp(10.0, 0.48 * sr_c);
        let g5 = (PI * fc5 / sr_c).tan().clamp(f64::from(MIN_TPT_G), 64.0);
        let k5 = l5.k[lane].clamp(f64::from(POST_MODAL_MIN_K), f64::from(POST_MODAL_MAX_K));
        let g5_sq = g5 * g5;

        let b4 = strip.post_s3_b_modal[lane].clamp(0.0625, 64.0);
        let b5 = strip.post_s3_b_modal[4 + lane].clamp(0.0625, 64.0);

        let w_lp4 = [
            strip.w_ro_lr[0][SONA_V5_L4_READOUT_OFFSET + lane] * b4,
            strip.w_ro_lr[1][SONA_V5_L4_READOUT_OFFSET + lane] * b4,
        ];
        let w_bp4 = [
            strip.w_ro_lr[0][SONA_V5_L4_READOUT_OFFSET + 4 + lane] * b4,
            strip.w_ro_lr[1][SONA_V5_L4_READOUT_OFFSET + 4 + lane] * b4,
        ];
        let w_lp5 = [
            strip.w_ro_lr[0][SONA_V5_L5_READOUT_OFFSET + lane] * b5,
            strip.w_ro_lr[1][SONA_V5_L5_READOUT_OFFSET + lane] * b5,
        ];
        let w_bp5 = [
            strip.w_ro_lr[0][SONA_V5_L5_READOUT_OFFSET + 4 + lane] * b5,
            strip.w_ro_lr[1][SONA_V5_L5_READOUT_OFFSET + 4 + lane] * b5,
        ];
        let w_hp5 = [
            strip.w_ro_lr[0][SONA_V5_L5_READOUT_OFFSET + 8 + lane] * b5,
            strip.w_ro_lr[1][SONA_V5_L5_READOUT_OFFSET + 8 + lane] * b5,
        ];

        for i in 0..n {
            let om = omegas[i];
            let om_sq = om * om;

            let dr4 = g4_sq - om_sq;
            let di4 = k4 * g4 * om;
            let inv4 = 1.0 / (dr4 * dr4 + di4 * di4).max(1.0e-30);
            let lp4 = [g4_sq * dr4 * inv4, -g4_sq * di4 * inv4];
            let g4_om = g4 * om;
            let bp4 = [g4_om * di4 * inv4, g4_om * dr4 * inv4];

            let u5 = [
                l4.c_u[lane] + l4.c_lp[lane] * lp4[0] + l4.c_bp[lane] * bp4[0],
                l4.c_lp[lane] * lp4[1] + l4.c_bp[lane] * bp4[1],
            ];

            let dr5 = g5_sq - om_sq;
            let di5 = k5 * g5 * om;
            let inv5 = 1.0 / (dr5 * dr5 + di5 * di5).max(1.0e-30);
            let h_lp5 = [g5_sq * dr5 * inv5, -g5_sq * di5 * inv5];
            let g5_om = g5 * om;
            let h_bp5 = [g5_om * di5 * inv5, g5_om * dr5 * inv5];
            let h_hp5 = [-om_sq * dr5 * inv5, om_sq * di5 * inv5];

            let lp5 = [
                u5[0] * h_lp5[0] - u5[1] * h_lp5[1],
                u5[0] * h_lp5[1] + u5[1] * h_lp5[0],
            ];
            let bp5 = [
                u5[0] * h_bp5[0] - u5[1] * h_bp5[1],
                u5[0] * h_bp5[1] + u5[1] * h_bp5[0],
            ];
            let hp5 = [
                u5[0] * h_hp5[0] - u5[1] * h_hp5[1],
                u5[0] * h_hp5[1] + u5[1] * h_hp5[0],
            ];

            for (ch, dst) in [&mut out_l[i], &mut out_r[i]].into_iter().enumerate() {
                dst[0] += w_lp4[ch] * lp4[0]
                    + w_bp4[ch] * bp4[0]
                    + w_lp5[ch] * lp5[0]
                    + w_bp5[ch] * bp5[0]
                    + w_hp5[ch] * hp5[0];
                dst[1] += w_lp4[ch] * lp4[1]
                    + w_bp4[ch] * bp4[1]
                    + w_lp5[ch] * lp5[1]
                    + w_bp5[ch] * bp5[1]
                    + w_hp5[ch] * hp5[1];
            }
        }
    }
    (out_l, out_r)
}

/// Evaluates the causal `1x` Catmull-Rom + 1-pole damped tap response of `y_str` for one
/// unit-gain reflection tap `(delay_samples_48k, damp_log2_fc_hz)` matching `dnam-vm` to `0-ULP`.
fn eval_unit_t_refl_basis(tap: &SparseErTapF64, sr: f64, y_str: &[f64]) -> Vec<f64> {
    let n = y_str.len();
    let mut out = vec![0.0_f64; n];
    if !tap.delay_samples_48k.is_finite() || tap.delay_samples_48k <= 0.0 || n == 0 {
        return out;
    }
    let rate_scale = sr.max(8_000.0) / 48_000.0;
    let d48 = tap.delay_samples_48k.clamp(1.0, T_REFL_MAX_DELAY_48K);
    let tau_host = (d48 * rate_scale).clamp(1.0, T_REFL_MAX_TAU_HOST);
    let d_int = (tau_host.floor() as usize).max(1);
    let mu = tau_host - (d_int as f64);
    let mu2 = mu * mu;
    let mu3 = mu2 * mu;
    let w = [
        -0.5 * mu + mu2 - 0.5 * mu3,
        1.0 - 2.5 * mu2 + 1.5 * mu3,
        0.5 * mu + 2.0 * mu2 - 1.5 * mu3,
        -0.5 * mu2 + 0.5 * mu3,
    ];
    let (damped, p) = if tap.damp_log2_fc_hz.is_finite() && tap.damp_log2_fc_hz > 0.0 {
        let log2_fc = tap
            .damp_log2_fc_hz
            .clamp(MIN_DAMP_LOG2_FC, MAX_DAMP_LOG2_FC);
        let fc_hz = 2.0_f64.powf(log2_fc);
        let p_raw = (-TAU * fc_hz / sr.max(8_000.0)).exp();
        (true, p_raw.clamp(0.0, f64::from(MAX_PARALRU_R_F32)))
    } else {
        (false, 0.0)
    };
    let one_m_p = 1.0 - p;
    let mut damp_state = 0.0_f64;

    for (t, slot) in out.iter_mut().enumerate() {
        let s_m1 = if t + 1 >= d_int {
            y_str[t + 1 - d_int]
        } else {
            0.0
        };
        let s_0 = if t >= d_int { y_str[t - d_int] } else { 0.0 };
        let s_1 = if t > d_int {
            y_str[t - (d_int + 1)]
        } else {
            0.0
        };
        let s_2 = if t >= d_int + 2 {
            y_str[t - (d_int + 2)]
        } else {
            0.0
        };
        let raw = w[0] * s_m1 + w[1] * s_0 + w[2] * s_1 + w[3] * s_2;
        *slot = if damped {
            let next = one_m_p * raw + p * damp_state;
            damp_state = next;
            next
        } else {
            raw
        };
    }
    out
}

/// Polishes unused tier reflection slots `free_range` (`pop.used_end..tier_refl_end`) in exact
/// causal time domain against `target - y_cur` (`Live 2x` + `Master 4x`), eliminating finite-window
/// rectangular FFT boundary truncation bias on long-lag room echoes without touching locked lower
/// tiers (`0-ULP` lower-tier invariance).
pub(in crate::solver::booster::cert_gate) fn polish_free_tier_refl_slots_time_domain(
    cand: &mut SonaV5ModelF64,
    free_range: core::ops::Range<usize>,
    ctx: &AcousticTierSelectionCtx<'_>,
) -> Result<(), TrainError> {
    if free_range.is_empty()
        || cand.pooled_q.post_mix > 1.0e-6
        || (cand.header_flags & DNBN_FLAG_WET_POLARITY_INV) != 0
    {
        return Ok(());
    }
    let sr = ctx.cfg.sample_rate_hz.max(44_100.0);
    let rate_scale = sr / 48_000.0;
    let n = ctx.train_pairs.aligned_len();
    let warmup = ctx.cfg.warmup_frames.min(n / 4);
    if n <= warmup + 256 {
        return Ok(());
    }

    // Rank unique `(delay_samples_48k, damp_log2_fc_hz)` taps in `..free_range.start` with
    // `delay_host >= 8.0` by descending window-truncation bias `tau_host * ||gain||_2`.
    let mut ranked: Vec<(f64, SparseErTapF64)> = Vec::new();
    for tap in &cand.t_reflections[..free_range.start] {
        let tau_host = tap.delay_samples_48k * rate_scale;
        let g_norm = (tap.gain_l * tap.gain_l + tap.gain_r * tap.gain_r).sqrt();
        if tau_host < 8.0 || g_norm <= 1.0e-6 {
            continue;
        }
        let dup = ranked.iter().any(|(_, prev)| {
            ((prev.delay_samples_48k - tap.delay_samples_48k) * rate_scale).abs() < 0.25
                && (prev.damp_log2_fc_hz - tap.damp_log2_fc_hz).abs() < 0.05
        });
        if !dup {
            ranked.push((
                tau_host * g_norm,
                SparseErTapF64 {
                    delay_samples_48k: tap.delay_samples_48k,
                    damp_log2_fc_hz: tap.damp_log2_fc_hz,
                    gain_l: 0.0,
                    gain_r: 0.0,
                },
            ));
        }
    }
    if ranked.is_empty() {
        return Ok(());
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    ranked.truncate(free_range.len());
    let m = ranked.len();

    for slot in &mut cand.t_reflections[free_range.clone()] {
        *slot = SparseErTapF64::default();
    }
    enforce_lower_tier_lock(cand, ctx.cur_model, ctx.tier);
    snap_tier_to_exact_wire(cand, ctx.tier)?;

    let mut cand_str = cand.clone();
    cand_str.t_reflections.fill(SparseErTapF64::default());
    cand_str.g_di_lr = [0.0, 0.0];
    for q in cand_str.transport_quads.iter_mut() {
        q.wet_tap_l = [0.0; 4];
        q.wet_tap_r = [0.0; 4];
    }

    let in_l = &ctx.train_pairs.in_l[..n];
    let in_r = &ctx.train_pairs.in_r[..n];
    let tl = &ctx.train_pairs.target_l[..n];
    let tr = &ctx.train_pairs.target_r[..n];

    let cur_live = eval_v5_model_forward(cand, in_l, in_r, &ctx.eval_tier_cfg)?;
    let str_live = eval_v5_model_forward(&cand_str, in_l, in_r, &ctx.eval_tier_cfg)?;

    let m4_pair = if ctx.cfg.oversample_factor >= 2 && sr <= 100_000.0 {
        match (
            eval_vm_master4x_ir(cand, ctx.tier, sr, in_l, in_r),
            eval_vm_master4x_ir(&cand_str, ctx.tier, sr, in_l, in_r),
        ) {
            (Some((cl, cr, pdc)), Some((sl, sr_v, _))) if pdc >= CORE_PDC_LIVE_2X => {
                let dpdc = pdc - CORE_PDC_LIVE_2X;
                (n > warmup + dpdc + 128).then_some((cl, cr, sl, sr_v, dpdc))
            }
            _ => None,
        }
    } else {
        None
    };

    let (w_live, w_m4) = if m4_pair.is_some() {
        let wm = tier_acoustic_master_weight(ctx.tier);
        (1.0 - wm, wm)
    } else {
        (1.0, 0.0)
    };

    let mut phi_live_l = Vec::with_capacity(m);
    let mut phi_live_r = Vec::with_capacity(m);
    let mut phi_m4_l = Vec::with_capacity(if m4_pair.is_some() { m } else { 0 });
    let mut phi_m4_r = Vec::with_capacity(if m4_pair.is_some() { m } else { 0 });
    for (_, tap) in &ranked {
        phi_live_l.push(eval_unit_t_refl_basis(tap, sr, &str_live.out_l));
        phi_live_r.push(eval_unit_t_refl_basis(tap, sr, &str_live.out_r));
        if let Some((_, _, ref sl4, ref sr4, _)) = m4_pair {
            phi_m4_l.push(eval_unit_t_refl_basis(tap, sr, sl4));
            phi_m4_r.push(eval_unit_t_refl_basis(tap, sr, sr4));
        }
    }

    let mono_out = (cand.header_flags & DNBN_FLAG_STEREO_OUT) == 0;
    let mut gram_l = vec![0.0_f64; uplo_u_packed_len(m)];
    let mut gram_r = vec![0.0_f64; uplo_u_packed_len(m)];
    let mut rhs_l = vec![[0.0_f64; 2]; m];
    let mut rhs_r = vec![[0.0_f64; 2]; m];

    for c in 0..m {
        let mut bl = 0.0_f64;
        let mut br = 0.0_f64;
        for i in warmup..n {
            bl += w_live * phi_live_l[c][i] * (tl[i] - cur_live.out_l[i]);
            br += w_live * phi_live_r[c][i] * (tr[i] - cur_live.out_r[i]);
        }
        if let Some((ref cl4, ref cr4, _, _, dpdc)) = m4_pair {
            for i in warmup..(n - dpdc) {
                let idx = dpdc + i;
                bl += w_m4 * phi_m4_l[c][idx] * (tl[i] - cl4[idx]);
                br += w_m4 * phi_m4_r[c][idx] * (tr[i] - cr4[idx]);
            }
        }
        rhs_l[c][0] = bl;
        rhs_r[c][0] = br;

        let col_off = uplo_u_index(0, c);
        for r in 0..=c {
            let mut gl = 0.0_f64;
            let mut gr = 0.0_f64;
            for i in warmup..n {
                gl += w_live * phi_live_l[r][i] * phi_live_l[c][i];
                gr += w_live * phi_live_r[r][i] * phi_live_r[c][i];
            }
            if let Some((_, _, _, _, dpdc)) = m4_pair {
                for i in warmup..(n - dpdc) {
                    let idx = dpdc + i;
                    gl += w_m4 * phi_m4_l[r][idx] * phi_m4_l[c][idx];
                    gr += w_m4 * phi_m4_r[r][idx] * phi_m4_r[c][idx];
                }
            }
            gram_l[col_off + r] = gl;
            gram_r[col_off + r] = gr;
        }
    }

    if mono_out {
        for idx in 0..gram_l.len() {
            gram_l[idx] = 0.5 * (gram_l[idx] + gram_r[idx]);
        }
        for c in 0..m {
            rhs_l[c][0] = 0.5 * (rhs_l[c][0] + rhs_r[c][0]);
        }
        let diag_max = (0..m)
            .map(|c| gram_l[uplo_u_index(c, c)])
            .fold(0.0_f64, f64::max);
        let sol = solve_uplo_u_cholesky_2ch(&gram_l, &rhs_l, (diag_max * 1.0e-5).max(1.0e-12))?;
        for (k, (_, tap)) in ranked.into_iter().enumerate() {
            let dg = sol[k][0].clamp(-2.0, 2.0);
            cand.t_reflections[free_range.start + k] = SparseErTapF64 {
                gain_l: dg,
                gain_r: dg,
                ..tap
            };
        }
    } else {
        let diag_l = (0..m)
            .map(|c| gram_l[uplo_u_index(c, c)])
            .fold(0.0_f64, f64::max);
        let diag_r = (0..m)
            .map(|c| gram_r[uplo_u_index(c, c)])
            .fold(0.0_f64, f64::max);
        let sol_l = solve_uplo_u_cholesky_2ch(&gram_l, &rhs_l, (diag_l * 1.0e-5).max(1.0e-12))?;
        let sol_r = solve_uplo_u_cholesky_2ch(&gram_r, &rhs_r, (diag_r * 1.0e-5).max(1.0e-12))?;
        for (k, (_, tap)) in ranked.into_iter().enumerate() {
            cand.t_reflections[free_range.start + k] = SparseErTapF64 {
                gain_l: sol_l[k][0].clamp(-2.0, 2.0),
                gain_r: sol_r[k][0].clamp(-2.0, 2.0),
                ..tap
            };
        }
    }
    Ok(())
}
