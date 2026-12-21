//! Exact `4x4` `Harmonic-VarPro` saddle-breaking seeder for `SONA v5.0` Atom `S` (`ShapeS`:
//! delay-matched `d_al` + `AlgADAA1(0.5)` `(a_odd, a_even)` + $C^2$ wavefolder `w_odd`) with
//! `20 Hz` HPF / mean-centering for unipolar `a_even >= 0`, automatic `3x3` `w_odd` rank-drop,
//! and exact active-set simplex recovery (`lin_mix`, `wf_mix`, `g_even`; `ADR-0030`,
//! `ref[train.pipeline.backbone-trajectory-opt]`, `ref[dsp.op-n.polyadaa.linear-residual]`).
//!
//! Always executed **before** `Dynamic-VarPro` (`Atom D`) so static waveshaping harmonics are
//! separated prior to dynamic envelope-gain identification.

use core::f64::consts::PI;

use dnam_kernels::{MAX_ALG_R, MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_G_EVEN, SHAPE_S_SAFETY_RAIL};

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::solver::eval::strip_bptt::{StripHighwayInF64, StripStateF64, step_strip_forward_f64};
use crate::solver::model::{SonaV5StripF64, StereoTrainingPairs};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

/// AC-coupling 1-pole TPT high-pass corner (`20 Hz`) applied to all `ShapeS` basis columns and
/// target residuals so unipolar `a_even >= 0` DC offset never fights AC-coupled targets.
pub const HARMONIC_VARPRO_HPF_HZ: f64 = 20.0;

/// Relative `w_odd` energy floor (`1e-4 * ||a_odd||_2^2`) below which `w_odd` is dropped to an
/// exact `3x3` solve (`c_2 = 0`, preventing collinear rank collapse when `drive * |d| > 1`).
pub const HARMONIC_VARPRO_WF_RANK_FLOOR: f64 = 1.0e-4;

/// Minimum active nonlinear simplex fraction `(c_1 + c_2) / (c_0 + c_1 + c_2)` required to arm
/// `ShapeS` (`<= 1e-4` falls back cleanly to linear pass-through `(1.0, 0.0, 0.0)`).
pub const HARMONIC_VARPRO_NL_ACTIVE_FLOOR: f64 = 1.0e-4;

const _: () = {
    assert!(HARMONIC_VARPRO_HPF_HZ >= 10.0 && HARMONIC_VARPRO_HPF_HZ <= 40.0);
    assert!(HARMONIC_VARPRO_WF_RANK_FLOOR > 0.0 && HARMONIC_VARPRO_WF_RANK_FLOOR <= 1.0e-2);
    assert!(HARMONIC_VARPRO_NL_ACTIVE_FLOOR > 0.0 && HARMONIC_VARPRO_NL_ACTIVE_FLOOR <= 1.0e-2);
};

/// Configuration for exact `4x4` `Harmonic-VarPro` `ShapeS` seeding.
#[derive(Clone, Copy, Debug)]
pub struct HarmonicVarProConfig {
    /// Core sample rate in Hz (`96_000.0` at `Live 2x`, `192_000.0` at `Master 4x`, `48_000.0` at `1x`).
    pub sample_rate_core_hz: f64,
    /// Leading warmup samples excluded from Gram accumulation (`64` default).
    pub warmup_frames: usize,
    /// When `true`, matches `Master 4x` `Box2` (`0.5*(nonlin[m]+nonlin[m-1])` and binomial
    /// `d_al = 0.25*(d[m] + 2*d[m-1] + d[m-2])`); when `false`, uses `1x/2x` `d_al = 0.5*(d[m]+d[m-1])`.
    pub master_4x_box2: bool,
    /// Relative diagonal ridge on the `<= 4x4` `uplo='U'` Cholesky Gram (`1e-8` default).
    pub ridge_rel: f64,
}

impl Default for HarmonicVarProConfig {
    fn default() -> Self {
        Self {
            sample_rate_core_hz: 48_000.0,
            warmup_frames: 64,
            master_4x_box2: false,
            ridge_rel: 1.0e-8,
        }
    }
}

/// Recovered exact `ShapeS` simplex parameters and diagnostics for one lane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HarmonicVarProLaneSeed {
    /// Delay-matched linear bypass mix `lin_mix in [0, 1]`.
    pub lin_mix: f64,
    /// $C^2$ wavefolder blend ratio `wf_mix in [0, 1]`.
    pub wf_mix: f64,
    /// Zero-DC even harmonic mix `g_even in [-MAX_SHAPE_S_G_EVEN, MAX_SHAPE_S_G_EVEN]`.
    pub g_even: f64,
    /// Recovered signed linear output scale `sign * (c_0 + c_1 + c_2)`.
    pub scale: f64,
    /// `true` when `||w_odd||^2 <= 1e-4 * ||a_odd||^2` triggered the exact `3x3` solve.
    pub dropped_wf_col: bool,
    /// Target variance reduction in dB achieved over the baseline linear pass-through (`>= 0`).
    pub residual_reduction_db: f64,
}

impl Default for HarmonicVarProLaneSeed {
    fn default() -> Self {
        Self {
            lin_mix: 1.0,
            wf_mix: 0.0,
            g_even: 0.0,
            scale: 1.0,
            dropped_wf_col: false,
            residual_reduction_db: 0.0,
        }
    }
}

/// Evaluates `AlgADAA1(0.5)` `(a_odd, a_even)` in `f64` matching `strip_bptt::cell_math` bit-for-bit.
#[inline]
fn eval_alg_adaa1_val_f64(r_prev: f64, r_curr: f64) -> (f64, f64) {
    let lim = f64::from(MAX_ALG_R);
    let rp = r_prev.clamp(-lim, lim);
    let rn = r_curr.clamp(-lim, lim);
    if rp.abs().max(rn.abs()) == 0.0 {
        return (0.0, 0.0);
    }
    let sp = (1.0 + rp * rp).sqrt();
    let sn = (1.0 + rn * rn).sqrt();
    let inv_sp = 1.0 / sp;
    let inv_sn = 1.0 / sn;
    let inv_sum = 1.0 / (sn + sp);
    let tn = (rn * rn) / (sn + 1.0);
    let tp = (rp * rp) / (sp + 1.0);

    let raw_odd = (rn + rp) * inv_sum * (1.0 + 0.5 * inv_sn * inv_sp);
    let t_sum = tn + tp;
    let t_prod = tn * tp;
    let even_num = 2.0 * t_sum + t_sum * t_sum + t_prod * (1.0 + t_sum) + rn * rp;
    let raw_even = even_num * inv_sum * inv_sn * inv_sp;
    (raw_odd.clamp(-1.0, 1.0), raw_even.clamp(0.0, 1.0))
}

/// Evaluates odd $C^2$ wavefolder ADAA1 `w_odd` in `f64` matching `strip_bptt::cell_math` bit-for-bit.
#[inline]
fn eval_c2_wf_odd_val_f64(r_prev: f64, r_curr: f64) -> f64 {
    let lim = f64::from(MAX_ALG_R);
    let rp = r_prev.clamp(-lim, lim);
    let rn = r_curr.clamp(-lim, lim);
    let max_abs = rp.abs().max(rn.abs());
    if max_abs == 0.0 {
        return 0.0;
    }
    let lower = rp.min(rn);
    let upper = rp.max(rn);
    let cl_lo = lower.clamp(-1.0, 1.0);
    let cl_hi = upper.clamp(-1.0, 1.0);
    let inside = (cl_hi - cl_lo).max(0.0);
    let m = 0.5 * (cl_hi + cl_lo);
    let d = 0.5 * (cl_hi - cl_lo);
    let m2 = m * m;
    let d2 = d * d;
    let om = 1.0 - (m2 + d2);
    let q = om * om + 4.0 * m2 * d2;
    let wf_int = m * om * q;
    if max_abs <= 1.0 {
        return wf_int;
    }
    let dist = upper - lower;
    if inside <= 0.0 || dist <= 1.0e-12 {
        return 0.0;
    }
    wf_int * (inside / dist)
}

/// Applies a zero-step-transient causal 1-pole `20 Hz` TPT high-pass filter (pre-seeded at the
/// signal mean so constant DC offsets produce zero startup decay) and post-warmup mean removal.
fn hpf_and_center_in_place(buf: &mut [f64], sr_core: f64, warmup: usize) {
    let n = buf.len();
    if n == 0 {
        return;
    }
    let init_mean = buf.iter().sum::<f64>() / (n as f64);
    let g = (PI * HARMONIC_VARPRO_HPF_HZ / sr_core.max(8_000.0)).tan();
    let inv_1pg = 1.0 / (1.0 + g);
    let mut s = init_mean;
    for x in buf.iter_mut() {
        let hp = (*x - s) * inv_1pg;
        s += 2.0 * g * hp;
        *x = hp;
    }
    let w0 = warmup.min(n);
    let active = n - w0;
    if active > 0 {
        let mean = buf[w0..].iter().sum::<f64>() / (active as f64);
        for x in &mut buf[w0..] {
            *x -= mean;
        }
    }
}

/// Builds the exact 4 `ShapeS` basis columns `[d_al, a_odd, w_odd, a_even]` from `d_in` at `drive`,
/// matching `eval::strip_bptt::forward` (`1x/2x` and `Master 4x Box2`) bit-for-bit.
pub fn build_shape_s_basis_columns(
    d_in: &[f64],
    drive: f64,
    master_4x_box2: bool,
) -> [Vec<f64>; 4] {
    let n = d_in.len();
    let mut c0 = vec![0.0_f64; n];
    let mut c1 = vec![0.0_f64; n];
    let mut c2 = vec![0.0_f64; n];
    let mut c3 = vec![0.0_f64; n];
    let drv = drive.clamp(0.0, f64::from(MAX_SHAPE_S_DRIVE));
    let s_rail = f64::from(SHAPE_S_SAFETY_RAIL);
    let r_lim = f64::from(MAX_ALG_R);

    let (mut rp, mut dp, mut dp2) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut ao_prev, mut wo_prev, mut ae_prev) = (0.0_f64, 0.0_f64, 0.0_f64);

    for i in 0..n {
        let dc = d_in[i].clamp(-s_rail, s_rail);
        let rc = (dc * drv).clamp(-r_lim, r_lim);
        let (ao, ae) = eval_alg_adaa1_val_f64(rp, rc);
        let wo = eval_c2_wf_odd_val_f64(rp, rc);
        if master_4x_box2 {
            c0[i] = 0.25 * ((dc + dp2) + 2.0 * dp);
            c1[i] = 0.5 * (ao + ao_prev);
            c2[i] = 0.5 * (wo + wo_prev);
            c3[i] = 0.5 * (ae + ae_prev);
            ao_prev = ao;
            wo_prev = wo;
            ae_prev = ae;
            dp2 = dp;
        } else {
            c0[i] = 0.5 * (dc + dp);
            c1[i] = ao;
            c2[i] = wo;
            c3[i] = ae;
        }
        rp = rc;
        dp = dc;
    }
    [c0, c1, c2, c3]
}

/// Evaluates `0.5 * ||B c - y||^2` directly from precomputed `4x4` Gram `g` and `rhs` `b`.
#[inline]
fn eval_quad_sse(y_norm_sq: f64, g: &[[f64; 4]; 4], b: &[f64; 4], c: &[f64; 4]) -> f64 {
    let mut sse = y_norm_sq;
    for i in 0..4 {
        sse -= 2.0 * c[i] * b[i];
        for j in 0..4 {
            sse += c[i] * g[i][j] * c[j];
        }
    }
    sse.max(0.0)
}

/// Solves exact `4x4` (or `3x3` when `||w_odd||^2 <= 1e-4 * ||a_odd||^2`) `Harmonic-VarPro` for one
/// `ShapeS` lane, enforcing `c_0, c_1, c_2 >= 0` across both target polarities and exact simplex
/// recovery `(lin_mix, wf_mix, g_even)` (`ADR-0030`, `ref[dsp.op-n.polyadaa.linear-residual]`).
#[must_use]
pub fn solve_shape_s_harmonic_varpro_lane(
    d_in: &[f64],
    target: &[f64],
    drive: f64,
    cfg: &HarmonicVarProConfig,
) -> HarmonicVarProLaneSeed {
    let n = d_in.len().min(target.len());
    let w0 = cfg.warmup_frames.min(n);
    if n.saturating_sub(w0) < 16 {
        return HarmonicVarProLaneSeed::default();
    }

    let sr_core = cfg.sample_rate_core_hz.max(8_000.0);
    let mut cols = build_shape_s_basis_columns(&d_in[..n], drive, cfg.master_4x_box2);
    let mut tgt = target[..n].to_vec();
    for col in &mut cols {
        hpf_and_center_in_place(col, sr_core, w0);
    }
    hpf_and_center_in_place(&mut tgt, sr_core, w0);

    let mut g_full = [[0.0_f64; 4]; 4];
    let mut b_pos = [0.0_f64; 4];
    let mut y_sq = 0.0_f64;
    for i in w0..n {
        let y = tgt[i];
        y_sq += y * y;
        let v = [cols[0][i], cols[1][i], cols[2][i], cols[3][i]];
        for r in 0..4 {
            b_pos[r] += v[r] * y;
            for c in r..4 {
                g_full[r][c] += v[r] * v[c];
            }
        }
    }
    for r in 0..4 {
        for c in 0..r {
            g_full[r][c] = g_full[c][r];
        }
    }
    if y_sq <= 1.0e-18 || g_full[0][0] <= 1.0e-18 {
        return HarmonicVarProLaneSeed::default();
    }

    // Rank guard: drop w_odd (col 2) to exact 3x3 solve when ||w_odd||^2 <= 1e-4 * ||a_odd||^2.
    let dropped_wf_col =
        g_full[2][2] <= HARMONIC_VARPRO_WF_RANK_FLOOR * g_full[1][1] || g_full[2][2] <= 1.0e-18;
    let nonneg_avail: &[usize] = if dropped_wf_col { &[0, 1] } else { &[0, 1, 2] };
    let dmax = g_full[0][0]
        .max(g_full[1][1])
        .max(g_full[2][2])
        .max(g_full[3][3]);
    let ridge = (dmax * cfg.ridge_rel.clamp(1.0e-12, 1.0e-2)).max(1.0e-14);
    let max_g_even = f64::from(MAX_SHAPE_S_G_EVEN);

    // Baseline linear-only SSE (signed scalar multiple of delay-matched d_al).
    let lin_c0 = b_pos[0] / (g_full[0][0] + ridge);
    let sse_lin_base = eval_quad_sse(y_sq, &g_full, &b_pos, &[lin_c0, 0.0, 0.0, 0.0]);

    let mut best_sse = f64::INFINITY;
    let mut best_seed = HarmonicVarProLaneSeed {
        dropped_wf_col,
        ..HarmonicVarProLaneSeed::default()
    };

    let n_masks = 1_usize << nonneg_avail.len();
    for &pol in &[1.0_f64, -1.0_f64] {
        let b = [
            pol * b_pos[0],
            pol * b_pos[1],
            pol * b_pos[2],
            pol * b_pos[3],
        ];
        for mask in 1..n_masks {
            let mut active = Vec::with_capacity(4);
            let mut has_nl = false;
            for (bit, &col_idx) in nonneg_avail.iter().enumerate() {
                if (mask & (1 << bit)) != 0 {
                    active.push(col_idx);
                    if col_idx == 1 || col_idx == 2 {
                        has_nl = true;
                    }
                }
            }
            if has_nl && g_full[3][3] > 1.0e-18 {
                active.push(3);
            }
            let dim = active.len();
            let mut g_sub = vec![0.0_f64; uplo_u_packed_len(dim)];
            let mut b_sub = vec![0.0_f64; dim];
            for (ci, &col_i) in active.iter().enumerate() {
                b_sub[ci] = b[col_i];
                let off = uplo_u_index(0, ci);
                for (ri, &row_i) in active.iter().enumerate().take(ci + 1) {
                    g_sub[off + ri] = g_full[row_i][col_i];
                }
            }
            let Ok(sol) = solve_uplo_u_cholesky(&g_sub, &b_sub, ridge) else {
                continue;
            };
            let mut c = [0.0_f64; 4];
            let mut feasible = true;
            for (&col_i, &val) in active.iter().zip(&sol) {
                if col_i < 3 && val < -1.0e-12 {
                    feasible = false;
                    break;
                }
                c[col_i] = if col_i < 3 { val.max(0.0) } else { val };
            }
            if !feasible {
                continue;
            }
            let a_sum = c[0] + c[1] + c[2];
            if a_sum <= 1.0e-12 {
                continue;
            }
            let nl_sum = c[1] + c[2];
            let (lin_mix, wf_mix, g_even, c_clamped) =
                if nl_sum <= HARMONIC_VARPRO_NL_ACTIVE_FLOOR * a_sum {
                    (1.0, 0.0, 0.0, [a_sum, 0.0, 0.0, 0.0])
                } else {
                    let lm = (c[0] / a_sum).clamp(0.0, 1.0);
                    let wm = (c[2] / nl_sum).clamp(0.0, 1.0);
                    let ge = (c[3] / nl_sum).clamp(-max_g_even, max_g_even);
                    let c_cl = [c[0], c[1], c[2], ge * nl_sum];
                    (lm, wm, ge, c_cl)
                };
            let sse = eval_quad_sse(y_sq, &g_full, &b, &c_clamped);
            if sse < best_sse {
                best_sse = sse;
                let red_db = if sse_lin_base > 1.0e-18 {
                    (10.0 * (sse_lin_base / sse.max(1.0e-18)).log10()).max(0.0)
                } else {
                    0.0
                };
                best_seed = HarmonicVarProLaneSeed {
                    lin_mix,
                    wf_mix,
                    g_even,
                    scale: pol * a_sum,
                    dropped_wf_col,
                    residual_reduction_db: red_db,
                };
            }
        }
    }

    best_seed
}

/// Seeds `strip.stages_s[cell_idx]` across all 4 lanes via exact `4x4` `Harmonic-VarPro` using the
/// strip's live causal `L -> M -> D` inputs `tape.d_out[cell_idx]`, writing `(lin_mix, wf_mix, g_even)`
/// whenever nonlinear variance reduction exceeds `0.25 dB` (`ADR-0030`).
pub fn seed_strip_harmonic_varpro(
    strip: &mut SonaV5StripF64,
    cell_idx: usize,
    pairs: StereoTrainingPairs<'_>,
    cfg: &HarmonicVarProConfig,
) -> [HarmonicVarProLaneSeed; 4] {
    let mut seeds = [HarmonicVarProLaneSeed::default(); 4];
    let (dry_l, dry_r, target_l, target_r) =
        (pairs.in_l, pairs.in_r, pairs.target_l, pairs.target_r);
    let n = dry_l
        .len()
        .min(dry_r.len())
        .min(target_l.len())
        .min(target_r.len());
    if cell_idx >= 4 || n <= cfg.warmup_frames + 16 {
        return seeds;
    }

    let mono_input = dry_l
        .iter()
        .zip(dry_r)
        .take(n)
        .all(|(&l, &r)| (l - r).abs() <= 1.0e-12);
    let mut state = StripStateF64::default();
    let mut d_lanes = [
        vec![0.0_f64; n],
        vec![0.0_f64; n],
        vec![0.0_f64; n],
        vec![0.0_f64; n],
    ];
    let mut tgt_mono = vec![0.0_f64; n];

    for t in 0..n {
        let _ = step_strip_forward_f64(
            strip,
            1.0,
            StripHighwayInF64::from_u_in([dry_l[t], dry_r[t]]),
            [[0.0; 4]; 2],
            cfg.sample_rate_core_hz.max(8_000.0),
            mono_input,
            &mut state,
            None,
        );
        for l in 0..4 {
            d_lanes[l][t] = if mono_input {
                state.s_d_prev[cell_idx][0][l]
            } else {
                0.5 * (state.s_d_prev[cell_idx][0][l] + state.s_d_prev[cell_idx][1][l])
            };
        }
        tgt_mono[t] = if mono_input {
            target_l[t]
        } else {
            0.5 * (target_l[t] + target_r[t])
        };
    }

    for l in 0..4 {
        let drv = strip.stages_s[cell_idx].drive[l].clamp(0.25, f64::from(MAX_SHAPE_S_DRIVE));
        let s = solve_shape_s_harmonic_varpro_lane(&d_lanes[l], &tgt_mono, drv, cfg);
        seeds[l] = s;
        if s.residual_reduction_db > 0.25 {
            strip.stages_s[cell_idx].drive[l] = drv;
            strip.stages_s[cell_idx].lin_mix[l] = s.lin_mix;
            strip.stages_s[cell_idx].wf_mix[l] = s.wf_mix;
            strip.stages_s[cell_idx].g_even[l] = s.g_even;
        }
    }
    seeds
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::solver::eval::strip_bptt::{StripMasterBox2F64, step_strip_forward_with_mode_f64};

    use super::*;

    fn test_signal(n: usize, sr: f64) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.45 * (TAU * 190.0 * t).sin()
                    + 0.30 * (TAU * 520.0 * t + 0.4).sin()
                    + 0.15 * (TAU * 1_180.0 * t - 0.7).sin()
            })
            .collect()
    }

    #[test]
    fn test_shape_s_basis_matches_strip_bptt_bit_exact_live_and_master4x() {
        let sr = 48_000.0;
        let n = 512_usize;
        let x = test_signal(n, sr);
        for &master_4x in &[false, true] {
            let mut strip = SonaV5StripF64::identity();
            strip.w_in_mid = [1.0, 0.0, 0.0, 0.0];
            strip.w_in_side = [1.0, 0.0, 0.0, 0.0];
            strip.stages_s[0].drive[0] = 1.8;
            strip.stages_s[0].lin_mix[0] = 0.22;
            strip.stages_s[0].wf_mix[0] = 0.35;
            strip.stages_s[0].g_even[0] = -0.40;
            strip.w_ro_lr[0][16] = 1.0;

            let cols = build_shape_s_basis_columns(&x, 1.8, master_4x);
            let mut state = StripStateF64::default();
            let mut b2 = StripMasterBox2F64::default();
            let mut max_err = 0.0_f64;
            for t in 0..n {
                let b2_opt = if master_4x { Some(&mut b2) } else { None };
                let _ = step_strip_forward_with_mode_f64(
                    &strip,
                    1.0,
                    StripHighwayInF64::from_u_in([x[t], x[t]]),
                    [[0.0; 4]; 2],
                    sr,
                    true,
                    &mut state,
                    b2_opt,
                    None,
                );
                // S_0 output flows through identity L_1 -> M_1 -> D_1 into state.s_d_prev[1][0][0].
                let ys_ref = state.s_d_prev[1][0][0];
                let ys_basis = 0.22 * cols[0][t]
                    + (1.0 - 0.22)
                        * ((1.0 - 0.35) * cols[1][t] + 0.35 * cols[2][t] - 0.40 * cols[3][t]);
                max_err = max_err.max((ys_ref - ys_basis).abs());
            }
            assert!(
                max_err < 1.0e-12,
                "master_4x={master_4x} ShapeS basis parity err={max_err:.3e}"
            );
        }
    }

    #[test]
    fn test_harmonic_varpro_recovers_tube_asymmetry_wavefolder_and_high_drive_rank_drop() {
        let sr = 48_000.0;
        let n = 2_048_usize;
        let x = test_signal(n, sr);
        let cfg = HarmonicVarProConfig {
            sample_rate_core_hz: sr,
            warmup_frames: 64,
            master_4x_box2: false,
            ridge_rel: 1.0e-9,
        };

        // 1. Asymmetric tube + wavefolder blend at moderate drive (`drive = 0.9`).
        let cols_mod = build_shape_s_basis_columns(&x, 0.9, false);
        let y_tube_wf: Vec<f64> = (0..n)
            .map(|i| {
                // Exact ShapeS output plus a DC offset that 20 Hz HPF must reject cleanly.
                let nl =
                    (1.0 - 0.40) * cols_mod[1][i] + 0.40 * cols_mod[2][i] + 0.55 * cols_mod[3][i];
                1.35 * (0.20 * cols_mod[0][i] + 0.80 * nl) + 0.35
            })
            .collect();
        let seed1 = solve_shape_s_harmonic_varpro_lane(&x, &y_tube_wf, 0.9, &cfg);
        assert!(!seed1.dropped_wf_col);
        assert!(
            (seed1.lin_mix - 0.20).abs() < 1.0e-2
                && (seed1.wf_mix - 0.40).abs() < 2.0e-2
                && (seed1.g_even - 0.55).abs() < 2.0e-2,
            "unexpected tube+wf recovery: {seed1:?}"
        );
        assert!(seed1.residual_reduction_db > 6.0);

        // 2. High-drive saturation (`drive = 32.0`, `6x` input) drives `||w_odd||^2 <= 1e-4 ||a_odd||^2`.
        let x_hi: Vec<f64> = x.iter().map(|&v| v * 6.0).collect();
        let cols_hi = build_shape_s_basis_columns(&x_hi, 32.0, false);
        let y_hi: Vec<f64> = (0..n)
            .map(|i| -0.9 * (0.10 * cols_hi[0][i] + 0.90 * (cols_hi[1][i] - 0.35 * cols_hi[3][i])))
            .collect();
        let seed_hi = solve_shape_s_harmonic_varpro_lane(&x_hi, &y_hi, 32.0, &cfg);
        assert!(
            seed_hi.dropped_wf_col,
            "high-drive clipping must trigger 3x3 w_odd rank drop: {seed_hi:?}"
        );
        assert_eq!(seed_hi.wf_mix, 0.0);
        assert!(
            (seed_hi.lin_mix - 0.10).abs() < 2.0e-2 && (seed_hi.g_even + 0.35).abs() < 3.0e-2,
            "unexpected high-drive 3x3 recovery: {seed_hi:?}"
        );
    }
}
