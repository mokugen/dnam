//! Exact `5x5` `Hysteretic-VarPro` saddle-breaking seeder for `SONA v5.0` Atom `S` (`ShapeS`:
//! delay-matched `d_al` + `AlgADAA1(0.5)` `(a_odd, a_even)` + $C^2$ wavefolder `w_odd` +
//! demagnetized `Play-ADAA1` quadrature loop `h_quad`) with `20 Hz` HPF / mean-centering for
//! unipolar `a_even >= 0`, automatic rank-drop of collinear `w_odd` or `h_quad` columns below
//! `1e-4 * ||a_odd||^2`, and exact active-set simplex recovery (`lin_mix`, `wf_mix`, `g_even`,
//! `hyst_rho`, `hyst_eta`; `ADR-0030`, `ref[train.pipeline.backbone-trajectory-opt]`,
//! `ref[dsp.op-n.polyadaa.linear-residual]`).
//!
//! Always executed **before** `Dynamic-VarPro` (`Atom D`) so static and hysteretic waveshaping
//! harmonics are separated prior to dynamic envelope-gain identification.

use core::f64::consts::PI;

use dnam_kernels::{
    MAX_ALG_R, MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_G_EVEN, MAX_SHAPE_S_HYST_ETA, MAX_SHAPE_S_HYST_RHO,
    MIN_SHAPE_S_ACTIVE_HYST_RHO, SHAPE_S_DEMAG_TAU_SEC, SHAPE_S_SAFETY_RAIL,
};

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

/// Maximum `5x5 / 4x4` SSE ratio (`0.95`, `>= 0.22 dB` variance improvement) required to arm
/// `Play-ADAA1` magnetic hysteresis `(hyst_rho, hyst_eta)` over a memoryless fit.
pub const HARMONIC_VARPRO_HYST_MAX_SSE_RATIO: f64 = 0.95;

/// Minimum solved `hyst_eta` required to arm `Play-ADAA1` magnetic hysteresis.
pub const HARMONIC_VARPRO_HYST_MIN_ETA: f64 = 0.02;

/// Normalized `r_peak` fractions probed for `Play-ADAA1` backlash radius `hyst_rho`.
const HYST_RHO_PEAK_FRACS: [f64; 3] = [0.18, 0.40, 0.68];

const _: () = {
    assert!(HARMONIC_VARPRO_HPF_HZ >= 10.0 && HARMONIC_VARPRO_HPF_HZ <= 40.0);
    assert!(HARMONIC_VARPRO_WF_RANK_FLOOR > 0.0 && HARMONIC_VARPRO_WF_RANK_FLOOR <= 1.0e-2);
    assert!(HARMONIC_VARPRO_NL_ACTIVE_FLOOR > 0.0 && HARMONIC_VARPRO_NL_ACTIVE_FLOOR <= 1.0e-2);
    assert!(HARMONIC_VARPRO_HYST_MAX_SSE_RATIO > 0.5 && HARMONIC_VARPRO_HYST_MAX_SSE_RATIO < 1.0);
    assert!(HARMONIC_VARPRO_HYST_MIN_ETA > 0.0 && HARMONIC_VARPRO_HYST_MIN_ETA <= 0.2);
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

/// Recovered exact `ShapeS` simplex and `Play-ADAA1` hysteresis parameters for one lane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HarmonicVarProLaneSeed {
    /// Delay-matched linear bypass mix `lin_mix in [0, 1]`.
    pub lin_mix: f64,
    /// $C^2$ wavefolder blend ratio `wf_mix in [0, 1]`.
    pub wf_mix: f64,
    /// Zero-DC even harmonic mix `g_even in [-MAX_SHAPE_S_G_EVEN, MAX_SHAPE_S_G_EVEN]`.
    pub g_even: f64,
    /// Demagnetized `Play-ADAA1` half-backlash radius `hyst_rho` (`0.0` when memoryless).
    pub hyst_rho: f64,
    /// Demagnetized `Play-ADAA1` hysteretic blend `hyst_eta in [0, MAX_SHAPE_S_HYST_ETA]`.
    pub hyst_eta: f64,
    /// Recovered signed linear output scale `sign * (c_0 + c_1 + c_2)`.
    pub scale: f64,
    /// `true` when `||w_odd||^2 <= 1e-4 * ||a_odd||^2` dropped `w_odd`.
    pub dropped_wf_col: bool,
    /// `true` when `h_quad` fell below the `1e-4 * ||a_odd||^2` energy/orthogonal floor.
    pub dropped_hyst_col: bool,
    /// Target variance reduction in dB achieved over the baseline linear pass-through (`>= 0`).
    pub residual_reduction_db: f64,
}

impl Default for HarmonicVarProLaneSeed {
    fn default() -> Self {
        Self {
            lin_mix: 1.0,
            wf_mix: 0.0,
            g_even: 0.0,
            hyst_rho: 0.0,
            hyst_eta: 0.0,
            scale: 1.0,
            dropped_wf_col: false,
            dropped_hyst_col: true,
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

/// Evaluates only the odd branch of `AlgADAA1(0.5)` for fast `Play-ADAA1` quadrature tracing.
#[inline]
fn eval_alg_adaa1_odd_val_f64(r_prev: f64, r_curr: f64) -> f64 {
    let lim = f64::from(MAX_ALG_R);
    let rp = r_prev.clamp(-lim, lim);
    let rn = r_curr.clamp(-lim, lim);
    if rp.abs().max(rn.abs()) == 0.0 {
        return 0.0;
    }
    let sp = (1.0 + rp * rp).sqrt();
    let sn = (1.0 + rn * rn).sqrt();
    let raw_odd = (rn + rp) / (sn + sp) * (1.0 + 0.5 / (sn * sp));
    raw_odd.clamp(-1.0, 1.0)
}

/// Evaluates `Play-ADAA1` quadrature loop difference column `h_quad = a_odd(play) - a_odd(r_raw)`
/// matching `strip_bptt::forward` (`alpha_demag = exp(-1 / (sr_core * SHAPE_S_DEMAG_TAU_SEC))`).
fn build_play_quadrature_column(
    d_in: &[f64],
    drive: f64,
    hyst_rho: f64,
    sr_core_hz: f64,
    master_4x_box2: bool,
    a_odd_raw: &[f64],
) -> Vec<f64> {
    let n = d_in.len().min(a_odd_raw.len());
    let mut h_quad = vec![0.0_f64; n];
    let min_rho = f64::from(MIN_SHAPE_S_ACTIVE_HYST_RHO);
    if hyst_rho < min_rho || n == 0 {
        return h_quad;
    }
    let rho = hyst_rho.min(f64::from(MAX_SHAPE_S_HYST_RHO));
    let drv = drive.clamp(0.0, f64::from(MAX_SHAPE_S_DRIVE));
    let s_rail = f64::from(SHAPE_S_SAFETY_RAIL);
    let r_lim = f64::from(MAX_ALG_R);
    let alpha_demag = (-1.0 / (sr_core_hz.max(8_000.0) * f64::from(SHAPE_S_DEMAG_TAU_SEC))).exp();

    let mut p_prev = 0.0_f64;
    let mut ap_prev = 0.0_f64;
    for i in 0..n {
        let dc = d_in[i].clamp(-s_rail, s_rail);
        let r_raw = (dc * drv).clamp(-r_lim, r_lim);
        let diff = r_raw - alpha_demag * p_prev;
        let p_new = (r_raw - diff.clamp(-rho, rho)).clamp(-r_lim, r_lim);
        let ap = eval_alg_adaa1_odd_val_f64(p_prev, p_new);
        p_prev = p_new;
        if master_4x_box2 {
            h_quad[i] = 0.5 * (ap + ap_prev) - a_odd_raw[i];
            ap_prev = ap;
        } else {
            h_quad[i] = ap - a_odd_raw[i];
        }
    }
    h_quad
}

/// Builds all 5 `ShapeS` `Hysteretic-VarPro` basis columns `[d_al, a_odd, w_odd, a_even, h_quad]`
/// matching `eval::strip_bptt::forward` (`1x/2x` and `Master 4x Box2`).
pub fn build_shape_s_hysteretic_basis_columns(
    d_in: &[f64],
    drive: f64,
    hyst_rho: f64,
    sr_core_hz: f64,
    master_4x_box2: bool,
) -> [Vec<f64>; 5] {
    let [c0, c1, c2, c3] = build_shape_s_basis_columns(d_in, drive, master_4x_box2);
    let c4 = build_play_quadrature_column(d_in, drive, hyst_rho, sr_core_hz, master_4x_box2, &c1);
    [c0, c1, c2, c3, c4]
}

/// Evaluates `||B c - y||^2` directly from precomputed `5x5` Gram `g` and `rhs` `b`.
#[inline]
fn eval_quad_sse5(y_norm_sq: f64, g: &[[f64; 5]; 5], b: &[f64; 5], c: &[f64; 5]) -> f64 {
    let mut sse = y_norm_sq;
    for i in 0..5 {
        if c[i] == 0.0 {
            continue;
        }
        sse -= 2.0 * c[i] * b[i];
        for j in 0..5 {
            if c[j] != 0.0 {
                sse += c[i] * g[i][j] * c[j];
            }
        }
    }
    sse.max(0.0)
}

#[allow(clippy::too_many_arguments)]
fn solve_active_set_5x5(
    g_full: &[[f64; 5]; 5],
    b_pos: &[f64; 5],
    y_sq: f64,
    sse_lin_base: f64,
    ridge: f64,
    dropped_wf_col: bool,
    dropped_hyst_col: bool,
    hyst_rho_cand: f64,
    require_hyst: bool,
) -> (f64, HarmonicVarProLaneSeed) {
    let max_g_even = f64::from(MAX_SHAPE_S_G_EVEN);
    let max_eta = f64::from(MAX_SHAPE_S_HYST_ETA);
    let base_nonneg: &[usize] = if dropped_wf_col { &[0, 1] } else { &[0, 1, 2] };
    let n_masks = 1_usize << base_nonneg.len();
    let mut best_sse = f64::INFINITY;
    let mut best_seed = HarmonicVarProLaneSeed {
        dropped_wf_col,
        dropped_hyst_col,
        ..HarmonicVarProLaneSeed::default()
    };

    for &pol in &[1.0_f64, -1.0_f64] {
        let b = [
            pol * b_pos[0],
            pol * b_pos[1],
            pol * b_pos[2],
            pol * b_pos[3],
            pol * b_pos[4],
        ];
        for mask in 1..n_masks {
            let mut active = Vec::with_capacity(5);
            let mut has_odd = false;
            let mut has_nl = false;
            for (bit, &col_idx) in base_nonneg.iter().enumerate() {
                if (mask & (1 << bit)) != 0 {
                    active.push(col_idx);
                    if col_idx == 1 {
                        has_odd = true;
                        has_nl = true;
                    } else if col_idx == 2 {
                        has_nl = true;
                    }
                }
            }
            if require_hyst {
                if dropped_hyst_col || !has_odd {
                    continue;
                }
                active.push(4);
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
            let mut c = [0.0_f64; 5];
            let mut feasible = true;
            for (&col_i, &val) in active.iter().zip(&sol) {
                if col_i != 3 && val < -1.0e-12 {
                    feasible = false;
                    break;
                }
                c[col_i] = if col_i != 3 { val.max(0.0) } else { val };
            }
            if !feasible {
                continue;
            }
            let a_sum = c[0] + c[1] + c[2];
            if a_sum <= 1.0e-12 {
                continue;
            }
            let nl_sum = c[1] + c[2];
            let (lin_mix, wf_mix, g_even, hyst_rho, hyst_eta, c_clamped) =
                if nl_sum <= HARMONIC_VARPRO_NL_ACTIVE_FLOOR * a_sum {
                    (1.0, 0.0, 0.0, 0.0, 0.0, [a_sum, 0.0, 0.0, 0.0, 0.0])
                } else {
                    let lm = (c[0] / a_sum).clamp(0.0, 1.0);
                    let wm = (c[2] / nl_sum).clamp(0.0, 1.0);
                    let ge = (c[3] / nl_sum).clamp(-max_g_even, max_g_even);
                    let (hr, he, c4_cl) = if require_hyst && c[1] > 1.0e-12 && c[4] > 0.0 {
                        let eta = (c[4] / c[1]).clamp(0.0, max_eta);
                        if eta >= HARMONIC_VARPRO_HYST_MIN_ETA {
                            (hyst_rho_cand, eta, eta * c[1])
                        } else {
                            (0.0, 0.0, 0.0)
                        }
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    (lm, wm, ge, hr, he, [c[0], c[1], c[2], ge * nl_sum, c4_cl])
                };
            let sse = eval_quad_sse5(y_sq, g_full, &b, &c_clamped);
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
                    hyst_rho,
                    hyst_eta,
                    scale: pol * a_sum,
                    dropped_wf_col,
                    dropped_hyst_col,
                    residual_reduction_db: red_db,
                };
            }
        }
    }
    (best_sse, best_seed)
}

/// Solves exact `5x5` `Hysteretic-VarPro` (automatically dropping collinear `w_odd` or `h_quad`
/// below `1e-4 * ||a_odd||^2`) for one `ShapeS` lane, enforcing `c_0, c_1, c_2, c_4 >= 0` across
/// both target polarities and exact simplex + `Play-ADAA1` `(hyst_rho, hyst_eta)` recovery
/// (`ADR-0030`, `ref[dsp.op-n.polyadaa.linear-residual]`).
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
    let raw_cols = build_shape_s_basis_columns(&d_in[..n], drive, cfg.master_4x_box2);
    let mut cols = [
        raw_cols[0].clone(),
        raw_cols[1].clone(),
        raw_cols[2].clone(),
        raw_cols[3].clone(),
    ];
    let mut tgt = target[..n].to_vec();
    for col in &mut cols {
        hpf_and_center_in_place(col, sr_core, w0);
    }
    hpf_and_center_in_place(&mut tgt, sr_core, w0);

    let mut g_full = [[0.0_f64; 5]; 5];
    let mut b_pos = [0.0_f64; 5];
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

    // Rank guard: drop w_odd (col 2) when ||w_odd||^2 <= 1e-4 * ||a_odd||^2.
    let dropped_wf_col =
        g_full[2][2] <= HARMONIC_VARPRO_WF_RANK_FLOOR * g_full[1][1] || g_full[2][2] <= 1.0e-18;
    let dmax4 = g_full[0][0]
        .max(g_full[1][1])
        .max(g_full[2][2])
        .max(g_full[3][3]);
    let ridge = (dmax4 * cfg.ridge_rel.clamp(1.0e-12, 1.0e-2)).max(1.0e-14);

    // Baseline linear-only SSE (signed scalar multiple of delay-matched d_al).
    let lin_c0 = b_pos[0] / (g_full[0][0] + ridge);
    let sse_lin_base = eval_quad_sse5(y_sq, &g_full, &b_pos, &[lin_c0, 0.0, 0.0, 0.0, 0.0]);

    let (sse_memless, mut best_seed) = solve_active_set_5x5(
        &g_full,
        &b_pos,
        y_sq,
        sse_lin_base,
        ridge,
        dropped_wf_col,
        true,
        0.0,
        false,
    );

    // Probe 3 signal-scaled Play-ADAA1 backlash radii for the 5th quadrature loop column.
    let drv = drive.clamp(0.0, f64::from(MAX_SHAPE_S_DRIVE));
    let s_rail = f64::from(SHAPE_S_SAFETY_RAIL);
    let r_lim = f64::from(MAX_ALG_R);
    let mut r_peak = 0.0_f64;
    for &x in &d_in[w0..n] {
        r_peak = r_peak.max((x.clamp(-s_rail, s_rail) * drv).abs().min(r_lim));
    }
    let min_rho = f64::from(MIN_SHAPE_S_ACTIVE_HYST_RHO);
    let max_rho = (0.85 * r_peak).min(f64::from(MAX_SHAPE_S_HYST_RHO));
    if max_rho >= min_rho && g_full[1][1] > 1.0e-18 {
        let mut best_hyst_sse = sse_memless * HARMONIC_VARPRO_HYST_MAX_SSE_RATIO;
        let mut any_valid_hyst_col = false;
        for &frac in &HYST_RHO_PEAK_FRACS {
            let rho = (frac * r_peak).clamp(min_rho, max_rho);
            let mut h_col = build_play_quadrature_column(
                &d_in[..n],
                drive,
                rho,
                sr_core,
                cfg.master_4x_box2,
                &raw_cols[1],
            );
            hpf_and_center_in_place(&mut h_col, sr_core, w0);
            let mut g_trial = g_full;
            let mut b_trial = b_pos;
            let mut g44 = 0.0_f64;
            let mut b4 = 0.0_f64;
            let mut g04 = [0.0_f64; 4];
            for i in w0..n {
                let h = h_col[i];
                g44 += h * h;
                b4 += h * tgt[i];
                for r in 0..4 {
                    g04[r] += cols[r][i] * h;
                }
            }
            let h_perp_sq = g44 - (g04[1] * g04[1]) / g_full[1][1];
            let rank_floor = HARMONIC_VARPRO_WF_RANK_FLOOR * g_full[1][1];
            if g44 <= rank_floor || h_perp_sq <= rank_floor || g44 <= 1.0e-18 {
                continue;
            }
            any_valid_hyst_col = true;
            for r in 0..4 {
                g_trial[r][4] = g04[r];
                g_trial[4][r] = g04[r];
            }
            g_trial[4][4] = g44;
            b_trial[4] = b4;
            let ridge5 = (dmax4.max(g44) * cfg.ridge_rel.clamp(1.0e-12, 1.0e-2)).max(1.0e-14);
            let (sse5, cand5) = solve_active_set_5x5(
                &g_trial,
                &b_trial,
                y_sq,
                sse_lin_base,
                ridge5,
                dropped_wf_col,
                false,
                rho,
                true,
            );
            if cand5.hyst_eta >= HARMONIC_VARPRO_HYST_MIN_ETA && sse5 < best_hyst_sse {
                best_hyst_sse = sse5;
                best_seed = cand5;
            }
        }
        if !any_valid_hyst_col {
            best_seed.dropped_hyst_col = true;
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
            strip.stages_s[cell_idx].hyst_rho[l] = s.hyst_rho;
            strip.stages_s[cell_idx].hyst_eta[l] = s.hyst_eta;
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
        assert_eq!(seed_hi.hyst_eta, 0.0);
        assert!(
            (seed_hi.lin_mix - 0.10).abs() < 2.0e-2 && (seed_hi.g_even + 0.35).abs() < 3.0e-2,
            "unexpected high-drive 3x3 recovery: {seed_hi:?}"
        );
        assert_eq!(
            seed1.hyst_eta, 0.0,
            "memoryless target must keep hyst_eta=0"
        );
    }

    #[test]
    fn test_hysteretic_varpro_5x5_recovers_play_adaa1_loop_and_drops_collinear_rho() {
        let sr = 48_000.0;
        let n = 2_048_usize;
        let x = test_signal(n, sr);
        let cfg = HarmonicVarProConfig {
            sample_rate_core_hz: sr,
            warmup_frames: 64,
            master_4x_box2: false,
            ridge_rel: 1.0e-9,
        };

        // Synthesize true runtime Play-ADAA1 hysteretic ShapeS output via strip_bptt.
        let mut strip_gt = SonaV5StripF64::identity();
        strip_gt.w_in_mid = [1.0, 0.0, 0.0, 0.0];
        strip_gt.w_in_side = [1.0, 0.0, 0.0, 0.0];
        strip_gt.stages_s[0].drive[0] = 2.2;
        strip_gt.stages_s[0].lin_mix[0] = 0.15;
        strip_gt.stages_s[0].wf_mix[0] = 0.0;
        strip_gt.stages_s[0].g_even[0] = 0.25;
        strip_gt.stages_s[0].hyst_rho[0] = 0.45;
        strip_gt.stages_s[0].hyst_eta[0] = 0.55;
        let mut st = StripStateF64::default();
        let mut y_hyst = vec![0.0_f64; n];
        for t in 0..n {
            let _ = step_strip_forward_f64(
                &strip_gt,
                1.0,
                StripHighwayInF64::from_u_in([x[t], x[t]]),
                [[0.0; 4]; 2],
                sr,
                true,
                &mut st,
                None,
            );
            y_hyst[t] = st.s_d_prev[1][0][0];
        }

        let seed = solve_shape_s_harmonic_varpro_lane(&x, &y_hyst, 2.2, &cfg);
        assert!(!seed.dropped_hyst_col, "active Play loop must keep 5th col");
        assert!(
            seed.hyst_rho >= f64::from(MIN_SHAPE_S_ACTIVE_HYST_RHO)
                && seed.hyst_eta >= 0.25
                && seed.hyst_eta <= f64::from(MAX_SHAPE_S_HYST_ETA),
            "expected Play-ADAA1 hysteresis recovery, got {seed:?}"
        );
        assert!(seed.residual_reduction_db > 6.0);

        // Verify 5-column basis helper & degenerate zero/huge-rho drop.
        let cols5 = build_shape_s_hysteretic_basis_columns(&x, 2.2, 0.45, sr, true);
        assert!(cols5[4].iter().any(|&v| v.abs() > 1.0e-3));
        let cols_zero = build_shape_s_hysteretic_basis_columns(&x, 2.2, 0.0, sr, false);
        assert!(cols_zero[4].iter().all(|&v| v == 0.0));
        let tiny_x: Vec<f64> = x.iter().map(|&v| v * 1.0e-3).collect();
        let tiny_seed = solve_shape_s_harmonic_varpro_lane(&tiny_x, &tiny_x, 1.0, &cfg);
        assert!(tiny_seed.dropped_hyst_col && tiny_seed.hyst_eta == 0.0);
    }
}
