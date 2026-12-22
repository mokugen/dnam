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

mod basis;

use dnam_kernels::{
    MAX_ALG_R, MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_G_EVEN, MAX_SHAPE_S_HYST_ETA, MAX_SHAPE_S_HYST_RHO,
    MIN_SHAPE_S_ACTIVE_HYST_RHO, SHAPE_S_SAFETY_RAIL,
};

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::solver::eval::strip_bptt::{
    PreparedStripF64, StripFwdTapSink, StripHighwayInF64, StripStateF64,
    step_strip_forward_prepared_f64,
};
use crate::solver::model::{SonaV5StripF64, StereoTrainingPairs};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use basis::{build_play_quadrature_column, hilbert_quadrature_centered, hpf_and_center_in_place};
pub use basis::{build_shape_s_basis_columns, build_shape_s_hysteretic_basis_columns};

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

/// Maximum memoryless residual fraction (`sse_memless / y_sq <= 0.85`) required before probing
/// `Play-ADAA1` hysteresis, rejecting misaligned noise floors.
const HARMONIC_VARPRO_HYST_MAX_MEMLESS_NORM_SSE: f64 = 0.85;

/// Maximum memoryless-over-linear SSE ratio (`sse_memless <= 0.90 * sse_lin_base`) required so
/// pure-LTI linear phase shifts/delays never trigger nonlinear magnetic hysteresis.
const HARMONIC_VARPRO_HYST_MAX_NL_OVER_LIN_RATIO: f64 = 0.90;

/// Maximum 5-column residual fraction (`sse5 / y_sq <= 0.50`, i.e. `R^2 >= 0.50`) required to arm
/// `Play-ADAA1` hysteresis over memoryless and Hilbert linear-phase baselines.
const HARMONIC_VARPRO_HYST_MAX_TOTAL_NORM_SSE: f64 = 0.50;

/// Maximum unconstrained quadrature-to-odd ratio `c_4 / c_1` permitted for physical `Play-ADAA1`
/// hysteresis (rejecting near-zero `c_1` singularities that slam `hyst_eta` against its ceiling).
const HARMONIC_VARPRO_HYST_MAX_RAW_ETA: f64 = 1.25;

/// Normalized `r_peak` fractions probed for `Play-ADAA1` backlash radius `hyst_rho`.
const HYST_RHO_PEAK_FRACS: [f64; 3] = [0.18, 0.40, 0.68];

const _: () = {
    assert!(HARMONIC_VARPRO_HPF_HZ >= 10.0 && HARMONIC_VARPRO_HPF_HZ <= 40.0);
    assert!(HARMONIC_VARPRO_WF_RANK_FLOOR > 0.0 && HARMONIC_VARPRO_WF_RANK_FLOOR <= 1.0e-2);
    assert!(HARMONIC_VARPRO_NL_ACTIVE_FLOOR > 0.0 && HARMONIC_VARPRO_NL_ACTIVE_FLOOR <= 1.0e-2);
    assert!(HARMONIC_VARPRO_HYST_MAX_SSE_RATIO > 0.5 && HARMONIC_VARPRO_HYST_MAX_SSE_RATIO < 1.0);
    assert!(HARMONIC_VARPRO_HYST_MIN_ETA > 0.0 && HARMONIC_VARPRO_HYST_MIN_ETA <= 0.2);
    assert!(HARMONIC_VARPRO_HYST_MAX_TOTAL_NORM_SSE < HARMONIC_VARPRO_HYST_MAX_MEMLESS_NORM_SSE);
    assert!(
        HARMONIC_VARPRO_HYST_MAX_NL_OVER_LIN_RATIO > 0.5
            && HARMONIC_VARPRO_HYST_MAX_NL_OVER_LIN_RATIO < 1.0
    );
    assert!(HARMONIC_VARPRO_HYST_MAX_RAW_ETA > MAX_SHAPE_S_HYST_ETA as f64);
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

/// Evaluates unconstrained least-squares SSE of `[cols[0..4], quad_col]` (`quad_col` being the
/// broadband `90°` Hilbert transform of `d_al` or `a_odd`) to distinguish true rate-independent
/// `Play-ADAA1` magnetic hysteresis from linear phase shifts, PDC offsets, or post-clip LPF lag.
#[allow(clippy::too_many_arguments)]
fn eval_quadrature_null_sse(
    cols: &[Vec<f64>; 4],
    quad_col: &[f64],
    tgt: &[f64],
    w0: usize,
    n: usize,
    g_full: &[[f64; 5]; 5],
    b_pos: &[f64; 5],
    y_sq: f64,
    dmax4: f64,
    ridge_rel: f64,
    dropped_wf_col: bool,
) -> f64 {
    let mut g_q = *g_full;
    let mut b_q = *b_pos;
    let mut g44 = 0.0_f64;
    let mut b4 = 0.0_f64;
    let mut g04 = [0.0_f64; 4];
    for i in w0..n {
        let v = quad_col[i];
        g44 += v * v;
        b4 += v * tgt[i];
        for r in 0..4 {
            g04[r] += cols[r][i] * v;
        }
    }
    if g44 <= 1.0e-18 {
        return y_sq;
    }
    for r in 0..4 {
        g_q[r][4] = g04[r];
        g_q[4][r] = g04[r];
    }
    g_q[4][4] = g44;
    b_q[4] = b4;
    let active: &[usize] = if dropped_wf_col {
        &[0, 1, 3, 4]
    } else {
        &[0, 1, 2, 3, 4]
    };
    let dim = active.len();
    let mut g_sub = vec![0.0_f64; uplo_u_packed_len(dim)];
    let mut b_sub = vec![0.0_f64; dim];
    for (ci, &col_i) in active.iter().enumerate() {
        b_sub[ci] = b_q[col_i];
        let off = uplo_u_index(0, ci);
        for (ri, &row_i) in active.iter().enumerate().take(ci + 1) {
            g_sub[off + ri] = g_q[row_i][col_i];
        }
    }
    let ridge = (dmax4.max(g44) * ridge_rel.clamp(1.0e-12, 1.0e-2)).max(1.0e-14);
    let Ok(sol) = solve_uplo_u_cholesky(&g_sub, &b_sub, ridge) else {
        return y_sq;
    };
    let mut c = [0.0_f64; 5];
    for (&col_i, &val) in active.iter().zip(&sol) {
        c[col_i] = val;
    }
    eval_quad_sse5(y_sq, &g_q, &b_q, &c)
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
                        let raw_eta = c[4] / c[1];
                        let eta = raw_eta.clamp(0.0, max_eta);
                        if eta >= HARMONIC_VARPRO_HYST_MIN_ETA
                            && raw_eta <= HARMONIC_VARPRO_HYST_MAX_RAW_ETA
                        {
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
    if max_rho >= min_rho
        && g_full[1][1] > 1.0e-18
        && sse_memless <= HARMONIC_VARPRO_HYST_MAX_MEMLESS_NORM_SSE * y_sq
        && sse_memless <= HARMONIC_VARPRO_HYST_MAX_NL_OVER_LIN_RATIO * sse_lin_base
    {
        // Broadband `90°` Hilbert quadrature null-hypothesis baseline (`H[d_al]`, `H[a_odd]`):
        // true rate-independent `Play-ADAA1` magnetic hysteresis must beat linear phase shifts
        // and post-clip LPF lag by >= 5% (`HARMONIC_VARPRO_HYST_MAX_SSE_RATIO`).
        let x_hilb = hilbert_quadrature_centered(&cols[0], w0);
        let a_hilb = hilbert_quadrature_centered(&cols[1], w0);
        let sse_x_hilb = eval_quadrature_null_sse(
            &cols,
            &x_hilb,
            &tgt,
            w0,
            n,
            &g_full,
            &b_pos,
            y_sq,
            dmax4,
            cfg.ridge_rel,
            dropped_wf_col,
        );
        let sse_a_hilb = eval_quadrature_null_sse(
            &cols,
            &a_hilb,
            &tgt,
            w0,
            n,
            &g_full,
            &b_pos,
            y_sq,
            dmax4,
            cfg.ridge_rel,
            dropped_wf_col,
        );
        let sse_null = sse_memless.min(sse_x_hilb).min(sse_a_hilb);
        let mut best_hyst_sse = (sse_null * HARMONIC_VARPRO_HYST_MAX_SSE_RATIO)
            .min(HARMONIC_VARPRO_HYST_MAX_TOTAL_NORM_SSE * y_sq);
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

    let f_s_core = cfg.sample_rate_core_hz.max(8_000.0);
    let prep = PreparedStripF64::new(strip, f_s_core);
    for t in 0..n {
        let _ = step_strip_forward_prepared_f64(
            strip,
            &prep,
            1.0,
            StripHighwayInF64::from_u_in([dry_l[t], dry_r[t]]),
            [[0.0; 4]; 2],
            mono_input,
            &mut state,
            None,
            StripFwdTapSink::None,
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

    use crate::solver::eval::strip_bptt::{
        StripMasterBox2F64, step_strip_forward_f64, step_strip_forward_with_mode_f64,
    };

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

        // Unaligned 20-sample PDC-delayed pure LTI echo must never false-trigger hysteresis.
        let mut delayed_lti = vec![0.0_f64; n];
        for i in 20..n {
            delayed_lti[i] = 0.55 * x[i - 20] + if i >= 60 { 0.10 * x[i - 60] } else { 0.0 };
        }
        let lti_seed = solve_shape_s_harmonic_varpro_lane(&x, &delayed_lti, 2.2, &cfg);
        assert_eq!(lti_seed.hyst_eta, 0.0);
        assert_eq!(lti_seed.hyst_rho, 0.0);

        // Memoryless overdrive followed by 1-pole 2.4 kHz post-LPF must never false-trigger hysteresis.
        let a_lp = (-TAU * 2_400.0 / sr).exp();
        let mut lp_y = 0.0_f64;
        let mut od_lpf = vec![0.0_f64; n];
        for i in 0..n {
            let nl = (2.2 * x[i]).tanh() * 0.65;
            lp_y = (1.0 - a_lp) * nl + a_lp * lp_y;
            od_lpf[i] = lp_y;
        }
        let od_seed = solve_shape_s_harmonic_varpro_lane(&x, &od_lpf, 2.2, &cfg);
        assert_eq!(od_seed.hyst_eta, 0.0);
        assert_eq!(od_seed.hyst_rho, 0.0);
    }
}
