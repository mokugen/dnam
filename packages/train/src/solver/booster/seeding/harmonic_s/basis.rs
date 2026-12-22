//! Stateless `ShapeS` (`AlgADAA1(0.5)`, $C^2$ wavefolder, and demagnetized `Play-ADAA1`
//! quadrature loop) basis-column generators, zero-step-transient `20 Hz` HPF AC-coupling, and
//! broadband `90°` Hilbert quadrature helpers for `5x5` `Hysteretic-VarPro` (`ADR-0030`,
//! `ref[dsp.op-n.polyadaa.linear-residual]`).

use core::f64::consts::PI;

use dnam_kernels::{
    MAX_ALG_R, MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_HYST_RHO, MIN_SHAPE_S_ACTIVE_HYST_RHO,
    SHAPE_S_DEMAG_TAU_SEC, SHAPE_S_SAFETY_RAIL,
};

use crate::losses::fft::Radix2FftPlan;

use super::HARMONIC_VARPRO_HPF_HZ;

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
pub(super) fn hpf_and_center_in_place(buf: &mut [f64], sr_core: f64, warmup: usize) {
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

/// Computes the exact broadband `90°` Hilbert quadrature transform of `col[w0..]` in `< 0.05 ms`
/// via `Radix2FftPlan` (`-j * sgn(w)`), centered on `w0..`, serving as the linear phase-shift
/// null-hypothesis baseline against rate-independent `Play-ADAA1` magnetic hysteresis.
pub(super) fn hilbert_quadrature_centered(col: &[f64], w0: usize) -> Vec<f64> {
    let n = col.len();
    let mut out = vec![0.0_f64; n];
    if n <= w0 + 4 {
        return out;
    }
    let len = n - w0;
    let n_fft = len.next_power_of_two().max(16);
    let Ok(plan) = Radix2FftPlan::new(n_fft) else {
        return out;
    };
    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    let mean = col[w0..n].iter().sum::<f64>() / (len as f64);
    for i in 0..len {
        re[i] = col[w0 + i] - mean;
    }
    plan.fft_in_place(&mut re, &mut im);
    let half = n_fft / 2;
    re[0] = 0.0;
    im[0] = 0.0;
    re[half] = 0.0;
    im[half] = 0.0;
    for k in 1..half {
        let (rp, ip) = (re[k], im[k]);
        re[k] = ip;
        im[k] = -rp;
        let kn = n_fft - k;
        let (rn, in_) = (re[kn], im[kn]);
        re[kn] = -in_;
        im[kn] = rn;
    }
    plan.ifft_in_place(&mut re, &mut im);
    let out_mean = re[..len].iter().sum::<f64>() / (len as f64);
    for i in 0..len {
        out[w0 + i] = re[i] - out_mean;
    }
    out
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
pub(super) fn build_play_quadrature_column(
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
