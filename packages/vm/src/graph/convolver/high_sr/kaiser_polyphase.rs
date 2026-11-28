//! Cold-load Kaiser-windowed polyphase sinc FIR synthesis (`beta = 8.6`) for
//! `48,000 < f_{s,vm} <= 192,000 Hz` without zero-stuffing (`ref[dsp.zoh.cabinet-fir-onset]`,
//! `ref[dsp.op-m.kautz.rate-convert]`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use crate::math::{
    ceil_f64, const_abs_f64, const_inv_factorial_f64, floor_f64, rcp_nr6_f64, rcp_signed_f64,
    round_half_away_f64, sqrt_f64,
};

/// Canonical Kaiser shape parameter `beta = 8.6` (`-90 dB` stopband attenuation).
pub(super) const KAISER_BETA_F64: f64 = 8.6;

/// Half-width in `48 kHz` input samples (`M = 12` taps on each side of the fractional cursor).
pub(super) const KAISER_HALF_WIDTH_F64: f64 = 12.0;

const KAISER_INV_HALF_WIDTH_SQ_F64: f64 = 1.0 / (KAISER_HALF_WIDTH_F64 * KAISER_HALF_WIDTH_F64);
const DC_NORM_MIN_SUM: f64 = 1.0e-9;

const INV_SIN_3: f64 = const_inv_factorial_f64(3);
const INV_SIN_5: f64 = const_inv_factorial_f64(5);
const INV_SIN_7: f64 = const_inv_factorial_f64(7);
const INV_SIN_9: f64 = const_inv_factorial_f64(9);
const INV_SIN_11: f64 = const_inv_factorial_f64(11);

const fn build_inv_m_sq() -> [f64; 29] {
    let mut out = [0.0_f64; 29];
    let mut m = 1_usize;
    while m <= 28 {
        out[m] = 1.0 / ((m * m) as f64);
        m += 1;
    }
    out
}

/// Compile-time reciprocals `1 / (m * m)` (`m in 1..=28`) eliminating division inside `I_0(z)`.
const INV_M_SQ: [f64; 29] = build_inv_m_sq();

const fn const_kaiser_i0_f64(z: f64) -> f64 {
    let h2 = 0.25 * z * z;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    let mut m = 1_usize;
    while m <= 28 {
        term *= h2 * INV_M_SQ[m];
        sum += term;
        m += 1;
    }
    sum
}

const KAISER_INV_I0_BETA_F64: f64 = 1.0 / const_kaiser_i0_f64(KAISER_BETA_F64);

const _: () = assert!(INV_M_SQ[1] == 1.0 && INV_M_SQ[2] == 0.25);
const _: () = assert!(KAISER_INV_I0_BETA_F64 > 0.0 && KAISER_INV_I0_BETA_F64 < 0.002);

/// Modified Bessel function of the first kind `I_0(z)` (`28`-term power series, `0 FDIV`).
#[inline]
pub(super) fn kaiser_i0_f64(z: f64) -> f64 {
    const_kaiser_i0_f64(z)
}

/// Normalized `sinc(x) = sin(pi * x) / (pi * x)` evaluated via range reduction and `0 FDIV`.
#[inline]
pub(super) fn sinc_f64(x: f64) -> f64 {
    if const_abs_f64(x) < 1.0e-12 {
        return 1.0;
    }
    let k = round_half_away_f64(x);
    let k_int = k as i64;
    let u = core::f64::consts::PI * (x - k);
    let u2 = u * u;
    let sin_u = u
        * (1.0
            - u2 * (INV_SIN_3
                - u2 * (INV_SIN_5 - u2 * (INV_SIN_7 - u2 * (INV_SIN_9 - u2 * INV_SIN_11)))));
    let sign = if (k_int & 1) == 0 { 1.0 } else { -1.0 };
    (sign * sin_u) * rcp_signed_f64(core::f64::consts::PI * x)
}

/// Evaluates normalized Kaiser window `w_beta(d) = I_0(beta * sqrt(1 - (d/M)^2)) / I_0(beta)`.
#[inline]
pub(super) fn kaiser_window_f64(delta: f64) -> f64 {
    let norm_sq = delta * delta * KAISER_INV_HALF_WIDTH_SQ_F64;
    if norm_sq >= 1.0 {
        return 0.0;
    }
    let rad = sqrt_f64((1.0 - norm_sq).max(0.0));
    kaiser_i0_f64(KAISER_BETA_F64 * rad) * KAISER_INV_I0_BETA_F64
}

/// Synthesizes high-SR early-FIR taps (`48,000 < f_{s,vm} <= 192,000 Hz`) from canonical `48 kHz`
/// taps via Kaiser-windowed polyphase sinc interpolation (`beta = 8.6`) with DC normalization.
pub(super) fn synthesize_kaiser_polyphase_dc_norm(
    b_in: &[f32],
    rho_vm: f64,
    out_len: usize,
    dense_out: &mut [f32],
) {
    let in_len = b_in.len();
    if in_len == 0 || out_len == 0 {
        return;
    }
    let mut s_in = 0.0_f64;
    for &t in b_in {
        s_in += f64::from(t);
    }
    let max_m = (in_len - 1) as isize;
    let mut s_out = 0.0_f64;
    for (n, dst) in dense_out.iter_mut().take(out_len).enumerate() {
        let center = (n as f64) * rho_vm;
        let m_lo = (ceil_f64(center - KAISER_HALF_WIDTH_F64) as isize).max(0);
        let m_hi = (floor_f64(center + KAISER_HALF_WIDTH_F64) as isize).min(max_m);
        let mut acc = 0.0_f64;
        if m_lo <= m_hi {
            for m in m_lo..=m_hi {
                let d = center - (m as f64);
                let w = sinc_f64(d) * kaiser_window_f64(d);
                acc += f64::from(b_in[m as usize]) * w;
            }
        }
        let val = rho_vm * acc;
        s_out += val;
        *dst = val as f32;
    }

    if const_abs_f64(s_out) > DC_NORM_MIN_SUM && const_abs_f64(s_in) > DC_NORM_MIN_SUM {
        let sign_s_out = if s_out >= 0.0 { 1.0 } else { -1.0 };
        let m_dc = s_in * sign_s_out * rcp_nr6_f64(const_abs_f64(s_out));
        for dst in dense_out.iter_mut().take(out_len) {
            *dst = (m_dc * f64::from(*dst)) as f32;
        }
    }
}
