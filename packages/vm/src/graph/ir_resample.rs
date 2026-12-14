//! Standalone impulse-response resampling utilities (`GAIN_BOUNDED_FIRST_TAP_64_BITS`,
//! Kaiser-windowed polyphase sinc interpolation `beta = 8.6`, and DC-normalized Catmull-Rom
//! interpolation; `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `0 FDIV`, `0 FSQRT`,
//! `ref[dsp.zoh.cabinet-fir-onset]`, `ref[dsp.op-m.kautz.rate-convert]`).

#![forbid(unsafe_code)]

use crate::math::{
    ceil_f64, const_abs_f64, const_inv_factorial_f64, floor_f64, rcp_nr6_f64, rcp_signed_f64,
    round_half_away_f64, sqrt_f64,
};

/// Canonical Kaiser shape parameter `beta = 8.6` (`-90 dB` stopband attenuation).
pub const KAISER_BETA_F64: f64 = 8.6;

/// Half-width in `48 kHz` reference samples (`M = 12` taps on each side of the fractional cursor).
pub const KAISER_HALF_WIDTH_F64: f64 = 12.0;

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

/// Canonical `64`-tap gain-bounded fractional first-tap prototype (`44.1 kHz` reference) for
/// sub-`48 kHz` difference synthesis (`ref[dsp.zoh.cabinet-fir-onset]`).
pub const GAIN_BOUNDED_FIRST_TAP_64_BITS: [u32; 64] = [
    0x3d6c_9268,
    0x3f83_725f,
    0xbdf0_a4f1,
    0x3dad_b502,
    0xbd9d_a17d,
    0x3d95_380c,
    0xbd94_9c5f,
    0x3d91_792e,
    0xbd91_ce40,
    0x3d8d_d068,
    0xbd8b_eae0,
    0x3d85_3dac,
    0xbd80_189f,
    0x3d6c_7fa0,
    0xbd5b_a083,
    0x3d42_31cb,
    0xbd2b_f99b,
    0x3d0e_88f9,
    0xbcea_4a93,
    0x3cac_58c1,
    0xbc71_4876,
    0x3bf4_c5f0,
    0xbae2_2743,
    0xbb96_2d07,
    0x3c16_34d0,
    0xbc65_add4,
    0x3c8b_7e54,
    0xbca4_d3dc,
    0x3caf_0e76,
    0xbcb9_82b1,
    0x3cb5_d3c2,
    0xbcb2_e27a,
    0x3ca3_932b,
    0xbc96_3f77,
    0x3c7d_c51e,
    0xbc56_5369,
    0x3c1f_d21c,
    0xbbe7_f768,
    0x3b77_5394,
    0xbaa9_8a21,
    0xbacf_4513,
    0x3b66_e3c0,
    0xbbba_af04,
    0x3be2_53a0,
    0xbc07_70ed,
    0x3c0e_a839,
    0xbc18_1cd3,
    0x3c14_420d,
    0xbc13_3bf5,
    0x3c07_4843,
    0xbbfe_526f,
    0x3bdd_6c26,
    0xbbc6_2d29,
    0x3ba3_1dc4,
    0xbb8b_1039,
    0x3b56_8017,
    0xbb2d_823b,
    0x3af6_3e3f,
    0xbaba_d495,
    0x3a6a_e4c8,
    0xba23_1f37,
    0x39a6_0fed,
    0xb943_301a,
    0x386d_c990,
];

const _: () = assert!(INV_M_SQ[1] == 1.0 && INV_M_SQ[2] == 0.25);
const _: () = assert!(KAISER_INV_I0_BETA_F64 > 0.0 && KAISER_INV_I0_BETA_F64 < 0.002);
const _: () = assert!(GAIN_BOUNDED_FIRST_TAP_64_BITS[0] == 0x3d6c_9268);
const _: () = assert!(GAIN_BOUNDED_FIRST_TAP_64_BITS[63] == 0x386d_c990);

/// Modified Bessel function of the first kind `I_0(z)` (`28`-term power series, `0 FDIV`).
#[inline]
#[must_use]
pub fn kaiser_i0_f64(z: f64) -> f64 {
    const_kaiser_i0_f64(z)
}

/// Normalized `sinc(x) = sin(pi * x) / (pi * x)` evaluated via range reduction and `0 FDIV`.
#[inline]
#[must_use]
pub fn sinc_f64(x: f64) -> f64 {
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
#[must_use]
pub fn kaiser_window_f64(delta: f64) -> f64 {
    let norm_sq = delta * delta * KAISER_INV_HALF_WIDTH_SQ_F64;
    if norm_sq >= 1.0 {
        return 0.0;
    }
    let rad = sqrt_f64((1.0 - norm_sq).max(0.0));
    kaiser_i0_f64(KAISER_BETA_F64 * rad) * KAISER_INV_I0_BETA_F64
}

/// Synthesizes resampled impulse taps from `48 kHz` taps via Kaiser-windowed polyphase sinc
/// interpolation (`beta = 8.6`) with DC-gain normalization (`0 FDIV`, `0 FSQRT`).
pub fn synthesize_kaiser_polyphase_dc_norm(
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

/// DC-normalized Catmull-Rom cubic Hermite impulse resampler (`0 FDIV`, `0 FSQRT`).
pub fn resample_catmull_rom_dc_norm(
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
    let max_idx = (in_len - 1) as isize;
    let mut s_out = 0.0_f64;
    for (n, dst) in dense_out.iter_mut().take(out_len).enumerate() {
        let u = (n as f64) * rho_vm;
        let u_floor = floor_f64(u);
        let i_floor = u_floor as isize;
        let a = (u - u_floor) as f32;
        let a2 = a * a;
        let a3 = a2 * a;
        let mut acc = 0.0_f64;
        for (k, wk) in [
            (-1_isize, -0.5 * a3 + a2 - 0.5 * a),
            (0, 1.5 * a3 - 2.5 * a2 + 1.0),
            (1, -1.5 * a3 + 2.0 * a2 + 0.5 * a),
            (2, 0.5 * a3 - 0.5 * a2),
        ] {
            acc += f64::from(wk) * f64::from(b_in[(i_floor + k).clamp(0, max_idx) as usize]);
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

/// Builds the `63`-tap sub-`48 kHz` first-tap difference kernel scaled by
/// `lambda = (48_000.0 - fs_vm) / 3_900.0` (`0-ULP` unit DC preservation).
#[must_use]
pub fn build_sub48k_first_tap_diff(fs_vm: f64) -> [f32; 63] {
    let lambda = ((48_000.0 - fs_vm) * (1.0 / 3_900.0)).clamp(0.0, 1.0);
    let mut out = [0.0_f32; 63];
    let mut acc = f64::from(f32::from_bits(GAIN_BOUNDED_FIRST_TAP_64_BITS[0]));
    out[0] = (lambda * acc) as f32;
    for j in 1..63 {
        acc += f64::from(f32::from_bits(GAIN_BOUNDED_FIRST_TAP_64_BITS[j]));
        out[j] = (lambda * (acc - 1.0)) as f32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// verify[dsp.zoh.cabinet-fir-onset]
    #[test]
    fn test_standalone_impulse_resampling_dc_norm_and_nyquist_rejection() {
        let sum_f32: f32 = GAIN_BOUNDED_FIRST_TAP_64_BITS
            .iter()
            .fold(0.0_f32, |acc, &w| acc + f32::from_bits(w));
        assert_eq!(sum_f32.to_bits(), 0x3f80_0002);
        assert_eq!(sinc_f64(0.0), 1.0);
        assert_eq!(kaiser_window_f64(KAISER_HALF_WIDTH_F64), 0.0);

        let mut b_in = [0.0_f32; 32];
        (b_in[12], b_in[13], b_in[14]) = (0.25, 0.50, 0.25);
        let mut out_96 = [0.0_f32; 64];
        synthesize_kaiser_polyphase_dc_norm(&b_in, 0.5, 64, &mut out_96);

        let dc_sum: f64 = out_96.iter().map(|&v| f64::from(v)).sum();
        let nyq_sum: f64 = out_96
            .iter()
            .enumerate()
            .map(|(n, &v)| {
                if (n & 1) == 0 {
                    f64::from(v)
                } else {
                    -f64::from(v)
                }
            })
            .sum();
        assert!((dc_sum - 1.0).abs() < 1.0e-5, "dc_sum={dc_sum}");
        assert!(nyq_sum.abs() < 1.0e-4, "nyq_sum={nyq_sum}");

        let mut out_cr = [0.0_f32; 64];
        resample_catmull_rom_dc_norm(&b_in, 0.5, 64, &mut out_cr);
        let cr_dc: f64 = out_cr.iter().map(|&v| f64::from(v)).sum();
        assert!((cr_dc - 1.0).abs() < 1.0e-5, "cr_dc={cr_dc}");

        let diff_44k = build_sub48k_first_tap_diff(44_100.0);
        assert!(diff_44k[0] > 0.0 && diff_44k.iter().all(|v| v.is_finite()));
        let diff_48k = build_sub48k_first_tap_diff(48_000.0);
        assert_eq!(diff_48k, [0.0; 63]);
    }
}
