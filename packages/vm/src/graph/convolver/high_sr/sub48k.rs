//! Sub-`48 kHz` (`Case (b)`: `44,100 <= f_{s,vm} < 48,000 Hz`) `64`-tap bounded first-tap
//! difference prototype and DC-normalized Catmull-Rom FIR resampler
//! (`ref[dsp.zoh.cabinet-fir-onset]`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use crate::math::{const_abs_f64, floor_f64, rcp_nr6_f64};

const DC_NORM_MIN_SUM: f64 = 1.0e-9;

/// Canonical `64`-tap gain-bounded fractional first-tap prototype (`44.1 kHz` reference) for
/// `Case (b)` live `1×` difference synthesis (`ref[dsp.zoh.cabinet-fir-onset]`).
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

const _: () = assert!(GAIN_BOUNDED_FIRST_TAP_64_BITS[0] == 0x3d6c_9268);
const _: () = assert!(GAIN_BOUNDED_FIRST_TAP_64_BITS[63] == 0x386d_c990);

/// DC-normalized Catmull-Rom FIR resampler (`Case (b)` tail and `> 192 kHz` fallback).
#[inline]
pub(super) fn resample_catmull_rom_dc_norm(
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

/// Evaluates the `Case (b)` `64`-tap bounded first-tap difference branch `y_{tap1}[n]`.
#[inline(always)]
pub(super) fn eval_tap1_diff(hist: &[f32], base: usize, tap1_diff: &[f32; 63]) -> f32 {
    let mut y = hist[base - 1];
    for j in 0..63 {
        y += tap1_diff[j] * (hist[base - j] - hist[base - j - 1]);
    }
    y
}
