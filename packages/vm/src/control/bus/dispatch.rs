//! Control stride derivation (`K_ctrl(44.1k) = 16`, 4-frame aligned), micro-ramp chunk math,
//! un-ramped Kautz/Psi slot classification, and legacy `W_ctrl` fallback (`#![no_std]`,
//! `#![forbid(unsafe_code)]`, deterministic `GRA`, zero `CEXT`).

#![forbid(unsafe_code)]

use crate::math::{MathBackend, SimdVec4, rcp_nr6_f64, round_f64};

/// Number of base `stage_targets` slots (`slot 31` carries `L` stereo AM delta).
pub const STAGE_TARGET_SLOTS: usize = 32;
/// Default `48 kHz` anti-zipper reference pole (`1.0 / 16.0`).
pub const DEFAULT_ANTI_ZIPPER_POLE: f32 = 0.0625;
/// Threshold below which wire `anti_zipper_ramp_scale` falls back to [`DEFAULT_ANTI_ZIPPER_POLE`].
pub const ANTI_ZIPPER_SNAP_EPS: f32 = 1.0e-7;

/// Number of `4`-frame microchunks per `44.1 / 48 kHz` control window (`16 / 4 = 4`).
pub const MICRO_RAMP_FRAMES: u32 = 4;

/// Computes $K_{\text{ctrl}}(f_{s,\text{vm}}) = 4 \cdot \max(2, \mathrm{round}(f_{s,\text{vm}} / 12\,000.0))$
/// (`44.1k => 16`, `48k => 16`, `88.2k => 28`, `96k => 32`, `192k => 64`, `0 FDIV`).
#[inline]
#[must_use]
pub fn control_stride_for_rate(sample_rate_hz: f32) -> u32 {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return 16;
    }
    let blocks = round_f64(f64::from(sample_rate_hz) * rcp_nr6_f64(12_000.0)) as i64;
    let clamped_blocks = if blocks < 2 { 2 } else { blocks as u32 };
    MICRO_RAMP_FRAMES * clamped_blocks
}

/// Computes the dimensionless control-tick duration ratio
/// $\rho_{\text{ctrl}} = (K_{\text{ctrl}}(f_s) / f_s) / (K_{\text{ctrl}}(f_{\text{ref}}) / f_{\text{ref}})$ (`0 FDIV`).
#[inline]
#[must_use]
pub fn control_tick_ratio(sample_rate_hz: f32, ref_sample_rate_hz: f32) -> f64 {
    let fs = if sample_rate_hz.is_finite() && sample_rate_hz > 1.0 {
        f64::from(sample_rate_hz)
    } else {
        48_000.0
    };
    let fs_ref = if ref_sample_rate_hz.is_finite() && ref_sample_rate_hz > 1.0 {
        f64::from(ref_sample_rate_hz)
    } else {
        48_000.0
    };
    let k_host = f64::from(control_stride_for_rate(fs as f32));
    let k_ref = f64::from(control_stride_for_rate(fs_ref as f32));
    (k_host * fs_ref) * rcp_nr6_f64(fs * k_ref)
}

/// Returns `true` iff `slot` is an un-ramped Kautz/Psi recursive target (`{10, 11, 14}`).
#[inline(always)]
#[must_use]
pub const fn is_unramped_kautz_or_psi_slot(slot: usize) -> bool {
    slot == 10 || slot == 11 || slot == 14
}

/// Computes 4-frame aligned micro-ramp chunk step $\alpha_{\text{chunk}} = \mathrm{clamp}(4.0 / K_{\text{ctrl}}, 0.0, 1.0)$
/// (`0.25` at `44.1 / 48 kHz`, `0 FDIV`).
#[inline]
#[must_use]
pub fn micro_ramp_alpha_chunk(ctrl_stride: u32) -> f32 {
    if ctrl_stride <= MICRO_RAMP_FRAMES {
        return 1.0;
    }
    let alpha = (f64::from(MICRO_RAMP_FRAMES) * rcp_nr6_f64(f64::from(ctrl_stride))) as f32;
    alpha.clamp(0.0, 1.0)
}

#[inline(always)]
fn any_nonzero_f32_4(v: &[f32; 4]) -> bool {
    v[0] != 0.0 || v[1] != 0.0 || v[2] != 0.0 || v[3] != 0.0
}

/// Legacy `W_ctrl` fallback dynamic input vectors (`q0..q3`, `qu`) when no `GRA` weights are active.
pub(crate) struct LegacyDispatchInputs<'a> {
    pub q16_head: &'a [f32; 4],
    pub q16_basis: &'a [f32; 4],
    pub q16_lfo: &'a [f32; 4],
    pub q16_env: &'a [f32; 4],
    pub qu: &'a [f32; 4],
    pub is_ultra: bool,
}

/// Evaluates legacy `16x16` `W_ctrl` (+ optional `Ultra` `16x4`) into `stage_targets[0..16]`,
/// clearing `[16..32]` cleanly (zero `CEXT` matrices).
#[inline(always)]
pub(crate) fn eval_legacy_w_ctrl_32_inline<B: MathBackend>(
    inputs: LegacyDispatchInputs<'_>,
    w_ctrl: &[[f32; 16]; 16],
    w_ctrl_ultra: &[[f32; 4]; 16],
    stage_targets: &mut [f32; STAGE_TARGET_SLOTS],
) {
    let q0 = B::Vec4::load(inputs.q16_head);
    let q1 = B::Vec4::load(inputs.q16_basis);
    let q2 = B::Vec4::load(inputs.q16_lfo);
    let q3 = B::Vec4::load(inputs.q16_env);
    let v_qu = B::Vec4::load(inputs.qu);
    let q01_active = any_nonzero_f32_4(inputs.q16_head) || any_nonzero_f32_4(inputs.q16_basis);
    let qu_active = inputs.is_ultra && any_nonzero_f32_4(inputs.qu);

    for r in 0..16 {
        let row = &w_ctrl[r];
        let mut acc = B::Vec4::load(&[row[8], row[9], row[10], row[11]])
            .mul(q2)
            .fma(B::Vec4::load(&[row[12], row[13], row[14], row[15]]), q3);
        if q01_active {
            acc = acc
                .fma(B::Vec4::load(&[row[0], row[1], row[2], row[3]]), q0)
                .fma(B::Vec4::load(&[row[4], row[5], row[6], row[7]]), q1);
        }
        if qu_active {
            acc = acc.fma(B::Vec4::load(&w_ctrl_ultra[r]), v_qu);
        }
        stage_targets[r] = acc.horizontal_sum();
    }
    stage_targets[16..32].fill(0.0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::bus::state::{
        GraRampBank, RAMP_OFF_G_EDGE, RAMP_OFF_OP_T_Q, RAMP_OFF_SLOT31_R,
    };
    use crate::math::ScalarBackend;

    /// verify[dsp.ctrl.dispatch.matrix]
    /// verify[dsp.ctrl.dispatch.micro-ramp]
    /// verify[dsp.zoh.ctrl-stride]
    #[test]
    fn test_control_stride_4_frame_aligned_and_71_target_micro_ramp() {
        assert_eq!(control_stride_for_rate(44_100.0), 16);
        assert_eq!(control_stride_for_rate(48_000.0), 16);
        assert_eq!(control_stride_for_rate(88_200.0), 28);
        assert_eq!(control_stride_for_rate(96_000.0), 32);
        assert_eq!(control_stride_for_rate(192_000.0), 64);
        assert_eq!(micro_ramp_alpha_chunk(16), 0.25);
        assert!((control_tick_ratio(48_000.0, 48_000.0) - 1.0).abs() < 1.0e-12);
        assert!((control_tick_ratio(96_000.0, 48_000.0) - 1.0).abs() < 1.0e-12);

        let mut bank = GraRampBank::zeroed();
        bank.target[0] = 1.0;
        bank.target[10] = -0.75; // Un-ramped Kautz oct
        bank.target[11] = 0.5; // Un-ramped Kautz damp
        bank.target[14] = 1.25; // Un-ramped Psi
        bank.target[31] = 0.8; // Slot 31 L
        bank.target[RAMP_OFF_SLOT31_R] = -0.4; // Slot 31 R
        bank.target[RAMP_OFF_G_EDGE] = 0.6;
        bank.target[RAMP_OFF_OP_T_Q + 15] = -0.8;

        bank.start_window_and_step_chunk0::<ScalarBackend>(0.25, 4);
        // Un-ramped slots {10, 11, 14} snap on chunk 0!
        assert_eq!(bank.current[10], -0.75);
        assert_eq!(bank.current[11], 0.5);
        assert_eq!(bank.current[14], 1.25);
        // Ramped targets step 0.25 per 4-frame microchunk (`slot 31 L/R`, `g_edge`, `op_t_q`).
        assert!((bank.current[0] - 0.25).abs() < 1.0e-6);
        assert!((bank.current[31] - 0.20).abs() < 1.0e-6);
        assert!((bank.current[RAMP_OFF_SLOT31_R] - (-0.10)).abs() < 1.0e-6);
        assert!((bank.current[RAMP_OFF_G_EDGE] - 0.15).abs() < 1.0e-6);
        assert!((bank.current[RAMP_OFF_OP_T_Q + 15] - (-0.20)).abs() < 1.0e-6);

        for _ in 0..3 {
            bank.advance_chunk::<ScalarBackend>();
        }
        assert_eq!(bank.chunks_remaining, 0);
        assert_eq!(bank.current[0], 1.0);
        assert_eq!(bank.current[31], 0.8);
        assert_eq!(bank.current[RAMP_OFF_SLOT31_R], -0.4);
        assert_eq!(bank.current[RAMP_OFF_G_EDGE], 0.6);
        assert_eq!(bank.current[RAMP_OFF_OP_T_Q + 15], -0.8);
    }
}
