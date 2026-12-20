//! Control stride derivation (`K_ctrl(44.1k) = 16`, 4-frame aligned), compile-time reciprocal
//! chunk ramp LUT (`0 FDIV`), and `16..=64`-frame switch toggle micro-ramp helpers
//! (`#![no_std]`, `#![forbid(unsafe_code)]`, `ADR-0030`).

#![forbid(unsafe_code)]

use crate::math::{rcp_nr6_f64, round_f64};

/// Legacy base stage target count constant retained for compatibility helpers (`32`).
pub const STAGE_TARGET_SLOTS: usize = 32;
/// Default `48 kHz` anti-zipper reference pole (`1.0 / 16.0`).
pub const DEFAULT_ANTI_ZIPPER_POLE: f32 = 0.0625;
/// Threshold below which wire `anti_zipper_ramp_scale` falls back to [`DEFAULT_ANTI_ZIPPER_POLE`].
pub const ANTI_ZIPPER_SNAP_EPS: f32 = 1.0e-7;

/// Number of host frames per micro-ramp step (`4` frames; `16 / 4 = 4` chunks at `44.1/48 kHz`).
pub const MICRO_RAMP_FRAMES: u32 = 4;

/// Maximum supported micro-ramp chunk count (`64` chunks = `256` frames).
pub const MAX_MICRO_RAMP_CHUNKS: usize = 64;

const fn build_inv_ramp_chunks_lut() -> [f32; MAX_MICRO_RAMP_CHUNKS + 1] {
    let mut lut = [1.0_f32; MAX_MICRO_RAMP_CHUNKS + 1];
    let mut k = 1_usize;
    while k <= MAX_MICRO_RAMP_CHUNKS {
        lut[k] = (1.0_f64 / (k as f64)) as f32;
        k += 1;
    }
    lut
}

/// Compile-time reciprocal LUT `1.0 / chunks` for `chunks in 1..=64` (`0` runtime `FDIV`).
pub const INV_RAMP_CHUNKS_F32: [f32; MAX_MICRO_RAMP_CHUNKS + 1] = build_inv_ramp_chunks_lut();

const _: () = assert!(INV_RAMP_CHUNKS_F32[1] == 1.0);
const _: () = assert!(INV_RAMP_CHUNKS_F32[4] == 0.25);
const _: () = assert!(INV_RAMP_CHUNKS_F32[8] == 0.125);
const _: () = assert!(INV_RAMP_CHUNKS_F32[16] == 0.0625);
const _: () = assert!(INV_RAMP_CHUNKS_F32[32] == 0.03125);
const _: () = assert!(INV_RAMP_CHUNKS_F32[64] == 0.015625);

/// Computes $K_{\text{ctrl}}(f_{s,\text{vm}}) = 4 \cdot \max(2, \mathrm{round}(f_{s,\text{vm}} / 12\,000.0))$
/// (`44.1k => 16`, `48k => 16`, `88.2k => 28`, `96k => 32`, `176.4k => 60`, `192k => 64`,
/// `352.8k => 116`, `384k => 128`, `0 FDIV`).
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

/// Returns `true` iff `slot` is the legacy Givens angle slew slot (`14`).
#[inline(always)]
#[must_use]
pub const fn is_unramped_psi_slot(slot: usize) -> bool {
    slot == 14
}

/// Alias for [`is_unramped_psi_slot`].
#[inline(always)]
#[must_use]
pub const fn is_unramped_kautz_or_psi_slot(slot: usize) -> bool {
    is_unramped_psi_slot(slot)
}

/// Returns `1.0 / chunks` for `chunks in 1..=64` via compile-time LUT (`0 FDIV`).
#[inline(always)]
#[must_use]
pub const fn micro_ramp_alpha_for_chunks(chunks: u8) -> f32 {
    let idx = if chunks == 0 {
        1
    } else if (chunks as usize) > MAX_MICRO_RAMP_CHUNKS {
        MAX_MICRO_RAMP_CHUNKS
    } else {
        chunks as usize
    };
    INV_RAMP_CHUNKS_F32[idx]
}

/// Computes 4-frame aligned micro-ramp chunk step $\alpha_{\text{chunk}} = \mathrm{clamp}(4.0 / K_{\text{ctrl}}, 0.0, 1.0)$
/// (`0.25` at `44.1 / 48 kHz`, `0 FDIV`).
#[inline]
#[must_use]
pub fn micro_ramp_alpha_chunk(ctrl_stride: u32) -> f32 {
    if ctrl_stride <= MICRO_RAMP_FRAMES {
        return 1.0;
    }
    let chunks = (ctrl_stride >> 2).min(MAX_MICRO_RAMP_CHUNKS as u32) as u8;
    if (ctrl_stride & 3) == 0 && chunks > 0 {
        return INV_RAMP_CHUNKS_F32[usize::from(chunks)];
    }
    let alpha = (f64::from(MICRO_RAMP_FRAMES) * rcp_nr6_f64(f64::from(ctrl_stride))) as f32;
    alpha.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::afars::AFARS_SLOT_ABSENT;
    use crate::control::bus::state::{AFARS_RAMP_OFF_Z_HEAD, AfarsRampBank};
    use crate::math::ScalarBackend;

    /// verify[dsp.ctrl.dispatch.matrix]
    /// verify[dsp.ctrl.dispatch.micro-ramp]
    /// verify[dsp.ctrl.dispatch.sparse-and-active-ramps]
    /// verify[dsp.zoh.ctrl-stride]
    #[test]
    fn test_control_stride_4_frame_aligned_and_afars_136_lane_micro_ramp() {
        assert_eq!(control_stride_for_rate(44_100.0), 16);
        assert_eq!(control_stride_for_rate(48_000.0), 16);
        assert_eq!(control_stride_for_rate(88_200.0), 28);
        assert_eq!(control_stride_for_rate(96_000.0), 32);
        assert_eq!(control_stride_for_rate(176_400.0), 60);
        assert_eq!(control_stride_for_rate(192_000.0), 64);
        assert_eq!(control_stride_for_rate(352_800.0), 116);
        assert_eq!(control_stride_for_rate(384_000.0), 128);
        assert_eq!(micro_ramp_alpha_chunk(16), 0.25);
        assert_eq!(micro_ramp_alpha_chunk(64), 0.0625);
        assert_eq!(micro_ramp_alpha_chunk(128), 0.03125);
        assert_eq!(micro_ramp_alpha_for_chunks(4), 0.25);
        assert_eq!(micro_ramp_alpha_for_chunks(8), 0.125);
        assert_eq!(micro_ramp_alpha_for_chunks(16), 0.0625);
        assert!((control_tick_ratio(48_000.0, 48_000.0) - 1.0).abs() < 1.0e-12);
        assert!((control_tick_ratio(96_000.0, 48_000.0) - 1.0).abs() < 1.0e-12);
        assert!((control_tick_ratio(384_000.0, 48_000.0) - 1.0).abs() < 1.0e-12);

        let mut bank = AfarsRampBank::zeroed();
        bank.set_active_target_count(16);
        bank.unramped_psi_slots = [5, AFARS_SLOT_ABSENT, AFARS_SLOT_ABSENT, AFARS_SLOT_ABSENT];
        bank.target[0] = 1.0;
        bank.target[5] = 1.25; // Un-ramped Psi slot snaps immediately
        bank.target[15] = -0.8;
        bank.target[AFARS_RAMP_OFF_Z_HEAD + 7] = -0.25;

        bank.start_window_and_step_chunk0::<ScalarBackend>(0.25, 4);
        assert_eq!(bank.current[5], 1.25);
        assert!((bank.current[0] - 0.25).abs() < 1.0e-6);
        assert!((bank.current[15] - (-0.20)).abs() < 1.0e-6);
        assert!((bank.current[AFARS_RAMP_OFF_Z_HEAD + 7] - (-0.0625)).abs() < 1.0e-6);

        for _ in 0..3 {
            bank.advance_chunk::<ScalarBackend>();
        }
        assert_eq!(bank.chunks_remaining, 0);
        assert_eq!(bank.current[0], 1.0);
        assert_eq!(bank.current[5], 1.25);
        assert_eq!(bank.current[15], -0.8);
        assert_eq!(bank.current[AFARS_RAMP_OFF_Z_HEAD + 7], -0.25);
    }
}
