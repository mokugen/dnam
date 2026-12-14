//! Front-end `D_0` dynamic atom (`D0FrontHot` `48 B` hot state & params: 4-lane stereo key mix,
//! 1-pole contractive ballistic envelope detector, stereo-symmetric CIC-16 `q_env[0..4]` feed,
//! and bidirectional `0-FDIV` `UnifiedLogKneeVca` with `slot 30` modulation; `#![no_std]`,
//! `!alloc`, `#![forbid(unsafe_code)]`, `0 FDIV`, `0 FSQRT`, `ADR-0030`,
//! `ref[dsp.router.ballistic-envelope-bank]`, `ref[dsp.router.stereo-link-detector]`).

#![forbid(unsafe_code)]

use core::mem::{align_of, size_of};

use dnam_kernels::{
    LOG_VCA_MAX_OCT, LOG_VCA_MIN_OCT, MAX_PARALRU_R_F32, UnifiedLogKneeVcaParams,
    canonicalize_zero_f32_bits, eval_unified_log_knee_vca_f32,
};

use crate::math::{clamp_finite_f32, exp_f64, f32_to_fp16, fp16_to_f32, rcp_nr6_f64};

/// Exact hot L1D footprint of [`D0FrontHot`] (`48 B`, `align(4)`).
pub const D0_FRONT_HOT_BYTES: usize = 48;

const DEFAULT_D0_TAU_REL_INV_HZ: f32 = 20.0;

#[inline]
fn alpha_from_tau_inv_hz(tau_inv: f32, fs_vm_hz: f64) -> f32 {
    if !fs_vm_hz.is_finite() || fs_vm_hz <= 0.0 || !tau_inv.is_finite() || tau_inv <= 0.0 {
        return 0.0;
    }
    ((1.0 - exp_f64(-f64::from(tau_inv) * rcp_nr6_f64(fs_vm_hz))) as f32)
        .clamp(0.0, MAX_PARALRU_R_F32)
}

/// Compact `48 B` (`align(4)`) front-end `D_0` dynamic sensing & shared stereo input VCA block
/// (`0-ULP` `1.0` pass-through when zeroed/idle; `< 0.00000342 deg` stereo pan drift when active).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct D0FrontHot {
    /// Four 1-pole contractive envelope detector states at `f_{s,vm}` (`16 B`).
    pub env_state: [f32; 4],
    /// Left stereo key mix weights `w_in_L[0..4]` in `[-4.0, 4.0]` (`8 B`, `fp16`).
    pub sense_in_l_fp16: [u16; 4],
    /// Right stereo key mix weights `w_in_R[0..4]` in `[-4.0, 4.0]` (`8 B`, `fp16`).
    pub sense_in_r_fp16: [u16; 4],
    /// `[theta_lin, c_knee, l_scale, slope, base_b_makeup]` (`10 B`, `fp16`).
    pub vca_params_fp16: [u16; 5],
    /// Effective `b_makeup + slot_30` latched at `4`-frame control ticks (`2 B`, `fp16`).
    pub b_makeup_eff_fp16: u16,
    /// ZOH-hydrated 1-pole release coefficient `alpha_rel = 1 - exp(-tau_inv / f_{s,vm})` (`2 B`).
    pub alpha_rel_fp16: u16,
    /// `1` when any sensing key weight, VCA slope, or makeup gain is nonzero; `0` => `0-ULP` skip.
    pub active: u8,
    /// Explicit zero padding (`1 B`).
    pub _pad: u8,
}

const _: () = assert!(size_of::<D0FrontHot>() == D0_FRONT_HOT_BYTES);
const _: () = assert!(align_of::<D0FrontHot>() == 4);

impl Default for D0FrontHot {
    #[inline]
    fn default() -> Self {
        Self::idle()
    }
}

impl D0FrontHot {
    /// Constructs an idle zero-overhead [`D0FrontHot`] (`e_k == 0.0`, `g_vca == 1.0` at `0 ULP`).
    #[inline]
    #[must_use]
    pub fn idle() -> Self {
        Self {
            env_state: [0.0; 4],
            sense_in_l_fp16: [0; 4],
            sense_in_r_fp16: [0; 4],
            vca_params_fp16: [0, f32_to_fp16(1.0), 0, 0, 0],
            b_makeup_eff_fp16: 0,
            alpha_rel_fp16: 0,
            active: 0,
            _pad: 0,
        }
    }

    /// Hydrates front-end `D_0` sensing and Log-Knee VCA parameters from continuous-time `fp16`
    /// wire arrays at host rate `fs_vm_hz` (`44.1..384 kHz`, `0 FDIV`).
    #[must_use]
    pub fn from_raw_fp16(
        sense_in_l_raw: [u16; 4],
        sense_in_r_raw: [u16; 4],
        vca_params_raw: [u16; 6],
        fs_vm_hz: f64,
    ) -> Self {
        let mut out = Self::idle();
        let mut any_sense = false;
        for k in 0..4 {
            let wl = clamp_finite_f32(fp16_to_f32(sense_in_l_raw[k]), -4.0, 4.0, 0.0);
            let wr = clamp_finite_f32(fp16_to_f32(sense_in_r_raw[k]), -4.0, 4.0, 0.0);
            if wl != 0.0 || wr != 0.0 {
                any_sense = true;
            }
            out.sense_in_l_fp16[k] = f32_to_fp16(wl);
            out.sense_in_r_fp16[k] = f32_to_fp16(wr);
        }

        let theta = clamp_finite_f32(fp16_to_f32(vca_params_raw[0]), 0.0, 65_504.0, 0.0);
        let raw_ck = fp16_to_f32(vca_params_raw[1]);
        let c_knee = if raw_ck.is_finite() && raw_ck > 0.0 {
            raw_ck.clamp(1.0e-6, 65_504.0)
        } else {
            1.0
        };
        let l_scale = clamp_finite_f32(fp16_to_f32(vca_params_raw[2]), -40.0, 40.0, 0.0);
        let slope = clamp_finite_f32(fp16_to_f32(vca_params_raw[3]), -4.0, 4.0, 0.0);
        let b_makeup = clamp_finite_f32(
            fp16_to_f32(vca_params_raw[4]),
            LOG_VCA_MIN_OCT,
            LOG_VCA_MAX_OCT,
            0.0,
        );
        let raw_tau_inv = clamp_finite_f32(fp16_to_f32(vca_params_raw[5]), 0.0, 4_096.0, 0.0);
        let tau_inv = if raw_tau_inv > 0.0 {
            raw_tau_inv
        } else if any_sense {
            DEFAULT_D0_TAU_REL_INV_HZ
        } else {
            0.0
        };
        let alpha = alpha_from_tau_inv_hz(tau_inv, fs_vm_hz);

        out.vca_params_fp16 = [
            f32_to_fp16(theta),
            f32_to_fp16(c_knee),
            f32_to_fp16(l_scale),
            f32_to_fp16(slope),
            f32_to_fp16(b_makeup),
        ];
        out.b_makeup_eff_fp16 = out.vca_params_fp16[4];
        out.alpha_rel_fp16 = f32_to_fp16(alpha);
        out.refresh_active_flag();
        out
    }

    #[inline(always)]
    fn refresh_active_flag(&mut self) {
        let any_key = self.sense_in_l_fp16.iter().any(|&b| fp16_to_f32(b) != 0.0)
            || self.sense_in_r_fp16.iter().any(|&b| fp16_to_f32(b) != 0.0);
        let slope_nz = fp16_to_f32(self.vca_params_fp16[3]) != 0.0;
        let makeup_nz = fp16_to_f32(self.b_makeup_eff_fp16) != 0.0;
        self.active = u8::from(any_key || slope_nz || makeup_nz);
    }

    /// Returns `true` when any sensing key weight, VCA slope, or makeup gain is active.
    #[inline(always)]
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active != 0
    }

    /// Returns `true` (`D0FrontHot` applies a shared scalar `g_vca` to `(x_l, x_r)`, so centered
    /// `x_l == x_r` mono input always produces bit-identical `d0_l == d0_r`).
    #[inline(always)]
    #[must_use]
    pub const fn is_mono_symmetric(&self) -> bool {
        true
    }

    /// Resets detector states to resting `+0.0` equilibrium and restores base `b_makeup`.
    #[inline]
    pub fn reset(&mut self) {
        self.env_state = [0.0; 4];
        self.b_makeup_eff_fp16 = self.vca_params_fp16[4];
        self.refresh_active_flag();
    }

    /// Re-times `alpha_rel_fp16` across sample-rate changes (`44.1..384 kHz`, `0 FDIV`).
    #[inline]
    pub fn retime_host_rate(&mut self, raw_tau_inv_fp16: u16, fs_vm_hz: f64) {
        let any_sense = self.sense_in_l_fp16.iter().any(|&b| fp16_to_f32(b) != 0.0)
            || self.sense_in_r_fp16.iter().any(|&b| fp16_to_f32(b) != 0.0);
        let raw_tau_inv = clamp_finite_f32(fp16_to_f32(raw_tau_inv_fp16), 0.0, 4_096.0, 0.0);
        let tau_inv = if raw_tau_inv > 0.0 {
            raw_tau_inv
        } else if any_sense {
            DEFAULT_D0_TAU_REL_INV_HZ
        } else {
            0.0
        };
        let alpha = alpha_from_tau_inv_hz(tau_inv, fs_vm_hz);
        self.alpha_rel_fp16 = f32_to_fp16(alpha);
    }

    /// Latches `stage_targets[30]` (`sense_vca_log_bias_delta` in `[-5.0, +4.0]` octaves) at
    /// `4`-frame control ticks.
    #[inline(always)]
    pub fn latch_slot30_bias_oct(&mut self, slot30_oct: f32) {
        let base_makeup = fp16_to_f32(self.vca_params_fp16[4]);
        let delta = clamp_finite_f32(slot30_oct, LOG_VCA_MIN_OCT, LOG_VCA_MAX_OCT, 0.0);
        let eff = clamp_finite_f32(base_makeup + delta, LOG_VCA_MIN_OCT, LOG_VCA_MAX_OCT, 0.0);
        self.b_makeup_eff_fp16 = f32_to_fp16(eff);
        self.refresh_active_flag();
    }

    /// Steps one `1x` host frame `(x_l, x_r)`, updating `env_state[0..4]`, accumulating weighted
    /// CIC-16 detector energy into `cic_accum[0..4]`, and returning `(g_vca * x_l, g_vca * x_r)`
    /// (`0-ULP` exact `(x_l, x_r)` pass-through when `self.active == 0`).
    #[inline(always)]
    pub fn step_frame(
        &mut self,
        x_l: f32,
        x_r: f32,
        m_core_weight: f32,
        cic_accum: &mut [f32; 4],
    ) -> (f32, f32) {
        if self.active == 0 {
            return (x_l, x_r);
        }
        let alpha = fp16_to_f32(self.alpha_rel_fp16);
        let one_m_a = 1.0 - alpha;
        let mut e_link = 0.0_f32;
        let mut k = 0_usize;
        while k < 4 {
            let u_k = fp16_to_f32(self.sense_in_l_fp16[k]) * x_l
                + fp16_to_f32(self.sense_in_r_fp16[k]) * x_r;
            let mag = u_k.abs();
            let e_next = canonicalize_zero_f32_bits(one_m_a * self.env_state[k] + alpha * mag);
            self.env_state[k] = e_next;
            cic_accum[k] += e_next * m_core_weight;
            if e_next > e_link {
                e_link = e_next;
            }
            k += 1;
        }
        let slope = fp16_to_f32(self.vca_params_fp16[3]);
        let b_makeup = fp16_to_f32(self.b_makeup_eff_fp16);
        if slope == 0.0 && b_makeup == 0.0 {
            return (x_l, x_r);
        }
        let params = UnifiedLogKneeVcaParams {
            theta_lin: fp16_to_f32(self.vca_params_fp16[0]),
            c_knee: fp16_to_f32(self.vca_params_fp16[1]),
            l_scale: fp16_to_f32(self.vca_params_fp16[2]),
            slope,
            b_makeup,
        };
        let g = eval_unified_log_knee_vca_f32(e_link, &params);
        (
            canonicalize_zero_f32_bits(g * x_l),
            canonicalize_zero_f32_bits(g * x_r),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// verify[dsp.router.ballistic-envelope-bank]
    /// verify[dsp.router.stereo-link-detector]
    #[test]
    fn test_d0_front_0ulp_idle_compression_gating_and_stereo_pan_preservation() {
        assert_eq!(size_of::<D0FrontHot>(), 48);

        // 0-ULP identity when zeroed.
        let mut idle = D0FrontHot::from_raw_fp16([0; 4], [0; 4], [0; 6], 48_000.0);
        assert_eq!(idle.active, 0);
        let mut cic = [0.0_f32; 4];
        let (yl, yr) = idle.step_frame(0.375, -0.625, 2.0, &mut cic);
        assert_eq!(yl.to_bits(), 0.375_f32.to_bits());
        assert_eq!(yr.to_bits(), (-0.625_f32).to_bits());
        assert_eq!(cic, [0.0; 4]);

        // Stereo-linked compression (`slope > 0`) preserves exact pan ratio (`|delta_theta| < 3.42e-6 deg`).
        let sense_l = [f32_to_fp16(0.5), 0, 0, 0];
        let sense_r = [f32_to_fp16(0.5), 0, 0, 0];
        let vca_comp = [
            f32_to_fp16(0.05),
            f32_to_fp16(0.05),
            f32_to_fp16(-4.0),
            f32_to_fp16(0.75),
            f32_to_fp16(0.0),
            f32_to_fp16(200.0),
        ];
        let mut comp = D0FrontHot::from_raw_fp16(sense_l, sense_r, vca_comp, 48_000.0);
        assert_eq!(comp.active, 1);
        let (in_l, in_r) = (0.8_f32, 0.2_f32);
        let mut out = (0.0_f32, 0.0_f32);
        for _ in 0..64 {
            out = comp.step_frame(in_l, in_r, 2.0, &mut cic);
        }
        assert!(out.0 < in_l && out.0 > 0.0);
        assert!(cic[0] > 0.0);
        let ratio_in = f64::from(in_r) / f64::from(in_l);
        let ratio_out = f64::from(out.1) / f64::from(out.0);
        assert!((ratio_in - ratio_out).abs() < 1.0e-7);

        // Slot 30 modulation shifts makeup gain across [-5.0, +4.0] octaves.
        comp.latch_slot30_bias_oct(1.0);
        let boosted = comp.step_frame(in_l, in_r, 2.0, &mut cic);
        assert!(boosted.0 > out.0);

        comp.reset();
        assert_eq!(comp.env_state, [0.0; 4]);
    }
}
