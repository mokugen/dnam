//! `4`-oscillator `Q0.192` Quad-LFO stepping with Log-`u8` asymmetric inertia, `0.0 Hz` Brake,
//! causal lower-triangular LFO-FM, `LFO_SKEW_DELTA` modulation, and `4`-band `D_0` CIC-16
//! envelope latching (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`,
//! `ref[dsp.ctrl.lfo.quad-bank]`, `ref[dsp.ctrl.modulators.dynamic]`).

#![forbid(unsafe_code)]

use crate::control::afars::{AFARS_ENV_MAX_F32, afars_canonicalize_zero_f32};
use crate::math::{
    IEEE754_F32_ABS_MASK, IEEE754_F32_SIGN_MASK, MAX_ROTOR_ANGLE_F32_BITS, MathBackend,
    Q0_192Phase, clamp_finite_f32, exp2_signed_oct_f32, flush_subnormal_f32_bits,
    sanitize_finite_f32, step_lfo_phasor_zero_hold,
};

use super::state::ControlBus;

/// Evaluates Chebyshev-2 skewed LFO control pairs across all `4` oscillators (`(q2_01, q2_23)`).
#[inline(always)]
pub(crate) fn eval_skewed_lfo_q2_quad(
    lfo_phasors: &[[f32; 2]; 4],
    lfo_skew: &[f32; 4],
    active_mask: u8,
) -> ([f32; 4], [f32; 4]) {
    let mut out = [0.0_f32; 8];
    for j in 0..4 {
        if (active_mask & (1 << j)) == 0 {
            continue;
        }
        let c = lfo_phasors[j][0];
        let s = lfo_phasors[j][1];
        out[2 * j] = afars_canonicalize_zero_f32(c + lfo_skew[j] * (2.0 * c * c - 1.0));
        out[2 * j + 1] = afars_canonicalize_zero_f32(s);
    }
    (
        [out[0], out[1], out[2], out[3]],
        [out[4], out[5], out[6], out[7]],
    )
}

#[inline(always)]
fn step_single_q0_192_oscillator(
    phase_q192: &mut Q0_192Phase,
    phasor: &mut [f32; 2],
    angle_bits: u32,
) {
    let abs_bits = angle_bits & IEEE754_F32_ABS_MASK;
    if abs_bits != 0 {
        let clamped_bits =
            (angle_bits & IEEE754_F32_SIGN_MASK) | abs_bits.min(MAX_ROTOR_ANGLE_F32_BITS);
        if phase_q192.step_angle_bits(clamped_bits).is_some() {
            let (c, s) = phase_q192.to_phasor();
            *phasor = [c, s];
        } else {
            let theta = f32::from_bits(clamped_bits);
            if let Some((re, im)) = step_lfo_phasor_zero_hold(phasor[0], phasor[1], theta) {
                *phasor = [re, im];
            }
        }
    }
}

/// Advances the unified `4`-oscillator `Q0.192` Quad-LFO bank with `0`-ns inactive bit gating,
/// Log-`u8` asymmetric inertia, linear-Hz/`0.0 Hz` Brake vs. octave mode, causal lower-triangular
/// LFO-FM, `LFO_SKEW_DELTA` modulation, and `Q0.32` `Op-T` export (`ref[dsp.ctrl.lfo.quad-bank]`).
#[inline(always)]
pub(crate) fn step_lfos_quad_bank(
    bus: &mut ControlBus<'_, impl MathBackend>,
) -> ([f32; 4], [f32; 4]) {
    let knob_targets = bus.afars_cache.lfo_rate_delta;
    let max_ang = f32::from_bits(MAX_ROTOR_ANGLE_F32_BITS);
    let mut q_all = [0.0_f32; 8];

    for j in 0..4 {
        if (bus.lfo_active_mask & (1 << j)) == 0 {
            bus.lfo_inc_vm_q32[j] = 0;
            bus.lfo_phase_q32[j] = bus.lfo_phases_q192[j].top_q32();
            continue;
        }
        let locked = bus.tempo_lock.active && (bus.tempo_lock.lock_mask & (1 << j)) != 0;
        if !locked {
            let fm = match j {
                0 => 0.0_f32,
                1 => bus.w_lfo_fm_lt[0] * q_all[0],
                2 => bus.w_lfo_fm_lt[1] * q_all[0] + bus.w_lfo_fm_lt[2] * q_all[2],
                _ => {
                    bus.w_lfo_fm_lt[3] * q_all[0]
                        + bus.w_lfo_fm_lt[4] * q_all[2]
                        + bus.w_lfo_fm_lt[5] * q_all[4]
                }
            };
            let target = (knob_targets[j] + fm).clamp(-16.0_f32, 16.0_f32);
            let prev = bus.lfo_rate_delta_state[j];
            let alpha = if target >= prev {
                bus.lfo_alpha_up_eff[j]
            } else {
                bus.lfo_alpha_dn_eff[j]
            };
            let state_next = afars_canonicalize_zero_f32(prev + alpha * (target - prev));
            bus.lfo_rate_delta_state[j] = state_next;

            let f_curr = if (bus.lfo_rate_oct_mask & (1 << j)) == 0 {
                (bus.lfo_base_hz[j] + state_next).clamp(0.0_f32, 16.0_f32)
            } else {
                (bus.lfo_base_hz[j] * exp2_signed_oct_f32(state_next.clamp(-4.0_f32, 4.0_f32)))
                    .clamp(0.0_f32, 16.0_f32)
            };

            if f_curr > 0.0_f32 {
                let theta = ((f64::from(f_curr) * bus.ctrl_dt_2pi_f64) as f32).min(max_ang);
                step_single_q0_192_oscillator(
                    &mut bus.lfo_phases_q192[j],
                    &mut bus.lfo_phasors[j],
                    theta.to_bits(),
                );
                bus.lfo_inc_vm_q32[j] = (f64::from(f_curr) * bus.inv_fs_vm_q32 + 0.5) as u32;
            } else {
                bus.lfo_inc_vm_q32[j] = 0;
            }
            bus.lfo_phase_q32[j] = bus.lfo_phases_q192[j].top_q32();
        }
        let c = bus.lfo_phasors[j][0];
        let s = bus.lfo_phasors[j][1];
        q_all[2 * j] = afars_canonicalize_zero_f32(c + bus.lfo_skew[j] * (2.0 * c * c - 1.0));
        q_all[2 * j + 1] = afars_canonicalize_zero_f32(s);
    }

    (
        [q_all[0], q_all[1], q_all[2], q_all[3]],
        [q_all[4], q_all[5], q_all[6], q_all[7]],
    )
}

/// Latches 4-band envelope vector `env_states[0..4]` into `q3`, flushing non-finite, subnormal,
/// and `-0.0` entries cleanly to `+0.0`.
#[inline]
pub(crate) fn update_env_states(env_states: &mut [f32; 4], sensory_env: Option<[f32; 4]>) {
    let raw = sensory_env.unwrap_or([0.0; 4]);
    for i in 0..4 {
        let v = clamp_finite_f32(
            flush_subnormal_f32_bits(sanitize_finite_f32(raw[i])),
            0.0,
            AFARS_ENV_MAX_F32,
            0.0,
        );
        env_states[i] = if v == 0.0 { 0.0 } else { v };
    }
}

/// Unified Quad-LFO modulator activity predicate (`0`-MAC fast-exit when inactive).
#[inline]
pub(crate) fn compute_has_internal_modulators(
    lfo_active_mask: u8,
    lfo_base_hz: &[f32; 4],
    afars_dyn_active: bool,
    tempo_lock_active: bool,
) -> bool {
    let quad_lfo_nonzero =
        (0..4).any(|j| (lfo_active_mask & (1 << j)) != 0 && lfo_base_hz[j] > 0.0);
    quad_lfo_nonzero || afars_dyn_active || tempo_lock_active
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::ControlClampDescriptor;

    /// verify[dsp.ctrl.modulators.dynamic]
    /// verify[dsp.ctrl.op-m.ballistic-lfo]
    /// verify[dsp.ctrl.op-m.timing]
    /// verify[dsp.ctrl.switch.conditional-batch]
    /// verify[dsp.op-n.ctrl.chebyshev-lfo]
    #[test]
    fn test_skewed_lfo_sensory_latch_and_activity_flag() {
        let mut phases = [Q0_192Phase::ZERO; 4];
        let mut phasors = [[1.0_f32, 0.0]; 4];
        let (q01_0, q23_0) = eval_skewed_lfo_q2_quad(&phasors, &[0.5, -0.5, 0.25, -0.25], 0x0F);
        assert_eq!(q01_0, [1.5, 0.0, 0.5, 0.0]);
        assert_eq!(q23_0, [1.25, 0.0, 0.75, 0.0]);

        step_single_q0_192_oscillator(&mut phases[0], &mut phasors[0], 0.25_f32.to_bits());
        assert!(phasors[0][0].is_finite() && phasors[0][1].abs() > 0.2);

        let mut env = [0.0_f32; 4];
        update_env_states(&mut env, Some([f32::NAN, -1.0, 0.5, 999.0]));
        assert_eq!(env, [0.0, 0.0, 0.5, AFARS_ENV_MAX_F32]);
        update_env_states(&mut env, None);
        assert_eq!(env, [0.0; 4]);

        assert!(!compute_has_internal_modulators(
            0x03, &[0.0; 4], false, false
        ));
        assert!(compute_has_internal_modulators(
            0x01,
            &[1.0, 0.0, 0.0, 0.0],
            false,
            false
        ));
        assert!(compute_has_internal_modulators(0, &[0.0; 4], true, false));
        assert!(compute_has_internal_modulators(0, &[0.0; 4], false, true));
    }

    /// verify[dsp.ctrl.switch.option-contributors]
    #[test]
    fn test_switch_and_range_descriptor_bounds_clamp_cleanly() {
        let descs = [
            ControlClampDescriptor::range(0.0, 1.0, 0.5, 3, [0.0, -0.5, 0.5]),
            ControlClampDescriptor::switch(4, 0b1101, 0),
        ];
        let (mut cl, mut nm, mut sw) = ([0.0_f32; 2], [0.0_f32; 2], [0_u8; 2]);
        ControlClampDescriptor::clamp_and_normalize_all(
            &descs,
            2,
            &[0.75, 2.0],
            &mut cl,
            &mut nm,
            &mut sw,
        );
        assert_eq!(sw[1], 2);
        assert!((nm[0] - 0.5).abs() < 1.0e-6);

        // Unobserved option `1` (mask bit 1 == 0) clamps safely to default option `0`.
        ControlClampDescriptor::clamp_and_normalize_all(
            &descs,
            2,
            &[0.5, 1.0],
            &mut cl,
            &mut nm,
            &mut sw,
        );
        assert_eq!(sw[1], 0);
    }
}
