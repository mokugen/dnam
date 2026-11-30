//! `ControlBus` `slots 12..=25` dispatch, Givens `psi` slewing, continuous `freeze_mix` hold
//! transitions, and `Op-T` modulation target latching (`ref[dsp.ctrl.dispatch.micro-ramp]`).

use core::f32::consts::PI;

use dnam_kernels::{
    QUAD_FLAG_HOST_WRITE_LOCK, TANK_MAX_SIGMA_SAT_F32, algebraic_unit_rotor_f32,
    compute_half_alpha_cubic_f32, compute_op_t_pitch_down_g_loop_eff,
};

use crate::control::bus::laws::{
    eval_crossbar_wet_scale, eval_op_t_freeze_mix_eff, eval_transport_allpass_gains,
    eval_transport_damp_pole, eval_transport_delay_mod_48k, eval_transport_g_loop,
    eval_transport_input_gains, eval_transport_lfo_depths, eval_transport_lfo_inc_q32,
    eval_transport_ramp_rate_and_inc_q32, eval_transport_target_psi, eval_transport_window_depth,
};
use crate::math::{
    clamp_finite_f32, const_abs_f32, exp2_signed_oct_f32, f32_to_fp16, fp16_to_f32,
    sanitize_finite_f32,
};

use super::TRANSPORT_MAX_QUADS;
use super::quad::{
    MIN_SIGMA_SAT_F32, QuadColdMeta, QuadColdRuntime, QuadEffectiveTargets, TransportQuadHotCompact,
};
use super::ring::{PartitionedSchroederBank, TransportExtRing};

const PSI_SLEW_MAX_RAD: f32 = 0.25;

/// Per-quad `Op-T v4` modulation deltas (`op_t_q[q*4..q*4+4]` + optional tap/span scales).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuadCtrlRoute {
    /// Per-quad delay octave offset clamped to `[-1.5, 1.5]` (`op_t_q[q*4 + 0]`).
    pub delay_oct: f32,
    /// Per-quad loop feedback gain delta (`op_t_q[q*4 + 1]`).
    pub g_loop_delta: f32,
    /// Per-quad HF damping pole delta (`op_t_q[q*4 + 2]`).
    pub damp_delta: f32,
    /// Per-quad LFO rate delta in Hz (`op_t_q[q*4 + 3]`).
    pub lfo_rate_delta: f32,
    /// Per-quad multiplicative LFO depth scale (`1.0` default).
    pub lfo_depth_scale: f32,
    /// Per-quad multiplicative grain ramp span scale (`1.0` default).
    pub ramp_span_scale: f32,
    /// Per-lane additive wet tap attention deltas (`0.0` default).
    pub m_tap_delta: [f32; 4],
}

impl Default for QuadCtrlRoute {
    #[inline]
    fn default() -> Self {
        Self {
            delay_oct: 0.0,
            g_loop_delta: 0.0,
            damp_delta: 0.0,
            lfo_rate_delta: 0.0,
            lfo_depth_scale: 1.0,
            ramp_span_scale: 1.0,
            m_tap_delta: [0.0; 4],
        }
    }
}

impl QuadCtrlRoute {
    /// Constructs a [`QuadCtrlRoute`] from 4 canonical `GRA` `op_t_q[q*4..q*4+4]` slots.
    #[inline]
    #[must_use]
    pub const fn from_op_t_q4(q4: [f32; 4]) -> Self {
        Self {
            delay_oct: q4[0],
            g_loop_delta: q4[1],
            damp_delta: q4[2],
            lfo_rate_delta: q4[3],
            lfo_depth_scale: 1.0,
            ramp_span_scale: 1.0,
            m_tap_delta: [0.0; 4],
        }
    }
}

/// Extracted `ControlBus` `stage_targets[12..=25]` slots governing `Op-T` transport modulation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TransportModSlots {
    /// Slot 12: `tank_delay_mod` in `48 kHz` reference samples.
    pub tank_delay_mod: f32,
    /// Slot 13: `tank_gain_mod`.
    pub tank_gain_mod: f32,
    /// Slot 14 (plus any `w_tank_psi` sensitivity dot): `tank_psi_delta` in `[-pi, pi]` rad.
    pub tank_psi_delta: f32,
    /// Slot 15: `crossbar_wet_mod` in `[-1.0, 1.0]`.
    pub crossbar_wet_mod: f32,
    /// Slot 16: `op_t_freeze_mix_delta` uniformly micro-ramped (`mu_freeze = clamp(base + t[16], 0, 1)`).
    pub op_t_freeze_mix_delta: f32,
    /// Slot 17: `op_t_delay_scale_oct` in `[-3.0, 3.0]`.
    pub op_t_delay_scale_oct: f32,
    /// Slot 18: `op_t_ramp_rate_hz_delta`.
    pub op_t_ramp_rate_hz_delta: f32,
    /// Slot 19: `op_t_lfo_rate_hz_delta`.
    pub op_t_lfo_rate_hz_delta: f32,
    /// Slot 20: `op_t_lfo_depth_scale`.
    pub op_t_lfo_depth_scale: f32,
    /// Slot 21: `op_t_damp_pole_delta`.
    pub op_t_damp_pole_delta: f32,
    /// Slot 22: `op_t_dry_mix_mod` (stage-level across all tiers via `eval_transport_dry_mix_stage`).
    pub op_t_dry_mix_mod: f32,
    /// Slot 23: `op_t_input_gain_mod`.
    pub op_t_input_gain_mod: f32,
    /// Slot 24: `op_t_window_depth_delta`.
    pub op_t_window_depth_delta: f32,
    /// Slot 25: `op_t_allpass_g_delta`.
    pub op_t_allpass_g_delta: f32,
}

impl TransportModSlots {
    /// Maps a canonical 32-element `ControlBus` `stage_targets` slice (`[12..=25]`) into
    /// [`TransportModSlots`].
    #[inline]
    pub const fn from_targets_32(t: &[f32; 32]) -> Self {
        Self {
            tank_delay_mod: t[12],
            tank_gain_mod: t[13],
            tank_psi_delta: t[14],
            crossbar_wet_mod: t[15],
            op_t_freeze_mix_delta: t[16],
            op_t_delay_scale_oct: t[17],
            op_t_ramp_rate_hz_delta: t[18],
            op_t_lfo_rate_hz_delta: t[19],
            op_t_lfo_depth_scale: t[20],
            op_t_damp_pole_delta: t[21],
            op_t_dry_mix_mod: t[22],
            op_t_input_gain_mod: t[23],
            op_t_window_depth_delta: t[24],
            op_t_allpass_g_delta: t[25],
        }
    }
}

/// Latches all non-slew `Op-T` modulation targets (`slots 12, 13, 15, 16..=25` + `QuadCtrlRoute`)
/// at `4`-frame `(sample_tick & 3) == 0` or `3 kHz` cadence without stepping `psi` slew
/// (`ref[dsp.ctrl.dispatch.micro-ramp]`).
pub fn latch_quad_nonslew_targets(
    quad: &mut TransportQuadHotCompact,
    meta: &QuadColdMeta,
    slots: &TransportModSlots,
    route: &QuadCtrlRoute,
    rings: (
        Option<&mut TransportExtRing<'_>>,
        Option<&mut PartitionedSchroederBank<'_>>,
    ),
    eff: &mut QuadEffectiveTargets,
    runtime: &mut QuadColdRuntime,
) {
    let (ext_ring, schroeder) = rings;
    let was_held = quad.is_zero_ulp_hold(eff);
    let mu_freeze_unlocked =
        eval_op_t_freeze_mix_eff(meta.base_freeze_mix, slots.op_t_freeze_mix_delta, false);
    let mu_freeze = if (quad.flags & QUAD_FLAG_HOST_WRITE_LOCK) != 0 {
        1.0
    } else {
        mu_freeze_unlocked
    };
    eff.mu_freeze = mu_freeze;
    eff.freeze_ortho_mix = meta.freeze_ortho_mix;
    let now_held = quad.is_zero_ulp_hold(eff);
    if was_held && !now_held {
        quad.clear_hold_offsets(ext_ring);
    }

    quad.freeze_mix_fp16 = f32_to_fp16(mu_freeze);
    let g_loop_delta =
        sanitize_finite_f32(slots.tank_gain_mod) + sanitize_finite_f32(route.g_loop_delta);
    quad.g_loop = eval_transport_g_loop(meta.base_g_loop, g_loop_delta);
    let (ramp_rate, ramp_inc_q32) = eval_transport_ramp_rate_and_inc_q32(
        meta.base_ramp_rate_hz,
        slots.op_t_ramp_rate_hz_delta,
        meta.inv_fs_vm,
    );
    quad.ramp_inc_q32 = ramp_inc_q32;
    let ramp_span_scale = clamp_finite_f32(route.ramp_span_scale, 0.0, 4.0, 1.0);
    let scaled_spans = quad.ramp_spans_samples.map(|s| s * ramp_span_scale);
    let g_loop_eff =
        compute_op_t_pitch_down_g_loop_eff(quad.g_loop, scaled_spans, quad.ramp_inc_q32);
    quad.half_alpha_cubic_fp16 = f32_to_fp16(compute_half_alpha_cubic_f32(g_loop_eff, mu_freeze));

    let lfo_scale_total = clamp_finite_f32(slots.op_t_lfo_depth_scale, 0.0, 4.0, 1.0)
        * clamp_finite_f32(route.lfo_depth_scale, 0.0, 4.0, 1.0);
    let (lfo_raw, _) = eval_transport_lfo_depths(
        &meta.base_lfo_depths,
        meta.scale_inv_rho_vm,
        meta.cap,
        mu_freeze,
        lfo_scale_total,
    );
    quad.lfo_depths_fp16 = [
        f32_to_fp16(lfo_raw[0]),
        f32_to_fp16(lfo_raw[1]),
        f32_to_fp16(lfo_raw[2]),
        f32_to_fp16(lfo_raw[3]),
    ];
    eff.lfo_depths_eff = [
        fp16_to_f32(quad.lfo_depths_fp16[0]),
        fp16_to_f32(quad.lfo_depths_fp16[1]),
        fp16_to_f32(quad.lfo_depths_fp16[2]),
        fp16_to_f32(quad.lfo_depths_fp16[3]),
    ];
    let max_lfo_depth_eff = eff.lfo_depths_eff[0]
        .max(eff.lfo_depths_eff[1])
        .max(eff.lfo_depths_eff[2])
        .max(eff.lfo_depths_eff[3]);

    let inj_raw = eval_transport_input_gains(&meta.base_input_gains, slots.op_t_input_gain_mod);
    quad.input_gains_fp16 = [
        f32_to_fp16(inj_raw[0]),
        f32_to_fp16(inj_raw[1]),
        f32_to_fp16(inj_raw[2]),
        f32_to_fp16(inj_raw[3]),
    ];
    eff.input_gains_eff = [
        fp16_to_f32(quad.input_gains_fp16[0]),
        fp16_to_f32(quad.input_gains_fp16[1]),
        fp16_to_f32(quad.input_gains_fp16[2]),
        fp16_to_f32(quad.input_gains_fp16[3]),
    ];

    eff.allpass_g_eff =
        eval_transport_allpass_gains(&meta.base_allpass_g, mu_freeze, slots.op_t_allpass_g_delta);
    if let Some(ap) = schroeder {
        ap.set_allpass_g(eff.allpass_g_eff);
    }

    let lfo_active_depth = max_lfo_depth_eff.max(if const_abs_f32(meta.am_depth) > 0.0 {
        1.0
    } else {
        0.0
    });
    let lfo_rate_delta = sanitize_finite_f32(slots.op_t_lfo_rate_hz_delta)
        + sanitize_finite_f32(route.lfo_rate_delta);
    quad.lfo_inc_q32 = eval_transport_lfo_inc_q32(
        meta.base_lfo_rate_hz,
        lfo_rate_delta,
        lfo_active_depth,
        meta.inv_fs_vm,
    );
    let local_incs = quad.compute_lfo_inc_lanes_q32(meta);
    let packed = quad.lfo_lane_src_packed;
    for k in 0..4 {
        let src = (packed >> (k * 4)) & 0x0F;
        if src == 0 {
            runtime.lfo_inc_lanes_q32[k] = local_incs[k];
            runtime.lfo_lane_skew[k] = 0.0;
        }
    }

    let damp_delta =
        sanitize_finite_f32(slots.op_t_damp_pole_delta) + sanitize_finite_f32(route.damp_delta);
    quad.damp_pole = eval_transport_damp_pole(meta.base_damp_pole_zoh, damp_delta);
    let win_eff =
        eval_transport_window_depth(meta.base_window_depth, slots.op_t_window_depth_delta);
    quad.window_depth_fp16 = f32_to_fp16(win_eff);

    let route_oct = clamp_finite_f32(route.delay_oct, -1.5, 1.5, 0.0);
    let oct = clamp_finite_f32(
        sanitize_finite_f32(slots.op_t_delay_scale_oct) + route_oct,
        -3.0,
        3.0,
        0.0,
    );
    let delay_scale_pow2 = exp2_signed_oct_f32(oct);

    eff.cap = meta.cap;
    eff.scale_inv_rho_vm = meta.scale_inv_rho_vm;
    eff.tank_delay_mod_48k = eval_transport_delay_mod_48k(slots.tank_delay_mod);
    eff.delay_scale_oct = oct;
    eff.delay_scale_pow2 = delay_scale_pow2;
    eff.g_loop_eff = g_loop_eff;
    eff.sigma_sat = clamp_finite_f32(
        fp16_to_f32(quad.sigma_sat_fp16),
        MIN_SIGMA_SAT_F32,
        TANK_MAX_SIGMA_SAT_F32,
        TANK_MAX_SIGMA_SAT_F32,
    );
    eff.inv_sigma_23 = fp16_to_f32(quad.inv_sigma_23_fp16);
    eff.half_alpha_cubic = fp16_to_f32(quad.half_alpha_cubic_fp16);
    (eff.cos_psi, eff.sin_psi) = (quad.cos_psi, quad.sin_psi);
    (eff.cos_scat, eff.sin_scat) =
        algebraic_unit_rotor_f32((1.0 - mu_freeze_unlocked) * meta.base_scat_psi);
    eff.damp_pole_eff = quad.damp_pole;
    eff.wet_scale = eval_crossbar_wet_scale(slots.crossbar_wet_mod);
    eff.window_depth_eff = fp16_to_f32(quad.window_depth_fp16);
    eff.ramp_rate_hz_eff = ramp_rate;
    eff.ramp_span_scale = ramp_span_scale;
    for k in 0..4 {
        eff.m_tap_eff[k] = clamp_finite_f32(
            meta.base_m_tap[k] + sanitize_finite_f32(route.m_tap_delta[k]),
            0.0,
            1.0,
            meta.base_m_tap[k],
        );
    }
    eff.m_fb_alpha = meta.m_fb_alpha;
    eff.m_fb_cos_beta = meta.m_fb_cos_beta;
    eff.m_fb_sin_beta = meta.m_fb_sin_beta;
    eff.am_depth = meta.am_depth;
    eff.eta_even = meta.eta_even;
    eff.eta_lpf_pole = meta.eta_lpf_pole_zoh;
    eff.alpha_sum_fb = meta.alpha_sum_fb;
    eff.use_bspline_window = meta.use_bspline_window;
    eff.has_wet_or_series_out = meta.has_wet_or_series_out;
    eff.cb_tap_mask = meta.cb_tap_mask;
    eff.d_os = meta.d_os;
    eff.d_os_tap = meta.d_os_tap;
}

/// Applies non-slew `ControlBus` modulation (`slots 12, 13, 15, 16..=25`) and per-quad
/// [`QuadCtrlRoute`] across all `p_q` active transport quads (`slot 22` is stage-level).
pub fn apply_transport_mod_slots(
    quads: &mut [TransportQuadHotCompact],
    metas: &[QuadColdMeta],
    p_q: usize,
    slots: &TransportModSlots,
    routes: &[QuadCtrlRoute],
    rings: (
        &mut [TransportExtRing<'_>],
        &mut [PartitionedSchroederBank<'_>],
    ),
    targets: (&mut [QuadEffectiveTargets], &mut [QuadColdRuntime]),
) {
    let (ext_rings, schroeders) = rings;
    let (effective, runtimes) = targets;
    let active_q = p_q
        .min(quads.len())
        .min(metas.len())
        .min(effective.len())
        .min(runtimes.len())
        .min(TRANSPORT_MAX_QUADS);
    let default_route = QuadCtrlRoute::default();
    for q in 0..active_q {
        let route = routes.get(q).unwrap_or(&default_route);
        latch_quad_nonslew_targets(
            &mut quads[q],
            &metas[q],
            slots,
            route,
            (ext_rings.get_mut(q), schroeders.get_mut(q)),
            &mut effective[q],
            &mut runtimes[q],
        );
    }
}

/// Applies `3 kHz` `ControlBus` modulation (`slots 12..=25` + [`QuadCtrlRoute`]), `<= 0.25` rad/tick
/// Givens slewing, continuous `freeze_mix` hold-counter release, and Schroeder gain updates.
pub fn tick_quad_3khz(
    quad: &mut TransportQuadHotCompact,
    meta: &QuadColdMeta,
    slots: &TransportModSlots,
    route: &QuadCtrlRoute,
    rings: (
        Option<&mut TransportExtRing<'_>>,
        Option<&mut PartitionedSchroederBank<'_>>,
    ),
    eff: &mut QuadEffectiveTargets,
    runtime: &mut QuadColdRuntime,
) {
    let target_psi = eval_transport_target_psi(meta.base_psi, slots.tank_psi_delta);
    let step_psi = (target_psi - quad.current_psi).clamp(-PSI_SLEW_MAX_RAD, PSI_SLEW_MAX_RAD);
    quad.current_psi = (quad.current_psi + step_psi).clamp(-PI, PI);
    (quad.cos_psi, quad.sin_psi) = algebraic_unit_rotor_f32(quad.current_psi);

    latch_quad_nonslew_targets(quad, meta, slots, route, rings, eff, runtime);
}

/// Latches bound `ControlBus` LFO increments, snapped `Q0.32` phases (when `ratio == 1.0`), and
/// Chebyshev-2 skew into `Op-T` lanes (`src in 1..=4`) strictly on `3 kHz` / init boundaries
/// (`0-ns` skip when `lfo_lane_src_packed == 0`, `ref[dsp.op-t.lfo.lane-binding]`).
#[inline(always)]
pub fn latch_bound_lfo_lanes_3khz(
    quad: &TransportQuadHotCompact,
    meta: &QuadColdMeta,
    lfo_phase_q32: &[u32; 4],
    lfo_inc_vm_q32: &[u32; 4],
    lfo_skew: &[f32; 4],
    runtime: &mut QuadColdRuntime,
) {
    let packed = quad.lfo_lane_src_packed;
    if packed == 0 {
        return;
    }
    for k in 0..4 {
        let src = (packed >> (k * 4)) & 0x0F;
        if (1..=4).contains(&src) {
            let j = usize::from(src - 1);
            let ratio = meta.base_lfo_rate_ratio[k];
            if (ratio - 1.0_f32).abs() <= 1.0e-6 {
                runtime.lfo_inc_lanes_q32[k] = lfo_inc_vm_q32[j];
                runtime.lfo_phase_lanes_q32[k] =
                    lfo_phase_q32[j].wrapping_add(u32::from(quad.lfo_phase_off_q16[k]) << 16);
            } else {
                let scaled = (f64::from(lfo_inc_vm_q32[j]) * f64::from(ratio))
                    .clamp(0.0, f64::from(u32::MAX));
                runtime.lfo_inc_lanes_q32[k] = (scaled + 0.5) as u32;
            }
            runtime.lfo_lane_skew[k] = lfo_skew[j];
        }
    }
}

/// Applies `3 kHz` `ControlBus` modulation uniformly across all `p_q` active transport quads.
pub fn tick_transport_3khz(
    quads: &mut [TransportQuadHotCompact],
    metas: &[QuadColdMeta],
    p_q: usize,
    slots: &TransportModSlots,
    routes: &[QuadCtrlRoute],
    rings: (
        &mut [TransportExtRing<'_>],
        &mut [PartitionedSchroederBank<'_>],
    ),
    targets: (&mut [QuadEffectiveTargets], &mut [QuadColdRuntime]),
) {
    let (ext_rings, schroeders) = rings;
    let (effective, runtimes) = targets;
    let active_q = p_q
        .min(quads.len())
        .min(metas.len())
        .min(effective.len())
        .min(runtimes.len())
        .min(TRANSPORT_MAX_QUADS);
    let default_route = QuadCtrlRoute::default();
    for q in 0..active_q {
        let route = routes.get(q).unwrap_or(&default_route);
        tick_quad_3khz(
            &mut quads[q],
            &metas[q],
            slots,
            route,
            (ext_rings.get_mut(q), schroeders.get_mut(q)),
            &mut effective[q],
            &mut runtimes[q],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::const_abs_f32;

    /// verify[dsp.op-t.transition.dual-mode]
    #[test]
    fn test_transport_mod_slots_extraction_and_hold_release_taper() {
        let mut t = [0.0_f32; 32];
        t[12] = 3.5;
        t[15] = 0.5;
        t[16] = -0.5;
        t[22] = -0.25;
        t[25] = 0.4;
        let slots = TransportModSlots::from_targets_32(&t);
        assert_eq!(
            (
                slots.tank_delay_mod,
                slots.crossbar_wet_mod,
                slots.op_t_freeze_mix_delta,
                slots.op_t_dry_mix_mod,
                slots.op_t_allpass_g_delta,
            ),
            (3.5, 0.5, -0.5, -0.25, 0.4)
        );

        let mut quad = TransportQuadHotCompact {
            we_hold_off: [3, 2, 1, 4],
            ..Default::default()
        };
        let meta = QuadColdMeta {
            base_freeze_mix: 1.0,
            base_lfo_rate_hz: 2.0,
            base_lfo_depths: [4.0, 2.0, 0.0, 0.0],
            ..Default::default()
        };
        let mut eff = QuadEffectiveTargets {
            mu_freeze: 1.0,
            ..Default::default()
        };
        let mut rt = QuadColdRuntime::default();
        let route = QuadCtrlRoute::default();
        latch_quad_nonslew_targets(
            &mut quad,
            &meta,
            &slots,
            &route,
            (None, None),
            &mut eff,
            &mut rt,
        );
        assert_eq!(quad.we_hold_off, [0; 4]);
        assert!(const_abs_f32(eff.mu_freeze - 0.5) < 1.0e-6);
        assert!(const_abs_f32(eff.wet_scale - 1.5) < 1.0e-6);
        assert!(const_abs_f32(eff.allpass_g_eff[0] - 0.2) < 1.0e-5);
        assert!(quad.lfo_inc_q32 > 0);
        assert_eq!(rt.lfo_inc_lanes_q32, [quad.lfo_inc_q32; 4]);

        let custom_route = QuadCtrlRoute {
            delay_oct: 2.0, // clamped to +1.5
            g_loop_delta: -0.95,
            damp_delta: 0.25,
            lfo_rate_delta: 1.0,
            lfo_depth_scale: 0.5,
            ramp_span_scale: 2.0,
            m_tap_delta: [-0.5, 0.0, -2.0, 0.5],
        };
        latch_quad_nonslew_targets(
            &mut quad,
            &meta,
            &slots,
            &custom_route,
            (None, None),
            &mut eff,
            &mut rt,
        );
        assert!((eff.delay_scale_oct - 1.5).abs() < 1.0e-6);
        assert!((quad.g_loop + 0.95).abs() < 1.0e-6);
        assert_eq!(eff.ramp_span_scale, 2.0);
        assert_eq!(eff.m_tap_eff, [0.5, 1.0, 0.0, 1.0]);
    }
}
