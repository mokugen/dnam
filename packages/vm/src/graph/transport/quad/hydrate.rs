//! Cold [`TransportQuadWire`] hydration, ZOH pole rescaling, and sample-rate reconfiguration
//! for [`super::TransportQuadHotCompact`] (`ref[dsp.op-t.ring.declaration]`).

use core::f32::consts::PI;

use dnam_kernels::{
    ETA_SHIMMER_LPF_POLE_48K, ETA_SHIMMER_MAX_F32, QUAD_FLAG_HAS_EXT, QUAD_FLAG_HOST_WRITE_LOCK,
    TANK_MAX_G_LIN_F32, TANK_MAX_SIGMA_SAT_F32, algebraic_unit_rotor_f32,
    compute_half_alpha_cubic_f32, compute_op_t_pitch_down_g_loop_eff,
    is_three_phase_barberpole_offsets,
};

use crate::bin::arena_wire::TransportQuadWire;
use crate::control::bus::laws::{quantize_transport_lfo_inc_q32, quantize_transport_ramp_inc_q32};
use crate::math::{
    DC_BLOCKER_5HZ_48K_F32, clamp_finite_f32, const_abs_f32, const_abs_f64, f32_to_fp16, floor_f32,
    fp16_to_f32, powf_f64, rcp_nr6_f64,
};
use crate::types::VmError;

use super::super::ring::{
    PartitionedSchroederBank, TRANSPORT_INLINE_QUAD0_CAP, TransportExtRing,
    compute_quad_ext_requirements, compute_schroeder_requirements,
};
use super::{
    DAMP_EFF_MAX, MIN_SIGMA_SAT_F32, QuadColdMeta, QuadHydrateConfig, TransportQuadHotCompact,
};

const R_DC_WIRE_MIN: f32 = 0.95;
const R_DC_WIRE_MAX: f32 = dnam_kernels::MAX_PARALRU_R_F32;
const LOOP_DC_ZOH_MIN: f32 = 1.0e-4;
const LOOP_DC_ZOH_MAX: f32 = 0.999_995;
const DAMP_WIRE_MAX: f32 = 0.9995;
const _: () = assert!(R_DC_WIRE_MAX == LOOP_DC_ZOH_MAX);

#[inline]
fn zoh_scale_pole(
    raw: f32,
    rho_vm: f64,
    lo: f32,
    hi: f32,
    zero_floor: f32,
    exact_48k: bool,
) -> f32 {
    if raw <= zero_floor {
        return 0.0;
    }
    if exact_48k {
        raw.clamp(lo, hi)
    } else {
        (powf_f64(f64::from(raw), rho_vm) as f32).clamp(lo, hi)
    }
}

#[inline]
fn decode_v4_ext(wire: &TransportQuadWire, quad_idx: usize) -> DecodedQuadV4Ext {
    let all_zero = wire.lfo_rate_ratio_fp16.iter().all(|v| v.get() == 0)
        && wire.m_series_fp16.iter().all(|v| v.get() == 0)
        && wire.m_tap_fp16.iter().all(|v| v.get() == 0)
        && wire.m_fb_alpha_fp16.get() == 0
        && wire.m_fb_beta_fp16.get() == 0
        && wire.am_depth_fp16.get() == 0
        && wire.eta_even_fp16.get() == 0
        && wire.alpha_sum_fb_fp16.get() == 0
        && wire.freeze_ortho_mix_fp16.get() == 0;
    if all_zero {
        return DecodedQuadV4Ext {
            base_lfo_rate_ratio: [1.0; 4],
            m_series_row: [0.0; 3],
            base_m_tap: [1.0; 4],
            m_fb_alpha: 1.0,
            m_fb_cos_beta: 1.0,
            m_fb_sin_beta: 0.0,
            am_depth: 0.0,
            eta_even: 0.0,
            alpha_sum_fb: 0.0,
            freeze_ortho_mix: 0.0,
        };
    }

    let mut base_lfo_rate_ratio = [1.0_f32; 4];
    let mut base_m_tap = [0.0_f32; 4];
    for k in 0..4 {
        let ratio_bits = wire.lfo_rate_ratio_fp16[k].get();
        base_lfo_rate_ratio[k] = if ratio_bits == 0 {
            1.0
        } else {
            clamp_finite_f32(fp16_to_f32(ratio_bits), 0.0, 16.0, 1.0)
        };
        base_m_tap[k] = clamp_finite_f32(fp16_to_f32(wire.m_tap_fp16[k].get()), 0.0, 1.0, 0.0);
    }

    let dec_series =
        |i: usize| clamp_finite_f32(fp16_to_f32(wire.m_series_fp16[i].get()), -2.0, 2.0, 0.0);
    let m_series_row = match quad_idx {
        1 => [dec_series(0), 0.0, 0.0],
        2 => [dec_series(1), dec_series(2), 0.0],
        3 => [dec_series(3), dec_series(4), dec_series(5)],
        _ => [0.0; 3],
    };

    let m_fb_alpha = clamp_finite_f32(fp16_to_f32(wire.m_fb_alpha_fp16.get()), 0.0, 1.0, 1.0);
    let m_fb_beta = clamp_finite_f32(fp16_to_f32(wire.m_fb_beta_fp16.get()), -PI, PI, 0.0);
    let (m_fb_cos_beta, m_fb_sin_beta) = algebraic_unit_rotor_f32(m_fb_beta);
    let am_depth = clamp_finite_f32(fp16_to_f32(wire.am_depth_fp16.get()), -1.0, 1.0, 0.0);
    let eta_even = clamp_finite_f32(
        fp16_to_f32(wire.eta_even_fp16.get()),
        -ETA_SHIMMER_MAX_F32,
        ETA_SHIMMER_MAX_F32,
        0.0,
    );
    let alpha_sum_fb = clamp_finite_f32(fp16_to_f32(wire.alpha_sum_fb_fp16.get()), -0.5, 0.5, 0.0);
    let freeze_ortho_mix =
        clamp_finite_f32(fp16_to_f32(wire.freeze_ortho_mix_fp16.get()), 0.0, 1.0, 0.0);

    DecodedQuadV4Ext {
        base_lfo_rate_ratio,
        m_series_row,
        base_m_tap,
        m_fb_alpha,
        m_fb_cos_beta,
        m_fb_sin_beta,
        am_depth,
        eta_even,
        alpha_sum_fb,
        freeze_ortho_mix,
    }
}

struct DecodedQuadV4Ext {
    base_lfo_rate_ratio: [f32; 4],
    m_series_row: [f32; 3],
    base_m_tap: [f32; 4],
    m_fb_alpha: f32,
    m_fb_cos_beta: f32,
    m_fb_sin_beta: f32,
    am_depth: f32,
    eta_even: f32,
    alpha_sum_fb: f32,
    freeze_ortho_mix: f32,
}

impl TransportQuadHotCompact {
    /// Cold hydration from [`TransportQuadWire`] into [`TransportQuadHotCompact`] and [`QuadColdMeta`].
    pub fn from_wire(
        wire: &TransportQuadWire,
        cfg: &QuadHydrateConfig,
    ) -> Result<(Self, QuadColdMeta), VmError> {
        let mut hot = Self::default();
        let meta = hot.apply_wire(wire, cfg)?;
        Ok((hot, meta))
    }

    /// Re-hydrates all parameters from `wire` according to [`QuadHydrateConfig`].
    pub fn apply_wire(
        &mut self,
        wire: &TransportQuadWire,
        cfg: &QuadHydrateConfig,
    ) -> Result<QuadColdMeta, VmError> {
        if !cfg.fs_vm.is_finite()
            || cfg.fs_vm <= 0.0
            || !cfg.rho_vm.is_finite()
            || cfg.rho_vm <= 0.0
        {
            return Err(VmError::InvalidSampleRate);
        }
        let (inv_fs_vm, scale) = (rcp_nr6_f64(cfg.fs_vm), rcp_nr6_f64(cfg.rho_vm));
        let exact_48k = const_abs_f64(cfg.rho_vm - 1.0) < 1.0e-12;
        let (has_ext, cap) = compute_quad_ext_requirements(
            wire,
            cfg.quad_idx,
            cfg.rho_vm,
            cfg.declared_max_delay_48k,
            cfg.ext_ring_pow2_frames,
        );

        let wet_dc_base = if cfg.dc_blocker_pole_5hz > 0.8
            && cfg.dc_blocker_pole_5hz < 1.0
            && cfg.dc_blocker_pole_5hz.is_finite()
        {
            cfg.dc_blocker_pole_5hz
        } else {
            DC_BLOCKER_5HZ_48K_F32
        };
        let raw_r_dc = clamp_finite_f32(
            wire.r_dc.get(),
            R_DC_WIRE_MIN,
            R_DC_WIRE_MAX,
            DC_BLOCKER_5HZ_48K_F32,
        );
        let raw_damp = clamp_finite_f32(wire.damp_pole.get(), 0.0, DAMP_WIRE_MAX, 0.0);

        self.r_dc = zoh_scale_pole(
            raw_r_dc,
            cfg.rho_vm,
            LOOP_DC_ZOH_MIN,
            LOOP_DC_ZOH_MAX,
            -1.0,
            exact_48k,
        );
        self.wet_dc_pole = zoh_scale_pole(
            wet_dc_base,
            cfg.rho_vm,
            LOOP_DC_ZOH_MIN,
            LOOP_DC_ZOH_MAX,
            -1.0,
            exact_48k,
        );
        self.damp_pole = zoh_scale_pole(raw_damp, cfg.rho_vm, 0.0, DAMP_EFF_MAX, 1.0e-7, exact_48k);

        let (mut base_lfo_depths, mut base_input_gains) = ([0.0_f32; 4], [0.0_f32; 4]);
        let lfo_cap_max = (512.0_f32).min(floor_f32((cap as f32) * 0.25));
        let mut is_cold_mod = false;
        for k in 0..4 {
            let lfo_w =
                clamp_finite_f32(fp16_to_f32(wire.lfo_depths_fp16[k].get()), 0.0, 512.0, 0.0);
            let span_w = clamp_finite_f32(wire.ramp_spans_samples[k].get(), 0.0, 48_000.0, 0.0);
            is_cold_mod |= lfo_w > 0.0 || span_w > 0.0;
            base_lfo_depths[k] =
                clamp_finite_f32((f64::from(lfo_w) * scale) as f32, 0.0, lfo_cap_max, 0.0);
            self.lfo_depths_fp16[k] = f32_to_fp16(base_lfo_depths[k]);
            self.lfo_phase_off_q16[k] = wire.lfo_phase_off_q16[k].get();
            self.ramp_phase_off_q16[k] = wire.ramp_phase_off_q16[k].get();
            base_input_gains[k] =
                clamp_finite_f32(fp16_to_f32(wire.input_gains_fp16[k].get()), -2.0, 2.0, 0.0);
            self.input_gains_fp16[k] = f32_to_fp16(base_input_gains[k]);
            self.wet_tap_l_fp16[k] = f32_to_fp16(clamp_finite_f32(
                fp16_to_f32(wire.wet_tap_l_fp16[k].get()),
                -2.0,
                2.0,
                0.0,
            ));
            self.wet_tap_r_fp16[k] = f32_to_fp16(clamp_finite_f32(
                fp16_to_f32(wire.wet_tap_r_fp16[k].get()),
                -2.0,
                2.0,
                0.0,
            ));
        }

        let max_tau = (cap - if is_cold_mod { 3 } else { 2 }) as f32;
        let max_span = (max_tau - 5.0).max(0.0);
        for k in 0..4 {
            let d_w = clamp_finite_f32(wire.delay_samples[k].get(), 5.0, 240_000.0, 5.0);
            let s_w = clamp_finite_f32(wire.ramp_spans_samples[k].get(), 0.0, 48_000.0, 0.0);
            self.delay_samples[k] = ((f64::from(d_w) * scale) as f32).clamp(5.0, max_tau);
            self.ramp_spans_samples[k] = ((f64::from(s_w) * scale) as f32).clamp(0.0, max_span);
        }

        let base_g_loop = clamp_finite_f32(
            wire.g_loop.get(),
            -TANK_MAX_G_LIN_F32,
            TANK_MAX_G_LIN_F32,
            0.0,
        );
        self.g_loop = base_g_loop;

        let sigma_sat = clamp_finite_f32(
            fp16_to_f32(wire.sigma_knee_fp16.get()),
            MIN_SIGMA_SAT_F32,
            TANK_MAX_SIGMA_SAT_F32,
            TANK_MAX_SIGMA_SAT_F32,
        );
        self.sigma_sat_fp16 = f32_to_fp16(sigma_sat);
        let sigma_q = fp16_to_f32(self.sigma_sat_fp16);
        let inv_sigma_23 = (2.0_f64 * rcp_nr6_f64(3.0 * f64::from(sigma_q))) as f32;
        self.inv_sigma_23_fp16 = f32_to_fp16(inv_sigma_23);

        let base_freeze_mix =
            clamp_finite_f32(fp16_to_f32(wire.freeze_mix_fp16.get()), 0.0, 1.0, 0.0);
        self.freeze_mix_fp16 = f32_to_fp16(base_freeze_mix);
        let freeze_q = fp16_to_f32(self.freeze_mix_fp16);

        let base_psi = clamp_finite_f32(fp16_to_f32(wire.fb_psi_fp16.get()), -PI, PI, 0.0);
        let base_scat_psi = clamp_finite_f32(fp16_to_f32(wire.scat_psi_fp16.get()), -PI, PI, 0.0);
        self.base_psi_fp16 = f32_to_fp16(base_psi);
        self.current_psi = base_psi;
        (self.cos_psi, self.sin_psi) = algebraic_unit_rotor_f32(base_psi);

        let base_window_depth =
            clamp_finite_f32(fp16_to_f32(wire.window_depth_fp16.get()), 0.0, 1.0, 0.0);
        self.window_depth_fp16 = f32_to_fp16(base_window_depth);

        let v4 = decode_v4_ext(wire, cfg.quad_idx);
        let eta_lpf_pole_zoh = zoh_scale_pole(
            ETA_SHIMMER_LPF_POLE_48K,
            cfg.rho_vm,
            LOOP_DC_ZOH_MIN,
            LOOP_DC_ZOH_MAX,
            -1.0,
            exact_48k,
        );

        let base_lfo_rate_hz = clamp_finite_f32(wire.lfo_rate_hz.get(), 0.0, 16.0, 0.0);
        let base_ramp_rate_hz = clamp_finite_f32(wire.ramp_rate_hz.get(), -64.0, 64.0, 0.0);
        let max_lfo = base_lfo_depths.iter().copied().fold(0.0_f32, f32::max).max(
            if const_abs_f32(v4.am_depth) > 0.0 {
                1.0
            } else {
                0.0
            },
        );
        self.lfo_inc_q32 = quantize_transport_lfo_inc_q32(base_lfo_rate_hz, max_lfo, inv_fs_vm);
        self.ramp_inc_q32 = quantize_transport_ramp_inc_q32(base_ramp_rate_hz, inv_fs_vm);
        let g_eff_cold = compute_op_t_pitch_down_g_loop_eff(
            base_g_loop,
            self.ramp_spans_samples,
            self.ramp_inc_q32,
        );
        self.half_alpha_cubic_fp16 =
            f32_to_fp16(compute_half_alpha_cubic_f32(g_eff_cold, freeze_q));

        self.flags = if has_ext { QUAD_FLAG_HAS_EXT } else { 0 };
        self._pad8 = 0;
        self.lfo_lane_src_packed = wire.lfo_lane_src_packed.get();
        let (_, base_allpass_g, _, _) = compute_schroeder_requirements(wire, cfg.rho_vm);
        let has_wet_taps = self.wet_tap_l_fp16.iter().any(|&w| (w & 0x7FFF) != 0)
            || self.wet_tap_r_fp16.iter().any(|&w| (w & 0x7FFF) != 0);

        Ok(QuadColdMeta {
            quad_idx: cfg.quad_idx as u8,
            cap,
            base_g_loop,
            base_damp_pole_zoh: self.damp_pole,
            base_lfo_rate_hz,
            base_ramp_rate_hz,
            base_freeze_mix: freeze_q,
            base_psi,
            base_scat_psi,
            base_window_depth,
            inv_fs_vm,
            scale_inv_rho_vm: scale as f32,
            base_lfo_depths,
            base_input_gains,
            base_allpass_g,
            base_lfo_rate_ratio: v4.base_lfo_rate_ratio,
            m_series_row: v4.m_series_row,
            base_m_tap: v4.base_m_tap,
            m_fb_alpha: v4.m_fb_alpha,
            m_fb_cos_beta: v4.m_fb_cos_beta,
            m_fb_sin_beta: v4.m_fb_sin_beta,
            am_depth: v4.am_depth,
            eta_even: v4.eta_even,
            eta_lpf_pole_zoh,
            alpha_sum_fb: v4.alpha_sum_fb,
            freeze_ortho_mix: v4.freeze_ortho_mix,
            use_bspline_window: is_three_phase_barberpole_offsets(self.ramp_phase_off_q16),
            has_wet_or_series_out: has_wet_taps || const_abs_f32(v4.alpha_sum_fb) > 0.0,
            cb_tap_mask: 0,
            d_os: 0.0,
            d_os_tap: [0.0; 4],
        })
    }

    /// Re-hydrates a quad for a new sample rate while zero-resetting dynamic runtime state
    /// and preserving `HOST_WRITE_LOCK` (bit 2).
    pub fn reconfigure_sample_rate(
        &mut self,
        wire: &TransportQuadWire,
        cfg: &QuadHydrateConfig,
        ext_ring: Option<&mut TransportExtRing<'_>>,
        inline_q0_ring: Option<&mut [[u16; 4]; TRANSPORT_INLINE_QUAD0_CAP]>,
        mut schroeder: Option<&mut PartitionedSchroederBank<'_>>,
    ) -> Result<QuadColdMeta, VmError> {
        if let Some(ap) = schroeder.as_deref_mut() {
            ap.reconfigure_sample_rate(wire, cfg.rho_vm)?;
        }
        let host_lock = self.flags & QUAD_FLAG_HOST_WRITE_LOCK;
        let meta = self.apply_wire(wire, cfg)?;
        self.flags |= host_lock;
        self.reset(ext_ring, inline_q0_ring, schroeder);
        Ok(meta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::const_abs_f32;
    use dnam_kernels::TANK_MAX_SIGMA_SAT_FP16;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16};

    /// verify[dsp.zoh.op-t-delays]
    #[test]
    fn test_wire_hydration_sigma_sat_freeze_mix_and_zoh_bounds() {
        let mut w0 = TransportQuadWire::new_zeroed();
        w0.delay_samples = [23.0, 31.0, 41.0, 47.0].map(F32::new);
        (w0.g_loop, w0.r_dc, w0.damp_pole) = (F32::new(0.85), F32::new(0.5), F32::new(0.2));
        w0.sigma_knee_fp16 = U16::new(0x7E00); // NaN fallback -> TANK_MAX_SIGMA_SAT_FP16 (0x3BE0).
        w0.freeze_mix_fp16 = U16::new(0x7E00); // NaN fallback -> 0.0.

        let cfg0 = QuadHydrateConfig {
            quad_idx: 0,
            fs_vm: 48_000.0,
            rho_vm: 1.0,
            declared_max_delay_48k: 47,
            ext_ring_pow2_frames: 0,
            dc_blocker_pole_5hz: DC_BLOCKER_5HZ_48K_F32,
        };
        let (q0, meta0) = TransportQuadHotCompact::from_wire(&w0, &cfg0).unwrap();
        assert_eq!(
            (
                q0.sigma_sat_fp16,
                q0.freeze_mix_fp16,
                meta0.base_freeze_mix,
                q0.r_dc,
                q0.flags & QUAD_FLAG_HAS_EXT,
            ),
            (TANK_MAX_SIGMA_SAT_FP16, 0x0000, 0.0, 0.95, 0)
        );
        let inv_23_err =
            const_abs_f32(fp16_to_f32(q0.inv_sigma_23_fp16) - 2.0 / (3.0 * TANK_MAX_SIGMA_SAT_F32));
        assert!(inv_23_err < 1.0e-3);

        w0.sigma_knee_fp16 = U16::new(f32_to_fp16(1.0e-5)); // Clamps up to 1e-3.
        w0.freeze_mix_fp16 = U16::new(f32_to_fp16(0.5));
        let (mut q_clamped, meta_clamped) = TransportQuadHotCompact::from_wire(&w0, &cfg0).unwrap();
        assert!(const_abs_f32(fp16_to_f32(q_clamped.sigma_sat_fp16) - 1.0e-3) < 1.0e-5);
        assert!(const_abs_f32(fp16_to_f32(q_clamped.inv_sigma_23_fp16) - 2.0 / 3.0e-3) < 1.0);
        assert_eq!(meta_clamped.base_freeze_mix, 0.5);

        q_clamped.set_host_write_lock(true, None, 0.5);
        let meta_reconf = q_clamped
            .reconfigure_sample_rate(
                &w0,
                &QuadHydrateConfig {
                    fs_vm: 96_000.0,
                    rho_vm: 0.5,
                    ..cfg0
                },
                None,
                None,
                None,
            )
            .unwrap();
        assert_eq!(meta_reconf.cap, 128);
        assert_ne!(q_clamped.flags & QUAD_FLAG_HOST_WRITE_LOCK, 0);

        // Verify passive feed-forward high-pole hydration (0.999995 = MAX_PARALRU_R_F32) at 48 kHz
        // and bounded ZOH rescaling at 96 kHz.
        let mut w_hi = TransportQuadWire::new_zeroed();
        w_hi.delay_samples = [53.0, 67.0, 79.0, 89.0].map(F32::new);
        w_hi.r_dc = F32::new(dnam_kernels::MAX_PARALRU_R_F32);
        let cfg_hi_48 = QuadHydrateConfig {
            dc_blocker_pole_5hz: dnam_kernels::MAX_PARALRU_R_F32,
            ..cfg0
        };
        let (q_hi_48, _) = TransportQuadHotCompact::from_wire(&w_hi, &cfg_hi_48).unwrap();
        assert_eq!(q_hi_48.r_dc, dnam_kernels::MAX_PARALRU_R_F32);
        assert_eq!(q_hi_48.wet_dc_pole, dnam_kernels::MAX_PARALRU_R_F32);
        let (q_hi_96, _) = TransportQuadHotCompact::from_wire(
            &w_hi,
            &QuadHydrateConfig {
                fs_vm: 96_000.0,
                rho_vm: 0.5,
                ..cfg_hi_48
            },
        )
        .unwrap();
        assert!(q_hi_96.r_dc <= LOOP_DC_ZOH_MAX && q_hi_96.wet_dc_pole <= LOOP_DC_ZOH_MAX);

        assert_eq!(
            TransportQuadHotCompact::from_wire(&w0, &QuadHydrateConfig { fs_vm: 0.0, ..cfg0 },)
                .unwrap_err(),
            VmError::InvalidSampleRate
        );
    }

    #[test]
    fn test_v4_ext_legacy_all_zero_vs_explicit_decode_and_bipolar_clamps() {
        let cfg0 = QuadHydrateConfig {
            quad_idx: 2,
            fs_vm: 48_000.0,
            rho_vm: 1.0,
            declared_max_delay_48k: 64,
            ext_ring_pow2_frames: 7,
            dc_blocker_pole_5hz: DC_BLOCKER_5HZ_48K_F32,
        };
        let mut legacy = TransportQuadWire::new_zeroed();
        legacy.delay_samples = [40.0; 4].map(F32::new);
        legacy.g_loop = F32::new(-1.5);
        legacy.ramp_rate_hz = F32::new(-72.0);
        let (q_leg, m_leg) = TransportQuadHotCompact::from_wire(&legacy, &cfg0).unwrap();
        assert!((q_leg.g_loop + TANK_MAX_G_LIN_F32).abs() < 1.0e-7);
        assert_eq!(m_leg.base_ramp_rate_hz, -64.0);
        assert_eq!(m_leg.base_lfo_rate_ratio, [1.0; 4]);
        assert_eq!(m_leg.base_m_tap, [1.0; 4]);
        assert_eq!(m_leg.m_fb_alpha, 1.0);
        assert_eq!(m_leg.m_fb_cos_beta, 1.0);
        assert_eq!(m_leg.m_fb_sin_beta, 0.0);

        let mut v4w = legacy;
        v4w.lfo_rate_hz = F32::new(4.0);
        v4w.am_depth_fp16 = U16::new(f32_to_fp16(0.5));
        v4w.m_fb_alpha_fp16 = U16::new(0); // explicit 0.0 SO(4) when [128..168) is nonzero
        v4w.m_fb_beta_fp16 = U16::new(f32_to_fp16(0.5));
        v4w.m_tap_fp16 = [1.0, 0.25, 0.0, 0.75].map(|v| U16::new(f32_to_fp16(v)));
        v4w.lfo_rate_ratio_fp16 = [0.0, 1.5, 2.0, 0.5].map(|v| U16::new(f32_to_fp16(v)));
        v4w.m_series_fp16 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6].map(|v| U16::new(f32_to_fp16(v)));
        v4w.eta_even_fp16 = U16::new(f32_to_fp16(-0.3));
        v4w.alpha_sum_fb_fp16 = U16::new(f32_to_fp16(0.25));
        v4w.freeze_ortho_mix_fp16 = U16::new(f32_to_fp16(0.8));
        let (q_v4, m_v4) = TransportQuadHotCompact::from_wire(&v4w, &cfg0).unwrap();
        assert!(
            q_v4.lfo_inc_q32 > 0,
            "AM depth must drive LFO even at zero depth"
        );
        assert_eq!(m_v4.m_fb_alpha, 0.0);
        assert!(
            const_abs_f32(
                m_v4.m_fb_cos_beta * m_v4.m_fb_cos_beta + m_v4.m_fb_sin_beta * m_v4.m_fb_sin_beta
                    - 1.0
            ) < 1.0e-5
        );
        assert_eq!(m_v4.base_lfo_rate_ratio[0], 1.0);
        assert_eq!(m_v4.base_lfo_rate_ratio[1], 1.5);
        assert_eq!(m_v4.base_m_tap, [1.0, 0.25, 0.0, 0.75]);
        assert!((m_v4.m_series_row[0] - 0.2).abs() < 1.0e-3);
        assert!((m_v4.m_series_row[1] - 0.3).abs() < 1.0e-3);
    }
}
