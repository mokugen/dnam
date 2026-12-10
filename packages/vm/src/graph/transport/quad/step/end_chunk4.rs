//! Quad-major 4-frame `Op-T` post-convolver output projection and End-of-Frame feedback +
//! hoisted ring writeback (`0-ULP` bit-identical to four sequential [`super`] calls,
//! `#![no_std]`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use dnam_kernels::{
    OpTFeedbackParams, OpTFeedbackState, compute_freeze_r_hold_vec4, scrub_and_flush_f32_bits,
    step_op_t_feedback_vec4, step_op_t_wet_dc_stereo_f32,
};

use crate::math::{FP16_MAX_FINITE_F32, MathBackend, SimdVec4, clamp_finite_f32};

use super::super::super::ring::{
    ExtRingWriteView, TRANSPORT_INLINE_QUAD0_CAP, f32_to_fp16_rtz_with_sat,
};
use super::super::{
    QuadColdRuntime, QuadEffectiveTargets, QuadRingMut, QuadTopRead, TransportQuadHotCompact,
};

#[inline(always)]
fn write_fp16_frame(dst: &mut [u16; 4], raw_vals: [f32; 4]) -> bool {
    let mut sat = false;
    for k in 0..4 {
        let (h, did_sat) = f32_to_fp16_rtz_with_sat(scrub_and_flush_f32_bits(raw_vals[k]));
        dst[k] = h;
        sat |= did_sat;
    }
    sat
}

#[inline(always)]
fn write_f32_frame(dst: &mut [f32; 4], clamped_vals: [f32; 4]) {
    for k in 0..4 {
        dst[k] = scrub_and_flush_f32_bits(clamped_vals[k])
            .clamp(-FP16_MAX_FINITE_F32, FP16_MAX_FINITE_F32);
    }
}

#[inline(always)]
fn write_ring_chunk4(
    ring: &mut QuadRingMut<'_, '_>,
    wr0: u32,
    mask: u32,
    raw_4: &[[f32; 4]; 4],
    clamped_4: &[[f32; 4]; 4],
) -> bool {
    match ring {
        QuadRingMut::Inline(inline_ring) => {
            const INLINE_MASK: usize = TRANSPORT_INLINE_QUAD0_CAP - 1;
            let mut sat = false;
            for f in 0..4 {
                let idx = (wr0.wrapping_sub(f as u32) as usize) & INLINE_MASK;
                sat |= write_fp16_frame(&mut inline_ring[idx], raw_4[f]);
            }
            sat
        }
        QuadRingMut::Ext(ext) => match ext.write_view() {
            ExtRingWriteView::Fp16 {
                frames,
                mask: ext_mask,
            } => {
                if frames.len() <= ext_mask {
                    return false;
                }
                let mut sat = false;
                for f in 0..4 {
                    let idx = (wr0.wrapping_sub(f as u32) as usize) & ext_mask;
                    sat |= write_fp16_frame(&mut frames[idx], raw_4[f]);
                }
                sat
            }
            ExtRingWriteView::F32 {
                frames,
                mask: ext_mask,
            } => {
                if frames.len() <= ext_mask {
                    return false;
                }
                for f in 0..4 {
                    let idx = (wr0.wrapping_sub(f as u32) as usize) & ext_mask;
                    write_f32_frame(&mut frames[idx], clamped_4[f]);
                }
                false
            }
            ExtRingWriteView::None => false,
            ExtRingWriteView::Short => {
                let mut sat = false;
                let use_f32 = ext.is_f32_storage();
                for f in 0..4 {
                    let wr = wr0.wrapping_sub(f as u32) & mask;
                    sat |= ext.write_frame(wr, if use_f32 { clamped_4[f] } else { raw_4[f] });
                }
                sat
            }
        },
    }
}

impl TransportQuadHotCompact {
    /// Quad-major 4-frame post-convolver pure-wet output projection with hoisted `wet_tap`
    /// `fp16` decoding (`0-ULP` identical to 4 sequential [`Self::finish_post_convolver_output`]).
    #[inline(always)]
    pub(crate) fn finish_post_convolver_output_chunk4<B: MathBackend>(
        &mut self,
        eff: &QuadEffectiveTargets,
        reads: &[QuadTopRead; 4],
    ) -> [(f32, f32); 4] {
        let m_tap_vec = B::Vec4::load(&eff.m_tap_eff);
        let wl_base = m_tap_vec.mul(B::fp16x4_to_vec4(&self.wet_tap_l_fp16));
        let wr_base = m_tap_vec.mul(B::fp16x4_to_vec4(&self.wet_tap_r_fp16));
        let has_am = eff.am_depth != 0.0;
        let am = B::Vec4::splat(eff.am_depth);
        let ones = B::Vec4::splat(1.0);
        let mut out = [(0.0_f32, 0.0_f32); 4];
        for f in 0..4 {
            let v_read_vec = B::Vec4::load(&reads[f].v_read);
            let (wl, wr) = if has_am {
                (
                    wl_base.mul(ones.fma(am, B::Vec4::load(&reads[f].c_lfo))),
                    wr_base.mul(ones.fma(am, B::Vec4::load(&reads[f].s_lfo))),
                )
            } else {
                (wl_base, wr_base)
            };
            let (y_raw_l, y_raw_r) = v_read_vec.mul(wl).horizontal_sum_pair(v_read_vec.mul(wr));
            out[f] = step_op_t_wet_dc_stereo_f32(
                (y_raw_l, y_raw_r),
                eff.cos_psi,
                eff.sin_psi,
                self.wet_dc_pole,
                &mut self.wet_dc_x,
                &mut self.wet_dc_y,
            );
        }
        out
    }

    /// Quad-major 4-frame End-of-Frame feedback + hoisted ring writeback (`0-ULP` identical to
    /// 4 sequential [`Self::step_end_of_frame_write`] calls).
    #[inline(always)]
    pub(crate) fn step_end_of_frame_write_chunk4<B: MathBackend>(
        &mut self,
        mut ring: QuadRingMut<'_, '_>,
        eff: &QuadEffectiveTargets,
        reads: &[QuadTopRead; 4],
        x_q_lr: [(f32, f32); 4],
        s_sum_lr: [(f32, f32); 4],
        runtime: &mut QuadColdRuntime,
    ) -> bool {
        if self.is_zero_ulp_hold(eff) {
            return false;
        }
        let mask = (ring.cap() - 1) as u32;
        let wr0 = self.write_ptr;
        if self.is_unitary_freeze(eff) {
            let mut hold_4 = [[0.0_f32; 4]; 4];
            for f in 0..4 {
                hold_4[f] = compute_freeze_r_hold_vec4(
                    B::Vec4::load(&reads[f].r_win),
                    eff.freeze_ortho_mix,
                )
                .to_array();
            }
            let sat = write_ring_chunk4(&mut ring, wr0, mask, &hold_4, &hold_4);
            self.write_ptr = wr0.wrapping_sub(4) & mask;
            return sat;
        }

        let mu = clamp_finite_f32(eff.mu_freeze, 0.0, 1.0, 0.0);
        let mut params = OpTFeedbackParams {
            g_inj: B::Vec4::load(&eff.input_gains_eff),
            g_loop_eff: eff.g_loop_eff,
            sigma_sat: eff.sigma_sat,
            inv_sigma_23: eff.inv_sigma_23,
            mu_freeze: mu,
            cos_psi: eff.cos_psi,
            sin_psi: eff.sin_psi,
            damp_pole_eff: eff.damp_pole_eff,
            r_dc: self.r_dc,
            m_fb_alpha: eff.m_fb_alpha,
            m_fb_cos_beta: eff.m_fb_cos_beta,
            m_fb_sin_beta: eff.m_fb_sin_beta,
            eta_even: eff.eta_even,
            eta_lpf_pole: eff.eta_lpf_pole,
            extra_inj: B::Vec4::zero(),
            freeze_ortho_mix: eff.freeze_ortho_mix,
        };
        let mut fb_state = OpTFeedbackState {
            damp_state: B::Vec4::load(&self.damp_state),
            dc_x_prev: B::Vec4::load(&self.dc_x_prev),
            dc_y_prev: B::Vec4::load(&self.dc_y_prev),
            eta_lpf_state: B::Vec4::load(&runtime.eta_lpf_state),
        };
        let mut raw_4 = [[0.0_f32; 4]; 4];
        let mut clamped_4 = [[0.0_f32; 4]; 4];
        let mu_v = B::Vec4::splat(mu);
        let om_mu_v = B::Vec4::splat(1.0 - mu);
        for f in 0..4 {
            params.extra_inj = B::Vec4::splat_pair(s_sum_lr[f].0, s_sum_lr[f].1);
            let v_read_vec = B::Vec4::load(&reads[f].v_read);
            let r_win_vec = B::Vec4::load(&reads[f].r_win);
            let y_clamped =
                step_op_t_feedback_vec4(v_read_vec, r_win_vec, x_q_lr[f], &params, &mut fb_state);
            clamped_4[f] = y_clamped.to_array();
            raw_4[f] = if mu <= 0.0 {
                fb_state.dc_y_prev.to_array()
            } else {
                let r_hold = compute_freeze_r_hold_vec4(r_win_vec, eff.freeze_ortho_mix);
                om_mu_v.mul(fb_state.dc_y_prev).fma(mu_v, r_hold).to_array()
            };
        }
        fb_state.damp_state.store(&mut self.damp_state);
        fb_state.dc_x_prev.store(&mut self.dc_x_prev);
        fb_state.dc_y_prev.store(&mut self.dc_y_prev);
        fb_state.eta_lpf_state.store(&mut runtime.eta_lpf_state);

        let sat = write_ring_chunk4(&mut ring, wr0, mask, &raw_4, &clamped_4);
        self.write_ptr = wr0.wrapping_sub(4) & mask;
        sat
    }
}

#[cfg(test)]
mod tests {
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::F32;

    use super::*;
    use crate::bin::arena_wire::{TRANSPORT_FLAG_EXT_F32, TransportQuadWire};
    use crate::graph::transport::ring::{ExtRingAllocSpec, TransportExtRing};
    use crate::math::{DefaultMathBackend, f32_to_fp16};

    fn make_ext_ring(flags: u8, want_none: bool) -> TransportExtRing<'static> {
        if want_none {
            return TransportExtRing::none();
        }
        let mut wire = TransportQuadWire::new_zeroed();
        wire.delay_samples = [12.0, 16.0, 20.0, 24.0].map(F32::new);
        wire.flags = flags;
        TransportExtRing::new_owned_with_headroom(
            &wire,
            &ExtRingAllocSpec {
                quad_idx: 1,
                rho_vm: 1.0,
                declared_max_delay_48k: 128,
                ext_ring_pow2_frames: 7,
                active_cap: Some(128),
                min_fp16_frames: 0,
                min_f32_frames: 0,
            },
        )
        .unwrap()
    }

    #[test]
    fn test_end_chunk4_0ulp_parity_across_storage_and_freeze_modes() {
        let mut inline_a = [[0_u16; 4]; TRANSPORT_INLINE_QUAD0_CAP];
        let mut inline_b = inline_a;
        let reads = [QuadTopRead {
            v_read: [0.2, -0.3, 0.4, -0.1],
            r_win: [0.15, -0.25, 0.35, -0.05],
            cb_v_read: [0.0; 4],
            c_lfo: [0.8, 0.6, -0.8, -0.6],
            s_lfo: [0.6, -0.8, 0.6, -0.8],
        }; 4];
        let x_q = [(0.2, -0.1), (-0.3, 0.4), (0.5, 0.25), (-0.15, -0.35)];
        let s_sum = [(0.05, -0.02), (0.01, 0.03), (-0.04, 0.02), (0.0, -0.01)];

        for &(am_depth, mu_freeze) in &[(0.0, 0.0), (0.35, 0.4), (0.0, 1.0 - 1.0e-7)] {
            let mut qa = TransportQuadHotCompact {
                write_ptr: 9,
                wet_tap_l_fp16: [0.3, -0.25, 0.4, -0.15].map(f32_to_fp16),
                wet_tap_r_fp16: [-0.2, 0.35, -0.1, 0.45].map(f32_to_fp16),
                r_dc: 0.995,
                wet_dc_pole: 0.999,
                ..Default::default()
            };
            let mut qb = qa;
            let eff = QuadEffectiveTargets {
                am_depth,
                mu_freeze,
                m_tap_eff: [0.9, 0.8, 0.7, 0.6],
                input_gains_eff: [0.5, -0.4, 0.3, -0.2],
                g_loop_eff: 0.55,
                sigma_sat: 1.2,
                inv_sigma_23: 0.55,
                cos_psi: 0.8,
                sin_psi: 0.6,
                damp_pole_eff: 0.7,
                m_fb_alpha: 0.85,
                m_fb_cos_beta: 0.9,
                m_fb_sin_beta: 0.435_889_9,
                eta_even: 0.15,
                eta_lpf_pole: 0.8,
                freeze_ortho_mix: 0.25,
                ..Default::default()
            };
            let mut rta = QuadColdRuntime::default();
            let mut rtb = rta;
            let y_c = qa.finish_post_convolver_output_chunk4::<DefaultMathBackend>(&eff, &reads);
            for f in 0..4 {
                let y_s = qb.finish_post_convolver_output::<DefaultMathBackend>(&eff, &reads[f]);
                assert_eq!(y_c[f].0.to_bits(), y_s.0.to_bits());
                assert_eq!(y_c[f].1.to_bits(), y_s.1.to_bits());
            }
            let sa = qa.step_end_of_frame_write_chunk4::<DefaultMathBackend>(
                QuadRingMut::Inline(&mut inline_a),
                &eff,
                &reads,
                x_q,
                s_sum,
                &mut rta,
            );
            let mut sb = false;
            for f in 0..4 {
                sb |= qb.step_end_of_frame_write::<DefaultMathBackend>(
                    QuadRingMut::Inline(&mut inline_b),
                    &eff,
                    reads[f],
                    x_q[f],
                    s_sum[f],
                    &mut rtb,
                );
            }
            assert_eq!(sa, sb);
            assert_eq!(inline_a, inline_b);
            assert_eq!(qa, qb);
        }

        // ExtFp16, ExtF32, and ExtNone writeback parity
        for &(flags, want_none) in &[(0_u8, false), (TRANSPORT_FLAG_EXT_F32, false), (0_u8, true)] {
            let mut ext_a = make_ext_ring(flags, want_none);
            let mut ext_b = make_ext_ring(flags, want_none);
            let mut qa = TransportQuadHotCompact {
                write_ptr: 17,
                r_dc: 0.995,
                ..Default::default()
            };
            let mut qb = qa;
            let eff = QuadEffectiveTargets {
                input_gains_eff: [0.5, -0.4, 0.3, -0.2],
                g_loop_eff: 0.4,
                sigma_sat: 1.2,
                inv_sigma_23: 0.55,
                cos_psi: 0.8,
                sin_psi: 0.6,
                damp_pole_eff: 0.7,
                m_fb_alpha: 0.85,
                m_fb_cos_beta: 0.9,
                m_fb_sin_beta: 0.435_889_9,
                ..Default::default()
            };
            let mut rta = QuadColdRuntime::default();
            let mut rtb = rta;
            let sa = qa.step_end_of_frame_write_chunk4::<DefaultMathBackend>(
                QuadRingMut::Ext(&mut ext_a),
                &eff,
                &reads,
                x_q,
                s_sum,
                &mut rta,
            );
            let mut sb = false;
            for f in 0..4 {
                sb |= qb.step_end_of_frame_write::<DefaultMathBackend>(
                    QuadRingMut::Ext(&mut ext_b),
                    &eff,
                    reads[f],
                    x_q[f],
                    s_sum[f],
                    &mut rtb,
                );
            }
            assert_eq!(sa, sb);
            assert_eq!(qa, qb);
            for f in 0..128 {
                for k in 0..4 {
                    assert_eq!(
                        ext_a.read_lane_tap(f, k).to_bits(),
                        ext_b.read_lane_tap(f, k).to_bits()
                    );
                }
            }
        }
    }
}
