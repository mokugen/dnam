//! Causal Top-of-Frame read, End-of-Frame feedback/write, and continuous `freeze_mix` /
//! host write-lock hold stepping for [`super::TransportQuadHotCompact`]
//! (`ref[dsp.op-t.reader.catmull-rom]`).

use dnam_kernels::{
    OpTFeedbackParams, OpTFeedbackState, Q32_INV_2POW32_F32, apply_so4_even_chunk4,
    apply_so4_even_vec4, apply_so4_odd_chunk4, apply_so4_odd_vec4, blend_catmull_rom_modulated_f32,
    compute_freeze_r_hold_vec4, compute_op_t_mu_win_f32, eval_op_t_bspline_window_vec4,
    eval_op_t_diagonal_window_vec4, eval_q32_quadrature_f32, scrub_and_flush_f32_bits,
    step_op_t_feedback_vec4, step_op_t_wet_dc_stereo_f32, step_we_hold_lag, step_we_hold_lag_u16,
};

use crate::math::{MathBackend, SimdVec4, clamp_finite_f32, const_abs_f32, floor_f32, fp16_to_f32};

use super::super::ring::{
    PartitionedSchroederBank, TRANSPORT_INLINE_QUAD0_CAP, TRANSPORT_MAX_EXT_CAP,
    TRANSPORT_MIN_EXT_CAP, f32_to_fp16_rtz_with_sat,
};
use super::{
    QuadColdRuntime, QuadEffectiveTargets, QuadRingMut, QuadStepResult, QuadTopRead,
    TransportQuadHotCompact,
};

impl QuadRingMut<'_, '_> {
    #[inline(always)]
    fn cap(&self) -> usize {
        match self {
            Self::Inline(_) => TRANSPORT_INLINE_QUAD0_CAP,
            Self::Ext(ext) => ext.cap.clamp(TRANSPORT_MIN_EXT_CAP, TRANSPORT_MAX_EXT_CAP),
        }
    }

    #[inline(always)]
    fn read_tap(&self, idx: usize, lane: usize) -> f32 {
        match self {
            Self::Inline(ring) => {
                fp16_to_f32(ring[idx & (TRANSPORT_INLINE_QUAD0_CAP - 1)][lane & 3])
            }
            Self::Ext(ext) => ext.read_lane_tap(idx, lane),
        }
    }

    #[inline(always)]
    fn read_catmull_rom_4<B: MathBackend>(&self, wr: u32, d_int: usize, lane: usize) -> [f32; 4] {
        match self {
            Self::Inline(ring) => {
                let mask = TRANSPORT_INLINE_QUAD0_CAP - 1;
                let (base, l) = ((wr as usize).wrapping_add(d_int), lane & 3);
                B::fp16x4_to_f32x4(&[
                    ring[base.wrapping_sub(1) & mask][l],
                    ring[base & mask][l],
                    ring[base.wrapping_add(1) & mask][l],
                    ring[base.wrapping_add(2) & mask][l],
                ])
            }
            Self::Ext(ext) => ext.read_catmull_rom_4_simd::<B>(wr, d_int, lane),
        }
    }

    #[inline(always)]
    fn write_frame(&mut self, wr: u32, raw_vals: [f32; 4], clamped_vals: [f32; 4]) -> bool {
        match self {
            Self::Inline(ring) => {
                let idx = (wr as usize) & (TRANSPORT_INLINE_QUAD0_CAP - 1);
                let mut sat = false;
                for k in 0..4 {
                    let (h, did_sat) =
                        f32_to_fp16_rtz_with_sat(scrub_and_flush_f32_bits(raw_vals[k]));
                    ring[idx][k] = h;
                    sat |= did_sat;
                }
                sat
            }
            Self::Ext(ext) => {
                if ext.is_f32_storage() {
                    ext.write_frame(wr, clamped_vals)
                } else {
                    ext.write_frame(wr, raw_vals)
                }
            }
        }
    }
}

struct ActiveReadConst<V: SimdVec4> {
    tapered_spans: [f32; 4],
    max_tau: f32,
    mod_off: f32,
    mu_win_vec: V,
    cap: usize,
    need_dual: bool,
    sub_d_os_in_v_read: bool,
}

impl<V: SimdVec4> ActiveReadConst<V> {
    #[inline(always)]
    fn from_eff_and_spans(
        spans_samples: &[f32; 4],
        cap: usize,
        eff: &QuadEffectiveTargets,
    ) -> Self {
        let taper = clamp_finite_f32(1.0 - eff.mu_freeze, 0.0, 1.0, 1.0);
        let span_scale = clamp_finite_f32(eff.ramp_span_scale, 0.0, 4.0, 1.0);
        let tapered_spans = spans_samples.map(|s| s * span_scale * taper);
        let modulated = eff.lfo_depths_eff.iter().any(|&d| d > 0.0)
            || tapered_spans.iter().any(|&s| s > 0.0)
            || const_abs_f32(eff.delay_scale_oct) > 1.0e-6
            || const_abs_f32(eff.tank_delay_mod_48k) > 1.0e-6;
        let max_tau = (cap - if modulated { 3 } else { 2 }) as f32;
        let mu_win = [
            compute_op_t_mu_win_f32(eff.window_depth_eff, tapered_spans[0], eff.ramp_rate_hz_eff),
            compute_op_t_mu_win_f32(eff.window_depth_eff, tapered_spans[1], eff.ramp_rate_hz_eff),
            compute_op_t_mu_win_f32(eff.window_depth_eff, tapered_spans[2], eff.ramp_rate_hz_eff),
            compute_op_t_mu_win_f32(eff.window_depth_eff, tapered_spans[3], eff.ramp_rate_hz_eff),
        ];
        let has_cb = eff.cb_tap_mask != 0 && eff.d_os > 0.0;
        let has_fb_or_wet =
            eff.has_wet_or_series_out || const_abs_f32(eff.g_loop_eff) > 0.0 || eff.mu_freeze > 0.0;
        let need_dual = has_cb && has_fb_or_wet;
        let sub_d_os_in_v_read = has_cb && !need_dual;
        Self {
            tapered_spans,
            max_tau,
            mod_off: eff.tank_delay_mod_48k * eff.scale_inv_rho_vm,
            mu_win_vec: V::load(&mu_win),
            cap,
            need_dual,
            sub_d_os_in_v_read,
        }
    }
}

#[inline(always)]
fn eval_lfo_quadrature_4(phases_q32: &[u32; 4]) -> ([f32; 4], [f32; 4]) {
    let (mut c, mut s) = ([1.0_f32; 4], [0.0_f32; 4]);
    for k in 0..4 {
        let (ck, sk) = eval_q32_quadrature_f32(phases_q32[k]);
        c[k] = ck;
        s[k] = sk;
    }
    (c, s)
}

#[inline(always)]
fn apply_so4_stateless_vec4<V: SimdVec4 + dnam_kernels::KernelVec4>(
    x: V,
    cos_scat: f32,
    sin_scat: f32,
) -> V {
    let x_clean = x.scrub_recursive_state();
    let x1 = apply_so4_even_vec4(x_clean, cos_scat, sin_scat);
    apply_so4_odd_vec4(x1, cos_scat, sin_scat)
}

impl TransportQuadHotCompact {
    #[inline(always)]
    fn read_held_v_read<B: MathBackend>(&mut self, ring: &mut QuadRingMut<'_, '_>) -> B::Vec4 {
        let cap = ring.cap();
        let mut r_frozen = [0.0_f32; 4];
        for k in 0..4 {
            let d_round = ((self.delay_samples[k] + 0.5).clamp(5.0, (cap - 2) as f32)) as u32;
            let lag = match ring {
                QuadRingMut::Inline(_) => step_we_hold_lag_u16(&mut self.we_hold_off[k], d_round),
                QuadRingMut::Ext(ext) => step_we_hold_lag(&mut ext.ext_we_hold_off[k], d_round),
            };
            r_frozen[k] = ring.read_tap((self.write_ptr as usize).wrapping_add(lag as usize), k);
        }
        B::Vec4::load(&r_frozen)
    }

    #[inline(always)]
    fn read_active_r_win_pair<B: MathBackend>(
        &mut self,
        ring: &QuadRingMut<'_, '_>,
        wr: u32,
        eff: &QuadEffectiveTargets,
        c: &ActiveReadConst<B::Vec4>,
        runtime: &mut QuadColdRuntime,
        advance_phases: bool,
    ) -> (B::Vec4, Option<B::Vec4>, [f32; 4], [f32; 4]) {
        let ramp_base = self.ramp_phase_q32;
        if advance_phases {
            self.lfo_phase_q32 = self.lfo_phase_q32.wrapping_add(self.lfo_inc_q32);
            self.ramp_phase_q32 = ramp_base.wrapping_add_signed(self.ramp_inc_q32);
        }

        let (mut r_raw, mut cb_raw, mut ramp_phs) = ([0.0_f32; 4], [0.0_f32; 4], [0_u32; 4]);
        let (mut c_lfo, mut s_lfo) = ([1.0_f32; 4], [0.0_f32; 4]);
        for k in 0..4 {
            let lfo_ph = runtime.lfo_phase_lanes_q32[k];
            if advance_phases {
                runtime.lfo_phase_lanes_q32[k] = lfo_ph.wrapping_add(runtime.lfo_inc_lanes_q32[k]);
            }
            let (ck, sk) = eval_q32_quadrature_f32(lfo_ph);
            let beta = runtime.lfo_lane_skew[k];
            let (c_out, s_out) = if beta != 0.0_f32 {
                (
                    ck + beta * (2.0_f32 * ck * ck - 1.0_f32),
                    sk + beta * (2.0_f32 * ck * sk),
                )
            } else {
                (ck, sk)
            };
            c_lfo[k] = c_out;
            s_lfo[k] = s_out;

            let ramp_ph = ramp_base.wrapping_add(u32::from(self.ramp_phase_off_q16[k]) << 16);
            ramp_phs[k] = ramp_ph;
            let phi_ramp = (ramp_ph as f32) * Q32_INV_2POW32_F32;

            let target_d = clamp_finite_f32(
                self.delay_samples[k] * eff.delay_scale_pow2 + c.mod_off,
                5.0,
                c.max_tau,
                5.0,
            );
            let cur_d = if runtime.d_curr[k].is_finite() {
                runtime.d_curr[k]
            } else {
                target_d
            };
            let next_d = clamp_finite_f32(
                cur_d + (target_d - cur_d).clamp(-0.25, 0.25),
                5.0,
                c.max_tau,
                5.0,
            );
            runtime.d_curr[k] = next_d;

            let tau_eff = clamp_finite_f32(
                next_d + eff.lfo_depths_eff[k] * s_out + c.tapered_spans[k] * (phi_ramp - 0.5),
                5.0,
                c.max_tau,
                5.0,
            );
            let tau_primary = if c.sub_d_os_in_v_read {
                clamp_finite_f32(tau_eff - eff.d_os_tap[k], 5.0, c.max_tau, 5.0)
            } else {
                clamp_finite_f32(tau_eff, 5.0, c.max_tau, 5.0)
            };
            let d_floor = floor_f32(tau_primary);
            let d_int = (d_floor as usize).clamp(5, c.cap - 2);
            let taps = ring.read_catmull_rom_4::<B>(wr, d_int, k);
            r_raw[k] = blend_catmull_rom_modulated_f32(
                taps[0],
                taps[1],
                taps[2],
                taps[3],
                (tau_primary - d_floor).clamp(0.0, 1.0),
                eff.half_alpha_cubic,
            );

            if c.need_dual {
                let tau_cb = clamp_finite_f32(tau_eff - eff.d_os_tap[k], 5.0, c.max_tau, 5.0);
                let cb_floor = floor_f32(tau_cb);
                let cb_int = (cb_floor as usize).clamp(5, c.cap - 2);
                let cb_taps = ring.read_catmull_rom_4::<B>(wr, cb_int, k);
                cb_raw[k] = blend_catmull_rom_modulated_f32(
                    cb_taps[0],
                    cb_taps[1],
                    cb_taps[2],
                    cb_taps[3],
                    (tau_cb - cb_floor).clamp(0.0, 1.0),
                    eff.half_alpha_cubic,
                );
            }
        }
        let win = if eff.use_bspline_window {
            eval_op_t_bspline_window_vec4::<B::Vec4>(ramp_phs, c.mu_win_vec)
        } else {
            eval_op_t_diagonal_window_vec4::<B::Vec4>(ramp_phs, c.mu_win_vec)
        };
        let r_win = B::Vec4::load(&r_raw).mul(win);
        let cb_r_win = if c.need_dual {
            Some(B::Vec4::load(&cb_raw).mul(win))
        } else {
            None
        };
        (r_win, cb_r_win, c_lfo, s_lfo)
    }

    /// Top-of-Frame causal delay read + window + fused `SO(4)` Schroeder (`v_read`, `r_win`,
    /// `cb_v_read`, `(c_lfo, s_lfo)`).
    #[inline(always)]
    pub(crate) fn read_top_of_frame_v_read<B: MathBackend>(
        &mut self,
        mut ring: QuadRingMut<'_, '_>,
        schroeder: Option<&mut PartitionedSchroederBank<'_>>,
        eff: &QuadEffectiveTargets,
        runtime: &mut QuadColdRuntime,
    ) -> QuadTopRead {
        if self.is_zero_ulp_hold(eff) {
            let held_arr = self.read_held_v_read::<B>(&mut ring).to_array();
            let (c_lfo, s_lfo) = eval_lfo_quadrature_4(&runtime.lfo_phase_lanes_q32);
            return QuadTopRead {
                v_read: held_arr,
                r_win: held_arr,
                cb_v_read: held_arr,
                c_lfo,
                s_lfo,
            };
        }
        let c = ActiveReadConst::<B::Vec4>::from_eff_and_spans(
            &self.ramp_spans_samples,
            ring.cap(),
            eff,
        );
        let unitary = self.is_unitary_freeze(eff);
        let (r_win, cb_r_win, c_lfo, s_lfo) =
            self.read_active_r_win_pair::<B>(&ring, self.write_ptr, eff, &c, runtime, !unitary);
        if unitary {
            let r_arr = r_win.to_array();
            let cb_arr = cb_r_win.map_or(r_arr, |cb| cb.to_array());
            return QuadTopRead {
                v_read: r_arr,
                r_win: r_arr,
                cb_v_read: cb_arr,
                c_lfo,
                s_lfo,
            };
        }
        let has_stateful_schroeder = schroeder
            .as_deref()
            .is_some_and(PartitionedSchroederBank::has_active_delays);
        let v_read = if let Some(ap) = schroeder {
            ap.step_vec4::<B>(r_win, eff.cos_scat, eff.sin_scat)
        } else {
            apply_so4_stateless_vec4(r_win, eff.cos_scat, eff.sin_scat)
        };
        let v_arr = v_read.to_array();
        let cb_arr = if let Some(cb) = cb_r_win {
            apply_so4_stateless_vec4(cb, eff.cos_scat, eff.sin_scat).to_array()
        } else if eff.cb_tap_mask != 0 && has_stateful_schroeder {
            apply_so4_stateless_vec4(r_win, eff.cos_scat, eff.sin_scat).to_array()
        } else {
            v_arr
        };
        QuadTopRead {
            v_read: v_arr,
            r_win: r_win.to_array(),
            cb_v_read: cb_arr,
            c_lfo,
            s_lfo,
        }
    }

    /// Causal `4`-frame Top-of-Frame delay read + window + fused `SO(4)` Schroeder batch matching
    /// four sequential [`Self::read_top_of_frame_v_read`] calls at `0-ULP` (called before the
    /// four End-of-Frame writes since `d_int >= 5` avoids write-before-read overlap).
    #[inline(always)]
    pub(crate) fn read_top_of_frame_chunk4<B: MathBackend>(
        &mut self,
        mut ring: QuadRingMut<'_, '_>,
        schroeder: Option<&mut PartitionedSchroederBank<'_>>,
        eff: &QuadEffectiveTargets,
        runtime: &mut QuadColdRuntime,
    ) -> [QuadTopRead; 4] {
        if self.is_zero_ulp_hold(eff) {
            let (c_lfo, s_lfo) = eval_lfo_quadrature_4(&runtime.lfo_phase_lanes_q32);
            return core::array::from_fn(|_| {
                let held_arr = self.read_held_v_read::<B>(&mut ring).to_array();
                QuadTopRead {
                    v_read: held_arr,
                    r_win: held_arr,
                    cb_v_read: held_arr,
                    c_lfo,
                    s_lfo,
                }
            });
        }
        let mask = (ring.cap() - 1) as u32;
        let wr0 = self.write_ptr;
        let c = ActiveReadConst::<B::Vec4>::from_eff_and_spans(
            &self.ramp_spans_samples,
            ring.cap(),
            eff,
        );
        let unitary = self.is_unitary_freeze(eff);
        let p0 = self.read_active_r_win_pair::<B>(&ring, wr0, eff, &c, runtime, !unitary);
        let p1 = self.read_active_r_win_pair::<B>(
            &ring,
            wr0.wrapping_sub(1) & mask,
            eff,
            &c,
            runtime,
            !unitary,
        );
        let p2 = self.read_active_r_win_pair::<B>(
            &ring,
            wr0.wrapping_sub(2) & mask,
            eff,
            &c,
            runtime,
            !unitary,
        );
        let p3 = self.read_active_r_win_pair::<B>(
            &ring,
            wr0.wrapping_sub(3) & mask,
            eff,
            &c,
            runtime,
            !unitary,
        );
        let r_win_4 = [p0.0, p1.0, p2.0, p3.0];
        let c_lfo_4 = [p0.2, p1.2, p2.2, p3.2];
        let s_lfo_4 = [p0.3, p1.3, p2.3, p3.3];
        if unitary {
            let cb_opt_4 = [p0.1, p1.1, p2.1, p3.1];
            return core::array::from_fn(|f| {
                let r_arr = r_win_4[f].to_array();
                QuadTopRead {
                    v_read: r_arr,
                    r_win: r_arr,
                    cb_v_read: cb_opt_4[f].map_or(r_arr, |cb| cb.to_array()),
                    c_lfo: c_lfo_4[f],
                    s_lfo: s_lfo_4[f],
                }
            });
        }
        let has_stateful_schroeder = schroeder
            .as_deref()
            .is_some_and(PartitionedSchroederBank::has_active_delays);
        let v_read_4 = if let Some(ap) = schroeder {
            ap.step_chunk4::<B>(r_win_4, eff.cos_scat, eff.sin_scat)
        } else {
            let x_clean = [
                r_win_4[0].scrub_recursive_state(),
                r_win_4[1].scrub_recursive_state(),
                r_win_4[2].scrub_recursive_state(),
                r_win_4[3].scrub_recursive_state(),
            ];
            let x1 = apply_so4_even_chunk4(x_clean, eff.cos_scat, eff.sin_scat);
            apply_so4_odd_chunk4(x1, eff.cos_scat, eff.sin_scat)
        };
        let cb_4 = if let (Some(cb0), Some(cb1), Some(cb2), Some(cb3)) = (p0.1, p1.1, p2.1, p3.1) {
            let xc = [
                cb0.scrub_recursive_state(),
                cb1.scrub_recursive_state(),
                cb2.scrub_recursive_state(),
                cb3.scrub_recursive_state(),
            ];
            let x1 = apply_so4_even_chunk4(xc, eff.cos_scat, eff.sin_scat);
            let out = apply_so4_odd_chunk4(x1, eff.cos_scat, eff.sin_scat);
            [
                out[0].to_array(),
                out[1].to_array(),
                out[2].to_array(),
                out[3].to_array(),
            ]
        } else if eff.cb_tap_mask != 0 && has_stateful_schroeder {
            let xc = [
                r_win_4[0].scrub_recursive_state(),
                r_win_4[1].scrub_recursive_state(),
                r_win_4[2].scrub_recursive_state(),
                r_win_4[3].scrub_recursive_state(),
            ];
            let x1 = apply_so4_even_chunk4(xc, eff.cos_scat, eff.sin_scat);
            let out = apply_so4_odd_chunk4(x1, eff.cos_scat, eff.sin_scat);
            [
                out[0].to_array(),
                out[1].to_array(),
                out[2].to_array(),
                out[3].to_array(),
            ]
        } else {
            [
                v_read_4[0].to_array(),
                v_read_4[1].to_array(),
                v_read_4[2].to_array(),
                v_read_4[3].to_array(),
            ]
        };
        core::array::from_fn(|f| QuadTopRead {
            v_read: v_read_4[f].to_array(),
            r_win: r_win_4[f].to_array(),
            cb_v_read: cb_4[f],
            c_lfo: c_lfo_4[f],
            s_lfo: s_lfo_4[f],
        })
    }

    /// Post-Convolver pure-wet tap projection (`m_tap`, quadrature AM) + Givens rotation + 5 Hz
    /// wet DC blocker (Step 10).
    #[inline(always)]
    pub(crate) fn finish_post_convolver_output<B: MathBackend>(
        &mut self,
        eff: &QuadEffectiveTargets,
        read: &QuadTopRead,
    ) -> (f32, f32) {
        let v_read_vec = B::Vec4::load(&read.v_read);
        let m_tap_vec = B::Vec4::load(&eff.m_tap_eff);
        let mut wl = m_tap_vec.mul(B::fp16x4_to_vec4(&self.wet_tap_l_fp16));
        let mut wr = m_tap_vec.mul(B::fp16x4_to_vec4(&self.wet_tap_r_fp16));
        if eff.am_depth != 0.0 {
            let am = B::Vec4::splat(eff.am_depth);
            let ones = B::Vec4::splat(1.0);
            wl = wl.mul(ones.fma(am, B::Vec4::load(&read.c_lfo)));
            wr = wr.mul(ones.fma(am, B::Vec4::load(&read.s_lfo)));
        }
        let (y_raw_l, y_raw_r) = v_read_vec.mul(wl).horizontal_sum_pair(v_read_vec.mul(wr));
        step_op_t_wet_dc_stereo_f32(
            (y_raw_l, y_raw_r),
            eff.cos_psi,
            eff.sin_psi,
            self.wet_dc_pole,
            &mut self.wet_dc_x,
            &mut self.wet_dc_y,
        )
    }

    /// Top-of-Frame causal read + window + Schroeder + pure-wet stereo Givens & 5 Hz DC.
    #[inline(always)]
    pub fn step_top_of_frame_read<B: MathBackend>(
        &mut self,
        ring: QuadRingMut<'_, '_>,
        schroeder: Option<&mut PartitionedSchroederBank<'_>>,
        eff: &QuadEffectiveTargets,
        runtime: &mut QuadColdRuntime,
    ) -> QuadStepResult {
        let read = self.read_top_of_frame_v_read::<B>(ring, schroeder, eff, runtime);
        let y_lr = self.finish_post_convolver_output::<B>(eff, &read);
        QuadStepResult {
            v_read: read.v_read,
            r_win: read.r_win,
            cb_v_read: read.cb_v_read,
            c_lfo: read.c_lfo,
            s_lfo: read.s_lfo,
            y_lr,
        }
    }

    /// End-of-Frame loop feedback, unified `sigma_sat` cubic saturator, Givens + convex `M_fb`
    /// mixing, `eta_even` shimmer, `s_sum` feedback injection, HF damping, loop DC blocker,
    /// continuous `mu_freeze` + `freeze_ortho_mix` writeback, and write-before-decrement.
    /// Returns `true` on `fp16` saturation.
    #[inline(always)]
    pub fn step_end_of_frame_write<B: MathBackend>(
        &mut self,
        mut ring: QuadRingMut<'_, '_>,
        eff: &QuadEffectiveTargets,
        read: QuadTopRead,
        x_q_lr: (f32, f32),
        s_sum_lr: (f32, f32),
        runtime: &mut QuadColdRuntime,
    ) -> bool {
        if self.is_zero_ulp_hold(eff) {
            return false;
        }
        let r_win_vec = B::Vec4::load(&read.r_win);
        if self.is_unitary_freeze(eff) {
            let r_hold = compute_freeze_r_hold_vec4(r_win_vec, eff.freeze_ortho_mix).to_array();
            let sat = ring.write_frame(self.write_ptr, r_hold, r_hold);
            self.write_ptr = self.write_ptr.wrapping_sub(1) & ((ring.cap() - 1) as u32);
            return sat;
        }
        let mu = clamp_finite_f32(eff.mu_freeze, 0.0, 1.0, 0.0);
        let params = OpTFeedbackParams {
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
            extra_inj: B::Vec4::splat_pair(s_sum_lr.0, s_sum_lr.1),
            freeze_ortho_mix: eff.freeze_ortho_mix,
        };
        let mut fb_state = OpTFeedbackState {
            damp_state: B::Vec4::load(&self.damp_state),
            dc_x_prev: B::Vec4::load(&self.dc_x_prev),
            dc_y_prev: B::Vec4::load(&self.dc_y_prev),
            eta_lpf_state: B::Vec4::load(&runtime.eta_lpf_state),
        };
        let v_read_vec = B::Vec4::load(&read.v_read);
        let y_clamped =
            step_op_t_feedback_vec4(v_read_vec, r_win_vec, x_q_lr, &params, &mut fb_state);
        fb_state.damp_state.store(&mut self.damp_state);
        fb_state.dc_x_prev.store(&mut self.dc_x_prev);
        fb_state.dc_y_prev.store(&mut self.dc_y_prev);
        fb_state.eta_lpf_state.store(&mut runtime.eta_lpf_state);

        let raw_w = if mu <= 0.0 {
            self.dc_y_prev
        } else {
            let r_hold = compute_freeze_r_hold_vec4(r_win_vec, eff.freeze_ortho_mix);
            B::Vec4::splat(1.0 - mu)
                .mul(B::Vec4::load(&self.dc_y_prev))
                .fma(B::Vec4::splat(mu), r_hold)
                .to_array()
        };
        let sat = ring.write_frame(self.write_ptr, raw_w, y_clamped.to_array());
        self.write_ptr = self.write_ptr.wrapping_sub(1) & ((ring.cap() - 1) as u32);
        sat
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bin::arena_wire::TransportQuadWire;
    use crate::math::{DefaultMathBackend, const_abs_f32, f32_to_fp16};
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16};

    /// verify[dsp.op-t.transition.dual-mode]
    /// verify[dsp.op-t.window.m1-delay]
    #[test]
    fn test_tapered_ramp_spans_mu_freeze_blend_and_full_hold_freeze() {
        let mut inline_ring = [[0_u16; 4]; TRANSPORT_INLINE_QUAD0_CAP];
        inline_ring[TRANSPORT_INLINE_QUAD0_CAP - 8] = [f32_to_fp16(0.5); 4];
        inline_ring[TRANSPORT_INLINE_QUAD0_CAP - 18] = [f32_to_fp16(1.0); 4];

        let mut ap_wire = TransportQuadWire::new_zeroed();
        ap_wire.allpass_delays = [7, 0, 0, 0];
        ap_wire.allpass_g_fp16 = [0.5, 0.0, 0.0, 0.0].map(|v| U16::new(f32_to_fp16(v)));
        let mut ap_buf = [0.0_f32; 32];
        let mut ap = PartitionedSchroederBank::from_slice(&mut ap_buf, &ap_wire, 1.0).unwrap();

        let mut quad = TransportQuadHotCompact {
            delay_samples: [10.0; 4],
            ramp_spans_samples: [16.0; 4],
            ramp_inc_q32: 0x0100_0000,
            lfo_inc_q32: 0x0200_0000,
            wet_tap_l_fp16: [f32_to_fp16(0.25); 4],
            wet_tap_r_fp16: [f32_to_fp16(-0.25); 4],
            ..Default::default()
        };
        let mut eff = QuadEffectiveTargets {
            mu_freeze: 0.5,
            half_alpha_cubic: 0.25,
            allpass_g_eff: [0.25, 0.0, 0.0, 0.0],
            ..Default::default()
        };
        ap.set_allpass_g(eff.allpass_g_eff);

        let mut rt = QuadColdRuntime::default();
        let top = quad.step_top_of_frame_read::<DefaultMathBackend>(
            QuadRingMut::Inline(&mut inline_ring),
            Some(&mut ap),
            &eff,
            &mut rt,
        );
        assert!(top.v_read[0].is_finite());
        assert_eq!(quad.ramp_spans_samples, [16.0; 4]);
        // Pure-wet output has zero dry leak when x_tank_lr is not added on quad.
        assert!(const_abs_f32(top.y_lr.0 + top.y_lr.1) < 1.0e-5);

        // Near-unity mu_freeze engages full hold: LFO/ramp accumulators and ring freeze at 0-ULP.
        eff.mu_freeze = 1.0 - 1.0e-7;
        let (lfo_snap, ramp_snap, wr_snap) =
            (quad.lfo_phase_q32, quad.ramp_phase_q32, quad.write_ptr);
        let ring_snap = inline_ring;
        let held = quad.step_top_of_frame_read::<DefaultMathBackend>(
            QuadRingMut::Inline(&mut inline_ring),
            Some(&mut ap),
            &eff,
            &mut rt,
        );
        assert_eq!(held.v_read, held.r_win);
        assert!(!quad.step_end_of_frame_write::<DefaultMathBackend>(
            QuadRingMut::Inline(&mut inline_ring),
            &eff,
            held.as_top_read(),
            (1.0, -1.0),
            (0.0, 0.0),
            &mut rt,
        ));
        assert_eq!(
            (quad.lfo_phase_q32, quad.ramp_phase_q32, quad.write_ptr),
            (lfo_snap, ramp_snap, wr_snap)
        );
        assert_eq!(inline_ring, ring_snap);

        // Blended mu_freeze still reports fp16 saturation when unclamped write exceeds 65,504.
        eff.mu_freeze = 0.25;
        eff.input_gains_eff = [1.0; 4];
        let sat = quad.step_end_of_frame_write::<DefaultMathBackend>(
            QuadRingMut::Inline(&mut inline_ring),
            &eff,
            QuadTopRead::default(),
            (100_000.0, 0.0),
            (0.0, 0.0),
            &mut rt,
        );
        assert!(sat);
        let _ = F32::new(0.0);
    }
}
