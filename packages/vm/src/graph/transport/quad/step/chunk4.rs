//! Vectorized 4-frame causal `Op-T` Top-of-Frame delay read + window + `SO(4)` Schroeder batch
//! (`0-ULP` bit-identical to four sequential [`super::TransportQuadHotCompact::read_top_of_frame_v_read`]
//! calls, `#![no_std]`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use dnam_kernels::{
    HERMITE5_SIN_C1_F32, HERMITE5_SIN_C3_F32, HERMITE5_SIN_C5_F32, Q32_INV_2POW32_F32,
    apply_so4_even_chunk4, apply_so4_odd_chunk4, eval_op_t_bspline_window_vec4,
    eval_op_t_diagonal_window_vec4,
};

use crate::math::{
    F32_INT_EXACT_THRESHOLD, MathBackend, SimdVec4, clamp_finite_f32, const_abs_f32, const_f32_pow2,
};

use super::super::super::ring::{
    ExtRingReadView, PartitionedSchroederBank, TRANSPORT_INLINE_QUAD0_CAP,
};
use super::super::{
    QuadColdRuntime, QuadEffectiveTargets, QuadRingMut, QuadTopRead, TransportQuadHotCompact,
};
use super::{ActiveReadConst, eval_lfo_quadrature_4};

const INV_TWO_POW_30_F32: f32 = const_f32_pow2(-30);
const FAST_FINITE_BOUND_F32: f32 = 1.0e18;

trait TapReader<B: MathBackend> {
    fn read_4_lanes(&self, wr: u32, d_int: [usize; 4]) -> [B::Vec4; 4];
}

struct InlineTapReader<'a>(&'a [[u16; 4]; TRANSPORT_INLINE_QUAD0_CAP]);

impl<B: MathBackend> TapReader<B> for InlineTapReader<'_> {
    #[inline(always)]
    fn read_4_lanes(&self, wr: u32, d_int: [usize; 4]) -> [B::Vec4; 4] {
        const MASK: usize = TRANSPORT_INLINE_QUAD0_CAP - 1;
        let ring = self.0;
        let load = |k: usize| {
            let b = (wr as usize).wrapping_add(d_int[k]);
            B::fp16x4_to_vec4(&[
                ring[b.wrapping_sub(1) & MASK][k],
                ring[b & MASK][k],
                ring[b.wrapping_add(1) & MASK][k],
                ring[b.wrapping_add(2) & MASK][k],
            ])
        };
        B::transpose_4x4(load(0), load(1), load(2), load(3))
    }
}

struct ExtFp16TapReader<'a> {
    frames: &'a [[u16; 4]],
    mask: usize,
}

impl<B: MathBackend> TapReader<B> for ExtFp16TapReader<'_> {
    #[inline(always)]
    fn read_4_lanes(&self, wr: u32, d_int: [usize; 4]) -> [B::Vec4; 4] {
        let (frames, mask) = (self.frames, self.mask);
        if frames.len() <= mask {
            return [B::Vec4::zero(); 4];
        }
        let load = |k: usize| {
            let b = (wr as usize).wrapping_add(d_int[k]);
            B::fp16x4_to_vec4(&[
                frames[b.wrapping_sub(1) & mask][k],
                frames[b & mask][k],
                frames[b.wrapping_add(1) & mask][k],
                frames[b.wrapping_add(2) & mask][k],
            ])
        };
        B::transpose_4x4(load(0), load(1), load(2), load(3))
    }
}

struct ExtF32TapReader<'a> {
    frames: &'a [[f32; 4]],
    mask: usize,
}

impl<B: MathBackend> TapReader<B> for ExtF32TapReader<'_> {
    #[inline(always)]
    fn read_4_lanes(&self, wr: u32, d_int: [usize; 4]) -> [B::Vec4; 4] {
        let (frames, mask) = (self.frames, self.mask);
        if frames.len() <= mask {
            return [B::Vec4::zero(); 4];
        }
        let load = |k: usize| {
            let b = (wr as usize).wrapping_add(d_int[k]);
            B::Vec4::load(&[
                frames[b.wrapping_sub(1) & mask][k],
                frames[b & mask][k],
                frames[b.wrapping_add(1) & mask][k],
                frames[b.wrapping_add(2) & mask][k],
            ])
        };
        B::transpose_4x4(load(0), load(1), load(2), load(3))
    }
}

struct ZeroTapReader;

impl<B: MathBackend> TapReader<B> for ZeroTapReader {
    #[inline(always)]
    fn read_4_lanes(&self, _wr: u32, _d_int: [usize; 4]) -> [B::Vec4; 4] {
        [B::Vec4::zero(); 4]
    }
}

/// Strictly unfused 4-lane `Q0.32` Hermite-5 quadrature (`0-ULP` identical to
/// `4 × eval_q32_quadrature_f32`).
#[inline(always)]
fn eval_lfo_quadrature_vec4<V: SimdVec4>(phases: [u32; 4]) -> ([f32; 4], [f32; 4]) {
    let u = V::load(&[
        ((phases[0] & 0x3FFF_FFFF) as f32) * INV_TWO_POW_30_F32,
        ((phases[1] & 0x3FFF_FFFF) as f32) * INV_TWO_POW_30_F32,
        ((phases[2] & 0x3FFF_FFFF) as f32) * INV_TWO_POW_30_F32,
        ((phases[3] & 0x3FFF_FFFF) as f32) * INV_TWO_POW_30_F32,
    ]);
    let one = V::splat(1.0);
    let c1 = V::splat(HERMITE5_SIN_C1_F32);
    let neg_c3 = V::splat(-HERMITE5_SIN_C3_F32);
    let c5 = V::splat(HERMITE5_SIN_C5_F32);

    let u2 = u.mul(u);
    let sin_q = u.mul(c1.add(u2.mul(neg_c3.add(u2.mul(c5))))).to_array();
    let om = one.sub(u);
    let om2 = om.mul(om);
    let cos_q = om.mul(c1.add(om2.mul(neg_c3.add(om2.mul(c5))))).to_array();

    let (mut c_out, mut s_out) = ([0.0_f32; 4], [0.0_f32; 4]);
    for k in 0..4 {
        let (ck, sk) = match phases[k] >> 30 {
            0 => (cos_q[k], sin_q[k]),
            1 => (-sin_q[k], cos_q[k]),
            2 => (-cos_q[k], -sin_q[k]),
            _ => (sin_q[k], -cos_q[k]),
        };
        c_out[k] = ck;
        s_out[k] = sk;
    }
    (c_out, s_out)
}

/// Strictly unfused 4-lane passive-blended Catmull-Rom evaluation (`0-ULP` identical to
/// `4 × blend_catmull_rom_modulated_f32` for finite `mu` and pre-clamped `ha`).
#[inline(always)]
fn blend_catmull_rom_modulated_vec4<V: SimdVec4>(
    s_m1: V,
    s_0: V,
    s_1: V,
    s_2: V,
    mu: V,
    ha: V,
) -> V {
    let zero = V::zero();
    let one = V::splat(1.0);
    let two = V::splat(2.0);
    let t = mu.clamp(zero, one);
    let omt = one.sub(t);
    let y_lin = omt.mul(s_0).add(t.mul(s_1));
    let y_curv = omt
        .mul(two.mul(s_0).sub(s_m1).sub(s_1))
        .add(t.mul(two.mul(s_1).sub(s_0).sub(s_2)));
    y_lin.add(ha.mul(t).mul(omt).mul(y_curv)).flush_subnormal()
}

struct Chunk4ActiveOut<V: SimdVec4> {
    r_win: [V; 4],
    cb_r_win: [Option<V>; 4],
    c_lfo: [[f32; 4]; 4],
    s_lfo: [[f32; 4]; 4],
}

#[inline(always)]
fn eval_catmull_tap_vec4<B: MathBackend, R: TapReader<B>>(
    reader: &R,
    wr: u32,
    tau: B::Vec4,
    max_d_int: usize,
    ha_v: B::Vec4,
) -> B::Vec4 {
    let arr = tau.to_array();
    let floor_i = [arr[0] as i32, arr[1] as i32, arr[2] as i32, arr[3] as i32];
    let d_int = [
        (floor_i[0] as usize).clamp(5, max_d_int),
        (floor_i[1] as usize).clamp(5, max_d_int),
        (floor_i[2] as usize).clamp(5, max_d_int),
        (floor_i[3] as usize).clamp(5, max_d_int),
    ];
    let floor_v = B::Vec4::load(&[
        floor_i[0] as f32,
        floor_i[1] as f32,
        floor_i[2] as f32,
        floor_i[3] as f32,
    ]);
    let [s_m1, s_0, s_1, s_2] = reader.read_4_lanes(wr, d_int);
    blend_catmull_rom_modulated_vec4(s_m1, s_0, s_1, s_2, tau.sub(floor_v), ha_v)
}

impl TransportQuadHotCompact {
    fn read_active_chunk4_with_reader<B: MathBackend, R: TapReader<B>>(
        &mut self,
        reader: &R,
        eff: &QuadEffectiveTargets,
        c: &ActiveReadConst<B::Vec4>,
        runtime: &mut QuadColdRuntime,
        advance_phases: bool,
    ) -> Chunk4ActiveOut<B::Vec4> {
        let wr0 = self.write_ptr;
        let mask = (c.cap - 1) as u32;
        let five_v = B::Vec4::splat(5.0);
        let max_tau_v = B::Vec4::splat(c.max_tau);
        let neg_qtr_v = B::Vec4::splat(-0.25);
        let pos_qtr_v = B::Vec4::splat(0.25);
        let half_v = B::Vec4::splat(0.5);
        let lfo_depth_v = B::Vec4::load(&eff.lfo_depths_eff);
        let span_v = B::Vec4::load(&c.tapered_spans);
        let d_os_v = B::Vec4::load(&eff.d_os_tap);
        let ha_clamped = if eff.half_alpha_cubic.is_finite() {
            eff.half_alpha_cubic.clamp(0.0, 0.5)
        } else {
            0.0
        };
        let ha_v = B::Vec4::splat(ha_clamped);
        let max_d_int = c.cap - 2;

        let target_arr = core::array::from_fn(|k| {
            clamp_finite_f32(
                self.delay_samples[k] * eff.delay_scale_pow2 + c.mod_off,
                5.0,
                c.max_tau,
                5.0,
            )
        });
        let target_v = B::Vec4::load(&target_arr);
        let init_d = core::array::from_fn(|k| {
            if runtime.d_curr[k].is_finite() {
                runtime.d_curr[k]
            } else {
                target_arr[k]
            }
        });
        let mut d_curr_v = B::Vec4::load(&init_d);
        let has_skew = runtime.lfo_lane_skew.iter().any(|&b| b != 0.0);
        let ramp_offs = self.ramp_phase_off_q16.map(|o| u32::from(o) << 16);

        let mut r_win = [B::Vec4::zero(); 4];
        let mut cb_r_win = [None; 4];
        let mut c_lfo = [[1.0_f32; 4]; 4];
        let mut s_lfo = [[0.0_f32; 4]; 4];

        for f in 0..4 {
            let wr = wr0.wrapping_sub(f as u32) & mask;
            let ramp_base = self.ramp_phase_q32;
            let lfo_phs = runtime.lfo_phase_lanes_q32;
            if advance_phases {
                self.lfo_phase_q32 = self.lfo_phase_q32.wrapping_add(self.lfo_inc_q32);
                self.ramp_phase_q32 = ramp_base.wrapping_add_signed(self.ramp_inc_q32);
                for k in 0..4 {
                    runtime.lfo_phase_lanes_q32[k] =
                        lfo_phs[k].wrapping_add(runtime.lfo_inc_lanes_q32[k]);
                }
            }

            let (mut cf, mut sf) = eval_lfo_quadrature_vec4::<B::Vec4>(lfo_phs);
            if has_skew {
                for k in 0..4 {
                    let beta = runtime.lfo_lane_skew[k];
                    if beta != 0.0_f32 {
                        let (ck, sk) = (cf[k], sf[k]);
                        cf[k] = ck + beta * (2.0_f32 * ck * ck - 1.0_f32);
                        sf[k] = sk + beta * (2.0_f32 * ck * sk);
                    }
                }
            }
            c_lfo[f] = cf;
            s_lfo[f] = sf;

            let ramp_phs = core::array::from_fn(|k| ramp_base.wrapping_add(ramp_offs[k]));
            let phi_ramp = B::Vec4::load(&ramp_phs.map(|p| (p as f32) * Q32_INV_2POW32_F32));

            let step = target_v.sub(d_curr_v).clamp(neg_qtr_v, pos_qtr_v);
            d_curr_v = d_curr_v.add(step).clamp(five_v, max_tau_v);

            let tau_eff = d_curr_v
                .add(lfo_depth_v.mul(B::Vec4::load(&sf)))
                .add(span_v.mul(phi_ramp.sub(half_v)))
                .clamp(five_v, max_tau_v);
            let tau_primary = if c.sub_d_os_in_v_read {
                tau_eff.sub(d_os_v).clamp(five_v, max_tau_v)
            } else {
                tau_eff
            };
            let r_raw = eval_catmull_tap_vec4::<B, R>(reader, wr, tau_primary, max_d_int, ha_v);
            let win = if eff.use_bspline_window {
                eval_op_t_bspline_window_vec4::<B::Vec4>(ramp_phs, c.mu_win_vec)
            } else {
                eval_op_t_diagonal_window_vec4::<B::Vec4>(ramp_phs, c.mu_win_vec)
            };
            r_win[f] = r_raw.mul(win);

            if c.need_dual {
                let tau_cb = tau_eff.sub(d_os_v).clamp(five_v, max_tau_v);
                let cb_raw = eval_catmull_tap_vec4::<B, R>(reader, wr, tau_cb, max_d_int, ha_v);
                cb_r_win[f] = Some(cb_raw.mul(win));
            }
        }

        d_curr_v.store(&mut runtime.d_curr);
        Chunk4ActiveOut {
            r_win,
            cb_r_win,
            c_lfo,
            s_lfo,
        }
    }

    #[cold]
    #[inline(never)]
    fn read_active_chunk4_scalar_fallback<B: MathBackend>(
        &mut self,
        ring: &QuadRingMut<'_, '_>,
        eff: &QuadEffectiveTargets,
        c: &ActiveReadConst<B::Vec4>,
        runtime: &mut QuadColdRuntime,
        advance_phases: bool,
    ) -> Chunk4ActiveOut<B::Vec4> {
        let wr0 = self.write_ptr;
        let mask = (c.cap - 1) as u32;
        let mut r_win = [B::Vec4::zero(); 4];
        let mut cb_r_win = [None; 4];
        let mut c_lfo = [[1.0_f32; 4]; 4];
        let mut s_lfo = [[0.0_f32; 4]; 4];
        for f in 0..4 {
            let wr = wr0.wrapping_sub(f as u32) & mask;
            let p = self.read_active_r_win_pair::<B>(ring, wr, eff, c, runtime, advance_phases);
            r_win[f] = p.0;
            cb_r_win[f] = p.1;
            c_lfo[f] = p.2;
            s_lfo[f] = p.3;
        }
        Chunk4ActiveOut {
            r_win,
            cb_r_win,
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
        let cap = ring.cap();
        let c = ActiveReadConst::<B::Vec4>::from_eff_and_spans(&self.ramp_spans_samples, cap, eff);
        let unitary = self.is_unitary_freeze(eff);
        let fast_finite = c.max_tau.is_finite()
            && c.max_tau >= 5.0
            && c.max_tau < F32_INT_EXACT_THRESHOLD
            && eff
                .lfo_depths_eff
                .iter()
                .all(|&x| x.is_finite() && const_abs_f32(x) <= FAST_FINITE_BOUND_F32)
            && c.tapered_spans
                .iter()
                .all(|&x| x.is_finite() && const_abs_f32(x) <= FAST_FINITE_BOUND_F32)
            && eff
                .d_os_tap
                .iter()
                .all(|&x| x.is_finite() && const_abs_f32(x) <= FAST_FINITE_BOUND_F32);

        let active = if !fast_finite {
            self.read_active_chunk4_scalar_fallback::<B>(&ring, eff, &c, runtime, !unitary)
        } else {
            match &ring {
                QuadRingMut::Inline(inline_ring) => {
                    let reader = InlineTapReader(inline_ring);
                    self.read_active_chunk4_with_reader::<B, _>(&reader, eff, &c, runtime, !unitary)
                }
                QuadRingMut::Ext(ext) => match ext.read_view() {
                    ExtRingReadView::Fp16 {
                        frames,
                        mask: ext_mask,
                    } => {
                        let reader = ExtFp16TapReader {
                            frames,
                            mask: ext_mask,
                        };
                        self.read_active_chunk4_with_reader::<B, _>(
                            &reader, eff, &c, runtime, !unitary,
                        )
                    }
                    ExtRingReadView::F32 {
                        frames,
                        mask: ext_mask,
                    } => {
                        let reader = ExtF32TapReader {
                            frames,
                            mask: ext_mask,
                        };
                        self.read_active_chunk4_with_reader::<B, _>(
                            &reader, eff, &c, runtime, !unitary,
                        )
                    }
                    ExtRingReadView::None => self.read_active_chunk4_with_reader::<B, _>(
                        &ZeroTapReader,
                        eff,
                        &c,
                        runtime,
                        !unitary,
                    ),
                    ExtRingReadView::Short => self
                        .read_active_chunk4_scalar_fallback::<B>(&ring, eff, &c, runtime, !unitary),
                },
            }
        };

        let r_win_4 = active.r_win;
        if unitary {
            return core::array::from_fn(|f| {
                let r_arr = r_win_4[f].to_array();
                QuadTopRead {
                    v_read: r_arr,
                    r_win: r_arr,
                    cb_v_read: active.cb_r_win[f].map_or(r_arr, |cb| cb.to_array()),
                    c_lfo: active.c_lfo[f],
                    s_lfo: active.s_lfo[f],
                }
            });
        }
        let has_stateful_schroeder = schroeder
            .as_deref()
            .is_some_and(PartitionedSchroederBank::has_active_delays);
        let v_read_4 = if let Some(ap) = schroeder {
            ap.step_chunk4::<B>(r_win_4, eff.cos_scat, eff.sin_scat)
        } else {
            let x_clean = r_win_4.map(SimdVec4::scrub_recursive_state);
            apply_so4_odd_chunk4(
                apply_so4_even_chunk4(x_clean, eff.cos_scat, eff.sin_scat),
                eff.cos_scat,
                eff.sin_scat,
            )
        };
        let cb_4 = if let [Some(cb0), Some(cb1), Some(cb2), Some(cb3)] = active.cb_r_win {
            let xc = [cb0, cb1, cb2, cb3].map(SimdVec4::scrub_recursive_state);
            apply_so4_odd_chunk4(
                apply_so4_even_chunk4(xc, eff.cos_scat, eff.sin_scat),
                eff.cos_scat,
                eff.sin_scat,
            )
            .map(SimdVec4::to_array)
        } else if eff.cb_tap_mask != 0 && has_stateful_schroeder {
            let xc = r_win_4.map(SimdVec4::scrub_recursive_state);
            apply_so4_odd_chunk4(
                apply_so4_even_chunk4(xc, eff.cos_scat, eff.sin_scat),
                eff.cos_scat,
                eff.sin_scat,
            )
            .map(SimdVec4::to_array)
        } else {
            v_read_4.map(SimdVec4::to_array)
        };
        core::array::from_fn(|f| QuadTopRead {
            v_read: v_read_4[f].to_array(),
            r_win: r_win_4[f].to_array(),
            cb_v_read: cb_4[f],
            c_lfo: active.c_lfo[f],
            s_lfo: active.s_lfo[f],
        })
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16};

    use super::*;
    use crate::bin::arena_wire::{TRANSPORT_FLAG_EXT_F32, TransportQuadWire};
    use crate::graph::transport::ring::{ExtRingAllocSpec, TransportExtRing};
    use crate::math::{DefaultMathBackend, f32_to_fp16};

    fn assert_top_read_0ulp(got: &QuadTopRead, expected: &QuadTopRead) {
        assert_eq!(
            got.v_read.map(f32::to_bits),
            expected.v_read.map(f32::to_bits)
        );
        assert_eq!(
            got.r_win.map(f32::to_bits),
            expected.r_win.map(f32::to_bits)
        );
        assert_eq!(
            got.cb_v_read.map(f32::to_bits),
            expected.cb_v_read.map(f32::to_bits)
        );
        assert_eq!(
            got.c_lfo.map(f32::to_bits),
            expected.c_lfo.map(f32::to_bits)
        );
        assert_eq!(
            got.s_lfo.map(f32::to_bits),
            expected.s_lfo.map(f32::to_bits)
        );
    }

    fn sample_quad_and_eff(
        seed: u64,
    ) -> (
        TransportQuadHotCompact,
        QuadEffectiveTargets,
        QuadColdRuntime,
    ) {
        let mut st = seed.wrapping_add(1);
        let mut next_u = || {
            st = st
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((st >> 40) as f32) / ((1_u32 << 24) as f32)
        };
        let quad = TransportQuadHotCompact {
            delay_samples: [
                8.3 + next_u() * 12.0,
                11.7 + next_u() * 12.0,
                15.1 + next_u() * 12.0,
                19.4 + next_u() * 12.0,
            ],
            ramp_spans_samples: [0.0, 4.5 * next_u(), 9.2 * next_u(), 6.0 * next_u()],
            write_ptr: (seed as u32) & 63,
            lfo_phase_q32: seed as u32,
            lfo_inc_q32: 0x0123_4567,
            ramp_phase_q32: (seed.wrapping_mul(0x9E37_79B9) >> 16) as u32,
            ramp_inc_q32: 0x0246_8ACE,
            ramp_phase_off_q16: [0, 0x4000, 0x8000, 0xC000],
            ..Default::default()
        };
        let eff = QuadEffectiveTargets {
            lfo_depths_eff: [0.0, 1.2 * next_u(), 2.5 * next_u(), 0.7 * next_u()],
            delay_scale_pow2: 0.95 + 0.1 * next_u(),
            tank_delay_mod_48k: (next_u() - 0.5) * 2.0,
            scale_inv_rho_vm: 1.0,
            window_depth_eff: 0.85,
            ramp_span_scale: 1.0,
            ramp_rate_hz_eff: 1.5,
            use_bspline_window: (seed & 1) != 0,
            half_alpha_cubic: 0.5 * next_u(),
            cb_tap_mask: if (seed & 2) != 0 { 0xF } else { 0 },
            d_os: if (seed & 4) != 0 { 1.5 } else { 0.0 },
            d_os_tap: [0.5, 1.0, 1.5, 0.25],
            has_wet_or_series_out: (seed & 8) != 0,
            g_loop_eff: 0.65 * (next_u() - 0.2),
            mu_freeze: if (seed & 16) != 0 { 0.35 } else { 0.0 },
            cos_scat: 0.923_879_5,
            sin_scat: 0.382_683_43,
            ..Default::default()
        };
        let runtime = QuadColdRuntime {
            lfo_phase_lanes_q32: [0x1000_0000, 0x5000_0000, 0x9000_0000, 0xD000_0000],
            lfo_inc_lanes_q32: [0x0111_1111, 0x0222_2222, 0x0333_3333, 0x0444_4444],
            lfo_lane_skew: if (seed & 64) != 0 {
                [0.0, 0.2, -0.15, 0.3]
            } else {
                [0.0; 4]
            },
            d_curr: [10.0, 12.0, 14.0, 16.0],
            ..Default::default()
        };
        (quad, eff, runtime)
    }

    fn make_populated_ext(flags: u8, want_none: bool) -> TransportExtRing<'static> {
        if want_none {
            return TransportExtRing::none();
        }
        let mut wire = TransportQuadWire::new_zeroed();
        wire.delay_samples = [12.0, 16.0, 20.0, 24.0].map(F32::new);
        wire.flags = flags;
        let mut ext = TransportExtRing::new_owned_with_headroom(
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
        .unwrap();
        for f in 0..128_u32 {
            let v = (f as f32) * 0.005 - 0.3;
            let _ = ext.write_frame(f, [v, -v, v * 0.5, -v * 0.25]);
        }
        ext
    }

    #[test]
    fn test_read_chunk4_0ulp_parity_across_storage_and_edge_cases() {
        let mut inline_a = [[0_u16; 4]; TRANSPORT_INLINE_QUAD0_CAP];
        for (i, frame) in inline_a.iter_mut().enumerate() {
            for (k, slot) in frame.iter_mut().enumerate() {
                *slot = f32_to_fp16(((i * 4 + k) as f32) * 0.01 - 1.2);
            }
        }
        let mut inline_b = inline_a;
        let (mut qa, eff, mut rta) = sample_quad_and_eff(0b111_1111);
        rta.d_curr[1] = f32::NAN;
        let (mut qb, mut rtb) = (qa, rta);
        let got = qa.read_top_of_frame_chunk4::<DefaultMathBackend>(
            QuadRingMut::Inline(&mut inline_a),
            None,
            &eff,
            &mut rta,
        );
        for f in 0..4 {
            let exp = qb.read_top_of_frame_v_read::<DefaultMathBackend>(
                QuadRingMut::Inline(&mut inline_b),
                None,
                &eff,
                &mut rtb,
            );
            qb.write_ptr = qb.write_ptr.wrapping_sub(1) & ((TRANSPORT_INLINE_QUAD0_CAP - 1) as u32);
            assert_top_read_0ulp(&got[f], &exp);
        }
        assert_eq!(rta.d_curr.map(f32::to_bits), rtb.d_curr.map(f32::to_bits));

        for &(flags, want_none) in &[(0_u8, false), (TRANSPORT_FLAG_EXT_F32, false), (0_u8, true)] {
            let mut ext_a = make_populated_ext(flags, want_none);
            let mut ext_b = make_populated_ext(flags, want_none);
            let (mut q1, mut e1, mut r1) = sample_quad_and_eff(0b010_1111);
            e1.lfo_depths_eff = [0.5; 4];
            let (mut q2, mut r2) = (q1, r1);
            let mask = (QuadRingMut::Ext(&mut ext_a).cap() - 1) as u32;
            let r_chunk = q1.read_top_of_frame_chunk4::<DefaultMathBackend>(
                QuadRingMut::Ext(&mut ext_a),
                None,
                &e1,
                &mut r1,
            );
            for f in 0..4 {
                let exp = q2.read_top_of_frame_v_read::<DefaultMathBackend>(
                    QuadRingMut::Ext(&mut ext_b),
                    None,
                    &e1,
                    &mut r2,
                );
                q2.write_ptr = q2.write_ptr.wrapping_sub(1) & mask;
                assert_top_read_0ulp(&r_chunk[f], &exp);
            }
        }

        // Non-finite fallback + stateful Schroeder path
        let (mut qf, mut ef, mut rf) = sample_quad_and_eff(3);
        ef.lfo_depths_eff[0] = f32::INFINITY;
        let (mut qf2, mut rf2) = (qf, rf);
        let rf_chunk = qf.read_top_of_frame_chunk4::<DefaultMathBackend>(
            QuadRingMut::Inline(&mut inline_a),
            None,
            &ef,
            &mut rf,
        );
        for f in 0..4 {
            let exp = qf2.read_top_of_frame_v_read::<DefaultMathBackend>(
                QuadRingMut::Inline(&mut inline_b),
                None,
                &ef,
                &mut rf2,
            );
            qf2.write_ptr =
                qf2.write_ptr.wrapping_sub(1) & ((TRANSPORT_INLINE_QUAD0_CAP - 1) as u32);
            assert_top_read_0ulp(&rf_chunk[f], &exp);
        }

        let mut ap_wire = TransportQuadWire::new_zeroed();
        ap_wire.allpass_delays = [5, 0, 0, 0];
        ap_wire.allpass_g_fp16 = [0.4, 0.0, 0.0, 0.0].map(|v| U16::new(f32_to_fp16(v)));
        let mut ap_buf_a = [0.0_f32; 32];
        let mut ap_buf_b = [0.0_f32; 32];
        let mut ap_a = PartitionedSchroederBank::from_slice(&mut ap_buf_a, &ap_wire, 1.0).unwrap();
        let mut ap_b = PartitionedSchroederBank::from_slice(&mut ap_buf_b, &ap_wire, 1.0).unwrap();
        let (mut qs_a, mut es, mut rs_a) = sample_quad_and_eff(0b010_0010);
        es.cb_tap_mask = 0xF;
        es.d_os = 0.0;
        let (mut qs_b, mut rs_b) = (qs_a, rs_a);
        let rs_chunk = qs_a.read_top_of_frame_chunk4::<DefaultMathBackend>(
            QuadRingMut::Inline(&mut inline_a),
            Some(&mut ap_a),
            &es,
            &mut rs_a,
        );
        for f in 0..4 {
            let exp = qs_b.read_top_of_frame_v_read::<DefaultMathBackend>(
                QuadRingMut::Inline(&mut inline_b),
                Some(&mut ap_b),
                &es,
                &mut rs_b,
            );
            qs_b.write_ptr =
                qs_b.write_ptr.wrapping_sub(1) & ((TRANSPORT_INLINE_QUAD0_CAP - 1) as u32);
            assert_top_read_0ulp(&rs_chunk[f], &exp);
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]

        #[test]
        fn prop_read_chunk4_0ulp_parity(seed in 0_u64..100_000_u64) {
            let mut inline_a = [[0_u16; 4]; TRANSPORT_INLINE_QUAD0_CAP];
            for (i, frame) in inline_a.iter_mut().enumerate() {
                for (k, slot) in frame.iter_mut().enumerate() {
                    let v = (((i.wrapping_mul(17).wrapping_add(k * 7).wrapping_add(seed as usize)) & 255) as f32) * (1.0 / 128.0) - 1.0;
                    *slot = f32_to_fp16(v);
                }
            }
            let mut inline_b = inline_a;
            let (mut qa, eff, mut rta) = sample_quad_and_eff(seed);
            let (mut qb, mut rtb) = (qa, rta);
            let got = qa.read_top_of_frame_chunk4::<DefaultMathBackend>(
                QuadRingMut::Inline(&mut inline_a),
                None,
                &eff,
                &mut rta,
            );
            for f in 0..4 {
                let exp = qb.read_top_of_frame_v_read::<DefaultMathBackend>(
                    QuadRingMut::Inline(&mut inline_b),
                    None,
                    &eff,
                    &mut rtb,
                );
                qb.write_ptr = qb.write_ptr.wrapping_sub(1) & ((TRANSPORT_INLINE_QUAD0_CAP - 1) as u32);
                assert_top_read_0ulp(&got[f], &exp);
            }
            assert_eq!(rta.d_curr.map(f32::to_bits), rtb.d_curr.map(f32::to_bits));
        }
    }
}
