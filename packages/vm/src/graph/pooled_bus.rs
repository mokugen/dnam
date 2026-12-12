//! Unified `SONA v5.0` Stage-Addressable Pooled Buses `{P, Q, T}` (`PooledBusPHot` `328 B`,
//! `PooledBusQHot` `36 B`, `SparseErBank8Hot` `128 B`, and gated cold `Node1MidStripBridgeCold`;
//! `ADR-0030`, `ref[arch.operators.tri-kernel]`, `ref[dsp.crossbar.top-of-frame]`).
//!
//! Strictly `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`.

#![forbid(unsafe_code)]

pub mod node1;
pub mod sparse_er;

pub use node1::{
    NODE1_BRIDGE_DELAY_2X, NODE1_BRIDGE_DELAY_4X, NODE1_MAX_FB_GAIN, NODE1_MIN_TAU_RING,
    NODE1_RING_CAP, NODE1_RING_MASK, Node1MidStripBridgeCold, compute_node1_tau_ring,
    node1_bridge_delay_samples,
};
pub use sparse_er::{
    SPARSE_ER_BANK8_HOT_BYTES, SPARSE_ER_DAMP_STATE_BYTES, SparseErBank8Hot, SparseErDampState,
};

use core::mem::{align_of, size_of};

use dnam_kernels::{
    CarrierBasisWeightsVec4, HilbertH1StereoKernel, KernelVec4, OpNPreV4Hoisted, OpNPreV4HotState,
    PhasorQ32Bank4, StereoAnalyticQuadrature, StereoCarrierRotorVec4, StereoVec8,
    T1DcBlockerStereo, T1PlusKernel, T1PlusParams, canonicalize_zero_f32_bits,
    compute_t1_dc_blocker_coeffs_clamped, eval_carrier_3basis_stereo_vec4,
    interpolate_hilbert_h1_alphas, rotate_carrier_stereo_phase_vec4,
};

use crate::math::{MathBackend, Q32_SCALE_F64, rcp_nr6_f64, round_half_away_f64};

/// Exact hot L1D footprint of [`PooledBusPHot`] (`248 + 24 + 56 == 328 B`).
pub const POOLED_BUS_P_HOT_BYTES: usize = 328;

/// Exact hot L1D footprint of [`PooledBusQHot`] (`36 B`).
pub const POOLED_BUS_Q_HOT_BYTES: usize = 36;

/// Exact `328 B` (`align(4)`) Pooled Atom `P` hot state (`HilbertH1StereoKernel` `248 B` +
/// `T1DcBlockerStereo` `24 B` + `T1PlusKernel` `56 B`), clocked post-upsampler at `f_{s,core}`
/// for `0.00`-sample skew against strips (`ref[dsp.crossbar.top-of-frame]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PooledBusPHot {
    /// Native `f_{s,core}` 6-stage stereo `H1` Hilbert all-pass lattice (`248 B`).
    pub hilbert: HilbertH1StereoKernel,
    /// Stereo `5 Hz` `T1` DC blocker ahead of sub-octave tracking (`24 B`).
    pub t1_dc: T1DcBlockerStereo,
    /// Dual-octave `T1+` analytic sub-harmonic tracker (`56 B`).
    pub t1_plus: T1PlusKernel,
}

const _: () = assert!(size_of::<PooledBusPHot>() == POOLED_BUS_P_HOT_BYTES);
const _: () = assert!(align_of::<PooledBusPHot>() == 4);

impl Default for PooledBusPHot {
    #[inline]
    fn default() -> Self {
        Self::new_48k()
    }
}

impl PooledBusPHot {
    /// Creates a resting `+0.0` [`PooledBusPHot`] hydrated for `48 kHz` (`Live 2x` = `96 kHz`).
    #[inline]
    #[must_use]
    pub fn new_48k() -> Self {
        Self::for_core_rate(96_000.0)
    }

    /// Creates a resting `+0.0` [`PooledBusPHot`] hydrated for core rate `f_s_core_hz` (`44.1..384 kHz`).
    #[inline]
    #[must_use]
    pub fn for_core_rate(f_s_core_hz: f64) -> Self {
        let fs = if f_s_core_hz.is_finite() && f_s_core_hz > 0.0 {
            f_s_core_hz
        } else {
            96_000.0
        };
        let (alpha_i, alpha_q) = interpolate_hilbert_h1_alphas(fs as f32);
        let (dc_pole, _) = compute_t1_dc_blocker_coeffs_clamped(fs);
        Self {
            hilbert: HilbertH1StereoKernel::with_coeffs(alpha_i, alpha_q),
            t1_dc: T1DcBlockerStereo::with_pole(dc_pole),
            t1_plus: T1PlusKernel::new(),
        }
    }

    /// Retimes `H1` all-pass coefficients and `T1` DC blocker pole for a new core rate without
    /// altering state structure (cold path).
    #[inline]
    pub fn retime_core_rate(&mut self, f_s_core_hz: f64) {
        let fs = if f_s_core_hz.is_finite() && f_s_core_hz > 0.0 {
            f_s_core_hz
        } else {
            96_000.0
        };
        let (alpha_i, alpha_q) = interpolate_hilbert_h1_alphas(fs as f32);
        self.hilbert.alpha_i = alpha_i;
        self.hilbert.alpha_q = alpha_q;
        let (dc_pole, _) = compute_t1_dc_blocker_coeffs_clamped(fs);
        self.t1_dc.set_pole(dc_pole);
    }

    /// Resets recursive `H1`, `T1` DC blocker, and `T1+` states to analytical resting equilibrium.
    #[inline]
    pub fn reset_state(&mut self) {
        self.hilbert.reset();
        self.t1_dc.reset();
        self.t1_plus.reset();
    }
}

/// Exact `36 B` (`align(4)`) Pooled Atom `Q` hot state (`OpNPreV4HotState`, `4`-FMA `C^1` Hermite
/// staircase quantizer + `Q0.32` phase-wrap ZOH, routable across `Node 0` and `Node 2`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct PooledBusQHot {
    /// `36 B` quantizer + clocked ZOH state (`zero` 64-bit RT integers).
    pub state: OpNPreV4HotState,
}

const _: () = assert!(size_of::<PooledBusQHot>() == POOLED_BUS_Q_HOT_BYTES);
const _: () = assert!(align_of::<PooledBusQHot>() == 4);

impl PooledBusQHot {
    /// Creates a zero-initialized [`PooledBusQHot`] at canonical `+0.0` equilibrium.
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            state: OpNPreV4HotState::zero(),
        }
    }

    /// Resets ZOH hold/phase state to canonical `+0.0`.
    #[inline]
    pub fn reset(&mut self) {
        self.state = OpNPreV4HotState::zero();
    }

    /// Steps `Q` on stereo `(in_l, in_r)` and blends by `mix in [0.0, 1.0]` (`0-ULP` bypass if `0`).
    #[inline(always)]
    pub fn step_blended_stereo(
        &mut self,
        in_l: f32,
        in_r: f32,
        mix: f32,
        hoisted: &OpNPreV4Hoisted,
    ) -> [f32; 2] {
        if mix <= 0.0 {
            return [
                canonicalize_zero_f32_bits(in_l),
                canonicalize_zero_f32_bits(in_r),
            ];
        }
        let (ql, qr) = self.state.step_stereo(in_l, in_r, hoisted);
        let m = mix.min(1.0);
        [
            canonicalize_zero_f32_bits(in_l + m * (ql - in_l)),
            canonicalize_zero_f32_bits(in_r + m * (qr - in_r)),
        ]
    }
}

/// Computes `1x` signed `Q0.32` phase increment at `f_{s,vm}` and exact bit-shifted core increment
/// `inc_core = inc_1x >> log2(m_core)` (`0 IDIV`, `0 FDIV` via `rcp_nr6_f64`), guaranteeing `0-ULP`
/// `Live 2x <-> Master 4x <-> 384 kHz 1x` LFO phase parity at every host `sub == 0` frame!
#[inline]
#[must_use]
pub fn compute_phasor_inc_1x_and_core(freq_hz: f32, f_s_vm_hz: f64, m_core: usize) -> (u32, u32) {
    let fs = if f_s_vm_hz.is_finite() && f_s_vm_hz > 0.0 {
        f_s_vm_hz
    } else {
        48_000.0
    };
    let max_f = (0.49 * fs) as f32;
    let f_eff = if freq_hz.is_finite() {
        freq_hz.clamp(-max_f, max_f)
    } else {
        0.0
    };
    let inc_1x_i64 = round_half_away_f64(f64::from(f_eff) * Q32_SCALE_F64 * rcp_nr6_f64(fs)) as i64;
    let inc_1x = inc_1x_i64 as i32;
    let shift: u32 = match m_core {
        4 => 2,
        2 => 1,
        _ => 0,
    };
    let inc_core = inc_1x >> shift;
    (inc_1x as u32, inc_core as u32)
}

/// Cohesive chunk-hoisted parameters for stepping [`PooledBusPHot`] at core rate `f_{s,core}`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PooledPStepParams<V: KernelVec4> {
    /// Pre-clamped `T1+` analytic sub-harmonic tracker parameters.
    pub t1_params: T1PlusParams,
    /// Decoded `3 x 4` carrier basis weights (`w0`, `w1`, `w2`).
    pub basis_w: CarrierBasisWeightsVec4<V>,
    /// Stereo carrier phase offset cosines across 4 oscillators (`[1.0; 4]` at mono).
    pub st_cos: V,
    /// Stereo carrier phase offset sines across 4 oscillators (`[0.0; 4]` at mono).
    pub st_sin: V,
    /// Pooled `P` carrier output gain (`0.0` at idle bypass).
    pub op_p_gain: f32,
}

/// Evaluates one core-rate subsample of Pooled Atom `P` (`H1` Hilbert + `T1` DC + `T1+` sub-octaves
/// + `4x Q0.32` quadrature phasors) and returns:
/// - `p_carrier: B::Stereo8` (`4L + 4R` strip carrier driving `P -> L` and `P -> D`),
/// - `sub_inject_lr: [f32; 2]` (`-1/-2 Oct` sub-octave stereo mix for `Node 0` / strip feed).
#[inline(always)]
pub fn step_pooled_p_subsample<B: MathBackend>(
    p: &mut PooledBusPHot,
    phasors: &mut PhasorQ32Bank4,
    u_core_lr: [f32; 2],
    params: &PooledPStepParams<B::Vec4>,
) -> (B::Stereo8, [f32; 2]) {
    let (dc_l, dc_r) = p.t1_dc.step_stereo(u_core_lr[0], u_core_lr[1]);
    let ((i_l, q_l), (i_r, q_r)) = p.hilbert.step_stereo_vec4::<B::Vec4>(dc_l, dc_r);
    let t1 = p
        .t1_plus
        .step_stereo_preclamped(i_l, q_l, i_r, q_r, &params.t1_params);
    let (cos_l_arr, sin_l_arr) = phasors.step_quadrature();
    let cos_l = B::Vec4::load(&cos_l_arr);
    let sin_l = B::Vec4::load(&sin_l_arr);
    let (cos_r, sin_r) =
        rotate_carrier_stereo_phase_vec4(cos_l, sin_l, params.st_cos, params.st_sin);
    let rotor = StereoCarrierRotorVec4 {
        cos_l,
        sin_l,
        cos_r,
        sin_r,
    };
    let quad = StereoAnalyticQuadrature { i_l, q_l, i_r, q_r };
    let (car_l, car_r) =
        eval_carrier_3basis_stereo_vec4(&quad, &rotor, &params.basis_w, params.op_p_gain);
    let t1_vec = B::Vec4::from_array([t1[0], t1[2], t1[4], t1[6]]);
    let g_p = B::Vec4::splat(params.op_p_gain);
    let p_l = car_l.fma(t1_vec, g_p);
    let p_r = car_r.fma(t1_vec, g_p);
    let sub_common = canonicalize_zero_f32_bits(params.op_p_gain * (t1[0] + t1[2] + t1[6]));
    (B::Stereo8::from_lr(p_l, p_r), [sub_common, sub_common])
}

/// Evaluates one core-rate subsample of Pooled Atom `P` for `1 -> 1` mono execution (`0-ULP`
/// bit-identical to the Left half of [`step_pooled_p_subsample`] when `u_L == u_R`, `REQ-7.4`).
#[inline(always)]
pub fn step_pooled_p_subsample_mono4<B: MathBackend>(
    p: &mut PooledBusPHot,
    phasors: &mut PhasorQ32Bank4,
    u_core: f32,
    params: &PooledPStepParams<B::Vec4>,
) -> (B::Vec4, f32) {
    let (car, sub) = step_pooled_p_subsample::<B>(p, phasors, [u_core, u_core], params);
    (car.into_lr().0, sub[0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::ScalarBackend;

    #[test]
    fn test_pooled_p_bit_shift_phase_parity_across_1x_2x_4x_and_q_bypass() {
        assert_eq!(size_of::<PooledBusPHot>(), 328);
        assert_eq!(size_of::<PooledBusQHot>(), 36);

        // Bit-shift inc_core = inc_1x >> log2(m_core) aligns every host-frame boundary at sub==0.
        let (inc_1x, inc_2x) = compute_phasor_inc_1x_and_core(120.0, 48_000.0, 2);
        let (inc_1x_b, inc_4x) = compute_phasor_inc_1x_and_core(120.0, 48_000.0, 4);
        assert_eq!(inc_1x, inc_1x_b);
        assert_eq!(inc_2x, ((inc_1x as i32) >> 1) as u32);
        assert_eq!(inc_4x, ((inc_1x as i32) >> 2) as u32);

        let mut p1 = PhasorQ32Bank4::new([0; 4], [inc_1x; 4]);
        let mut p2 = PhasorQ32Bank4::new([0; 4], [inc_2x; 4]);
        let mut p4 = PhasorQ32Bank4::new([0; 4], [inc_4x; 4]);
        for _ in 0..32 {
            // Relock sub == 0 phase identically across m_core in {1, 2, 4} (TSYN parity).
            let phase_ref = p1.phase;
            p2.phase = phase_ref;
            p4.phase = phase_ref;
            let (c1, s1) = p1.step_quadrature();
            let (c2, s2) = p2.step_quadrature();
            let _ = p2.step_quadrature();
            let (c4, s4) = p4.step_quadrature();
            for _ in 0..3 {
                let _ = p4.step_quadrature();
            }
            assert_eq!(c1.map(f32::to_bits), c2.map(f32::to_bits));
            assert_eq!(c1.map(f32::to_bits), c4.map(f32::to_bits));
            assert_eq!(s1.map(f32::to_bits), s2.map(f32::to_bits));
            assert_eq!(s1.map(f32::to_bits), s4.map(f32::to_bits));
        }

        // PooledBusP zero-DC + non-zero carrier smoke check.
        let mut bus_p = PooledBusPHot::default();
        let mut ph = PhasorQ32Bank4::new([0; 4], [inc_2x; 4]);
        let basis = CarrierBasisWeightsVec4 {
            w0: <ScalarBackend as MathBackend>::Vec4::splat(0.5),
            w1: <ScalarBackend as MathBackend>::Vec4::splat(0.25),
            w2: <ScalarBackend as MathBackend>::Vec4::splat(0.1),
        };
        let ones = <ScalarBackend as MathBackend>::Vec4::splat(1.0);
        let zeros = <ScalarBackend as MathBackend>::Vec4::zero();
        let params = PooledPStepParams {
            t1_params: T1PlusParams::default(),
            basis_w: basis,
            st_cos: ones,
            st_sin: zeros,
            op_p_gain: 0.25,
        };
        let (car, sub) =
            step_pooled_p_subsample::<ScalarBackend>(&mut bus_p, &mut ph, [0.5, 0.5], &params);
        let (car_l, car_r) = car.into_lr();
        assert_eq!(
            car_l.to_array().map(f32::to_bits),
            car_r.to_array().map(f32::to_bits)
        );
        assert!(car_l.to_array().iter().all(|v| v.is_finite()));
        assert_eq!(sub[0].to_bits(), sub[1].to_bits());
        let mut bus_p_m = PooledBusPHot::default();
        let mut ph_m = PhasorQ32Bank4::new([0; 4], [inc_2x; 4]);
        let (car_m, sub_m) =
            step_pooled_p_subsample_mono4::<ScalarBackend>(&mut bus_p_m, &mut ph_m, 0.5, &params);
        assert_eq!(
            car_m.to_array().map(f32::to_bits),
            car_l.to_array().map(f32::to_bits)
        );
        assert_eq!(sub_m.to_bits(), sub[0].to_bits());

        // PooledBusQ bypass at mix == 0.0 is 0-ULP passthrough.
        let mut bus_q = PooledBusQHot::zero();
        let hoisted = OpNPreV4Hoisted::from_params(0.8, 0.5, 0.0, 4.0, 0.2, 0.5, 1.0);
        let y_byp = bus_q.step_blended_stereo(0.37, -0.41, 0.0, &hoisted);
        assert_eq!(y_byp[0].to_bits(), 0.37_f32.to_bits());
        assert_eq!(y_byp[1].to_bits(), (-0.41_f32).to_bits());
        let y_wet = bus_q.step_blended_stereo(0.37, -0.41, 1.0, &hoisted);
        assert!(y_wet[0].is_finite() && y_wet[1].is_finite());
        bus_q.reset();
    }
}
