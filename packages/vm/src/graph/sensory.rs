//! 4-lane `SensoryQuad` (`Op-M/N[Sense]`) continuous sensing bank and uniform pre-core stereo
//! input VCA (`#![forbid(unsafe_code)]`, `0 FDIV`, `0 FSQRT`, `0 IDIV`, `0 libm` in RT,
//! `ref[dsp.router.ballistic-envelope-bank]`, `ref[dsp.router.lr4-crossover]`).
//!
//! Executes four learned `2x2` `ZDF`
//! `TPT-SVF` filters, full-wave contractive `ParaLRU` followers emitting non-negative envelopes
//! `e[0..4]` into `ControlBus` `q3`, and a stereo-linked input VCA `g_in in [0.0, 2.0]`.

#![forbid(unsafe_code)]

use core::mem::{align_of, size_of};

pub mod cold;

pub use cold::SensoryQuadCold;

use dnam_kernels::{
    KernelVec4, LOG_VCA_MAX_ENV, LOG_VCA_MAX_OCT, LOG_VCA_MIN_OCT, TptSvfCoeffs4,
    UnifiedLogKneeVcaParams, eval_unified_log_knee_vca_vec4, f32_to_fp16, step_paralru_vec4,
    step_tpt_svf_vec4,
};

use crate::math::{MathBackend, ScalarVec4, clamp_finite_f32, exp2_signed_oct_f32, fp16_to_f32};

pub(crate) const SENSE_SVF_G_MIN: f32 = 1.0e-5;
pub(crate) const SENSE_SVF_G_MAX: f32 = 64.0;
pub(crate) const SENSE_SVF_G_FALLBACK: f32 = 0.25;
pub(crate) const SENSE_SVF_K_MIN: f32 = 0.0;
pub(crate) const SENSE_SVF_K_MAX: f32 = 8.0;
pub(crate) const SENSE_SVF_K_FALLBACK: f32 = core::f32::consts::FRAC_1_SQRT_2;
const SENSE_SVF_G_OCT_LIMIT: f32 = 4.0;
pub(crate) const SENSE_IN_LIMIT: f32 = 4.0;
pub(crate) const SENSE_TONE_LIMIT: f32 = 16.0;
pub(crate) const SENSE_VCA_W_LIMIT: f32 = 512.0;
const SENSE_VCA_BIAS_LIMIT: f32 = 1.0;
pub(crate) const SENSE_VCA_L_SCALE_LIMIT: f32 = 40.0;
pub(crate) const SENSE_VCA_SLOPE_LIMIT: f32 = 32.0;
const SENSE_VCA_EPS_SQ: f32 = 1.0e-30;
pub(crate) const RHO_UNITY_EPS_F64: f64 = 1.0e-12;
/// `ControlBus` `q3[0..4]` normalized sensory envelope upper bound (`[0.0, 1.0]`,
/// matching `GRA` `O(P+M)` BIBO `max_q3 = [1.0; 4]` while preserving raw `e_proj`
/// headroom up to `LOG_VCA_MAX_ENV` on line 489).
pub const CONTROL_BUS_ENV_MAX: f32 = 1.0;

const _: () = assert!(CONTROL_BUS_ENV_MAX == 1.0);

const _: () = assert!(
    SENSE_SVF_G_MIN > 0.0
        && SENSE_SVF_G_MIN < SENSE_SVF_G_FALLBACK
        && SENSE_SVF_G_FALLBACK < SENSE_SVF_G_MAX
);
const _: () = assert!(
    SENSE_SVF_K_MIN >= 0.0
        && SENSE_SVF_K_FALLBACK > SENSE_SVF_K_MIN
        && SENSE_SVF_K_FALLBACK < SENSE_SVF_K_MAX
);

/// Hot `64 B` (`16 B`-aligned) recursive + CIC-16 accumulator state for the 4-lane
/// `SensoryQuad` (`Op-M/N[Sense]`) sensing bank (`ref[dsp.router.ballistic-envelope-bank]`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SensoryQuadHot {
    /// Passive `TPT-SVF` first integrator state across 4 lanes.
    pub svf_s1: [f32; 4],
    /// Passive `TPT-SVF` second integrator state across 4 lanes.
    pub svf_s2: [f32; 4],
    /// Full-wave `ParaLRU` non-negative envelope state `e[0..4]`.
    pub lru_v: [f32; 4],
    /// CIC-16 boxcar anti-aliasing accumulator integrated over `K_ctrl` frames before `q3`.
    pub cic_acc: [f32; 4],
}

const _: () = assert!(size_of::<SensoryQuadHot>() == 64);
const _: () = assert!(align_of::<SensoryQuadHot>() == 16);

impl SensoryQuadHot {
    /// Returns zero-initialized `SensoryQuadHot` resting equilibrium state.
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            svf_s1: [0.0; 4],
            svf_s2: [0.0; 4],
            lru_v: [0.0; 4],
            cic_acc: [0.0; 4],
        }
    }

    /// Resets `TPT-SVF`, `ParaLRU`, and CIC-16 states back to analytical zero-DC resting equilibrium.
    #[inline]
    pub fn reset(&mut self) {
        self.svf_s1 = [0.0; 4];
        self.svf_s2 = [0.0; 4];
        self.lru_v = [0.0; 4];
        self.cic_acc = [0.0; 4];
    }

    /// Returns the instantaneous 4-lane `ParaLRU` sensing envelopes `e[0..4]`.
    #[inline]
    #[must_use]
    pub const fn envelopes(&self) -> [f32; 4] {
        self.lru_v
    }

    /// Normalizes the accumulated `cic_acc` by cold `inv_k_ctrl_f32` (`1 / K_ctrl`, `0 FDIV`)
    /// at a `3 kHz` `K_ctrl` boundary into `ControlBus` `q3` and resets `cic_acc` to zero.
    #[inline(always)]
    #[must_use]
    pub fn flush_and_take_cic_q3(&mut self, inv_k_ctrl_f32: f32) -> [f32; 4] {
        let inv_k = clamp_finite_f32(inv_k_ctrl_f32, 0.0, 1.0, 0.0);
        let q3 = [
            canonicalize_unit_env(clamp_finite_f32(
                self.cic_acc[0] * inv_k,
                0.0,
                CONTROL_BUS_ENV_MAX,
                0.0,
            )),
            canonicalize_unit_env(clamp_finite_f32(
                self.cic_acc[1] * inv_k,
                0.0,
                CONTROL_BUS_ENV_MAX,
                0.0,
            )),
            canonicalize_unit_env(clamp_finite_f32(
                self.cic_acc[2] * inv_k,
                0.0,
                CONTROL_BUS_ENV_MAX,
                0.0,
            )),
            canonicalize_unit_env(clamp_finite_f32(
                self.cic_acc[3] * inv_k,
                0.0,
                CONTROL_BUS_ENV_MAX,
                0.0,
            )),
        ];
        self.cic_acc = [0.0; 4];
        q3
    }
}

#[inline(always)]
pub(crate) fn canonicalize_unit_env(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

/// Compact hot `128 B` (`16 B`-aligned) `SensoryQuad` active parameters storing `svf_g_eff` /
/// `svf_a1` (`svf_a2`/`a3` derived once per chunk) and `fp16` mixing weights.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SensoryParamsHot {
    pub svf_a1: [f32; 4],
    pub svf_g_eff: [f32; 4],
    pub lru_alpha_rel: [f32; 4],
    pub lru_alpha_atk: [f32; 4],
    pub svf_k_fp16: [u16; 4],
    pub lru_kappa_fp16: [u16; 4],
    pub in_l_fp16: [u16; 4],
    pub in_r_fp16: [u16; 4],
    pub tone_lp_fp16: [u16; 4],
    pub tone_bp_fp16: [u16; 4],
    pub tone_hp_fp16: [u16; 4],
    pub vca_w_fp16: [u16; 4],
}

const _: () = assert!(size_of::<SensoryParamsHot>() == 128);
const _: () = assert!(align_of::<SensoryParamsHot>() == 16);

impl Default for SensoryParamsHot {
    #[inline]
    fn default() -> Self {
        Self::zero()
    }
}

impl SensoryParamsHot {
    /// Returns the safe identity hot configuration matching [`SensoryQuadCold::zero`].
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self::from_cold(&SensoryQuadCold::zero())
    }

    /// Packs the active `SensoryQuad` parameter arrays from [`SensoryQuadCold`] into `128 B`.
    #[inline]
    #[must_use]
    pub const fn from_cold(cold: &SensoryQuadCold) -> Self {
        Self {
            svf_a1: cold.svf_a1,
            svf_g_eff: cold.svf_g,
            lru_alpha_rel: cold.lru_alpha_rel,
            lru_alpha_atk: cold.lru_alpha_atk,
            svf_k_fp16: [
                f32_to_fp16(cold.svf_k[0]),
                f32_to_fp16(cold.svf_k[1]),
                f32_to_fp16(cold.svf_k[2]),
                f32_to_fp16(cold.svf_k[3]),
            ],
            lru_kappa_fp16: [
                f32_to_fp16(cold.lru_kappa[0]),
                f32_to_fp16(cold.lru_kappa[1]),
                f32_to_fp16(cold.lru_kappa[2]),
                f32_to_fp16(cold.lru_kappa[3]),
            ],
            in_l_fp16: [
                f32_to_fp16(cold.in_l[0]),
                f32_to_fp16(cold.in_l[1]),
                f32_to_fp16(cold.in_l[2]),
                f32_to_fp16(cold.in_l[3]),
            ],
            in_r_fp16: [
                f32_to_fp16(cold.in_r[0]),
                f32_to_fp16(cold.in_r[1]),
                f32_to_fp16(cold.in_r[2]),
                f32_to_fp16(cold.in_r[3]),
            ],
            tone_lp_fp16: [
                f32_to_fp16(cold.tone_lp[0]),
                f32_to_fp16(cold.tone_lp[1]),
                f32_to_fp16(cold.tone_lp[2]),
                f32_to_fp16(cold.tone_lp[3]),
            ],
            tone_bp_fp16: [
                f32_to_fp16(cold.tone_bp[0]),
                f32_to_fp16(cold.tone_bp[1]),
                f32_to_fp16(cold.tone_bp[2]),
                f32_to_fp16(cold.tone_bp[3]),
            ],
            tone_hp_fp16: [
                f32_to_fp16(cold.tone_hp[0]),
                f32_to_fp16(cold.tone_hp[1]),
                f32_to_fp16(cold.tone_hp[2]),
                f32_to_fp16(cold.tone_hp[3]),
            ],
            vca_w_fp16: [
                f32_to_fp16(cold.vca_w[0]),
                f32_to_fp16(cold.vca_w[1]),
                f32_to_fp16(cold.vca_w[2]),
                f32_to_fp16(cold.vca_w[3]),
            ],
        }
    }

    /// Updates modulated `svf_g_eff = cold.svf_g * exp2(clamp(g_oct, -4, 4))` and recomputes
    /// `svf_a1` with `0 FDIV` at `3 kHz` control ticks (`ref[dsp.zoh.router-detector]`).
    #[inline]
    pub fn update_svf_mod_g_oct(&mut self, cold: &SensoryQuadCold, g_oct: [f32; 4]) {
        let mut g_eff = [0.0_f32; 4];
        let mut k_arr = [0.0_f32; 4];
        for lane in 0..4 {
            let oct = clamp_finite_f32(
                g_oct[lane],
                -SENSE_SVF_G_OCT_LIMIT,
                SENSE_SVF_G_OCT_LIMIT,
                0.0,
            );
            g_eff[lane] = (cold.svf_g[lane] * exp2_signed_oct_f32(oct))
                .clamp(SENSE_SVF_G_MIN, SENSE_SVF_G_MAX);
            k_arr[lane] = clamp_finite_f32(
                fp16_to_f32(self.svf_k_fp16[lane]),
                SENSE_SVF_K_MIN,
                SENSE_SVF_K_MAX,
                SENSE_SVF_K_FALLBACK,
            );
        }
        let svf = TptSvfCoeffs4::from_gk(ScalarVec4(g_eff), ScalarVec4(k_arr));
        self.svf_g_eff = g_eff;
        self.svf_a1 = svf.a1.0;
    }

    /// Steps one frame via [`SensoryChunkRegs`] with `0-ULP` chunk parity.
    #[inline(always)]
    pub fn step_frame<B: MathBackend>(
        &self,
        hot: &mut SensoryQuadHot,
        x_l: f32,
        x_r: f32,
        vca_params: UnifiedLogKneeVcaParams,
        peak_rms_mix: f32,
    ) -> (f32, f32) {
        let mut regs = SensoryChunkRegs::<B::Vec4>::load::<B>(self, hot, vca_params, peak_rms_mix);
        let e_proj = regs.step_sensing_lane_only(x_l, x_r);
        regs.store(hot);
        let g_in =
            eval_unified_log_knee_vca_vec4(B::Vec4::splat(e_proj), &regs.vca_params).to_array()[0];
        if g_in == 1.0 {
            (x_l, x_r)
        } else {
            (g_in * x_l, g_in * x_r)
        }
    }
}

/// Pre-decoded static `SensoryQuad v4` parameter registers cached across callbacks (`0-ULP`).
#[derive(Clone, Copy, Debug)]
pub struct SensoryStaticRegs<V: KernelVec4> {
    pub in_l: V,
    pub in_r: V,
    pub svf: TptSvfCoeffs4<V>,
    pub tone_lp: V,
    pub tone_bp: V,
    pub tone_hp: V,
    pub lru_alpha_rel: V,
    pub lru_alpha_atk: V,
    pub lru_kappa: V,
    pub vca_w: V,
    pub vca_params: UnifiedLogKneeVcaParams,
    pub peak_rms_mix: f32,
}

impl<V: KernelVec4> SensoryStaticRegs<V> {
    /// Zero-initialized placeholder for pre-allocated cold cache slots.
    #[must_use]
    pub fn zero() -> Self {
        let z = V::zero();
        Self {
            in_l: z,
            in_r: z,
            svf: TptSvfCoeffs4 {
                a1: z,
                a2: z,
                a3: z,
                k: z,
                two_k: z,
            },
            tone_lp: z,
            tone_bp: z,
            tone_hp: z,
            lru_alpha_rel: z,
            lru_alpha_atk: z,
            lru_kappa: z,
            vca_w: z,
            vca_params: UnifiedLogKneeVcaParams::default(),
            peak_rms_mix: 0.0,
        }
    }

    /// Decodes static `SensoryParamsHot` and VCA scalars into SIMD registers once per update.
    #[inline(always)]
    #[must_use]
    pub fn from_params<B: MathBackend<Vec4 = V>>(
        params: &SensoryParamsHot,
        vca_params: UnifiedLogKneeVcaParams,
        peak_rms_mix: f32,
    ) -> Self {
        let g_eff = V::load(&params.svf_g_eff);
        let a1 = V::load(&params.svf_a1);
        let a2 = g_eff.mul(a1);
        let a3 = g_eff.mul(a2);
        let svf_k = B::fp16x4_to_vec4(&params.svf_k_fp16);
        Self {
            in_l: B::fp16x4_to_vec4(&params.in_l_fp16),
            in_r: B::fp16x4_to_vec4(&params.in_r_fp16),
            svf: TptSvfCoeffs4 {
                a1,
                a2,
                a3,
                k: svf_k,
                two_k: svf_k.add(svf_k),
            },
            tone_lp: B::fp16x4_to_vec4(&params.tone_lp_fp16),
            tone_bp: B::fp16x4_to_vec4(&params.tone_bp_fp16),
            tone_hp: B::fp16x4_to_vec4(&params.tone_hp_fp16),
            lru_alpha_rel: V::load(&params.lru_alpha_rel),
            lru_alpha_atk: V::load(&params.lru_alpha_atk),
            lru_kappa: B::fp16x4_to_vec4(&params.lru_kappa_fp16),
            vca_w: B::fp16x4_to_vec4(&params.vca_w_fp16),
            vca_params: vca_params.clamped(),
            peak_rms_mix: clamp_finite_f32(peak_rms_mix, 0.0, 1.0, 0.0),
        }
    }
}

/// Register-hoisted `SensoryQuad v4` parameters, CIC-16 accumulator, and VCA law state
/// held across a `4`-frame microchunk (`0-ULP` `process(1) x 4 == process(4)` parity).
#[derive(Clone, Copy, Debug)]
pub struct SensoryChunkRegs<V: KernelVec4> {
    pub in_l: V,
    pub in_r: V,
    pub svf: TptSvfCoeffs4<V>,
    pub tone_lp: V,
    pub tone_bp: V,
    pub tone_hp: V,
    pub lru_alpha_rel: V,
    pub lru_alpha_atk: V,
    pub lru_kappa: V,
    pub vca_w: V,
    pub s1: V,
    pub s2: V,
    pub lru_v: V,
    pub cic_acc: V,
    pub vca_params: UnifiedLogKneeVcaParams,
    pub peak_rms_mix: f32,
}

impl<V: KernelVec4> SensoryChunkRegs<V> {
    /// Constructs working registers from pre-decoded [`SensoryStaticRegs`] and `SensoryQuadHot` state.
    #[inline(always)]
    #[must_use]
    pub fn from_static_and_hot(st: &SensoryStaticRegs<V>, hot: &SensoryQuadHot) -> Self {
        Self {
            in_l: st.in_l,
            in_r: st.in_r,
            svf: st.svf,
            tone_lp: st.tone_lp,
            tone_bp: st.tone_bp,
            tone_hp: st.tone_hp,
            lru_alpha_rel: st.lru_alpha_rel,
            lru_alpha_atk: st.lru_alpha_atk,
            lru_kappa: st.lru_kappa,
            vca_w: st.vca_w,
            s1: V::load(&hot.svf_s1),
            s2: V::load(&hot.svf_s2),
            lru_v: V::load(&hot.lru_v),
            cic_acc: V::load(&hot.cic_acc),
            vca_params: st.vca_params,
            peak_rms_mix: st.peak_rms_mix,
        }
    }

    /// Loads `128 B` hot `SensoryParamsHot` (computing `svf_a2/a3` once per chunk), recursive
    /// state, and Log-Knee VCA parameters into SIMD registers.
    #[inline(always)]
    #[must_use]
    pub fn load<B: MathBackend<Vec4 = V>>(
        params: &SensoryParamsHot,
        hot: &SensoryQuadHot,
        vca_params: UnifiedLogKneeVcaParams,
        peak_rms_mix: f32,
    ) -> Self {
        let st = SensoryStaticRegs::<V>::from_params::<B>(params, vca_params, peak_rms_mix);
        Self::from_static_and_hot(&st, hot)
    }

    #[inline(always)]
    #[must_use]
    pub(crate) fn load_from_cold(
        cold: &SensoryQuadCold,
        hot: &SensoryQuadHot,
        vca_bias_slot30: f32,
    ) -> Self {
        let svf_k = V::load(&cold.svf_k);
        let bias = clamp_finite_f32(
            vca_bias_slot30,
            -SENSE_VCA_BIAS_LIMIT,
            SENSE_VCA_BIAS_LIMIT,
            0.0,
        );
        let mut vca_params = cold.vca_params.clamped();
        vca_params.b_makeup = clamp_finite_f32(
            vca_params.b_makeup + bias,
            LOG_VCA_MIN_OCT,
            LOG_VCA_MAX_OCT,
            0.0,
        );
        Self {
            in_l: V::load(&cold.in_l),
            in_r: V::load(&cold.in_r),
            svf: TptSvfCoeffs4 {
                a1: V::load(&cold.svf_a1),
                a2: V::load(&cold.svf_a2),
                a3: V::load(&cold.svf_a3),
                k: svf_k,
                two_k: svf_k.add(svf_k),
            },
            tone_lp: V::load(&cold.tone_lp),
            tone_bp: V::load(&cold.tone_bp),
            tone_hp: V::load(&cold.tone_hp),
            lru_alpha_rel: V::load(&cold.lru_alpha_rel),
            lru_alpha_atk: V::load(&cold.lru_alpha_atk),
            lru_kappa: V::load(&cold.lru_kappa),
            vca_w: V::load(&cold.vca_w),
            s1: V::load(&hot.svf_s1),
            s2: V::load(&hot.svf_s2),
            lru_v: V::load(&hot.lru_v),
            cic_acc: V::load(&hot.cic_acc),
            vca_params,
            peak_rms_mix: clamp_finite_f32(cold.peak_rms_mix, 0.0, 1.0, 0.0),
        }
    }

    /// Steps the `4`-lane `TPT-SVF -> Peak/RMS ParaLRU -> CIC-16` sensing bank in registers,
    /// returning the non-negative scalar envelope projection `e_proj = clamp(dot(e_det, vca_w), 0, MAX)`
    /// for 4-frame `block_vca_gain` evaluation (`0 FDIV`, `0 FSQRT`).
    #[inline(always)]
    pub fn step_sensing_lane_only(&mut self, x_l: f32, x_r: f32) -> f32 {
        let u_sense = V::splat(x_l).mul(self.in_l).fma(V::splat(x_r), self.in_r);
        let out = step_tpt_svf_vec4(u_sense, &mut self.s1, &mut self.s2, &self.svf);
        let s_sense = out
            .lp
            .mul(self.tone_lp)
            .fma(out.bp, self.tone_bp)
            .fma(out.hp, self.tone_hp);

        let rect_abs = s_sense.abs();
        let rect = if self.peak_rms_mix <= 0.0 {
            rect_abs
        } else {
            let sq = s_sense.mul(s_sense);
            rect_abs.add(V::splat(self.peak_rms_mix).mul(sq.sub(rect_abs)))
        };
        let e_raw = step_paralru_vec4(
            rect,
            &mut self.lru_v,
            self.lru_alpha_rel,
            self.lru_alpha_atk,
            self.lru_kappa,
        );
        let e_det = if self.peak_rms_mix <= 0.0 {
            e_raw
        } else {
            let safe = e_raw.max(V::splat(SENSE_VCA_EPS_SQ));
            let rms = e_raw.mul(safe.rsqrt_pos_nr3());
            let rms_clean = V::select_le(e_raw, V::zero(), V::zero(), rms);
            e_raw.add(V::splat(self.peak_rms_mix).mul(rms_clean.sub(e_raw)))
        };
        self.cic_acc = self.cic_acc.add(e_det);

        let vca_dot = e_det.dot(self.vca_w);
        clamp_finite_f32(vca_dot, 0.0, LOG_VCA_MAX_ENV, 0.0)
    }

    /// Evaluates the `4`-frame Log-Knee VCA gain vector `block_vca_gain[0..4]` once per
    /// microchunk from four accumulated `e_proj[0..4]` projections (`0 FDIV`, `0 FSQRT`).
    #[inline(always)]
    #[must_use]
    pub fn eval_block_vca_gain4(&self, e_proj: [f32; 4]) -> [f32; 4] {
        eval_unified_log_knee_vca_vec4(V::load(&e_proj), &self.vca_params).to_array()
    }

    /// Returns the current 4-lane instantaneous envelopes `e[0..4]`.
    #[inline(always)]
    #[must_use]
    pub fn envelopes_array(&self) -> [f32; 4] {
        self.lru_v.to_array()
    }

    /// Stores updated `TPT-SVF`, `ParaLRU`, and CIC-16 states back to [`SensoryQuadHot`].
    #[inline(always)]
    pub fn store(&self, hot: &mut SensoryQuadHot) {
        self.s1.store(&mut hot.svf_s1);
        self.s2.store(&mut hot.svf_s2);
        self.lru_v.store(&mut hot.lru_v);
        self.cic_acc.store(&mut hot.cic_acc);
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16};

    use super::*;
    use crate::graph::v5_compat::CrossbarWire;
    use crate::math::{
        DefaultMathBackend, ScalarBackend, cold_atan_pos_f64, const_abs_f32, const_sin_cos_f64,
        const_tan_f64, f32_to_fp16, sqrt_f64,
    };

    /// verify[dsp.router.lr4-crossover]
    #[test]
    fn test_sensory_quad_layout_and_zero_init_passthrough_0ulp() {
        assert_eq!(size_of::<SensoryQuadHot>(), 64);
        assert_eq!(align_of::<SensoryQuadHot>(), 16);
        assert_eq!(size_of::<SensoryParamsHot>(), 128);
        assert_eq!(align_of::<SensoryParamsHot>(), 16);

        let mut hot_default = SensoryQuadHot::zero();
        let mut hot_wire = SensoryQuadHot::default();
        let cold_default = SensoryQuadCold::default();
        let cold_wire = SensoryQuadCold::from_crossbar_wire(&CrossbarWire::new_zeroed(), 1.0);

        for (x_l, x_r) in [(0.0_f32, -0.0_f32), (0.625, -0.375), (-3.5, 1.25)] {
            let (yl_d, yr_d) =
                cold_default.step_frame::<ScalarBackend>(&mut hot_default, x_l, x_r, 0.0);
            let (yl_w, yr_w) =
                cold_wire.step_frame::<DefaultMathBackend>(&mut hot_wire, x_l, x_r, 0.0);
            assert_eq!(yl_d.to_bits(), x_l.to_bits());
            assert_eq!(yr_d.to_bits(), x_r.to_bits());
            assert_eq!(yl_w.to_bits(), x_l.to_bits());
            assert_eq!(yr_w.to_bits(), x_r.to_bits());
            assert_eq!(hot_default.envelopes().map(f32::to_bits), [0; 4]);
            assert_eq!(hot_wire.envelopes().map(f32::to_bits), [0; 4]);
        }

        // Non-finite slot 30 bias falls back cleanly to 0.0 (g_in == 1.0 exact 0-ULP).
        let (yl_nan, yr_nan) =
            cold_wire.step_frame::<DefaultMathBackend>(&mut hot_wire, -0.0_f32, 0.25, f32::NAN);
        assert_eq!(yl_nan.to_bits(), (-0.0_f32).to_bits());
        assert_eq!(yr_nan.to_bits(), 0.25_f32.to_bits());
    }

    /// verify[dsp.op-t.ducking.vca]
    /// verify[dsp.router.ballistic-envelope-bank]
    /// verify[dsp.router.modulation-bus]
    /// verify[dsp.zoh.router-detector]
    #[test]
    fn test_sensory_quad_excitation_vca_clamp_zoh_and_reset() {
        let mut cb = CrossbarWire::new_zeroed();
        cb.sense_svf_g = [0.05, 0.25, 1.0, 4.0].map(F32::new);
        cb.sense_svf_k_fp16 = [0.5, 0.707, 1.0, 2.0].map(|v| U16::new(f32_to_fp16(v)));
        cb.sense_in_l_fp16 = [1.0, 0.5, 0.5, 0.0].map(|v| U16::new(f32_to_fp16(v)));
        cb.sense_in_r_fp16 = [0.0, 0.5, -0.5, 1.0].map(|v| U16::new(f32_to_fp16(v)));
        cb.sense_tone_lp_fp16 = [1.0, 0.0, 0.0, 0.5].map(|v| U16::new(f32_to_fp16(v)));
        cb.sense_tone_bp_fp16 = [0.0, 1.0, 0.0, 0.5].map(|v| U16::new(f32_to_fp16(v)));
        cb.sense_tone_hp_fp16 = [0.0, 0.0, 1.0, -0.5].map(|v| U16::new(f32_to_fp16(v)));
        cb.sense_lru_alpha_rel = [0.99, 0.96, 0.90, 0.81].map(F32::new);
        cb.sense_lru_alpha_atk = [0.25, 0.50, 0.0, 0.75].map(F32::new);
        cb.sense_lru_kappa_fp16 = [0.25, 0.5, 0.0, 0.125].map(|v| U16::new(f32_to_fp16(v)));

        // ZOH 96 kHz (rho = 0.5) and 192 kHz (rho = 0.25) checks.
        let cold_96 = SensoryQuadCold::from_crossbar_wire(&cb, 0.5);
        let cold_192 = SensoryQuadCold::from_crossbar_wire(&cb, 0.25);
        for (idx, &g48) in [0.05_f32, 0.25, 1.0, 4.0].iter().enumerate() {
            let atan_g = cold_atan_pos_f64(f64::from(g48));
            let exp_96 = const_tan_f64(atan_g * 0.5) as f32;
            let exp_192 = const_tan_f64(atan_g * 0.25) as f32;
            assert!(const_abs_f32(cold_96.svf_g[idx] - exp_96) < 1.0e-5);
            assert!(const_abs_f32(cold_192.svf_g[idx] - exp_192) < 1.0e-5);
        }
        assert!(const_abs_f32(cold_96.lru_alpha_rel[0] - (sqrt_f64(0.99) as f32)) < 1.0e-6);
        assert!(const_abs_f32(cold_96.lru_alpha_atk[0] - (sqrt_f64(0.25) as f32)) < 1.0e-6);
        assert_eq!(cold_96.lru_alpha_atk[2].to_bits(), 0);
        assert!(
            const_abs_f32(cold_192.lru_alpha_rel[3] - (sqrt_f64(sqrt_f64(0.81)) as f32)) < 1.0e-6
        );

        // Positive envelope emission under tone excitation and resting zero after reset().
        let cold_48 = SensoryQuadCold::from_crossbar_wire(&cb, 1.0);
        let mut hot = SensoryQuadHot::zero();
        for n in 0..128 {
            let phase = (n as f64) * 0.21;
            let xl = const_sin_cos_f64(phase).0 as f32;
            let xr = const_sin_cos_f64(phase * 1.5).1 as f32;
            let (yl, yr) = cold_48.step_frame::<DefaultMathBackend>(&mut hot, xl, xr, 0.0);
            assert_eq!(yl.to_bits(), xl.to_bits());
            assert_eq!(yr.to_bits(), xr.to_bits());
        }
        let env = hot.envelopes();
        assert!(env.iter().all(|&e| e.is_finite() && e > 0.0));

        hot.reset();
        assert_eq!(hot.svf_s1.map(f32::to_bits), [0; 4]);
        assert_eq!(hot.svf_s2.map(f32::to_bits), [0; 4]);
        assert_eq!(hot.lru_v.map(f32::to_bits), [0; 4]);
        let (zr_l, zr_r) = cold_48.step_frame::<ScalarBackend>(&mut hot, 0.0, 0.0, 0.0);
        assert_eq!((zr_l.to_bits(), zr_r.to_bits()), (0, 0));
        assert_eq!(hot.envelopes().map(f32::to_bits), [0; 4]);

        // Log-Knee VCA compression ducking (`g_in < 1.0`) and makeup expansion (`g_in > 1.0`).
        let mut cb_duck = cb;
        cb_duck.sense_vca_w_fp16 = [U16::new(f32_to_fp16(4.0)); 4];
        cb_duck.sense_vca_theta_lin = F32::new(0.0);
        cb_duck.sense_vca_c_knee = F32::new(1.0e-3);
        cb_duck.sense_vca_s_slope_fp16 = U16::new(f32_to_fp16(2.0));
        cb_duck.sense_vca_l_scale_fp16 = U16::new(f32_to_fp16(-2.0));
        cb_duck.sense_vca_b_makeup_fp16 = U16::new(f32_to_fp16(0.0));
        cb_duck.sense_peak_rms_mix_fp16 = U16::new(f32_to_fp16(0.5));
        let cold_duck = SensoryQuadCold::from_crossbar_wire(&cb_duck, 1.0);
        let mut hot_duck = SensoryQuadHot::zero();
        let mut min_ratio = f32::INFINITY;
        for n in 0..32 {
            let x = if n < 8 { 1.0 } else { 0.5 };
            let (yl, yr) = cold_duck.step_frame::<DefaultMathBackend>(&mut hot_duck, x, -x, -0.5);
            assert_eq!(yr, -yl);
            min_ratio = min_ratio.min(yl / x);
        }
        assert!(min_ratio < 0.25 && min_ratio > 0.0, "min_ratio={min_ratio}");

        let mut cb_exp = cb;
        cb_exp.sense_vca_w_fp16 = [U16::new(f32_to_fp16(1.0)); 4];
        cb_exp.sense_vca_c_knee = F32::new(1.0);
        cb_exp.sense_vca_b_makeup_fp16 = U16::new(f32_to_fp16(0.0));
        let cold_exp = SensoryQuadCold::from_crossbar_wire(&cb_exp, 1.0);
        let mut hot_exp = SensoryQuadHot::zero();
        let mut max_ratio = 0.0_f32;
        for _ in 0..16 {
            let (yl, yr) = cold_exp.step_frame::<DefaultMathBackend>(&mut hot_exp, 0.25, -0.5, 1.0);
            assert_eq!(yr, -2.0 * yl);
            max_ratio = max_ratio.max(yl / 0.25);
        }
        assert!((max_ratio - 2.0).abs() < 1.0e-5, "max_ratio={max_ratio}");

        // CIC-16 accumulation and `update_svf_mod_g_oct`.
        let mut params_hot = SensoryParamsHot::from_cold(&cold_duck);
        params_hot.update_svf_mod_g_oct(&cold_duck, [1.0, -1.0, 0.0, 2.0]);
        assert!((params_hot.svf_g_eff[0] - cold_duck.svf_g[0] * 2.0).abs() < 1.0e-5);
        let q3 = hot_exp.flush_and_take_cic_q3(0.0625);
        assert!(q3.iter().all(|&v| v.is_finite() && v > 0.0));
        assert_eq!(hot_exp.cic_acc.map(f32::to_bits), [0; 4]);
        assert_eq!(hot_duck.cic_acc[1].to_bits(), 0);

        // Non-finite crossbar fallback verification.
        let mut cb_nan = CrossbarWire::new_zeroed();
        cb_nan.sense_svf_g = [F32::new(f32::NAN); 4];
        cb_nan.sense_svf_k_fp16 = [U16::new(0x7E00); 4];
        cb_nan.sense_vca_w_fp16 = [U16::new(0x7C00); 4];
        let cold_nan = SensoryQuadCold::from_crossbar_wire(&cb_nan, f64::NAN);
        assert_eq!(cold_nan.svf_g, [SENSE_SVF_G_FALLBACK; 4]);
        assert_eq!(cold_nan.svf_k, [SENSE_SVF_K_FALLBACK; 4]);
        assert_eq!(cold_nan.vca_w, [0.0; 4]);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn prop_sensory_quad_non_negative_envelopes_and_bounded_stereo_vca(
            in_l in -8.0_f32..=8.0_f32,
            in_r in -8.0_f32..=8.0_f32,
            vca_w in -600.0_f32..=600.0_f32,
            bias30 in -2.0_f32..=2.0_f32,
            x_l in -2.0_f32..=2.0_f32,
            x_r in -2.0_f32..=2.0_f32,
        ) {
            let mut cb = CrossbarWire::new_zeroed();
            cb.sense_svf_g = [0.02, 0.15, 0.8, 3.0].map(F32::new);
            cb.sense_svf_k_fp16 = [U16::new(f32_to_fp16(0.707)); 4];
            cb.sense_in_l_fp16 = [U16::new(f32_to_fp16(in_l)); 4];
            cb.sense_in_r_fp16 = [U16::new(f32_to_fp16(in_r)); 4];
            cb.sense_tone_lp_fp16 = [U16::new(f32_to_fp16(1.0)); 4];
            cb.sense_tone_bp_fp16 = [U16::new(f32_to_fp16(0.5)); 4];
            cb.sense_tone_hp_fp16 = [U16::new(f32_to_fp16(-0.5)); 4];
            cb.sense_lru_alpha_rel = [F32::new(0.98); 4];
            cb.sense_lru_alpha_atk = [F32::new(0.25); 4];
            cb.sense_lru_kappa_fp16 = [U16::new(f32_to_fp16(0.3)); 4];
            cb.sense_vca_w_fp16 = [U16::new(f32_to_fp16(vca_w)); 4];

            let cold = SensoryQuadCold::from_crossbar_wire(&cb, 1.0);
            let mut hot_s = SensoryQuadHot::zero();
            let mut hot_d = SensoryQuadHot::zero();
            for _ in 0..8 {
                let (sl, sr) = cold.step_frame::<ScalarBackend>(&mut hot_s, x_l, x_r, bias30);
                let (dl, dr) =
                    cold.step_frame::<DefaultMathBackend>(&mut hot_d, x_l, x_r, bias30);
                prop_assert!(sl.is_finite() && sr.is_finite());
                prop_assert!(dl.is_finite() && dr.is_finite());
                prop_assert!(const_abs_f32(sl) <= 16.0 * const_abs_f32(x_l) + 1.0e-5);
                prop_assert!(const_abs_f32(sr) <= 16.0 * const_abs_f32(x_r) + 1.0e-5);
                for (&es, &ed) in hot_s.envelopes().iter().zip(hot_d.envelopes().iter()) {
                    prop_assert!(es.is_finite() && es >= 0.0);
                    prop_assert!(ed.is_finite() && ed >= 0.0);
                    prop_assert!(const_abs_f32(es - ed) < 1.0e-4);
                }
            }
        }
    }

    #[test]
    fn test_sensory_chunk_regs_zero_ulp_parity_vs_cold_step_frame() {
        let mut cb = CrossbarWire::new_zeroed();
        cb.sense_svf_g = [0.05, 0.25, 1.0, 4.0].map(F32::new);
        cb.sense_svf_k_fp16 = [0.5, 0.707, 1.0, 2.0].map(|v| U16::new(f32_to_fp16(v)));
        cb.sense_in_l_fp16 = [1.0, 0.5, 0.5, 0.0].map(|v| U16::new(f32_to_fp16(v)));
        cb.sense_in_r_fp16 = [0.0, 0.5, -0.5, 1.0].map(|v| U16::new(f32_to_fp16(v)));
        cb.sense_tone_lp_fp16 = [1.0, 0.0, 0.0, 0.5].map(|v| U16::new(f32_to_fp16(v)));
        cb.sense_tone_bp_fp16 = [0.0, 1.0, 0.0, 0.5].map(|v| U16::new(f32_to_fp16(v)));
        cb.sense_tone_hp_fp16 = [0.0, 0.0, 1.0, -0.5].map(|v| U16::new(f32_to_fp16(v)));
        cb.sense_lru_alpha_rel = [0.99, 0.96, 0.90, 0.81].map(F32::new);
        cb.sense_lru_alpha_atk = [0.25, 0.50, 0.0, 0.75].map(F32::new);
        cb.sense_lru_kappa_fp16 = [0.25, 0.5, 0.0, 0.125].map(|v| U16::new(f32_to_fp16(v)));
        cb.sense_vca_w_fp16 = [0.75, 0.5, 0.25, 1.0].map(|v| U16::new(f32_to_fp16(v)));
        cb.sense_vca_c_knee = F32::new(0.01);
        cb.sense_vca_s_slope_fp16 = U16::new(f32_to_fp16(1.25));
        cb.sense_vca_l_scale_fp16 = U16::new(f32_to_fp16(-1.5));
        cb.sense_vca_b_makeup_fp16 = U16::new(f32_to_fp16(0.25));
        cb.sense_peak_rms_mix_fp16 = U16::new(f32_to_fp16(0.5));

        let cold = SensoryQuadCold::from_crossbar_wire(&cb, 1.0);
        let params_hot = SensoryParamsHot::from_cold(&cold);
        let inputs = [[0.4_f32, -0.3], [-0.8, 0.6], [0.15, 0.9], [-0.25, -0.7]];
        let bias30 = 0.125_f32;
        let mut vca_eff = cold.vca_params;
        vca_eff.b_makeup += bias30;

        let mut hot_ref = SensoryQuadHot::zero();
        let mut hot_regs = SensoryQuadHot::zero();
        let mut regs = SensoryChunkRegs::<<DefaultMathBackend as MathBackend>::Vec4>::load::<
            DefaultMathBackend,
        >(&params_hot, &hot_regs, vca_eff, cold.peak_rms_mix);

        let mut e_proj = [0.0_f32; 4];
        let mut seq_out = [[0.0_f32; 2]; 4];
        for (idx, &[xl, xr]) in inputs.iter().enumerate() {
            let (sl, sr) = cold.step_frame::<DefaultMathBackend>(&mut hot_ref, xl, xr, bias30);
            seq_out[idx] = [sl, sr];
            e_proj[idx] = regs.step_sensing_lane_only(xl, xr);
            assert_eq!(
                hot_ref.envelopes().map(f32::to_bits),
                regs.envelopes_array().map(f32::to_bits)
            );
        }
        let g4 = regs.eval_block_vca_gain4(e_proj);
        for (idx, &[xl, xr]) in inputs.iter().enumerate() {
            let g = g4[idx];
            let chunk_out = if g == 1.0 { (xl, xr) } else { (g * xl, g * xr) };
            assert_eq!(seq_out[idx][0].to_bits(), chunk_out.0.to_bits());
            assert_eq!(seq_out[idx][1].to_bits(), chunk_out.1.to_bits());
        }
        regs.store(&mut hot_regs);
        assert_eq!(
            hot_ref.svf_s1.map(f32::to_bits),
            hot_regs.svf_s1.map(f32::to_bits)
        );
        assert_eq!(
            hot_ref.svf_s2.map(f32::to_bits),
            hot_regs.svf_s2.map(f32::to_bits)
        );
        assert_eq!(
            hot_ref.lru_v.map(f32::to_bits),
            hot_regs.lru_v.map(f32::to_bits)
        );
        assert_eq!(
            hot_ref.cic_acc.map(f32::to_bits),
            hot_regs.cic_acc.map(f32::to_bits)
        );
    }

    #[test]
    fn test_flush_cic_q3_clamps_to_unit_interval_while_e_proj_keeps_log_vca_headroom() {
        let mut hot = SensoryQuadHot::zero();
        hot.cic_acc = [24.0, 1.0e9, -100.0, f32::NAN];
        let q3_extreme = hot.flush_and_take_cic_q3(0.0625);
        assert_eq!(q3_extreme, [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(hot.cic_acc.map(f32::to_bits), [0; 4]);

        hot.cic_acc = [16.0, -0.0, 8.0, 100.0];
        let q3_signed = hot.flush_and_take_cic_q3(0.0625);
        assert_eq!(q3_signed[0], 1.0);
        assert_eq!(q3_signed[1].to_bits(), 0);
        assert_eq!(q3_signed[2], 0.5);
        assert_eq!(q3_signed[3], 1.0);

        let mut cb = CrossbarWire::new_zeroed();
        cb.sense_svf_g = [0.5; 4].map(F32::new);
        cb.sense_svf_k_fp16 = [0.707; 4].map(|v| U16::new(f32_to_fp16(v)));
        cb.sense_in_l_fp16 = [1.0; 4].map(|v| U16::new(f32_to_fp16(v)));
        cb.sense_tone_lp_fp16 = [1.0; 4].map(|v| U16::new(f32_to_fp16(v)));
        cb.sense_lru_alpha_atk = [0.5; 4].map(F32::new);
        cb.sense_lru_alpha_rel = [0.9; 4].map(F32::new);
        cb.sense_vca_w_fp16 = [4.0; 4].map(|v| U16::new(f32_to_fp16(v)));
        let cold = SensoryQuadCold::from_crossbar_wire(&cb, 1.0);
        let params_hot = SensoryParamsHot::from_cold(&cold);
        let regs = SensoryChunkRegs::<<DefaultMathBackend as MathBackend>::Vec4>::load::<
            DefaultMathBackend,
        >(&params_hot, &hot, cold.vca_params, cold.peak_rms_mix);
        let mut regs_high = regs;
        let mut e_high = 0.0_f32;
        for _ in 0..8 {
            e_high = regs_high.step_sensing_lane_only(16.0, 16.0);
        }
        assert!(e_high > CONTROL_BUS_ENV_MAX && e_high <= LOG_VCA_MAX_ENV);
        let mut regs_neg = regs;
        assert!(regs_neg.step_sensing_lane_only(-1.0e9, 1.0e9) <= LOG_VCA_MAX_ENV);
    }
}
