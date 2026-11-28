//! Compact L1D-aligned `CoreQuad`, `FrontSvfHot`, inter-block tile, readout, and crossbar
//! data structures (`#![no_std]`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use core::mem::{align_of, size_of};

use dnam_kernels::{
    CoreQuadV4ParamsStereo4, FrontSvfPreBankHoisted, MAX_OUT_GAIN, MAX_SVF_K_NL,
    SonaParaLruDuhemCoeffs4, SonaToneFolded3, SonaToneFoldedBlock0, StereoVec8, TptSvfCoeffs4,
    rect_sign_from_mask,
};

use crate::graph::GraphBackend;
use crate::math::{MathBackend, SimdVec4, f32_to_fp16};

/// Compact `48 B` (`16 B`-aligned) hot representation of one `4`-lane
/// `Block-0 Matched Front SVF Pre-Bank` (`FrontSvfWire`, `ref[dsp.op-n.core.matryoshka-blocks]`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrontSvfHot {
    /// Effective `TPT-SVF` tangent gain `g` at `f_{s,core}` across 4 lanes (`[1e-5, 64.0]`).
    pub svf_g: [f32; 4],
    /// Fixed linear `TPT-SVF` damping `k` (`[0.0, 8.0]`, `fp16`, unmodulated).
    pub svf_k_fp16: [u16; 4],
    /// Folded 3-tap tone lowpass weight `c_lp` (`[-16.0, 16.0]`, `fp16`).
    pub c_lp_fp16: [u16; 4],
    /// Folded 3-tap tone bandpass weight `c_bp` (`[-16.0, 16.0]`, `fp16`).
    pub c_bp_fp16: [u16; 4],
    /// Folded 3-tap tone direct weight `c_u` (`[-16.0, 16.0]`, `fp16`).
    pub c_u_fp16: [u16; 4],
}

const _: () = assert!(size_of::<FrontSvfHot>() == 48 && align_of::<FrontSvfHot>() == 16);

impl Default for FrontSvfHot {
    fn default() -> Self {
        Self {
            svf_g: [0.25; 4],
            svf_k_fp16: [f32_to_fp16(core::f32::consts::FRAC_1_SQRT_2); 4],
            c_lp_fp16: [0; 4],
            c_bp_fp16: [0; 4],
            c_u_fp16: [f32_to_fp16(1.0); 4],
        }
    }
}

impl FrontSvfHot {
    /// Materializes [`FrontSvfPreBankHoisted`] in SIMD registers with `1:1` Block-0 `g_scale` lockstep.
    #[inline(always)]
    #[must_use]
    pub fn to_hoisted_stereo8<B: MathBackend>(
        &self,
        g_scale: B::Vec4,
    ) -> FrontSvfPreBankHoisted<B::Stereo8> {
        let g = B::Vec4::load(&self.svf_g)
            .mul(g_scale)
            .clamp(B::Vec4::splat(1.0e-5), B::Vec4::splat(64.0));
        let k = B::fp16x4_to_vec4(&self.svf_k_fp16).clamp(B::Vec4::zero(), B::Vec4::splat(8.0));
        let tone = SonaToneFolded3 {
            c_lp: B::fp16x4_to_vec4(&self.c_lp_fp16),
            c_bp: B::fp16x4_to_vec4(&self.c_bp_fp16),
            c_u: B::fp16x4_to_vec4(&self.c_u_fp16),
        };
        FrontSvfPreBankHoisted::from_gk_and_tone(g, k, tone)
    }
}

/// Compact `176 B` (`16 B`-aligned) hot representation of one `4`-lane stereo `CoreQuad` (`CoreQuadWire[0..176]`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoreQuadHot {
    /// Effective `TPT-SVF` tangent gain `g` at `f_{s,core}` across 4 lanes.
    pub svf_g: [f32; 4],
    /// ZOH-rescaled `ParaLRU` release poles `alpha_rel`.
    pub lru_alpha_rel: [f32; 4],
    /// ZOH-rescaled `ParaLRU` attack poles `alpha_atk`.
    pub lru_alpha_atk: [f32; 4],
    /// Base `TPT-SVF` damping `k` (`fp16`).
    pub svf_k_fp16: [u16; 4],
    /// Clamped `ParaLRU` detector gain `kappa` (`fp16`).
    pub lru_kappa_fp16: [u16; 4],
    /// Pre-activation `AlgADAA1` linear drive (`fp16`).
    pub adaa_drive_fp16: [u16; 4],
    /// `ParaLRU` asymmetric bias drive (`fp16`).
    pub lru_bias_drive_fp16: [u16; 4],
    /// Folded 3-tap tone lowpass weight `c_lp` (`fp16`).
    pub c_lp_fp16: [u16; 4],
    /// Folded 3-tap tone bandpass weight `c_bp` (`fp16`).
    pub c_bp_fp16: [u16; 4],
    /// Block 0 damped-bandpass weight `c_kbp` (`fp16`; `0x0000` on Blocks 1..3).
    pub c_kbp_fp16: [u16; 4],
    /// Folded 3-tap tone direct weight `c_u` (`fp16`).
    pub c_u_fp16: [u16; 4],
    /// `g_pre(v^2)` zero-amplitude gain `g0` (`fp16`).
    pub g0_fp16: [u16; 4],
    /// `g_pre(v^2)` high-amplitude asymptote `g_inf` (`fp16`).
    pub g_inf_fp16: [u16; 4],
    /// Strictly unsigned `C^2` wavefolder blend ratio (`[0.0, 1.0]`, `fp16`).
    pub wavefolder_mix_fp16: [u16; 4],
    /// Block 0 PHS nonlinear SVF damping (`[0.0, 16.0]`, `fp16`; `0x0000` on Blocks 1..3).
    pub svf_k_nl_fp16: [u16; 4],
    /// Pre-emphasis saturation scale `d_pre` (`fp16`).
    pub d_pre_fp16: [u16; 4],
    /// Polarized linear bypass mix `lin_mix` (`[0.0, 1.0]`, `fp16`, controls Master `Box2` bypass).
    pub lin_mix_fp16: [u16; 4],
    /// Post-ADAA rank-1 stage energy square weight `se_w_sq` (`fp16`).
    pub se_w_sq_fp16: [u16; 4],
    /// Post-ADAA rank-1 stage energy bus gain `se_d_bus` (`fp16`).
    pub se_d_bus_fp16: [u16; 4],
}

impl Default for CoreQuadHot {
    fn default() -> Self {
        Self {
            svf_g: [0.05; 4],
            lru_alpha_rel: [0.0; 4],
            lru_alpha_atk: [0.0; 4],
            svf_k_fp16: [f32_to_fp16(core::f32::consts::FRAC_1_SQRT_2); 4],
            lru_kappa_fp16: [0; 4],
            adaa_drive_fp16: [0; 4],
            lru_bias_drive_fp16: [0; 4],
            c_lp_fp16: [0; 4],
            c_bp_fp16: [0; 4],
            c_kbp_fp16: [0; 4],
            c_u_fp16: [f32_to_fp16(1.0); 4],
            g0_fp16: [f32_to_fp16(1.0); 4],
            g_inf_fp16: [f32_to_fp16(1.0); 4],
            wavefolder_mix_fp16: [0; 4],
            svf_k_nl_fp16: [0; 4],
            d_pre_fp16: [0; 4],
            lin_mix_fp16: [0; 4],
            se_w_sq_fp16: [0; 4],
            se_d_bus_fp16: [0; 4],
        }
    }
}

/// Compact `64 B` (`8 B`-aligned) cold extension per `CoreQuad` matching `CoreQuadWire[176..240]`.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreQuadExtCold {
    /// Post-core output gain `out_gain` (`[-4.0, 4.0]`, `fp16`).
    pub out_gain_fp16: [u16; 4],
    /// Direct Mid input coupling weights (`0.5 * (L + R)`) per lane (`[-16.0, 16.0]`, `fp16`).
    pub in_mid_weight_fp16: [u16; 4],
    /// Direct Side input coupling weights (`0.5 * (L - R)`) per lane (`[-16.0, 16.0]`, `fp16`).
    pub in_side_weight_fp16: [u16; 4],
    /// `ParaLRU` inter-channel stereo link (`[0.0, 1.0]`, `fp16`).
    pub lru_stereo_link_fp16: [u16; 4],
    /// Selective-Duhem magnetic hysteresis derivative gate gain (`[0.0, 64.0]`, `fp16`).
    pub lru_duhem_gamma_fp16: [u16; 4],
    /// Selective-Duhem signed vs rectified flux blend (`[0.0, 1.0]`, `fp16`).
    pub lru_signed_mix_fp16: [u16; 4],
    /// Bounded cross-lane `GLU` bilinear coupling (`[-4.0, 4.0]`, `fp16`).
    pub glu_mix_fp16: [u16; 4],
    /// Explicit alignment padding keeping `CoreQuadExtCold` exactly `64 B`.
    pub _reserved_pad: [u16; 4],
}

impl Default for CoreQuadExtCold {
    fn default() -> Self {
        Self {
            out_gain_fp16: [f32_to_fp16(1.0); 4],
            in_mid_weight_fp16: [0; 4],
            in_side_weight_fp16: [0; 4],
            lru_stereo_link_fp16: [0; 4],
            lru_duhem_gamma_fp16: [0; 4],
            lru_signed_mix_fp16: [0; 4],
            glu_mix_fp16: [0; 4],
            _reserved_pad: [0; 4],
        }
    }
}

impl CoreQuadExtCold {
    /// Materializes `in_mid_weight` `[f32; 4]` directly into a SIMD register.
    #[inline(always)]
    #[must_use]
    pub fn in_mid_weight_vec4<B: MathBackend>(&self) -> B::Vec4 {
        B::fp16x4_to_vec4(&self.in_mid_weight_fp16)
    }

    /// Materializes `in_side_weight` `[f32; 4]` directly into a SIMD register.
    #[inline(always)]
    #[must_use]
    pub fn in_side_weight_vec4<B: MathBackend>(&self) -> B::Vec4 {
        B::fp16x4_to_vec4(&self.in_side_weight_fp16)
    }
}

/// Per-quad `3 kHz` `ControlBus` modulation vectors and rectifier sign mask consumed by
/// [`CoreQuadHot::to_kernel_params_modulated`].
#[derive(Clone, Copy, Debug)]
pub struct CoreQuadModulation<V> {
    /// Per-lane `SVF` cutoff multiplier.
    pub g_scale: V,
    /// Per-lane `SVF` damping offset.
    pub k_delta: V,
    /// Quad-level `AlgADAA1` drive multiplier.
    pub adaa_scale: f32,
    /// Quad-level signed `ParaLRU` saturation bias offset.
    pub bias_delta: f32,
    /// Per-lane wavefolder mix offset.
    pub wf_delta: V,
    /// Low 4 bits encoding per-lane rectifier sign (`bit l = 1` selects `-1.0`, else `+1.0`).
    pub rect_mask4: u8,
}

impl CoreQuadHot {
    /// Materializes `lin_mix` `[f32; 4]` directly into a SIMD register (`Box2` bypass check).
    #[inline(always)]
    #[must_use]
    pub fn lin_mix_vec4<B: MathBackend>(&self) -> B::Vec4 {
        B::fp16x4_to_vec4(&self.lin_mix_fp16).clamp(B::Vec4::zero(), B::Vec4::splat(1.0))
    }

    /// Materializes [`CoreQuadV4ParamsStereo4`] in SIMD registers with per-lane `3 kHz` targets
    /// combined with cold Selective-Duhem, stereo-link, `out_gain`, and `GLU` extension parameters.
    #[inline(always)]
    #[must_use]
    pub fn to_kernel_params_modulated<B: MathBackend>(
        &self,
        ext: &CoreQuadExtCold,
        modulation: CoreQuadModulation<B::Vec4>,
    ) -> CoreQuadV4ParamsStereo4<B::Vec4> {
        self.to_kernel_params_modulated_for::<B, false>(ext, modulation)
    }

    /// Materializes [`CoreQuadV4ParamsStereo4`], skipping linear `TptSvfCoeffs4::from_gk` when
    /// `BLOCK0_PHS == true` (`CoreQuadV4ChunkHoistedStereo8::from_params_phs` computes it directly).
    #[inline(always)]
    #[must_use]
    pub fn to_kernel_params_modulated_for<B: MathBackend, const BLOCK0_PHS: bool>(
        &self,
        ext: &CoreQuadExtCold,
        modulation: CoreQuadModulation<B::Vec4>,
    ) -> CoreQuadV4ParamsStereo4<B::Vec4> {
        let g = B::Vec4::load(&self.svf_g)
            .mul(modulation.g_scale)
            .clamp(B::Vec4::splat(1.0e-5), B::Vec4::splat(64.0));
        let k = B::fp16x4_to_vec4(&self.svf_k_fp16)
            .add(modulation.k_delta)
            .clamp(B::Vec4::zero(), B::Vec4::splat(8.0));
        let svf = if BLOCK0_PHS {
            let z = B::Vec4::zero();
            TptSvfCoeffs4 {
                a1: z,
                a2: z,
                a3: z,
                k,
                two_k: z,
            }
        } else {
            TptSvfCoeffs4::from_gk(g, k)
        };
        let rect_sign = rect_sign_from_mask::<B::Vec4>(u16::from(modulation.rect_mask4));
        CoreQuadV4ParamsStereo4 {
            svf,
            tone: SonaToneFoldedBlock0 {
                c_lp: B::fp16x4_to_vec4(&self.c_lp_fp16),
                c_bp: B::fp16x4_to_vec4(&self.c_bp_fp16),
                c_kbp: B::fp16x4_to_vec4(&self.c_kbp_fp16),
                c_u: B::fp16x4_to_vec4(&self.c_u_fp16),
            },
            lru: SonaParaLruDuhemCoeffs4::from_clamped(
                B::Vec4::load(&self.lru_alpha_rel),
                B::Vec4::load(&self.lru_alpha_atk),
                B::fp16x4_to_vec4(&self.lru_kappa_fp16),
                B::fp16x4_to_vec4(&ext.lru_duhem_gamma_fp16),
                B::fp16x4_to_vec4(&ext.lru_signed_mix_fp16),
                B::fp16x4_to_vec4(&ext.lru_stereo_link_fp16),
            ),
            two_svf_g: g.add(g),
            svf_k_nl: B::fp16x4_to_vec4(&self.svf_k_nl_fp16)
                .clamp(B::Vec4::zero(), B::Vec4::splat(MAX_SVF_K_NL)),
            rect_sign,
            g0: B::fp16x4_to_vec4(&self.g0_fp16).clamp(B::Vec4::zero(), B::Vec4::splat(2.5)),
            g_inf: B::fp16x4_to_vec4(&self.g_inf_fp16).clamp(B::Vec4::zero(), B::Vec4::splat(2.5)),
            d_pre: B::fp16x4_to_vec4(&self.d_pre_fp16).clamp(
                B::Vec4::zero(),
                B::Vec4::splat(dnam_kernels::FP16_FINITE_MAX_F32),
            ),
            se_w_sq: B::fp16x4_to_vec4(&self.se_w_sq_fp16).clamp(
                B::Vec4::zero(),
                B::Vec4::splat(dnam_kernels::FP16_FINITE_MAX_F32),
            ),
            se_d_bus: B::fp16x4_to_vec4(&self.se_d_bus_fp16).clamp(
                B::Vec4::zero(),
                B::Vec4::splat(dnam_kernels::FP16_FINITE_MAX_F32),
            ),
            adaa_drive: B::fp16x4_to_vec4(&self.adaa_drive_fp16)
                .mul(B::Vec4::splat(modulation.adaa_scale)),
            lru_bias_drive: B::fp16x4_to_vec4(&self.lru_bias_drive_fp16)
                .add(rect_sign.mul(B::Vec4::splat(modulation.bias_delta)))
                .clamp(B::Vec4::splat(-16.0), B::Vec4::splat(16.0)),
            lin_mix: B::fp16x4_to_vec4(&self.lin_mix_fp16)
                .clamp(B::Vec4::zero(), B::Vec4::splat(1.0)),
            wavefolder_mix: B::fp16x4_to_vec4(&self.wavefolder_mix_fp16)
                .add(modulation.wf_delta)
                .clamp(B::Vec4::zero(), B::Vec4::splat(1.0)),
            glu_mix: B::fp16x4_to_vec4(&ext.glu_mix_fp16)
                .clamp(B::Vec4::splat(-4.0), B::Vec4::splat(4.0)),
            out_gain: B::fp16x4_to_vec4(&ext.out_gain_fp16)
                .clamp(B::Vec4::splat(-MAX_OUT_GAIN), B::Vec4::splat(MAX_OUT_GAIN)),
        }
    }
}

/// Compact `96 B` (`16 B`-aligned) `4x4` column-major inter-block mixing tile (`all-fp16`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SonaInterBlockTileHot {
    /// Odd-channel coupling `w_odd_4x4[src_lane][dst_lane]` in `fp16`.
    pub w_odd_4x4_fp16: [[u16; 4]; 4],
    /// Even-channel coupling `w_even_4x4[src_lane][dst_lane]` in `fp16`.
    pub w_even_4x4_fp16: [[u16; 4]; 4],
    /// `ParaLRU` fast-path coupling `w_lru_4x4[src_lane][dst_lane]` in `fp16`.
    pub w_lru_4x4_fp16: [[u16; 4]; 4],
}

/// Quad-major `96 B` (`8 B`-aligned) `LinearReadout` slice (`6` stereo pairs × `4` lanes).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoreQuadReadoutHot {
    pub pre_conv_odd_l_fp16: [u16; 4],
    pub pre_conv_odd_r_fp16: [u16; 4],
    pub pre_conv_even_l_fp16: [u16; 4],
    pub pre_conv_even_r_fp16: [u16; 4],
    pub pre_conv_lru_l_fp16: [u16; 4],
    pub pre_conv_lru_r_fp16: [u16; 4],
    pub direct_odd_l_fp16: [u16; 4],
    pub direct_odd_r_fp16: [u16; 4],
    pub direct_even_l_fp16: [u16; 4],
    pub direct_even_r_fp16: [u16; 4],
    pub direct_lru_l_fp16: [u16; 4],
    pub direct_lru_r_fp16: [u16; 4],
}

/// Register-resident unpacked stereo readout & crossbar weights for one `CoreQuad`.
#[derive(Clone, Copy, Debug)]
pub struct CoreQuadReadoutRegs<V: SimdVec4, S: StereoVec8<Half = V>> {
    pub in_mid_weight: V,
    pub in_side_weight: V,
    pub op_p_w: V,
    pub ph_w: V,
    pub pre_conv_odd: S,
    pub pre_conv_even: S,
    pub pre_conv_lru: S,
    pub direct_odd: S,
    pub direct_even: S,
    pub direct_lru: S,
}

impl<V: SimdVec4, S: StereoVec8<Half = V>> CoreQuadReadoutRegs<V, S> {
    /// Zero-initialized placeholder regs for pre-allocated cold cache slots.
    #[must_use]
    pub fn zero() -> Self {
        let zv = V::zero();
        let zs = S::zero();
        Self {
            in_mid_weight: zv,
            in_side_weight: zv,
            op_p_w: zv,
            ph_w: zv,
            pre_conv_odd: zs,
            pre_conv_even: zs,
            pre_conv_lru: zs,
            direct_odd: zs,
            direct_even: zs,
            direct_lru: zs,
        }
    }
}

impl CoreQuadReadoutHot {
    /// Decodes one `CoreQuad`'s `96 B` `fp16` weights and crossbar vectors into SIMD registers.
    #[inline(always)]
    #[must_use]
    pub fn decode_regs<B: GraphBackend>(
        &self,
        in_mid_weight: B::Vec4,
        in_side_weight: B::Vec4,
        op_p_w: B::Vec4,
        ph_w: B::Vec4,
    ) -> CoreQuadReadoutRegs<B::Vec4, B::Stereo8> {
        let pair = |l: &[u16; 4], r: &[u16; 4]| {
            B::Stereo8::from_lr(B::fp16x4_to_vec4(l), B::fp16x4_to_vec4(r))
        };
        CoreQuadReadoutRegs {
            in_mid_weight,
            in_side_weight,
            op_p_w,
            ph_w,
            pre_conv_odd: pair(&self.pre_conv_odd_l_fp16, &self.pre_conv_odd_r_fp16),
            pre_conv_even: pair(&self.pre_conv_even_l_fp16, &self.pre_conv_even_r_fp16),
            pre_conv_lru: pair(&self.pre_conv_lru_l_fp16, &self.pre_conv_lru_r_fp16),
            direct_odd: pair(&self.direct_odd_l_fp16, &self.direct_odd_r_fp16),
            direct_even: pair(&self.direct_even_l_fp16, &self.direct_even_r_fp16),
            direct_lru: pair(&self.direct_lru_l_fp16, &self.direct_lru_r_fp16),
        }
    }
}

/// Top-of-Frame crossbar outputs computed once per core sub-sample ahead of quad evaluation.
#[derive(Clone, Copy, Debug)]
pub struct CrossbarFrame<V: SimdVec4> {
    pub active: bool,
    pub op_p_vec: V,
    pub car_l: V,
    pub car_r: V,
}

const _: () = assert!(size_of::<CoreQuadHot>() == 176 && align_of::<CoreQuadHot>() == 16);
const _: () = assert!(size_of::<CoreQuadExtCold>() == 64 && align_of::<CoreQuadExtCold>() == 8);
const _: () =
    assert!(size_of::<SonaInterBlockTileHot>() == 96 && align_of::<SonaInterBlockTileHot>() == 16);
const _: () =
    assert!(size_of::<CoreQuadReadoutHot>() == 96 && align_of::<CoreQuadReadoutHot>() == 8);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::ScalarBackend;

    #[test]
    fn test_core_quad_and_front_svf_hot_decoding() {
        let mut q = CoreQuadHot::default();
        for l in 0..4 {
            q.svf_g[l] = 0.25;
            q.lru_bias_drive_fp16[l] = f32_to_fp16(if l < 2 { -15.0 } else { 15.0 });
            q.svf_k_nl_fp16[l] = 0;
            q.lin_mix_fp16[l] = 0;
        }
        let ext = CoreQuadExtCold {
            out_gain_fp16: [f32_to_fp16(1.0); 4],
            in_mid_weight_fp16: [f32_to_fp16(0.25); 4],
            in_side_weight_fp16: [f32_to_fp16(0.5); 4],
            lru_stereo_link_fp16: [f32_to_fp16(0.25); 4],
            lru_duhem_gamma_fp16: [f32_to_fp16(12.0); 4],
            lru_signed_mix_fp16: [f32_to_fp16(0.75); 4],
            glu_mix_fp16: [f32_to_fp16(-1.5); 4],
            _reserved_pad: [0; 4],
        };
        let kp = q.to_kernel_params_modulated::<ScalarBackend>(
            &ext,
            CoreQuadModulation {
                g_scale: crate::math::scalar::ScalarVec4([1.0; 4]),
                k_delta: crate::math::scalar::ScalarVec4([0.0; 4]),
                adaa_scale: 1.0,
                bias_delta: 2.0,
                wf_delta: crate::math::scalar::ScalarVec4([0.0; 4]),
                rect_mask4: 0b1010,
            },
        );
        assert_eq!(kp.lru_bias_drive.to_array(), [-13.0, -16.0, 16.0, 13.0]);
        assert_eq!(kp.two_svf_g.to_array(), [0.5; 4]);
        assert_eq!(kp.glu_mix.to_array(), [-1.5; 4]);
        assert_eq!(kp.lru.gamma_duhem.to_array(), [12.0; 4]);
        assert_eq!(kp.lru.signed_mix.to_array(), [0.75; 4]);
        assert_eq!(kp.lru.stereo_link.to_array(), [0.25; 4]);
        assert_eq!(kp.out_gain.to_array(), [1.0; 4]);
        assert_eq!(
            ext.in_mid_weight_vec4::<ScalarBackend>().to_array(),
            [0.25; 4]
        );
        assert_eq!(
            ext.in_side_weight_vec4::<ScalarBackend>().to_array(),
            [0.5; 4]
        );

        let fh = FrontSvfHot::default();
        let hoisted =
            fh.to_hoisted_stereo8::<ScalarBackend>(crate::math::scalar::ScalarVec4([2.0; 4]));
        let k_fp16 = crate::math::fp16_to_f32(f32_to_fp16(core::f32::consts::FRAC_1_SQRT_2));
        let expected_svf = dnam_kernels::TptSvfMatrixCoeffs::from_gk(
            crate::math::scalar::ScalarVec4([0.5; 4]),
            crate::math::scalar::ScalarVec4([k_fp16; 4]),
        );
        assert_eq!(hoisted.svf, expected_svf);
        assert_eq!(hoisted.tone.c_u.to_array(), [1.0; 4]);
    }
}
