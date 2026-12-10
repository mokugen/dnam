//! Chunk-hoisted SONA v4.0 `CoreQuad` stereo execution reusing pre-clamped, pre-broadcasted
//! SIMD constants and cached `AlgADAA1` endpoints across consecutive oversampled substeps
//! (`0-ULP` bit-identical to unhoisted [`super`] kernels).

use crate::simd::{KernelVec4, StereoVec8};
use crate::sona_core::SonaBlockStateStereo8;
use crate::sona_core::paralru::apply_stereo_link_stereo8;
use crate::sona_core::paralru::duhem_v4::{
    ParaLruDuhemHoistedCoeffs, step_paralru_duhem_v4_hoisted_stereo8,
};
use crate::sona_core::poly_adaa::{
    AlgAdaa1EndpointStereo8, eval_alg_adaa1_with_wavefolder_cached_stereo8,
};
use crate::sona_core::tpt_svf::phs::{
    MAX_SVF_K_NL, TptSvfPhsHoistedCoeffs, step_tpt_svf_pred_corr_phs_folded_hoisted_stereo8,
};
use crate::sona_core::tpt_svf::tone_folded::{
    SonaToneFoldedBlock0, step_tpt_svf_folded3_hoisted_stereo8,
};
use crate::sona_core::tpt_svf::{
    MIN_TPT_G, TptSvfCoeffs4, TptSvfMatrixCoeffs, TptSvfPhsPredCorrState,
};

use super::super::dynamics::{
    MAX_G_PRE_GAIN, clamp_nonneg_mod_vec4, clamp_range_safe_vec4, eval_bounded_glu_hoisted_stereo8,
    eval_g_pre_hoisted_stereo8, eval_se_bus_gain_hoisted_stereo8,
};
use super::{
    CoreQuadV4Block0StateStereo8, CoreQuadV4MasterOutStereo8, CoreQuadV4OutputStereo8,
    CoreQuadV4ParamsStereo4, MAX_ADAA_DRIVE, MAX_GLU_MIX, MAX_LRU_BIAS_DRIVE, MAX_OUT_GAIN,
};

/// Chunk-constant Front (`TPT-SVF` + `ParaLRU`) 4-lane (`S::Half`) register bundle hoisted once
/// per `CoreQuad` per microchunk (`0-ULP` identical to per-sample evaluation).
#[derive(Copy, Clone, Debug)]
pub struct CoreQuadV4FrontHoistedStereo8<S: StereoVec8> {
    pub(super) svf: TptSvfMatrixCoeffs<S::Half>,
    pub(super) tone: SonaToneFoldedBlock0<S::Half>,
    pub(super) phs: TptSvfPhsHoistedCoeffs<S::Half>,
    pub(super) two_svf_g: S::Half,
    pub(super) rect_sign: S::Half,
    pub(super) lru: ParaLruDuhemHoistedCoeffs<S::Half>,
    pub(super) lru_stereo_link: S::Half,
}

/// Chunk-constant Back (`g_pre` + `AlgADAA1` + `SE-Bus` + `GLU` + `out_gain`) 4-lane (`S::Half`)
/// register bundle hoisted once per `CoreQuad` per microchunk (`0-ULP`).
#[derive(Copy, Clone, Debug)]
pub struct CoreQuadV4BackHoistedStereo8<S: StereoVec8> {
    pub(super) g0_c: S::Half,
    pub(super) g_inf_c: S::Half,
    pub(super) d_pre_c: S::Half,
    pub(super) g_lo: S::Half,
    pub(super) g_hi: S::Half,
    pub(super) adaa_drive_c: S::Half,
    pub(super) lru_bias_c: S::Half,
    pub(super) wf_mix_s: S::Half,
    pub(super) one_minus_wf_s: S::Half,
    pub(super) wf_zero: bool,
    pub(super) se_w_sq_c: S::Half,
    pub(super) se_d_bus_c: S::Half,
    pub(super) lin_c: S::Half,
    pub(super) one_minus_lin: S::Half,
    pub(super) out_c: S::Half,
    pub(super) glu_c: S::Half,
    pub(super) glu_scale_out: S::Half,
}

/// Chunk-constant 4-lane (`S::Half`) register bundle hoisted once per `CoreQuad` per `4`-frame
/// microchunk (`0-ULP` identical to per-sample parameter clamping and broadcasting, halving SIMD
/// register pressure vs duplicated `StereoVec8` constants).
#[derive(Copy, Clone, Debug)]
pub struct CoreQuadV4ChunkHoistedStereo8<S: StereoVec8> {
    pub front: CoreQuadV4FrontHoistedStereo8<S>,
    pub back: CoreQuadV4BackHoistedStereo8<S>,
}

impl<S: StereoVec8> CoreQuadV4ChunkHoistedStereo8<S> {
    #[inline(always)]
    fn build<const PHS: bool>(params: &CoreQuadV4ParamsStereo4<S::Half>) -> Self {
        let one_h = S::Half::splat(1.0);
        let z = S::Half::zero();
        let (svf, tone) = if PHS {
            (
                TptSvfMatrixCoeffs {
                    a1: z,
                    a2: z,
                    a3: z,
                },
                params.tone,
            )
        } else {
            let folded = params.tone.to_folded3(params.svf.k);
            (
                TptSvfMatrixCoeffs {
                    a1: params.svf.a1,
                    a2: params.svf.a2,
                    a3: params.svf.a3,
                },
                SonaToneFoldedBlock0 {
                    c_lp: folded.c_lp,
                    c_bp: folded.c_bp,
                    c_kbp: params.tone.c_kbp,
                    c_u: folded.c_u,
                },
            )
        };
        let phs = if PHS {
            let svf_g = params.two_svf_g.mul(S::Half::splat(0.5));
            let g_h = svf_g.max(S::Half::splat(MIN_TPT_G));
            let k_h = params.svf.k.max(z);
            let lin = TptSvfCoeffs4::from_gk(g_h, k_h);
            TptSvfPhsHoistedCoeffs {
                g_safe: g_h,
                k_safe: k_h,
                k_nl_safe: params.svf_k_nl.max(z),
                lin: TptSvfMatrixCoeffs {
                    a1: lin.a1,
                    a2: lin.a2,
                    a3: lin.a3,
                },
            }
        } else {
            TptSvfPhsHoistedCoeffs {
                g_safe: z,
                k_safe: z,
                k_nl_safe: z,
                lin: TptSvfMatrixCoeffs {
                    a1: z,
                    a2: z,
                    a3: z,
                },
            }
        };

        let eta = params.lru.signed_mix;
        let one_minus_eta = one_h.sub(eta);
        let g0_h = clamp_range_safe_vec4(params.g0, 0.0, MAX_G_PRE_GAIN, 0.0);
        let g_inf_h = clamp_range_safe_vec4(params.g_inf, 0.0, MAX_G_PRE_GAIN, 0.0);
        let d_pre_h = clamp_nonneg_mod_vec4(params.d_pre);
        let wf_h = clamp_range_safe_vec4(params.wavefolder_mix, 0.0, 1.0, 0.0);
        let wf_zero = wf_h.all_le(z);
        let lin_c = clamp_range_safe_vec4(params.lin_mix, 0.0, 1.0, 0.0);
        let one_minus_lin = one_h.sub(lin_c);
        let out_c = clamp_range_safe_vec4(params.out_gain, -MAX_OUT_GAIN, MAX_OUT_GAIN, 0.0);

        Self {
            front: CoreQuadV4FrontHoistedStereo8 {
                svf,
                tone,
                phs,
                two_svf_g: params.two_svf_g,
                rect_sign: params.rect_sign,
                lru: ParaLruDuhemHoistedCoeffs {
                    a_rel: params.lru.alpha_rel,
                    a_atk: params.lru.alpha_atk,
                    kap_one_minus_eta: params.lru.kappa.mul(one_minus_eta),
                    gam: params.lru.gamma_duhem,
                    eta,
                    one_minus_eta,
                },
                lru_stereo_link: params.lru.stereo_link,
            },
            back: CoreQuadV4BackHoistedStereo8 {
                g0_c: g0_h,
                g_inf_c: g_inf_h,
                d_pre_c: d_pre_h,
                g_lo: g0_h.min(g_inf_h),
                g_hi: g0_h.max(g_inf_h),
                adaa_drive_c: clamp_range_safe_vec4(
                    params.adaa_drive,
                    -MAX_ADAA_DRIVE,
                    MAX_ADAA_DRIVE,
                    0.0,
                ),
                lru_bias_c: clamp_range_safe_vec4(
                    params.lru_bias_drive,
                    -MAX_LRU_BIAS_DRIVE,
                    MAX_LRU_BIAS_DRIVE,
                    0.0,
                ),
                wf_mix_s: wf_h,
                one_minus_wf_s: one_h.sub(wf_h),
                wf_zero,
                se_w_sq_c: clamp_nonneg_mod_vec4(params.se_w_sq),
                se_d_bus_c: clamp_nonneg_mod_vec4(params.se_d_bus),
                lin_c,
                one_minus_lin,
                out_c,
                glu_c: clamp_range_safe_vec4(params.glu_mix, -MAX_GLU_MIX, MAX_GLU_MIX, 0.0),
                glu_scale_out: out_c.mul(one_minus_lin),
            },
        }
    }

    /// Hoists chunk-constant registers for Blocks `1..3` passive linear `CoreQuad`s.
    #[inline(always)]
    #[must_use]
    pub fn from_params(params: &CoreQuadV4ParamsStereo4<S::Half>) -> Self {
        Self::build::<false>(params)
    }

    /// Hoists chunk-constant registers for Block `0` Predictor-Corrector `PHS` `CoreQuad`s.
    #[inline(always)]
    #[must_use]
    pub fn from_params_phs(params: &CoreQuadV4ParamsStereo4<S::Half>) -> Self {
        Self::build::<true>(params)
    }

    /// Zero-initialized placeholder bundle for pre-allocated cold storage slots.
    #[must_use]
    pub fn zero() -> Self {
        let z = S::Half::zero();
        let svf_z = TptSvfMatrixCoeffs {
            a1: z,
            a2: z,
            a3: z,
        };
        Self {
            front: CoreQuadV4FrontHoistedStereo8 {
                svf: svf_z,
                tone: SonaToneFoldedBlock0 {
                    c_lp: z,
                    c_bp: z,
                    c_kbp: z,
                    c_u: z,
                },
                phs: TptSvfPhsHoistedCoeffs {
                    g_safe: z,
                    k_safe: z,
                    k_nl_safe: z,
                    lin: svf_z,
                },
                two_svf_g: z,
                rect_sign: z,
                lru: ParaLruDuhemHoistedCoeffs {
                    a_rel: z,
                    a_atk: z,
                    kap_one_minus_eta: z,
                    gam: z,
                    eta: z,
                    one_minus_eta: z,
                },
                lru_stereo_link: z,
            },
            back: CoreQuadV4BackHoistedStereo8 {
                g0_c: z,
                g_inf_c: z,
                d_pre_c: z,
                g_lo: z,
                g_hi: z,
                adaa_drive_c: z,
                lru_bias_c: z,
                wf_mix_s: z,
                one_minus_wf_s: z,
                wf_zero: true,
                se_w_sq_c: z,
                se_d_bus_c: z,
                lin_c: z,
                one_minus_lin: z,
                out_c: z,
                glu_c: z,
                glu_scale_out: z,
            },
        }
    }
}

/// Executes Pass 1 (SVF + folded tone + Selective-Duhem ParaLRU + stereo link) for Blocks `1..3`
/// returning `(tone_in, v_eff)` with `0-ULP` parity.
#[inline(always)]
pub fn step_core_quad_v4_front_hoisted_stereo8<S: StereoVec8>(
    u: S,
    state: &mut SonaBlockStateStereo8<S>,
    h: &CoreQuadV4FrontHoistedStereo8<S>,
) -> (S, S) {
    let u_safe = u.flush_recursive_state();
    let tone3 = h.tone.raw_folded3();
    let (tone_in, bp) = step_tpt_svf_folded3_hoisted_stereo8(
        u_safe,
        &mut state.svf_s1,
        &mut state.svf_s2,
        &h.svf,
        &tone3,
    );
    let flux_inc = bp.mul_half(h.two_svf_g);
    let rect_in = tone_in.mul_half(h.rect_sign);
    let v_raw = step_paralru_duhem_v4_hoisted_stereo8(rect_in, flux_inc, &mut state.lru_v, &h.lru);
    let v_eff = apply_stereo_link_stereo8(v_raw, h.lru_stereo_link);
    (tone_in, v_eff)
}

/// Executes Pass 1 (Predictor-Corrector PHS SVF + folded tone + Selective-Duhem ParaLRU + stereo
/// link) for Block `0`, returning `(tone_in, v_eff)` with `0-ULP` parity.
#[inline(always)]
pub fn step_core_quad_v4_phs_front_hoisted_stereo8<S: StereoVec8>(
    u: S,
    state: &mut CoreQuadV4Block0StateStereo8<S>,
    h: &CoreQuadV4FrontHoistedStereo8<S>,
) -> (S, S) {
    let u_safe = u.flush_recursive_state();
    let mut phs_state = TptSvfPhsPredCorrState {
        s1_lin: state.svf_lin_s1,
        s2_lin: state.svf_lin_s2,
        s1: state.block.svf_s1,
        s2: state.block.svf_s2,
    };
    let (tone_in, bp) =
        step_tpt_svf_pred_corr_phs_folded_hoisted_stereo8(u_safe, &mut phs_state, &h.phs, &h.tone);
    state.svf_lin_s1 = phs_state.s1_lin;
    state.svf_lin_s2 = phs_state.s2_lin;
    state.block.svf_s1 = phs_state.s1;
    state.block.svf_s2 = phs_state.s2;
    let flux_inc = bp.mul_half(h.two_svf_g);
    let rect_in = tone_in.mul_half(h.rect_sign);
    let v_raw =
        step_paralru_duhem_v4_hoisted_stereo8(rect_in, flux_inc, &mut state.block.lru_v, &h.lru);
    let v_eff = apply_stereo_link_stereo8(v_raw, h.lru_stereo_link);
    (tone_in, v_eff)
}

/// Executes Pass 2 (post-ParaLRU `g_pre`, `AlgADAA1` + $C^2$ wavefolder, `SE-Bus`, `lin_mix`, `GLU`,
/// `out_gain`) shared across Block `0` PHS and Blocks `1..3` (`0-ULP` parity).
#[inline(always)]
pub fn step_core_quad_v4_back_hoisted_stereo8<S: StereoVec8>(
    tone_in: S,
    v_eff: S,
    adaa_ep: &mut AlgAdaa1EndpointStereo8<S>,
    h: &CoreQuadV4BackHoistedStereo8<S>,
) -> CoreQuadV4OutputStereo8<S> {
    let g_pre = eval_g_pre_hoisted_stereo8(v_eff, h.g0_c, h.g_inf_c, h.d_pre_c, h.g_lo, h.g_hi);
    let r_curr = g_pre
        .mul_half(h.adaa_drive_c)
        .mul(tone_in)
        .fma_half(h.lru_bias_c, v_eff);
    let (a_odd_wf, a_even, next_ep) = eval_alg_adaa1_with_wavefolder_cached_stereo8(
        *adaa_ep,
        r_curr,
        h.wf_mix_s,
        h.one_minus_wf_s,
        h.wf_zero,
    );
    *adaa_ep = next_ep;
    let g_se = eval_se_bus_gain_hoisted_stereo8(v_eff, h.se_w_sq_c, h.se_d_bus_c);
    let o_pre = a_odd_wf
        .mul_half(h.one_minus_lin)
        .fma_half(h.lin_c, g_pre.mul(tone_in));
    let o_tilde = g_se.mul_half(h.out_c).mul(o_pre).flush_recursive_state();
    let e_tilde =
        eval_bounded_glu_hoisted_stereo8(a_odd_wf, a_even, g_se, h.glu_c, h.glu_scale_out);
    CoreQuadV4OutputStereo8 {
        lru_state: v_eff,
        o_tilde,
        e_tilde,
    }
}

/// Executes Pass 2 for `Master` mode with separate linear/nonlinear odd outputs (`0-ULP` parity).
#[inline(always)]
pub fn step_core_quad_v4_back_master_hoisted_stereo8<S: StereoVec8>(
    tone_in: S,
    v_eff: S,
    adaa_ep: &mut AlgAdaa1EndpointStereo8<S>,
    h: &CoreQuadV4BackHoistedStereo8<S>,
) -> CoreQuadV4MasterOutStereo8<S> {
    let g_pre = eval_g_pre_hoisted_stereo8(v_eff, h.g0_c, h.g_inf_c, h.d_pre_c, h.g_lo, h.g_hi);
    let r_curr = g_pre
        .mul_half(h.adaa_drive_c)
        .mul(tone_in)
        .fma_half(h.lru_bias_c, v_eff);
    let (a_odd_wf, a_even, next_ep) = eval_alg_adaa1_with_wavefolder_cached_stereo8(
        *adaa_ep,
        r_curr,
        h.wf_mix_s,
        h.one_minus_wf_s,
        h.wf_zero,
    );
    *adaa_ep = next_ep;
    let g_se = eval_se_bus_gain_hoisted_stereo8(v_eff, h.se_w_sq_c, h.se_d_bus_c);
    let g_out_se = g_se.mul_half(h.out_c);
    let o_nonlin = g_out_se
        .mul(a_odd_wf.mul_half(h.one_minus_lin))
        .flush_recursive_state();
    let o_lin = g_out_se
        .mul(g_pre.mul(tone_in).mul_half(h.lin_c))
        .flush_recursive_state();
    let e_tilde =
        eval_bounded_glu_hoisted_stereo8(a_odd_wf, a_even, g_se, h.glu_c, h.glu_scale_out);
    CoreQuadV4MasterOutStereo8 {
        lru_state: v_eff,
        o_nonlin,
        o_lin,
        e_tilde,
    }
}

/// Chunk-hoisted Blocks `1..3` `CoreQuad` step (`0-ULP` bit-identical to [`super::step_core_quad_v4_stereo8`]).
#[inline(always)]
pub fn step_core_quad_v4_hoisted_stereo8<S: StereoVec8>(
    u: S,
    state: &mut SonaBlockStateStereo8<S>,
    adaa_ep: &mut AlgAdaa1EndpointStereo8<S>,
    h: &CoreQuadV4ChunkHoistedStereo8<S>,
) -> CoreQuadV4OutputStereo8<S> {
    let (tone_in, v_eff) = step_core_quad_v4_front_hoisted_stereo8(u, state, &h.front);
    let out = step_core_quad_v4_back_hoisted_stereo8(tone_in, v_eff, adaa_ep, &h.back);
    state.adaa_prev = adaa_ep.r;
    out
}

/// Chunk-hoisted Block `0` PHS `CoreQuad` step (`0-ULP` bit-identical to [`super::step_core_quad_v4_phs_stereo8`]).
#[inline(always)]
pub fn step_core_quad_v4_phs_hoisted_stereo8<S: StereoVec8>(
    u: S,
    state: &mut CoreQuadV4Block0StateStereo8<S>,
    adaa_ep: &mut AlgAdaa1EndpointStereo8<S>,
    h: &CoreQuadV4ChunkHoistedStereo8<S>,
) -> CoreQuadV4OutputStereo8<S> {
    let (tone_in, v_eff) = step_core_quad_v4_phs_front_hoisted_stereo8(u, state, &h.front);
    let out = step_core_quad_v4_back_hoisted_stereo8(tone_in, v_eff, adaa_ep, &h.back);
    state.block.adaa_prev = adaa_ep.r;
    out
}

/// Chunk-hoisted `Master` Blocks `1..3` step (`0-ULP` bit-identical to [`super::step_core_quad_v4_master_stereo8`]).
#[inline(always)]
pub fn step_core_quad_v4_master_hoisted_stereo8<S: StereoVec8>(
    u: S,
    state: &mut SonaBlockStateStereo8<S>,
    adaa_ep: &mut AlgAdaa1EndpointStereo8<S>,
    h: &CoreQuadV4ChunkHoistedStereo8<S>,
) -> CoreQuadV4MasterOutStereo8<S> {
    let (tone_in, v_eff) = step_core_quad_v4_front_hoisted_stereo8(u, state, &h.front);
    let out = step_core_quad_v4_back_master_hoisted_stereo8(tone_in, v_eff, adaa_ep, &h.back);
    state.adaa_prev = adaa_ep.r;
    out
}

/// Chunk-hoisted `Master` Block `0` PHS step (`0-ULP` bit-identical to [`super::step_core_quad_v4_phs_master_stereo8`]).
#[inline(always)]
pub fn step_core_quad_v4_phs_master_hoisted_stereo8<S: StereoVec8>(
    u: S,
    state: &mut CoreQuadV4Block0StateStereo8<S>,
    adaa_ep: &mut AlgAdaa1EndpointStereo8<S>,
    h: &CoreQuadV4ChunkHoistedStereo8<S>,
) -> CoreQuadV4MasterOutStereo8<S> {
    let (tone_in, v_eff) = step_core_quad_v4_phs_front_hoisted_stereo8(u, state, &h.front);
    let out = step_core_quad_v4_back_master_hoisted_stereo8(tone_in, v_eff, adaa_ep, &h.back);
    state.block.adaa_prev = adaa_ep.r;
    out
}

/// Chunk-constant `StereoVec8` register bundle for `lin_mix == 1.0` (`d_pre == 0`, `se_d_bus == 0`,
/// unused `ParaLRU`) fast bypass (`0-ULP` identical to full [`CoreQuadV4ChunkHoistedStereo8`]).
#[derive(Copy, Clone, Debug)]
pub struct CoreQuadV4LinearBypassHoistedStereo8<S: StereoVec8> {
    svf: TptSvfMatrixCoeffs<S::Half>,
    tone: SonaToneFoldedBlock0<S::Half>,
    phs_g_safe: S::Half,
    phs_k_safe: S::Half,
    phs_k_nl_safe: S::Half,
    g0_c: S::Half,
    out_c: S::Half,
}

impl<S: StereoVec8> CoreQuadV4LinearBypassHoistedStereo8<S> {
    /// Hoists linear SVF, folded tone, `g0`, and `out_gain` registers once per chunk when
    /// `lin_mix == 1.0`, `d_pre == 0`, `se_d_bus == 0`, and `ParaLRU` outputs are unused.
    #[inline(always)]
    #[must_use]
    pub fn from_linear_params<const PHS: bool>(
        g: S::Half,
        k: S::Half,
        tone: &SonaToneFoldedBlock0<S::Half>,
        svf_k_nl: S::Half,
        g0: S::Half,
        out_gain: S::Half,
    ) -> Self {
        let g_h = g.max(S::Half::splat(MIN_TPT_G));
        let k_h = k.max(S::Half::zero());
        let svf = TptSvfCoeffs4::from_gk(g_h, k_h);
        let folded_tone = if PHS {
            *tone
        } else {
            let folded = tone.to_folded3(k);
            SonaToneFoldedBlock0 {
                c_lp: folded.c_lp,
                c_bp: folded.c_bp,
                c_kbp: S::Half::zero(),
                c_u: folded.c_u,
            }
        };
        let (phs_g_safe, phs_k_safe, phs_k_nl_safe) = if PHS {
            let knl = clamp_range_safe_vec4(svf_k_nl, 0.0, MAX_SVF_K_NL, 0.0);
            (g_h, k_h, knl)
        } else {
            let z = S::Half::zero();
            (z, z, z)
        };
        Self {
            svf: TptSvfMatrixCoeffs {
                a1: svf.a1,
                a2: svf.a2,
                a3: svf.a3,
            },
            tone: folded_tone,
            phs_g_safe,
            phs_k_safe,
            phs_k_nl_safe,
            g0_c: clamp_range_safe_vec4(g0, 0.0, MAX_G_PRE_GAIN, 0.0),
            out_c: clamp_range_safe_vec4(out_gain, -MAX_OUT_GAIN, MAX_OUT_GAIN, 0.0),
        }
    }

    /// Zero-initialized placeholder bundle for pre-allocated cold storage slots.
    #[must_use]
    pub fn zero() -> Self {
        let z = S::Half::zero();
        Self {
            svf: TptSvfMatrixCoeffs {
                a1: z,
                a2: z,
                a3: z,
            },
            tone: SonaToneFoldedBlock0 {
                c_lp: z,
                c_bp: z,
                c_kbp: z,
                c_u: z,
            },
            phs_g_safe: z,
            phs_k_safe: z,
            phs_k_nl_safe: z,
            g0_c: z,
            out_c: z,
        }
    }
}

/// Executes one Blocks `1..3` `lin_mix == 1.0` linear bypass substep (`0-ULP` parity with
/// `step_core_quad_v4_stereo8` and `step_core_quad_v4_master_stereo8` `o_lin` when `d_pre == 0`,
/// `se_d_bus == 0`, and `ParaLRU` readouts/tiles are zero).
#[inline(always)]
pub fn step_core_quad_v4_lin_bypass_hoisted_stereo8<S: StereoVec8>(
    u: S,
    state: &mut SonaBlockStateStereo8<S>,
    h: &CoreQuadV4LinearBypassHoistedStereo8<S>,
) -> S {
    let u_safe = u.flush_recursive_state();
    let tone3 = h.tone.raw_folded3();
    let (tone_in, _) = step_tpt_svf_folded3_hoisted_stereo8(
        u_safe,
        &mut state.svf_s1,
        &mut state.svf_s2,
        &h.svf,
        &tone3,
    );
    tone_in
        .mul_half(h.g0_c)
        .mul_half(h.out_c)
        .flush_recursive_state()
}

/// Executes one Block `0` PHS `lin_mix == 1.0` linear bypass substep (`0-ULP` parity with
/// `step_core_quad_v4_phs_stereo8` and `step_core_quad_v4_phs_master_stereo8` `o_lin`).
#[inline(always)]
pub fn step_core_quad_v4_phs_lin_bypass_hoisted_stereo8<S: StereoVec8>(
    u: S,
    state: &mut CoreQuadV4Block0StateStereo8<S>,
    h: &CoreQuadV4LinearBypassHoistedStereo8<S>,
) -> S {
    let u_safe = u.flush_recursive_state();
    let mut phs_state = TptSvfPhsPredCorrState {
        s1_lin: state.svf_lin_s1,
        s2_lin: state.svf_lin_s2,
        s1: state.block.svf_s1,
        s2: state.block.svf_s2,
    };
    let phs = TptSvfPhsHoistedCoeffs {
        g_safe: h.phs_g_safe,
        k_safe: h.phs_k_safe,
        k_nl_safe: h.phs_k_nl_safe,
        lin: h.svf,
    };
    let (tone_in, _) =
        step_tpt_svf_pred_corr_phs_folded_hoisted_stereo8(u_safe, &mut phs_state, &phs, &h.tone);
    state.svf_lin_s1 = phs_state.s1_lin;
    state.svf_lin_s2 = phs_state.s2_lin;
    state.block.svf_s1 = phs_state.s1;
    state.block.svf_s2 = phs_state.s2;
    tone_in
        .mul_half(h.g0_c)
        .mul_half(h.out_c)
        .flush_recursive_state()
}

#[cfg(test)]
mod tests {
    use super::super::tests::sample_v4_params;
    use super::*;
    use crate::simd::{GpuVec4, InterleavedStereo8};
    use crate::sona_core::poly_adaa::prepare_alg_adaa1_endpoint_stereo8;

    fn assert_stereo8_0ulp(a: InterleavedStereo8<GpuVec4>, b: InterleavedStereo8<GpuVec4>) {
        let (al, ar) = a.into_lr();
        let (bl, br) = b.into_lr();
        assert_eq!(
            al.to_array().map(f32::to_bits),
            bl.to_array().map(f32::to_bits)
        );
        assert_eq!(
            ar.to_array().map(f32::to_bits),
            br.to_array().map(f32::to_bits)
        );
    }

    #[test]
    fn test_core_quad_v4_hoisted_0ulp_parity_all_modes() {
        for &wf in &[0.0_f32, 0.25] {
            for &lin in &[0.0_f32, 0.35, 1.0] {
                let mut params = sample_v4_params(0.18);
                params.wavefolder_mix = GpuVec4::splat(wf);
                params.lin_mix = GpuVec4::splat(lin);
                params.svf_k_nl = GpuVec4::splat(1.25);
                params.tone.c_kbp = GpuVec4::splat(0.18);

                let h_std =
                    CoreQuadV4ChunkHoistedStereo8::<InterleavedStereo8<GpuVec4>>::from_params(
                        &params,
                    );
                let h_phs =
                    CoreQuadV4ChunkHoistedStereo8::<InterleavedStereo8<GpuVec4>>::from_params_phs(
                        &params,
                    );

                let mut st_ref = SonaBlockStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
                let mut st_hoist = SonaBlockStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
                let mut ep_std = prepare_alg_adaa1_endpoint_stereo8(st_hoist.adaa_prev);

                let mut phs_ref =
                    CoreQuadV4Block0StateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
                let mut phs_hoist =
                    CoreQuadV4Block0StateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
                let mut ep_phs = prepare_alg_adaa1_endpoint_stereo8(phs_hoist.block.adaa_prev);

                let mut mst_ref = SonaBlockStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
                let mut mst_hoist = SonaBlockStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
                let mut ep_mst = prepare_alg_adaa1_endpoint_stereo8(mst_hoist.adaa_prev);

                let mut mphs_ref =
                    CoreQuadV4Block0StateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
                let mut mphs_hoist =
                    CoreQuadV4Block0StateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
                let mut ep_mphs = prepare_alg_adaa1_endpoint_stereo8(mphs_hoist.block.adaa_prev);

                for i in 0..16 {
                    let s = (i as f32 + 1.0) * 0.13;
                    let u = InterleavedStereo8::from_lr(
                        GpuVec4::from_array([0.4 * s, -0.3 * s, 0.25 * s, -0.5 * s]),
                        GpuVec4::from_array([-0.2 * s, 0.5 * s, -0.35 * s, 0.1 * s]),
                    );

                    let o0 = super::super::step_core_quad_v4_stereo8(u, &mut st_ref, &params);
                    let o1 =
                        step_core_quad_v4_hoisted_stereo8(u, &mut st_hoist, &mut ep_std, &h_std);
                    assert_stereo8_0ulp(o0.o_tilde, o1.o_tilde);
                    assert_stereo8_0ulp(o0.e_tilde, o1.e_tilde);
                    assert_stereo8_0ulp(o0.lru_state, o1.lru_state);

                    let p0 = super::super::step_core_quad_v4_phs_stereo8(u, &mut phs_ref, &params);
                    let p1 = step_core_quad_v4_phs_hoisted_stereo8(
                        u,
                        &mut phs_hoist,
                        &mut ep_phs,
                        &h_phs,
                    );
                    assert_stereo8_0ulp(p0.o_tilde, p1.o_tilde);
                    assert_stereo8_0ulp(p0.e_tilde, p1.e_tilde);
                    assert_stereo8_0ulp(p0.lru_state, p1.lru_state);

                    let m0 =
                        super::super::step_core_quad_v4_master_stereo8(u, &mut mst_ref, &params);
                    let m1 = step_core_quad_v4_master_hoisted_stereo8(
                        u,
                        &mut mst_hoist,
                        &mut ep_mst,
                        &h_std,
                    );
                    assert_stereo8_0ulp(m0.o_nonlin, m1.o_nonlin);
                    assert_stereo8_0ulp(m0.o_lin, m1.o_lin);
                    assert_stereo8_0ulp(m0.e_tilde, m1.e_tilde);

                    let mp0 = super::super::step_core_quad_v4_phs_master_stereo8(
                        u,
                        &mut mphs_ref,
                        &params,
                    );
                    let mp1 = step_core_quad_v4_phs_master_hoisted_stereo8(
                        u,
                        &mut mphs_hoist,
                        &mut ep_mphs,
                        &h_phs,
                    );
                    assert_stereo8_0ulp(mp0.o_nonlin, mp1.o_nonlin);
                    assert_stereo8_0ulp(mp0.o_lin, mp1.o_lin);
                    assert_stereo8_0ulp(mp0.e_tilde, mp1.e_tilde);
                }
            }
        }
    }

    #[test]
    fn test_core_quad_v4_lin_mix_one_bypass_0ulp_parity() {
        let mut params = sample_v4_params(0.35);
        params.lin_mix = GpuVec4::splat(1.0);
        params.d_pre = GpuVec4::zero();
        params.se_d_bus = GpuVec4::zero();
        params.svf_k_nl = GpuVec4::splat(1.35);
        params.tone.c_kbp = GpuVec4::splat(0.2);

        let g = GpuVec4::splat(0.35);
        let h_std =
            CoreQuadV4LinearBypassHoistedStereo8::<InterleavedStereo8<GpuVec4>>::from_linear_params::<
                false,
            >(
                g,
                params.svf.k,
                &params.tone,
                params.svf_k_nl,
                params.g0,
                params.out_gain,
            );
        let h_phs =
            CoreQuadV4LinearBypassHoistedStereo8::<InterleavedStereo8<GpuVec4>>::from_linear_params::<
                true,
            >(
                g,
                params.svf.k,
                &params.tone,
                params.svf_k_nl,
                params.g0,
                params.out_gain,
            );

        let mut st_ref = SonaBlockStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut st_byp = SonaBlockStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut phs_ref = CoreQuadV4Block0StateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut phs_byp = CoreQuadV4Block0StateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut mst_ref = SonaBlockStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut mphs_ref = CoreQuadV4Block0StateStereo8::<InterleavedStereo8<GpuVec4>>::zero();

        for i in 0..16 {
            let s = (i as f32 + 1.0) * 0.17;
            let u = InterleavedStereo8::from_lr(
                GpuVec4::from_array([0.4 * s, -0.3 * s, 0.25 * s, -0.5 * s]),
                GpuVec4::from_array([-0.2 * s, 0.5 * s, -0.35 * s, 0.1 * s]),
            );
            let o_ref = super::super::step_core_quad_v4_stereo8(u, &mut st_ref, &params);
            let o_byp = step_core_quad_v4_lin_bypass_hoisted_stereo8(u, &mut st_byp, &h_std);
            assert_stereo8_0ulp(o_ref.o_tilde, o_byp);
            assert_stereo8_0ulp(o_ref.e_tilde, InterleavedStereo8::zero());
            assert_stereo8_0ulp(st_ref.svf_s1, st_byp.svf_s1);
            assert_stereo8_0ulp(st_ref.svf_s2, st_byp.svf_s2);

            let m_ref = super::super::step_core_quad_v4_master_stereo8(u, &mut mst_ref, &params);
            assert_stereo8_0ulp(m_ref.o_nonlin, InterleavedStereo8::zero());
            assert_stereo8_0ulp(m_ref.e_tilde, InterleavedStereo8::zero());
            assert_stereo8_0ulp(m_ref.o_lin, o_byp);

            let p_ref = super::super::step_core_quad_v4_phs_stereo8(u, &mut phs_ref, &params);
            let p_byp = step_core_quad_v4_phs_lin_bypass_hoisted_stereo8(u, &mut phs_byp, &h_phs);
            assert_stereo8_0ulp(p_ref.o_tilde, p_byp);
            assert_stereo8_0ulp(p_ref.e_tilde, InterleavedStereo8::zero());
            assert_stereo8_0ulp(phs_ref.svf_lin_s1, phs_byp.svf_lin_s1);
            assert_stereo8_0ulp(phs_ref.svf_lin_s2, phs_byp.svf_lin_s2);
            assert_stereo8_0ulp(phs_ref.block.svf_s1, phs_byp.block.svf_s1);
            assert_stereo8_0ulp(phs_ref.block.svf_s2, phs_byp.block.svf_s2);

            let mp_ref =
                super::super::step_core_quad_v4_phs_master_stereo8(u, &mut mphs_ref, &params);
            assert_stereo8_0ulp(mp_ref.o_nonlin, InterleavedStereo8::zero());
            assert_stereo8_0ulp(mp_ref.e_tilde, InterleavedStereo8::zero());
            assert_stereo8_0ulp(mp_ref.o_lin, p_byp);
        }
    }
}
