//! Shared `#![no_std]` `SONA` state-space core kernels (`ref[dsp.op-n.core.matryoshka-blocks]`,
//! `ref[dsp.op-n.core.stereo-simd]`, `ref[dsp.op-n.commuted.dc-equilibrium]`,
//! `ref[sdk.rust.shared-nostd-kernels]`):
//! - [`tpt_svf`]: Unconditionally passive `2x2` ZDF `TPT-SVF` step, prewarping, and forward/adjoint scans.
//! - [`paralru`]: Contractive `1D` scalar `ParaLRU` step, zero-DC soft rectifier, exact forward tile, & `O(log2 N)` linear adjoint scan.
//! - [`poly_adaa`]: Pure-`f32` clamped `AlgADAA1(4096, NR3)` and $C^2$ wavefolder kernels.

pub mod core_quad;
pub mod op_n_pre;
pub mod os2x_hbfir;
pub mod paralru;
pub mod poly_adaa;
pub mod strip;
pub mod tpt_svf;

pub use core_quad::{
    CoreQuadV4BackHoistedStereo8, CoreQuadV4Block0StateStereo8, CoreQuadV4ChunkHoistedStereo8,
    CoreQuadV4FrontHoistedStereo8, CoreQuadV4LinearBypassHoistedStereo8,
    CoreQuadV4MasterOutStereo8, CoreQuadV4OutputStereo8, CoreQuadV4ParamsStereo4, G_PRE_E_MAX,
    MAX_ADAA_DRIVE, MAX_E_TILDE_ABS, MAX_G_PRE_GAIN, MAX_GLU_MIX, MAX_LRU_BIAS_DRIVE, MAX_OUT_GAIN,
    MIN_SAG_GAIN, SE_BUS_ABS_MAX, couple_ms_input_stereo8, eval_bounded_glu_stereo8,
    eval_core_quad_v4_back_chunk_live_stereo8, eval_core_quad_v4_back_chunk_master_stereo8,
    eval_g_pre_stereo8, eval_g_pre_vec4, eval_se_bus_gain_stereo8, eval_se_bus_gain_vec4,
    rect_sign_from_mask, step_core_quad_v4_back_hoisted_stereo8,
    step_core_quad_v4_back_master_hoisted_stereo8, step_core_quad_v4_front_hoisted_stereo8,
    step_core_quad_v4_hoisted_stereo8, step_core_quad_v4_lin_bypass_hoisted_stereo8,
    step_core_quad_v4_master_hoisted_stereo8, step_core_quad_v4_master_stereo8,
    step_core_quad_v4_phs_front_hoisted_stereo8, step_core_quad_v4_phs_hoisted_stereo8,
    step_core_quad_v4_phs_lin_bypass_hoisted_stereo8, step_core_quad_v4_phs_master_hoisted_stereo8,
    step_core_quad_v4_phs_master_stereo8, step_core_quad_v4_phs_stereo8, step_core_quad_v4_stereo8,
};
pub use op_n_pre::{
    OP_N_PRE_BETA_BYPASS_EPS, OP_N_PRE_FULL_PASS_THRESH, OP_N_PRE_INV_TAU_F32, OP_N_PRE_MAX_BETA_Q,
    OP_N_PRE_MAX_ZOH_HOLD_DEPTH, OP_N_PRE_MIN_DEADZONE_WIDTH, OP_N_PRE_MIN_RHO_EFF,
    OP_N_PRE_QUANT_CLAMP_F32, OP_N_PRE_V4_MAX_ZOH_HOLD_DEPTH, OpNPreHoisted, OpNPreHotState,
    OpNPreV4Hoisted, OpNPreV4HotState, compute_op_n_pre_inc_q32, compute_op_n_pre_v4_inc_q32,
    quantize_hermite_v4_f32, quantize_nearest_step_f32, quantize_smooth_fourier_f32,
};
pub use os2x_hbfir::{
    CORE_OS_LIVE_LATENCY_1X, CORE_OS_MASTER_2X_LATENCY_1X, CORE_OS_MASTER_4X_LATENCY_1X,
    HB15_DELAY_SAMPLES_1X, HB15_HIST_LEN, HB15_ODD_DELAY_LEN, HB23_DELAY_SAMPLES_4X, HB23_HIST_LEN,
    HB23_ODD_DELAY_LEN, HB31_DELAY_SAMPLES_1X, HB31_HIST_LEN, HB31_LIVE_1CH_BYTES,
    HB31_LIVE_2CH_BYTES, HB31_ODD_DELAY_LEN, HB63_DELAY_SAMPLES_2X, HB63_HIST_LEN,
    HB63_ODD_DELAY_LEN, HbFir15Downsampler2Ch, HbFir15Downsampler4Ch, HbFir15UpsamplerStereo,
    HbFir23Downsampler1Ch, HbFir23Downsampler2Ch, HbFir23Downsampler4Ch, HbFir23UpsamplerMono,
    HbFir23UpsamplerStereo, HbFir31Downsampler1Ch, HbFir31Downsampler2Ch, HbFir31UpsamplerMono,
    HbFir31UpsamplerStereo, HbFir63Downsampler1Ch, HbFir63Downsampler2Ch, HbFir63Downsampler4Ch,
    HbFir63UpsamplerMono, HbFir63UpsamplerStereo, box2_quadrature_f32, box2_quadrature_stereo8,
    eval_hb15_downsample_4ch_vec4, eval_hb15_downsample_stereo, eval_hb15_upsample_stereo,
    eval_hb23_downsample_2ch, eval_hb23_downsample_4ch_vec4, eval_hb23_upsample_stereo,
    eval_hb31_downsample_1ch, eval_hb31_downsample_2ch, eval_hb31_upsample_mono,
    eval_hb31_upsample_stereo, eval_hb63_downsample_2ch, eval_hb63_downsample_4ch_vec4,
    eval_hb63_upsample_stereo,
};

use crate::simd::{KernelVec4, StereoVec8};

pub use paralru::{
    LinearScanElem, MAX_PARALRU_DUHEM_GAMMA_F32, MAX_PARALRU_TWO_SVF_G_F32, ONE_THIRD_F32,
    ParaLruDuhemAdjointTrace, ParaLruDuhemForwardOut, ParaLruDuhemParams, ParaLruDuhemTileGrads,
    ParaLruParams, ParaLruTileGrads, SOFT_RECT_EPS, SOFT_RECT_INV_TWO_EPS, SOFT_RECT_TWO_EPS,
    SonaParaLruDuhemCoeffs4, apply_linear_scan, apply_stereo_link_stereo8,
    apply_stereo_link_vec4_pair, compose_linear_scan, compose_paralru_adjoint_scan,
    paralru_adjoint_step_elem, paralru_duhem_adjoint_step_elem, paralru_duhem_v4_adjoint_step_elem,
    run_paralru_adjoint_scan_partial_tile, run_paralru_adjoint_scan_tile,
    run_paralru_duhem_adjoint_scan_partial_tile, run_paralru_duhem_adjoint_scan_tile,
    run_paralru_duhem_forward_partial_tile, run_paralru_duhem_forward_tile,
    run_paralru_duhem_v4_adjoint_scan_partial_tile, run_paralru_duhem_v4_adjoint_scan_tile,
    run_paralru_duhem_v4_forward_partial_tile, run_paralru_duhem_v4_forward_tile,
    run_paralru_forward_partial_tile, run_paralru_forward_tile, scan_linear_prefix_tile,
    soft_rect_quartic_f32, soft_rect_quartic_stereo8, soft_rect_quartic_vec4,
    soft_rect_zero_dc_f32, soft_rect_zero_dc_stereo8, soft_rect_zero_dc_vec4,
    step_paralru_duhem_stereo8, step_paralru_duhem_v4_stereo8, step_paralru_duhem_v4_vec4,
    step_paralru_duhem_vec4, step_paralru_stereo8, step_paralru_v4_stereo8, step_paralru_v4_vec4,
    step_paralru_vec4,
};
pub use poly_adaa::{
    AlgAdaa1BackwardOut, AlgAdaa1EndpointStereo8, MAX_ADAA_ENDPOINT, MAX_ALG_R,
    QuadratureHysteresis2D, TINY_CROSSING_EPS, eval_alg_adaa1_backward_f32, eval_alg_adaa1_f32,
    eval_alg_adaa1_stereo8, eval_alg_adaa1_vec4, eval_alg_adaa1_with_wavefolder_cached_stereo8,
    eval_alg_adaa1_with_wavefolder_stereo8, eval_alg_adaa1_with_wavefolder_vec4,
    eval_c2_wavefolder_adaa_stereo8, eval_c2_wavefolder_adaa_vec4,
    prepare_alg_adaa1_endpoint_stereo8, scrub_clamped_alg_endpoint_f32,
    scrub_clamped_alg_endpoint_stereo8, scrub_clamped_alg_endpoint_vec4,
};
pub use strip::{
    DYN_D_SAFETY_RAIL, DynDAdjointTileInput, DynDParams4, DynDScalarParams, DynDTileGrads,
    MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_CARRIER, MAX_DYN_D_W_P, MAX_MIX_M_MS_COUPLE,
    MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_G_EVEN, MixMParams, MixMStepAdjoint, SHAPE_S_SAFETY_RAIL,
    SONA_V5_STRIP_HOT_STATE_BYTES, SONA_V5_STRIP_W_RO_BYTES, ShapeSMasterBox2StateMono4,
    ShapeSMasterBox2StateStereo8, ShapeSParams4, ShapeSScalarParams, ShapeSStateMono4,
    ShapeSStateStereo8, ShapeSStepAdjoint, StripCellParams4, StripCoreMode, StripHotStateMono4,
    StripHotStateStereo8, StripMasterBox2StateMono4, StripMasterBox2StateStereo8, StripParamsV5,
    StripStepOutMono4, StripStepOutStereo8, StripV5StepGrads, UnifiedLogKneeVcaParamsVec4,
    dyn_d_stereo_sym_env, eval_c2_wf_odd_val_and_deriv_f32, eval_mix_m_adjoint_stereo8,
    eval_shape_s_step_adjoint, eval_strip_v5_step_adjoint_stereo8,
    eval_unified_log_knee_vca_lanes_stereo8, eval_unified_log_knee_vca_lanes_vec4,
    project_mono_strip_input_vec4, project_ms_strip_input_stereo8, run_dyn_d_adjoint_scan_tile,
    run_dyn_d_forward_scan_tile, run_strip_v5_chunk_mono4, run_strip_v5_chunk_mono4_d0_sum,
    run_strip_v5_chunk_stereo8, run_strip_v5_chunk_stereo8_d0_sum, smooth_full_wave_rect_vec4,
    step_dyn_d_stereo8, step_dyn_d_vec4, step_mix_m_stereo8, step_mix_m_vec4,
    step_shape_s_master4x_stereo8, step_shape_s_master4x_vec4, step_shape_s_stereo8,
    step_shape_s_vec4, step_strip_v5_mono4, step_strip_v5_stereo8,
};
pub use tpt_svf::{
    AP_MODAL_BANK_BIQUADS, ApModalBank8, FrontSvfPreBankHoisted, L_MODAL_MAX_K, L_MODAL_MIN_K,
    MAX_LTV_MOD_INPUT, MAX_LTV_OCT_WEIGHT, MAX_LTV_TPT_G, MAX_LTV_TPT_K_BASE, MAX_LTV_TPT_K_EFF,
    MAX_LTV_TPT_W_K, MAX_SVF_K_NL, MIN_TPT_G, PhsPredCorrAdjointTerms, PhsPredCorrPassBCoeffs,
    PhsPredCorrStepContext, SVF_PHS_E_MAX, SonaToneFolded3, SonaToneFoldedBlock0, TptAdjointElem,
    TptScanElem, TptSvfCoeffs4, TptSvfLtvOutAdjoint, TptSvfLtvParams4, TptSvfLtvStepAdjoint,
    TptSvfLtvStepContext, TptSvfMatrixCoeffs, TptSvfOutputs, TptSvfPhsPredCorrState,
    apply_tpt_adjoint, apply_tpt_init, compose_tpt_adjoint_scan, compose_tpt_scan,
    eval_phs_pred_corr_pass_b_coeffs, eval_phs_pred_corr_step_adjoint,
    eval_tpt_svf_ltv_coeffs_vec4, eval_tpt_svf_ltv_step_adjoint, phs_pred_corr_pass_a_adjoint_elem,
    phs_pred_corr_pass_a_scan_elem, phs_pred_corr_pass_b_adjoint_elem,
    phs_pred_corr_pass_b_scan_elem, prewarp_tan_pi_f_over_fs_f32,
    step_front_svf_pre_bank_hoisted_stereo8, step_tpt_svf_ap_chain_stereo8,
    step_tpt_svf_ap_chain_vec4, step_tpt_svf_folded3_stereo8, step_tpt_svf_folded3_vec4,
    step_tpt_svf_ltv_folded_stereo8, step_tpt_svf_ltv_folded_vec4, step_tpt_svf_ltv_stereo8,
    step_tpt_svf_ltv_vec4, step_tpt_svf_phs_stereo8, step_tpt_svf_phs_vec4,
    step_tpt_svf_pred_corr_phs_folded_stereo8, step_tpt_svf_pred_corr_phs_stereo8,
    step_tpt_svf_pred_corr_phs_vec4, step_tpt_svf_stereo8, step_tpt_svf_vec4,
};

/// Simultaneous 4-mode `TPT-SVF` + direct-feed tone mixing weights (`ref[dsp.op-n.core.tpt-tone-basis]`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SonaToneWeights4<V: KernelVec4> {
    pub lp: V,
    pub bp: V,
    pub hp: V,
    pub ap: V,
    pub dir: V,
}

impl<V: KernelVec4> SonaToneWeights4<V> {
    /// Selects pure low-pass output (`lp = 1.0`, remaining taps `0.0`).
    #[inline]
    #[must_use]
    pub fn lp_only() -> Self {
        Self {
            lp: V::splat(1.0),
            bp: V::zero(),
            hp: V::zero(),
            ap: V::zero(),
            dir: V::zero(),
        }
    }

    /// Selects unity direct dry bypass (`dir = 1.0`, SVF taps `0.0`).
    #[inline]
    #[must_use]
    pub fn direct_only() -> Self {
        Self {
            lp: V::zero(),
            bp: V::zero(),
            hp: V::zero(),
            ap: V::zero(),
            dir: V::splat(1.0),
        }
    }
}

/// Recursive stereo state for one 4-lane `SONA` core group (`S: StereoVec8`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SonaBlockStateStereo8<S: StereoVec8> {
    pub svf_s1: S,
    pub svf_s2: S,
    pub lru_v: S,
    pub adaa_prev: S,
}

impl<S: StereoVec8> SonaBlockStateStereo8<S> {
    /// Initializes the block state at analytical zero-DC resting equilibrium (`+0.0f32`).
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self {
            svf_s1: S::zero(),
            svf_s2: S::zero(),
            lru_v: S::zero(),
            adaa_prev: S::zero(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{GpuVec4, InterleavedStereo8};

    #[test]
    fn test_sona_tone_weights_presets_and_zero_state() {
        let lp = SonaToneWeights4::<GpuVec4>::lp_only();
        assert_eq!(lp.lp.to_array(), [1.0; 4]);
        assert_eq!(lp.bp.to_array(), [0.0; 4]);
        assert_eq!(lp.hp.to_array(), [0.0; 4]);
        assert_eq!(lp.ap.to_array(), [0.0; 4]);
        assert_eq!(lp.dir.to_array(), [0.0; 4]);

        let dir = SonaToneWeights4::<GpuVec4>::direct_only();
        assert_eq!(dir.lp.to_array(), [0.0; 4]);
        assert_eq!(dir.dir.to_array(), [1.0; 4]);

        let st = SonaBlockStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        assert_eq!(st.svf_s1.into_lr().0.to_array().map(f32::to_bits), [0; 4]);
        assert_eq!(st.svf_s2.into_lr().1.to_array().map(f32::to_bits), [0; 4]);
        assert_eq!(st.lru_v.into_lr().0.to_array().map(f32::to_bits), [0; 4]);
        assert_eq!(
            st.adaa_prev.into_lr().1.to_array().map(f32::to_bits),
            [0; 4]
        );
    }
}
