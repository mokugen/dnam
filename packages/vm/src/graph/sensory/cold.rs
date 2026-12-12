//! Cold-hydrated `SensoryQuad v4` ZOH wire parameters (`SensoryQuadCold`) decoded from
//! [`CrossbarWire`] (`#![forbid(unsafe_code)]`, `ref[dsp.router.ballistic-envelope-bank]`).

#![forbid(unsafe_code)]

use dnam_kernels::{
    KernelVec4, LOG_VCA_MAX_C_KNEE, LOG_VCA_MAX_ENV, LOG_VCA_MAX_OCT, LOG_VCA_MIN_C_KNEE,
    LOG_VCA_MIN_OCT, MAX_PARALRU_R_F32, TptSvfCoeffs4, UnifiedLogKneeVcaParams,
    eval_unified_log_knee_vca_vec4,
};
use zerocopy::byteorder::little_endian::{F32, U16};

use super::{
    RHO_UNITY_EPS_F64, SENSE_IN_LIMIT, SENSE_SVF_G_FALLBACK, SENSE_SVF_G_MAX, SENSE_SVF_G_MIN,
    SENSE_SVF_K_FALLBACK, SENSE_SVF_K_MAX, SENSE_SVF_K_MIN, SENSE_TONE_LIMIT,
    SENSE_VCA_L_SCALE_LIMIT, SENSE_VCA_SLOPE_LIMIT, SENSE_VCA_W_LIMIT, SensoryChunkRegs,
    SensoryQuadHot,
};
use crate::graph::v5_compat::CrossbarWire;
use crate::math::{
    MathBackend, ScalarVec4, clamp_finite_f32, const_abs_f64, fp16_to_f32, powf_f64,
    rescale_tpt_svf_g_zoh,
};

#[inline]
fn decode_fp16x4_clamped(src: &[U16; 4], lo: f32, hi: f32, fallback: f32) -> [f32; 4] {
    [
        clamp_finite_f32(fp16_to_f32(src[0].get()), lo, hi, fallback),
        clamp_finite_f32(fp16_to_f32(src[1].get()), lo, hi, fallback),
        clamp_finite_f32(fp16_to_f32(src[2].get()), lo, hi, fallback),
        clamp_finite_f32(fp16_to_f32(src[3].get()), lo, hi, fallback),
    ]
}

#[inline]
fn rescale_lru_pole_array(src: &[F32; 4], max_pole: f32, rho: f64, exact_48k: bool) -> [f32; 4] {
    let mut out = [0.0_f32; 4];
    for k in 0..4 {
        let raw = clamp_finite_f32(src[k].get(), 0.0, max_pole, 0.0);
        out[k] = if raw <= 0.0 {
            0.0
        } else if exact_48k {
            raw
        } else {
            (powf_f64(f64::from(raw), rho) as f32).clamp(0.0, max_pole)
        };
    }
    out
}

/// Cold-hydrated parameters for the 4-lane `SensoryQuad` (`Op-M/N[Sense]`) sensing bank and
/// uniform pre-core stereo input VCA (`ref[dsp.router.ballistic-envelope-bank]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SensoryQuadCold {
    /// Rate-adapted `TPT-SVF` cutoff tangent gains `g` at `f_{s,vm}`.
    pub svf_g: [f32; 4],
    /// Clamped `TPT-SVF` damping factors `k`.
    pub svf_k: [f32; 4],
    /// Derived `TPT-SVF` `a1` coefficients (`1 / (1 + g(g + k))`).
    pub svf_a1: [f32; 4],
    /// Derived `TPT-SVF` `a2` coefficients (`g * a1`).
    pub svf_a2: [f32; 4],
    /// Derived `TPT-SVF` `a3` coefficients (`g * a2`).
    pub svf_a3: [f32; 4],
    /// Left channel stereo key mix weights (`[-4.0, 4.0]`).
    pub in_l: [f32; 4],
    /// Right channel stereo key mix weights (`[-4.0, 4.0]`).
    pub in_r: [f32; 4],
    /// `TPT-SVF` low-pass sensing tap weights (`[-16.0, 16.0]`).
    pub tone_lp: [f32; 4],
    /// `TPT-SVF` band-pass sensing tap weights (`[-16.0, 16.0]`).
    pub tone_bp: [f32; 4],
    /// `TPT-SVF` high-pass sensing tap weights (`[-16.0, 16.0]`).
    pub tone_hp: [f32; 4],
    /// ZOH-rescaled `ParaLRU` release poles (`[0.0, MAX_PARALRU_R_F32]`).
    pub lru_alpha_rel: [f32; 4],
    /// ZOH-rescaled `ParaLRU` attack poles (`[0.0, 1.0]`).
    pub lru_alpha_atk: [f32; 4],
    /// Clamped `ParaLRU` self-feedback gains `kappa` (`[0.0, 1.0]`).
    pub lru_kappa: [f32; 4],
    /// Input VCA envelope projection weights (`[-512.0, 512.0]`).
    pub vca_w: [f32; 4],
    /// Unified `0-FDIV` Log-Knee VCA parameters (`ref[dsp.router.ballistic-envelope-bank]`).
    pub vca_params: UnifiedLogKneeVcaParams,
    /// Peak (`0.0`) vs RMS (`1.0`) dual-branch detector mix in `[0.0, 1.0]`.
    pub peak_rms_mix: f32,
}

impl Default for SensoryQuadCold {
    #[inline]
    fn default() -> Self {
        Self::zero()
    }
}

impl SensoryQuadCold {
    /// Returns the safe identity cold configuration (`in_* = 0`, `tone_* = 0`, `lru_* = 0`,
    /// `vca_w = 0`, `svf_g = 0.25`, `svf_k = 1 / sqrt(2)`).
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        let svf_g = [SENSE_SVF_G_FALLBACK; 4];
        let svf_k = [SENSE_SVF_K_FALLBACK; 4];
        let svf = TptSvfCoeffs4::from_gk(ScalarVec4(svf_g), ScalarVec4(svf_k));
        Self {
            svf_g,
            svf_k: svf.k.0,
            svf_a1: svf.a1.0,
            svf_a2: svf.a2.0,
            svf_a3: svf.a3.0,
            in_l: [0.0; 4],
            in_r: [0.0; 4],
            tone_lp: [0.0; 4],
            tone_bp: [0.0; 4],
            tone_hp: [0.0; 4],
            lru_alpha_rel: [0.0; 4],
            lru_alpha_atk: [0.0; 4],
            lru_kappa: [0.0; 4],
            vca_w: [0.0; 4],
            vca_params: UnifiedLogKneeVcaParams::idle(),
            peak_rms_mix: 0.0,
        }
    }

    /// Hydrates `SensoryQuadCold` unconditionally from [`CrossbarWire`] with `rho_vm` ZOH
    /// conversion (`0 FDIV`, `0 FSQRT`, `0 libm`, `ref[container.dnam.load-validation]`).
    #[must_use]
    pub(crate) fn from_crossbar_wire(crossbar: &CrossbarWire, rho_vm: f64) -> Self {
        let rho = if rho_vm.is_finite() && rho_vm > 0.0 {
            rho_vm
        } else {
            1.0
        };
        let exact_48k = const_abs_f64(rho - 1.0) < RHO_UNITY_EPS_F64;

        let mut svf_g = [0.0_f32; 4];
        for k in 0..4 {
            let raw_g = clamp_finite_f32(
                crossbar.sense_svf_g[k].get(),
                SENSE_SVF_G_MIN,
                SENSE_SVF_G_MAX,
                SENSE_SVF_G_FALLBACK,
            );
            svf_g[k] = rescale_tpt_svf_g_zoh(raw_g, rho);
        }
        let svf_k = decode_fp16x4_clamped(
            &crossbar.sense_svf_k_fp16,
            SENSE_SVF_K_MIN,
            SENSE_SVF_K_MAX,
            SENSE_SVF_K_FALLBACK,
        );
        let svf = TptSvfCoeffs4::from_gk(ScalarVec4(svf_g), ScalarVec4(svf_k));

        let lru_alpha_rel = rescale_lru_pole_array(
            &crossbar.sense_lru_alpha_rel,
            MAX_PARALRU_R_F32,
            rho,
            exact_48k,
        );
        let lru_alpha_atk =
            rescale_lru_pole_array(&crossbar.sense_lru_alpha_atk, 1.0, rho, exact_48k);
        let lru_kappa = decode_fp16x4_clamped(&crossbar.sense_lru_kappa_fp16, 0.0, 1.0, 0.0);

        let in_l = decode_fp16x4_clamped(
            &crossbar.sense_in_l_fp16,
            -SENSE_IN_LIMIT,
            SENSE_IN_LIMIT,
            0.0,
        );
        let in_r = decode_fp16x4_clamped(
            &crossbar.sense_in_r_fp16,
            -SENSE_IN_LIMIT,
            SENSE_IN_LIMIT,
            0.0,
        );
        let tone_lp = decode_fp16x4_clamped(
            &crossbar.sense_tone_lp_fp16,
            -SENSE_TONE_LIMIT,
            SENSE_TONE_LIMIT,
            0.0,
        );
        let tone_bp = decode_fp16x4_clamped(
            &crossbar.sense_tone_bp_fp16,
            -SENSE_TONE_LIMIT,
            SENSE_TONE_LIMIT,
            0.0,
        );
        let tone_hp = decode_fp16x4_clamped(
            &crossbar.sense_tone_hp_fp16,
            -SENSE_TONE_LIMIT,
            SENSE_TONE_LIMIT,
            0.0,
        );
        let vca_w = decode_fp16x4_clamped(
            &crossbar.sense_vca_w_fp16,
            -SENSE_VCA_W_LIMIT,
            SENSE_VCA_W_LIMIT,
            0.0,
        );
        let vca_params = UnifiedLogKneeVcaParams {
            theta_lin: clamp_finite_f32(
                crossbar.sense_vca_theta_lin.get(),
                0.0,
                LOG_VCA_MAX_ENV,
                0.0,
            ),
            c_knee: clamp_finite_f32(
                crossbar.sense_vca_c_knee.get(),
                LOG_VCA_MIN_C_KNEE,
                LOG_VCA_MAX_C_KNEE,
                1.0,
            ),
            l_scale: clamp_finite_f32(
                fp16_to_f32(crossbar.sense_vca_l_scale_fp16.get()),
                -SENSE_VCA_L_SCALE_LIMIT,
                SENSE_VCA_L_SCALE_LIMIT,
                0.0,
            ),
            slope: clamp_finite_f32(
                fp16_to_f32(crossbar.sense_vca_s_slope_fp16.get()),
                -SENSE_VCA_SLOPE_LIMIT,
                SENSE_VCA_SLOPE_LIMIT,
                0.0,
            ),
            b_makeup: clamp_finite_f32(
                fp16_to_f32(crossbar.sense_vca_b_makeup_fp16.get()),
                LOG_VCA_MIN_OCT,
                LOG_VCA_MAX_OCT,
                0.0,
            ),
        }
        .clamped();
        let peak_rms_mix = clamp_finite_f32(
            fp16_to_f32(crossbar.sense_peak_rms_mix_fp16.get()),
            0.0,
            1.0,
            0.0,
        );

        Self {
            svf_g,
            svf_k: svf.k.0,
            svf_a1: svf.a1.0,
            svf_a2: svf.a2.0,
            svf_a3: svf.a3.0,
            in_l,
            in_r,
            tone_lp,
            tone_bp,
            tone_hp,
            lru_alpha_rel,
            lru_alpha_atk,
            lru_kappa,
            vca_w,
            vca_params,
            peak_rms_mix,
        }
    }

    /// Steps 4 `SensoryQuad` (`Op-M/N[Sense]`) lanes and applies uniform stereo Log-Knee input
    /// VCA `g_in` (`0 FDIV`, `0 FSQRT`, `0 libm`, `0-ULP` identity when `g_in == 1.0`,
    /// `ref[dsp.router.ballistic-envelope-bank]`).
    #[inline(always)]
    pub fn step_frame<B: MathBackend>(
        &self,
        hot: &mut SensoryQuadHot,
        x_l: f32,
        x_r: f32,
        vca_bias_slot30: f32,
    ) -> (f32, f32) {
        let mut regs = SensoryChunkRegs::<B::Vec4>::load_from_cold(self, hot, vca_bias_slot30);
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
