//! Internal transition compatibility adapters bridging `SONA v5.0` continuous-time wire structs
//! ([`crate::bin`]) into the pre-rewrite `graph/` slab until `SonaHotSlab` migrates to native
//! `SonaV5AtomicStripWire` execution (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use core::f32::consts::FRAC_1_SQRT_2;
use core::mem::{align_of, size_of};

use dnam_kernels::{MAX_OUT_GAIN, MAX_PARALRU_R_F32};
use zerocopy::byteorder::little_endian::{F32, U16, U32};
use zerocopy::{FromBytes, FromZeros, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::bin::{
    LModalSvfQuadWire, SonaCellDescWire, SonaV5AtomicStripWire, SonaV5MetaAndPooledPQWire,
    SparseErBank8Wire,
};
use crate::graph::slab::layout::{CoreQuadExtCold, CoreQuadHot, CoreQuadReadoutHot};
use crate::math::{
    FP16_FINITE_MAX_F32, clamp_finite_f32, const_exp2_f64, exp_f64, f32_to_fp16, fp16_to_f32,
    prewarp_tan_pi_f_over_fs_f32, rcp_nr6_f64,
};

const REF_RATE_48K_F64: f64 = 48_000.0;
const INV_REF_RATE_48K_F64: f64 = 1.0 / REF_RATE_48K_F64;

/// Internal `12 B` `Op-N[Pre]` transition record for `graph::slab`.
#[repr(C)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub(crate) struct OpNPreBaseWire {
    pub gamma_bc: F32,
    pub zoh_hold_depth: F32,
    pub beta_q_fp16: U16,
    pub kappa_h_fp16: U16,
}

const _: () = assert!(size_of::<OpNPreBaseWire>() == 12 && align_of::<OpNPreBaseWire>() == 1);

/// Internal `256 B` crossbar/sensory transition record for `graph::{sensory,slab}`.
#[repr(C)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub(crate) struct CrossbarWire {
    pub sense_svf_g: [F32; 4],
    pub sense_lru_alpha_rel: [F32; 4],
    pub sense_lru_alpha_atk: [F32; 4],
    pub sense_svf_k_fp16: [U16; 4],
    pub sense_lru_kappa_fp16: [U16; 4],
    pub pipeline_flags: U32,
    pub tier_gain_trim: [F32; 4],
    pub sona_meta_flags: U32,
    pub sense_in_l_fp16: [U16; 4],
    pub sense_in_r_fp16: [U16; 4],
    pub sense_tone_lp_fp16: [U16; 4],
    pub sense_tone_bp_fp16: [U16; 4],
    pub crossbar_op_gains_fp16: [U16; 2],
    pub anti_zipper_ramp_scale: F32,
    pub sense_vca_theta_lin: F32,
    pub sense_vca_c_knee: F32,
    pub op_p_pole_trk: F32,
    pub sense_vca_b_makeup_fp16: U16,
    pub sense_vca_s_slope_fp16: U16,
    pub sense_vca_l_scale_fp16: U16,
    pub sense_peak_rms_mix_fp16: U16,
    pub op_p_alpha_oct_fp16: U16,
    pub op_p_beta_oc2_fp16: U16,
    pub op_p_stereo_mix_fp16: U16,
    pub op_p_sub_band_mix_fp16: U16,
    pub carrier_basis_w_fp16: [[U16; 4]; 3],
    pub op_n_pre_base: OpNPreBaseWire,
    pub cell_desc: SonaCellDescWire,
    pub phasor_freq_hz: [F32; 4],
    pub phasor_init_phase_q32: [U32; 4],
    pub sense_tone_hp_fp16: [U16; 4],
    pub sense_vca_w_fp16: [U16; 4],
}

const _: () = assert!(size_of::<CrossbarWire>() == 256 && align_of::<CrossbarWire>() == 1);

/// Internal `80 B` 8-tap sparse ER transition record for `graph::convolver::high_sr`.
#[repr(C)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub(crate) struct ErSparseBank8Wire {
    pub tap_delay_48k: [U16; 8],
    pub tap_gain_ll_fp16: [U16; 8],
    pub tap_gain_lr_fp16: [U16; 8],
    pub tap_gain_rl_fp16: [U16; 8],
    pub tap_gain_rr_fp16: [U16; 8],
}

const _: () = assert!(size_of::<ErSparseBank8Wire>() == 80 && align_of::<ErSparseBank8Wire>() == 1);

/// Internal `128 B` 4-pair shared-pole Kautz transition record for `graph::convolver::kautz`.
#[repr(C)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub(crate) struct KautzSoaBlockWire {
    pub r_low: [F32; 4],
    pub onset_delay_samp: [U16; 4],
    pub c_cross_fp16: [U16; 4],
    pub theta: [F32; 4],
    pub b_gamma: [F32; 4],
    pub c_re_l: [F32; 4],
    pub c_im_l: [F32; 4],
    pub c_re_r: [F32; 4],
    pub c_im_r: [F32; 4],
}

const _: () =
    assert!(size_of::<KautzSoaBlockWire>() == 128 && align_of::<KautzSoaBlockWire>() == 1);

#[inline]
fn log2_fc_to_prewarp_g_48k(log2_fc_hz: f32) -> f32 {
    if !log2_fc_hz.is_finite() {
        return 0.25;
    }
    let fc_hz = const_exp2_f64(f64::from(log2_fc_hz).clamp(3.0, 14.5));
    let ratio = (fc_hz * INV_REF_RATE_48K_F64).clamp(1.0e-5, 0.48) as f32;
    prewarp_tan_pi_f_over_fs_f32(ratio).clamp(1.0e-5, 64.0)
}

#[inline]
fn inv_tau_hz_to_zoh_pole_48k(inv_tau_hz: f32, max_pole: f32) -> f32 {
    if !inv_tau_hz.is_finite() || inv_tau_hz <= 0.0 {
        return 0.0;
    }
    let x = -(f64::from(inv_tau_hz) * INV_REF_RATE_48K_F64).clamp(0.0, 40.0);
    (exp_f64(x) as f32).clamp(0.0, max_pole)
}

#[inline]
fn clamp_fp16(bits: u16, lo: f32, hi: f32, fallback: f32) -> u16 {
    f32_to_fp16(clamp_finite_f32(fp16_to_f32(bits), lo, hi, fallback))
}

/// Adapts a `SONA v5.0` [`SonaV5MetaAndPooledPQWire`] into a transition [`CrossbarWire`].
#[must_use]
pub(crate) fn v5_meta_to_compat_crossbar(meta: &SonaV5MetaAndPooledPQWire) -> CrossbarWire {
    let mut cb = CrossbarWire::new_zeroed();
    cb.pipeline_flags = meta.pipeline_flags;
    cb.tier_gain_trim = meta.tier_gain_trim;
    cb.sona_meta_flags = meta.sona_meta_flags;
    cb.crossbar_op_gains_fp16 = meta.crossbar_op_gains_fp16;
    cb.anti_zipper_ramp_scale = meta.anti_zipper_ramp_scale;
    cb.op_p_pole_trk = F32::new(log2_fc_to_prewarp_g_48k(meta.op_p_fc_trk_log2_hz.get()));
    cb.op_p_alpha_oct_fp16 = meta.op_p_alpha_oct_fp16;
    cb.op_p_beta_oc2_fp16 = meta.op_p_beta_oc2_fp16;
    cb.op_p_stereo_mix_fp16 = meta.op_p_stereo_mix_fp16;
    cb.op_p_sub_band_mix_fp16 = meta.op_p_sub_band_mix_fp16;
    cb.carrier_basis_w_fp16 = meta.carrier_basis_w_fp16;
    let zoh_hz = clamp_finite_f32(meta.quantizer.zoh_rate_hz.get(), 0.0, 384_000.0, 0.0);
    let zoh_hold_depth = if zoh_hz <= 0.0 {
        0.0
    } else {
        (1.0 - (f64::from(zoh_hz) * INV_REF_RATE_48K_F64)).clamp(0.0, 0.9999) as f32
    };
    cb.op_n_pre_base = OpNPreBaseWire {
        gamma_bc: meta.quantizer.gamma_bc,
        zoh_hold_depth: F32::new(zoh_hold_depth),
        beta_q_fp16: meta.quantizer.beta_q_fp16,
        kappa_h_fp16: meta.quantizer.kappa_h_fp16,
    };
    cb.cell_desc = meta.cell_desc;
    cb.phasor_freq_hz = meta.phasor_freq_hz;
    cb.phasor_init_phase_q32 = meta.phasor_init_phase_q32;
    cb
}

/// Adapts a `SONA v5.0` [`SonaV5AtomicStripWire`] into a transition `CoreQuad` + readout tuple.
#[must_use]
pub(crate) fn v5_strip_to_compat_core_quad(
    strip: &SonaV5AtomicStripWire,
) -> (CoreQuadHot, CoreQuadExtCold, CoreQuadReadoutHot, u8) {
    let mut quad = CoreQuadHot::default();
    let mut ext = CoreQuadExtCold::default();
    let mut ro = CoreQuadReadoutHot::default();
    let l0 = &strip.stages_l[0];
    let d0 = &strip.stages_d[0];
    let s0 = &strip.stages_s[0];
    let rect_bits = (s0.rect_sign_mask.get() & 0x000F) as u8;

    for l in 0..4 {
        quad.svf_g[l] = log2_fc_to_prewarp_g_48k(l0.log2_fc_hz[l].get());
        quad.svf_k_fp16[l] = clamp_fp16(l0.k_fp16[l].get(), 0.0, 8.0, FRAC_1_SQRT_2);
        quad.c_lp_fp16[l] = clamp_fp16(l0.c_lp_fp16[l].get(), -16.0, 16.0, 0.0);
        quad.c_bp_fp16[l] = clamp_fp16(l0.c_bp_fp16[l].get(), -16.0, 16.0, 0.0);
        quad.c_u_fp16[l] = clamp_fp16(l0.c_u_fp16[l].get(), -16.0, 16.0, 0.0);
        quad.lru_alpha_rel[l] =
            inv_tau_hz_to_zoh_pole_48k(d0.tau_rel_inv_hz[l].get(), MAX_PARALRU_R_F32);
        quad.lru_alpha_atk[l] = inv_tau_hz_to_zoh_pole_48k(d0.tau_atk_inv_hz[l].get(), 1.0);
        quad.adaa_drive_fp16[l] = clamp_fp16(s0.drive_fp16[l].get(), -32.0, 32.0, 0.0);
        quad.wavefolder_mix_fp16[l] = clamp_fp16(s0.wf_mix_fp16[l].get(), 0.0, 1.0, 0.0);
        quad.lin_mix_fp16[l] = clamp_fp16(s0.lin_mix_fp16[l].get(), 0.0, 1.0, 0.0);
        quad.g0_fp16[l] = f32_to_fp16(1.0);
        quad.g_inf_fp16[l] = f32_to_fp16(1.0);

        ext.in_mid_weight_fp16[l] = clamp_fp16(strip.w_in_mid_fp16[l].get(), -16.0, 16.0, 0.0);
        ext.in_side_weight_fp16[l] = clamp_fp16(strip.w_in_side_fp16[l].get(), -16.0, 16.0, 0.0);
        ext.lru_stereo_link_fp16[l] = clamp_fp16(d0.stereo_link_fp16[l].get(), 0.0, 1.0, 0.0);
        ext.out_gain_fp16[l] = f32_to_fp16(1.0_f32.clamp(-MAX_OUT_GAIN, MAX_OUT_GAIN));

        // Map trailing binary32 strip readout columns into transition CoreQuadReadoutHot.
        let wl_odd = clamp_finite_f32(
            strip.w_ro_lr_f32[0][l].get(),
            -FP16_FINITE_MAX_F32,
            FP16_FINITE_MAX_F32,
            0.0,
        );
        let wr_odd = clamp_finite_f32(
            strip.w_ro_lr_f32[1][l].get(),
            -FP16_FINITE_MAX_F32,
            FP16_FINITE_MAX_F32,
            0.0,
        );
        let wl_dir = clamp_finite_f32(
            strip.w_ro_lr_f32[0][16 + l].get(),
            -FP16_FINITE_MAX_F32,
            FP16_FINITE_MAX_F32,
            0.0,
        );
        let wr_dir = clamp_finite_f32(
            strip.w_ro_lr_f32[1][16 + l].get(),
            -FP16_FINITE_MAX_F32,
            FP16_FINITE_MAX_F32,
            0.0,
        );
        ro.pre_conv_odd_l_fp16[l] = f32_to_fp16(wl_odd);
        ro.pre_conv_odd_r_fp16[l] = f32_to_fp16(wr_odd);
        ro.direct_odd_l_fp16[l] = f32_to_fp16(wl_dir);
        ro.direct_odd_r_fp16[l] = f32_to_fp16(wr_dir);
    }
    (quad, ext, ro, rect_bits)
}

/// Adapts a `SONA v5.0` continuous-time [`LModalSvfQuadWire`] into a transition [`KautzSoaBlockWire`].
#[must_use]
pub(crate) fn v5_l_modal_to_compat_kautz(modal: &LModalSvfQuadWire) -> KautzSoaBlockWire {
    let mut out = KautzSoaBlockWire::new_zeroed();
    out.onset_delay_samp = modal.onset_delay_samp_48k;
    out.c_cross_fp16 = modal.c_cross_fp16;
    out.b_gamma = modal.b_gamma;
    out.c_re_l = modal.w_lp_l;
    out.c_im_l = modal.w_bp_l;
    out.c_re_r = modal.w_lp_r;
    out.c_im_r = modal.w_bp_r;
    for l in 0..4 {
        let log2_fc = modal.log2_fc_hz[l].get();
        let fc_hz = if log2_fc.is_finite() {
            const_exp2_f64(f64::from(log2_fc).clamp(3.0, 14.5))
        } else {
            1_000.0
        };
        let theta = (core::f64::consts::TAU * fc_hz * INV_REF_RATE_48K_F64)
            .clamp(1.0e-4, core::f64::consts::PI - 1.0e-4) as f32;
        let k = clamp_finite_f32(fp16_to_f32(modal.k_fp16[l].get()), 0.01, 8.0, 0.5);
        let bw_rad = f64::from(k) * f64::from(theta) * 0.5;
        let r = (exp_f64(-bw_rad * rcp_nr6_f64(1.0 + bw_rad * 0.25)) as f32).clamp(0.25, 0.999);
        out.theta[l] = F32::new(theta);
        out.r_low[l] = F32::new(r);
    }
    out
}

/// Adapts a `SONA v5.0` [`SparseErBank8Wire`] into a transition [`ErSparseBank8Wire`].
#[must_use]
pub(crate) fn v5_sparse_er_to_compat_er(src: &SparseErBank8Wire) -> ErSparseBank8Wire {
    let mut out = ErSparseBank8Wire::new_zeroed();
    for i in 0..8 {
        let d = clamp_finite_f32(src.delay_samples_48k[i].get(), 0.0, 1020.0, 0.0) as u16;
        let gl = clamp_finite_f32(src.gain_l_f32[i].get(), -16.0, 16.0, 0.0);
        let gr = clamp_finite_f32(src.gain_r_f32[i].get(), -16.0, 16.0, 0.0);
        out.tap_delay_48k[i] = U16::new(d);
        out.tap_gain_ll_fp16[i] = U16::new(f32_to_fp16(gl));
        out.tap_gain_lr_fp16[i] = U16::new(0);
        out.tap_gain_rl_fp16[i] = U16::new(0);
        out.tap_gain_rr_fp16[i] = U16::new(f32_to_fp16(gr));
    }
    out
}
