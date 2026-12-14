//! Continuous-time `SONA v5.0` Strip-Highway hydration (`44.1..384 kHz`), core-rate retiming,
//! reciprocal post-`S_3` modal gauge application, and `3 kHz` `z_stage[16]` / `W_ro_eff[28]` /
//! `g_strip` / `slots 10..=11` control latching (`ADR-0030`, `ref[arch.tiers.state-ram]`).
//!
//! Strictly `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`.

#![forbid(unsafe_code)]

use dnam_kernels::{
    KernelVec4, MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_W_P, MAX_LTV_OCT_WEIGHT, MAX_LTV_TPT_G,
    MAX_LTV_TPT_K_BASE, MAX_LTV_TPT_W_K, MAX_MIX_M_MS_COUPLE, MAX_PARALRU_R_F32, MAX_SHAPE_S_DRIVE,
    MAX_SHAPE_S_G_EVEN, MIN_TPT_G, MixMParams, SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP,
    SONA_V5_L4_READOUT_OFFSET, SONA_V5_L5_READOUT_OFFSET, SONA_V5_STAGES_L, SONA_V5_STAGES_M,
    StripParamsV5, prewarp_tan_pi_f_over_fs_f32,
};

use crate::bin::{STRIP_POST_S3_MODAL_BIQUADS, SonaV5AtomicStripWire};
use crate::control::bus::laws::{eval_highway_intertier_gain_mod, eval_highway_vt_return_mod};
use crate::control::gra::{GRA_Z_HEAD_DIM, GRA_Z_STAGE_DIM};
use crate::math::{
    MathBackend, clamp_finite_f32, exp_f64, exp2_signed_oct_f32, f32_to_fp16, fp16_to_f32,
    powf_f64, rcp_nr6_f64,
};

use super::AtomicStripParamsHot;

/// Cold per-strip continuous-time bases, reciprocal post-`S_3` modal gauge factors, `z_stage[16]`
/// modulation weights, `W_ro_head[8][2][28]`, and gated Cells `1..3` VCA parameters stored in
/// `SonaColdTail`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripColdMeta {
    /// Base continuous-time `log2(fc_hz)` across `L_0..L_5` (`[6][4]`).
    pub base_l_log2_fc_hz: [[f32; 4]; SONA_V5_STAGES_L],
    /// Base continuous-time cutoffs `fc_hz` (`2^{log2_fc_hz}`) across `L_0..L_5` (`[6][4]`).
    pub base_l_fc_hz: [[f32; 4]; SONA_V5_STAGES_L],
    /// Base `L_0..L_5` passive damping `k` (`[6][4]`).
    pub base_l_k: [[f32; 4]; SONA_V5_STAGES_L],
    /// Base `D_0..D_3` continuous-time decay rates `tau_inv_hz >= 0.0` (`[4][4]`).
    pub base_d_tau_inv_hz: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Base `D_0..D_3` dynamic bias `b_dyn` (`[4][4]`).
    pub base_d_b_dyn: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Base `S_0..S_3` pre-drive (`[4][4]`).
    pub base_s_drive: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Reciprocal post-`S_3` `[L_4(0..4), L_5(0..4)]` modal excitation gauge factors (`[1.0; 8]`).
    pub post_s3_b_modal: [f32; STRIP_POST_S3_MODAL_BIQUADS],
    /// Base `binary32` linear readout `W_ro_lr[2][28]`.
    pub base_w_ro_lr: [[f32; SONA_V5_FEATURES_PER_STRIP]; 2],
    /// Cold `fp16` `z_stage` cutoff octave modulation weights (`[6][4]`).
    pub z_stage_l_g_fp16: [[u16; 4]; SONA_V5_STAGES_L],
    /// Cold `fp16` `z_stage` damping modulation weights (`[6][4]`).
    pub z_stage_l_k_fp16: [[u16; 4]; SONA_V5_STAGES_L],
    /// Cold `fp16` `z_stage` drive modulation weights (`[4][4]`).
    pub z_stage_s_drive_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Cold `fp16` `z_stage` bias modulation weights (`[4][4]`).
    pub z_stage_d_bias_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Cold `fp16` unified head readout basis `W_ro_head[8][2][28]`.
    pub w_ro_head_fp16: [[[u16; SONA_V5_FEATURES_PER_STRIP]; 2]; GRA_Z_HEAD_DIM],
    /// Cold `fp16` `UnifiedLogKneeVca` for Cells `1..3` (`[cell-1][5 params][4 lanes]`).
    pub cells_vca_1_to_3: [[[u16; 4]; 5]; 3],
    /// `true` iff all 5 `M` stages (`M_0..M_4`) have zero stereo coupling `ms_couple == 0.0`.
    pub m_mono_eligible: bool,
}

impl Default for StripColdMeta {
    fn default() -> Self {
        Self::identity_silent()
    }
}

impl StripColdMeta {
    /// Zero-output identity cold metadata matching [`AtomicStripParamsHot::identity_silent`].
    #[must_use]
    pub fn identity_silent() -> Self {
        let one = f32_to_fp16(1.0);
        Self {
            base_l_log2_fc_hz: [[3.0 * core::f32::consts::LOG2_10; 4]; SONA_V5_STAGES_L],
            base_l_fc_hz: [[1_000.0; 4]; SONA_V5_STAGES_L],
            base_l_k: [[core::f32::consts::FRAC_1_SQRT_2; 4]; SONA_V5_STAGES_L],
            base_d_tau_inv_hz: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_d_b_dyn: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_s_drive: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            post_s3_b_modal: [1.0; STRIP_POST_S3_MODAL_BIQUADS],
            base_w_ro_lr: [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2],
            z_stage_l_g_fp16: [[0; 4]; SONA_V5_STAGES_L],
            z_stage_l_k_fp16: [[0; 4]; SONA_V5_STAGES_L],
            z_stage_s_drive_fp16: [[0; 4]; SONA_V5_CELLS_PER_STRIP],
            z_stage_d_bias_fp16: [[0; 4]; SONA_V5_CELLS_PER_STRIP],
            w_ro_head_fp16: [[[0; SONA_V5_FEATURES_PER_STRIP]; 2]; GRA_Z_HEAD_DIM],
            cells_vca_1_to_3: [[[0; 4], [one; 4], [0; 4], [0; 4], [0; 4]]; 3],
            m_mono_eligible: true,
        }
    }
}

#[inline]
fn prewarp_fc_at_core_rate(fc_hz: f32, f_s_core_hz: f64, inv_f_s_core: f64) -> f32 {
    let max_fc = (0.48 * f_s_core_hz) as f32;
    let fc_c = clamp_finite_f32(fc_hz, 10.0, max_fc.max(10.0), 1_000.0);
    prewarp_tan_pi_f_over_fs_f32((f64::from(fc_c) * inv_f_s_core) as f32)
        .clamp(MIN_TPT_G, MAX_LTV_TPT_G)
}

#[inline]
fn hydrate_d_pole_zoh(tau_inv_hz: f32, inv_f_s_core: f64) -> f32 {
    let rate = clamp_finite_f32(tau_inv_hz, 0.0, 1.0e6, 0.0);
    if rate <= 0.0 {
        return 0.0;
    }
    let p = exp_f64(-f64::from(rate) * inv_f_s_core) as f32;
    clamp_finite_f32(p, 0.0, MAX_PARALRU_R_F32, 0.0)
}

#[inline]
fn is_w_ro_stereo_identical(w_ro: &[[f32; SONA_V5_FEATURES_PER_STRIP]; 2]) -> bool {
    let mut f = 0_usize;
    while f < SONA_V5_FEATURES_PER_STRIP {
        if w_ro[0][f].to_bits() != w_ro[1][f].to_bits() {
            return false;
        }
        f += 1;
    }
    true
}

#[inline(always)]
fn post_s3_modal_scale_for_feature(
    b_modal: &[f32; STRIP_POST_S3_MODAL_BIQUADS],
    feat: usize,
) -> f32 {
    if feat < SONA_V5_L4_READOUT_OFFSET {
        1.0
    } else if feat < SONA_V5_L5_READOUT_OFFSET {
        b_modal[(feat - SONA_V5_L4_READOUT_OFFSET) & 3]
    } else {
        b_modal[4 + ((feat - SONA_V5_L5_READOUT_OFFSET) & 3)]
    }
}

#[inline]
fn apply_post_s3_b_modal_to_w_ro(
    w_ro: &mut [[f32; SONA_V5_FEATURES_PER_STRIP]; 2],
    b_modal: &[f32; STRIP_POST_S3_MODAL_BIQUADS],
) {
    if b_modal.iter().all(|&b| b.to_bits() == 1.0_f32.to_bits()) {
        return;
    }
    for ch in 0..2 {
        for f in SONA_V5_L4_READOUT_OFFSET..SONA_V5_FEATURES_PER_STRIP {
            let scale = post_s3_modal_scale_for_feature(b_modal, f);
            w_ro[ch][f] = clamp_finite_f32(w_ro[ch][f] * scale, -64.0, 64.0, 0.0);
        }
    }
}

/// Hydrates a [`SonaV5AtomicStripWire`] into L1D [`AtomicStripParamsHot`] (`1,264 B`) and cold
/// [`StripColdMeta`] at continuous-time core rate `f_s_core_hz` (`44.1..384 kHz`, `0 FDIV`).
#[must_use]
pub fn hydrate_strip_from_wire(
    wire: &SonaV5AtomicStripWire,
    f_s_core_hz: f64,
) -> (AtomicStripParamsHot, StripColdMeta) {
    let fs = if f_s_core_hz.is_finite() && f_s_core_hz >= 44_100.0 {
        f_s_core_hz
    } else {
        96_000.0
    };
    let inv_fs = rcp_nr6_f64(fs);
    let mut hot = AtomicStripParamsHot::identity_silent();
    let mut cold = StripColdMeta::identity_silent();

    let mut hwy_nonzero = false;
    let mut vt_nonzero = false;
    for l in 0..4 {
        hot.w_in_mid_fp16[l] = wire.w_in_mid_fp16[l].get();
        hot.w_in_side_fp16[l] = wire.w_in_side_fp16[l].get();
        hot.w_hwy_mid_fp16[l] = wire.w_hwy_mid_fp16[l].get();
        hot.w_hwy_side_fp16[l] = wire.w_hwy_side_fp16[l].get();
        hot.w_vt_mid_fp16[l] = wire.w_vt_mid_fp16[l].get();
        hot.w_vt_side_fp16[l] = wire.w_vt_side_fp16[l].get();
        if (hot.w_hwy_mid_fp16[l] & 0x7FFF) != 0 || (hot.w_hwy_side_fp16[l] & 0x7FFF) != 0 {
            hwy_nonzero = true;
        }
        if (hot.w_vt_mid_fp16[l] & 0x7FFF) != 0 || (hot.w_vt_side_fp16[l] & 0x7FFF) != 0 {
            vt_nonzero = true;
        }
    }
    hot.hwy_active = u8::from(hwy_nonzero);
    hot.vt_active = u8::from(vt_nonzero);

    for s in 0..SONA_V5_STAGES_L {
        let lw = &wire.stages_l[s];
        for l in 0..4 {
            let log2_fc = clamp_finite_f32(
                lw.log2_fc_hz[l].get(),
                core::f32::consts::LOG2_10,
                18.0,
                3.0 * core::f32::consts::LOG2_10,
            );
            let fc_hz = powf_f64(2.0, f64::from(log2_fc)) as f32;
            cold.base_l_log2_fc_hz[s][l] = log2_fc;
            cold.base_l_fc_hz[s][l] = fc_hz;
            hot.l_g_host[s][l] = prewarp_fc_at_core_rate(fc_hz, fs, inv_fs);

            let k = clamp_finite_f32(
                fp16_to_f32(lw.k_fp16[l].get()),
                0.01,
                MAX_LTV_TPT_K_BASE,
                core::f32::consts::FRAC_1_SQRT_2,
            );
            cold.base_l_k[s][l] = k;
            hot.l_k_fp16[s][l] = f32_to_fp16(k);
            hot.l_p_w_g_fp16[s][l] = f32_to_fp16(clamp_finite_f32(
                fp16_to_f32(lw.p_w_g_fp16[l].get()),
                -MAX_LTV_OCT_WEIGHT,
                MAX_LTV_OCT_WEIGHT,
                0.0,
            ));
            if s < 5 {
                hot.l_tone_fp16[s][0][l] = lw.c_lp_fp16[l].get();
                hot.l_tone_fp16[s][1][l] = lw.c_bp_fp16[l].get();
                hot.l_tone_fp16[s][2][l] = lw.c_u_fp16[l].get();
            }
            if s >= 1 {
                hot.l_env_w_g_fp16[s - 1][l] = f32_to_fp16(clamp_finite_f32(
                    fp16_to_f32(lw.env_w_g_fp16[l].get()),
                    -MAX_LTV_OCT_WEIGHT,
                    MAX_LTV_OCT_WEIGHT,
                    0.0,
                ));
                hot.l_env_w_k_fp16[s - 1][l] = f32_to_fp16(clamp_finite_f32(
                    fp16_to_f32(lw.env_w_k_fp16[l].get()),
                    0.0,
                    MAX_LTV_TPT_W_K,
                    0.0,
                ));
            }
            cold.z_stage_l_g_fp16[s][l] = wire.z_stage_l_g_fp16[s][l].get();
            cold.z_stage_l_k_fp16[s][l] = wire.z_stage_l_k_fp16[s][l].get();
        }
    }

    let mut m_mono = true;
    for ms in 0..SONA_V5_STAGES_M {
        let mw = &wire.stages_m[ms];
        let mut raw_cols = [[0.0_f32; 4]; 4];
        for col in 0..4 {
            for row in 0..4 {
                raw_cols[col][row] = fp16_to_f32(mw.cols_fp16[col][row].get());
            }
        }
        let ms_raw = clamp_finite_f32(
            fp16_to_f32(mw.ms_couple_fp16.get()),
            0.0,
            MAX_MIX_M_MS_COUPLE,
            0.0,
        );
        let proj = MixMParams::from_cols_contractive(raw_cols, ms_raw);
        for col in 0..4 {
            for row in 0..4 {
                hot.m_cols_fp16[ms][col][row] = f32_to_fp16(proj.cols[col][row]);
            }
        }
        hot.m_ms_couple_fp16[ms] = f32_to_fp16(proj.ms_couple);
        if proj.ms_couple != 0.0 {
            m_mono = false;
        }
    }

    let mut vca_mask = 0_u8;
    let mut lin_mask = 0_u8;
    let mut rect_masks = 0_u16;

    for c in 0..SONA_V5_CELLS_PER_STRIP {
        let dw = &wire.stages_d[c];
        let mut cell_vca_active = false;
        let mut vca_pack = [[0_u16; 4]; 5];
        for l in 0..4 {
            let tau_rel = clamp_finite_f32(dw.tau_rel_inv_hz[l].get(), 0.0, 1.0e6, 0.0);
            let tau_atk = clamp_finite_f32(dw.tau_atk_inv_hz[l].get(), 0.0, 1.0e6, 0.0);
            let tau_eff = if tau_rel > 0.0 { tau_rel } else { tau_atk };
            cold.base_d_tau_inv_hz[c][l] = tau_eff;
            hot.d_alpha[c][l] = hydrate_d_pole_zoh(tau_eff, inv_fs);

            hot.d_beta_signed_fp16[c][l] = f32_to_fp16(clamp_finite_f32(
                fp16_to_f32(dw.beta_signed_fp16[l].get()),
                -MAX_DYN_D_BETA,
                MAX_DYN_D_BETA,
                0.0,
            ));
            hot.d_beta_rect_fp16[c][l] = f32_to_fp16(clamp_finite_f32(
                fp16_to_f32(dw.beta_rect_fp16[l].get()),
                0.0,
                MAX_DYN_D_BETA,
                0.0,
            ));
            hot.d_stereo_link_fp16[c][l] = f32_to_fp16(clamp_finite_f32(
                fp16_to_f32(dw.stereo_link_fp16[l].get()),
                0.0,
                1.0,
                0.0,
            ));
            hot.d_w_p_fp16[c][l] = f32_to_fp16(clamp_finite_f32(
                fp16_to_f32(dw.w_p_fp16[l].get()),
                -MAX_DYN_D_W_P,
                MAX_DYN_D_W_P,
                0.0,
            ));
            let b_dyn = clamp_finite_f32(
                fp16_to_f32(dw.b_dyn_fp16[l].get()),
                -MAX_DYN_D_B_DYN,
                MAX_DYN_D_B_DYN,
                0.0,
            );
            cold.base_d_b_dyn[c][l] = b_dyn;
            hot.d_b_dyn_fp16[c][l] = f32_to_fp16(b_dyn);

            vca_pack[0][l] = dw.vca_theta_lin_fp16[l].get();
            vca_pack[1][l] = dw.vca_c_knee_fp16[l].get();
            vca_pack[2][l] = dw.vca_l_scale_fp16[l].get();
            vca_pack[3][l] = dw.vca_slope_fp16[l].get();
            vca_pack[4][l] = dw.vca_b_makeup_fp16[l].get();
            if fp16_to_f32(vca_pack[3][l]) != 0.0 || fp16_to_f32(vca_pack[4][l]) != 0.0 {
                cell_vca_active = true;
            }
            cold.z_stage_d_bias_fp16[c][l] = wire.z_stage_d_bias_fp16[c][l].get();
        }
        if cell_vca_active {
            vca_mask |= 1 << c;
        }
        if c == 0 {
            hot.d0_vca_inline_fp16 = vca_pack;
        } else {
            cold.cells_vca_1_to_3[c - 1] = vca_pack;
        }

        let sw = &wire.stages_s[c];
        let mut all_lin = true;
        for l in 0..4 {
            let drv = clamp_finite_f32(
                fp16_to_f32(sw.drive_fp16[l].get()),
                0.0,
                MAX_SHAPE_S_DRIVE,
                0.0,
            );
            cold.base_s_drive[c][l] = drv;
            hot.s_drive_fp16[c][l] = f32_to_fp16(drv);
            hot.s_g_even_fp16[c][l] = f32_to_fp16(clamp_finite_f32(
                fp16_to_f32(sw.g_even_fp16[l].get()),
                -MAX_SHAPE_S_G_EVEN,
                MAX_SHAPE_S_G_EVEN,
                0.0,
            ));
            hot.s_wf_mix_fp16[c][l] = f32_to_fp16(clamp_finite_f32(
                fp16_to_f32(sw.wf_mix_fp16[l].get()),
                0.0,
                1.0,
                0.0,
            ));
            let lm = clamp_finite_f32(fp16_to_f32(sw.lin_mix_fp16[l].get()), 0.0, 1.0, 1.0);
            hot.s_lin_mix_fp16[c][l] = f32_to_fp16(lm);
            if lm < 1.0 {
                all_lin = false;
            }
            cold.z_stage_s_drive_fp16[c][l] = wire.z_stage_s_drive_fp16[c][l].get();
        }
        if all_lin {
            lin_mask |= 1 << c;
        }
        rect_masks |= (sw.rect_sign_mask.get() & 0x000F) << (c * 4);
    }

    for m in 0..STRIP_POST_S3_MODAL_BIQUADS {
        let b_raw = wire.post_s3_b_modal_f32[m].get();
        cold.post_s3_b_modal[m] = if b_raw == 0.0 {
            1.0
        } else {
            clamp_finite_f32(b_raw, 0.0625, 16.0, 1.0)
        };
    }

    for ch in 0..2 {
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            let v = clamp_finite_f32(wire.w_ro_lr_f32[ch][f].get(), -64.0, 64.0, 0.0);
            cold.base_w_ro_lr[ch][f] = v;
            hot.w_ro_eff[ch][f] = v;
        }
    }
    apply_post_s3_b_modal_to_w_ro(&mut hot.w_ro_eff, &cold.post_s3_b_modal);

    for k in 0..GRA_Z_HEAD_DIM {
        for ch in 0..2 {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                cold.w_ro_head_fp16[k][ch][f] = wire.w_ro_head_fp16[k][ch][f].get();
            }
        }
    }

    cold.m_mono_eligible = m_mono;
    hot.vca_active_mask = vca_mask;
    hot.lin_bypass_mask = lin_mask;
    hot.rect_sign_masks = rect_masks;
    hot.mono_eligible = u8::from(m_mono && is_w_ro_stereo_identical(&hot.w_ro_eff));

    (hot, cold)
}

/// Retimes continuous-time `L_0..L_5` tangent gains and `D_0..D_3` ZOH poles on host sample-rate
/// or render-mode change (`44.1..384 kHz`, `0 FDIV`, zero allocation).
pub fn retime_strip_core_rate(
    hot: &mut AtomicStripParamsHot,
    cold: &StripColdMeta,
    f_s_core_hz: f64,
) {
    let fs = if f_s_core_hz.is_finite() && f_s_core_hz >= 44_100.0 {
        f_s_core_hz
    } else {
        96_000.0
    };
    let inv_fs = rcp_nr6_f64(fs);
    for s in 0..SONA_V5_STAGES_L {
        for l in 0..4 {
            hot.l_g_host[s][l] = prewarp_fc_at_core_rate(cold.base_l_fc_hz[s][l], fs, inv_fs);
        }
    }
    for c in 0..SONA_V5_CELLS_PER_STRIP {
        for l in 0..4 {
            hot.d_alpha[c][l] = hydrate_d_pole_zoh(cold.base_d_tau_inv_hz[c][l], inv_fs);
        }
    }
}

/// Sub-group dirty mask for selective `4`-frame / `3 kHz` strip control latching (`0-ULP` parity
/// with full [`apply_strip_ctrl_latch`] + [`AtomicStripParamsHot::decode_to_kernel_params`]).
#[derive(Copy, Clone, Debug)]
pub struct StripLatchDirtyMask {
    pub l_g_dirty: bool,
    pub l_k_dirty: bool,
    pub sd_dirty: bool,
    pub ro_dirty: bool,
    pub hwy_vt_dirty: bool,
    pub gs_dirty: bool,
}

impl StripLatchDirtyMask {
    /// Marks every strip control sub-group dirty (initial latch or full update).
    pub const ALL: Self = Self {
        l_g_dirty: true,
        l_k_dirty: true,
        sd_dirty: true,
        ro_dirty: true,
        hwy_vt_dirty: true,
        gs_dirty: true,
    };
}

/// Selectively updates changed fields on `hot` and pre-decoded `decoded` in place without copying
/// `StripColdMeta` or re-unpacking unchanged `fp16` vectors (`0-ULP` bit-identical to full latch +
/// `decode_to_kernel_params`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_strip_ctrl_latch_cached<B: MathBackend>(
    hot: &mut AtomicStripParamsHot,
    decoded: &mut StripParamsV5<B::Vec4>,
    cold: &StripColdMeta,
    stage_t: &[f32; 32],
    z_stage: &[f32; GRA_Z_STAGE_DIM],
    z_head: &[f32; GRA_Z_HEAD_DIM],
    g_strip: f32,
    f_s_core_hz: f64,
    mask: StripLatchDirtyMask,
) {
    if mask.gs_dirty {
        let gs = clamp_finite_f32(g_strip, 0.0, 4.0, 1.0);
        hot.g_strip = gs;
        decoded.g_strip = gs;
    }
    if mask.hwy_vt_dirty {
        hot.g_hwy_scale = eval_highway_intertier_gain_mod(stage_t[10]);
        hot.g_vt_scale = eval_highway_vt_return_mod(stage_t[11]);
        let hwy_s = <B::Vec4 as KernelVec4>::splat(hot.g_hwy_scale);
        let vt_s = <B::Vec4 as KernelVec4>::splat(hot.g_vt_scale);
        decoded.w_hwy_mid = B::fp16x4_to_vec4(&hot.w_hwy_mid_fp16).mul(hwy_s);
        decoded.w_hwy_side = B::fp16x4_to_vec4(&hot.w_hwy_side_fp16).mul(hwy_s);
        decoded.w_vt_mid = B::fp16x4_to_vec4(&hot.w_vt_mid_fp16).mul(vt_s);
        decoded.w_vt_side = B::fp16x4_to_vec4(&hot.w_vt_side_fp16).mul(vt_s);
    }

    if mask.l_g_dirty || mask.l_k_dirty {
        let inv_fs = rcp_nr6_f64(f_s_core_hz.max(44_100.0));
        let t_svf_g = stage_t[0];
        let t_svf_k = stage_t[1];
        for s in 0..SONA_V5_STAGES_L {
            let cell_base = if s < 4 { s * 4 } else { 12 };
            if mask.l_g_dirty {
                for l in 0..4 {
                    let z_val = z_stage[cell_base + l];
                    let g_oct = clamp_finite_f32(
                        t_svf_g + fp16_to_f32(cold.z_stage_l_g_fp16[s][l]) * z_val,
                        -4.0,
                        4.0,
                        0.0,
                    );
                    let fc_eff = if g_oct == 0.0 {
                        cold.base_l_fc_hz[s][l]
                    } else {
                        cold.base_l_fc_hz[s][l] * exp2_signed_oct_f32(g_oct)
                    };
                    hot.l_g_host[s][l] = prewarp_fc_at_core_rate(fc_eff, f_s_core_hz, inv_fs);
                }
                let gv = <B::Vec4 as KernelVec4>::load(&hot.l_g_host[s]);
                match s {
                    0..=3 => decoded.cells[s].l.g_base = gv,
                    4 => decoded.l4.g_base = gv,
                    _ => decoded.l5.g_base = gv,
                }
            }
            if mask.l_k_dirty {
                for l in 0..4 {
                    let z_val = z_stage[cell_base + l];
                    let k_delta = clamp_finite_f32(
                        t_svf_k + fp16_to_f32(cold.z_stage_l_k_fp16[s][l]) * z_val,
                        -0.8,
                        2.0,
                        0.0,
                    );
                    let k_eff = (cold.base_l_k[s][l] + k_delta).clamp(0.01, MAX_LTV_TPT_K_BASE);
                    hot.l_k_fp16[s][l] = f32_to_fp16(k_eff);
                }
                let kv = B::fp16x4_to_vec4(&hot.l_k_fp16[s]);
                match s {
                    0..=3 => decoded.cells[s].l.k_base = kv,
                    4 => decoded.l4.k_base = kv,
                    _ => decoded.l5.k_base = kv,
                }
            }
        }
    }

    if mask.sd_dirty {
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            let t_drv = stage_t[2 + c];
            let t_bias = stage_t[6 + c];
            for l in 0..4 {
                let z_val = z_stage[c * 4 + l];
                let drv_oct = clamp_finite_f32(
                    t_drv + fp16_to_f32(cold.z_stage_s_drive_fp16[c][l]) * z_val,
                    -4.0,
                    4.0,
                    0.0,
                );
                let drv_eff = if drv_oct == 0.0 {
                    cold.base_s_drive[c][l]
                } else {
                    (cold.base_s_drive[c][l] * exp2_signed_oct_f32(drv_oct))
                        .clamp(0.0, MAX_SHAPE_S_DRIVE)
                };
                hot.s_drive_fp16[c][l] = f32_to_fp16(drv_eff);

                let bias_eff = (cold.base_d_b_dyn[c][l]
                    + t_bias
                    + fp16_to_f32(cold.z_stage_d_bias_fp16[c][l]) * z_val)
                    .clamp(-MAX_DYN_D_B_DYN, MAX_DYN_D_B_DYN);
                hot.d_b_dyn_fp16[c][l] = f32_to_fp16(bias_eff);
            }
            decoded.cells[c].s.drive = B::fp16x4_to_vec4(&hot.s_drive_fp16[c]);
            decoded.cells[c].d.b_dyn = B::fp16x4_to_vec4(&hot.d_b_dyn_fp16[c]);
        }
    }

    if mask.ro_dirty {
        let z_head_nonzero = z_head.iter().any(|&v| v != 0.0);
        if !z_head_nonzero {
            hot.w_ro_eff = cold.base_w_ro_lr;
        } else {
            for ch in 0..2 {
                for f in 0..SONA_V5_FEATURES_PER_STRIP {
                    let mut acc = cold.base_w_ro_lr[ch][f];
                    for k in 0..GRA_Z_HEAD_DIM {
                        let zk = z_head[k];
                        if zk != 0.0 {
                            acc += zk * fp16_to_f32(cold.w_ro_head_fp16[k][ch][f]);
                        }
                    }
                    hot.w_ro_eff[ch][f] = clamp_finite_f32(acc, -64.0, 64.0, 0.0);
                }
            }
        }
        apply_post_s3_b_modal_to_w_ro(&mut hot.w_ro_eff, &cold.post_s3_b_modal);
        hot.mono_eligible =
            u8::from(cold.m_mono_eligible && is_w_ro_stereo_identical(&hot.w_ro_eff));
        decoded.w_ro = hot.w_ro_eff;
    }
}

/// Applies `3 kHz` / `4`-frame latched `ControlBus` targets (`stage_targets[32]`, `z_stage[16]`,
/// unrotated `z_head[8]`, and `g_strip`) onto `hot` (`0 FDIV`, exact `StarCenter` identity).
#[inline]
pub fn apply_strip_ctrl_latch(
    hot: &mut AtomicStripParamsHot,
    cold: &StripColdMeta,
    stage_t: &[f32; 32],
    z_stage: &[f32; GRA_Z_STAGE_DIM],
    z_head: &[f32; GRA_Z_HEAD_DIM],
    g_strip: f32,
    f_s_core_hz: f64,
) {
    hot.g_strip = clamp_finite_f32(g_strip, 0.0, 4.0, 1.0);
    hot.g_hwy_scale = eval_highway_intertier_gain_mod(stage_t[10]);
    hot.g_vt_scale = eval_highway_vt_return_mod(stage_t[11]);

    let inv_fs = rcp_nr6_f64(f_s_core_hz.max(44_100.0));
    let t_svf_g = stage_t[0];
    let t_svf_k = stage_t[1];

    for s in 0..SONA_V5_STAGES_L {
        let cell_base = if s < 4 { s * 4 } else { 12 };
        for l in 0..4 {
            let z_val = z_stage[cell_base + l];
            let g_oct = clamp_finite_f32(
                t_svf_g + fp16_to_f32(cold.z_stage_l_g_fp16[s][l]) * z_val,
                -4.0,
                4.0,
                0.0,
            );
            let fc_eff = if g_oct == 0.0 {
                cold.base_l_fc_hz[s][l]
            } else {
                cold.base_l_fc_hz[s][l] * exp2_signed_oct_f32(g_oct)
            };
            hot.l_g_host[s][l] = prewarp_fc_at_core_rate(fc_eff, f_s_core_hz, inv_fs);

            let k_delta = clamp_finite_f32(
                t_svf_k + fp16_to_f32(cold.z_stage_l_k_fp16[s][l]) * z_val,
                -0.8,
                2.0,
                0.0,
            );
            let k_eff = (cold.base_l_k[s][l] + k_delta).clamp(0.01, MAX_LTV_TPT_K_BASE);
            hot.l_k_fp16[s][l] = f32_to_fp16(k_eff);
        }
    }

    for c in 0..SONA_V5_CELLS_PER_STRIP {
        let t_drv = stage_t[2 + c];
        let t_bias = stage_t[6 + c];
        for l in 0..4 {
            let z_val = z_stage[c * 4 + l];
            let drv_oct = clamp_finite_f32(
                t_drv + fp16_to_f32(cold.z_stage_s_drive_fp16[c][l]) * z_val,
                -4.0,
                4.0,
                0.0,
            );
            let drv_eff = if drv_oct == 0.0 {
                cold.base_s_drive[c][l]
            } else {
                (cold.base_s_drive[c][l] * exp2_signed_oct_f32(drv_oct))
                    .clamp(0.0, MAX_SHAPE_S_DRIVE)
            };
            hot.s_drive_fp16[c][l] = f32_to_fp16(drv_eff);

            let bias_eff = (cold.base_d_b_dyn[c][l]
                + t_bias
                + fp16_to_f32(cold.z_stage_d_bias_fp16[c][l]) * z_val)
                .clamp(-MAX_DYN_D_B_DYN, MAX_DYN_D_B_DYN);
            hot.d_b_dyn_fp16[c][l] = f32_to_fp16(bias_eff);
        }
    }

    let z_head_nonzero = z_head.iter().any(|&v| v != 0.0);
    if !z_head_nonzero {
        hot.w_ro_eff = cold.base_w_ro_lr;
    } else {
        for ch in 0..2 {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                let mut acc = cold.base_w_ro_lr[ch][f];
                for k in 0..GRA_Z_HEAD_DIM {
                    let zk = z_head[k];
                    if zk != 0.0 {
                        acc += zk * fp16_to_f32(cold.w_ro_head_fp16[k][ch][f]);
                    }
                }
                hot.w_ro_eff[ch][f] = clamp_finite_f32(acc, -64.0, 64.0, 0.0);
            }
        }
    }
    apply_post_s3_b_modal_to_w_ro(&mut hot.w_ro_eff, &cold.post_s3_b_modal);
    hot.mono_eligible = u8::from(cold.m_mono_eligible && is_w_ro_stereo_identical(&hot.w_ro_eff));
}
