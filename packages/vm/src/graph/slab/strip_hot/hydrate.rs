//! Continuous-time `SONA v5.0` Strip-Highway hydration (`44.1..384 kHz`), core-rate retiming,
//! reciprocal post-`S_3` modal gauge application, and unaliased `3 kHz` `AFARS` physical-target +
//! dense `SO(8)`-closed `W_ro_head[8][2][28]` control latching (`ADR-0030`,
//! `ref[arch.tiers.state-ram]`, `ref[dsp.ctrl.dispatch.modulation-laws]`).
//!
//! Strictly `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`.

#![forbid(unsafe_code)]

mod targets;

pub use targets::{
    apply_strip_ctrl_latch, apply_strip_d_target_cached, apply_strip_d_tau_cached,
    apply_strip_gain_and_highway_cached, apply_strip_l_target_cached, apply_strip_s_target_cached,
    apply_strip_z_head_cached,
};

use dnam_kernels::{
    MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_W_P, MAX_LTV_OCT_WEIGHT, MAX_LTV_TPT_G,
    MAX_LTV_TPT_K_BASE, MAX_LTV_TPT_W_K, MAX_MIX_M_MS_COUPLE, MAX_PARALRU_R_F32, MAX_SHAPE_S_DRIVE,
    MAX_SHAPE_S_G_EVEN, MAX_SHAPE_S_HYST_ETA, MAX_SHAPE_S_HYST_RHO, MIN_SHAPE_S_ACTIVE_HYST_RHO,
    MIN_TPT_G, MixMParams, SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP,
    SONA_V5_L4_READOUT_OFFSET, SONA_V5_L5_READOUT_OFFSET, SONA_V5_STAGES_L, SONA_V5_STAGES_M,
    prewarp_tan_pi_f_over_fs_f32,
};

use crate::bin::{AFARS_Z_HEAD_DIM, STRIP_POST_S3_MODAL_BIQUADS, SonaV5AtomicStripWire};
use crate::math::{clamp_finite_f32, exp_f64, f32_to_fp16, fp16_to_f32, powf_f64, rcp_nr6_f64};

use super::AtomicStripParamsHot;

/// Cold per-strip continuous-time immutable bases, reciprocal post-`S_3` modal gauge factors,
/// `W_ro_head[8][2][28]`, effective `L_0..L_5` log2 cutoffs, and gated Cells `1..3` VCA
/// parameters stored in `SonaColdTail` (`+0 B` in `4,032 B` `SonaLiteHotPrefixV5`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripColdMeta {
    /// Immutable base continuous-time `log2(fc_hz)` across `L_0..L_5` (`[6][4]`).
    pub base_l_log2_fc_hz: [[f32; 4]; SONA_V5_STAGES_L],
    /// Effective modulated `log2(fc_hz)` across `L_0..L_5` (`[6][4]`) for `DNPR` `modal_poles_q8`.
    pub eff_l_log2_fc_hz: [[f32; 4]; SONA_V5_STAGES_L],
    /// Immutable base continuous-time cutoffs `fc_hz` (`2^{log2_fc_hz}`) across `L_0..L_5`.
    pub base_l_fc_hz: [[f32; 4]; SONA_V5_STAGES_L],
    /// Immutable base `L_0..L_5` passive damping `k` (`[6][4]`).
    pub base_l_k: [[f32; 4]; SONA_V5_STAGES_L],
    /// Immutable base `L_0..L_4` folded tone taps `[c_lp, c_bp, c_u]` (`[5][3][4]`).
    pub base_l_tone: [[[f32; 4]; 3]; 5],
    /// Immutable base `L_1..L_5` causal envelope cutoff weights `env_w_g` (`[5][4]`).
    pub base_l_env_w_g: [[f32; 4]; 5],
    /// Immutable base `L_1..L_5` causal envelope damping weights `env_w_k` (`[5][4]`).
    pub base_l_env_w_k: [[f32; 4]; 5],
    /// Immutable base `L_0..L_5` pooled `P` cutoff weights `p_w_g` (`[6][4]`).
    pub base_l_p_w_g: [[f32; 4]; SONA_V5_STAGES_L],
    /// Immutable base `D_0..D_3` continuous-time attack decay rates `tau_atk_inv_hz >= 0.0`.
    pub base_d_tau_atk_inv_hz: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Immutable base `D_0..D_3` continuous-time release decay rates `tau_rel_inv_hz >= 0.0`.
    pub base_d_tau_rel_inv_hz: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Immutable base `D_0..D_3` effective decay rates `tau_eff_inv_hz` (`rel` else `atk`).
    pub base_d_tau_inv_hz: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Cached unmodulated release ZOH poles at current `f_s_core` (`0-ULP` `DefaultOrigin` identity).
    pub base_d_alpha: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Cached unmodulated attack ZOH poles at current `f_s_core` (`0-ULP` `DefaultOrigin` identity).
    pub base_d_alpha_atk: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Cached unmodulated asymmetric delta `max(alpha_rel - alpha_atk, 0.0)`.
    pub base_d_delta_alpha: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Effective `3 kHz`-modulated asymmetric delta `max(alpha_rel - alpha_atk, 0.0)`.
    pub eff_d_delta_alpha: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Immutable base `D_0..D_3` signed detector gain `beta_signed`.
    pub base_d_beta_signed: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Immutable base `D_0..D_3` rectified detector gain `beta_rect`.
    pub base_d_beta_rect: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Immutable base `D_0..D_3` stereo link blend `stereo_link`.
    pub base_d_stereo_link: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Immutable base `D_0..D_3` pooled `P` injection gain `w_p`.
    pub base_d_w_p: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Immutable base `D_0..D_3` dynamic bias `b_dyn`.
    pub base_d_b_dyn: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Immutable base `fp16` `UnifiedLogKneeVca` for Cells `0..4` (`[cell][5 params][4 lanes]`).
    pub base_d_vca_fp16: [[[u16; 4]; 5]; SONA_V5_CELLS_PER_STRIP],
    /// Immutable base `S_0..S_3` pre-drive (`[4][4]`).
    pub base_s_drive: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Immutable base `S_0..S_3` even harmonic asymmetry `g_even` (`[4][4]`).
    pub base_s_g_even: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Immutable base `S_0..S_3` wavefolder mix `wf_mix` (`[4][4]`).
    pub base_s_wf_mix: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Immutable base `S_0..S_3` linear bypass mix `lin_mix` (`[4][4]`).
    pub base_s_lin_mix: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Immutable base `S_0..S_3` demagnetized `Play-ADAA1` coercive half-width `rho` (`[4][4]`).
    pub base_s_hyst_rho: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Immutable base `S_0..S_3` demagnetized `Play-ADAA1` hysteresis blend `eta` (`[4][4]`).
    pub base_s_hyst_eta: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Continuous-time `25 ms` demagnetization pole `exp(-1 / (0.025 * f_s_core))` at current core rate.
    pub s_alpha_demag: f32,
    /// Reciprocal post-`S_3` `[L_4(0..4), L_5(0..4)]` modal excitation gauge factors (`[1.0; 8]`).
    pub post_s3_b_modal: [f32; STRIP_POST_S3_MODAL_BIQUADS],
    /// Immutable base `binary32` linear readout `W_ro_lr[2][28]`.
    pub base_w_ro_lr: [[f32; SONA_V5_FEATURES_PER_STRIP]; 2],
    /// Cold `fp16` unified head readout basis `W_ro_head[8][2][28]` (`SO(8)`-closed).
    pub w_ro_head_fp16: [[[u16; SONA_V5_FEATURES_PER_STRIP]; 2]; AFARS_Z_HEAD_DIM],
    /// Effective modulated cold `fp16` `UnifiedLogKneeVca` for Cells `1..3`.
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
        let default_vca = [[0; 4], [one; 4], [0; 4], [0; 4], [0; 4]];
        Self {
            base_l_log2_fc_hz: [[3.0 * core::f32::consts::LOG2_10; 4]; SONA_V5_STAGES_L],
            eff_l_log2_fc_hz: [[3.0 * core::f32::consts::LOG2_10; 4]; SONA_V5_STAGES_L],
            base_l_fc_hz: [[1_000.0; 4]; SONA_V5_STAGES_L],
            base_l_k: [[core::f32::consts::FRAC_1_SQRT_2; 4]; SONA_V5_STAGES_L],
            base_l_tone: [[[0.0; 4], [0.0; 4], [1.0; 4]]; 5],
            base_l_env_w_g: [[0.0; 4]; 5],
            base_l_env_w_k: [[0.0; 4]; 5],
            base_l_p_w_g: [[0.0; 4]; SONA_V5_STAGES_L],
            base_d_tau_atk_inv_hz: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_d_tau_rel_inv_hz: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_d_tau_inv_hz: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_d_alpha: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_d_alpha_atk: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_d_delta_alpha: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            eff_d_delta_alpha: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_d_beta_signed: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_d_beta_rect: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_d_stereo_link: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_d_w_p: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_d_b_dyn: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_d_vca_fp16: [default_vca; SONA_V5_CELLS_PER_STRIP],
            base_s_drive: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_s_g_even: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_s_wf_mix: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_s_lin_mix: [[1.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_s_hyst_rho: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_s_hyst_eta: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            s_alpha_demag: 0.0,
            post_s3_b_modal: [1.0; STRIP_POST_S3_MODAL_BIQUADS],
            base_w_ro_lr: [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2],
            w_ro_head_fp16: [[[0; SONA_V5_FEATURES_PER_STRIP]; 2]; AFARS_Z_HEAD_DIM],
            cells_vca_1_to_3: [default_vca; 3],
            m_mono_eligible: true,
        }
    }
}

#[inline]
pub(crate) fn prewarp_fc_at_core_rate(fc_hz: f32, f_s_core_hz: f64, inv_f_s_core: f64) -> f32 {
    let max_fc = (0.48 * f_s_core_hz) as f32;
    let fc_c = clamp_finite_f32(fc_hz, 10.0, max_fc.max(10.0), 1_000.0);
    prewarp_tan_pi_f_over_fs_f32((f64::from(fc_c) * inv_f_s_core) as f32)
        .clamp(MIN_TPT_G, MAX_LTV_TPT_G)
}

#[inline]
fn hydrate_d_pole_zoh_cold(tau_inv_hz: f32, inv_f_s_core: f64) -> f32 {
    let rate = clamp_finite_f32(tau_inv_hz, 0.0, 1.0e6, 0.0);
    if rate <= 0.0 {
        return 0.0;
    }
    let p = exp_f64(-f64::from(rate) * inv_f_s_core) as f32;
    clamp_finite_f32(p, 0.0, MAX_PARALRU_R_F32, 0.0)
}

#[inline]
fn hydrate_d_asym_poles_zoh_cold(tau_atk: f32, tau_rel: f32, inv_f_s_core: f64) -> (f32, f32, f32) {
    if tau_rel > 0.0 && tau_atk > 0.0 {
        let a_rel = hydrate_d_pole_zoh_cold(tau_rel, inv_f_s_core);
        let a_atk = hydrate_d_pole_zoh_cold(tau_atk, inv_f_s_core);
        (a_rel, a_atk, (a_rel - a_atk).max(0.0))
    } else {
        let tau_eff = if tau_rel > 0.0 { tau_rel } else { tau_atk };
        let a = hydrate_d_pole_zoh_cold(tau_eff, inv_f_s_core);
        (a, a, 0.0)
    }
}

/// Exact `25 ms` continuous-time demagnetization pole `exp(-40.0 / f_s_core)` (`0 FDIV`).
const DEMAG_RATE_HZ_F64: f64 = 1.0 / 0.025;

#[inline]
fn hydrate_s_alpha_demag_cold(inv_f_s_core: f64) -> f32 {
    let p = exp_f64(-DEMAG_RATE_HZ_F64 * inv_f_s_core) as f32;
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
            cold.eff_l_log2_fc_hz[s][l] = log2_fc;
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

            let p_wg = clamp_finite_f32(
                fp16_to_f32(lw.p_w_g_fp16[l].get()),
                -MAX_LTV_OCT_WEIGHT,
                MAX_LTV_OCT_WEIGHT,
                0.0,
            );
            cold.base_l_p_w_g[s][l] = p_wg;
            hot.l_p_w_g_fp16[s][l] = f32_to_fp16(p_wg);

            if s < 5 {
                let c_lp = clamp_finite_f32(fp16_to_f32(lw.c_lp_fp16[l].get()), -16.0, 16.0, 0.0);
                let c_bp = clamp_finite_f32(fp16_to_f32(lw.c_bp_fp16[l].get()), -16.0, 16.0, 0.0);
                let c_u = clamp_finite_f32(fp16_to_f32(lw.c_u_fp16[l].get()), -16.0, 16.0, 0.0);
                cold.base_l_tone[s][0][l] = c_lp;
                cold.base_l_tone[s][1][l] = c_bp;
                cold.base_l_tone[s][2][l] = c_u;
                hot.l_tone_fp16[s][0][l] = lw.c_lp_fp16[l].get();
                hot.l_tone_fp16[s][1][l] = lw.c_bp_fp16[l].get();
                hot.l_tone_fp16[s][2][l] = lw.c_u_fp16[l].get();
            }
            if s >= 1 {
                let e_wg = clamp_finite_f32(
                    fp16_to_f32(lw.env_w_g_fp16[l].get()),
                    -MAX_LTV_OCT_WEIGHT,
                    MAX_LTV_OCT_WEIGHT,
                    0.0,
                );
                let e_wk = clamp_finite_f32(
                    fp16_to_f32(lw.env_w_k_fp16[l].get()),
                    0.0,
                    MAX_LTV_TPT_W_K,
                    0.0,
                );
                cold.base_l_env_w_g[s - 1][l] = e_wg;
                cold.base_l_env_w_k[s - 1][l] = e_wk;
                hot.l_env_w_g_fp16[s - 1][l] = f32_to_fp16(e_wg);
                hot.l_env_w_k_fp16[s - 1][l] = f32_to_fp16(e_wk);
            }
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
            let (alpha_rel, alpha_atk, delta_alpha) =
                hydrate_d_asym_poles_zoh_cold(tau_atk, tau_rel, inv_fs);
            cold.base_d_tau_atk_inv_hz[c][l] = tau_atk;
            cold.base_d_tau_rel_inv_hz[c][l] = tau_rel;
            cold.base_d_tau_inv_hz[c][l] = tau_eff;
            cold.base_d_alpha[c][l] = alpha_rel;
            cold.base_d_alpha_atk[c][l] = alpha_atk;
            cold.base_d_delta_alpha[c][l] = delta_alpha;
            cold.eff_d_delta_alpha[c][l] = delta_alpha;
            hot.d_alpha[c][l] = alpha_rel;

            let beta_s = clamp_finite_f32(
                fp16_to_f32(dw.beta_signed_fp16[l].get()),
                -MAX_DYN_D_BETA,
                MAX_DYN_D_BETA,
                0.0,
            );
            let beta_r = clamp_finite_f32(
                fp16_to_f32(dw.beta_rect_fp16[l].get()),
                0.0,
                MAX_DYN_D_BETA,
                0.0,
            );
            let st_link =
                clamp_finite_f32(fp16_to_f32(dw.stereo_link_fp16[l].get()), 0.0, 1.0, 0.0);
            let w_p = clamp_finite_f32(
                fp16_to_f32(dw.w_p_fp16[l].get()),
                -MAX_DYN_D_W_P,
                MAX_DYN_D_W_P,
                0.0,
            );
            let b_dyn = clamp_finite_f32(
                fp16_to_f32(dw.b_dyn_fp16[l].get()),
                -MAX_DYN_D_B_DYN,
                MAX_DYN_D_B_DYN,
                0.0,
            );
            cold.base_d_beta_signed[c][l] = beta_s;
            cold.base_d_beta_rect[c][l] = beta_r;
            cold.base_d_stereo_link[c][l] = st_link;
            cold.base_d_w_p[c][l] = w_p;
            cold.base_d_b_dyn[c][l] = b_dyn;
            hot.d_beta_signed_fp16[c][l] = f32_to_fp16(beta_s);
            hot.d_beta_rect_fp16[c][l] = f32_to_fp16(beta_r);
            hot.d_stereo_link_fp16[c][l] = f32_to_fp16(st_link);
            hot.d_w_p_fp16[c][l] = f32_to_fp16(w_p);
            hot.d_b_dyn_fp16[c][l] = f32_to_fp16(b_dyn);

            vca_pack[0][l] = dw.vca_theta_lin_fp16[l].get();
            vca_pack[1][l] = dw.vca_c_knee_fp16[l].get();
            vca_pack[2][l] = dw.vca_l_scale_fp16[l].get();
            vca_pack[3][l] = dw.vca_slope_fp16[l].get();
            vca_pack[4][l] = dw.vca_b_makeup_fp16[l].get();
            if fp16_to_f32(vca_pack[3][l]) != 0.0 || fp16_to_f32(vca_pack[4][l]) != 0.0 {
                cell_vca_active = true;
            }
        }
        cold.base_d_vca_fp16[c] = vca_pack;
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
            let ge = clamp_finite_f32(
                fp16_to_f32(sw.g_even_fp16[l].get()),
                -MAX_SHAPE_S_G_EVEN,
                MAX_SHAPE_S_G_EVEN,
                0.0,
            );
            let wf = clamp_finite_f32(fp16_to_f32(sw.wf_mix_fp16[l].get()), 0.0, 1.0, 0.0);
            let lm = clamp_finite_f32(fp16_to_f32(sw.lin_mix_fp16[l].get()), 0.0, 1.0, 1.0);
            let raw_rho = fp16_to_f32(wire.hyst_rho_fp16[c][l].get());
            let hyst_rho = if !raw_rho.is_finite() || raw_rho < MIN_SHAPE_S_ACTIVE_HYST_RHO {
                0.0
            } else {
                raw_rho.min(MAX_SHAPE_S_HYST_RHO)
            };
            let hyst_eta = clamp_finite_f32(
                fp16_to_f32(wire.hyst_eta_fp16[c][l].get()),
                0.0,
                MAX_SHAPE_S_HYST_ETA,
                0.0,
            );
            cold.base_s_drive[c][l] = drv;
            cold.base_s_g_even[c][l] = ge;
            cold.base_s_wf_mix[c][l] = wf;
            cold.base_s_lin_mix[c][l] = lm;
            cold.base_s_hyst_rho[c][l] = hyst_rho;
            cold.base_s_hyst_eta[c][l] = hyst_eta;
            hot.s_drive_fp16[c][l] = f32_to_fp16(drv);
            hot.s_g_even_fp16[c][l] = f32_to_fp16(ge);
            hot.s_wf_mix_fp16[c][l] = f32_to_fp16(wf);
            hot.s_lin_mix_fp16[c][l] = f32_to_fp16(lm);
            if lm < 1.0 {
                all_lin = false;
            }
        }
        if all_lin {
            lin_mask |= 1 << c;
        }
        rect_masks |= (sw.rect_sign_mask.get() & 0x000F) << (c * 4);
    }
    cold.s_alpha_demag = hydrate_s_alpha_demag_cold(inv_fs);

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

    for k in 0..AFARS_Z_HEAD_DIM {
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
    cold: &mut StripColdMeta,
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
            cold.eff_l_log2_fc_hz[s][l] = cold.base_l_log2_fc_hz[s][l];
            hot.l_g_host[s][l] = prewarp_fc_at_core_rate(cold.base_l_fc_hz[s][l], fs, inv_fs);
        }
    }
    for c in 0..SONA_V5_CELLS_PER_STRIP {
        for l in 0..4 {
            let (alpha_rel, alpha_atk, delta_alpha) = hydrate_d_asym_poles_zoh_cold(
                cold.base_d_tau_atk_inv_hz[c][l],
                cold.base_d_tau_rel_inv_hz[c][l],
                inv_fs,
            );
            cold.base_d_alpha[c][l] = alpha_rel;
            cold.base_d_alpha_atk[c][l] = alpha_atk;
            cold.base_d_delta_alpha[c][l] = delta_alpha;
            cold.eff_d_delta_alpha[c][l] = delta_alpha;
            hot.d_alpha[c][l] = alpha_rel;
        }
    }
    cold.s_alpha_demag = hydrate_s_alpha_demag_cold(inv_fs);
}

/// Restores every modulatable strip parameter on `hot` and `cold` to its immutable wire base at
/// `f_s_core_hz` (`0` allocations, `0 FDIV`).
pub fn reset_strip_hot_to_bases(
    hot: &mut AtomicStripParamsHot,
    cold: &mut StripColdMeta,
    f_s_core_hz: f64,
    inv_f_s_core: f64,
) {
    hot.g_strip = 1.0;
    hot.g_hwy_scale = 1.0;
    hot.g_vt_scale = 1.0;
    for s in 0..SONA_V5_STAGES_L {
        for l in 0..4 {
            cold.eff_l_log2_fc_hz[s][l] = cold.base_l_log2_fc_hz[s][l];
            hot.l_g_host[s][l] =
                prewarp_fc_at_core_rate(cold.base_l_fc_hz[s][l], f_s_core_hz, inv_f_s_core);
            hot.l_k_fp16[s][l] = f32_to_fp16(cold.base_l_k[s][l]);
            hot.l_p_w_g_fp16[s][l] = f32_to_fp16(cold.base_l_p_w_g[s][l]);
            if s < 5 {
                for tap in 0..3 {
                    hot.l_tone_fp16[s][tap][l] = f32_to_fp16(cold.base_l_tone[s][tap][l]);
                }
            }
            if s >= 1 {
                hot.l_env_w_g_fp16[s - 1][l] = f32_to_fp16(cold.base_l_env_w_g[s - 1][l]);
                hot.l_env_w_k_fp16[s - 1][l] = f32_to_fp16(cold.base_l_env_w_k[s - 1][l]);
            }
        }
    }
    let mut vca_mask = 0_u8;
    let mut lin_mask = 0_u8;
    for c in 0..SONA_V5_CELLS_PER_STRIP {
        let mut cell_vca_active = false;
        let mut all_lin = true;
        for l in 0..4 {
            hot.d_alpha[c][l] = cold.base_d_alpha[c][l];
            cold.eff_d_delta_alpha[c][l] = cold.base_d_delta_alpha[c][l];
            hot.d_beta_signed_fp16[c][l] = f32_to_fp16(cold.base_d_beta_signed[c][l]);
            hot.d_beta_rect_fp16[c][l] = f32_to_fp16(cold.base_d_beta_rect[c][l]);
            hot.d_stereo_link_fp16[c][l] = f32_to_fp16(cold.base_d_stereo_link[c][l]);
            hot.d_w_p_fp16[c][l] = f32_to_fp16(cold.base_d_w_p[c][l]);
            hot.d_b_dyn_fp16[c][l] = f32_to_fp16(cold.base_d_b_dyn[c][l]);
            if fp16_to_f32(cold.base_d_vca_fp16[c][3][l]) != 0.0
                || fp16_to_f32(cold.base_d_vca_fp16[c][4][l]) != 0.0
            {
                cell_vca_active = true;
            }
            hot.s_drive_fp16[c][l] = f32_to_fp16(cold.base_s_drive[c][l]);
            hot.s_g_even_fp16[c][l] = f32_to_fp16(cold.base_s_g_even[c][l]);
            hot.s_wf_mix_fp16[c][l] = f32_to_fp16(cold.base_s_wf_mix[c][l]);
            hot.s_lin_mix_fp16[c][l] = f32_to_fp16(cold.base_s_lin_mix[c][l]);
            if cold.base_s_lin_mix[c][l] < 1.0 {
                all_lin = false;
            }
        }
        if cell_vca_active {
            vca_mask |= 1 << c;
        }
        if all_lin {
            lin_mask |= 1 << c;
        }
        if c == 0 {
            hot.d0_vca_inline_fp16 = cold.base_d_vca_fp16[0];
        } else {
            cold.cells_vca_1_to_3[c - 1] = cold.base_d_vca_fp16[c];
        }
    }
    hot.vca_active_mask = vca_mask;
    hot.lin_bypass_mask = lin_mask;
    hot.w_ro_eff = cold.base_w_ro_lr;
    apply_post_s3_b_modal_to_w_ro(&mut hot.w_ro_eff, &cold.post_s3_b_modal);
    hot.mono_eligible = u8::from(cold.m_mono_eligible && is_w_ro_stereo_identical(&hot.w_ro_eff));
}
