//! `SONA v5.0` per-strip L1D hot state (`912 B`, `align(16)`) and compact hot parameters
//! (`1,264 B`, `align(4)`) for homogeneous `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]`
//! Strip-Highway execution (`912 + 1,264 = 2,176 B = 34 CL` per strip; `ADR-0030`,
//! `ref[arch.tiers.state-ram]`, `ref[dsp.op-n.core.interblock-tiles]`,
//! `ref[dsp.op-m.kautz.coupled-form]`).
//!
//! Strictly `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`.

#![forbid(unsafe_code)]

pub mod hydrate;

pub use hydrate::{
    StripColdMeta, apply_strip_ctrl_latch, apply_strip_d_target_cached, apply_strip_d_tau_cached,
    apply_strip_gain_and_highway_cached, apply_strip_l_target_cached, apply_strip_s_target_cached,
    apply_strip_z_head_cached, hydrate_strip_from_wire, reset_strip_hot_to_bases,
    retime_strip_core_rate,
};

use core::mem::{align_of, size_of};

use dnam_kernels::{
    DynDParams4, KernelVec4, MixMParams, SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP,
    SONA_V5_STAGES_L, SONA_V5_STAGES_M, SONA_V5_STRIP_HOT_STATE_BYTES, ShapeSParams4,
    SonaToneFolded3, StereoVec8, StripCellParams4, StripHotStateMono4, StripHotStateStereo8,
    StripParamsV5, TptSvfLtvParams4, UnifiedLogKneeVcaParamsVec4,
};

use crate::math::{MathBackend, f32_to_fp16, fp16_to_f32};

/// Exact L1D hot parameter footprint per homogeneous `SONA v5.0` strip (`1,264 B`).
pub const SONA_V5_STRIP_HOT_PARAMS_BYTES: usize = 1_264;

/// Combined L1D hot footprint per homogeneous strip (`912 + 1,264 = 2,176 B = 34 CL`).
pub const SONA_V5_STRIP_TOTAL_HOT_BYTES: usize =
    SONA_V5_STRIP_HOT_STATE_BYTES + SONA_V5_STRIP_HOT_PARAMS_BYTES;

const _: () = assert!(SONA_V5_STRIP_HOT_STATE_BYTES == 912);
const _: () = assert!(SONA_V5_STRIP_HOT_PARAMS_BYTES == 1_264);
const _: () = assert!(SONA_V5_STRIP_TOTAL_HOT_BYTES == 2_176);
const _: () = assert!(SONA_V5_STRIP_TOTAL_HOT_BYTES.is_multiple_of(64));

/// ISA-independent `912 B` (`align(16)`) L1D hot state for one
/// `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` stereo strip (`ref[arch.tiers.state-ram]`).
///
/// Stored as plain `[f32; 4]` arrays rather than backend-generic `B::Stereo8` so `size_of == 912`
/// holds identically on every ISA (including `x86_64` AVX2 where `__m256` has `align(32)`).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AtomicStripStateHot {
    /// `L_0..L_5` integrator `s1` (`[stage][0=L, 1=R][lane]`, `192 B`).
    pub l_s1: [[[f32; 4]; 2]; SONA_V5_STAGES_L],
    /// `L_0..L_5` integrator `s2` (`[stage][0=L, 1=R][lane]`, `192 B`).
    pub l_s2: [[[f32; 4]; 2]; SONA_V5_STAGES_L],
    /// `D_0..D_3` envelope states (`[cell][0=L, 1=R][lane]`, `128 B`).
    pub d_env: [[[f32; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    /// `S_0..S_3` previous ADAA endpoints (`[cell][0=L, 1=R][lane]`, `128 B`).
    pub s_adaa_prev: [[[f32; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    /// `S_0..S_3` previous input samples for delay-matched `lin_mix` (`128 B`).
    pub s_d_prev: [[[f32; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    /// `S_0..S_3` demagnetized `Play-ADAA1` magnetic play states (`[cell][0=L, 1=R][lane]`, `128 B`).
    pub s_play_prev: [[[f32; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    /// Pre-contracted `L_2` readout delay (`[0] = m-1`, `[1] = m-2`; `16 B`).
    pub l2_ro_delay: [[f32; 2]; 2],
}

const _: () = assert!(size_of::<AtomicStripStateHot>() == SONA_V5_STRIP_HOT_STATE_BYTES);
const _: () = assert!(align_of::<AtomicStripStateHot>() == 16);

impl Default for AtomicStripStateHot {
    #[inline]
    fn default() -> Self {
        Self::zero()
    }
}

impl AtomicStripStateHot {
    /// Zero-initialized strip hot state at canonical `+0.0` equilibrium.
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            l_s1: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
            l_s2: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
            d_env: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
            s_adaa_prev: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
            s_d_prev: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
            s_play_prev: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
            l2_ro_delay: [[0.0; 2]; 2],
        }
    }

    /// Loads this `912 B` hot state into register-resident `StripHotStateStereo8<B::Stereo8>`.
    #[inline(always)]
    #[must_use]
    pub fn load_stereo8<B: MathBackend>(&self) -> StripHotStateStereo8<B::Stereo8> {
        let mut out = StripHotStateStereo8::<B::Stereo8>::zero();
        let mut s = 0_usize;
        while s < SONA_V5_STAGES_L {
            out.l_s1[s] = B::Stereo8::from_lr(
                <B::Vec4 as KernelVec4>::load(&self.l_s1[s][0]),
                <B::Vec4 as KernelVec4>::load(&self.l_s1[s][1]),
            );
            out.l_s2[s] = B::Stereo8::from_lr(
                <B::Vec4 as KernelVec4>::load(&self.l_s2[s][0]),
                <B::Vec4 as KernelVec4>::load(&self.l_s2[s][1]),
            );
            s += 1;
        }
        let mut c = 0_usize;
        while c < SONA_V5_CELLS_PER_STRIP {
            out.d_env[c] = B::Stereo8::from_lr(
                <B::Vec4 as KernelVec4>::load(&self.d_env[c][0]),
                <B::Vec4 as KernelVec4>::load(&self.d_env[c][1]),
            );
            out.s_adaa_prev[c] = B::Stereo8::from_lr(
                <B::Vec4 as KernelVec4>::load(&self.s_adaa_prev[c][0]),
                <B::Vec4 as KernelVec4>::load(&self.s_adaa_prev[c][1]),
            );
            out.s_d_prev[c] = B::Stereo8::from_lr(
                <B::Vec4 as KernelVec4>::load(&self.s_d_prev[c][0]),
                <B::Vec4 as KernelVec4>::load(&self.s_d_prev[c][1]),
            );
            out.s_play_prev[c] = B::Stereo8::from_lr(
                <B::Vec4 as KernelVec4>::load(&self.s_play_prev[c][0]),
                <B::Vec4 as KernelVec4>::load(&self.s_play_prev[c][1]),
            );
            c += 1;
        }
        out.l2_ro_delay = self.l2_ro_delay;
        out
    }

    /// Stores register-resident `StripHotStateStereo8<B::Stereo8>` back into `912 B` L1D state.
    #[inline(always)]
    pub fn store_stereo8<B: MathBackend>(&mut self, src: &StripHotStateStereo8<B::Stereo8>) {
        let mut s = 0_usize;
        while s < SONA_V5_STAGES_L {
            let (l1, r1) = src.l_s1[s].into_lr();
            l1.store(&mut self.l_s1[s][0]);
            r1.store(&mut self.l_s1[s][1]);
            let (l2, r2) = src.l_s2[s].into_lr();
            l2.store(&mut self.l_s2[s][0]);
            r2.store(&mut self.l_s2[s][1]);
            s += 1;
        }
        let mut c = 0_usize;
        while c < SONA_V5_CELLS_PER_STRIP {
            let (el, er) = src.d_env[c].into_lr();
            el.store(&mut self.d_env[c][0]);
            er.store(&mut self.d_env[c][1]);
            let (al, ar) = src.s_adaa_prev[c].into_lr();
            al.store(&mut self.s_adaa_prev[c][0]);
            ar.store(&mut self.s_adaa_prev[c][1]);
            let (dl, dr) = src.s_d_prev[c].into_lr();
            dl.store(&mut self.s_d_prev[c][0]);
            dr.store(&mut self.s_d_prev[c][1]);
            let (pl, pr) = src.s_play_prev[c].into_lr();
            pl.store(&mut self.s_play_prev[c][0]);
            pr.store(&mut self.s_play_prev[c][1]);
            c += 1;
        }
        self.l2_ro_delay = src.l2_ro_delay;
    }

    /// Loads Left-channel state into register-resident `StripHotStateMono4<B::Vec4>` (`1 -> 1` mono).
    #[inline(always)]
    #[must_use]
    pub fn load_mono4<B: MathBackend>(&self) -> StripHotStateMono4<B::Vec4> {
        let mut out = StripHotStateMono4::<B::Vec4>::zero();
        let mut s = 0_usize;
        while s < SONA_V5_STAGES_L {
            out.l_s1[s] = <B::Vec4 as KernelVec4>::load(&self.l_s1[s][0]);
            out.l_s2[s] = <B::Vec4 as KernelVec4>::load(&self.l_s2[s][0]);
            s += 1;
        }
        let mut c = 0_usize;
        while c < SONA_V5_CELLS_PER_STRIP {
            out.d_env[c] = <B::Vec4 as KernelVec4>::load(&self.d_env[c][0]);
            out.s_adaa_prev[c] = <B::Vec4 as KernelVec4>::load(&self.s_adaa_prev[c][0]);
            out.s_d_prev[c] = <B::Vec4 as KernelVec4>::load(&self.s_d_prev[c][0]);
            out.s_play_prev[c] = <B::Vec4 as KernelVec4>::load(&self.s_play_prev[c][0]);
            c += 1;
        }
        out.l2_ro_delay = [self.l2_ro_delay[0][0], self.l2_ro_delay[1][0]];
        out
    }

    /// Stores `StripHotStateMono4<B::Vec4>` identically to both Left and Right slots so switching
    /// back to stereo preserves exact centered parity (`REQ-7.4`).
    #[inline(always)]
    pub fn store_mono4<B: MathBackend>(&mut self, src: &StripHotStateMono4<B::Vec4>) {
        let mut s = 0_usize;
        while s < SONA_V5_STAGES_L {
            src.l_s1[s].store(&mut self.l_s1[s][0]);
            self.l_s1[s][1] = self.l_s1[s][0];
            src.l_s2[s].store(&mut self.l_s2[s][0]);
            self.l_s2[s][1] = self.l_s2[s][0];
            s += 1;
        }
        let mut c = 0_usize;
        while c < SONA_V5_CELLS_PER_STRIP {
            src.d_env[c].store(&mut self.d_env[c][0]);
            self.d_env[c][1] = self.d_env[c][0];
            src.s_adaa_prev[c].store(&mut self.s_adaa_prev[c][0]);
            self.s_adaa_prev[c][1] = self.s_adaa_prev[c][0];
            src.s_d_prev[c].store(&mut self.s_d_prev[c][0]);
            self.s_d_prev[c][1] = self.s_d_prev[c][0];
            src.s_play_prev[c].store(&mut self.s_play_prev[c][0]);
            self.s_play_prev[c][1] = self.s_play_prev[c][0];
            c += 1;
        }
        self.l2_ro_delay = [[src.l2_ro_delay[0]; 2], [src.l2_ro_delay[1]; 2]];
    }
}

/// Exact `1,264 B` (`align(4)`) compact L1D hot parameters for one homogeneous `SONA v5.0` strip
/// (`912 + 1,264 = 2,176 B = 34 CL` total hot strip footprint; `ref[arch.tiers.state-ram]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AtomicStripParamsHot {
    pub g_strip: f32,
    pub g_hwy_scale: f32,
    pub g_vt_scale: f32,
    pub l_g_host: [[f32; 4]; SONA_V5_STAGES_L],
    pub d_alpha: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    pub w_ro_eff: [[f32; SONA_V5_FEATURES_PER_STRIP]; 2],
    pub w_in_mid_fp16: [u16; 4],
    pub w_in_side_fp16: [u16; 4],
    pub w_hwy_mid_fp16: [u16; 4],
    pub w_hwy_side_fp16: [u16; 4],
    pub w_vt_mid_fp16: [u16; 4],
    pub w_vt_side_fp16: [u16; 4],
    pub l_k_fp16: [[u16; 4]; SONA_V5_STAGES_L],
    /// Folded 3-tap tone combinations `[c_lp, c_bp, c_u]` for `L_0..L_4` (`5` stages).
    pub l_tone_fp16: [[[u16; 4]; 3]; 5],
    /// Causal `e -> L` cutoff octave modulation weights for `L_1..L_5` (`5` stages).
    pub l_env_w_g_fp16: [[u16; 4]; 5],
    /// Causal `e -> L` damping modulation weights for `L_1..L_5` (`5` stages).
    pub l_env_w_k_fp16: [[u16; 4]; 5],
    pub l_p_w_g_fp16: [[u16; 4]; SONA_V5_STAGES_L],
    pub m_cols_fp16: [[[u16; 4]; 4]; SONA_V5_STAGES_M],
    pub m_ms_couple_fp16: [u16; SONA_V5_STAGES_M],
    pub d_beta_signed_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    pub d_beta_rect_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    pub d_stereo_link_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    pub d_w_p_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    pub d_b_dyn_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    pub s_drive_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    pub s_g_even_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    pub s_wf_mix_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    pub s_lin_mix_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    pub d0_vca_inline_fp16: [[u16; 4]; 5],
    pub rect_sign_masks: u16,
    pub vca_active_mask: u8,
    pub lin_bypass_mask: u8,
    pub mono_eligible: u8,
    pub vt_active: u8,
    pub hwy_active: u8,
    pub _pad_tail: [u8; 19],
}

const _: () = assert!(size_of::<AtomicStripParamsHot>() == SONA_V5_STRIP_HOT_PARAMS_BYTES);
const _: () = assert!(align_of::<AtomicStripParamsHot>() == 4);

impl Default for AtomicStripParamsHot {
    #[inline]
    fn default() -> Self {
        Self::identity_silent()
    }
}

impl AtomicStripParamsHot {
    /// Returns a zero-output, stable-pole, delay-matched identity strip parameter block.
    #[must_use]
    pub fn identity_silent() -> Self {
        let one = f32_to_fp16(1.0);
        let k_def = f32_to_fp16(core::f32::consts::FRAC_1_SQRT_2);
        let mut m_cols = [[[0_u16; 4]; 4]; SONA_V5_STAGES_M];
        for stage in &mut m_cols {
            for (i, col) in stage.iter_mut().enumerate() {
                col[i] = one;
            }
        }
        Self {
            g_strip: 1.0,
            g_hwy_scale: 1.0,
            g_vt_scale: 1.0,
            l_g_host: [[0.065_44; 4]; SONA_V5_STAGES_L],
            d_alpha: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            w_ro_eff: [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2],
            w_in_mid_fp16: [0; 4],
            w_in_side_fp16: [0; 4],
            w_hwy_mid_fp16: [0; 4],
            w_hwy_side_fp16: [0; 4],
            w_vt_mid_fp16: [0; 4],
            w_vt_side_fp16: [0; 4],
            l_k_fp16: [[k_def; 4]; SONA_V5_STAGES_L],
            l_tone_fp16: [[[0; 4], [0; 4], [one; 4]]; 5],
            l_env_w_g_fp16: [[0; 4]; 5],
            l_env_w_k_fp16: [[0; 4]; 5],
            l_p_w_g_fp16: [[0; 4]; SONA_V5_STAGES_L],
            m_cols_fp16: m_cols,
            m_ms_couple_fp16: [0; SONA_V5_STAGES_M],
            d_beta_signed_fp16: [[0; 4]; SONA_V5_CELLS_PER_STRIP],
            d_beta_rect_fp16: [[0; 4]; SONA_V5_CELLS_PER_STRIP],
            d_stereo_link_fp16: [[0; 4]; SONA_V5_CELLS_PER_STRIP],
            d_w_p_fp16: [[0; 4]; SONA_V5_CELLS_PER_STRIP],
            d_b_dyn_fp16: [[0; 4]; SONA_V5_CELLS_PER_STRIP],
            s_drive_fp16: [[0; 4]; SONA_V5_CELLS_PER_STRIP],
            s_g_even_fp16: [[0; 4]; SONA_V5_CELLS_PER_STRIP],
            s_wf_mix_fp16: [[0; 4]; SONA_V5_CELLS_PER_STRIP],
            s_lin_mix_fp16: [[one; 4]; SONA_V5_CELLS_PER_STRIP],
            d0_vca_inline_fp16: [[0; 4], [one; 4], [0; 4], [0; 4], [0; 4]],
            rect_sign_masks: 0,
            vca_active_mask: 0,
            lin_bypass_mask: 0x0F,
            mono_eligible: 1,
            vt_active: 0,
            hwy_active: 0,
            _pad_tail: [0; 19],
        }
    }

    /// Decodes this `1,264 B` hot parameter block (plus gated cold Cells `1..3` VCA when active)
    /// into register-ready [`StripParamsV5<B::Vec4>`] once per `4`-frame microchunk (`0 FDIV`)
    /// using hardware SIMD `B::fp16x4_to_vec4` / `B::fp16x4_to_f32x4`.
    #[inline]
    #[must_use]
    pub fn decode_to_kernel_params<B: MathBackend>(
        &self,
        cold: &StripColdMeta,
    ) -> StripParamsV5<B::Vec4> {
        let m_ms_couple_03 = B::fp16x4_to_f32x4(&[
            self.m_ms_couple_fp16[0],
            self.m_ms_couple_fp16[1],
            self.m_ms_couple_fp16[2],
            self.m_ms_couple_fp16[3],
        ]);
        let mut cells = [StripCellParams4::<B::Vec4>::identity_bypass(); SONA_V5_CELLS_PER_STRIP];
        let mut c = 0_usize;
        while c < SONA_V5_CELLS_PER_STRIP {
            let (w_g, w_k) = if c == 0 {
                (
                    <B::Vec4 as KernelVec4>::zero(),
                    <B::Vec4 as KernelVec4>::zero(),
                )
            } else {
                (
                    B::fp16x4_to_vec4(&self.l_env_w_g_fp16[c - 1]),
                    B::fp16x4_to_vec4(&self.l_env_w_k_fp16[c - 1]),
                )
            };
            let l = TptSvfLtvParams4 {
                g_base: <B::Vec4 as KernelVec4>::load(&self.l_g_host[c]),
                k_base: B::fp16x4_to_vec4(&self.l_k_fp16[c]),
                w_g,
                w_p: B::fp16x4_to_vec4(&self.l_p_w_g_fp16[c]),
                w_k,
            };
            let l_tone = SonaToneFolded3 {
                c_lp: B::fp16x4_to_vec4(&self.l_tone_fp16[c][0]),
                c_bp: B::fp16x4_to_vec4(&self.l_tone_fp16[c][1]),
                c_u: B::fp16x4_to_vec4(&self.l_tone_fp16[c][2]),
            };
            let m = MixMParams {
                cols: [
                    B::fp16x4_to_f32x4(&self.m_cols_fp16[c][0]),
                    B::fp16x4_to_f32x4(&self.m_cols_fp16[c][1]),
                    B::fp16x4_to_f32x4(&self.m_cols_fp16[c][2]),
                    B::fp16x4_to_f32x4(&self.m_cols_fp16[c][3]),
                ],
                ms_couple: m_ms_couple_03[c],
            };
            let vca = if (self.vca_active_mask & (1 << c)) == 0 {
                UnifiedLogKneeVcaParamsVec4::idle()
            } else if c == 0 {
                UnifiedLogKneeVcaParamsVec4 {
                    theta_lin: B::fp16x4_to_vec4(&self.d0_vca_inline_fp16[0]),
                    c_knee: B::fp16x4_to_vec4(&self.d0_vca_inline_fp16[1]),
                    l_scale: B::fp16x4_to_vec4(&self.d0_vca_inline_fp16[2]),
                    slope: B::fp16x4_to_vec4(&self.d0_vca_inline_fp16[3]),
                    b_makeup: B::fp16x4_to_vec4(&self.d0_vca_inline_fp16[4]),
                }
            } else {
                let cv = &cold.cells_vca_1_to_3[c - 1];
                UnifiedLogKneeVcaParamsVec4 {
                    theta_lin: B::fp16x4_to_vec4(&cv[0]),
                    c_knee: B::fp16x4_to_vec4(&cv[1]),
                    l_scale: B::fp16x4_to_vec4(&cv[2]),
                    slope: B::fp16x4_to_vec4(&cv[3]),
                    b_makeup: B::fp16x4_to_vec4(&cv[4]),
                }
            };
            let d = DynDParams4 {
                alpha: <B::Vec4 as KernelVec4>::load(&self.d_alpha[c]),
                delta_alpha: <B::Vec4 as KernelVec4>::load(&cold.eff_d_delta_alpha[c]),
                beta_signed: B::fp16x4_to_vec4(&self.d_beta_signed_fp16[c]),
                beta_rect: B::fp16x4_to_vec4(&self.d_beta_rect_fp16[c]),
                stereo_link: B::fp16x4_to_vec4(&self.d_stereo_link_fp16[c]),
                vca,
                w_p: B::fp16x4_to_vec4(&self.d_w_p_fp16[c]),
                b_dyn: B::fp16x4_to_vec4(&self.d_b_dyn_fp16[c]),
            };
            let s = ShapeSParams4 {
                drive: B::fp16x4_to_vec4(&self.s_drive_fp16[c]),
                g_even: B::fp16x4_to_vec4(&self.s_g_even_fp16[c]),
                wf_mix: B::fp16x4_to_vec4(&self.s_wf_mix_fp16[c]),
                lin_mix: B::fp16x4_to_vec4(&self.s_lin_mix_fp16[c]),
                hyst_rho: <B::Vec4 as KernelVec4>::load(&cold.base_s_hyst_rho[c]),
                hyst_eta: <B::Vec4 as KernelVec4>::load(&cold.base_s_hyst_eta[c]),
                alpha_demag: cold.s_alpha_demag,
            };
            cells[c] = StripCellParams4 { l, l_tone, m, d, s };
            c += 1;
        }

        let l4 = TptSvfLtvParams4 {
            g_base: <B::Vec4 as KernelVec4>::load(&self.l_g_host[4]),
            k_base: B::fp16x4_to_vec4(&self.l_k_fp16[4]),
            w_g: B::fp16x4_to_vec4(&self.l_env_w_g_fp16[3]),
            w_p: B::fp16x4_to_vec4(&self.l_p_w_g_fp16[4]),
            w_k: B::fp16x4_to_vec4(&self.l_env_w_k_fp16[3]),
        };
        let l4_tone = SonaToneFolded3 {
            c_lp: B::fp16x4_to_vec4(&self.l_tone_fp16[4][0]),
            c_bp: B::fp16x4_to_vec4(&self.l_tone_fp16[4][1]),
            c_u: B::fp16x4_to_vec4(&self.l_tone_fp16[4][2]),
        };
        let m4 = MixMParams {
            cols: [
                B::fp16x4_to_f32x4(&self.m_cols_fp16[4][0]),
                B::fp16x4_to_f32x4(&self.m_cols_fp16[4][1]),
                B::fp16x4_to_f32x4(&self.m_cols_fp16[4][2]),
                B::fp16x4_to_f32x4(&self.m_cols_fp16[4][3]),
            ],
            ms_couple: fp16_to_f32(self.m_ms_couple_fp16[4]),
        };
        let l5 = TptSvfLtvParams4 {
            g_base: <B::Vec4 as KernelVec4>::load(&self.l_g_host[5]),
            k_base: B::fp16x4_to_vec4(&self.l_k_fp16[5]),
            w_g: B::fp16x4_to_vec4(&self.l_env_w_g_fp16[4]),
            w_p: B::fp16x4_to_vec4(&self.l_p_w_g_fp16[5]),
            w_k: B::fp16x4_to_vec4(&self.l_env_w_k_fp16[4]),
        };

        let hwy_s = <B::Vec4 as KernelVec4>::splat(self.g_hwy_scale);
        let vt_s = <B::Vec4 as KernelVec4>::splat(self.g_vt_scale);

        StripParamsV5 {
            w_in_mid: B::fp16x4_to_vec4(&self.w_in_mid_fp16),
            w_in_side: B::fp16x4_to_vec4(&self.w_in_side_fp16),
            w_hwy_mid: B::fp16x4_to_vec4(&self.w_hwy_mid_fp16).mul(hwy_s),
            w_hwy_side: B::fp16x4_to_vec4(&self.w_hwy_side_fp16).mul(hwy_s),
            w_vt_mid: B::fp16x4_to_vec4(&self.w_vt_mid_fp16).mul(vt_s),
            w_vt_side: B::fp16x4_to_vec4(&self.w_vt_side_fp16).mul(vt_s),
            cells,
            l4,
            l4_tone,
            m4,
            l5,
            w_ro: self.w_ro_eff,
            g_strip: self.g_strip,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bin::SonaV5AtomicStripWire;
    use crate::math::{ScalarBackend, fp16_to_f32};
    use zerocopy::byteorder::little_endian::{F32, U16};

    /// verify[dsp.op-n.core.interblock-tiles]
    /// verify[dsp.head.direct-register-readout]
    /// verify[dsp.head.lower-triangular]
    /// verify[dsp.router.lr4-crossover]
    /// verify[dsp.router.ballistic-envelope-bank]
    /// verify[dsp.router.modulation-bus]
    /// verify[dsp.zoh.router-detector]
    /// verify[dsp.op-t.ducking.vca]
    #[test]
    fn test_strip_hot_sizes_continuous_time_hydration_ctrl_latch_and_mono_roundtrip() {
        assert_eq!(size_of::<AtomicStripStateHot>(), 912);
        assert_eq!(size_of::<AtomicStripParamsHot>(), 1_264);
        assert_eq!(
            size_of::<AtomicStripStateHot>() + size_of::<AtomicStripParamsHot>(),
            2_176
        );

        let mut wire = SonaV5AtomicStripWire::identity();
        wire.w_in_mid_fp16 = [U16::new(f32_to_fp16(0.5)); 4];
        wire.w_hwy_mid_fp16[0] = U16::new(f32_to_fp16(0.25));
        wire.w_vt_mid_fp16[0] = U16::new(f32_to_fp16(0.125));
        wire.stages_l[0].log2_fc_hz = [F32::new(10.0); 4];
        wire.stages_d[0].tau_atk_inv_hz = [F32::new(400.0); 4];
        wire.stages_d[0].tau_rel_inv_hz = [F32::new(100.0); 4];
        wire.stages_s[0].drive_fp16 = [U16::new(f32_to_fp16(2.0)); 4];
        wire.hyst_rho_fp16[0] = [U16::new(f32_to_fp16(0.25)); 4];
        wire.hyst_eta_fp16[0] = [U16::new(f32_to_fp16(0.5)); 4];
        wire.w_ro_lr_f32[0][16] = F32::new(0.75);
        wire.w_ro_lr_f32[1][16] = F32::new(0.75);
        wire.w_ro_head_fp16[0][0][16] = U16::new(f32_to_fp16(0.25));
        wire.w_ro_head_fp16[0][1][16] = U16::new(f32_to_fp16(0.25));

        let (mut hot_96k, mut cold) = hydrate_strip_from_wire(&wire, 96_000.0);
        assert_eq!(hot_96k.mono_eligible, 1);
        assert_eq!(hot_96k.hwy_active, 1);
        assert_eq!(hot_96k.vt_active, 1);
        assert!(cold.base_d_delta_alpha[0][0] > 0.0);
        assert_eq!(cold.base_s_hyst_rho[0][0], 0.25);
        assert_eq!(cold.base_s_hyst_eta[0][0], 0.5);
        let g_96k = hot_96k.l_g_host[0][0];
        let a_96k = hot_96k.d_alpha[0][0];
        let demag_96k = cold.s_alpha_demag;

        retime_strip_core_rate(&mut hot_96k, &mut cold, 384_000.0);
        assert!(hot_96k.l_g_host[0][0] < g_96k);
        assert!(hot_96k.d_alpha[0][0] > a_96k);
        assert!(cold.s_alpha_demag > demag_96k);
        retime_strip_core_rate(&mut hot_96k, &mut cold, 96_000.0);

        let mut decoded = hot_96k.decode_to_kernel_params::<ScalarBackend>(&cold);
        apply_strip_ctrl_latch::<ScalarBackend>(
            &mut hot_96k,
            &mut decoded,
            &mut cold,
            0,
            (&[], &[], &[0.0; 8]),
            96_000.0,
        );
        assert_eq!(hot_96k.w_ro_eff[0][16].to_bits(), 0.75_f32.to_bits());

        let kinds = [
            Some(crate::bin::AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: crate::bin::StripLParam::Log2Fc,
            }),
            Some(crate::bin::AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: crate::bin::StripSParam::Log2Drive,
            }),
            Some(crate::bin::AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: crate::bin::StripDParam::Log2TauRel,
            }),
            Some(crate::bin::AfarsTargetKind::StripLog2Gain { strip: 0 }),
            Some(crate::bin::AfarsTargetKind::GlobalHighwayIntertier),
            Some(crate::bin::AfarsTargetKind::GlobalHighwayVtReturn),
        ];
        let deltas = [1.0_f32, 0.5, 1.0, 1.0, 1.0, -1.0];
        let mut z_hd = [0.0_f32; 8];
        z_hd[0] = 1.0;
        apply_strip_ctrl_latch::<ScalarBackend>(
            &mut hot_96k,
            &mut decoded,
            &mut cold,
            0,
            (&kinds, &deltas, &z_hd),
            96_000.0,
        );
        assert!((hot_96k.g_strip - 2.0).abs() < 1.0e-6);
        assert!((hot_96k.g_hwy_scale - 2.0).abs() < 1.0e-6);
        assert!((hot_96k.g_vt_scale - 0.5).abs() < 1.0e-6);
        assert!((hot_96k.w_ro_eff[0][16] - 1.0).abs() < 1.0e-5);
        assert!(hot_96k.l_g_host[0][0] > g_96k * 1.9);
        assert!(fp16_to_f32(hot_96k.s_drive_fp16[0][0]) > 2.5);
        // Doubling tau_rel (+1.0 oct) slows decay -> larger ZOH pole alpha!
        assert!(hot_96k.d_alpha[0][0] > a_96k);

        let kparams = hot_96k.decode_to_kernel_params::<ScalarBackend>(&cold);
        assert_eq!(decoded, kparams);
        assert!((kparams.w_hwy_mid.to_array()[0] - 0.5).abs() < 1.0e-5);
        assert!((kparams.w_vt_mid.to_array()[0] - 0.0625).abs() < 1.0e-5);

        let mut st = AtomicStripStateHot::zero();
        st.l_s1[5][0] = [0.1, -0.2, 0.3, -0.4];
        st.l_s1[5][1] = st.l_s1[5][0];
        st.s_play_prev[2][0] = [0.05, -0.15, 0.25, -0.35];
        st.s_play_prev[2][1] = st.s_play_prev[2][0];
        let m4 = st.load_mono4::<ScalarBackend>();
        let mut st2 = AtomicStripStateHot::zero();
        st2.store_mono4::<ScalarBackend>(&m4);
        assert_eq!(st, st2);
        let s8 = st2.load_stereo8::<ScalarBackend>();
        let mut st3 = AtomicStripStateHot::zero();
        st3.store_mono4::<ScalarBackend>(&m4);
        st3.store_stereo8::<ScalarBackend>(&s8);
        assert_eq!(st, st3);
    }
}
