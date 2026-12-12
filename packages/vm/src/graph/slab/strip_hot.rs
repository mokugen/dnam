//! `SONA v5.0` per-strip L1D hot state (`720 B`, `align(16)`), compact hot parameters (`1,072 B`,
//! `align(4)`), continuous-time cold metadata/hydration (`44.1..384 kHz`), and `3 kHz` `z_stage[16]`
//! / `W_ro_eff` latching (`ADR-0030`, `ref[arch.tiers.state-ram]`, `ref[dsp.op-n.core.interblock-tiles]`).
//!
//! Strictly `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`.

#![forbid(unsafe_code)]

use core::mem::{align_of, size_of};

use dnam_kernels::{
    DynDParams4, KernelVec4, MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_W_P, MAX_LTV_OCT_WEIGHT,
    MAX_LTV_TPT_G, MAX_LTV_TPT_K_BASE, MAX_LTV_TPT_W_K, MAX_MIX_M_MS_COUPLE, MAX_PARALRU_R_F32,
    MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_G_EVEN, MIN_TPT_G, MixMParams, SONA_V5_CELLS_PER_STRIP,
    SONA_V5_FEATURES_PER_STRIP, SONA_V5_STAGES_L, SONA_V5_STRIP_HOT_STATE_BYTES, ShapeSParams4,
    SonaToneFolded3, StereoVec8, StripCellParams4, StripHotStateMono4, StripHotStateStereo8,
    StripParamsV5, TptSvfLtvParams4, UnifiedLogKneeVcaParamsVec4, prewarp_tan_pi_f_over_fs_f32,
};

use crate::bin::SonaV5AtomicStripWire;
use crate::control::gra::{GRA_Z_HEAD_DIM, GRA_Z_STAGE_DIM};
use crate::math::{
    MathBackend, clamp_finite_f32, exp_f64, exp2_signed_oct_f32, f32_to_fp16, fp16_to_f32,
    powf_f64, rcp_nr6_f64,
};

/// Exact L1D hot parameter footprint per homogeneous strip (`1,072 B`).
pub const SONA_V5_STRIP_HOT_PARAMS_BYTES: usize = 1_072;

/// Combined L1D hot footprint per homogeneous strip (`720 + 1,072 = 1,792 B = 28 CL`).
pub const SONA_V5_STRIP_TOTAL_HOT_BYTES: usize =
    SONA_V5_STRIP_HOT_STATE_BYTES + SONA_V5_STRIP_HOT_PARAMS_BYTES;

const _: () = assert!(SONA_V5_STRIP_HOT_STATE_BYTES == 720);
const _: () = assert!(SONA_V5_STRIP_HOT_PARAMS_BYTES == 1_072);
const _: () = assert!(SONA_V5_STRIP_TOTAL_HOT_BYTES == 1_792);
const _: () = assert!(SONA_V5_STRIP_TOTAL_HOT_BYTES.is_multiple_of(64));

/// ISA-independent `720 B` (`align(16)`) L1D hot state for one `[L -> M -> D -> S] x 4 + L_4`
/// stereo strip (`ref[arch.tiers.state-ram]`).
///
/// Stored as plain `[f32; 4]` arrays rather than backend-generic `B::Stereo8` so `size_of == 720`
/// holds identically on every ISA (including `x86_64` AVX2 where `__m256` has `align(32)`).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AtomicStripStateHot {
    /// `L_0..L_4` integrator `s1` (`[stage][0=L, 1=R][lane]`, `160 B`).
    pub l_s1: [[[f32; 4]; 2]; SONA_V5_STAGES_L],
    /// `L_0..L_4` integrator `s2` (`[stage][0=L, 1=R][lane]`, `160 B`).
    pub l_s2: [[[f32; 4]; 2]; SONA_V5_STAGES_L],
    /// `D_0..D_3` envelope states (`[cell][0=L, 1=R][lane]`, `128 B`).
    pub d_env: [[[f32; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    /// `S_0..S_3` previous ADAA endpoints (`[cell][0=L, 1=R][lane]`, `128 B`).
    pub s_adaa_prev: [[[f32; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    /// `S_0..S_3` previous input samples for delay-matched `lin_mix` (`128 B`).
    pub s_d_prev: [[[f32; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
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
            l2_ro_delay: [[0.0; 2]; 2],
        }
    }

    /// Loads this `720 B` hot state into register-resident `StripHotStateStereo8<B::Stereo8>`.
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
            c += 1;
        }
        out.l2_ro_delay = self.l2_ro_delay;
        out
    }

    /// Stores register-resident `StripHotStateStereo8<B::Stereo8>` back into `720 B` L1D state.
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
            c += 1;
        }
        self.l2_ro_delay = [[src.l2_ro_delay[0]; 2], [src.l2_ro_delay[1]; 2]];
    }
}

/// Exact `1,072 B` (`align(4)`) compact L1D hot parameters for one homogeneous `SONA v5.0` strip
/// (`720 + 1,072 = 1,792 B = 28 CL` total hot strip footprint; `ref[arch.tiers.state-ram]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AtomicStripParamsHot {
    /// Active strip output gate `g_strip[s]` (`1.0` at `StarCenter`, `4 B`).
    pub g_strip: f32,
    /// Host-rate prewarped `L_0..L_4` tangent gains `g_base` (`80 B`).
    pub l_g_host: [[f32; 4]; SONA_V5_STAGES_L],
    /// Core-rate ZOH hydrated `D_0..D_3` leaky decay poles `alpha` (`64 B`).
    pub d_alpha: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Effective `binary32` linear readout `W_ro_eff[ch][24]` (`192 B`).
    pub w_ro_eff: [[f32; SONA_V5_FEATURES_PER_STRIP]; 2],
    /// Mid input projection weights (`8 B` `fp16`).
    pub w_in_mid_fp16: [u16; 4],
    /// Side input projection weights (`8 B` `fp16`).
    pub w_in_side_fp16: [u16; 4],
    /// Effective `L_0..L_4` passive damping `k` (`40 B` `fp16`).
    pub l_k_fp16: [[u16; 4]; SONA_V5_STAGES_L],
    /// Folded 3-tap tone weights `[cell][0=c_lp, 1=c_bp, 2=c_u][lane]` (`96 B` `fp16`).
    pub l_tone_fp16: [[[u16; 4]; 3]; SONA_V5_CELLS_PER_STRIP],
    /// Causal `e_{c-1} -> L_c` cutoff weights for `L_1..L_4` (`32 B` `fp16`).
    pub l_env_w_g_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Causal `e_{c-1} -> L_c` damping weights for `L_1..L_4` (`32 B` `fp16`).
    pub l_env_w_k_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Pooled `P -> L` carrier cutoff weights for `L_0..L_4` (`40 B` `fp16`).
    pub l_p_w_g_fp16: [[u16; 4]; SONA_V5_STAGES_L],
    /// Contractive column-major `4x4` `M_0..M_3` lane matrices (`128 B` `fp16`).
    pub m_cols_fp16: [[[u16; 4]; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Passive stereo M/S coupling scalars for `M_0..M_3` (`8 B` `fp16`).
    pub m_ms_couple_fp16: [u16; SONA_V5_CELLS_PER_STRIP],
    /// `D_0..D_3` signed flux weights `beta_signed` (`32 B` `fp16`).
    pub d_beta_signed_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    /// `D_0..D_3` rectified envelope weights `beta_rect` (`32 B` `fp16`).
    pub d_beta_rect_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    /// `D_0..D_3` vertical `stereo_link` weights (`32 B` `fp16`).
    pub d_stereo_link_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    /// `D_0..D_3` pooled `P -> D` AM/ring-mod depths (`32 B` `fp16`).
    pub d_w_p_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    /// `D_0..D_3` effective zero-at-silence dynamic bias `b_dyn` (`32 B` `fp16`).
    pub d_b_dyn_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    /// `S_0..S_3` effective pre-drive (`32 B` `fp16`).
    pub s_drive_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    /// `S_0..S_3` zero-DC even harmonic mix `g_even` (`32 B` `fp16`).
    pub s_g_even_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    /// `S_0..S_3` `C^2` wavefolder blend `wf_mix` (`32 B` `fp16`).
    pub s_wf_mix_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    /// `S_0..S_3` delay-matched linear residual mix `lin_mix` (`32 B` `fp16`).
    pub s_lin_mix_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Cell 0 `D_0` inline `UnifiedLogKneeVca` `[0=theta, 1=c_knee, 2=l_scale, 3=slope, 4=makeup]` (`40 B`).
    pub d0_vca_inline_fp16: [[u16; 4]; 5],
    /// Packed `4`-bit-per-cell rectifier sign masks (`2 B`).
    pub rect_sign_masks: u16,
    /// Bitmask of cells `c in 0..4` with non-idle `UnifiedLogKneeVca` (`1 B`).
    pub vca_active_mask: u8,
    /// Bitmask of cells `c in 0..4` with `lin_mix == 1.0` across all lanes (`1 B`).
    pub lin_bypass_mask: u8,
    /// `1` when all `M_c` have `ms_couple == 0.0` and `w_ro_eff[0] == w_ro_eff[1]` (`1 B`).
    pub mono_eligible: u8,
    /// Explicit zero padding aligning `AtomicStripParamsHot` to `1,072 B` (`7 B`).
    pub _pad_tail: [u8; 7],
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
        let mut m_cols = [[[0_u16; 4]; 4]; SONA_V5_CELLS_PER_STRIP];
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            for i in 0..4 {
                m_cols[c][i][i] = one;
            }
        }
        Self {
            g_strip: 1.0,
            l_g_host: [[0.065_44; 4]; SONA_V5_STAGES_L],
            d_alpha: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            w_ro_eff: [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2],
            w_in_mid_fp16: [0; 4],
            w_in_side_fp16: [0; 4],
            l_k_fp16: [[k_def; 4]; SONA_V5_STAGES_L],
            l_tone_fp16: [[[0; 4], [0; 4], [one; 4]]; SONA_V5_CELLS_PER_STRIP],
            l_env_w_g_fp16: [[0; 4]; SONA_V5_CELLS_PER_STRIP],
            l_env_w_k_fp16: [[0; 4]; SONA_V5_CELLS_PER_STRIP],
            l_p_w_g_fp16: [[0; 4]; SONA_V5_STAGES_L],
            m_cols_fp16: m_cols,
            m_ms_couple_fp16: [0; SONA_V5_CELLS_PER_STRIP],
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
            _pad_tail: [0; 7],
        }
    }

    /// Decodes this `1,072 B` hot parameter block (plus gated cold Cells `1..3` VCA when active)
    /// into register-ready [`StripParamsV5<B::Vec4>`] once per `4`-frame microchunk (`0 FDIV`).
    #[inline]
    #[must_use]
    pub fn decode_to_kernel_params<B: MathBackend>(
        &self,
        cold: &StripColdMeta,
    ) -> StripParamsV5<B::Vec4> {
        let decode_v4 = |raw: [u16; 4]| -> B::Vec4 {
            <B::Vec4 as KernelVec4>::from_array([
                fp16_to_f32(raw[0]),
                fp16_to_f32(raw[1]),
                fp16_to_f32(raw[2]),
                fp16_to_f32(raw[3]),
            ])
        };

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
                    decode_v4(self.l_env_w_g_fp16[c - 1]),
                    decode_v4(self.l_env_w_k_fp16[c - 1]),
                )
            };
            let l = TptSvfLtvParams4 {
                g_base: <B::Vec4 as KernelVec4>::load(&self.l_g_host[c]),
                k_base: decode_v4(self.l_k_fp16[c]),
                w_g,
                w_p: decode_v4(self.l_p_w_g_fp16[c]),
                w_k,
            };
            let l_tone = SonaToneFolded3 {
                c_lp: decode_v4(self.l_tone_fp16[c][0]),
                c_bp: decode_v4(self.l_tone_fp16[c][1]),
                c_u: decode_v4(self.l_tone_fp16[c][2]),
            };
            let mut m_cols = [[0.0_f32; 4]; 4];
            let mut col = 0_usize;
            while col < 4 {
                let mut row = 0_usize;
                while row < 4 {
                    m_cols[col][row] = fp16_to_f32(self.m_cols_fp16[c][col][row]);
                    row += 1;
                }
                col += 1;
            }
            let m = MixMParams {
                cols: m_cols,
                ms_couple: fp16_to_f32(self.m_ms_couple_fp16[c]),
            };
            let vca = if (self.vca_active_mask & (1 << c)) == 0 {
                UnifiedLogKneeVcaParamsVec4::idle()
            } else if c == 0 {
                UnifiedLogKneeVcaParamsVec4 {
                    theta_lin: decode_v4(self.d0_vca_inline_fp16[0]),
                    c_knee: decode_v4(self.d0_vca_inline_fp16[1]),
                    l_scale: decode_v4(self.d0_vca_inline_fp16[2]),
                    slope: decode_v4(self.d0_vca_inline_fp16[3]),
                    b_makeup: decode_v4(self.d0_vca_inline_fp16[4]),
                }
            } else {
                let cv = &cold.cells_vca_1_to_3[c - 1];
                UnifiedLogKneeVcaParamsVec4 {
                    theta_lin: decode_v4(cv[0]),
                    c_knee: decode_v4(cv[1]),
                    l_scale: decode_v4(cv[2]),
                    slope: decode_v4(cv[3]),
                    b_makeup: decode_v4(cv[4]),
                }
            };
            let d = DynDParams4 {
                alpha: <B::Vec4 as KernelVec4>::load(&self.d_alpha[c]),
                beta_signed: decode_v4(self.d_beta_signed_fp16[c]),
                beta_rect: decode_v4(self.d_beta_rect_fp16[c]),
                stereo_link: decode_v4(self.d_stereo_link_fp16[c]),
                vca,
                w_p: decode_v4(self.d_w_p_fp16[c]),
                b_dyn: decode_v4(self.d_b_dyn_fp16[c]),
            };
            let s = ShapeSParams4 {
                drive: decode_v4(self.s_drive_fp16[c]),
                g_even: decode_v4(self.s_g_even_fp16[c]),
                wf_mix: decode_v4(self.s_wf_mix_fp16[c]),
                lin_mix: decode_v4(self.s_lin_mix_fp16[c]),
            };
            cells[c] = StripCellParams4 { l, l_tone, m, d, s };
            c += 1;
        }

        let l4 = TptSvfLtvParams4 {
            g_base: <B::Vec4 as KernelVec4>::load(&self.l_g_host[4]),
            k_base: decode_v4(self.l_k_fp16[4]),
            w_g: decode_v4(self.l_env_w_g_fp16[3]),
            w_p: decode_v4(self.l_p_w_g_fp16[4]),
            w_k: decode_v4(self.l_env_w_k_fp16[3]),
        };

        StripParamsV5 {
            w_in_mid: decode_v4(self.w_in_mid_fp16),
            w_in_side: decode_v4(self.w_in_side_fp16),
            cells,
            l4,
            w_ro: self.w_ro_eff,
            g_strip: self.g_strip,
        }
    }
}

/// Cold per-strip continuous-time bases, `z_stage[16]` modulation weights, `W_ro_head[8][2][24]`,
/// and gated Cells `1..3` VCA parameters stored in `SonaColdTail`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripColdMeta {
    /// Base continuous-time cutoffs `fc_hz` (`2^{log2_fc_hz}`) across `L_0..L_4` (`[5][4]`).
    pub base_l_fc_hz: [[f32; 4]; SONA_V5_STAGES_L],
    /// Base `L_0..L_4` passive damping `k` (`[5][4]`).
    pub base_l_k: [[f32; 4]; SONA_V5_STAGES_L],
    /// Base `D_0..D_3` continuous-time decay rates `tau_inv_hz >= 0.0` (`[4][4]`).
    pub base_d_tau_inv_hz: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Base `D_0..D_3` dynamic bias `b_dyn` (`[4][4]`).
    pub base_d_b_dyn: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Base `S_0..S_3` pre-drive (`[4][4]`).
    pub base_s_drive: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Base `binary32` linear readout `W_ro_lr[2][24]`.
    pub base_w_ro_lr: [[f32; SONA_V5_FEATURES_PER_STRIP]; 2],
    /// Cold `fp16` `z_stage` cutoff octave modulation weights (`[5][4]`).
    pub z_stage_l_g_fp16: [[u16; 4]; SONA_V5_STAGES_L],
    /// Cold `fp16` `z_stage` damping modulation weights (`[5][4]`).
    pub z_stage_l_k_fp16: [[u16; 4]; SONA_V5_STAGES_L],
    /// Cold `fp16` `z_stage` drive modulation weights (`[4][4]`).
    pub z_stage_s_drive_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Cold `fp16` `z_stage` bias modulation weights (`[4][4]`).
    pub z_stage_d_bias_fp16: [[u16; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Cold `fp16` unified head readout basis `W_ro_head[8][2][24]`.
    pub w_ro_head_fp16: [[[u16; SONA_V5_FEATURES_PER_STRIP]; 2]; GRA_Z_HEAD_DIM],
    /// Cold `fp16` `UnifiedLogKneeVca` for Cells `1..3` (`[cell-1][5 params][4 lanes]`).
    pub cells_vca_1_to_3: [[[u16; 4]; 5]; 3],
    /// `true` iff all 4 `M_c` stages have zero stereo coupling `ms_couple == 0.0`.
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
            base_l_fc_hz: [[1_000.0; 4]; SONA_V5_STAGES_L],
            base_l_k: [[core::f32::consts::FRAC_1_SQRT_2; 4]; SONA_V5_STAGES_L],
            base_d_tau_inv_hz: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_d_b_dyn: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            base_s_drive: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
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

/// Hydrates a [`SonaV5AtomicStripWire`] into L1D [`AtomicStripParamsHot`] (`1,072 B`) and cold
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

    for l in 0..4 {
        hot.w_in_mid_fp16[l] = wire.w_in_mid_fp16[l].get();
        hot.w_in_side_fp16[l] = wire.w_in_side_fp16[l].get();
    }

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
            if s < SONA_V5_CELLS_PER_STRIP {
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
    let mut vca_mask = 0_u8;
    let mut lin_mask = 0_u8;
    let mut rect_masks = 0_u16;

    for c in 0..SONA_V5_CELLS_PER_STRIP {
        let mw = &wire.stages_m[c];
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
                hot.m_cols_fp16[c][col][row] = f32_to_fp16(proj.cols[col][row]);
            }
        }
        hot.m_ms_couple_fp16[c] = f32_to_fp16(proj.ms_couple);
        if proj.ms_couple != 0.0 {
            m_mono = false;
        }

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

    for ch in 0..2 {
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            let v = clamp_finite_f32(wire.w_ro_lr_f32[ch][f].get(), -64.0, 64.0, 0.0);
            cold.base_w_ro_lr[ch][f] = v;
            hot.w_ro_eff[ch][f] = v;
        }
    }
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

/// Retimes continuous-time `L_0..L_4` tangent gains and `D_0..D_3` ZOH poles on host sample-rate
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
    hot.mono_eligible = u8::from(cold.m_mono_eligible && is_w_ro_stereo_identical(&hot.w_ro_eff));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::ScalarBackend;
    use zerocopy::byteorder::little_endian::{F32, U16};

    #[test]
    fn test_strip_hot_sizes_continuous_time_hydration_ctrl_latch_and_mono_roundtrip() {
        assert_eq!(size_of::<AtomicStripStateHot>(), 720);
        assert_eq!(size_of::<AtomicStripParamsHot>(), 1_072);
        assert_eq!(
            size_of::<AtomicStripStateHot>() + size_of::<AtomicStripParamsHot>(),
            1_792
        );

        let mut wire = SonaV5AtomicStripWire::identity();
        wire.w_in_mid_fp16 = [U16::new(f32_to_fp16(0.5)); 4];
        wire.stages_l[0].log2_fc_hz = [F32::new(10.0); 4]; // 1024 Hz
        wire.stages_d[0].tau_rel_inv_hz = [F32::new(100.0); 4];
        wire.stages_s[0].drive_fp16 = [U16::new(f32_to_fp16(2.0)); 4];
        wire.w_ro_lr_f32[0][12] = F32::new(0.75);
        wire.w_ro_lr_f32[1][12] = F32::new(0.75);
        wire.z_stage_l_g_fp16[0][0] = U16::new(f32_to_fp16(1.0));
        wire.z_stage_s_drive_fp16[0][0] = U16::new(f32_to_fp16(0.5));
        wire.w_ro_head_fp16[0][0][12] = U16::new(f32_to_fp16(0.25));
        wire.w_ro_head_fp16[0][1][12] = U16::new(f32_to_fp16(0.25));

        let (mut hot_96k, cold) = hydrate_strip_from_wire(&wire, 96_000.0);
        assert_eq!(hot_96k.mono_eligible, 1);
        let g_96k = hot_96k.l_g_host[0][0];
        let a_96k = hot_96k.d_alpha[0][0];

        retime_strip_core_rate(&mut hot_96k, &cold, 384_000.0);
        assert!(hot_96k.l_g_host[0][0] < g_96k);
        assert!(hot_96k.d_alpha[0][0] > a_96k);

        // StarCenter latch preserves base_w_ro bit-for-bit.
        apply_strip_ctrl_latch(
            &mut hot_96k,
            &cold,
            &[0.0; 32],
            &[0.0; 16],
            &[0.0; 8],
            1.0,
            96_000.0,
        );
        assert_eq!(hot_96k.w_ro_eff[0][12].to_bits(), 0.75_f32.to_bits());

        // Non-zero z_stage[0] and z_head[0] modulate L_0 g, S_0 drive, and W_ro_eff.
        let mut z_st = [0.0_f32; 16];
        z_st[0] = 1.0;
        let mut z_hd = [0.0_f32; 8];
        z_hd[0] = 1.0;
        apply_strip_ctrl_latch(&mut hot_96k, &cold, &[0.0; 32], &z_st, &z_hd, 1.5, 96_000.0);
        assert_eq!(hot_96k.g_strip, 1.5);
        assert!((hot_96k.w_ro_eff[0][12] - 1.0).abs() < 1.0e-5);
        assert!(hot_96k.l_g_host[0][0] > g_96k * 1.9);
        assert!(fp16_to_f32(hot_96k.s_drive_fp16[0][0]) > 2.5);

        let kparams = hot_96k.decode_to_kernel_params::<ScalarBackend>(&cold);
        assert_eq!(kparams.g_strip, 1.5);

        // State stereo/mono load-store roundtrip is bit-exact.
        let mut st = AtomicStripStateHot::zero();
        st.l_s1[0][0] = [0.1, -0.2, 0.3, -0.4];
        st.l_s1[0][1] = st.l_s1[0][0];
        let m4 = st.load_mono4::<ScalarBackend>();
        let mut st2 = AtomicStripStateHot::zero();
        st2.store_mono4::<ScalarBackend>(&m4);
        assert_eq!(st, st2);
        let s8 = st2.load_stereo8::<ScalarBackend>();
        let mut st3 = AtomicStripStateHot::zero();
        st3.store_stereo8::<ScalarBackend>(&s8);
        assert_eq!(st, st3);
    }
}
