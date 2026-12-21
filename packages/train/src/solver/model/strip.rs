//! Double-precision (`f64`) homogeneous `SONA v5.0` `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]`
//! atomic strip representation (`SonaV5StripF64`) and lossless wire packing/unpacking against
//! `dnam_vm::bin::SonaV5AtomicStripWire` (`ADR-0030`, `ref[container.dnam.tensor-directory]`).

use dnam_kernels::{
    MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_W_P, MAX_LTV_OCT_WEIGHT, MAX_LTV_TPT_K_BASE,
    MAX_LTV_TPT_W_K, MAX_MIX_M_MS_COUPLE, MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_G_EVEN,
    MAX_SHAPE_S_HYST_ETA, MAX_SHAPE_S_HYST_RHO, MIN_SHAPE_S_ACTIVE_HYST_RHO, MixMParams,
    SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP, SONA_V5_STAGES_L, SONA_V5_STAGES_M,
    f32_to_fp16, fp16_to_f32,
};
use dnam_vm::bin::AFARS_Z_HEAD_DIM;
use dnam_vm::bin::{
    STRIP_POST_S3_MODAL_BIQUADS, STRIP_RECT_SIGN_MASK_VALID, SonaV5AtomicStripWire,
    StripDStageWire, StripLStageWire, StripMStageWire, StripSStageWire,
};
use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::{F32, U16};

/// Default cutoff `log2(1000 Hz)` used by resting identity `L` stages.
pub const DEFAULT_LOG2_FC_1KHZ: f64 = 9.965_784_284_662_087;
/// Minimum continuous-time `L` cutoff `log2(10 Hz)`.
pub const MIN_LOG2_FC_HZ: f64 = core::f64::consts::LOG2_10;
/// Maximum continuous-time `L` cutoff `log2(262_144 Hz)` (`18.0`, clamped by `0.48 * fs_core` on load).
pub const MAX_LOG2_FC_HZ: f64 = 18.0;

#[inline]
pub(crate) fn clamp_finite(v: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

#[inline]
pub(crate) fn encode_fp16(v: f64) -> U16 {
    U16::new(f32_to_fp16(if v.is_finite() { v as f32 } else { 0.0 }))
}

/// Maximum `fp16`-representable `Play-ADAA1` hysteretic blend `<= MAX_SHAPE_S_HYST_ETA` (`0.85`):
/// IEEE-754 RNE rounds `0.85_f32` up to `1741 / 2048 = 0.85009765625 > 0.85`, so clamping to
/// `435 / 512 = 0.849609375` (`0x3acc`) guarantees fail-closed `dnam-vm` arena validation passes.
pub const MAX_SHAPE_S_HYST_ETA_FP16_SAFE: f64 = 435.0 / 512.0;

const _: () = {
    assert!(MAX_SHAPE_S_HYST_ETA_FP16_SAFE <= MAX_SHAPE_S_HYST_ETA as f64);
    assert!(MAX_SHAPE_S_HYST_ETA_FP16_SAFE + (1.0 / 2048.0) > MAX_SHAPE_S_HYST_ETA as f64);
};

#[inline]
fn encode_hyst_eta_fp16(v: f64) -> U16 {
    let clamped = clamp_finite(v, 0.0, MAX_SHAPE_S_HYST_ETA_FP16_SAFE, 0.0);
    let mut bits = f32_to_fp16(clamped as f32);
    while bits > 0 && fp16_to_f32(bits) > MAX_SHAPE_S_HYST_ETA {
        bits -= 1;
    }
    U16::new(bits)
}

#[inline]
fn encode_hyst_rho_fp16(v: f64) -> U16 {
    let min_rho = f64::from(MIN_SHAPE_S_ACTIVE_HYST_RHO);
    let max_rho = f64::from(MAX_SHAPE_S_HYST_RHO);
    if !v.is_finite() || v < min_rho {
        return U16::new(0);
    }
    let mut bits = f32_to_fp16(v.min(max_rho) as f32);
    while fp16_to_f32(bits) < MIN_SHAPE_S_ACTIVE_HYST_RHO {
        bits += 1;
    }
    while bits > 0 && fp16_to_f32(bits) > MAX_SHAPE_S_HYST_RHO {
        bits -= 1;
    }
    U16::new(bits)
}

#[inline]
pub(crate) fn decode_fp16(w: U16) -> f64 {
    f64::from(fp16_to_f32(w.get()))
}

/// High-precision (`f64`) continuous-time `L` (`TPT-SVF` + folded tone + causal `e_{c-1} -> L_c`
/// + `P -> L`) stage parameters (`L_0..L_4`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripLStageF64 {
    /// Continuous-time cutoff `log2(fc_hz)` across 4 lanes (`[log2(10), 18.0]`).
    pub log2_fc_hz: [f64; 4],
    /// Passive linear `TPT-SVF` damping `k` across 4 lanes (`[0.01, 8.0]`).
    pub k: [f64; 4],
    /// Folded 3-tap tone lowpass weight `c_lp` (`[-16.0, 16.0]`).
    pub c_lp: [f64; 4],
    /// Folded 3-tap tone bandpass weight `c_bp` (`[-16.0, 16.0]`).
    pub c_bp: [f64; 4],
    /// Folded 3-tap tone direct weight `c_u` (`[-16.0, 16.0]`).
    pub c_u: [f64; 4],
    /// Causal `e_{c-1} -> L_c` cutoff octave modulation weight (`0.0` on `L_0`).
    pub env_w_g: [f64; 4],
    /// Causal `e_{c-1} -> L_c` passive damping modulation weight (`>= 0.0`, `0.0` on `L_0`).
    pub env_w_k: [f64; 4],
    /// Pooled `P -> L` carrier cutoff modulation depth.
    pub p_w_g: [f64; 4],
}

impl Default for StripLStageF64 {
    fn default() -> Self {
        Self::identity()
    }
}

impl StripLStageF64 {
    /// Returns a clean pass-through identity `L` stage (`fc = 1 kHz`, `k = 1/sqrt(2)`, `c_u = 1.0`).
    #[must_use]
    pub fn identity() -> Self {
        Self {
            log2_fc_hz: [DEFAULT_LOG2_FC_1KHZ; 4],
            k: [core::f64::consts::FRAC_1_SQRT_2; 4],
            c_lp: [0.0; 4],
            c_bp: [0.0; 4],
            c_u: [1.0; 4],
            env_w_g: [0.0; 4],
            env_w_k: [0.0; 4],
            p_w_g: [0.0; 4],
        }
    }

    /// Clamps parameters onto admissible `dnam-vm` passive `TPT-SVF` stability bounds.
    pub fn clamp_stability_bounds(&mut self, stage_idx: usize) {
        let max_k = f64::from(MAX_LTV_TPT_K_BASE);
        let max_oct = f64::from(MAX_LTV_OCT_WEIGHT);
        let max_wk = f64::from(MAX_LTV_TPT_W_K);
        for l in 0..4 {
            self.log2_fc_hz[l] = clamp_finite(
                self.log2_fc_hz[l],
                MIN_LOG2_FC_HZ,
                MAX_LOG2_FC_HZ,
                DEFAULT_LOG2_FC_1KHZ,
            );
            self.k[l] = clamp_finite(self.k[l], 0.01, max_k, core::f64::consts::FRAC_1_SQRT_2);
            self.c_lp[l] = clamp_finite(self.c_lp[l], -16.0, 16.0, 0.0);
            self.c_bp[l] = clamp_finite(self.c_bp[l], -16.0, 16.0, 0.0);
            self.c_u[l] = clamp_finite(self.c_u[l], -16.0, 16.0, 1.0);
            self.p_w_g[l] = clamp_finite(self.p_w_g[l], -max_oct, max_oct, 0.0);
            if stage_idx == 0 {
                self.env_w_g[l] = 0.0;
                self.env_w_k[l] = 0.0;
            } else {
                self.env_w_g[l] = clamp_finite(self.env_w_g[l], -max_oct, max_oct, 0.0);
                self.env_w_k[l] = clamp_finite(self.env_w_k[l], 0.0, max_wk, 0.0);
            }
        }
    }

    /// Packs this stage into a [`StripLStageWire`].
    #[must_use]
    pub fn to_wire(&self, stage_idx: usize) -> StripLStageWire {
        let mut clamped = *self;
        clamped.clamp_stability_bounds(stage_idx);
        StripLStageWire {
            log2_fc_hz: clamped.log2_fc_hz.map(|v| F32::new(v as f32)),
            k_fp16: clamped.k.map(encode_fp16),
            c_lp_fp16: clamped.c_lp.map(encode_fp16),
            c_bp_fp16: clamped.c_bp.map(encode_fp16),
            c_u_fp16: clamped.c_u.map(encode_fp16),
            env_w_g_fp16: clamped.env_w_g.map(encode_fp16),
            env_w_k_fp16: clamped.env_w_k.map(encode_fp16),
            p_w_g_fp16: clamped.p_w_g.map(encode_fp16),
        }
    }

    /// Unpacks a [`StripLStageWire`] into `f64` host precision.
    #[must_use]
    pub fn from_wire(w: &StripLStageWire) -> Self {
        Self {
            log2_fc_hz: w.log2_fc_hz.map(|v| f64::from(v.get())),
            k: w.k_fp16.map(decode_fp16),
            c_lp: w.c_lp_fp16.map(decode_fp16),
            c_bp: w.c_bp_fp16.map(decode_fp16),
            c_u: w.c_u_fp16.map(decode_fp16),
            env_w_g: w.env_w_g_fp16.map(decode_fp16),
            env_w_k: w.env_w_k_fp16.map(decode_fp16),
            p_w_g: w.p_w_g_fp16.map(decode_fp16),
        }
    }
}

/// High-precision (`f64`) contractive `M` (`4x4` lane mixer + `ms_couple`) stage parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripMStageF64 {
    /// Column-major `4x4` contractive lane matrix `cols[src][dst]` (`||M||_2 <= 1.0`).
    pub cols: [[f64; 4]; 4],
    /// Stereo M/S cross-feed coupling `[0.0, 1.0]` (`0.0` enables 4-lane mono path).
    pub ms_couple: f64,
}

impl Default for StripMStageF64 {
    fn default() -> Self {
        Self::identity()
    }
}

impl StripMStageF64 {
    /// Returns an identity `4x4` mixing stage (`M = I_4`, `ms_couple = 0.0`).
    #[must_use]
    pub fn identity() -> Self {
        Self {
            cols: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            ms_couple: 0.0,
        }
    }

    /// Projects `cols` onto `||M||_2 <= 1.0` via `MixMParams::from_cols_contractive` and clamps `ms_couple`.
    pub fn clamp_stability_bounds(&mut self) {
        let raw_cols: [[f32; 4]; 4] = self
            .cols
            .map(|c| c.map(|v| clamp_finite(v, -16.0, 16.0, 0.0) as f32));
        let ms = clamp_finite(self.ms_couple, 0.0, f64::from(MAX_MIX_M_MS_COUPLE), 0.0) as f32;
        let proj = MixMParams::from_cols_contractive(raw_cols, ms);
        self.cols = proj.cols.map(|c| c.map(f64::from));
        self.ms_couple = f64::from(proj.ms_couple);
    }

    /// Packs this stage into a [`StripMStageWire`].
    #[must_use]
    pub fn to_wire(&self) -> StripMStageWire {
        let mut clamped = *self;
        clamped.clamp_stability_bounds();
        StripMStageWire {
            cols_fp16: clamped.cols.map(|col| col.map(encode_fp16)),
            ms_couple_fp16: encode_fp16(clamped.ms_couple),
            reserved: U16::new(0),
        }
    }

    /// Unpacks a [`StripMStageWire`] into `f64` host precision.
    #[must_use]
    pub fn from_wire(w: &StripMStageWire) -> Self {
        Self {
            cols: w.cols_fp16.map(|col| col.map(decode_fp16)),
            ms_couple: decode_fp16(w.ms_couple_fp16),
        }
    }
}

/// High-precision (`f64`) continuous-time `D` (ballistic/signed-flux + `UnifiedLogKneeVca` +
/// `stereo_link` + `P -> D` + `b_dyn`) stage parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripDStageF64 {
    /// Continuous-time attack decay rate `tau_atk_inv_hz >= 0.0` (`s^-1`).
    pub tau_atk_inv_hz: [f64; 4],
    /// Continuous-time release decay rate `tau_rel_inv_hz >= 0.0` (`s^-1`).
    pub tau_rel_inv_hz: [f64; 4],
    /// Signed-flux detector weight `beta_signed`.
    pub beta_signed: [f64; 4],
    /// Rectified envelope detector weight `beta_rect >= 0.0`.
    pub beta_rect: [f64; 4],
    /// Inter-channel stereo link blend `[0.0, 1.0]`.
    pub stereo_link: [f64; 4],
    /// `UnifiedLogKneeVca` linear threshold `theta_lin >= 0.0`.
    pub vca_theta_lin: [f64; 4],
    /// `UnifiedLogKneeVca` soft-knee width `c_knee >= 1e-4`.
    pub vca_c_knee: [f64; 4],
    /// `UnifiedLogKneeVca` log-domain scale `l_scale`.
    pub vca_l_scale: [f64; 4],
    /// `UnifiedLogKneeVca` bidirectional slope `[-4.0, 4.0]`.
    pub vca_slope: [f64; 4],
    /// `UnifiedLogKneeVca` makeup gain `b_makeup` (`[-5.0, 4.0]`).
    pub vca_b_makeup: [f64; 4],
    /// Pooled `P -> D` AM/ring-mod depth `w_p`.
    pub w_p: [f64; 4],
    /// Zero-at-silence dynamic bias weight `b_dyn`.
    pub b_dyn: [f64; 4],
}

impl Default for StripDStageF64 {
    fn default() -> Self {
        Self::identity()
    }
}

impl StripDStageF64 {
    /// Returns a neutral unity-gain `D` stage (`tau_inv = 0`, `slope = 0`, `b_makeup = 0`).
    #[must_use]
    pub fn identity() -> Self {
        Self {
            tau_atk_inv_hz: [0.0; 4],
            tau_rel_inv_hz: [0.0; 4],
            beta_signed: [0.0; 4],
            beta_rect: [0.0; 4],
            stereo_link: [0.0; 4],
            vca_theta_lin: [1.0; 4],
            vca_c_knee: [1.0; 4],
            vca_l_scale: [1.0; 4],
            vca_slope: [0.0; 4],
            vca_b_makeup: [0.0; 4],
            w_p: [0.0; 4],
            b_dyn: [0.0; 4],
        }
    }

    /// Clamps parameters onto admissible `dnam-vm` dynamics/VCA stability bounds.
    pub fn clamp_stability_bounds(&mut self) {
        let max_beta = f64::from(MAX_DYN_D_BETA);
        let max_wp = f64::from(MAX_DYN_D_W_P);
        let max_bdyn = f64::from(MAX_DYN_D_B_DYN);
        for l in 0..4 {
            self.tau_atk_inv_hz[l] = clamp_finite(self.tau_atk_inv_hz[l], 0.0, 1.0e6, 0.0);
            self.tau_rel_inv_hz[l] = clamp_finite(self.tau_rel_inv_hz[l], 0.0, 1.0e6, 0.0);
            self.beta_signed[l] = clamp_finite(self.beta_signed[l], -max_beta, max_beta, 0.0);
            self.beta_rect[l] = clamp_finite(self.beta_rect[l], 0.0, max_beta, 0.0);
            self.stereo_link[l] = clamp_finite(self.stereo_link[l], 0.0, 1.0, 0.0);
            self.vca_theta_lin[l] = clamp_finite(self.vca_theta_lin[l], 0.0, 64.0, 1.0);
            self.vca_c_knee[l] = clamp_finite(self.vca_c_knee[l], 1.0e-3, 64.0, 1.0);
            self.vca_l_scale[l] = clamp_finite(self.vca_l_scale[l], -16.0, 16.0, 1.0);
            self.vca_slope[l] = clamp_finite(self.vca_slope[l], -4.0, 4.0, 0.0);
            self.vca_b_makeup[l] = clamp_finite(self.vca_b_makeup[l], -5.0, 4.0, 0.0);
            self.w_p[l] = clamp_finite(self.w_p[l], -max_wp, max_wp, 0.0);
            self.b_dyn[l] = clamp_finite(self.b_dyn[l], -max_bdyn, max_bdyn, 0.0);
        }
    }

    /// Packs this stage into a [`StripDStageWire`].
    #[must_use]
    pub fn to_wire(&self) -> StripDStageWire {
        let mut clamped = *self;
        clamped.clamp_stability_bounds();
        StripDStageWire {
            tau_atk_inv_hz: clamped.tau_atk_inv_hz.map(|v| F32::new(v as f32)),
            tau_rel_inv_hz: clamped.tau_rel_inv_hz.map(|v| F32::new(v as f32)),
            beta_signed_fp16: clamped.beta_signed.map(encode_fp16),
            beta_rect_fp16: clamped.beta_rect.map(encode_fp16),
            stereo_link_fp16: clamped.stereo_link.map(encode_fp16),
            vca_theta_lin_fp16: clamped.vca_theta_lin.map(encode_fp16),
            vca_c_knee_fp16: clamped.vca_c_knee.map(encode_fp16),
            vca_l_scale_fp16: clamped.vca_l_scale.map(encode_fp16),
            vca_slope_fp16: clamped.vca_slope.map(encode_fp16),
            vca_b_makeup_fp16: clamped.vca_b_makeup.map(encode_fp16),
            w_p_fp16: clamped.w_p.map(encode_fp16),
            b_dyn_fp16: clamped.b_dyn.map(encode_fp16),
        }
    }

    /// Unpacks a [`StripDStageWire`] into `f64` host precision.
    #[must_use]
    pub fn from_wire(w: &StripDStageWire) -> Self {
        Self {
            tau_atk_inv_hz: w.tau_atk_inv_hz.map(|v| f64::from(v.get())),
            tau_rel_inv_hz: w.tau_rel_inv_hz.map(|v| f64::from(v.get())),
            beta_signed: w.beta_signed_fp16.map(decode_fp16),
            beta_rect: w.beta_rect_fp16.map(decode_fp16),
            stereo_link: w.stereo_link_fp16.map(decode_fp16),
            vca_theta_lin: w.vca_theta_lin_fp16.map(decode_fp16),
            vca_c_knee: w.vca_c_knee_fp16.map(decode_fp16),
            vca_l_scale: w.vca_l_scale_fp16.map(decode_fp16),
            vca_slope: w.vca_slope_fp16.map(decode_fp16),
            vca_b_makeup: w.vca_b_makeup_fp16.map(decode_fp16),
            w_p: w.w_p_fp16.map(decode_fp16),
            b_dyn: w.b_dyn_fp16.map(decode_fp16),
        }
    }
}

/// High-precision (`f64`) `S` (`AlgADAA1(4096, NR3)` + demagnetized `Play-ADAA1` + `g_even` +
/// `C^2` wavefolder + `lin_mix` + `rect_sign_mask`) stage parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripSStageF64 {
    /// Pre-activation linear drive `[0.0, 32.0]`.
    pub drive: [f64; 4],
    /// Zero-DC even harmonic mix `g_even`.
    pub g_even: [f64; 4],
    /// Unsigned `C^2` wavefolder blend ratio `[0.0, 1.0]`.
    pub wf_mix: [f64; 4],
    /// Delay-matched linear bypass mix `[0.0, 1.0]`.
    pub lin_mix: [f64; 4],
    /// Demagnetized `Play-ADAA1` half-backlash radius (`0.0` disabled or `[0.02, 4.0]`).
    pub hyst_rho: [f64; 4],
    /// Demagnetized `Play-ADAA1` hysteretic blend ratio (`[0.0, 0.85]`, `(1 - eta) >= 0.15`).
    pub hyst_eta: [f64; 4],
    /// Explicit per-lane rectifier sign bitmask (`bits 0..=3`: `1 => -1.0`, `0 => +1.0`).
    pub rect_sign_mask: u16,
}

impl Default for StripSStageF64 {
    fn default() -> Self {
        Self::identity()
    }
}

impl StripSStageF64 {
    /// Returns a linear delay-matched `S` bypass stage (`drive = 0`, `lin_mix = 1.0`).
    #[must_use]
    pub fn identity() -> Self {
        Self {
            drive: [0.0; 4],
            g_even: [0.0; 4],
            wf_mix: [0.0; 4],
            lin_mix: [1.0; 4],
            hyst_rho: [0.0; 4],
            hyst_eta: [0.0; 4],
            rect_sign_mask: 0,
        }
    }

    /// Clamps parameters onto admissible `dnam-vm` waveshaper and `Play-ADAA1` bounds.
    pub fn clamp_stability_bounds(&mut self) {
        let max_drv = f64::from(MAX_SHAPE_S_DRIVE);
        let max_even = f64::from(MAX_SHAPE_S_G_EVEN);
        let min_rho = f64::from(MIN_SHAPE_S_ACTIVE_HYST_RHO);
        let max_rho = f64::from(MAX_SHAPE_S_HYST_RHO);
        let max_eta = MAX_SHAPE_S_HYST_ETA_FP16_SAFE;
        for l in 0..4 {
            self.drive[l] = clamp_finite(self.drive[l], 0.0, max_drv, 0.0);
            self.g_even[l] = clamp_finite(self.g_even[l], -max_even, max_even, 0.0);
            self.wf_mix[l] = clamp_finite(self.wf_mix[l], 0.0, 1.0, 0.0);
            self.lin_mix[l] = clamp_finite(self.lin_mix[l], 0.0, 1.0, 1.0);
            self.hyst_rho[l] = if self.hyst_rho[l].is_finite() && self.hyst_rho[l] >= min_rho {
                self.hyst_rho[l].min(max_rho)
            } else {
                0.0
            };
            self.hyst_eta[l] = clamp_finite(self.hyst_eta[l], 0.0, max_eta, 0.0);
        }
        self.rect_sign_mask &= STRIP_RECT_SIGN_MASK_VALID;
    }

    /// Packs this stage into a [`StripSStageWire`].
    #[must_use]
    pub fn to_wire(&self) -> StripSStageWire {
        let mut clamped = *self;
        clamped.clamp_stability_bounds();
        StripSStageWire {
            drive_fp16: clamped.drive.map(encode_fp16),
            g_even_fp16: clamped.g_even.map(encode_fp16),
            wf_mix_fp16: clamped.wf_mix.map(encode_fp16),
            lin_mix_fp16: clamped.lin_mix.map(encode_fp16),
            rect_sign_mask: U16::new(clamped.rect_sign_mask & STRIP_RECT_SIGN_MASK_VALID),
        }
    }

    /// Unpacks a [`StripSStageWire`] into `f64` host precision (`hyst_rho`/`hyst_eta` live in
    /// the parent [`SonaV5AtomicStripWire`] and are populated by [`SonaV5StripF64::from_wire`]).
    #[must_use]
    pub fn from_wire(w: &StripSStageWire) -> Self {
        Self {
            drive: w.drive_fp16.map(decode_fp16),
            g_even: w.g_even_fp16.map(decode_fp16),
            wf_mix: w.wf_mix_fp16.map(decode_fp16),
            lin_mix: w.lin_mix_fp16.map(decode_fp16),
            hyst_rho: [0.0; 4],
            hyst_eta: [0.0; 4],
            rect_sign_mask: w.rect_sign_mask.get() & STRIP_RECT_SIGN_MASK_VALID,
        }
    }
}

/// Complete high-precision (`f64`) homogeneous `SONA v5.0`
/// `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` atomic strip matching
/// `dnam_vm::bin::SonaV5AtomicStripWire`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SonaV5StripF64 {
    /// Direct Mid input projection weights for `u_in` (`0.5 * (L + R)`).
    pub w_in_mid: [f64; 4],
    /// Direct Side input projection weights for `u_in` (`0.5 * (L - R)`).
    pub w_in_side: [f64; 4],
    /// Causal lower-tier Strip-Highway Mid projection weights for `s_core_<t`.
    pub w_hwy_mid: [f64; 4],
    /// Causal lower-tier Strip-Highway Side projection weights for `s_core_<t`.
    pub w_hwy_side: [f64; 4],
    /// Tier-causal `1x` `T` return Mid projection weights for `v_T` (`tau >= 4`).
    pub w_vt_mid: [f64; 4],
    /// Tier-causal `1x` `T` return Side projection weights for `v_T` (`tau >= 4`).
    pub w_vt_side: [f64; 4],
    /// Six `L` linear filter stages (`L_0..L_5`).
    pub stages_l: [StripLStageF64; SONA_V5_STAGES_L],
    /// Five `M` cross-lane mixing stages (`M_0..M_4`).
    pub stages_m: [StripMStageF64; SONA_V5_STAGES_M],
    /// Four `D` bidirectional dynamics/VCA stages (`D_0..D_3`).
    pub stages_d: [StripDStageF64; SONA_V5_CELLS_PER_STRIP],
    /// Four `S` static waveshaper stages (`S_0..S_3`).
    pub stages_s: [StripSStageF64; SONA_V5_CELLS_PER_STRIP],
    /// Reciprocal post-`S_3` `[L_4(0..4), L_5(0..4)]` modal excitation gauge factors (`default 1.0`).
    pub post_s3_b_modal: [f64; STRIP_POST_S3_MODAL_BIQUADS],
    /// Base linear readout `[0=L, 1=R][28 features]` (`binary32` on wire).
    pub w_ro_lr: [[f64; SONA_V5_FEATURES_PER_STRIP]; 2],
    /// Unified cold `fp16` `SO(8)`-closed head readout basis `[mode 0..8][ch 0..2][feat 0..28]`.
    pub w_ro_head: [[[f64; SONA_V5_FEATURES_PER_STRIP]; 2]; AFARS_Z_HEAD_DIM],
}

impl Default for SonaV5StripF64 {
    fn default() -> Self {
        Self::identity()
    }
}

impl SonaV5StripF64 {
    /// Constructs a resting-identity silent strip (`L = I, M = I, D = I, S = bypass, W_ro = 0`).
    #[must_use]
    pub fn identity() -> Self {
        Self {
            w_in_mid: [0.0; 4],
            w_in_side: [0.0; 4],
            w_hwy_mid: [0.0; 4],
            w_hwy_side: [0.0; 4],
            w_vt_mid: [0.0; 4],
            w_vt_side: [0.0; 4],
            stages_l: [StripLStageF64::identity(); SONA_V5_STAGES_L],
            stages_m: [StripMStageF64::identity(); SONA_V5_STAGES_M],
            stages_d: [StripDStageF64::identity(); SONA_V5_CELLS_PER_STRIP],
            stages_s: [StripSStageF64::identity(); SONA_V5_CELLS_PER_STRIP],
            post_s3_b_modal: [1.0; STRIP_POST_S3_MODAL_BIQUADS],
            w_ro_lr: [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2],
            w_ro_head: [[[0.0; SONA_V5_FEATURES_PER_STRIP]; 2]; AFARS_Z_HEAD_DIM],
        }
    }

    /// Returns `true` when this strip accepts non-zero tier-causal `v_T` ingress (`w_vt_* != 0`).
    #[inline]
    #[must_use]
    pub fn has_vt_return(&self) -> bool {
        self.w_vt_mid
            .iter()
            .chain(&self.w_vt_side)
            .any(|&w| w.abs() > 0.0)
    }

    /// Returns `true` when this strip satisfies the `1->1` 4-lane mono fast-path contract
    /// (`w_*_side == 0`, `ms_couple == 0`, and `w_ro_lr[0] == w_ro_lr[1]`).
    #[must_use]
    pub fn is_mono_4lane_eligible(&self) -> bool {
        self.w_in_side.iter().all(|&v| v == 0.0)
            && self.w_hwy_side.iter().all(|&v| v == 0.0)
            && self.w_vt_side.iter().all(|&v| v == 0.0)
            && self.stages_m.iter().all(|m| m.ms_couple == 0.0)
            && self.w_ro_lr[0]
                .iter()
                .zip(&self.w_ro_lr[1])
                .all(|(&l, &r)| (l as f32).to_bits() == (r as f32).to_bits())
    }

    /// Clamps all strip parameters onto admissible `dnam-vm` stability and contract bounds.
    pub fn clamp_stability_bounds(&mut self) {
        for l in 0..4 {
            self.w_in_mid[l] = clamp_finite(self.w_in_mid[l], -16.0, 16.0, 0.0);
            self.w_in_side[l] = clamp_finite(self.w_in_side[l], -16.0, 16.0, 0.0);
            self.w_hwy_mid[l] = clamp_finite(self.w_hwy_mid[l], -16.0, 16.0, 0.0);
            self.w_hwy_side[l] = clamp_finite(self.w_hwy_side[l], -16.0, 16.0, 0.0);
            self.w_vt_mid[l] = clamp_finite(self.w_vt_mid[l], -16.0, 16.0, 0.0);
            self.w_vt_side[l] = clamp_finite(self.w_vt_side[l], -16.0, 16.0, 0.0);
        }
        for (s, st) in self.stages_l.iter_mut().enumerate() {
            st.clamp_stability_bounds(s);
        }
        for m in &mut self.stages_m {
            m.clamp_stability_bounds();
        }
        for d in &mut self.stages_d {
            d.clamp_stability_bounds();
        }
        for s in &mut self.stages_s {
            s.clamp_stability_bounds();
        }
        for b in &mut self.post_s3_b_modal {
            *b = if !b.is_finite() || *b == 0.0 {
                1.0
            } else {
                b.clamp(0.0625, 16.0)
            };
        }
        for ch in 0..2 {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                self.w_ro_lr[ch][f] = clamp_finite(self.w_ro_lr[ch][f], -64.0, 64.0, 0.0);
            }
        }
        for k in 0..AFARS_Z_HEAD_DIM {
            for ch in 0..2 {
                for f in 0..SONA_V5_FEATURES_PER_STRIP {
                    self.w_ro_head[k][ch][f] =
                        clamp_finite(self.w_ro_head[k][ch][f], -64.0, 64.0, 0.0);
                }
            }
        }
    }

    /// Snaps all fields in-place to their exact `SonaV5AtomicStripWire` (`f32`/`fp16`) precision.
    pub fn snap_to_wire_precision(&mut self) {
        let w = self.to_wire();
        *self = Self::from_wire(&w);
    }

    /// Packs this strip into a declarative `2,624 B` [`SonaV5AtomicStripWire`].
    #[must_use]
    pub fn to_wire(&self) -> SonaV5AtomicStripWire {
        let mut c = *self;
        c.clamp_stability_bounds();
        let mut wire = SonaV5AtomicStripWire::new_zeroed();
        wire.w_in_mid_fp16 = c.w_in_mid.map(encode_fp16);
        wire.w_in_side_fp16 = c.w_in_side.map(encode_fp16);
        wire.w_hwy_mid_fp16 = c.w_hwy_mid.map(encode_fp16);
        wire.w_hwy_side_fp16 = c.w_hwy_side.map(encode_fp16);
        wire.w_vt_mid_fp16 = c.w_vt_mid.map(encode_fp16);
        wire.w_vt_side_fp16 = c.w_vt_side.map(encode_fp16);
        wire.stages_l = core::array::from_fn(|s| c.stages_l[s].to_wire(s));
        wire.stages_m = core::array::from_fn(|i| c.stages_m[i].to_wire());
        wire.stages_d = core::array::from_fn(|i| c.stages_d[i].to_wire());
        wire.stages_s = core::array::from_fn(|i| c.stages_s[i].to_wire());
        wire.post_s3_b_modal_f32 = c.post_s3_b_modal.map(|v| F32::new(v as f32));
        wire.w_ro_lr_f32 = c.w_ro_lr.map(|row| row.map(|v| F32::new(v as f32)));
        // Legacy z_stage slots remain zero-filled reserved bytes under AFARS (`ADR-0030`).
        wire.w_ro_head_fp16 = c.w_ro_head.map(|mode| mode.map(|ch| ch.map(encode_fp16)));
        wire.hyst_rho_fp16 =
            core::array::from_fn(|i| c.stages_s[i].hyst_rho.map(encode_hyst_rho_fp16));
        wire.hyst_eta_fp16 =
            core::array::from_fn(|i| c.stages_s[i].hyst_eta.map(encode_hyst_eta_fp16));
        wire
    }

    /// Unpacks a [`SonaV5AtomicStripWire`] into `f64` host precision.
    #[must_use]
    pub fn from_wire(w: &SonaV5AtomicStripWire) -> Self {
        Self {
            w_in_mid: w.w_in_mid_fp16.map(decode_fp16),
            w_in_side: w.w_in_side_fp16.map(decode_fp16),
            w_hwy_mid: w.w_hwy_mid_fp16.map(decode_fp16),
            w_hwy_side: w.w_hwy_side_fp16.map(decode_fp16),
            w_vt_mid: w.w_vt_mid_fp16.map(decode_fp16),
            w_vt_side: w.w_vt_side_fp16.map(decode_fp16),
            stages_l: core::array::from_fn(|s| StripLStageF64::from_wire(&w.stages_l[s])),
            stages_m: core::array::from_fn(|i| StripMStageF64::from_wire(&w.stages_m[i])),
            stages_d: core::array::from_fn(|i| StripDStageF64::from_wire(&w.stages_d[i])),
            stages_s: core::array::from_fn(|i| {
                let mut st = StripSStageF64::from_wire(&w.stages_s[i]);
                st.hyst_rho = w.hyst_rho_fp16[i].map(decode_fp16);
                st.hyst_eta = w.hyst_eta_fp16[i].map(decode_fp16);
                st
            }),
            post_s3_b_modal: w.post_s3_b_modal_f32.map(|v| {
                let raw = f64::from(v.get());
                if !raw.is_finite() || raw == 0.0 {
                    1.0
                } else {
                    raw.clamp(0.0625, 16.0)
                }
            }),
            w_ro_lr: w.w_ro_lr_f32.map(|row| row.map(|v| f64::from(v.get()))),
            w_ro_head: w
                .w_ro_head_fp16
                .map(|mode| mode.map(|ch| ch.map(decode_fp16))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_strip_f64_wire_roundtrip_and_mono_eligibility() {
        let mut s = SonaV5StripF64::identity();
        assert!(s.is_mono_4lane_eligible());
        s.w_in_mid = [1.0, 0.5, -0.25, 0.125];
        s.stages_l[0].log2_fc_hz = [7.0, 9.0, 11.0, 13.0];
        s.stages_l[1].env_w_g = [0.25, -0.25, 0.5, -0.5];
        s.stages_l[1].env_w_k = [0.1, 0.2, 0.3, 0.4];
        s.stages_m[0].ms_couple = 0.25;
        s.stages_d[0].tau_rel_inv_hz = [40.0, 80.0, 120.0, 200.0];
        s.stages_d[0].vca_slope = [0.5, -0.25, 0.0, 1.0];
        s.stages_s[0].drive = [2.0, 4.0, 1.5, 0.5];
        s.stages_s[0].lin_mix = [0.0, 0.25, 0.5, 1.0];
        s.stages_s[0].hyst_rho = [0.25, 0.5, 0.0, 1.25];
        s.stages_s[0].hyst_eta = [0.45, 0.75, 0.0, 0.85];
        s.stages_s[0].rect_sign_mask = 0x000A;
        s.w_ro_lr[0][0] = 0.75;
        s.w_ro_lr[1][0] = -0.5;
        assert!(!s.is_mono_4lane_eligible());

        s.snap_to_wire_precision();
        let w = s.to_wire();
        let decoded = SonaV5StripF64::from_wire(&w);
        assert_eq!(decoded, s);
        // Confirm boundary `hyst_eta = 0.85` and `hyst_rho = 0.02 / 4.0` pass fail-closed VM arena validation.
        let mut model = crate::solver::model::SonaV5ModelF64::new(48_000.0);
        model.strips[0] = s;
        model.strips[0].stages_s[0].hyst_rho = [0.02, 0.0199, 4.0, 9.0];
        model.strips[0].stages_s[0].hyst_eta = [0.85, 0.8501, 0.0, 2.0];
        let bin = crate::solver::model::encode_v5_model_to_dnam_bin(&model, dnam_vm::Tier::Lite)
            .expect("boundary hyst_rho/hyst_eta must pass fail-closed dnam-vm arena validation");
        let rt = crate::solver::model::decode_dnam_bin_to_v5_model(&bin).unwrap();
        assert!(rt.strips[0].stages_s[0].hyst_eta[0] <= f64::from(MAX_SHAPE_S_HYST_ETA));
        assert!(rt.strips[0].stages_s[0].hyst_eta[0] >= 0.849);
        assert_eq!(rt.strips[0].stages_s[0].hyst_rho[1], 0.0);
        assert!(rt.strips[0].stages_s[0].hyst_rho[0] >= f64::from(MIN_SHAPE_S_ACTIVE_HYST_RHO));
    }
}
