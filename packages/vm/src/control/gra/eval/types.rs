//! `ControlBus v4 (GRA)` weight, static-cache, and unpacked output data structures (`#![no_std]`,
//! `!alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use crate::math::clamp_finite_f32;

use super::super::{
    ANCHOR_MARGIN_MAX, ANCHOR_MARGIN_MIN, GRA_MAX_D, GRA_MAX_XI, GRA_NUM_OP_T_MODS, GRA_NUM_STRIPS,
    GRA_OFF_G_STRIP, GRA_OFF_OP_T_Q, GRA_OFF_SLOT31_R, GRA_OFF_Z_HEAD, GRA_OFF_Z_STAGE,
    GRA_OUT_DELTA_DIM, GRA_Z_HEAD_DIM, GRA_Z_STAGE_DIM, GraTierProfile, STAGE_TARGET_SLOTS_COUNT,
    TRUST_RAD_MAX, TRUST_RAD_MIN,
};

/// Bilinear dynamic/inertia gate weights (`Stage 4`) stored cleanly without heap allocation.
///
/// Legacy `41 x 8` fields remain directly intact alongside `ADR-0028` `67 x 12` Quad-LFO,
/// Log-`u8` inertia LUT, causal lower-triangular LFO-FM, and sparse-row acceleration fields.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraDynGateWeights<const D_CAP: usize> {
    pub w_lfo_base: [f32; 4],
    pub w_knob_lfo: [[f32; D_CAP]; 4],
    pub lfo_rate_knob: [f32; D_CAP],
    pub alpha_up: f32,
    pub alpha_dn: f32,
    pub w_env_base: [f32; 4],
    pub w_knob_env: [[f32; D_CAP]; 4],
    pub env_pade_den: [f32; 4],
    pub dyn_to_out: [[f32; 8]; GRA_OUT_DELTA_DIM],
    /// Static bias gain for extended LFO channels `[LFO2_cos, LFO2_sin, LFO3_cos, LFO3_sin]`.
    pub w_lfo_base_ext: [f32; 4],
    /// Knob-to-LFO gain weights for LFO `2..3` quadrature channels.
    pub w_knob_lfo_ext: [[f32; D_CAP]; 4],
    /// Knob-to-rate weights for LFO `1..3` (`lfo_rate_knob` holds LFO `0`).
    pub lfo_rate_knobs_ext: [[f32; D_CAP]; 3],
    /// Extended `67 x 4` output coupling for `[LFO2_cos, LFO2_sin, LFO3_cos, LFO3_sin]`.
    pub dyn_to_out_lfo_ext: [[f32; 4]; GRA_OUT_DELTA_DIM],
    /// Nominal `3 kHz` inertia attack coefficients per oscillator `0..3`.
    pub lfo_alpha_up_3k: [f32; 4],
    /// Nominal `3 kHz` inertia release coefficients per oscillator `0..3`.
    pub lfo_alpha_dn_3k: [f32; 4],
    /// Log-`u8` LUT attack indices per oscillator `0..3`.
    pub lfo_alpha_up_q8: [u8; 4],
    /// Log-`u8` LUT release indices per oscillator `0..3`.
    pub lfo_alpha_dn_q8: [u8; 4],
    /// Nominal frequency/increment values for LFO `2..3`.
    pub lfo_dphi_train_ext: [f32; 2],
    /// Chebyshev-2 waveform skewness parameters for LFO `2..3`.
    pub lfo_skew_ext: [f32; 2],
    /// Active oscillator bitmask (`bit j` = LFO `j` enabled in Quad-LFO mode).
    pub lfo_active_mask: u8,
    /// Per-oscillator octave-rate modulation bitmask (`bit j`: exponential octave vs linear-Hz/Brake).
    pub lfo_rate_oct_mask: u8,
    /// True when the loaded `GRA` block activates the `12`-ch x `67`-row Quad-LFO bank.
    pub quad_lfo_active: bool,
    /// True when `LOG_INERTIA_ALPHA_3K_LUT` hydration is active.
    pub log_inertia_active: bool,
    /// Strictly lower-triangular causal LFO-to-LFO FM matrix `[w10, w20, w21, w30, w31, w32]`.
    pub lfo_fm_lt: [f32; 6],
    /// Sparse list of `67`-delta rows with any non-zero Stage 4 coupling weight.
    pub active_dyn_rows: [u8; GRA_OUT_DELTA_DIM],
    /// Count of valid entries in `active_dyn_rows` (`<= 67`).
    pub active_dyn_len: u8,
    /// When true, `eval_gra_dynamic_stage*` skips inactive rows in `O(active_dyn_len)`.
    pub active_dyn_mask_built: bool,
}

impl<const D_CAP: usize> Default for GraDynGateWeights<D_CAP> {
    fn default() -> Self {
        Self::zeros()
    }
}

impl<const D_CAP: usize> GraDynGateWeights<D_CAP> {
    /// Returns zero-initialized identity/no-op dynamic gate weights.
    #[must_use]
    pub const fn zeros() -> Self {
        Self {
            w_lfo_base: [0.0; 4],
            w_knob_lfo: [[0.0; D_CAP]; 4],
            lfo_rate_knob: [0.0; D_CAP],
            alpha_up: 0.5,
            alpha_dn: 0.25,
            w_env_base: [0.0; 4],
            w_knob_env: [[0.0; D_CAP]; 4],
            env_pade_den: [0.0; 4],
            dyn_to_out: [[0.0; 8]; GRA_OUT_DELTA_DIM],
            w_lfo_base_ext: [0.0; 4],
            w_knob_lfo_ext: [[0.0; D_CAP]; 4],
            lfo_rate_knobs_ext: [[0.0; D_CAP]; 3],
            dyn_to_out_lfo_ext: [[0.0; 4]; GRA_OUT_DELTA_DIM],
            lfo_alpha_up_3k: [0.5; 4],
            lfo_alpha_dn_3k: [0.25; 4],
            lfo_alpha_up_q8: [239; 4],
            lfo_alpha_dn_q8: [223; 4],
            lfo_dphi_train_ext: [0.0; 2],
            lfo_skew_ext: [0.0; 2],
            lfo_active_mask: 0x03,
            lfo_rate_oct_mask: 0,
            quad_lfo_active: false,
            log_inertia_active: false,
            lfo_fm_lt: [0.0; 6],
            active_dyn_rows: [0; GRA_OUT_DELTA_DIM],
            active_dyn_len: 0,
            active_dyn_mask_built: false,
        }
    }

    /// Scans `dyn_to_out` (and `dyn_to_out_lfo_ext` when active) at load/edit time to populate
    /// `active_dyn_rows[..active_dyn_len]` so sparse models incur zero wasted Stage 4 MACs.
    pub fn rebuild_active_dyn_rows(&mut self) {
        let mut len = 0_usize;
        for row in 0..GRA_OUT_DELTA_DIM {
            let mut nonzero = self.dyn_to_out[row].iter().any(|&w| w != 0.0);
            if self.quad_lfo_active && !nonzero {
                nonzero = self.dyn_to_out_lfo_ext[row].iter().any(|&w| w != 0.0);
            }
            if nonzero {
                self.active_dyn_rows[len] = row as u8;
                len += 1;
            }
        }
        self.active_dyn_len = len as u8;
        self.active_dyn_mask_built = true;
    }
}

/// Complete `#![no_std]` `ControlBus v4 (GRA)` weights parameterized by tier storage capacity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraWeights<
    const D_CAP: usize,
    const H_CAP: usize,
    const M_CAP: usize,
    const R_CAP: usize,
> {
    pub active: bool,
    pub profile: GraTierProfile,
    pub xi_dim: u8,
    pub trust_radius: f32,
    pub anchor_margin: f32,
    pub has_rat_direct: bool,
    pub w_in: [[f32; GRA_MAX_XI]; D_CAP],
    pub w_g: [[f32; D_CAP]; H_CAP],
    pub w_v: [[f32; D_CAP]; H_CAP],
    pub w_o: [[f32; H_CAP]; D_CAP],
    pub w_den: [[f32; D_CAP]; R_CAP],
    pub w_num: [[f32; D_CAP]; M_CAP],
    pub v_proto: [[f32; GRA_OUT_DELTA_DIM]; M_CAP],
    pub w_rat_direct: [[f32; M_CAP]; GRA_OUT_DELTA_DIM],
    pub dyn_gate: GraDynGateWeights<D_CAP>,
}

impl<const D_CAP: usize, const H_CAP: usize, const M_CAP: usize, const R_CAP: usize> Default
    for GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>
{
    fn default() -> Self {
        Self::zeros(GraTierProfile::Lite)
    }
}

impl<const D_CAP: usize, const H_CAP: usize, const M_CAP: usize, const R_CAP: usize>
    GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>
{
    /// Constructs an inactive zero/identity parameter block for `profile`.
    #[must_use]
    pub const fn zeros(profile: GraTierProfile) -> Self {
        Self {
            active: false,
            profile,
            xi_dim: 0,
            trust_radius: 2.0,
            anchor_margin: 1.0,
            has_rat_direct: false,
            w_in: [[0.0; GRA_MAX_XI]; D_CAP],
            w_g: [[0.0; D_CAP]; H_CAP],
            w_v: [[0.0; D_CAP]; H_CAP],
            w_o: [[0.0; H_CAP]; D_CAP],
            w_den: [[0.0; D_CAP]; R_CAP],
            w_num: [[0.0; D_CAP]; M_CAP],
            v_proto: [[0.0; GRA_OUT_DELTA_DIM]; M_CAP],
            w_rat_direct: [[0.0; M_CAP]; GRA_OUT_DELTA_DIM],
            dyn_gate: GraDynGateWeights::zeros(),
        }
    }

    /// Resets weights in place to inactive zero/no-op state without large stack moves.
    pub fn clear(&mut self, profile: GraTierProfile) {
        self.active = false;
        self.profile = profile;
        self.xi_dim = 0;
        self.trust_radius = 2.0;
        self.anchor_margin = 1.0;
        self.has_rat_direct = false;
        self.w_in.fill([0.0; GRA_MAX_XI]);
        self.w_g.fill([0.0; D_CAP]);
        self.w_v.fill([0.0; D_CAP]);
        self.w_o.fill([0.0; H_CAP]);
        self.w_den.fill([0.0; D_CAP]);
        self.w_num.fill([0.0; D_CAP]);
        self.v_proto.fill([0.0; GRA_OUT_DELTA_DIM]);
        self.w_rat_direct.fill([0.0; M_CAP]);
        self.dyn_gate = GraDynGateWeights::zeros();
    }

    /// Enforces `V_proto[0] == 0.0` (`StarCenter` anchor invariant) and finite parameter bounds.
    pub fn enforce_anchor_invariant(&mut self) {
        self.v_proto[0] = [0.0; GRA_OUT_DELTA_DIM];
        self.trust_radius =
            clamp_finite_f32(self.trust_radius, TRUST_RAD_MIN, TRUST_RAD_MAX, 2.0_f32);
        self.anchor_margin = clamp_finite_f32(
            self.anchor_margin,
            ANCHOR_MARGIN_MIN,
            ANCHOR_MARGIN_MAX,
            1.0_f32,
        );
        self.dyn_gate.alpha_up = clamp_finite_f32(self.dyn_gate.alpha_up, 1.0e-7, 1.0, 0.5);
        self.dyn_gate.alpha_dn = clamp_finite_f32(self.dyn_gate.alpha_dn, 1.0e-7, 1.0, 0.25);
        for j in 0..4 {
            self.dyn_gate.lfo_alpha_up_3k[j] =
                clamp_finite_f32(self.dyn_gate.lfo_alpha_up_3k[j], 1.0e-7, 1.0, 0.5);
            self.dyn_gate.lfo_alpha_dn_3k[j] =
                clamp_finite_f32(self.dyn_gate.lfo_alpha_dn_3k[j], 1.0e-7, 1.0, 0.25);
        }
        for w in &mut self.dyn_gate.lfo_fm_lt {
            *w = clamp_finite_f32(*w, -16.0, 16.0, 0.0);
        }
        for s in &mut self.dyn_gate.lfo_skew_ext {
            *s = clamp_finite_f32(*s, -1.0, 1.0, 0.0);
        }
        for f in &mut self.dyn_gate.lfo_dphi_train_ext {
            *f = clamp_finite_f32(*f, -200.0, 200.0, 0.0);
        }
        self.dyn_gate.lfo_active_mask &= 0x0F;
        self.dyn_gate.lfo_rate_oct_mask &= 0x0F;
        for den in &mut self.dyn_gate.env_pade_den {
            *den = clamp_finite_f32(*den, 0.0, 64.0, 0.0);
        }
    }
}

/// Cached static output of `GRA` Stages 1–3 (`0` MACs when `!is_dirty`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraStaticCache {
    pub valid: bool,
    pub h1: [f32; GRA_MAX_D],
    pub static_flat: [f32; GRA_OUT_DELTA_DIM],
    pub lfo_rate_target: f32,
    pub lfo_rate_targets_ext: [f32; 3],
    pub q2_gain_base: [f32; 4],
    pub q2_gain_base_ext: [f32; 4],
    pub q3_gain_base: [f32; 4],
}

impl Default for GraStaticCache {
    fn default() -> Self {
        Self::new()
    }
}

impl GraStaticCache {
    /// Returns an invalidated empty static cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            valid: false,
            h1: [0.0; GRA_MAX_D],
            static_flat: [0.0; GRA_OUT_DELTA_DIM],
            lfo_rate_target: 0.0,
            lfo_rate_targets_ext: [0.0; 3],
            q2_gain_base: [0.0; 4],
            q2_gain_base_ext: [0.0; 4],
            q3_gain_base: [0.0; 4],
        }
    }

    /// Invalidates cached Stage 1–3 outputs so the next control boundary recomputes them.
    #[inline]
    pub fn invalidate(&mut self) {
        self.valid = false;
    }
}

/// Unpacked `81`-delta `GRA` forward output + next LFO rate state (`binary32`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraOutputsF32 {
    pub stage_targets: [f32; STAGE_TARGET_SLOTS_COUNT],
    pub slot31_lr: [f32; 2],
    pub z_stage: [f32; GRA_Z_STAGE_DIM],
    pub z_head: [f32; GRA_Z_HEAD_DIM],
    pub g_strip: [f32; GRA_NUM_STRIPS],
    pub op_t_q: [f32; GRA_NUM_OP_T_MODS],
    pub lfo_rate_next: f32,
}

impl GraOutputsF32 {
    /// Unpacks a flat `81`-delta slice (`[stage_targets(32), slot31_r(1), z_stage(16),
    /// z_head(8), g_strip(8), op_t_q(16)]`) into typed output slices.
    #[must_use]
    pub fn from_flat(flat: &[f32; GRA_OUT_DELTA_DIM], lfo_rate_next: f32) -> Self {
        let mut out = Self {
            stage_targets: [0.0; STAGE_TARGET_SLOTS_COUNT],
            slot31_lr: [flat[31], flat[GRA_OFF_SLOT31_R]],
            z_stage: [0.0; GRA_Z_STAGE_DIM],
            z_head: [0.0; GRA_Z_HEAD_DIM],
            g_strip: [0.0; GRA_NUM_STRIPS],
            op_t_q: [0.0; GRA_NUM_OP_T_MODS],
            lfo_rate_next,
        };
        out.stage_targets.copy_from_slice(&flat[0..32]);
        out.z_stage
            .copy_from_slice(&flat[GRA_OFF_Z_STAGE..GRA_OFF_Z_STAGE + GRA_Z_STAGE_DIM]);
        out.z_head
            .copy_from_slice(&flat[GRA_OFF_Z_HEAD..GRA_OFF_Z_HEAD + GRA_Z_HEAD_DIM]);
        out.g_strip
            .copy_from_slice(&flat[GRA_OFF_G_STRIP..GRA_OFF_G_STRIP + GRA_NUM_STRIPS]);
        out.op_t_q
            .copy_from_slice(&flat[GRA_OFF_OP_T_Q..GRA_OFF_OP_T_Q + GRA_NUM_OP_T_MODS]);
        out
    }
}
