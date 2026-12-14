//! Double-precision (`f64`) differentiable unified Arena 0 `ControlBus` v5 (`GRA(u)`)
//! representation, exact forward & reverse-mode pullback, `3 kHz` `ctrl_latch` trajectory
//! adjoints, and `ControlBusV5Wire` lossless round-trip (`ADR-0030`, `REQ-5.6`,
//! `ref[dsp.ctrl.gra.rational-and-entmax]`, `ref[train.pipeline.control-projection-fit]`).

pub mod anchor;
pub mod ctrl_latch;
pub mod forward_bwd;
pub(crate) mod packing;
pub mod row_mask;
pub mod trainer;
pub mod trajectory;
pub mod vault_gras;

use dnam_kernels::{SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP, SONA_V5_STAGES_L};
use dnam_vm::bin::{ControlBusV5Wire, ControlClampDescriptorWire};
use dnam_vm::control::gra::{
    ANCHOR_MARGIN_MAX, ANCHOR_MARGIN_MIN, GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE,
    GRA_MAX_XI, GRA_OUT_DELTA_DIM, GRA_Z_HEAD_DIM, GraTierProfile, GraWeights, TRUST_RAD_MAX,
    TRUST_RAD_MIN,
};

use crate::control::gra_bibo::{
    GraBiboProjectionBounds, GraBiboProjectionReport, project_gra_weights_bibo_hull_81,
};
use crate::error::TrainError;
use crate::solver::model::SONA_V5_MODEL_MAX_STACK_BYTES;

pub use anchor::{
    ANCHOR_CO_TRAIN_MAX_K, ANCHOR_CO_TRAIN_MIN_K, AnchorCoTrainConfig, AnchorCoTrainResult,
    GraControlStem, STEM_DIV_WEIGHT_BASE, STEM_DIV_WEIGHT_KAPPA, build_panama_rows_from_gra_81,
    compute_audio_only_stem_uatt_weights, decode_sweep_knots_to_3khz_ticks, run_anchor_co_training,
    seed_strip_ctrl_modulation_basis, select_max_divergence_anchor_stems,
};
pub use ctrl_latch::{
    apply_gra_81_ctrl_latch_into, build_3khz_microchunk_schedule_81, pullback_gra_81_ctrl_latch,
};
pub use forward_bwd::{
    GraDynamicTapeF64, GraStaticTapeF64, eval_gra_dynamic_forward_f64,
    eval_gra_dynamic_reverse_f64, eval_gra_static_forward_f64, eval_gra_static_reverse_f64,
    fill_xi_from_controls_f64,
};
pub use row_mask::{GraRowPartitionMask, preserve_full_rank_strip0_latent_basis};
pub use trainer::{GraTrainConfig, GraTrainResult, train_gra_hypernetwork_end_to_end};
pub use trajectory::{
    Gra3kTrajectoryOutput, GraStationaryOutput, LowerTierTrajectoryCache,
    build_stationary_lower_tier_strip_cache, eval_v5_gra_3khz_trajectory_forward,
    eval_v5_gra_3khz_trajectory_forward_cached, eval_v5_gra_3khz_trajectory_uatt_and_grads,
    eval_v5_gra_3khz_trajectory_uatt_and_grads_cached, eval_v5_gra_stationary_uatt_and_grads,
    eval_v5_gra_stationary_uatt_and_grads_cached,
};
pub use vault_gras::{
    GRAS_CHUNK_MAGIC, GRAS_FLAG_ENABLED, GRAS_FLAG_MODE_A_SWEEP, GRAS_FLAG_STAR_CENTER,
    GRAS_HEADER_BYTES, GRAS_HESS_UPLO_BYTES, GRAS_KNOWN_FLAGS_MASK, GRAS_PAD64_BYTES,
    GRAS_UPLO_U_81_LEN, GRAS_VEC81_F64_BYTES, GRAS_WIRE_BYTES, GRAS_WIRE_VERSION, GRAS_XI_BYTES,
    GrasResolveConfig, GrasResolveResult, GrasStemCaptureRequest, GrasSummaryComponents,
    GrasTrajectoryCaptureRequest, GrasVaultSummaryWire, capture_gras_vault_summary,
    capture_gras_vault_summary_for_stem, capture_gras_vault_summary_for_trajectory,
    resolve_gra_from_vault_gras_zero_wav,
};

/// Dynamic Stage 4 `12`-channel bilinear/inertia gate parameters in host `binary64`.
#[derive(Clone, Debug, PartialEq)]
pub struct GraDynGateParamsF64 {
    /// Static bias gain for LFO `0..1` quadrature channels `[c0, s0, c1, s1]`.
    pub w_lfo_base: [f64; 4],
    /// Knob-to-LFO depth weights `[4][16]` for LFO `0..1`.
    pub w_knob_lfo: [[f64; GRA_MAX_D]; 4],
    /// Knob-to-rate modulation weights `[16]` for LFO `0`.
    pub lfo_rate_knob: [f64; GRA_MAX_D],
    /// Static bias gain for LFO `2..3` quadrature channels `[c2, s2, c3, s3]`.
    pub w_lfo_base_ext: [f64; 4],
    /// Knob-to-LFO depth weights `[4][16]` for LFO `2..3`.
    pub w_knob_lfo_ext: [[f64; GRA_MAX_D]; 4],
    /// Knob-to-rate modulation weights `[3][16]` for LFO `1..3`.
    pub lfo_rate_knobs_ext: [[f64; GRA_MAX_D]; 3],
    /// Static bias gain for `4`-band envelope channels `Env[0..4]`.
    pub w_env_base: [f64; 4],
    /// Knob-to-envelope depth weights `[4][16]`.
    pub w_knob_env: [[f64; GRA_MAX_D]; 4],
    /// Non-negative Padé-`[1/1]` envelope saturation denominators `[4]`.
    pub env_pade_den: [f64; 4],
    /// `81 x 8` output projection for `[LFO0..1(4), Env0..3(4)]`.
    pub dyn_to_out: [[f64; 8]; GRA_OUT_DELTA_DIM],
    /// `81 x 4` extended output projection for `[LFO2..3(4)]`.
    pub dyn_to_out_lfo_ext: [[f64; 4]; GRA_OUT_DELTA_DIM],
    /// Nominal `3 kHz` inertia attack coefficients per oscillator `0..3`.
    pub lfo_alpha_up_3k: [f64; 4],
    /// Nominal `3 kHz` inertia release coefficients per oscillator `0..3`.
    pub lfo_alpha_dn_3k: [f64; 4],
    /// Strictly lower-triangular causal LFO-FM weights `[w10, w20, w21, w30, w31, w32]`.
    pub lfo_fm_lt: [f64; 6],
    /// Active oscillator bitmask (`bits 0..4`).
    pub lfo_active_mask: u8,
    /// Per-oscillator octave-rate modulation bitmask (`bits 0..4`).
    pub lfo_rate_oct_mask: u8,
    /// True when extended `12`-channel Quad-LFO mode is enabled.
    pub quad_lfo_active: bool,
}

impl Default for GraDynGateParamsF64 {
    fn default() -> Self {
        Self::zeros()
    }
}

impl GraDynGateParamsF64 {
    /// Returns zero-initialized resting dynamic gate parameters.
    #[must_use]
    pub fn zeros() -> Self {
        Self {
            w_lfo_base: [0.0; 4],
            w_knob_lfo: [[0.0; GRA_MAX_D]; 4],
            lfo_rate_knob: [0.0; GRA_MAX_D],
            w_lfo_base_ext: [0.0; 4],
            w_knob_lfo_ext: [[0.0; GRA_MAX_D]; 4],
            lfo_rate_knobs_ext: [[0.0; GRA_MAX_D]; 3],
            w_env_base: [0.0; 4],
            w_knob_env: [[0.0; GRA_MAX_D]; 4],
            env_pade_den: [0.0; 4],
            dyn_to_out: [[0.0; 8]; GRA_OUT_DELTA_DIM],
            dyn_to_out_lfo_ext: [[0.0; 4]; GRA_OUT_DELTA_DIM],
            lfo_alpha_up_3k: [0.5; 4],
            lfo_alpha_dn_3k: [0.25; 4],
            lfo_fm_lt: [0.0; 6],
            lfo_active_mask: 0x03,
            lfo_rate_oct_mask: 0,
            quad_lfo_active: false,
        }
    }
}

/// Inner heap-allocated parameter storage for [`GraParamsF64`] (`D=16, H=16, M=16, R=8, XI<=64, OUT=81`).
#[derive(Clone, Debug, PartialEq)]
pub struct GraParamsStorageF64 {
    /// Input basis projection `W_in[16][64]`.
    pub w_in: [[f64; GRA_MAX_XI]; GRA_MAX_D],
    /// SwiGLU gate projection `W_g[16][16]`.
    pub w_g: [[f64; GRA_MAX_D]; GRA_MAX_H],
    /// SwiGLU value projection `W_v[16][16]`.
    pub w_v: [[f64; GRA_MAX_D]; GRA_MAX_H],
    /// SwiGLU output projection `W_o[16][16]`.
    pub w_o: [[f64; GRA_MAX_H]; GRA_MAX_D],
    /// Padé-`[1/1]` denominator weights `W_den[8][16]`.
    pub w_den: [[f64; GRA_MAX_D]; GRA_MAX_R_PADE],
    /// Padé-`[1/1]` numerator weights `W_num[16][16]`.
    pub w_num: [[f64; GRA_MAX_D]; GRA_MAX_M],
    /// Prototype outputs `V_proto[0..16][81]` (`v_proto[0] === 0.0` locked for `0-ULP StarCenter`).
    pub v_proto: [[f64; GRA_OUT_DELTA_DIM]; GRA_MAX_M],
    /// Direct Padé-`[1/1]` linear readout `W_rat_direct[81][16]`.
    pub w_rat_direct: [[f64; GRA_MAX_M]; GRA_OUT_DELTA_DIM],
    /// Dynamic Stage 4 `12`-channel Quad-LFO + envelope gate parameters.
    pub dyn_gate: GraDynGateParamsF64,
}

impl Default for GraParamsStorageF64 {
    fn default() -> Self {
        Self::zeros()
    }
}

impl GraParamsStorageF64 {
    /// Allocates all-zero `GRA` matrix storage.
    #[must_use]
    pub fn zeros() -> Self {
        Self {
            w_in: [[0.0; GRA_MAX_XI]; GRA_MAX_D],
            w_g: [[0.0; GRA_MAX_D]; GRA_MAX_H],
            w_v: [[0.0; GRA_MAX_D]; GRA_MAX_H],
            w_o: [[0.0; GRA_MAX_H]; GRA_MAX_D],
            w_den: [[0.0; GRA_MAX_D]; GRA_MAX_R_PADE],
            w_num: [[0.0; GRA_MAX_D]; GRA_MAX_M],
            v_proto: [[0.0; GRA_OUT_DELTA_DIM]; GRA_MAX_M],
            w_rat_direct: [[0.0; GRA_MAX_M]; GRA_OUT_DELTA_DIM],
            dyn_gate: GraDynGateParamsF64::zeros(),
        }
    }
}

/// Stack-safe double-precision (`f64`) unified Arena 0 `ControlBus` v5 (`GRA(u)`) parameters
/// (`D = 16, H = 16, M = 16, R = 8, XI <= 64, OUT = 81`, `V_0 == 0` locked).
#[derive(Clone, Debug, PartialEq)]
pub struct GraParamsF64 {
    /// Active flag (`false` => resting zero delta).
    pub active: bool,
    /// Unrotated cubic Lobatto + switch basis width (`0..=64`).
    pub xi_dim: usize,
    /// Outward `4-D` trust-region radius (`[0.01, 16.0]`).
    pub trust_radius: f64,
    /// Anchored `1.5-Entmax` `StarCenter` margin (`[1.0, 16.0]`).
    pub anchor_margin: f64,
    /// Enables direct Padé-`[1/1]` linear readout `W_rat_direct * y_rat`.
    pub has_rat_direct: bool,
    /// Continuous-time Quad-LFO base oscillator rates in Hz (`[0.0, 16.0]`).
    pub lfo_base_hz: [f64; 4],
    /// Chebyshev-2 waveform skew per oscillator (`[-1.0, 1.0]`).
    pub lfo_skew: [f64; 4],
    /// Base `Op-T` tank dry mix (`[-2.0, 2.0]`).
    pub tank_dry_mix: f64,
    /// Heap-boxed matrix weights keeping stack footprint tiny (`<= 16 KiB`).
    pub mat: Box<GraParamsStorageF64>,
}

const _: () = assert!(core::mem::size_of::<GraParamsF64>() <= SONA_V5_MODEL_MAX_STACK_BYTES);

impl Default for GraParamsF64 {
    fn default() -> Self {
        Self::zeros(0)
    }
}

impl GraParamsF64 {
    /// Initializes an all-zero active `GRA` parameter block for basis width `xi_dim <= 64`.
    #[must_use]
    pub fn zeros(xi_dim: usize) -> Self {
        Self {
            active: xi_dim > 0,
            xi_dim: xi_dim.min(GRA_MAX_XI),
            trust_radius: 2.0,
            anchor_margin: 1.0,
            has_rat_direct: true,
            lfo_base_hz: [0.0; 4],
            lfo_skew: [0.0; 4],
            tank_dry_mix: 1.0,
            mat: Box::new(GraParamsStorageF64::zeros()),
        }
    }

    /// Initializes a well-conditioned zero-output (`V_proto = 0, W_rat_direct = 0`) `GRA` block
    /// whose input/Padé basis spans all `xi_dim` coordinates (`GRA(0) === 0`, non-zero initial
    /// Jacobians into `W_rat_direct` and `V_proto[1..16]`).
    #[must_use]
    pub fn identity_conditioned(xi_dim: usize) -> Self {
        let xd = xi_dim.min(GRA_MAX_XI);
        let mut p = Self::zeros(xd);
        p.active = xd > 0;
        p.has_rat_direct = true;
        p.trust_radius = 2.0;
        p.anchor_margin = 1.0;

        // Well-conditioned full-rank deterministic projection over all `xi_dim <= 64` lanes
        // (supports P = 1..16 controls cleanly so controls 13..16 never collapse into nullspace).
        for c in 0..xd {
            let r_primary = c % GRA_MAX_D;
            let r_secondary = (c * 5 + 3) % GRA_MAX_D;
            let sign = if ((c / GRA_MAX_D) & 1) == 0 {
                1.0
            } else {
                -1.0
            };
            p.mat.w_in[r_primary][c] += 0.65 * sign;
            if r_secondary != r_primary {
                p.mat.w_in[r_secondary][c] += 0.25 * if (c & 1) == 0 { 1.0 } else { -1.0 };
            }
        }
        for i in 0..GRA_MAX_D {
            p.mat.w_num[i][i] = 1.0;
            p.mat.w_g[i][i] = 0.25;
            p.mat.w_v[i][i] = 0.25;
            p.mat.w_o[i][i] = 0.15;
        }
        p.enforce_anchor_invariant();
        p
    }

    /// Enforces `V_proto[0] === 0.0` (`StarCenter` `0-ULP` invariance) and scalar bounds.
    pub fn enforce_anchor_invariant(&mut self) {
        self.mat.v_proto[0] = [0.0; GRA_OUT_DELTA_DIM];
        self.xi_dim = self.xi_dim.min(GRA_MAX_XI);
        self.trust_radius = if self.trust_radius.is_finite() {
            self.trust_radius
                .clamp(f64::from(TRUST_RAD_MIN), f64::from(TRUST_RAD_MAX))
        } else {
            2.0
        };
        self.anchor_margin = if self.anchor_margin.is_finite() {
            self.anchor_margin
                .clamp(f64::from(ANCHOR_MARGIN_MIN), f64::from(ANCHOR_MARGIN_MAX))
        } else {
            1.0
        };
        for den in &mut self.mat.dyn_gate.env_pade_den {
            *den = if den.is_finite() {
                den.clamp(0.0, 64.0)
            } else {
                0.0
            };
        }
    }

    /// Decodes a validated [`ControlBusV5Wire`] into host `f64` [`GraParamsF64`].
    pub fn from_wire(wire: &ControlBusV5Wire) -> Result<Self, TrainError> {
        let mut gw = GraWeights::<GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE>::zeros(
            GraTierProfile::Ultra,
        );
        let meta = wire.decode_into(&mut gw)?;
        let mut p = Self::from_vm_weights(&gw, meta.lfo_base_hz, meta.lfo_skew, 1.0);
        p.enforce_anchor_invariant();
        Ok(p)
    }

    /// Converts from `dnam_vm::control::gra::GraWeights<16, 16, 16, 8>` + metadata.
    #[must_use]
    pub fn from_vm_weights(
        gw: &GraWeights<GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE>,
        lfo_base_hz: [f32; 4],
        lfo_skew: [f32; 4],
        tank_dry_mix: f32,
    ) -> Self {
        let mut p = Self::zeros(usize::from(gw.xi_dim));
        p.active = gw.active;
        p.trust_radius = f64::from(gw.trust_radius);
        p.anchor_margin = f64::from(gw.anchor_margin);
        p.has_rat_direct = gw.has_rat_direct;
        p.lfo_base_hz = lfo_base_hz.map(f64::from);
        p.lfo_skew = lfo_skew.map(f64::from);
        p.tank_dry_mix = f64::from(tank_dry_mix);

        for r in 0..GRA_MAX_D {
            for c in 0..GRA_MAX_XI {
                p.mat.w_in[r][c] = f64::from(gw.w_in[r][c]);
            }
            for c in 0..GRA_MAX_H {
                p.mat.w_o[r][c] = f64::from(gw.w_o[r][c]);
            }
            p.mat.dyn_gate.lfo_rate_knob[r] = f64::from(gw.dyn_gate.lfo_rate_knob[r]);
            for j in 0..3 {
                p.mat.dyn_gate.lfo_rate_knobs_ext[j][r] =
                    f64::from(gw.dyn_gate.lfo_rate_knobs_ext[j][r]);
            }
        }
        for r in 0..GRA_MAX_H {
            for c in 0..GRA_MAX_D {
                p.mat.w_g[r][c] = f64::from(gw.w_g[r][c]);
                p.mat.w_v[r][c] = f64::from(gw.w_v[r][c]);
            }
        }
        for r in 0..GRA_MAX_R_PADE {
            for c in 0..GRA_MAX_D {
                p.mat.w_den[r][c] = f64::from(gw.w_den[r][c]);
            }
        }
        for k in 0..GRA_MAX_M {
            for c in 0..GRA_MAX_D {
                p.mat.w_num[k][c] = f64::from(gw.w_num[k][c]);
            }
            for o in 0..GRA_OUT_DELTA_DIM {
                p.mat.v_proto[k][o] = if k == 0 {
                    0.0
                } else {
                    f64::from(gw.v_proto[k][o])
                };
                p.mat.w_rat_direct[o][k] = f64::from(gw.w_rat_direct[o][k]);
            }
        }
        for i in 0..4 {
            p.mat.dyn_gate.w_lfo_base[i] = f64::from(gw.dyn_gate.w_lfo_base[i]);
            p.mat.dyn_gate.w_lfo_base_ext[i] = f64::from(gw.dyn_gate.w_lfo_base_ext[i]);
            p.mat.dyn_gate.w_env_base[i] = f64::from(gw.dyn_gate.w_env_base[i]);
            p.mat.dyn_gate.env_pade_den[i] = f64::from(gw.dyn_gate.env_pade_den[i]);
            p.mat.dyn_gate.lfo_alpha_up_3k[i] = f64::from(gw.dyn_gate.lfo_alpha_up_3k[i]);
            p.mat.dyn_gate.lfo_alpha_dn_3k[i] = f64::from(gw.dyn_gate.lfo_alpha_dn_3k[i]);
            for c in 0..GRA_MAX_D {
                p.mat.dyn_gate.w_knob_lfo[i][c] = f64::from(gw.dyn_gate.w_knob_lfo[i][c]);
                p.mat.dyn_gate.w_knob_lfo_ext[i][c] = f64::from(gw.dyn_gate.w_knob_lfo_ext[i][c]);
                p.mat.dyn_gate.w_knob_env[i][c] = f64::from(gw.dyn_gate.w_knob_env[i][c]);
            }
        }
        for o in 0..GRA_OUT_DELTA_DIM {
            for j in 0..8 {
                p.mat.dyn_gate.dyn_to_out[o][j] = f64::from(gw.dyn_gate.dyn_to_out[o][j]);
            }
            for j in 0..4 {
                p.mat.dyn_gate.dyn_to_out_lfo_ext[o][j] =
                    f64::from(gw.dyn_gate.dyn_to_out_lfo_ext[o][j]);
            }
        }
        for i in 0..6 {
            p.mat.dyn_gate.lfo_fm_lt[i] = f64::from(gw.dyn_gate.lfo_fm_lt[i]);
        }
        p.mat.dyn_gate.lfo_active_mask = gw.dyn_gate.lfo_active_mask;
        p.mat.dyn_gate.lfo_rate_oct_mask = gw.dyn_gate.lfo_rate_oct_mask;
        p.mat.dyn_gate.quad_lfo_active = gw.dyn_gate.quad_lfo_active;
        p.enforce_anchor_invariant();
        p
    }

    /// Converts into `dnam_vm::control::gra::GraWeights<16, 16, 16, 8>`.
    #[must_use]
    pub fn to_vm_weights(&self) -> GraWeights<GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE> {
        let mut gw = GraWeights::<GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE>::zeros(
            GraTierProfile::Ultra,
        );
        gw.active = self.active;
        gw.xi_dim = self.xi_dim.min(GRA_MAX_XI) as u8;
        gw.trust_radius = self.trust_radius as f32;
        gw.anchor_margin = self.anchor_margin as f32;
        gw.has_rat_direct = self.has_rat_direct;

        for r in 0..GRA_MAX_D {
            for c in 0..GRA_MAX_XI {
                gw.w_in[r][c] = self.mat.w_in[r][c] as f32;
            }
            for c in 0..GRA_MAX_H {
                gw.w_o[r][c] = self.mat.w_o[r][c] as f32;
            }
            gw.dyn_gate.lfo_rate_knob[r] = self.mat.dyn_gate.lfo_rate_knob[r] as f32;
            for j in 0..3 {
                gw.dyn_gate.lfo_rate_knobs_ext[j][r] =
                    self.mat.dyn_gate.lfo_rate_knobs_ext[j][r] as f32;
            }
        }
        for r in 0..GRA_MAX_H {
            for c in 0..GRA_MAX_D {
                gw.w_g[r][c] = self.mat.w_g[r][c] as f32;
                gw.w_v[r][c] = self.mat.w_v[r][c] as f32;
            }
        }
        for r in 0..GRA_MAX_R_PADE {
            for c in 0..GRA_MAX_D {
                gw.w_den[r][c] = self.mat.w_den[r][c] as f32;
            }
        }
        for k in 0..GRA_MAX_M {
            for c in 0..GRA_MAX_D {
                gw.w_num[k][c] = self.mat.w_num[k][c] as f32;
            }
            for o in 0..GRA_OUT_DELTA_DIM {
                gw.v_proto[k][o] = if k == 0 {
                    0.0
                } else {
                    self.mat.v_proto[k][o] as f32
                };
                gw.w_rat_direct[o][k] = self.mat.w_rat_direct[o][k] as f32;
            }
        }
        for i in 0..4 {
            gw.dyn_gate.w_lfo_base[i] = self.mat.dyn_gate.w_lfo_base[i] as f32;
            gw.dyn_gate.w_lfo_base_ext[i] = self.mat.dyn_gate.w_lfo_base_ext[i] as f32;
            gw.dyn_gate.w_env_base[i] = self.mat.dyn_gate.w_env_base[i] as f32;
            gw.dyn_gate.env_pade_den[i] = self.mat.dyn_gate.env_pade_den[i].max(0.0) as f32;
            gw.dyn_gate.lfo_alpha_up_3k[i] = self.mat.dyn_gate.lfo_alpha_up_3k[i] as f32;
            gw.dyn_gate.lfo_alpha_dn_3k[i] = self.mat.dyn_gate.lfo_alpha_dn_3k[i] as f32;
            for c in 0..GRA_MAX_D {
                gw.dyn_gate.w_knob_lfo[i][c] = self.mat.dyn_gate.w_knob_lfo[i][c] as f32;
                gw.dyn_gate.w_knob_lfo_ext[i][c] = self.mat.dyn_gate.w_knob_lfo_ext[i][c] as f32;
                gw.dyn_gate.w_knob_env[i][c] = self.mat.dyn_gate.w_knob_env[i][c] as f32;
            }
        }
        for o in 0..GRA_OUT_DELTA_DIM {
            for j in 0..8 {
                gw.dyn_gate.dyn_to_out[o][j] = self.mat.dyn_gate.dyn_to_out[o][j] as f32;
            }
            for j in 0..4 {
                gw.dyn_gate.dyn_to_out_lfo_ext[o][j] =
                    self.mat.dyn_gate.dyn_to_out_lfo_ext[o][j] as f32;
            }
        }
        for i in 0..6 {
            gw.dyn_gate.lfo_fm_lt[i] = self.mat.dyn_gate.lfo_fm_lt[i] as f32;
        }
        gw.dyn_gate.alpha_up = gw.dyn_gate.lfo_alpha_up_3k[0];
        gw.dyn_gate.alpha_dn = gw.dyn_gate.lfo_alpha_dn_3k[0];
        gw.dyn_gate.lfo_active_mask = self.mat.dyn_gate.lfo_active_mask & 0x0F;
        gw.dyn_gate.lfo_rate_oct_mask = self.mat.dyn_gate.lfo_rate_oct_mask & 0x0F;
        gw.dyn_gate.quad_lfo_active = self.mat.dyn_gate.quad_lfo_active;
        gw.enforce_anchor_invariant();
        gw.dyn_gate.rebuild_active_dyn_rows();
        gw
    }

    /// Encodes into a validated `fp16` [`ControlBusV5Wire`].
    pub fn to_wire(&self) -> Result<ControlBusV5Wire, TrainError> {
        let gw = self.to_vm_weights();
        let lfo_hz = self.lfo_base_hz.map(|v| v as f32);
        let lfo_sk = self.lfo_skew.map(|v| v as f32);
        Ok(ControlBusV5Wire::from_gra_weights(&gw, lfo_hz, lfo_sk)?)
    }

    /// Projects `self` onto the `< 5 us` `O(P + M)` `81`-row convex-hull BIBO bounds in place.
    pub fn project_bibo_in_place(
        &mut self,
        bounds: &GraBiboProjectionBounds,
        descriptors: Option<&[ControlClampDescriptorWire]>,
    ) -> GraBiboProjectionReport {
        self.enforce_anchor_invariant();
        let mut gw = self.to_vm_weights();
        let mut local_bounds = *bounds;
        local_bounds.set_lfo_skew_bounds(self.lfo_skew.map(|v| v as f32));
        let rep = project_gra_weights_bibo_hull_81(&mut gw, &local_bounds, descriptors);
        *self = Self::from_vm_weights(
            &gw,
            self.lfo_base_hz.map(|v| v as f32),
            self.lfo_skew.map(|v| v as f32),
            self.tank_dry_mix as f32,
        );
        rep
    }
}

/// Exact reverse-mode parameter gradients matching [`GraParamsF64`].
#[derive(Clone, Debug, PartialEq)]
pub struct GraGradsF64 {
    /// Gradient wrt `trust_radius`.
    pub trust_radius: f64,
    /// Gradient wrt `anchor_margin`.
    pub anchor_margin: f64,
    /// Heap-boxed matrix gradients (`0-ULP` canonical accumulation).
    pub mat: Box<GraParamsStorageF64>,
}

const _: () = assert!(core::mem::size_of::<GraGradsF64>() <= SONA_V5_MODEL_MAX_STACK_BYTES);

impl Default for GraGradsF64 {
    fn default() -> Self {
        Self::zero()
    }
}

impl GraGradsF64 {
    /// Allocates an all-zero [`GraGradsF64`] container.
    #[must_use]
    pub fn zero() -> Self {
        Self {
            trust_radius: 0.0,
            anchor_margin: 0.0,
            mat: Box::new(GraParamsStorageF64::zeros()),
        }
    }

    /// Accumulates `rhs` into `self` in canonical deterministic field order (`0-ULP`).
    pub fn add_assign(&mut self, rhs: &Self) {
        self.trust_radius += rhs.trust_radius;
        self.anchor_margin += rhs.anchor_margin;
        for r in 0..GRA_MAX_D {
            for c in 0..GRA_MAX_XI {
                self.mat.w_in[r][c] += rhs.mat.w_in[r][c];
            }
            for c in 0..GRA_MAX_H {
                self.mat.w_o[r][c] += rhs.mat.w_o[r][c];
            }
            self.mat.dyn_gate.lfo_rate_knob[r] += rhs.mat.dyn_gate.lfo_rate_knob[r];
            for j in 0..3 {
                self.mat.dyn_gate.lfo_rate_knobs_ext[j][r] +=
                    rhs.mat.dyn_gate.lfo_rate_knobs_ext[j][r];
            }
        }
        for r in 0..GRA_MAX_H {
            for c in 0..GRA_MAX_D {
                self.mat.w_g[r][c] += rhs.mat.w_g[r][c];
                self.mat.w_v[r][c] += rhs.mat.w_v[r][c];
            }
        }
        for r in 0..GRA_MAX_R_PADE {
            for c in 0..GRA_MAX_D {
                self.mat.w_den[r][c] += rhs.mat.w_den[r][c];
            }
        }
        for k in 0..GRA_MAX_M {
            for c in 0..GRA_MAX_D {
                self.mat.w_num[k][c] += rhs.mat.w_num[k][c];
            }
            for o in 0..GRA_OUT_DELTA_DIM {
                self.mat.v_proto[k][o] += rhs.mat.v_proto[k][o];
                self.mat.w_rat_direct[o][k] += rhs.mat.w_rat_direct[o][k];
            }
        }
        for i in 0..4 {
            self.mat.dyn_gate.w_lfo_base[i] += rhs.mat.dyn_gate.w_lfo_base[i];
            self.mat.dyn_gate.w_lfo_base_ext[i] += rhs.mat.dyn_gate.w_lfo_base_ext[i];
            self.mat.dyn_gate.w_env_base[i] += rhs.mat.dyn_gate.w_env_base[i];
            self.mat.dyn_gate.env_pade_den[i] += rhs.mat.dyn_gate.env_pade_den[i];
            for c in 0..GRA_MAX_D {
                self.mat.dyn_gate.w_knob_lfo[i][c] += rhs.mat.dyn_gate.w_knob_lfo[i][c];
                self.mat.dyn_gate.w_knob_lfo_ext[i][c] += rhs.mat.dyn_gate.w_knob_lfo_ext[i][c];
                self.mat.dyn_gate.w_knob_env[i][c] += rhs.mat.dyn_gate.w_knob_env[i][c];
            }
        }
        for o in 0..GRA_OUT_DELTA_DIM {
            for j in 0..8 {
                self.mat.dyn_gate.dyn_to_out[o][j] += rhs.mat.dyn_gate.dyn_to_out[o][j];
            }
            for j in 0..4 {
                self.mat.dyn_gate.dyn_to_out_lfo_ext[o][j] +=
                    rhs.mat.dyn_gate.dyn_to_out_lfo_ext[o][j];
            }
        }
    }
}

/// Per-strip `ControlBus` modulation-weight gradients (`z_stage_*` and `W_ro_head[8][2][24]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripCtrlGradsF64 {
    /// Gradient wrt `strip.z_stage_l_g[5][4]`.
    pub z_stage_l_g: [[f64; 4]; SONA_V5_STAGES_L],
    /// Gradient wrt `strip.z_stage_l_k[5][4]`.
    pub z_stage_l_k: [[f64; 4]; SONA_V5_STAGES_L],
    /// Gradient wrt `strip.z_stage_s_drive[4][4]`.
    pub z_stage_s_drive: [[f64; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Gradient wrt `strip.z_stage_d_bias[4][4]`.
    pub z_stage_d_bias: [[f64; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Gradient wrt `strip.w_ro_head[8][2][24]`.
    pub w_ro_head: [[[f64; SONA_V5_FEATURES_PER_STRIP]; 2]; GRA_Z_HEAD_DIM],
}

impl Default for StripCtrlGradsF64 {
    fn default() -> Self {
        Self::zero()
    }
}

impl StripCtrlGradsF64 {
    /// All-zero strip modulation-weight gradients.
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            z_stage_l_g: [[0.0; 4]; SONA_V5_STAGES_L],
            z_stage_l_k: [[0.0; 4]; SONA_V5_STAGES_L],
            z_stage_s_drive: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            z_stage_d_bias: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            w_ro_head: [[[0.0; SONA_V5_FEATURES_PER_STRIP]; 2]; GRA_Z_HEAD_DIM],
        }
    }

    /// Accumulates `rhs` into `self` in canonical field order (`0-ULP`).
    pub fn add_assign(&mut self, rhs: &Self) {
        for st in 0..SONA_V5_STAGES_L {
            for l in 0..4 {
                self.z_stage_l_g[st][l] += rhs.z_stage_l_g[st][l];
                self.z_stage_l_k[st][l] += rhs.z_stage_l_k[st][l];
            }
        }
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            for l in 0..4 {
                self.z_stage_s_drive[c][l] += rhs.z_stage_s_drive[c][l];
                self.z_stage_d_bias[c][l] += rhs.z_stage_d_bias[c][l];
            }
        }
        for k in 0..GRA_Z_HEAD_DIM {
            for ch in 0..2 {
                for f in 0..SONA_V5_FEATURES_PER_STRIP {
                    self.w_ro_head[k][ch][f] += rhs.w_ro_head[k][ch][f];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gra_defaults_anchor_sanitization_and_grad_accumulation() {
        let dyn_def = GraDynGateParamsF64::default();
        assert_eq!(dyn_def, GraDynGateParamsF64::zeros());
        let storage_def = GraParamsStorageF64::default();
        assert_eq!(storage_def, GraParamsStorageF64::zeros());
        let mut params = GraParamsF64::default();
        assert!(!params.active);
        assert_eq!(params.xi_dim, 0);

        params.xi_dim = GRA_MAX_XI + 12;
        params.trust_radius = f64::NAN;
        params.anchor_margin = f64::INFINITY;
        params.mat.v_proto[0][0] = 3.5;
        params.mat.dyn_gate.env_pade_den = [f64::NAN, -2.0, 99.0, 1.5];
        params.enforce_anchor_invariant();
        assert_eq!(params.xi_dim, GRA_MAX_XI);
        assert_eq!(params.trust_radius, 2.0);
        assert_eq!(params.anchor_margin, 1.0);
        assert_eq!(params.mat.v_proto[0][0], 0.0);
        assert_eq!(params.mat.dyn_gate.env_pade_den, [0.0, 0.0, 64.0, 1.5]);

        let mut g_acc = GraGradsF64::default();
        let mut g_rhs = GraGradsF64::zero();
        g_rhs.trust_radius = 0.25;
        g_rhs.anchor_margin = -0.5;
        g_rhs.mat.w_in[0][0] = 1.25;
        g_rhs.mat.w_o[1][2] = -0.75;
        g_rhs.mat.dyn_gate.lfo_rate_knob[3] = 0.4;
        g_rhs.mat.dyn_gate.lfo_rate_knobs_ext[2][1] = -0.3;
        g_rhs.mat.w_g[2][3] = 0.5;
        g_rhs.mat.w_v[2][3] = -0.6;
        g_rhs.mat.w_den[1][4] = 0.2;
        g_rhs.mat.w_num[5][6] = 0.9;
        g_rhs.mat.v_proto[3][7] = -1.1;
        g_rhs.mat.w_rat_direct[8][2] = 0.7;
        g_rhs.mat.dyn_gate.w_lfo_base[0] = 0.15;
        g_rhs.mat.dyn_gate.w_lfo_base_ext[1] = -0.25;
        g_rhs.mat.dyn_gate.w_env_base[2] = 0.35;
        g_rhs.mat.dyn_gate.env_pade_den[3] = 0.45;
        g_rhs.mat.dyn_gate.w_knob_lfo[0][1] = 0.11;
        g_rhs.mat.dyn_gate.w_knob_lfo_ext[1][2] = -0.22;
        g_rhs.mat.dyn_gate.w_knob_env[2][3] = 0.33;
        g_rhs.mat.dyn_gate.dyn_to_out[10][4] = 0.55;
        g_rhs.mat.dyn_gate.dyn_to_out_lfo_ext[11][2] = -0.65;
        g_acc.add_assign(&g_rhs);
        g_acc.add_assign(&g_rhs);
        assert_eq!(g_acc.trust_radius, 0.5);
        assert_eq!(g_acc.mat.w_in[0][0], 2.5);
        assert_eq!(g_acc.mat.dyn_gate.dyn_to_out_lfo_ext[11][2], -1.3);

        let mut sc_acc = StripCtrlGradsF64::default();
        let mut sc_rhs = StripCtrlGradsF64::zero();
        sc_rhs.z_stage_l_g[4][1] = 0.5;
        sc_rhs.z_stage_l_k[5][2] = -0.25;
        sc_rhs.z_stage_s_drive[2][3] = 0.75;
        sc_rhs.z_stage_d_bias[1][0] = -0.4;
        sc_rhs.w_ro_head[3][1][27] = 1.25;
        sc_acc.add_assign(&sc_rhs);
        sc_acc.add_assign(&sc_rhs);
        assert_eq!(sc_acc.z_stage_l_g[4][1], 1.0);
        assert_eq!(sc_acc.z_stage_l_k[5][2], -0.5);
        assert_eq!(sc_acc.z_stage_s_drive[2][3], 1.5);
        assert_eq!(sc_acc.z_stage_d_bias[1][0], -0.8);
        assert_eq!(sc_acc.w_ro_head[3][1][27], 2.5);
    }
}
