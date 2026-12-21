//! Double-precision (`f64`) `SONA v5.0` Strip-Highway full model forward evaluator and
//! `16,384`-frame (`1,024`-frame on `wasm32`) streamed chunked-BPTT adjoint (`HB31_LIVE` `2x` /
//! `SHARP3` `1x` direct trajectory evaluation, `StereoVec8` + `1 -> 1` 4-lane mono fast path,
//! front-end `D_0`, pre/post `Pooled Q`, `Pooled P`, causal 3-source `(u_in, s_core_<t, v_T)`
//! Strip-Highway with transitive `quad_vt_causal_mask`, `[16..64]` `1x` `T` reflections,
//! `[1..4]` `TransportQuad`s, `UattLossEvaluator` `-80 dB` `band_floor`, and deterministic `0-ULP`
//! multi-core stem sharding; `ADR-0030`, `ref[train.pipeline.isomorphism-parity]`).

pub mod chunked;
pub mod d0_front_bptt;
pub mod hb31;
pub mod lower_cache;
pub mod pooled_p_bptt;
pub mod pss;
pub mod strip_bptt;
pub mod t_refl_bptt;

use dnam_vm::Tier;

use crate::solver::model::{
    NUM_SPARSE_ER_TAPS_ULTRA, NUM_TRANSPORT_QUADS_ULTRA, SONA_V5_MODEL_MAX_STACK_BYTES,
    SONA_V5_STRIPS_ULTRA,
};
use crate::solver::pooled::op_n_pre::OpNPreGrads;
use crate::solver::pooled::op_t_quad::OpTQuadAdjointGrads;

pub use chunked::{
    SonaV5BpttOutput, SonaV5CarryState, SonaV5ForwardOutput, SonaV5ParallelStemResult,
    StereoAdjointStem, eval_v5_model_chunked_bptt, eval_v5_model_chunked_bptt_carrying_state,
    eval_v5_model_forward, eval_v5_model_forward_and_bptt, eval_v5_model_forward_carrying_state,
    eval_v5_model_uatt_trajectory, eval_v5_stems_parallel_0ulp,
};
pub use d0_front_bptt::{D0FrontGradsF64, D0FrontParamsF64, D0FrontStateF64};
pub use hb31::{
    CORE_PDC_BYPASS_1X, CORE_PDC_LIVE_2X, Hb31DownStateF64, Hb31UpStateF64, Sharp3StateF64,
};
pub use lower_cache::{
    LowerTierStripCache, eval_v5_model_chunked_bptt_cached, eval_v5_model_forward_cached,
    extract_v5_basis_matrix_1x_cached,
};
pub use pooled_p_bptt::{PooledPGradsF64, PooledPParamsF64, PooledPStateF64};
pub use pss::{
    PSS_MIN_PERIOD_FRAMES, PssEligibility, PssFallbackReason, PssScalarFixedPoint,
    StripPssForwardOutput, StripPssTape, check_pss_periodicity_guard,
    compute_v5_model_pss_initial_state, eval_strip_pss_bptt_f64, eval_strip_pss_forward_f64,
    eval_v5_model_pss_bptt, eval_v5_model_pss_forward, mat2_mul, mat2_pow,
    solve_asym_paralru_pss_orbit, solve_linear_1pole_ift_wrap, solve_linear_1pole_pss,
    solve_linear_2x2_ift_wrap, solve_linear_2x2_pss, solve_play_adaa1_pss_orbit,
};
pub use strip_bptt::{
    SimdF64x4, SonaV5StripGradsF64, StripFwdStepOutF64, StripHighwayInF64, StripRevStepOutF64,
    StripStateF64, StripStepTapeF64, step_strip_forward_f64, step_strip_reverse_f64,
};
pub use t_refl_bptt::{
    SparseErTapGradsF64, TReflStateF64, TransportReflectionTapGradsF64, Y_STRIPS_RING_CAP,
};

/// Canonical streamed chunked-BPTT frame length (`16,384` host frames, `ref[train.pipeline.webgpu-scans-and-ozaki]`).
pub const SONA_V5_CHUNK_BPTT_FRAMES: usize = 16_384;

/// Bounded streamed chunked-BPTT frame length on `wasm32` (`1,024` host frames, keeping `Ultra`
/// `ChunkFrameTape` peak memory well below `50 MiB` inside the `REQ-4.3 <= 512 MiB` browser budget).
pub const SONA_V5_CHUNK_BPTT_FRAMES_WASM: usize = 1_024;

const _: () =
    assert!(SONA_V5_CHUNK_BPTT_FRAMES_WASM >= 64 && SONA_V5_CHUNK_BPTT_FRAMES_WASM <= 1_024);

/// Configuration for `SONA v5.0` Strip-Highway forward and chunked-BPTT evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SonaV5EvalConfig {
    /// Active quality tier (`[Lite, Full, Pro, Ultra]`).
    pub tier: Tier,
    /// Host `1x` sample rate in Hz (`48_000.0` canonical).
    pub sample_rate_hz: f64,
    /// Core oversampling factor (`2` = direct `HB31_LIVE` `2x`; `1` = `1x` + `SHARP3`).
    pub oversample_factor: u16,
    /// Maximum host frames per streamed BPTT chunk (`16,384` default).
    pub chunk_frames: usize,
    /// Enables the `0-ULP` `1 -> 1` 4-lane mono fast path when the model and inputs qualify.
    pub allow_mono_4lane: bool,
    /// Linear gain scalar on unified `1x` `T` reflections (`slot 22`, `1.0` default).
    pub t_refl_gain: f64,
    /// Stage wet scale on `TransportQuad` outputs (`slot 15`, `1.0` default).
    pub wet_scale: f64,
    /// Per-strip output gain scalars `[1.0; 8]` (modulated by `ControlBus` `g_strip_eff`).
    pub g_strip: [f64; SONA_V5_STRIPS_ULTRA],
    /// Differential stereo readout AM gain scalars `[g_l, g_r]` (`slot 31 L/R`, `[1.0, 1.0]` default).
    pub slot31_lr: [f64; 2],
    /// Optional exact integer period length `N_p` (`Some(16_384)` on settled Regime-1 multisines)
    /// activating analytical Periodic Steady-State (`PSS`) and IFT wrap-around BPTT whenever the
    /// periodicity guard confirms exact `N_p`-periodicity (`None` default -> standard rollout).
    pub pss_period_frames: Option<usize>,
}

impl Default for SonaV5EvalConfig {
    fn default() -> Self {
        Self {
            tier: Tier::Ultra,
            sample_rate_hz: 48_000.0,
            oversample_factor: 2,
            #[cfg(target_arch = "wasm32")]
            chunk_frames: SONA_V5_CHUNK_BPTT_FRAMES_WASM,
            #[cfg(not(target_arch = "wasm32"))]
            chunk_frames: SONA_V5_CHUNK_BPTT_FRAMES,
            allow_mono_4lane: true,
            t_refl_gain: 1.0,
            wet_scale: 1.0,
            g_strip: [1.0; SONA_V5_STRIPS_ULTRA],
            slot31_lr: [1.0, 1.0],
            pss_period_frames: None,
        }
    }
}

/// Stack-safe recursive state of a `SONA v5.0` Strip-Highway model across chunk boundaries.
#[derive(Clone, Debug, PartialEq)]
pub struct SonaV5EvalState {
    /// Front-end `D_0` 4-lane envelope detector state.
    pub d0_front: D0FrontStateF64,
    /// Pre-core `Pooled Q` held ZOH state `[L, R]`.
    pub q_pre_held: [f64; 2],
    /// Primary `HB31_LIVE` `1x -> 2x` upsampler state (`u_front`).
    pub hb31_up: Hb31UpStateF64,
    /// Per-tier `HB31_LIVE` `1x -> 2x` upsampler states for tier-causal `v_T[0..4]`.
    pub vt_up: [Hb31UpStateF64; 4],
    /// Primary `DECIM47_LIVE` `2x -> 1x` downsampler state (`y_strips`).
    pub hb31_dn: Hb31DownStateF64,
    /// Per-prefix `DECIM47_LIVE` `2x -> 1x` downsampler states (`causal_prefixes[0..3]`).
    pub prefix_dn: [Hb31DownStateF64; 3],
    /// Primary `SHARP3` `1x` post-core sharpener state (`m_core == 1`).
    pub sharp3: Sharp3StateF64,
    /// Per-prefix `SHARP3` `1x` sharpener states (`causal_prefixes[0..3]` at `m_core == 1`).
    pub prefix_sharp3: [Sharp3StateF64; 3],
    /// `PooledBusP` recursive state (`T1` DC + `H1` Hilbert + `4x Q0.32` phasors).
    pub pooled_p: PooledPStateF64,
    /// Eight homogeneous `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` strip states (heap-boxed).
    pub strips: Box<[StripStateF64; SONA_V5_STRIPS_ULTRA]>,
    /// Unified `1x` `T` reflection & `u_pdc` dry alignment state.
    pub t_refl: TReflStateF64,
    /// Post-sum `Pooled Q` held ZOH state `[L, R]`.
    pub q_post_held: [f64; 2],
}

impl Default for SonaV5EvalState {
    fn default() -> Self {
        Self {
            d0_front: D0FrontStateF64::default(),
            q_pre_held: [0.0; 2],
            hb31_up: Hb31UpStateF64::default(),
            vt_up: [Hb31UpStateF64::default(); 4],
            hb31_dn: Hb31DownStateF64::default(),
            prefix_dn: [Hb31DownStateF64::default(); 3],
            sharp3: Sharp3StateF64::default(),
            prefix_sharp3: [Sharp3StateF64::default(); 3],
            pooled_p: PooledPStateF64::default(),
            strips: Box::new([StripStateF64::default(); SONA_V5_STRIPS_ULTRA]),
            t_refl: TReflStateF64::default(),
            q_post_held: [0.0; 2],
        }
    }
}

const _: () = assert!(core::mem::size_of::<SonaV5EvalState>() <= SONA_V5_MODEL_MAX_STACK_BYTES);

/// Stack-safe exact reverse-mode parameter gradients across every `SONA v5.0` Strip-Highway operator.
#[derive(Clone, Debug, PartialEq)]
pub struct SonaV5EvalGrads {
    /// Per-strip `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` parameter gradients (heap-boxed).
    pub strips: Box<[SonaV5StripGradsF64; SONA_V5_STRIPS_ULTRA]>,
    /// Unified `1x` `T` continuous-lag reflection tap gradients (`[0..64]`, heap-boxed).
    pub t_reflections: Box<[SparseErTapGradsF64; NUM_SPARSE_ER_TAPS_ULTRA]>,
    /// `Op-T` `TransportQuad` gradients (`[0..4]`, heap-boxed).
    pub transport_quads: Box<[OpTQuadAdjointGrads; NUM_TRANSPORT_QUADS_ULTRA]>,
    /// Direct dry bypass `G_di[L, R]` gradients.
    pub g_di_lr: [f64; 2],
    /// Active tier output loudness trim gradient (`tier_gain_trim[tier]`).
    pub tier_gain_trim: f64,
    /// `PooledBusP` parameter gradients.
    pub pooled_p: PooledPGradsF64,
    /// Front-end `D_0` sensing & Log-Knee VCA parameter gradients.
    pub d0_front: D0FrontGradsF64,
    /// Gradient wrt `pooled_p.crossbar_op_gains[1]` (`op_t_gain`).
    pub d_op_t_gain: f64,
    /// Gradient wrt `temporal_route.opt_to_lr[16][2]`.
    pub d_opt_to_lr: [[f64; 2]; 16],
    /// Gradient wrt `temporal_route.quad_uin_send`.
    pub d_quad_uin_send: f64,
    /// Pooled `Q` (`Op-N[Pre]`) gradients summed across pre-core and post-sum stages.
    pub d_pooled_q: OpNPreGrads,
    /// Gradient wrt `pooled_q.zoh_rate_hz`.
    pub d_q_zoh_rate_hz: f64,
    /// Gradient wrt `pooled_q.pre_mix`.
    pub d_q_pre_mix: f64,
    /// Gradient wrt `pooled_q.post_mix`.
    pub d_q_post_mix: f64,
    /// Gradient wrt `SonaV5EvalConfig::t_refl_gain` (`slot 22`).
    pub d_t_refl_gain: f64,
    /// Gradient wrt `SonaV5EvalConfig::wet_scale` (`slot 15`).
    pub d_wet_scale: f64,
    /// Gradient wrt `SonaV5EvalConfig::slot31_lr` (`slot 31 L/R`).
    pub d_slot31_lr: [f64; 2],
}

impl Default for SonaV5EvalGrads {
    fn default() -> Self {
        Self::zero()
    }
}

const _: () = assert!(core::mem::size_of::<SonaV5EvalGrads>() <= SONA_V5_MODEL_MAX_STACK_BYTES);

impl SonaV5EvalGrads {
    /// Allocates an all-zero [`SonaV5EvalGrads`] container.
    #[must_use]
    pub fn zero() -> Self {
        Self {
            strips: Box::new([SonaV5StripGradsF64::zero(); SONA_V5_STRIPS_ULTRA]),
            t_reflections: Box::new([SparseErTapGradsF64::default(); NUM_SPARSE_ER_TAPS_ULTRA]),
            transport_quads: Box::new([OpTQuadAdjointGrads::default(); NUM_TRANSPORT_QUADS_ULTRA]),
            g_di_lr: [0.0; 2],
            tier_gain_trim: 0.0,
            pooled_p: PooledPGradsF64::default(),
            d0_front: D0FrontGradsF64::default(),
            d_op_t_gain: 0.0,
            d_opt_to_lr: [[0.0; 2]; 16],
            d_quad_uin_send: 0.0,
            d_pooled_q: OpNPreGrads::default(),
            d_q_zoh_rate_hz: 0.0,
            d_q_pre_mix: 0.0,
            d_q_post_mix: 0.0,
            d_t_refl_gain: 0.0,
            d_wet_scale: 0.0,
            d_slot31_lr: [0.0; 2],
        }
    }

    /// Accumulates `rhs` into `self` in canonical deterministic field order (`0-ULP`).
    pub fn add_assign(&mut self, rhs: &Self) {
        for s in 0..SONA_V5_STRIPS_ULTRA {
            self.strips[s].add_assign(&rhs.strips[s]);
        }
        for i in 0..NUM_SPARSE_ER_TAPS_ULTRA {
            self.t_reflections[i].add_assign(&rhs.t_reflections[i]);
        }
        for q in 0..NUM_TRANSPORT_QUADS_ULTRA {
            self.transport_quads[q].accumulate(&rhs.transport_quads[q]);
        }
        self.g_di_lr[0] += rhs.g_di_lr[0];
        self.g_di_lr[1] += rhs.g_di_lr[1];
        self.tier_gain_trim += rhs.tier_gain_trim;
        self.pooled_p.add_assign(&rhs.pooled_p);
        self.d0_front.add_assign(&rhs.d0_front);
        self.d_op_t_gain += rhs.d_op_t_gain;
        for idx in 0..16 {
            self.d_opt_to_lr[idx][0] += rhs.d_opt_to_lr[idx][0];
            self.d_opt_to_lr[idx][1] += rhs.d_opt_to_lr[idx][1];
        }
        self.d_quad_uin_send += rhs.d_quad_uin_send;
        self.d_pooled_q.accumulate(rhs.d_pooled_q);
        self.d_q_zoh_rate_hz += rhs.d_q_zoh_rate_hz;
        self.d_q_pre_mix += rhs.d_q_pre_mix;
        self.d_q_post_mix += rhs.d_q_post_mix;
        self.d_t_refl_gain += rhs.d_t_refl_gain;
        self.d_wet_scale += rhs.d_wet_scale;
        self.d_slot31_lr[0] += rhs.d_slot31_lr[0];
        self.d_slot31_lr[1] += rhs.d_slot31_lr[1];
    }
}
