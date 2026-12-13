//! Double-precision (`f64`) `SONA v5.0` full model forward evaluator and `16,384`-frame streamed
//! chunked-BPTT adjoint (`HB31_LIVE` `2x` direct trajectory evaluation, `StereoVec8` + `1 -> 1`
//! 4-lane mono fast path, `Node 0..2` pooled `{T, P, Q}`, `Node 1` `tau_fb >= 64` wavefront
//! bridge, AP-chained `L_modal`, `T_dense`, `T_sparse_ER`, `T_sparse_Mod`, `UattLossEvaluator`
//! `-80 dB` `band_floor`, and deterministic `0-ULP` multi-core stem sharding; `ADR-0030`).

pub mod chunked;
pub mod hb31;
pub mod node2_bptt;
pub mod pooled_p_bptt;
pub mod strip_bptt;

use dnam_vm::Tier;

use crate::solver::model::{
    NUM_L_MODAL_BIQUADS_ULTRA, NUM_SPARSE_ER_TAPS_ULTRA, NUM_T_DENSE_TAPS_ULTRA,
    NUM_TRANSPORT_QUADS_ULTRA, SONA_V5_MODEL_MAX_STACK_BYTES, SONA_V5_STRIPS_ULTRA,
};
use crate::solver::pooled::op_n_pre::OpNPreGrads;
use crate::solver::pooled::op_t_quad::OpTQuadAdjointGrads;

pub use chunked::{
    SonaV5BpttOutput, SonaV5ForwardOutput, SonaV5ParallelStemResult, StereoAdjointStem,
    eval_v5_model_chunked_bptt, eval_v5_model_forward, eval_v5_model_forward_and_bptt,
    eval_v5_model_uatt_trajectory, eval_v5_stems_parallel_0ulp,
};
pub use hb31::{
    CORE_PDC_BYPASS_1X, CORE_PDC_LIVE_2X, Hb31DownStateF64, Hb31UpStateF64, Node1BridgeParamsF64,
    Node1BridgeStateF64, Sharp3StateF64,
};
pub use node2_bptt::{LModalBiquadGradsF64, Node2CabAndErStateF64, SparseErTapGradsF64};
pub use pooled_p_bptt::{PooledPGradsF64, PooledPParamsF64, PooledPStateF64};
pub use strip_bptt::{
    SonaV5StripGradsF64, StripFwdStepOutF64, StripStateF64, StripStepTapeF64,
    step_strip_forward_f64, step_strip_reverse_f64,
};

/// Canonical streamed chunked-BPTT frame length (`16,384` host frames, `ref[train.pipeline.webgpu-scans-and-ozaki]`).
pub const SONA_V5_CHUNK_BPTT_FRAMES: usize = 16_384;

/// Bounded streamed chunked-BPTT frame length on `wasm32` (`1,024` host frames, keeping `Ultra`
/// `ChunkFrameTape` peak memory well below `50 MiB` inside the `REQ-4.3 <= 512 MiB` browser budget).
pub const SONA_V5_CHUNK_BPTT_FRAMES_WASM: usize = 1_024;

const _: () =
    assert!(SONA_V5_CHUNK_BPTT_FRAMES_WASM >= 64 && SONA_V5_CHUNK_BPTT_FRAMES_WASM <= 1_024);

/// Configuration for `SONA v5.0` forward and chunked-BPTT evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SonaV5EvalConfig {
    /// Active quality tier (`[Lite, Full, Pro, Ultra]`).
    pub tier: Tier,
    /// Host `1x` sample rate in Hz (`48_000.0` canonical).
    pub sample_rate_hz: f64,
    /// Core oversampling factor (`2` = direct `HB31_LIVE` `2x`; `1` = `1x` bypass).
    pub oversample_factor: u16,
    /// Maximum host frames per streamed BPTT chunk (`16,384` default).
    pub chunk_frames: usize,
    /// Enables the `0-ULP` `1 -> 1` 4-lane mono fast path when the model and inputs qualify.
    pub allow_mono_4lane: bool,
    /// Stage dry mix scalar on `s_cab` at `Node 2` (`1.0` default).
    pub tank_dry_mix: f64,
    /// Stage wet scale on `T_sparse_Mod` at `Node 2` (`1.0` default).
    pub wet_scale: f64,
    /// Per-strip output gain scalars `[1.0; 8]` (modulated by `ControlBus` `g_strip_eff`).
    pub g_strip: [f64; SONA_V5_STRIPS_ULTRA],
    /// Differential stereo readout AM gain scalars `[g_l, g_r]` (`slot 31 L/R`, `[1.0, 1.0]` default).
    pub slot31_lr: [f64; 2],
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
            tank_dry_mix: 1.0,
            wet_scale: 1.0,
            g_strip: [1.0; SONA_V5_STRIPS_ULTRA],
            slot31_lr: [1.0; 2],
        }
    }
}

/// Stack-safe recursive state of a `SONA v5.0` model across chunk boundaries.
#[derive(Clone, Debug, PartialEq)]
pub struct SonaV5EvalState {
    /// `HB31_LIVE` `1x -> 2x` upsampler state.
    pub hb31_up: Hb31UpStateF64,
    /// `DECIM47_LIVE` `2x -> 1x` downsampler state.
    pub hb31_dn: Hb31DownStateF64,
    /// `SHARP3` `1x` post-core sharpener state (`352.8..384 kHz`).
    pub sharp3: Sharp3StateF64,
    /// `PooledBusP` recursive state (`T1` DC + `H1` Hilbert + `4x Q0.32` phasors).
    pub pooled_p: PooledPStateF64,
    /// Gated `Node 1` mid-strip `tau_fb >= 64` feedback bridge state.
    pub node1: Node1BridgeStateF64,
    /// Eight homogeneous `[L -> M -> D -> S] x 4 + L_4` strip states (heap-boxed).
    pub strips: Box<[StripStateF64; SONA_V5_STRIPS_ULTRA]>,
    /// `Node 2` Step 1 + Step 2 (`u_1x`, `s_core`, `L_modal`, `s_cab`, `T_sparse_ER`) state.
    pub node2: Node2CabAndErStateF64,
    /// `Node 0` pre-core `Q` held ZOH state `[L, R]`.
    pub q_pre_held: [f64; 2],
    /// `Node 2` post-core `Q` held ZOH state `[L, R]`.
    pub q_post_held: [f64; 2],
}

impl Default for SonaV5EvalState {
    fn default() -> Self {
        Self {
            hb31_up: Hb31UpStateF64::default(),
            hb31_dn: Hb31DownStateF64::default(),
            sharp3: Sharp3StateF64::default(),
            pooled_p: PooledPStateF64::default(),
            node1: Node1BridgeStateF64::default(),
            strips: Box::new([StripStateF64::default(); SONA_V5_STRIPS_ULTRA]),
            node2: Node2CabAndErStateF64::default(),
            q_pre_held: [0.0; 2],
            q_post_held: [0.0; 2],
        }
    }
}

const _: () = assert!(core::mem::size_of::<SonaV5EvalState>() <= SONA_V5_MODEL_MAX_STACK_BYTES);

/// Stack-safe exact reverse-mode parameter gradients across every `SONA v5.0` operator family.
#[derive(Clone, Debug, PartialEq)]
pub struct SonaV5EvalGrads {
    /// Per-strip `[L -> M -> D -> S] x 4 + L_4` parameter gradients (heap-boxed).
    pub strips: Box<[SonaV5StripGradsF64; SONA_V5_STRIPS_ULTRA]>,
    /// Left `T_dense` early FIR tap gradients (heap-boxed).
    pub t_dense_l: Box<[f64; NUM_T_DENSE_TAPS_ULTRA]>,
    /// Right `T_dense` early FIR tap gradients (heap-boxed).
    pub t_dense_r: Box<[f64; NUM_T_DENSE_TAPS_ULTRA]>,
    /// AP-chained `L_modal` biquad gradients (heap-boxed).
    pub l_modal: Box<[LModalBiquadGradsF64; NUM_L_MODAL_BIQUADS_ULTRA]>,
    /// `T_sparse_ER` reflection tap gradients (heap-boxed).
    pub t_sparse_er: Box<[SparseErTapGradsF64; NUM_SPARSE_ER_TAPS_ULTRA]>,
    /// `T_sparse_Mod` `Op-T` transport quad gradients (heap-boxed).
    pub transport_quads: Box<[OpTQuadAdjointGrads; NUM_TRANSPORT_QUADS_ULTRA]>,
    /// Direct dry bypass `G_di[L, R]` gradients.
    pub g_di_lr: [f64; 2],
    /// Active tier output loudness trim gradient (`tier_gain_trim[tier]`).
    pub tier_gain_trim: f64,
    /// `PooledBusP` parameter gradients.
    pub pooled_p: PooledPGradsF64,
    /// Gradient wrt `pooled_p.crossbar_op_gains[1]` (`op_t_gain`).
    pub d_op_t_gain: f64,
    /// Gradient wrt `temporal_route.node0_ret_lr[2]`.
    pub d_node0_ret_lr: [f64; 2],
    /// Gradient wrt `temporal_route.opt_to_lr[16][2]`.
    pub d_opt_to_lr: [[f64; 2]; 16],
    /// Gradient wrt `temporal_route.node1_send_lr[2]`.
    pub d_node1_send_lr: [f64; 2],
    /// Gradient wrt `temporal_route.node1_ret_lr[2]`.
    pub d_node1_ret_lr: [f64; 2],
    /// Gradient wrt `temporal_route.node1_fb_gain`.
    pub d_node1_fb_gain: f64,
    /// Gradient wrt `temporal_route.node1_tau_fb_48k`.
    pub d_node1_tau_fb_48k: f64,
    /// Pooled `Q` (`Op-N[Pre]`) gradients summed across `Node 0` and `Node 2`.
    pub d_pooled_q: OpNPreGrads,
    /// Gradient wrt `pooled_q.zoh_rate_hz`.
    pub d_q_zoh_rate_hz: f64,
    /// Gradient wrt `pooled_q.node0_mix`.
    pub d_q_node0_mix: f64,
    /// Gradient wrt `pooled_q.node2_mix`.
    pub d_q_node2_mix: f64,
    /// Gradient wrt `SonaV5EvalConfig::tank_dry_mix`.
    pub d_tank_dry_mix: f64,
    /// Gradient wrt `SonaV5EvalConfig::wet_scale`.
    pub d_wet_scale: f64,
    /// Gradient wrt `SonaV5EvalConfig::slot31_lr`.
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
            t_dense_l: Box::new([0.0; NUM_T_DENSE_TAPS_ULTRA]),
            t_dense_r: Box::new([0.0; NUM_T_DENSE_TAPS_ULTRA]),
            l_modal: Box::new([LModalBiquadGradsF64::default(); NUM_L_MODAL_BIQUADS_ULTRA]),
            t_sparse_er: Box::new([SparseErTapGradsF64::default(); NUM_SPARSE_ER_TAPS_ULTRA]),
            transport_quads: Box::new([OpTQuadAdjointGrads::default(); NUM_TRANSPORT_QUADS_ULTRA]),
            g_di_lr: [0.0; 2],
            tier_gain_trim: 0.0,
            pooled_p: PooledPGradsF64::default(),
            d_op_t_gain: 0.0,
            d_node0_ret_lr: [0.0; 2],
            d_opt_to_lr: [[0.0; 2]; 16],
            d_node1_send_lr: [0.0; 2],
            d_node1_ret_lr: [0.0; 2],
            d_node1_fb_gain: 0.0,
            d_node1_tau_fb_48k: 0.0,
            d_pooled_q: OpNPreGrads::default(),
            d_q_zoh_rate_hz: 0.0,
            d_q_node0_mix: 0.0,
            d_q_node2_mix: 0.0,
            d_tank_dry_mix: 0.0,
            d_wet_scale: 0.0,
            d_slot31_lr: [0.0; 2],
        }
    }

    /// Accumulates `rhs` into `self` in canonical deterministic field order (`0-ULP`).
    pub fn add_assign(&mut self, rhs: &Self) {
        for s in 0..SONA_V5_STRIPS_ULTRA {
            self.strips[s].add_assign(&rhs.strips[s]);
        }
        for i in 0..NUM_T_DENSE_TAPS_ULTRA {
            self.t_dense_l[i] += rhs.t_dense_l[i];
            self.t_dense_r[i] += rhs.t_dense_r[i];
        }
        for j in 0..NUM_L_MODAL_BIQUADS_ULTRA {
            self.l_modal[j].add_assign(&rhs.l_modal[j]);
        }
        for i in 0..NUM_SPARSE_ER_TAPS_ULTRA {
            self.t_sparse_er[i].add_assign(&rhs.t_sparse_er[i]);
        }
        for q in 0..NUM_TRANSPORT_QUADS_ULTRA {
            self.transport_quads[q].accumulate(&rhs.transport_quads[q]);
        }
        self.g_di_lr[0] += rhs.g_di_lr[0];
        self.g_di_lr[1] += rhs.g_di_lr[1];
        self.tier_gain_trim += rhs.tier_gain_trim;
        self.pooled_p.add_assign(&rhs.pooled_p);
        self.d_op_t_gain += rhs.d_op_t_gain;
        for ch in 0..2 {
            self.d_node0_ret_lr[ch] += rhs.d_node0_ret_lr[ch];
            self.d_node1_send_lr[ch] += rhs.d_node1_send_lr[ch];
            self.d_node1_ret_lr[ch] += rhs.d_node1_ret_lr[ch];
        }
        for idx in 0..16 {
            self.d_opt_to_lr[idx][0] += rhs.d_opt_to_lr[idx][0];
            self.d_opt_to_lr[idx][1] += rhs.d_opt_to_lr[idx][1];
        }
        self.d_node1_fb_gain += rhs.d_node1_fb_gain;
        self.d_node1_tau_fb_48k += rhs.d_node1_tau_fb_48k;
        self.d_pooled_q.accumulate(rhs.d_pooled_q);
        self.d_q_zoh_rate_hz += rhs.d_q_zoh_rate_hz;
        self.d_q_node0_mix += rhs.d_q_node0_mix;
        self.d_q_node2_mix += rhs.d_q_node2_mix;
        self.d_tank_dry_mix += rhs.d_tank_dry_mix;
        self.d_wet_scale += rhs.d_wet_scale;
        self.d_slot31_lr[0] += rhs.d_slot31_lr[0];
        self.d_slot31_lr[1] += rhs.d_slot31_lr[1];
    }
}
