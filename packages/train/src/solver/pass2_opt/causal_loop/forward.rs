//! Frame-interleaved exact causal forward evaluator when `Op-T` Top-of-Frame crossbar
//! feedback (`opt_to_lr * crossbar_op_gains[1]`) closes a live recurrent loop
//! (`ref[train.pipeline.backbone-trajectory-opt]`, `ref[dsp.op-t.ring.declaration]`).

use dnam_kernels::{
    CORE_OS_LIVE_LATENCY_1X, CoreQuadV4Block0StateStereo8, CoreQuadV4ParamsStereo4, GpuVec4,
    InterleavedStereo8, KernelVec4, SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL, SONA_V4_FRONT_SVF_SLOTS,
    SONA_V4_ULTRA_QUAD_TRAVERSAL_ORDER, StereoVec8, TINY_CROSSING_EPS,
    step_core_quad_v4_phs_stereo8, step_core_quad_v4_stereo8,
};

use crate::cpu::core_and_adjoint::adjoint_math::{
    LaneForwardFrame, QuadLaneParams, flush_zero, needs_b_staging, stage_b_all_for_tile,
    step_lane_forward_v4,
};
use crate::cpu::core_and_adjoint::{canon_vec4, read_checkpoint, write_checkpoint};
use crate::gpu::abi::{FEATURE_VEC4_STRIDE, TILE_CKPT_VEC4_STRIDE, TILE_FRAMES};

use super::super::super::model::cascade::{front_svf_count_for_quads, sanitize_unit_f64};
use super::super::super::model::{NUM_FIR_TAPS_ULTRA, SonaModelF64};
use super::super::adjoints::{KautzChannelStepper, RoPoleResolved};
use super::super::crossbar::{CrossbarForwardStream, step_opt_crossbar_taps_and_adjoint};
use super::super::eval::core_adj::{
    IncomingTileStep, active_opt_quads_for_core_quads, active_tiles_for_quads,
    collect_incoming_tiles,
};
use super::super::op_n_pre::OpNPreResolved;
use super::super::op_t_quad::bank::step_op_t_bank_frame_fwd;
use super::super::op_t_quad::forward::{OpTQuadStepState, OpTResolvedParams, OpTTopRead};
use super::super::op_t_quad::is_op_t_quad_active;
use super::super::sensory::eval_sensory_quad_and_adjoint;
use super::CausalLoopBuffers;
use super::adjoint::StagedTileB;
use super::os2x::{Os2xDecimator, Os2xUpsampler};

#[derive(Clone, Copy)]
pub(super) struct OpTQuadChunkScalar {
    pub damp_state: [f64; 4],
    pub dc_x_prev: [f64; 4],
    pub dc_y_prev: [f64; 4],
    pub eta_lpf_state: [f64; 4],
    pub wet_raw_prev: [f64; 2],
    pub wet_out_prev: [f64; 2],
    pub last_wet_sums: [f64; 2],
    pub t_idx: usize,
}

impl OpTQuadChunkScalar {
    pub(super) fn from_state(st: &OpTQuadStepState) -> Self {
        Self {
            damp_state: st.damp_state,
            dc_x_prev: st.dc_x_prev,
            dc_y_prev: st.dc_y_prev,
            eta_lpf_state: st.eta_lpf_state,
            wet_raw_prev: st.wet_raw_prev,
            wet_out_prev: st.wet_out_prev,
            last_wet_sums: st.last_wet_sums,
            t_idx: st.t_idx,
        }
    }

    pub(super) fn apply_to_state(&self, st: &mut OpTQuadStepState) {
        st.damp_state = self.damp_state;
        st.dc_x_prev = self.dc_x_prev;
        st.dc_y_prev = self.dc_y_prev;
        st.eta_lpf_state = self.eta_lpf_state;
        st.wet_raw_prev = self.wet_raw_prev;
        st.wet_out_prev = self.wet_out_prev;
        st.last_wet_sums = self.last_wet_sums;
        st.t_idx = self.t_idx;
    }
}

pub(super) type CoreKpList = Vec<(bool, CoreQuadV4ParamsStereo4<GpuVec4>, [QuadLaneParams; 4])>;
pub(super) type FrontKpList = Vec<(CoreQuadV4ParamsStereo4<GpuVec4>, [QuadLaneParams; 4])>;

pub(super) struct CausalLoopCoreSetup {
    pub kparams: Vec<CoreQuadV4ParamsStereo4<GpuVec4>>,
    pub in_mids: Vec<[f64; 4]>,
    pub in_sides: Vec<[f64; 4]>,
    pub incoming_per_q: Vec<Vec<IncomingTileStep>>,
    pub num_front: usize,
    pub front_kparams: [CoreQuadV4ParamsStereo4<GpuVec4>; 3],
}

pub(super) fn build_causal_loop_core_setup(
    model: &SonaModelF64,
    q_count: usize,
    active_tiles: usize,
    rho_core: f64,
) -> CausalLoopCoreSetup {
    let kparams = (0..q_count)
        .map(|q| {
            let block_idx = SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL[q].0 as u32;
            model.core_quads[q]
                .rescaled_for_rho(rho_core)
                .to_v4_kernel_params_for_block(block_idx)
        })
        .collect();
    let in_mids = (0..q_count)
        .map(|q| {
            core::array::from_fn(|d| {
                sanitize_unit_f64(model.core_quads[q].in_mid_weight[d], -16.0, 16.0, 0.0)
            })
        })
        .collect();
    let in_sides = (0..q_count)
        .map(|q| {
            core::array::from_fn(|d| {
                sanitize_unit_f64(model.core_quads[q].in_side_weight[d], -16.0, 16.0, 0.0)
            })
        })
        .collect();
    let mut quad_done = [false; 10];
    let mut incoming_per_q: Vec<_> = (0..q_count).map(|_| Vec::new()).collect();
    for &q in &SONA_V4_ULTRA_QUAD_TRAVERSAL_ORDER {
        if q < q_count {
            incoming_per_q[q] = collect_incoming_tiles(model, q, q_count, active_tiles, &quad_done);
            quad_done[q] = true;
        }
    }
    let num_front = front_svf_count_for_quads(q_count).min(3);
    let front_kparams =
        core::array::from_fn(|fi| model.front_svf[fi].to_direct_linear_kernel_params(rho_core));
    CausalLoopCoreSetup {
        kparams,
        in_mids,
        in_sides,
        incoming_per_q,
        num_front,
        front_kparams,
    }
}

pub(super) fn build_core_and_front_kp_lists(
    model: &SonaModelF64,
    q_count: usize,
    num_front: usize,
    rho_core: f64,
) -> (CoreKpList, FrontKpList) {
    let kp_list = (0..q_count)
        .map(|q| {
            let block_idx = SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL[q].0 as u32;
            let kp = model.core_quads[q]
                .rescaled_for_rho(rho_core)
                .to_v4_kernel_params_for_block(block_idx);
            let lps = core::array::from_fn(|c| QuadLaneParams::extract(&kp, c));
            (block_idx == 0, kp, lps)
        })
        .collect();
    let front_kp_list = (0..num_front)
        .map(|fi| {
            let kp = model.front_svf[fi].to_direct_linear_kernel_params(rho_core);
            let lps = core::array::from_fn(|c| QuadLaneParams::extract(&kp, c));
            (kp, lps)
        })
        .collect();
    (kp_list, front_kp_list)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn replay_tile_lanes_and_stage_b(
    buf: &CausalLoopBuffers,
    q_count: usize,
    num_front: usize,
    n_core: usize,
    num_tiles: usize,
    tile: usize,
    tile_base: usize,
    valid_len: usize,
    kp_list: &CoreKpList,
    front_kp_list: &FrontKpList,
) -> (
    Vec<[Vec<LaneForwardFrame>; 4]>,
    Vec<StagedTileB>,
    Vec<[Vec<LaneForwardFrame>; 4]>,
) {
    let mut tile_fwd: Vec<[Vec<LaneForwardFrame>; 4]> = Vec::with_capacity(q_count);
    let mut staged_tiles: Vec<StagedTileB> = Vec::with_capacity(q_count);
    for q in 0..q_count {
        let ckpt = read_checkpoint(&buf.tile_checkpoints, q, num_tiles, tile);
        let (s1_l, s1_r) = ckpt.block.svf_s1.into_lr();
        let (s2_l, s2_r) = ckpt.block.svf_s2.into_lr();
        let (v_l, v_r) = ckpt.block.lru_v.into_lr();
        let (ap_l, ap_r) = ckpt.block.adaa_prev.into_lr();
        let (sl1_l, sl1_r) = ckpt.svf_lin_s1.into_lr();
        let (sl2_l, sl2_r) = ckpt.svf_lin_s2.into_lr();
        let (s1la, s1ra) = (s1_l.to_array(), s1_r.to_array());
        let (s2la, s2ra) = (s2_l.to_array(), s2_r.to_array());
        let (vla, vra) = (v_l.to_array(), v_r.to_array());
        let (apla, apra) = (ap_l.to_array(), ap_r.to_array());
        let (sl1la, sl1ra) = (sl1_l.to_array(), sl1_r.to_array());
        let (sl2la, sl2ra) = (sl2_l.to_array(), sl2_r.to_array());
        let is_phs = kp_list[q].0;
        let q_params = &kp_list[q].1;
        let lane_frames: [Vec<LaneForwardFrame>; 4] = core::array::from_fn(|c| {
            let lp = &kp_list[q].2[c];
            let (svf_c, lru_c) = (lp.svf_coeffs(), lp.lru_coeffs());
            let mut lane_state = [
                s1la[c], s2la[c], s1ra[c], s2ra[c], vla[c], vra[c], apla[c], apra[c], sl1la[c],
                sl2la[c], sl1ra[c], sl2ra[c],
            ];
            (0..valid_len)
                .map(|local_t| {
                    let sub_t = tile_base + local_t;
                    let in_base = (q * n_core + sub_t) * 2;
                    let u_l = flush_zero(buf.core_inputs[in_base][c]);
                    let u_r = flush_zero(buf.core_inputs[in_base + 1][c]);
                    step_lane_forward_v4(lp, &svf_c, &lru_c, u_l, u_r, &mut lane_state, is_phs)
                })
                .collect()
        });
        let staged = if needs_b_staging(q_params) {
            let tile_fb = (q * n_core + tile_base) * FEATURE_VEC4_STRIDE;
            Some(stage_b_all_for_tile(
                q_params,
                &lane_frames,
                &buf.feature_outputs[tile_fb..],
                TINY_CROSSING_EPS,
            ))
        } else {
            None
        };
        tile_fwd.push(lane_frames);
        staged_tiles.push(staged);
    }

    let mut front_tile_fwd: Vec<[Vec<LaneForwardFrame>; 4]> = Vec::with_capacity(num_front);
    for fi in 0..num_front {
        let ckpt = read_checkpoint(&buf.front_checkpoints, fi, num_tiles, tile);
        let (s1_l, s1_r) = ckpt.block.svf_s1.into_lr();
        let (s2_l, s2_r) = ckpt.block.svf_s2.into_lr();
        let (s1la, s1ra) = (s1_l.to_array(), s1_r.to_array());
        let (s2la, s2ra) = (s2_l.to_array(), s2_r.to_array());
        let lane_frames: [Vec<LaneForwardFrame>; 4] = core::array::from_fn(|c| {
            let lp = &front_kp_list[fi].1[c];
            let (svf_c, lru_c) = (lp.svf_coeffs(), lp.lru_coeffs());
            let mut lane_state = [
                s1la[c], s2la[c], s1ra[c], s2ra[c], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ];
            (0..valid_len)
                .map(|local_t| {
                    let sub_t = tile_base + local_t;
                    let in_base = (fi * n_core + sub_t) * 2;
                    let u_l = flush_zero(buf.front_inputs[in_base][c]);
                    let u_r = flush_zero(buf.front_inputs[in_base + 1][c]);
                    step_lane_forward_v4(lp, &svf_c, &lru_c, u_l, u_r, &mut lane_state, false)
                })
                .collect()
        });
        front_tile_fwd.push(lane_frames);
    }
    (tile_fwd, staged_tiles, front_tile_fwd)
}

/// Evaluates the full frame-interleaved forward graph matching `dnam-vm`.
pub(crate) fn eval_causal_loop_forward(
    model: &SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
    active_quads: usize,
    record_trace: bool,
) -> CausalLoopBuffers {
    let n = in_l.len().min(in_r.len());
    let q_count = active_quads.clamp(1, 10);
    let active_opt_quads = active_opt_quads_for_core_quads(q_count);
    let active_tiles = active_tiles_for_quads(q_count);
    let include_stereo_phase = q_count > 4;
    let sr = if model.sample_rate_hz.is_finite() && model.sample_rate_hz > 0.0 {
        model.sample_rate_hz
    } else {
        48_000.0
    };
    let os2x = sr <= 192_000.0;
    let os_lat = if os2x { CORE_OS_LIVE_LATENCY_1X } else { 0 };
    let n_eff = n + os_lat;
    let n_core = if os2x { 2 * n_eff } else { n_eff };
    let rho_1x = 48_000.0 / sr.max(8_000.0);
    let rho_core = if os2x { 0.5 * rho_1x } else { rho_1x };

    let mut in_pad_l = Vec::with_capacity(n_eff);
    in_pad_l.extend_from_slice(&in_l[..n]);
    in_pad_l.resize(n_eff, 0.0);
    let mut in_pad_r = Vec::with_capacity(n_eff);
    in_pad_r.extend_from_slice(&in_r[..n]);
    in_pad_r.resize(n_eff, 0.0);

    let (u_sense_l, u_sense_r, _) =
        eval_sensory_quad_and_adjoint(model, &in_pad_l, &in_pad_r, None, None);
    let sr_core = if os2x { 2.0 * sr } else { sr };
    let mut cb_stream = CrossbarForwardStream::new(
        model,
        q_count,
        include_stereo_phase,
        sr_core,
        n_core,
        record_trace,
    );
    let mut cb_by_frame_l = if record_trace && cb_stream.active {
        vec![[0.0_f64; 4]; n_core * q_count]
    } else {
        Vec::new()
    };
    let mut cb_by_frame_r = if record_trace && cb_stream.active {
        vec![[0.0_f64; 4]; n_core * q_count]
    } else {
        Vec::new()
    };

    let op_t_gain_raw = model.crossbar_op_gains[1];
    let op_t_gain = if op_t_gain_raw.is_finite() {
        op_t_gain_raw.clamp(-4.0, 4.0)
    } else {
        0.0
    };
    let op_t_gain_open = op_t_gain_raw.is_finite() && op_t_gain_raw.abs() < 4.0;
    let opt_to_lr_san: [[f64; 2]; 16] =
        core::array::from_fn(|i| model.opt_to_lr[i].map(|v| sanitize_unit_f64(v, -4.0, 4.0, 0.0)));
    let dry_mix = sanitize_unit_f64(model.tank_dry_mix, -2.0, 2.0, 1.0);
    let dry_mix_open = model.tank_dry_mix.is_finite() && model.tank_dry_mix.abs() < 2.0;
    let wet_scale = sanitize_unit_f64(model.op_t_wet_scale, 0.0, 2.0, 1.0);
    let wet_scale_open = model.op_t_wet_scale.is_finite()
        && model.op_t_wet_scale >= 0.0
        && model.op_t_wet_scale < 2.0;

    let op_n_resolved = OpNPreResolved::new_with_kappa(
        model.op_n_pre_gamma_bc,
        model.op_n_pre_zoh_hold_depth,
        model.op_n_pre_kappa_h,
        model.op_n_pre_beta_q,
        sr,
    );
    let ro_resolved = RoPoleResolved::new(model.ro_pole_48k, rho_core);
    let active_fir = model.active_fir_taps.min(NUM_FIR_TAPS_ULTRA);
    let (eff_fir_l, eff_fir_r) =
        super::super::eval::resolve_host_fir_kernels(model, active_fir, q_count, sr);
    let eff_fir_len = eff_fir_l.len().min(eff_fir_r.len());
    let active_k = model.active_kautz_pairs.min(model.kautz.len());

    let cb_lfo_ctx = model.extract_cb_lfo_context();
    let mut opt_active = [false; 4];
    let mut opt_fwd: [Option<OpTQuadStepState>; 4] = core::array::from_fn(|q| {
        if q >= active_opt_quads {
            return None;
        }
        let active = is_op_t_quad_active(&model.transport_quads[q]);
        opt_active[q] = active;
        active.then(|| {
            let mut cb_tap_mask: u8 = 0;
            let mut d_os_tap = [0.0_f64; 4];
            for k in 0..4 {
                let [wl, wr] = opt_to_lr_san[q * 4 + k];
                if wl.abs() > 0.0 || wr.abs() > 0.0 {
                    cb_tap_mask |= 1_u8 << k;
                    d_os_tap[k] = os_lat as f64;
                }
            }
            let p = OpTResolvedParams::from_quad_with_os_and_cb(
                &model.transport_quads[q],
                sr,
                n_eff,
                model.dc_blocker_pole_5hz,
                (cb_tap_mask, d_os_tap, &cb_lfo_ctx),
            );
            OpTQuadStepState::new(p, n_eff, record_trace)
        })
    });

    let CausalLoopCoreSetup {
        kparams,
        in_mids,
        in_sides,
        incoming_per_q,
        num_front,
        front_kparams,
    } = build_causal_loop_core_setup(model, q_count, active_tiles, rho_core);
    let mut quad_states: Vec<CoreQuadV4Block0StateStereo8<InterleavedStereo8<GpuVec4>>> =
        vec![CoreQuadV4Block0StateStereo8::zero(); q_count];
    let mut front_states: [CoreQuadV4Block0StateStereo8<InterleavedStereo8<GpuVec4>>; 3] =
        [CoreQuadV4Block0StateStereo8::zero(); 3];

    let num_tiles = n_core.div_ceil(TILE_FRAMES);
    let ckpt_per_quad = if record_trace {
        num_tiles * TILE_CKPT_VEC4_STRIDE
    } else {
        0
    };
    let mut core_inputs = if record_trace {
        vec![[0.0_f32; 4]; q_count * n_core * 2]
    } else {
        Vec::new()
    };
    let mut tile_checkpoints = vec![[0.0_f32; 4]; q_count * ckpt_per_quad];
    let mut feature_outputs = vec![[0.0_f32; 4]; q_count * n_core * FEATURE_VEC4_STRIDE];
    let mut front_inputs = if record_trace {
        vec![[0.0_f32; 4]; num_front * n_core * 2]
    } else {
        Vec::new()
    };
    let mut front_checkpoints = vec![[0.0_f32; 4]; num_front * ckpt_per_quad];
    let mut front_outputs = if record_trace {
        vec![[0.0_f32; 4]; num_front * n_core * FEATURE_VEC4_STRIDE]
    } else {
        Vec::new()
    };

    let mut kautz_l = KautzChannelStepper::new_at_sample_rate(
        &model.kautz[..active_k],
        false,
        if record_trace { n_eff } else { 0 },
        sr,
    );
    let mut kautz_r = KautzChannelStepper::new_at_sample_rate(
        &model.kautz[..active_k],
        true,
        if record_trace { n_eff } else { 0 },
        sr,
    );

    let mut full_l = vec![0.0_f64; n_eff];
    let mut full_r = vec![0.0_f64; n_eff];
    let mut op_t_wet_l = vec![0.0_f64; if record_trace { n_eff } else { 0 }];
    let mut op_t_wet_r = vec![0.0_f64; if record_trace { n_eff } else { 0 }];
    let mut s0_l = Vec::with_capacity(if record_trace { n_eff } else { 0 });
    let mut s0_r = Vec::with_capacity(if record_trace { n_eff } else { 0 });
    let mut ux_l = Vec::with_capacity(n_eff);
    let mut ux_r = Vec::with_capacity(n_eff);
    let cap_core = if record_trace && os2x { n_core } else { 0 };
    let mut core_ux_l = Vec::with_capacity(cap_core);
    let mut core_ux_r = Vec::with_capacity(cap_core);
    let mut pre_conv_l = vec![0.0_f64; n_eff];
    let mut pre_conv_r = vec![0.0_f64; n_eff];
    let mut onset_pre_l = vec![0.0_f64; n_eff];
    let mut onset_pre_r = vec![0.0_f64; n_eff];
    let mut x_tank_l = vec![0.0_f64; n_eff];
    let mut x_tank_r = vec![0.0_f64; n_eff];

    let cap_t = if record_trace { n_eff } else { 0 };
    let cap_ro = if record_trace { n_core } else { 0 };
    let mut op_n_held_l = Vec::with_capacity(cap_t);
    let mut op_n_held_r = Vec::with_capacity(cap_t);
    let mut op_n_gclk_l = Vec::with_capacity(cap_t);
    let mut op_n_dg_l = Vec::with_capacity(cap_t);
    let mut op_n_gclk_r = Vec::with_capacity(cap_t);
    let mut op_n_dg_r = Vec::with_capacity(cap_t);
    let mut ro_lp_l = Vec::with_capacity(cap_ro);
    let mut ro_lp_r = Vec::with_capacity(cap_ro);
    let mut v_reads_hist = Vec::with_capacity(cap_t);
    let mut opt_y_wet_hist = Vec::with_capacity(cap_t);
    let mut opt_mean_hist = Vec::with_capacity(cap_t);

    let (mut op_n_prev_l, mut op_n_prev_r) = (0.0_f64, 0.0_f64);
    let (mut ro_prev_l, mut ro_prev_r) = (0.0_f64, 0.0_f64);
    let mut os_up = Os2xUpsampler::new();
    let mut os_dec = Os2xDecimator::new();

    let (pc_l, pc_r) = (model.pre_conv_u_gain[0], model.pre_conv_u_gain[1]);
    let (pc_hp_l, pc_hp_r) = (model.pre_conv_hp_gain[0], model.pre_conv_hp_gain[1]);
    let (dir_l, dir_r) = (model.direct_s2_u_gain[0], model.direct_s2_u_gain[1]);
    let (dir_hp_l, dir_hp_r) = (model.direct_s2_hp_gain[0], model.direct_s2_hp_gain[1]);

    for t in 0..n_eff {
        let mut tops: [Option<OpTTopRead>; 4] = [None; 4];
        let mut cb_v_reads = [[0.0_f64; 4]; 4];
        for q_opt in 0..active_opt_quads {
            if let Some(ref st) = opt_fwd[q_opt] {
                let top = st.step_top_of_frame_read();
                cb_v_reads[q_opt] = top.cb_v_read;
                tops[q_opt] = Some(top);
            }
        }
        let (t_cb_l, t_cb_r) = step_opt_crossbar_taps_and_adjoint(
            &cb_v_reads,
            &opt_to_lr_san,
            op_t_gain,
            active_opt_quads,
        );
        let s0l_t = u_sense_l[t] + t_cb_l;
        let s0r_t = u_sense_r[t] + t_cb_r;

        let (uxl_t, h_l, gclk_l, dg_l) =
            op_n_resolved.step_forward_frame(t, s0l_t, &mut op_n_prev_l);
        let (uxr_t, h_r, gclk_r, dg_r) =
            op_n_resolved.step_forward_frame(t, s0r_t, &mut op_n_prev_r);
        ux_l.push(uxl_t);
        ux_r.push(uxr_t);
        if record_trace {
            s0_l.push(s0l_t);
            s0_r.push(s0r_t);
            op_n_held_l.push(h_l);
            op_n_held_r.push(h_r);
            op_n_gclk_l.push(gclk_l);
            op_n_dg_l.push(dg_l);
            op_n_gclk_r.push(gclk_r);
            op_n_dg_r.push(dg_r);
            v_reads_hist.push(cb_v_reads);
        }

        let mut step_core_subframe = |sub_t: usize, cuxl: f64, cuxr: f64| -> [f64; 4] {
            if record_trace && os2x {
                core_ux_l.push(cuxl);
                core_ux_r.push(cuxr);
            }
            let (hpl_t, lpl_t) = ro_resolved.step_forward_frame(cuxl, &mut ro_prev_l);
            let (hpr_t, lpr_t) = ro_resolved.step_forward_frame(cuxr, &mut ro_prev_r);
            if record_trace {
                ro_lp_l.push(lpl_t);
                ro_lp_r.push(lpr_t);
                if sub_t.is_multiple_of(TILE_FRAMES) {
                    let tile = sub_t / TILE_FRAMES;
                    for q in 0..q_count {
                        write_checkpoint(
                            &mut tile_checkpoints,
                            q,
                            num_tiles,
                            tile,
                            &quad_states[q],
                        );
                    }
                    for fi in 0..num_front {
                        write_checkpoint(
                            &mut front_checkpoints,
                            fi,
                            num_tiles,
                            tile,
                            &front_states[fi],
                        );
                    }
                }
            }

            let ul_s = sanitize_unit_f64(cuxl, -1.0e6, 1.0e6, 0.0);
            let ur_s = sanitize_unit_f64(cuxr, -1.0e6, 1.0e6, 0.0);
            let mid = 0.5 * (ul_s + ur_s);
            let side = 0.5 * (ul_s - ur_s);

            let mut cb_sub_l = [[0.0_f64; 4]; 10];
            let mut cb_sub_r = [[0.0_f64; 4]; 10];
            cb_stream.step_subframe(
                model,
                cuxl,
                cuxr,
                &mut cb_sub_l[..q_count],
                &mut cb_sub_r[..q_count],
                record_trace,
            );
            if record_trace && cb_stream.active {
                let f_off = sub_t * q_count;
                cb_by_frame_l[f_off..f_off + q_count].copy_from_slice(&cb_sub_l[..q_count]);
                cb_by_frame_r[f_off..f_off + q_count].copy_from_slice(&cb_sub_r[..q_count]);
            }

            let mut sub_bus_l = pc_l * cuxl + pc_hp_l * hpl_t;
            let mut sub_bus_r = pc_r * cuxr + pc_hp_r * hpr_t;
            let mut sub_tank_l = dir_l * cuxl + dir_hp_l * hpl_t;
            let mut sub_tank_r = dir_r * cuxr + dir_hp_r * hpr_t;

            for &q in &SONA_V4_ULTRA_QUAD_TRAVERSAL_ORDER {
                if q >= q_count {
                    continue;
                }
                let mut acc_l = [0.0_f64; 4];
                let mut acc_r = [0.0_f64; 4];
                for d in 0..4 {
                    acc_l[d] = in_mids[q][d] * mid + in_sides[q][d] * side + cb_sub_l[q][d];
                    acc_r[d] = in_mids[q][d] * mid - in_sides[q][d] * side + cb_sub_r[q][d];
                }
                for inc in &incoming_per_q[q] {
                    let fbase = (inc.src_q * n_core + sub_t) * FEATURE_VEC4_STRIDE;
                    let vl = feature_outputs[fbase];
                    let vr = feature_outputs[fbase + 1];
                    let ol = feature_outputs[fbase + 2];
                    let or_ = feature_outputs[fbase + 3];
                    let el = feature_outputs[fbase + 4];
                    let er = feature_outputs[fbase + 5];
                    for s in 0..4 {
                        let (ol_s, or_s) = (f64::from(ol[s]), f64::from(or_[s]));
                        let (el_s, er_s) = (f64::from(el[s]), f64::from(er[s]));
                        let (vl_s, vr_s) = (f64::from(vl[s]), f64::from(vr[s]));
                        for d in 0..4 {
                            acc_l[d] +=
                                inc.wo[s][d] * ol_s + inc.we[s][d] * el_s + inc.wl[s][d] * vl_s;
                            acc_r[d] +=
                                inc.wo[s][d] * or_s + inc.we[s][d] * er_s + inc.wl[s][d] * vr_s;
                        }
                    }
                }
                let mut in_l_f32 = acc_l.map(|v| v as f32);
                let mut in_r_f32 = acc_r.map(|v| v as f32);
                if let Some(fi) = SONA_V4_FRONT_SVF_SLOTS[..num_front]
                    .iter()
                    .position(|&sq| sq == q)
                {
                    if record_trace {
                        let fi_idx = (fi * n_core + sub_t) * 2;
                        front_inputs[fi_idx] = in_l_f32;
                        front_inputs[fi_idx + 1] = in_r_f32;
                    }
                    let u_pre = InterleavedStereo8::from_lr(
                        GpuVec4::from_array(in_l_f32.map(flush_zero)),
                        GpuVec4::from_array(in_r_f32.map(flush_zero)),
                    );
                    let f_out = step_core_quad_v4_stereo8(
                        u_pre,
                        &mut front_states[fi].block,
                        &front_kparams[fi],
                    );
                    let (f_vl, f_vr) = f_out.lru_state.into_lr();
                    let (f_ol, f_or) = f_out.o_tilde.into_lr();
                    let (f_el, f_er) = f_out.e_tilde.into_lr();
                    let (fol_a, for_a) = (canon_vec4(f_ol), canon_vec4(f_or));
                    if record_trace {
                        let ffbase = (fi * n_core + sub_t) * FEATURE_VEC4_STRIDE;
                        feature_outputs_write(
                            &mut front_outputs[ffbase..ffbase + FEATURE_VEC4_STRIDE],
                            [
                                canon_vec4(f_vl),
                                canon_vec4(f_vr),
                                fol_a,
                                for_a,
                                canon_vec4(f_el),
                                canon_vec4(f_er),
                            ],
                        );
                    }
                    in_l_f32 = fol_a;
                    in_r_f32 = for_a;
                }
                if record_trace {
                    let in_idx = (q * n_core + sub_t) * 2;
                    core_inputs[in_idx] = in_l_f32;
                    core_inputs[in_idx + 1] = in_r_f32;
                }
                let u_vec = InterleavedStereo8::from_lr(
                    GpuVec4::from_array(in_l_f32.map(flush_zero)),
                    GpuVec4::from_array(in_r_f32.map(flush_zero)),
                );
                let is_phs = SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL[q].0 == 0;
                let out = if is_phs {
                    step_core_quad_v4_phs_stereo8(u_vec, &mut quad_states[q], &kparams[q])
                } else {
                    step_core_quad_v4_stereo8(u_vec, &mut quad_states[q].block, &kparams[q])
                };
                let (vl, vr) = out.lru_state.into_lr();
                let (ol, or_) = out.o_tilde.into_lr();
                let (el, er) = out.e_tilde.into_lr();
                let (vl_a, vr_a) = (canon_vec4(vl), canon_vec4(vr));
                let (ol_a, or_a) = (canon_vec4(ol), canon_vec4(or_));
                let (el_a, er_a) = (canon_vec4(el), canon_vec4(er));
                let fbase = (q * n_core + sub_t) * FEATURE_VEC4_STRIDE;
                feature_outputs[fbase] = vl_a;
                feature_outputs[fbase + 1] = vr_a;
                feature_outputs[fbase + 2] = ol_a;
                feature_outputs[fbase + 3] = or_a;
                feature_outputs[fbase + 4] = el_a;
                feature_outputs[fbase + 5] = er_a;
                for k in 0..4 {
                    let r = &model.w_ro[q * 4 + k];
                    sub_bus_l += r[0] * f64::from(ol_a[k])
                        + r[2] * f64::from(el_a[k])
                        + r[4] * f64::from(vl_a[k]);
                    sub_bus_r += r[1] * f64::from(or_a[k])
                        + r[3] * f64::from(er_a[k])
                        + r[5] * f64::from(vr_a[k]);
                    sub_tank_l += r[6] * f64::from(ol_a[k])
                        + r[8] * f64::from(el_a[k])
                        + r[10] * f64::from(vl_a[k]);
                    sub_tank_r += r[7] * f64::from(or_a[k])
                        + r[9] * f64::from(er_a[k])
                        + r[11] * f64::from(vr_a[k]);
                }
            }
            [sub_bus_l, sub_bus_r, sub_tank_l, sub_tank_r]
        };

        let [bus_l, bus_r, mut tank_l, mut tank_r] = if os2x {
            let (u0, u1) = os_up.step(uxl_t, uxr_t);
            let y0 = step_core_subframe(2 * t, u0[0], u0[1]);
            let y1 = step_core_subframe(2 * t + 1, u1[0], u1[1]);
            os_dec.step(y0, y1)
        } else {
            step_core_subframe(t, uxl_t, uxr_t)
        };

        pre_conv_l[t] = bus_l;
        pre_conv_r[t] = bus_r;
        for k in 0..eff_fir_len.min(t + 1) {
            tank_l += eff_fir_l[k] * pre_conv_l[t - k];
            tank_r += eff_fir_r[k] * pre_conv_r[t - k];
        }
        let on_l = bus_l;
        let on_r = bus_r;
        onset_pre_l[t] = on_l;
        onset_pre_r[t] = on_r;
        tank_l += kautz_l.step_forward_frame(on_l, record_trace);
        tank_r += kautz_r.step_forward_frame(on_r, record_trace);

        x_tank_l[t] = tank_l;
        x_tank_r[t] = tank_r;
        let ([wet_l, wet_r], y_wet_t, mean_t) =
            step_op_t_bank_frame_fwd(&mut opt_fwd, &tops, active_opt_quads, tank_l, tank_r);
        if record_trace {
            op_t_wet_l[t] = wet_l;
            op_t_wet_r[t] = wet_r;
            opt_y_wet_hist.push(y_wet_t);
            opt_mean_hist.push(mean_t);
        }
        full_l[t] = dry_mix * tank_l + wet_scale * wet_l;
        full_r[t] = dry_mix * tank_r + wet_scale * wet_r;
    }
    let cb_trace = cb_stream.finish_trace(&cb_by_frame_l, &cb_by_frame_r);
    let pred_l = full_l[os_lat..os_lat + n].to_vec();
    let pred_r = full_r[os_lat..os_lat + n].to_vec();

    CausalLoopBuffers {
        q_count,
        num_front,
        os2x,
        os_lat,
        active_opt_quads,
        active_k,
        eff_fir_l,
        eff_fir_r,
        op_t_gain,
        op_t_gain_open,
        dry_mix,
        dry_mix_open,
        wet_scale,
        wet_scale_open,
        rho_core,
        pred_l,
        pred_r,
        op_t_wet_l,
        op_t_wet_r,
        s0_l,
        s0_r,
        ux_l,
        ux_r,
        core_ux_l,
        core_ux_r,
        onset_pre_l,
        onset_pre_r,
        x_tank_l,
        x_tank_r,
        cb_trace,
        core_inputs,
        tile_checkpoints,
        feature_outputs,
        front_inputs,
        front_checkpoints,
        front_outputs,
        op_n_resolved,
        op_n_held_l,
        op_n_held_r,
        op_n_gclk_l,
        op_n_dg_l,
        op_n_gclk_r,
        op_n_dg_r,
        ro_resolved,
        ro_lp_l,
        ro_lp_r,
        kautz_l,
        kautz_r,
        opt_active,
        opt_fwd,
        opt_y_wet_hist,
        opt_mean_hist,
        v_reads_hist,
    }
}

#[inline]
fn feature_outputs_write(dst: &mut [[f32; 4]], vals: [[f32; 4]; FEATURE_VEC4_STRIDE]) {
    dst.copy_from_slice(&vals);
}
