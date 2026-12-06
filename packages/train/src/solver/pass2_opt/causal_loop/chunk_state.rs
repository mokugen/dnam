//! `16,384`-frame (`1x`) streaming chunk forward/adjoint BPTT for frame-interleaved
//! [`super::CausalLoopBuffers`] when `Op-T` Top-of-Frame crossbar feedback is active
//! (`SPEC.md` §3.2).

mod replay;

use dnam_kernels::{
    CORE_OS_LIVE_LATENCY_1X, CoreQuadV4Block0StateStereo8, GpuVec4, InterleavedStereo8,
};

use crate::solver::model::cascade::front_svf_count_for_quads;
use crate::solver::model::{NUM_FIR_TAPS_ULTRA, SonaModelF64};
use crate::solver::pass2_opt::adjoints::RoPoleResolved;
use crate::solver::pass2_opt::crossbar::{
    CrossbarForwardStream, CrossbarReverseStream, is_crossbar_feed_active,
};
use crate::solver::pass2_opt::eval::core_adj::{
    Pass2FullGrads, active_opt_quads_for_core_quads, active_tiles_for_quads,
};
use crate::solver::pass2_opt::eval::macro_stream::kautz_chunk::{
    ChunkedKautzChannel, ChunkedKautzReverse,
};
use crate::solver::pass2_opt::op_t_quad::adjoint::OpTQuadReverseState;
use crate::solver::pass2_opt::op_t_quad::forward::OpTQuadStepState;
use crate::solver::pass2_opt::op_t_quad::is_op_t_quad_active;
use crate::solver::pass2_opt::sensory::eval_sensory_quad_and_adjoint;
use replay::run_causal_loop_chunk_core;

use super::adjoint::{
    CausalLoopChunkReverseSlice, CausalLoopReverseCarry, KautzRevDriver,
    finalize_causal_loop_grads, run_causal_loop_reverse_chunk_tiles,
};
use super::forward::{OpTQuadChunkScalar, build_core_and_front_kp_lists};
use super::os2x::{Os2xDecimator, Os2xUpsampler};

/// Exact `O(1)` causal entry boundary saved before each streaming `CausalLoop` chunk.
#[derive(Clone)]
pub(crate) struct CausalLoopChunkBoundary {
    pub(super) frame_start: usize,
    pub(super) op_n_prev: [f64; 2],
    pub(super) ro_prev: [f64; 2],
    pub(super) os_up: Os2xUpsampler,
    pub(super) os_dec: Os2xDecimator,
    pub(super) cb_stream: CrossbarForwardStream,
    pub(super) quad_states: [CoreQuadV4Block0StateStereo8<InterleavedStereo8<GpuVec4>>; 10],
    pub(super) front_states: [CoreQuadV4Block0StateStereo8<InterleavedStereo8<GpuVec4>>; 3],
    pub(super) fir_hist_l: Vec<f64>,
    pub(super) fir_hist_r: Vec<f64>,
    pub(super) kautz_sr_l: Vec<f64>,
    pub(super) kautz_si_l: Vec<f64>,
    pub(super) kautz_sr_r: Vec<f64>,
    pub(super) kautz_si_r: Vec<f64>,
    pub(super) opt_scalars: [Option<OpTQuadChunkScalar>; 4],
}

/// Streaming forward summary + `O(1)` chunk boundaries + `Op-T` delay histories.
pub(crate) struct CausalLoopStreamingForward {
    pub pred_l: Vec<f64>,
    pub pred_r: Vec<f64>,
    pub(super) q_count: usize,
    pub(super) os2x: bool,
    pub(super) os_lat: usize,
    pub(super) active_opt_quads: usize,
    pub(super) active_k: usize,
    pub(super) chunk_frames: usize,
    pub(super) sr_hz: f64,
    pub(super) opt_active: [bool; 4],
    pub(super) boundaries: Vec<CausalLoopChunkBoundary>,
    pub(super) u_sense_l: Vec<f64>,
    pub(super) u_sense_r: Vec<f64>,
    pub(super) opt_w_rings: [Vec<[f64; 4]>; 4],
    pub(super) opt_ap_bufs: [Vec<[f64; 4]>; 4],
}

/// Evaluates `CausalLoop` forward pass chunk-by-chunk (`<= chunk_frames` `1x` frames per chunk)
/// persisting only `O(1)` [`CausalLoopChunkBoundary`] snapshots across chunk seams.
pub(crate) fn eval_causal_loop_forward_streaming(
    model: &SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
    active_quads: usize,
    chunk_frames: usize,
) -> CausalLoopStreamingForward {
    let n = in_l.len().min(in_r.len());
    let q_count = active_quads.clamp(1, 10);
    let active_opt_quads = active_opt_quads_for_core_quads(q_count);
    let active_k = model.active_kautz_pairs.min(model.kautz.len());
    let sr = if model.sample_rate_hz.is_finite() && model.sample_rate_hz > 0.0 {
        model.sample_rate_hz
    } else {
        48_000.0
    };
    let os2x = sr <= 192_000.0;
    let os_lat = if os2x { CORE_OS_LIVE_LATENCY_1X } else { 0 };
    let n_eff = n + os_lat;
    let sr_core = if os2x { 2.0 * sr } else { sr };

    let mut in_pad_l = Vec::with_capacity(n_eff);
    in_pad_l.extend_from_slice(&in_l[..n]);
    in_pad_l.resize(n_eff, 0.0);
    let mut in_pad_r = Vec::with_capacity(n_eff);
    in_pad_r.extend_from_slice(&in_r[..n]);
    in_pad_r.resize(n_eff, 0.0);
    let (u_sense_l, u_sense_r, _) =
        eval_sensory_quad_and_adjoint(model, &in_pad_l, &in_pad_r, None, None);

    let cb_init = CrossbarForwardStream::new(model, q_count, q_count > 4, sr_core, 0, false);
    let opt_active: [bool; 4] = core::array::from_fn(|q| {
        q < active_opt_quads && is_op_t_quad_active(&model.transport_quads[q])
    });
    let opt_scalars: [Option<OpTQuadChunkScalar>; 4] = core::array::from_fn(|q| {
        opt_active[q].then_some(OpTQuadChunkScalar {
            damp_state: [0.0; 4],
            dc_x_prev: [0.0; 4],
            dc_y_prev: [0.0; 4],
            eta_lpf_state: [0.0; 4],
            wet_raw_prev: [0.0; 2],
            wet_out_prev: [0.0; 2],
            last_wet_sums: [0.0; 2],
            t_idx: 0,
        })
    });
    let active_fir = model.active_fir_taps.min(NUM_FIR_TAPS_ULTRA);
    let (eff_fir_l, eff_fir_r) =
        super::super::eval::resolve_host_fir_kernels(model, active_fir, q_count, sr);
    let eff_fir_len = eff_fir_l.len().min(eff_fir_r.len());
    let mut cur_b = CausalLoopChunkBoundary {
        frame_start: 0,
        op_n_prev: [0.0; 2],
        ro_prev: [0.0; 2],
        os_up: Os2xUpsampler::new(),
        os_dec: Os2xDecimator::new(),
        cb_stream: cb_init,
        quad_states: [CoreQuadV4Block0StateStereo8::zero(); 10],
        front_states: [CoreQuadV4Block0StateStereo8::zero(); 3],
        fir_hist_l: vec![0.0; eff_fir_len],
        fir_hist_r: vec![0.0; eff_fir_len],
        kautz_sr_l: vec![0.0; active_k],
        kautz_si_l: vec![0.0; active_k],
        kautz_sr_r: vec![0.0; active_k],
        kautz_si_r: vec![0.0; active_k],
        opt_scalars,
    };
    let cf = chunk_frames.max(1);
    let num_chunks = n_eff.div_ceil(cf);
    let mut boundaries = Vec::with_capacity(num_chunks);
    let mut opt_w_rings: [Vec<[f64; 4]>; 4] = core::array::from_fn(|_| Vec::new());
    let mut opt_ap_bufs: [Vec<[f64; 4]>; 4] = core::array::from_fn(|_| Vec::new());
    let mut full_l = Vec::with_capacity(n_eff);
    let mut full_r = Vec::with_capacity(n_eff);

    for c in 0..num_chunks {
        let s = c * cf;
        let len = (n_eff - s).min(cf);
        boundaries.push(cur_b.clone());
        let (fl, fr, _) = run_causal_loop_chunk_core(
            model,
            &u_sense_l,
            &u_sense_r,
            q_count,
            s,
            len,
            n_eff,
            &mut cur_b,
            &mut opt_w_rings,
            &mut opt_ap_bufs,
            false,
        );
        full_l.extend_from_slice(&fl);
        full_r.extend_from_slice(&fr);
    }

    CausalLoopStreamingForward {
        pred_l: full_l[os_lat..os_lat + n].to_vec(),
        pred_r: full_r[os_lat..os_lat + n].to_vec(),
        q_count,
        os2x,
        os_lat,
        active_opt_quads,
        active_k,
        chunk_frames: cf,
        sr_hz: sr,
        opt_active,
        boundaries,
        u_sense_l,
        u_sense_r,
        opt_w_rings,
        opt_ap_bufs,
    }
}

/// Executes reverse chunked `CausalLoop` BPTT backwards across `0..num_chunks`,
/// returning exact [`Pass2FullGrads`] matching [`super::assemble_causal_loop_adjoint`].
pub(crate) fn assemble_causal_loop_adjoint_streaming(
    model: &SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
    fwd: &CausalLoopStreamingForward,
    gl: &[f64],
    gr: &[f64],
) -> Pass2FullGrads {
    let n = fwd.pred_l.len().min(gl.len()).min(gr.len());
    let n_eff = fwd.u_sense_l.len();
    let q_count = fwd.q_count;
    let active_tiles = active_tiles_for_quads(q_count);
    let mut grads = Pass2FullGrads::with_dims(q_count, fwd.active_k);
    if n == 0 || n_eff == 0 {
        return grads;
    }

    let mut gl_pad = vec![0.0_f64; fwd.os_lat];
    gl_pad.extend_from_slice(&gl[..n]);
    gl_pad.resize(n_eff, 0.0);
    let mut gr_pad = vec![0.0_f64; fwd.os_lat];
    gr_pad.extend_from_slice(&gr[..n]);
    gr_pad.resize(n_eff, 0.0);

    let rho_1x = 48_000.0 / fwd.sr_hz.max(8_000.0);
    let rho_core = if fwd.os2x { 0.5 * rho_1x } else { rho_1x };
    let sr_core = if fwd.os2x { 2.0 * fwd.sr_hz } else { fwd.sr_hz };
    let num_front = front_svf_count_for_quads(q_count).min(3);
    let (kp_list, front_kp_list) =
        build_core_and_front_kp_lists(model, q_count, num_front, rho_core);

    let kautz_ref_l = ChunkedKautzChannel::new(&model.kautz[..fwd.active_k], false, fwd.sr_hz);
    let kautz_ref_r = ChunkedKautzChannel::new(&model.kautz[..fwd.active_k], true, fwd.sr_hz);
    let mut kautz_rev_l = ChunkedKautzReverse::new(fwd.active_k);
    let mut kautz_rev_r = ChunkedKautzReverse::new(fwd.active_k);
    let mut opt_rev: [Option<OpTQuadReverseState>; 4] = core::array::from_fn(|q| {
        (q < fwd.active_opt_quads && fwd.opt_active[q]).then(|| OpTQuadReverseState::new(n_eff))
    });
    let cb_active = is_crossbar_feed_active(model, q_count);
    let active_fir = model.active_fir_taps.min(NUM_FIR_TAPS_ULTRA);
    let (eff_fir_l, eff_fir_r) =
        super::super::eval::resolve_host_fir_kernels(model, active_fir, q_count, fwd.sr_hz);
    let eff_fir_len = eff_fir_l.len().min(eff_fir_r.len());
    let cb_rev =
        CrossbarReverseStream::new_streaming(model, q_count, q_count > 4, sr_core, cb_active);
    let mut rev_carry = CausalLoopReverseCarry::new(cb_rev, eff_fir_len);

    let mut d_s0_l = vec![0.0_f64; n_eff];
    let mut d_s0_r = vec![0.0_f64; n_eff];
    let mut last_opt_fwd: [Option<OpTQuadStepState>; 4] = [None, None, None, None];
    let mut opt_w_tmp = fwd.opt_w_rings.clone();
    let mut opt_ap_tmp = fwd.opt_ap_bufs.clone();

    let num_chunks = fwd.boundaries.len();
    for c in (0..num_chunks).rev() {
        let boundary = &fwd.boundaries[c];
        let s_c = boundary.frame_start;
        let len = (n_eff - s_c).min(fwd.chunk_frames);
        let cl_core = if fwd.os2x { 2 * len } else { len };
        let s_c_core = if fwd.os2x { 2 * s_c } else { s_c };

        let mut b_replay = boundary.clone();
        let (_, _, replay_opt) = run_causal_loop_chunk_core(
            model,
            &fwd.u_sense_l,
            &fwd.u_sense_r,
            q_count,
            s_c,
            len,
            n_eff,
            &mut b_replay,
            &mut opt_w_tmp,
            &mut opt_ap_tmp,
            true,
        );
        let replay = replay_opt.expect("replay trace");
        let buf = &replay.buf;
        let cux_l: &[f64] = if fwd.os2x { &buf.core_ux_l } else { &buf.ux_l };
        let cux_r: &[f64] = if fwd.os2x { &buf.core_ux_r } else { &buf.ux_r };
        let mut gx_tank_l = vec![0.0_f64; len];
        let mut gx_tank_r = vec![0.0_f64; len];
        let mut kautz_drv = KautzRevDriver::Chunked {
            rev_l: &mut kautz_rev_l,
            rev_r: &mut kautz_rev_r,
            ch_l: &kautz_ref_l,
            ch_r: &kautz_ref_r,
            sr_l: &replay.kautz_sr_hist_l,
            si_l: &replay.kautz_si_hist_l,
            sr_r: &replay.kautz_sr_hist_r,
            si_r: &replay.kautz_si_hist_r,
            entry_sr_l: &boundary.kautz_sr_l,
            entry_si_l: &boundary.kautz_si_l,
            entry_sr_r: &boundary.kautz_sr_r,
            entry_si_r: &boundary.kautz_si_r,
        };
        run_causal_loop_reverse_chunk_tiles(
            model,
            buf,
            &CausalLoopChunkReverseSlice {
                cux_l,
                cux_r,
                q_count,
                num_front,
                active_tiles,
                os2x: fwd.os2x,
                s_c,
                s_c_core,
                len,
                cl_core,
                op_n_entry: boundary.op_n_prev,
                ro_entry_lp: boundary.ro_prev,
            },
            &gl_pad,
            &gr_pad,
            &kp_list,
            &front_kp_list,
            &mut opt_rev,
            &mut kautz_drv,
            &mut rev_carry,
            &mut gx_tank_l,
            &mut gx_tank_r,
            &mut d_s0_l,
            &mut d_s0_r,
            &mut grads,
        );

        let fir_h_len = rev_carry.fir_future_gx_l.len();
        let take_f = len.min(fir_h_len);
        let mut next_fl = vec![0.0_f64; fir_h_len];
        let mut next_fr = vec![0.0_f64; fir_h_len];
        next_fl[..take_f].copy_from_slice(&gx_tank_l[..take_f]);
        next_fr[..take_f].copy_from_slice(&gx_tank_r[..take_f]);
        next_fl[take_f..fir_h_len]
            .copy_from_slice(&rev_carry.fir_future_gx_l[..(fir_h_len - take_f)]);
        next_fr[take_f..fir_h_len]
            .copy_from_slice(&rev_carry.fir_future_gx_r[..(fir_h_len - take_f)]);
        rev_carry.fir_future_gx_l = next_fl;
        rev_carry.fir_future_gx_r = next_fr;

        if c + 1 == num_chunks {
            last_opt_fwd = replay.buf.opt_fwd;
        }
    }

    let kgl = kautz_rev_l.finalize(&kautz_ref_l);
    let kgr = kautz_rev_r.finalize(&kautz_ref_r);
    finalize_causal_loop_grads(
        model,
        in_l,
        in_r,
        n,
        n_eff,
        q_count,
        num_front,
        fwd.active_k,
        fwd.active_opt_quads,
        rho_core,
        RoPoleResolved::new(model.ro_pole_48k, rho_core).dp_dro,
        &last_opt_fwd,
        &mut opt_rev,
        rev_carry,
        &kgl,
        &kgr,
        &d_s0_l,
        &d_s0_r,
        &mut grads,
    );
    grads
}
