//! Open-loop (`!CausalLoop`) `16,384`-frame (`1x`) streaming forward and reverse BPTT
//! orchestrated via [`super::core_chunk`], [`super::kautz_chunk`], `CrossbarForwardStream`,
//! `CrossbarReverseStream`, `HbFir15` chunk states, `OpNPreResolved`, `RoPoleResolved`, and `Op-T`.

mod backward;

use dnam_kernels::CORE_OS_LIVE_LATENCY_1X;

use crate::error::TrainError;
use crate::gpu::abi::{FEATURE_VEC4_STRIDE, TILE_CKPT_VEC4_STRIDE};
use crate::runner::TrainRunner;
use crate::solver::model::cascade::{
    CausalCascadeOutput, Hb15DownsampleAdjointHalo, Hb15LaneDownsampleState,
    Hb15StereoUpsampleState, Hb15UpsampleAdjointHalo, front_svf_count_for_quads, sanitize_unit_f64,
};
use crate::solver::model::{NUM_FIR_TAPS_ULTRA, SonaModelF64};
use crate::solver::pass2_opt::adjoints::RoPoleResolved;
use crate::solver::pass2_opt::crossbar::{
    CrossbarForwardStream, CrossbarForwardTrace, CrossbarReverseStream,
};
use crate::solver::pass2_opt::eval::core_adj::{
    active_opt_quads_for_core_quads, active_tiles_for_quads,
};
use crate::solver::pass2_opt::eval::resolve_host_fir_kernels;
use crate::solver::pass2_opt::op_n_pre::OpNPreResolved;
use crate::solver::pass2_opt::op_t_quad::{
    OpTBankEvalSpec, eval_op_t_bank_stereo_with_cb_lfo_and_adjoint,
};
use crate::solver::pass2_opt::sensory::eval_sensory_quad_and_adjoint;
pub(in crate::solver::pass2_opt) use backward::eval_open_loop_backward_streaming;

use super::core_chunk::{CoreChunkForwardOut, run_core_and_front_chunk_forward};
use super::kautz_chunk::eval_kautz_bank_chunked_and_adjoint;

#[derive(Clone)]
pub(super) struct MacroChunkBoundaryState {
    pub(super) frame_1x_start: usize,
    pub(super) op_n_held_prev: [f64; 2],
    pub(super) os_up: Hb15StereoUpsampleState,
    pub(super) cb_stream: CrossbarForwardStream,
    pub(super) ro_lp_prev: [f64; 2],
    pub(super) front_ckpt: Vec<[f32; 4]>,
    pub(super) wave_ckpt: Vec<[f32; 4]>,
    pub(super) os_dec_pre_l: Hb15LaneDownsampleState,
    pub(super) os_dec_pre_r: Hb15LaneDownsampleState,
    pub(super) os_dec_dir_l: Hb15LaneDownsampleState,
    pub(super) os_dec_dir_r: Hb15LaneDownsampleState,
    pub(super) fir_hist_l: Vec<f64>,
    pub(super) fir_hist_r: Vec<f64>,
}

pub(super) struct MacroChunkReverseCarry {
    pub(super) op_n_adj_next: [f64; 2],
    pub(super) os_up_halo_l: Hb15UpsampleAdjointHalo,
    pub(super) os_up_halo_r: Hb15UpsampleAdjointHalo,
    pub(super) cb_rev: CrossbarReverseStream,
    pub(super) ro_adj_next: [f64; 2],
    pub(super) ro_d_p: f64,
    pub(super) front_exit_adj: Vec<[f32; 4]>,
    pub(super) wave_exit_adj: [Vec<[f32; 4]>; 4],
    pub(super) os_dec_halo_pre_l: Hb15DownsampleAdjointHalo,
    pub(super) os_dec_halo_pre_r: Hb15DownsampleAdjointHalo,
    pub(super) os_dec_halo_dir_l: Hb15DownsampleAdjointHalo,
    pub(super) os_dec_halo_dir_r: Hb15DownsampleAdjointHalo,
}

pub(in crate::solver::pass2_opt) struct OpenLoopMacroForward {
    pub pred_l: Vec<f64>,
    pub pred_r: Vec<f64>,
    pub(super) q_count: usize,
    pub(super) os2x: bool,
    pub(super) os_lat: usize,
    pub(super) n_eff: usize,
    pub(super) chunk_frames: usize,
    pub(super) sr_base: f64,
    pub(super) rho_core: f64,
    pub(super) u_sense_l: Vec<f64>,
    pub(super) u_sense_r: Vec<f64>,
    pub(super) onset_pre_l: Vec<f64>,
    pub(super) onset_pre_r: Vec<f64>,
    pub(super) x_tank_l: Vec<f64>,
    pub(super) x_tank_r: Vec<f64>,
    pub(super) op_t_wet_l: Vec<f64>,
    pub(super) op_t_wet_r: Vec<f64>,
    pub(super) eff_fir_l: Vec<f64>,
    pub(super) eff_fir_r: Vec<f64>,
    pub(super) boundaries: Vec<MacroChunkBoundaryState>,
}

pub(super) struct OpenChunkReplay {
    pub(super) c_ux_l: Vec<f64>,
    pub(super) c_ux_r: Vec<f64>,
    pub(super) core_ro_hp_l: Vec<f64>,
    pub(super) core_ro_hp_r: Vec<f64>,
    pub(super) ro_lp_l: Vec<f64>,
    pub(super) ro_lp_r: Vec<f64>,
    pub(super) cb_trace: CrossbarForwardTrace,
    pub(super) cascade: CausalCascadeOutput,
    pub(super) s0_l: Vec<f64>,
    pub(super) s0_r: Vec<f64>,
    pub(super) op_n_held_l: Vec<f64>,
    pub(super) op_n_held_r: Vec<f64>,
    pub(super) op_n_gclk_l: Vec<f64>,
    pub(super) op_n_dg_l: Vec<f64>,
    pub(super) op_n_gclk_r: Vec<f64>,
    pub(super) op_n_dg_r: Vec<f64>,
}

type OpenChunkOut = (
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Option<OpenChunkReplay>,
);

#[allow(clippy::too_many_arguments)]
pub(super) fn run_open_loop_chunk(
    runner: &TrainRunner,
    model: &SonaModelF64,
    q_count: usize,
    active_tiles_topo: usize,
    os2x: bool,
    sr_base: f64,
    rho_core: f64,
    u_sense_chunk_l: &[f64],
    u_sense_chunk_r: &[f64],
    boundary: &mut MacroChunkBoundaryState,
    has_prev: bool,
    has_next: bool,
    for_replay: bool,
) -> Result<OpenChunkOut, TrainError> {
    let chunk_len = u_sense_chunk_l.len().min(u_sense_chunk_r.len());
    let op_n_resolved = OpNPreResolved::new_with_kappa(
        model.op_n_pre_gamma_bc,
        model.op_n_pre_zoh_hold_depth,
        model.op_n_pre_kappa_h,
        model.op_n_pre_beta_q,
        model.sample_rate_hz,
    );
    let ro_resolved = RoPoleResolved::new(model.ro_pole_48k, rho_core);

    let mut ux_l = Vec::with_capacity(chunk_len);
    let mut ux_r = Vec::with_capacity(chunk_len);
    let cap_n = if for_replay { chunk_len } else { 0 };
    let mut op_n_held_l = Vec::with_capacity(cap_n);
    let mut op_n_held_r = Vec::with_capacity(cap_n);
    let mut op_n_gclk_l = Vec::with_capacity(cap_n);
    let mut op_n_dg_l = Vec::with_capacity(cap_n);
    let mut op_n_gclk_r = Vec::with_capacity(cap_n);
    let mut op_n_dg_r = Vec::with_capacity(cap_n);
    for lt in 0..chunk_len {
        let gt = boundary.frame_1x_start + lt;
        let (yl, hl, gl, dgl) = op_n_resolved.step_forward_frame(
            gt,
            u_sense_chunk_l[lt],
            &mut boundary.op_n_held_prev[0],
        );
        let (yr, hr, gr, dgr) = op_n_resolved.step_forward_frame(
            gt,
            u_sense_chunk_r[lt],
            &mut boundary.op_n_held_prev[1],
        );
        ux_l.push(yl);
        ux_r.push(yr);
        if for_replay {
            op_n_held_l.push(hl);
            op_n_held_r.push(hr);
            op_n_gclk_l.push(gl);
            op_n_dg_l.push(dgl);
            op_n_gclk_r.push(gr);
            op_n_dg_r.push(dgr);
        }
    }

    let (up_l, up_r) = if os2x {
        boundary.os_up.step_chunk(&ux_l, &ux_r)
    } else {
        (Vec::new(), Vec::new())
    };
    let (c_ux_l, c_ux_r): (&[f64], &[f64]) = if os2x { (&up_l, &up_r) } else { (&ux_l, &ux_r) };
    let len_core = c_ux_l.len();

    let cb_trace = boundary
        .cb_stream
        .eval_chunk_and_advance(model, c_ux_l, c_ux_r);
    let mut core_ro_hp_l = Vec::with_capacity(len_core);
    let mut core_ro_hp_r = Vec::with_capacity(len_core);
    let cap_ro = if for_replay { len_core } else { 0 };
    let mut ro_lp_l = Vec::with_capacity(cap_ro);
    let mut ro_lp_r = Vec::with_capacity(cap_ro);
    for t in 0..len_core {
        let (hl, lpl) = ro_resolved.step_forward_frame(c_ux_l[t], &mut boundary.ro_lp_prev[0]);
        let (hr, lpr) = ro_resolved.step_forward_frame(c_ux_r[t], &mut boundary.ro_lp_prev[1]);
        core_ro_hp_l.push(hl);
        core_ro_hp_r.push(hr);
        if for_replay {
            ro_lp_l.push(lpl);
            ro_lp_r.push(lpr);
        }
    }

    let cb_add = cb_trace
        .active
        .then_some((cb_trace.cb_add_l.as_slice(), cb_trace.cb_add_r.as_slice()));
    let CoreChunkForwardOut {
        cascade,
        next_front_ckpt,
        next_wave_ckpt,
    } = run_core_and_front_chunk_forward(
        runner,
        model,
        q_count,
        active_tiles_topo,
        rho_core,
        c_ux_l,
        c_ux_r,
        cb_add,
        has_prev.then_some(boundary.front_ckpt.as_slice()),
        has_prev.then_some(boundary.wave_ckpt.as_slice()),
        has_prev,
        has_next,
        for_replay,
    )?;
    if has_next {
        boundary.front_ckpt = next_front_ckpt;
        boundary.wave_ckpt = next_wave_ckpt;
    }

    if for_replay {
        let owned_cux_l = if os2x { up_l } else { ux_l };
        let owned_cux_r = if os2x { up_r } else { ux_r };
        return Ok((
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Some(OpenChunkReplay {
                c_ux_l: owned_cux_l,
                c_ux_r: owned_cux_r,
                core_ro_hp_l,
                core_ro_hp_r,
                ro_lp_l,
                ro_lp_r,
                cb_trace,
                cascade,
                s0_l: u_sense_chunk_l[..chunk_len].to_vec(),
                s0_r: u_sense_chunk_r[..chunk_len].to_vec(),
                op_n_held_l,
                op_n_held_r,
                op_n_gclk_l,
                op_n_dg_l,
                op_n_gclk_r,
                op_n_dg_r,
            }),
        ));
    }

    let (pc_l, pc_r) = (model.pre_conv_u_gain[0], model.pre_conv_u_gain[1]);
    let (pc_hp_l, pc_hp_r) = (model.pre_conv_hp_gain[0], model.pre_conv_hp_gain[1]);
    let (dir_l, dir_r) = (model.direct_s2_u_gain[0], model.direct_s2_u_gain[1]);
    let (dir_hp_l, dir_hp_r) = (model.direct_s2_hp_gain[0], model.direct_s2_hp_gain[1]);
    let mut core_pre_l = vec![0.0_f64; len_core];
    let mut core_pre_r = vec![0.0_f64; len_core];
    let mut core_dir_l = vec![0.0_f64; len_core];
    let mut core_dir_r = vec![0.0_f64; len_core];
    for t in 0..len_core {
        let mut bus_l = pc_l * c_ux_l[t] + pc_hp_l * core_ro_hp_l[t];
        let mut bus_r = pc_r * c_ux_r[t] + pc_hp_r * core_ro_hp_r[t];
        let mut tank_l = dir_l * c_ux_l[t] + dir_hp_l * core_ro_hp_l[t];
        let mut tank_r = dir_r * c_ux_r[t] + dir_hp_r * core_ro_hp_r[t];
        for q in 0..q_count {
            let fbase = (q * len_core + t) * FEATURE_VEC4_STRIDE;
            let vl = cascade.feature_outputs[fbase];
            let vr = cascade.feature_outputs[fbase + 1];
            let ol = cascade.feature_outputs[fbase + 2];
            let or_ = cascade.feature_outputs[fbase + 3];
            let el = cascade.feature_outputs[fbase + 4];
            let er = cascade.feature_outputs[fbase + 5];
            for k in 0..4 {
                let r = &model.w_ro[q * 4 + k];
                bus_l +=
                    r[0] * f64::from(ol[k]) + r[2] * f64::from(el[k]) + r[4] * f64::from(vl[k]);
                bus_r +=
                    r[1] * f64::from(or_[k]) + r[3] * f64::from(er[k]) + r[5] * f64::from(vr[k]);
                tank_l +=
                    r[6] * f64::from(ol[k]) + r[8] * f64::from(el[k]) + r[10] * f64::from(vl[k]);
                tank_r +=
                    r[7] * f64::from(or_[k]) + r[9] * f64::from(er[k]) + r[11] * f64::from(vr[k]);
            }
        }
        core_pre_l[t] = bus_l;
        core_pre_r[t] = bus_r;
        core_dir_l[t] = tank_l;
        core_dir_r[t] = tank_r;
    }

    let (pre_conv_l, pre_conv_r, mut x_tank_l, mut x_tank_r) = if os2x {
        (
            boundary.os_dec_pre_l.step_chunk(&core_pre_l),
            boundary.os_dec_pre_r.step_chunk(&core_pre_r),
            boundary.os_dec_dir_l.step_chunk(&core_dir_l),
            boundary.os_dec_dir_r.step_chunk(&core_dir_r),
        )
    } else {
        (core_pre_l, core_pre_r, core_dir_l, core_dir_r)
    };

    let active_fir = model.active_fir_taps.min(NUM_FIR_TAPS_ULTRA);
    let (eff_fir_l, eff_fir_r) = resolve_host_fir_kernels(model, active_fir, q_count, sr_base);
    let eff_fir_len = eff_fir_l.len().min(eff_fir_r.len());
    if eff_fir_len > 0 {
        if boundary.fir_hist_l.len() < eff_fir_len {
            boundary.fir_hist_l.resize(eff_fir_len, 0.0);
            boundary.fir_hist_r.resize(eff_fir_len, 0.0);
        }
        for lt in 0..chunk_len {
            let (mut fl, mut fr) = (0.0_f64, 0.0_f64);
            for k in 0..eff_fir_len {
                let (pl, pr) = if k <= lt {
                    (pre_conv_l[lt - k], pre_conv_r[lt - k])
                } else {
                    let h_idx = k - lt - 1;
                    (boundary.fir_hist_l[h_idx], boundary.fir_hist_r[h_idx])
                };
                fl += eff_fir_l[k] * pl;
                fr += eff_fir_r[k] * pr;
            }
            x_tank_l[lt] += fl;
            x_tank_r[lt] += fr;
        }
        let take_f = chunk_len.min(eff_fir_len);
        let mut next_hl = vec![0.0_f64; eff_fir_len];
        let mut next_hr = vec![0.0_f64; eff_fir_len];
        for i in 0..take_f {
            next_hl[i] = pre_conv_l[chunk_len - 1 - i];
            next_hr[i] = pre_conv_r[chunk_len - 1 - i];
        }
        next_hl[take_f..eff_fir_len]
            .copy_from_slice(&boundary.fir_hist_l[..(eff_fir_len - take_f)]);
        next_hr[take_f..eff_fir_len]
            .copy_from_slice(&boundary.fir_hist_r[..(eff_fir_len - take_f)]);
        boundary.fir_hist_l = next_hl;
        boundary.fir_hist_r = next_hr;
    }
    boundary.frame_1x_start += chunk_len;
    Ok((pre_conv_l, pre_conv_r, x_tank_l, x_tank_r, None))
}

pub(in crate::solver::pass2_opt) fn eval_open_loop_forward_streaming(
    runner: &TrainRunner,
    model: &SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
    q_count: usize,
    cf: usize,
) -> Result<OpenLoopMacroForward, TrainError> {
    let n = in_l.len().min(in_r.len());
    let sr_base = if model.sample_rate_hz.is_finite() && model.sample_rate_hz > 0.0 {
        model.sample_rate_hz
    } else {
        48_000.0
    };
    let os2x = sr_base <= 192_000.0;
    let os_lat = if os2x { CORE_OS_LIVE_LATENCY_1X } else { 0 };
    let n_eff = n + os_lat;
    let rho_1x = 48_000.0 / model.sample_rate_hz.max(8_000.0);
    let rho_core = if os2x { 0.5 * rho_1x } else { rho_1x };
    let sr_core = if os2x { 2.0 * sr_base } else { sr_base };
    let active_tiles_topo = active_tiles_for_quads(q_count);
    let num_front = front_svf_count_for_quads(q_count).min(3);

    let mut in_pad_l = Vec::with_capacity(n_eff);
    in_pad_l.extend_from_slice(&in_l[..n]);
    in_pad_l.resize(n_eff, 0.0);
    let mut in_pad_r = Vec::with_capacity(n_eff);
    in_pad_r.extend_from_slice(&in_r[..n]);
    in_pad_r.resize(n_eff, 0.0);
    let (u_sense_l, u_sense_r, _) =
        eval_sensory_quad_and_adjoint(model, &in_pad_l, &in_pad_r, None, None);

    let mut cur_b = MacroChunkBoundaryState {
        frame_1x_start: 0,
        op_n_held_prev: [0.0; 2],
        os_up: Hb15StereoUpsampleState::default(),
        cb_stream: CrossbarForwardStream::new(model, q_count, q_count > 4, sr_core, 0, false),
        ro_lp_prev: [0.0; 2],
        front_ckpt: vec![[0.0; 4]; num_front * TILE_CKPT_VEC4_STRIDE],
        wave_ckpt: vec![[0.0; 4]; q_count * TILE_CKPT_VEC4_STRIDE],
        os_dec_pre_l: Hb15LaneDownsampleState::default(),
        os_dec_pre_r: Hb15LaneDownsampleState::default(),
        os_dec_dir_l: Hb15LaneDownsampleState::default(),
        os_dec_dir_r: Hb15LaneDownsampleState::default(),
        fir_hist_l: Vec::new(),
        fir_hist_r: Vec::new(),
    };

    let num_chunks = n_eff.div_ceil(cf);
    let mut boundaries = Vec::with_capacity(num_chunks);
    let mut onset_pre_l = Vec::with_capacity(n_eff);
    let mut onset_pre_r = Vec::with_capacity(n_eff);
    let mut x_tank_l = Vec::with_capacity(n_eff);
    let mut x_tank_r = Vec::with_capacity(n_eff);
    for c in 0..num_chunks {
        let s = c * cf;
        let e = (s + cf).min(n_eff);
        boundaries.push(cur_b.clone());
        let (pl, pr, xl, xr, _) = run_open_loop_chunk(
            runner,
            model,
            q_count,
            active_tiles_topo,
            os2x,
            sr_base,
            rho_core,
            &u_sense_l[s..e],
            &u_sense_r[s..e],
            &mut cur_b,
            c > 0,
            c + 1 < num_chunks,
            false,
        )?;
        onset_pre_l.extend_from_slice(&pl);
        onset_pre_r.extend_from_slice(&pr);
        x_tank_l.extend_from_slice(&xl);
        x_tank_r.extend_from_slice(&xr);
    }

    let active_fir = model.active_fir_taps.min(NUM_FIR_TAPS_ULTRA);
    let (eff_fir_l, eff_fir_r) = resolve_host_fir_kernels(model, active_fir, q_count, sr_base);
    let active_k = model.active_kautz_pairs.min(model.kautz.len());
    if active_k > 0 {
        let (kl, kr, _) = eval_kautz_bank_chunked_and_adjoint(
            &onset_pre_l,
            &onset_pre_r,
            &model.kautz[..active_k],
            model.sample_rate_hz,
            cf,
            None,
            None,
        );
        for t in 0..n_eff {
            x_tank_l[t] += kl[t];
            x_tank_r[t] += kr[t];
        }
    }

    let dry_mix = sanitize_unit_f64(model.tank_dry_mix, -2.0, 2.0, 1.0);
    let wet_scale = sanitize_unit_f64(model.op_t_wet_scale, 0.0, 2.0, 1.0);
    let active_opt = active_opt_quads_for_core_quads(q_count);
    let cb_lfo_ctx = model.extract_cb_lfo_context();
    let (op_t_wet_l, op_t_wet_r, _) = eval_op_t_bank_stereo_with_cb_lfo_and_adjoint(
        (&x_tank_l, &x_tank_r),
        &model.transport_quads,
        OpTBankEvalSpec {
            active_quads: active_opt,
            sample_rate_hz: model.sample_rate_hz,
            wet_dc_pole_48k: model.dc_blocker_pole_5hz,
            cb_lfo: &cb_lfo_ctx,
        },
        None,
    );
    let pred_l: Vec<f64> = (os_lat..os_lat + n)
        .map(|t| dry_mix * x_tank_l[t] + wet_scale * op_t_wet_l[t])
        .collect();
    let pred_r: Vec<f64> = (os_lat..os_lat + n)
        .map(|t| dry_mix * x_tank_r[t] + wet_scale * op_t_wet_r[t])
        .collect();

    Ok(OpenLoopMacroForward {
        pred_l,
        pred_r,
        q_count,
        os2x,
        os_lat,
        n_eff,
        chunk_frames: cf,
        sr_base,
        rho_core,
        u_sense_l,
        u_sense_r,
        onset_pre_l,
        onset_pre_r,
        x_tank_l,
        x_tank_r,
        op_t_wet_l,
        op_t_wet_r,
        eff_fir_l,
        eff_fir_r,
        boundaries,
    })
}
