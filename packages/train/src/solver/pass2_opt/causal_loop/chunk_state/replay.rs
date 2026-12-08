//! Single-chunk forward/replay kernel for [`super::CausalLoopStreamingForward`] (`SPEC.md` §3.2).

use dnam_kernels::{
    CORE_OS_LIVE_LATENCY_1X, GpuVec4, InterleavedStereo8, KernelVec4,
    SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL, SONA_V4_FRONT_SVF_SLOTS, SONA_V4_ULTRA_QUAD_TRAVERSAL_ORDER,
    StereoVec8, step_core_quad_v4_phs_stereo8, step_core_quad_v4_stereo8,
};

use crate::cpu::core_and_adjoint::adjoint_math::flush_zero;
use crate::cpu::core_and_adjoint::{canon_vec4, write_checkpoint};
use crate::gpu::abi::{FEATURE_VEC4_STRIDE, TILE_CKPT_VEC4_STRIDE, TILE_FRAMES};

use super::super::super::super::model::cascade::sanitize_unit_f64;
use super::super::super::super::model::{NUM_FIR_TAPS_ULTRA, SonaModelF64};
use super::super::super::adjoints::{KautzChannelStepper, RoPoleResolved};
use super::super::super::crossbar::step_opt_crossbar_taps_and_adjoint;
use super::super::super::eval::core_adj::{
    active_opt_quads_for_core_quads, active_tiles_for_quads,
};
use super::super::super::eval::macro_stream::kautz_chunk::ChunkedKautzChannel;
use super::super::super::op_n_pre::OpNPreResolved;
use super::super::super::op_t_quad::bank::step_op_t_bank_frame_fwd;
use super::super::super::op_t_quad::forward::{
    OpTEndFrameTrace, OpTQuadStepState, OpTResolvedParams, OpTTopRead,
};
use super::super::super::op_t_quad::is_op_t_quad_active;
use super::super::CausalLoopBuffers;
use super::super::forward::{
    CausalLoopCoreSetup, OpTQuadChunkScalar, build_causal_loop_core_setup,
};
use super::CausalLoopChunkBoundary;

pub(in super::super) struct ChunkReplayOut {
    pub(in super::super) buf: CausalLoopBuffers,
    pub(in super::super) kautz_sr_hist_l: Vec<f64>,
    pub(in super::super) kautz_si_hist_l: Vec<f64>,
    pub(in super::super) kautz_sr_hist_r: Vec<f64>,
    pub(in super::super) kautz_si_hist_r: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn run_causal_loop_chunk_core(
    model: &SonaModelF64,
    u_sense_l: &[f64],
    u_sense_r: &[f64],
    q_count: usize,
    chunk_start: usize,
    chunk_len: usize,
    n_eff_total: usize,
    boundary: &mut CausalLoopChunkBoundary,
    opt_w_rings: &mut [Vec<[f64; 4]>; 4],
    opt_ap_bufs: &mut [Vec<[f64; 4]>; 4],
    record_trace: bool,
) -> (Vec<f64>, Vec<f64>, Option<ChunkReplayOut>) {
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
    let cl_core = if os2x { 2 * chunk_len } else { chunk_len };
    let s_c_core = if os2x { 2 * chunk_start } else { chunk_start };
    let rho_1x = 48_000.0 / sr.max(8_000.0);
    let rho_core = if os2x { 0.5 * rho_1x } else { rho_1x };
    let sr_core = if os2x { 2.0 * sr } else { sr };

    let _ = (include_stereo_phase, sr_core);
    let mut cb_by_frame_l = vec![
        [0.0_f64; 4];
        if record_trace && boundary.cb_stream.active {
            cl_core * q_count
        } else {
            0
        }
    ];
    let mut cb_by_frame_r = vec![
        [0.0_f64; 4];
        if record_trace && boundary.cb_stream.active {
            cl_core * q_count
        } else {
            0
        }
    ];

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
        super::super::super::eval::resolve_host_fir_kernels(model, active_fir, q_count, sr);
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
                n_eff_total,
                model.dc_blocker_pole_5hz,
                (cb_tap_mask, d_os_tap, &cb_lfo_ctx),
            );
            let cap_fr = if record_trace {
                chunk_start + chunk_len
            } else {
                0
            };
            let mut st = OpTQuadStepState::new(p, cap_fr, record_trace);
            if let Some(ref sc) = boundary.opt_scalars[q] {
                sc.apply_to_state(&mut st);
                st.w_ring = opt_w_rings[q][..chunk_start].to_vec();
                st.ap_buf = opt_ap_bufs[q][..chunk_start].to_vec();
                if record_trace && chunk_start > 0 {
                    st.frames.resize(chunk_start, OpTEndFrameTrace::default());
                    st.frames[chunk_start - 1].v_damp = sc.damp_state;
                    st.frames[chunk_start - 1].y_dc = sc.dc_y_prev;
                }
            }
            st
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

    let num_tiles = cl_core.div_ceil(TILE_FRAMES);
    let mut core_inputs = vec![
        [0.0_f32; 4];
        if record_trace {
            q_count * cl_core * 2
        } else {
            0
        }
    ];
    let mut tile_checkpoints = vec![
        [0.0_f32; 4];
        if record_trace {
            q_count * num_tiles * TILE_CKPT_VEC4_STRIDE
        } else {
            0
        }
    ];
    let mut feature_outputs = vec![[0.0_f32; 4]; q_count * cl_core * FEATURE_VEC4_STRIDE];
    let mut front_inputs = vec![
        [0.0_f32; 4];
        if record_trace {
            num_front * cl_core * 2
        } else {
            0
        }
    ];
    let mut front_checkpoints = vec![
        [0.0_f32; 4];
        if record_trace {
            num_front * num_tiles * TILE_CKPT_VEC4_STRIDE
        } else {
            0
        }
    ];
    let mut front_outputs = vec![
        [0.0_f32; 4];
        if record_trace {
            num_front * cl_core * FEATURE_VEC4_STRIDE
        } else {
            0
        }
    ];

    let mut kautz_ch_l = ChunkedKautzChannel::new(&model.kautz[..active_k], false, sr);
    let mut kautz_ch_r = ChunkedKautzChannel::new(&model.kautz[..active_k], true, sr);
    kautz_ch_l.sr.copy_from_slice(&boundary.kautz_sr_l);
    kautz_ch_l.si.copy_from_slice(&boundary.kautz_si_l);
    kautz_ch_r.sr.copy_from_slice(&boundary.kautz_sr_r);
    kautz_ch_r.si.copy_from_slice(&boundary.kautz_si_r);
    let cap_k = if record_trace {
        chunk_len * active_k
    } else {
        0
    };
    let mut kautz_sr_hist_l = Vec::with_capacity(cap_k);
    let mut kautz_si_hist_l = Vec::with_capacity(cap_k);
    let mut kautz_sr_hist_r = Vec::with_capacity(cap_k);
    let mut kautz_si_hist_r = Vec::with_capacity(cap_k);

    let mut full_l = vec![0.0_f64; chunk_len];
    let mut full_r = vec![0.0_f64; chunk_len];
    let cap_t = if record_trace { chunk_len } else { 0 };
    let cap_c = if record_trace { cl_core } else { 0 };
    let mut op_t_wet_l = vec![0.0_f64; cap_t];
    let mut op_t_wet_r = vec![0.0_f64; cap_t];
    let mut s0_l = Vec::with_capacity(cap_t);
    let mut s0_r = Vec::with_capacity(cap_t);
    let mut ux_l = Vec::with_capacity(cap_t);
    let mut ux_r = Vec::with_capacity(cap_t);
    let mut core_ux_l = Vec::with_capacity(if record_trace && os2x { cl_core } else { 0 });
    let mut core_ux_r = Vec::with_capacity(if record_trace && os2x { cl_core } else { 0 });
    let mut pre_conv_l = vec![0.0_f64; chunk_len];
    let mut pre_conv_r = vec![0.0_f64; chunk_len];
    let mut onset_pre_l = vec![0.0_f64; cap_t];
    let mut onset_pre_r = vec![0.0_f64; cap_t];
    let mut x_tank_l = vec![0.0_f64; cap_t];
    let mut x_tank_r = vec![0.0_f64; cap_t];
    let mut op_n_held_l = Vec::with_capacity(cap_t);
    let mut op_n_held_r = Vec::with_capacity(cap_t);
    let mut op_n_gclk_l = Vec::with_capacity(cap_t);
    let mut op_n_dg_l = Vec::with_capacity(cap_t);
    let mut op_n_gclk_r = Vec::with_capacity(cap_t);
    let mut op_n_dg_r = Vec::with_capacity(cap_t);
    let mut ro_lp_l = Vec::with_capacity(cap_c);
    let mut ro_lp_r = Vec::with_capacity(cap_c);
    let mut v_reads_hist = Vec::with_capacity(cap_t);
    let mut opt_y_wet_hist = Vec::with_capacity(cap_t);
    let mut opt_mean_hist = Vec::with_capacity(cap_t);

    let (pc_l, pc_r) = (model.pre_conv_u_gain[0], model.pre_conv_u_gain[1]);
    let (pc_hp_l, pc_hp_r) = (model.pre_conv_hp_gain[0], model.pre_conv_hp_gain[1]);
    let (dir_l, dir_r) = (model.direct_s2_u_gain[0], model.direct_s2_u_gain[1]);
    let (dir_hp_l, dir_hp_r) = (model.direct_s2_hp_gain[0], model.direct_s2_hp_gain[1]);

    for lt in 0..chunk_len {
        let gt = chunk_start + lt;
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
        let s0l_t = u_sense_l[gt] + t_cb_l;
        let s0r_t = u_sense_r[gt] + t_cb_r;

        let (uxl_t, h_l, gclk_l, dg_l) =
            op_n_resolved.step_forward_frame(gt, s0l_t, &mut boundary.op_n_prev[0]);
        let (uxr_t, h_r, gclk_r, dg_r) =
            op_n_resolved.step_forward_frame(gt, s0r_t, &mut boundary.op_n_prev[1]);
        if record_trace {
            s0_l.push(s0l_t);
            s0_r.push(s0r_t);
            ux_l.push(uxl_t);
            ux_r.push(uxr_t);
            op_n_held_l.push(h_l);
            op_n_held_r.push(h_r);
            op_n_gclk_l.push(gclk_l);
            op_n_dg_l.push(dg_l);
            op_n_gclk_r.push(gclk_r);
            op_n_dg_r.push(dg_r);
            v_reads_hist.push(cb_v_reads);
        }

        let mut step_core_subframe = |lsub: usize, cuxl: f64, cuxr: f64| -> [f64; 4] {
            if record_trace && os2x {
                core_ux_l.push(cuxl);
                core_ux_r.push(cuxr);
            }
            let (hpl_t, lpl_t) = ro_resolved.step_forward_frame(cuxl, &mut boundary.ro_prev[0]);
            let (hpr_t, lpr_t) = ro_resolved.step_forward_frame(cuxr, &mut boundary.ro_prev[1]);
            if record_trace {
                ro_lp_l.push(lpl_t);
                ro_lp_r.push(lpr_t);
                if lsub.is_multiple_of(TILE_FRAMES) {
                    let tile = lsub / TILE_FRAMES;
                    for q in 0..q_count {
                        write_checkpoint(
                            &mut tile_checkpoints,
                            q,
                            num_tiles,
                            tile,
                            &boundary.quad_states[q],
                        );
                    }
                    for fi in 0..num_front {
                        write_checkpoint(
                            &mut front_checkpoints,
                            fi,
                            num_tiles,
                            tile,
                            &boundary.front_states[fi],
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
            boundary.cb_stream.step_subframe(
                model,
                cuxl,
                cuxr,
                &mut cb_sub_l[..q_count],
                &mut cb_sub_r[..q_count],
                record_trace,
            );
            if record_trace && boundary.cb_stream.active {
                let f_off = lsub * q_count;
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
                    let fbase = (inc.src_q * cl_core + lsub) * FEATURE_VEC4_STRIDE;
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
                        let fi_idx = (fi * cl_core + lsub) * 2;
                        front_inputs[fi_idx] = in_l_f32;
                        front_inputs[fi_idx + 1] = in_r_f32;
                    }
                    let u_pre = InterleavedStereo8::from_lr(
                        GpuVec4::from_array(in_l_f32.map(flush_zero)),
                        GpuVec4::from_array(in_r_f32.map(flush_zero)),
                    );
                    let f_out = step_core_quad_v4_stereo8(
                        u_pre,
                        &mut boundary.front_states[fi].block,
                        &front_kparams[fi],
                    );
                    let (f_vl, f_vr) = f_out.lru_state.into_lr();
                    let (f_ol, f_or) = f_out.o_tilde.into_lr();
                    let (f_el, f_er) = f_out.e_tilde.into_lr();
                    let (fol_a, for_a) = (canon_vec4(f_ol), canon_vec4(f_or));
                    if record_trace {
                        let ff_idx = (fi * cl_core + lsub) * FEATURE_VEC4_STRIDE;
                        front_outputs[ff_idx..ff_idx + FEATURE_VEC4_STRIDE].copy_from_slice(&[
                            canon_vec4(f_vl),
                            canon_vec4(f_vr),
                            fol_a,
                            for_a,
                            canon_vec4(f_el),
                            canon_vec4(f_er),
                        ]);
                    }
                    in_l_f32 = fol_a;
                    in_r_f32 = for_a;
                }
                if record_trace {
                    let in_idx = (q * cl_core + lsub) * 2;
                    core_inputs[in_idx] = in_l_f32;
                    core_inputs[in_idx + 1] = in_r_f32;
                }
                let u_vec = InterleavedStereo8::from_lr(
                    GpuVec4::from_array(in_l_f32.map(flush_zero)),
                    GpuVec4::from_array(in_r_f32.map(flush_zero)),
                );
                let is_phs = SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL[q].0 == 0;
                let out = if is_phs {
                    step_core_quad_v4_phs_stereo8(u_vec, &mut boundary.quad_states[q], &kparams[q])
                } else {
                    step_core_quad_v4_stereo8(
                        u_vec,
                        &mut boundary.quad_states[q].block,
                        &kparams[q],
                    )
                };
                let (vl, vr) = out.lru_state.into_lr();
                let (ol, or_) = out.o_tilde.into_lr();
                let (el, er) = out.e_tilde.into_lr();
                let (vl_a, vr_a) = (canon_vec4(vl), canon_vec4(vr));
                let (ol_a, or_a) = (canon_vec4(ol), canon_vec4(or_));
                let (el_a, er_a) = (canon_vec4(el), canon_vec4(er));
                let fbase = (q * cl_core + lsub) * FEATURE_VEC4_STRIDE;
                feature_outputs[fbase..fbase + FEATURE_VEC4_STRIDE]
                    .copy_from_slice(&[vl_a, vr_a, ol_a, or_a, el_a, er_a]);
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
            let (u0, u1) = boundary.os_up.step(uxl_t, uxr_t);
            let y0 = step_core_subframe(2 * lt, u0[0], u0[1]);
            let y1 = step_core_subframe(2 * lt + 1, u1[0], u1[1]);
            boundary.os_dec.step(y0, y1)
        } else {
            step_core_subframe(lt, uxl_t, uxr_t)
        };

        pre_conv_l[lt] = bus_l;
        pre_conv_r[lt] = bus_r;
        for k in 0..eff_fir_len {
            let (pl, pr) = if k <= lt {
                (pre_conv_l[lt - k], pre_conv_r[lt - k])
            } else {
                let h_idx = k - lt - 1;
                (boundary.fir_hist_l[h_idx], boundary.fir_hist_r[h_idx])
            };
            tank_l += eff_fir_l[k] * pl;
            tank_r += eff_fir_r[k] * pr;
        }
        tank_l += kautz_ch_l.step_frame(bus_l);
        tank_r += kautz_ch_r.step_frame(bus_r);
        if record_trace {
            onset_pre_l[lt] = bus_l;
            onset_pre_r[lt] = bus_r;
            x_tank_l[lt] = tank_l;
            x_tank_r[lt] = tank_r;
            kautz_sr_hist_l.extend_from_slice(&kautz_ch_l.sr);
            kautz_si_hist_l.extend_from_slice(&kautz_ch_l.si);
            kautz_sr_hist_r.extend_from_slice(&kautz_ch_r.sr);
            kautz_si_hist_r.extend_from_slice(&kautz_ch_r.si);
        }

        let ([wet_l, wet_r], y_wet_t, mean_t) =
            step_op_t_bank_frame_fwd(&mut opt_fwd, &tops, active_opt_quads, tank_l, tank_r);
        if record_trace {
            op_t_wet_l[lt] = wet_l;
            op_t_wet_r[lt] = wet_r;
            opt_y_wet_hist.push(y_wet_t);
            opt_mean_hist.push(mean_t);
        }
        full_l[lt] = dry_mix * tank_l + wet_scale * wet_l;
        full_r[lt] = dry_mix * tank_r + wet_scale * wet_r;
    }

    if !record_trace {
        boundary.frame_start = chunk_start + chunk_len;
        let eff_fir_len = eff_fir_l.len().min(eff_fir_r.len());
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
        boundary.kautz_sr_l.copy_from_slice(&kautz_ch_l.sr);
        boundary.kautz_si_l.copy_from_slice(&kautz_ch_l.si);
        boundary.kautz_sr_r.copy_from_slice(&kautz_ch_r.sr);
        boundary.kautz_si_r.copy_from_slice(&kautz_ch_r.si);
        for q_opt in 0..4 {
            if let Some(ref st) = opt_fwd[q_opt] {
                boundary.opt_scalars[q_opt] = Some(OpTQuadChunkScalar::from_state(st));
                if st.w_ring.len() > opt_w_rings[q_opt].len() {
                    opt_w_rings[q_opt].extend_from_slice(&st.w_ring[opt_w_rings[q_opt].len()..]);
                }
                if st.ap_buf.len() > opt_ap_bufs[q_opt].len() {
                    opt_ap_bufs[q_opt].extend_from_slice(&st.ap_buf[opt_ap_bufs[q_opt].len()..]);
                }
            }
        }
        return (full_l, full_r, None);
    }

    let _ = s_c_core;
    let cb_trace =
        boundary
            .cb_stream
            .clone()
            .finish_trace_for_len(cl_core, &cb_by_frame_l, &cb_by_frame_r);
    let dummy_k_l = KautzChannelStepper::new_at_sample_rate(&[], false, 0, sr);
    let dummy_k_r = KautzChannelStepper::new_at_sample_rate(&[], true, 0, sr);
    let buf = CausalLoopBuffers {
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
        pred_l: full_l.clone(),
        pred_r: full_r.clone(),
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
        kautz_l: dummy_k_l,
        kautz_r: dummy_k_r,
        opt_active,
        opt_fwd,
        opt_y_wet_hist,
        opt_mean_hist,
        v_reads_hist,
    };
    (
        full_l,
        full_r,
        Some(ChunkReplayOut {
            buf,
            kautz_sr_hist_l,
            kautz_si_hist_l,
            kautz_sr_hist_r,
            kautz_si_hist_r,
        }),
    )
}
