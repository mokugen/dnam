//! Causal Pass-2 forward audio evaluation and reverse-time adjoint assembly across `SensoryQuad`,
//! `Op-P` + signed `Q0.32` `Crossbar`, `Op-N[Pre]`, causal `CoreQuad` + `SONA_INTERBLOCK_TILES`
//! cascade, ZOH `ro_pole_48k` readout, stereo `ModalConvolver` (`FIR + Kautz`), and `1..=4`
//! `Op-T` recurrent transport quads (`ref[train.pipeline.backbone-trajectory-opt]`).

mod adjoint;
pub(super) mod core_adj;
pub(in crate::solver::pass2_opt) mod macro_stream;

use dnam_kernels::CORE_OS_LIVE_LATENCY_1X;

use crate::error::TrainError;
use crate::gpu::abi::FEATURE_VEC4_STRIDE;
use crate::runner::TrainRunner;

use super::super::model::cascade::{
    CascadeCrossbarSpec, CausalCascadeOutput, run_causal_core_cascade_with_crossbar,
    sanitize_unit_f64, upsample_stereo_2x_f64,
};
use super::super::model::{NUM_FIR_TAPS_ULTRA, SonaModelF64};
use super::adjoints::eval_kautz_bank_stereo_v4_and_adjoint;
use super::causal_loop::{CausalLoopBuffers, eval_causal_loop_forward, is_op_t_crossbar_coupled};
use super::crossbar::{CrossbarForwardTrace, eval_crossbar_forward_at_rate};
use super::op_n_pre::OpNPreParams;
use super::op_t_quad::{OpTBankEvalSpec, eval_op_t_bank_stereo_with_cb_lfo_and_adjoint};
use super::sensory::eval_sensory_quad_and_adjoint;
use core_adj::{
    active_opt_quads_for_core_quads, downsample_four_lanes_2x, eval_op_n_pre_stereo_pair,
    eval_ro_pole_hp_stereo_pair,
};

pub use adjoint::{Pass2AdjInput, assemble_pass2_gradients};
pub use core_adj::Pass2FullGrads as Pass2ParamGrads;

/// Forward intermediates cached during Pass-2 evaluation for exact reverse-time BPTT.
pub struct Pass2EvalBuffers {
    pub(super) os2x: bool,
    pub(super) os_lat: usize,
    pub(super) u_sense_l: Vec<f64>,
    pub(super) u_sense_r: Vec<f64>,
    pub(super) cb_trace: CrossbarForwardTrace,
    pub(super) ux_l: Vec<f64>,
    pub(super) ux_r: Vec<f64>,
    pub(super) core_ux_l: Vec<f64>,
    pub(super) core_ux_r: Vec<f64>,
    pub(super) core_ro_hp_l: Vec<f64>,
    pub(super) core_ro_hp_r: Vec<f64>,
    pub(super) onset_pre_l: Vec<f64>,
    pub(super) onset_pre_r: Vec<f64>,
    pub(super) x_tank_l: Vec<f64>,
    pub(super) x_tank_r: Vec<f64>,
    pub(super) op_t_wet_l: Vec<f64>,
    pub(super) op_t_wet_r: Vec<f64>,
    pub(super) eff_fir_l: Vec<f64>,
    pub(super) eff_fir_r: Vec<f64>,
    pub(crate) pred_l: Vec<f64>,
    pub(crate) pred_r: Vec<f64>,
    pub(super) cascade: CausalCascadeOutput,
    pub(super) causal_loop: Option<CausalLoopBuffers>,
}

impl Pass2EvalBuffers {
    /// Returns the predicted left channel waveform.
    #[must_use]
    pub fn pred_l(&self) -> &[f64] {
        &self.pred_l
    }

    /// Returns the predicted right channel waveform.
    #[must_use]
    pub fn pred_r(&self) -> &[f64] {
        &self.pred_r
    }
}

impl core::fmt::Debug for Pass2EvalBuffers {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Pass2EvalBuffers")
            .field("os2x", &self.os2x)
            .field("frames", &self.pred_l.len())
            .finish()
    }
}

/// Resolves the host-rate early FIR impulse responses `(eff_fir_l, eff_fir_r)` matching
/// `dnam_vm::ConvolverHighSrFirExt` when `sample_rate_hz != 48_000.0`.
pub(super) fn resolve_host_fir_kernels(
    model: &SonaModelF64,
    active_fir: usize,
    active_quads: usize,
    sample_rate_hz: f64,
) -> (Vec<f64>, Vec<f64>) {
    let taps = active_fir.min(NUM_FIR_TAPS_ULTRA);
    if taps == 0 {
        return (Vec::new(), Vec::new());
    }
    let sr = if sample_rate_hz.is_finite() && sample_rate_hz > 0.0 {
        sample_rate_hz
    } else {
        48_000.0
    };
    if (sr - 48_000.0).abs() <= 1.0e-6 {
        return (model.fir_l[..taps].to_vec(), model.fir_r[..taps].to_vec());
    }
    let tier_taps = match active_quads {
        0..=4 => 32,
        5..=6 => 48,
        7..=8 => 96,
        _ => NUM_FIR_TAPS_ULTRA,
    };
    let prep_len = taps.max(tier_taps);
    let mut fir_l_32 = vec![0.0_f32; prep_len];
    let mut fir_r_32 = vec![0.0_f32; prep_len];
    for i in 0..taps {
        fir_l_32[i] = model.fir_l[i] as f32;
        fir_r_32[i] = model.fir_r[i] as f32;
    }
    let Ok(mut ext) = dnam_vm::ConvolverHighSrFirExt::new_owned_for_rate(sr, false) else {
        return (model.fir_l[..taps].to_vec(), model.fir_r[..taps].to_vec());
    };
    if ext.prepare(&fir_l_32, &fir_r_32, sr, false).is_err() {
        return (model.fir_l[..taps].to_vec(), model.fir_r[..taps].to_vec());
    }
    let ir_len = match ext.mode() {
        dnam_vm::ConvolverHighSrMode::Native48k => {
            return (model.fir_l[..taps].to_vec(), model.fir_r[..taps].to_vec());
        }
        dnam_vm::ConvolverHighSrMode::CaseB => ext.out_len().max(64),
        dnam_vm::ConvolverHighSrMode::HighSrKaiser
        | dnam_vm::ConvolverHighSrMode::CatmullRomFallback => ext.out_len(),
    };
    let mut h_l = Vec::with_capacity(ir_len);
    let mut h_r = Vec::with_capacity(ir_len);
    for t in 0..ir_len {
        let x = if t == 0 { 1.0_f32 } else { 0.0_f32 };
        let ((el, er), _) = ext.step_frame(x, x);
        h_l.push(f64::from(el));
        h_r.push(f64::from(er));
    }
    (h_l, h_r)
}

/// Evaluates causal Pass-2 forward audio across all `SONA` subsystems, caching [`Pass2EvalBuffers`].
pub fn eval_model_pass2_audio(
    runner: &TrainRunner,
    model: &SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
    active_quads: usize,
) -> Result<Pass2EvalBuffers, TrainError> {
    eval_model_pass2_audio_with_checkpoints(runner, model, in_l, in_r, active_quads, true)
}

/// Evaluates causal Pass-2 forward audio, optionally skipping `core_inputs` and
/// `tile_checkpoints` readbacks when `write_checkpoints == false` (line-search / evaluation only).
pub fn eval_model_pass2_audio_with_checkpoints(
    runner: &TrainRunner,
    model: &SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
    active_quads: usize,
    write_checkpoints: bool,
) -> Result<Pass2EvalBuffers, TrainError> {
    let n = in_l.len().min(in_r.len());
    let q_count = active_quads.clamp(1, 10);

    if is_op_t_crossbar_coupled(model, q_count) {
        let cl =
            eval_causal_loop_forward(model, &in_l[..n], &in_r[..n], q_count, write_checkpoints);
        let cb_dummy = CrossbarForwardTrace {
            n: 0,
            q_count,
            sample_rate_hz: model.sample_rate_hz,
            include_stereo_phase: q_count > 4,
            os2x: false,
            active: false,
            dc_pole: 0.0,
            dc_gain: 1.0,
            alpha_i: [0.0; 6],
            alpha_q: [0.0; 6],
            iq_lr: Vec::new(),
            op_p_feat: Vec::new(),
            cb_add_l: Vec::new(),
            cb_add_r: Vec::new(),
        };
        return Ok(Pass2EvalBuffers {
            os2x: false,
            os_lat: 0,
            u_sense_l: Vec::new(),
            u_sense_r: Vec::new(),
            cb_trace: cb_dummy,
            ux_l: Vec::new(),
            ux_r: Vec::new(),
            core_ux_l: Vec::new(),
            core_ux_r: Vec::new(),
            core_ro_hp_l: Vec::new(),
            core_ro_hp_r: Vec::new(),
            onset_pre_l: Vec::new(),
            onset_pre_r: Vec::new(),
            x_tank_l: Vec::new(),
            x_tank_r: Vec::new(),
            op_t_wet_l: Vec::new(),
            op_t_wet_r: Vec::new(),
            eff_fir_l: Vec::new(),
            eff_fir_r: Vec::new(),
            pred_l: cl.pred_l.clone(),
            pred_r: cl.pred_r.clone(),
            cascade: CausalCascadeOutput {
                core_inputs: Vec::new(),
                tile_checkpoints: Vec::new(),
                feature_outputs: Vec::new(),
                front_svf_inputs: Vec::new(),
                front_svf_checkpoints: Vec::new(),
                front_svf_outputs: Vec::new(),
            },
            causal_loop: Some(cl),
        });
    }

    let os2x = model.sample_rate_hz <= 192_000.0;
    let os_lat = if os2x { CORE_OS_LIVE_LATENCY_1X } else { 0 };
    let n_eff = n + os_lat;
    let mut in_pad_l = Vec::with_capacity(n_eff);
    in_pad_l.extend_from_slice(&in_l[..n]);
    in_pad_l.resize(n_eff, 0.0);
    let mut in_pad_r = Vec::with_capacity(n_eff);
    in_pad_r.extend_from_slice(&in_r[..n]);
    in_pad_r.resize(n_eff, 0.0);

    let (u_sense_l, u_sense_r, _) =
        eval_sensory_quad_and_adjoint(model, &in_pad_l, &in_pad_r, None, None);

    let (ux_l, ux_r) = eval_op_n_pre_stereo_pair(
        &u_sense_l,
        &u_sense_r,
        OpNPreParams {
            gamma_bc: model.op_n_pre_gamma_bc,
            zoh_hold_depth: model.op_n_pre_zoh_hold_depth,
            kappa_h: model.op_n_pre_kappa_h,
            beta_q: model.op_n_pre_beta_q,
            sample_rate_hz: model.sample_rate_hz,
        },
    );

    let (core_ux_l, core_ux_r) = if os2x {
        upsample_stereo_2x_f64(&ux_l, &ux_r)
    } else {
        (Vec::new(), Vec::new())
    };
    let (c_ux_l_ref, c_ux_r_ref): (&[f64], &[f64]) = if os2x {
        (&core_ux_l, &core_ux_r)
    } else {
        (&ux_l, &ux_r)
    };
    let n_core = c_ux_l_ref.len();
    let include_stereo_phase = q_count > 4;
    let sr_base = if model.sample_rate_hz.is_finite() && model.sample_rate_hz > 0.0 {
        model.sample_rate_hz
    } else {
        48_000.0
    };
    let sr_core = if os2x { 2.0 * sr_base } else { sr_base };
    let cb_trace = eval_crossbar_forward_at_rate(
        model,
        c_ux_l_ref,
        c_ux_r_ref,
        q_count,
        include_stereo_phase,
        sr_core,
    );

    let rho_1x = 48_000.0 / model.sample_rate_hz.max(8_000.0);
    let rho_core = if os2x { 0.5 * rho_1x } else { rho_1x };
    let (core_ro_hp_l, core_ro_hp_r) =
        eval_ro_pole_hp_stereo_pair(c_ux_l_ref, c_ux_r_ref, model.ro_pole_48k, rho_core);

    let cb_add = cb_trace
        .active
        .then_some((cb_trace.cb_add_l.as_slice(), cb_trace.cb_add_r.as_slice()));
    let cascade = {
        let mut out = run_causal_core_cascade_with_crossbar(
            runner,
            model,
            c_ux_l_ref,
            c_ux_r_ref,
            CascadeCrossbarSpec {
                active_quads: q_count,
                rho_core,
                write_checkpoints,
                crossbar_add: cb_add,
            },
        )?;
        if !write_checkpoints {
            out.core_inputs = Vec::new();
        }
        out
    };

    let (pc_l, pc_r) = (model.pre_conv_u_gain[0], model.pre_conv_u_gain[1]);
    let (pc_hp_l, pc_hp_r) = (model.pre_conv_hp_gain[0], model.pre_conv_hp_gain[1]);
    let (dir_l, dir_r) = (model.direct_s2_u_gain[0], model.direct_s2_u_gain[1]);
    let (dir_hp_l, dir_hp_r) = (model.direct_s2_hp_gain[0], model.direct_s2_hp_gain[1]);
    let mut core_pre_l = vec![0.0_f64; n_core];
    let mut core_pre_r = vec![0.0_f64; n_core];
    let mut core_dir_l = vec![0.0_f64; n_core];
    let mut core_dir_r = vec![0.0_f64; n_core];

    for t in 0..n_core {
        let mut bus_l = pc_l * c_ux_l_ref[t] + pc_hp_l * core_ro_hp_l[t];
        let mut bus_r = pc_r * c_ux_r_ref[t] + pc_hp_r * core_ro_hp_r[t];
        let mut tank_l = dir_l * c_ux_l_ref[t] + dir_hp_l * core_ro_hp_l[t];
        let mut tank_r = dir_r * c_ux_r_ref[t] + dir_hp_r * core_ro_hp_r[t];
        for q in 0..q_count {
            let fbase = (q * n_core + t) * FEATURE_VEC4_STRIDE;
            let v_eff_l = cascade.feature_outputs[fbase];
            let v_eff_r = cascade.feature_outputs[fbase + 1];
            let odd_l = cascade.feature_outputs[fbase + 2];
            let odd_r = cascade.feature_outputs[fbase + 3];
            let even_l = cascade.feature_outputs[fbase + 4];
            let even_r = cascade.feature_outputs[fbase + 5];
            for k in 0..4 {
                let r = &model.w_ro[q * 4 + k];
                bus_l += r[0] * f64::from(odd_l[k])
                    + r[2] * f64::from(even_l[k])
                    + r[4] * f64::from(v_eff_l[k]);
                bus_r += r[1] * f64::from(odd_r[k])
                    + r[3] * f64::from(even_r[k])
                    + r[5] * f64::from(v_eff_r[k]);
                tank_l += r[6] * f64::from(odd_l[k])
                    + r[8] * f64::from(even_l[k])
                    + r[10] * f64::from(v_eff_l[k]);
                tank_r += r[7] * f64::from(odd_r[k])
                    + r[9] * f64::from(even_r[k])
                    + r[11] * f64::from(v_eff_r[k]);
            }
        }
        core_pre_l[t] = bus_l;
        core_pre_r[t] = bus_r;
        core_dir_l[t] = tank_l;
        core_dir_r[t] = tank_r;
    }

    let (pre_conv_l, pre_conv_r, mut x_tank_l, mut x_tank_r) = if os2x {
        downsample_four_lanes_2x(&core_pre_l, &core_pre_r, &core_dir_l, &core_dir_r)
    } else {
        (core_pre_l, core_pre_r, core_dir_l, core_dir_r)
    };

    let active_fir = model.active_fir_taps.min(NUM_FIR_TAPS_ULTRA);
    let (eff_fir_l, eff_fir_r) = resolve_host_fir_kernels(model, active_fir, q_count, sr_base);
    let eff_fir_len = eff_fir_l.len().min(eff_fir_r.len());
    if eff_fir_len > 0 {
        for t in 0..n_eff {
            let (mut fl, mut fr) = (0.0_f64, 0.0_f64);
            for k in 0..eff_fir_len.min(t + 1) {
                fl += eff_fir_l[k] * pre_conv_l[t - k];
                fr += eff_fir_r[k] * pre_conv_r[t - k];
            }
            x_tank_l[t] += fl;
            x_tank_r[t] += fr;
        }
    }

    let onset_pre_l = pre_conv_l;
    let onset_pre_r = pre_conv_r;
    let active_k = model.active_kautz_pairs.min(model.kautz.len());
    if active_k > 0 {
        let (kl, kr, _) = eval_kautz_bank_stereo_v4_and_adjoint(
            &onset_pre_l,
            &onset_pre_r,
            &model.kautz[..active_k],
            model.sample_rate_hz,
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
    let mut full_l: Vec<f64> = x_tank_l.iter().map(|&v| dry_mix * v).collect();
    let mut full_r: Vec<f64> = x_tank_r.iter().map(|&v| dry_mix * v).collect();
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
    for t in 0..n_eff {
        full_l[t] += wet_scale * op_t_wet_l[t];
        full_r[t] += wet_scale * op_t_wet_r[t];
    }
    let pred_l = full_l[os_lat..os_lat + n].to_vec();
    let pred_r = full_r[os_lat..os_lat + n].to_vec();

    Ok(Pass2EvalBuffers {
        os2x,
        os_lat,
        u_sense_l,
        u_sense_r,
        cb_trace,
        ux_l,
        ux_r,
        core_ux_l,
        core_ux_r,
        core_ro_hp_l,
        core_ro_hp_r,
        onset_pre_l,
        onset_pre_r,
        x_tank_l,
        x_tank_r,
        op_t_wet_l,
        op_t_wet_r,
        eff_fir_l,
        eff_fir_r,
        pred_l,
        pred_r,
        cascade,
        causal_loop: None,
    })
}

/// Evaluates only `(pred_l, pred_r)` for `model`, routing long non-coupled capsules (`n > 16_384`)
/// through chunked streaming forward (`eval_macro_capsule_forward_streaming`) so peak RAM stays
/// `O(STREAMING_CHUNK_FRAMES)` instead of allocating full-length unchunked core feature tensors.
pub fn eval_model_pass2_audio_pred_only(
    runner: &TrainRunner,
    model: &SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
    active_quads: usize,
) -> Result<(Vec<f64>, Vec<f64>), TrainError> {
    let n = in_l.len().min(in_r.len());
    let q_count = active_quads.clamp(1, 10);
    if n > super::hybrid::windows::STREAMING_CHUNK_FRAMES
        && !is_op_t_crossbar_coupled(model, q_count)
    {
        let fwd = super::eval::macro_stream::eval_macro_capsule_forward_streaming(
            runner,
            model,
            &in_l[..n],
            &in_r[..n],
            q_count,
        )?;
        return Ok((fwd.pred_l, fwd.pred_r));
    }
    let buf = eval_model_pass2_audio_with_checkpoints(
        runner,
        model,
        &in_l[..n],
        &in_r[..n],
        q_count,
        false,
    )?;
    Ok((buf.pred_l, buf.pred_r))
}

/// Per-stem `(in_l, in_r, gl, gr)` input slices for [`eval_pass2_stem_group_and_grads`].
pub type Pass2StemAudioGradInput<'a> = (&'a [f64], &'a [f64], &'a [f64], &'a [f64]);
/// Stereo predictions per stem plus deterministically accumulated [`Pass2ParamGrads`].
pub type Pass2StemGroupResult = (Vec<(Vec<f64>, Vec<f64>)>, Pass2ParamGrads);

/// Evaluates a stem/window group `(in_l, in_r, gl, gr)` and deterministically sums gradients in
/// fixed stem order `0..stems.len()` (`0-ULP` identical across native multi-core and `wasm32`).
pub fn eval_pass2_stem_group_and_grads(
    runner: &TrainRunner,
    model: &SonaModelF64,
    stems: &[Pass2StemAudioGradInput<'_>],
    q_opt: usize,
    k_opt: usize,
) -> Result<Pass2StemGroupResult, TrainError> {
    type StemEvalItem = Result<(Vec<f64>, Vec<f64>, Pass2ParamGrads), TrainError>;
    let eval_one = |(in_l, in_r, gl, gr): &Pass2StemAudioGradInput<'_>| -> StemEvalItem {
        let buf = eval_model_pass2_audio_with_checkpoints(runner, model, in_l, in_r, q_opt, true)?;
        let grads = assemble_pass2_gradients(
            runner,
            &Pass2AdjInput {
                model,
                in_l,
                in_r,
                buf: &buf,
                gl,
                gr,
                q_opt,
                k_opt,
            },
        )?;
        Ok((buf.pred_l, buf.pred_r, grads))
    };
    let mut preds = Vec::with_capacity(stems.len());
    let mut total_grads = Pass2ParamGrads::with_dims(q_opt.clamp(1, 10), k_opt);
    #[cfg(not(target_arch = "wasm32"))]
    if stems.len() > 1
        && crate::cpu::core_and_adjoint::inner_quad_threads_allowed()
        && matches!(
            runner.active_backend(),
            crate::runner::ActiveComputeBackend::CpuSimd { .. }
        )
    {
        let workers = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(stems.len());
        let chunk_size = stems.len().div_ceil(workers);
        let results = std::thread::scope(|s| {
            let mut chunks = stems.chunks(chunk_size);
            let first = chunks.next().unwrap_or(&[]);
            let handles: Vec<_> = chunks
                .map(|sub| {
                    s.spawn(move || {
                        let _guard = crate::cpu::core_and_adjoint::enter_parallel_tier();
                        sub.iter().map(eval_one).collect::<Vec<_>>()
                    })
                })
                .collect();
            let _guard = crate::cpu::core_and_adjoint::enter_parallel_tier();
            let mut out: Vec<StemEvalItem> = first.iter().map(eval_one).collect();
            for h in handles {
                out.extend(h.join().expect("stem worker"));
            }
            out
        });
        for item in results {
            let (pl, pr, g) = item?;
            preds.push((pl, pr));
            total_grads.accumulate_from(&g);
        }
        return Ok((preds, total_grads));
    }
    for st in stems {
        let (pl, pr, g) = eval_one(st)?;
        preds.push((pl, pr));
        total_grads.accumulate_from(&g);
    }
    Ok((preds, total_grads))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::model::snap_model_fp16;
    use crate::solver::pass5_emit::{Pass5EmitConfig, encode_model_to_dnam_bin};
    use dnam_vm::{SonaVm, Tier, bin::DnamBinView, math::DefaultMathBackend};

    fn assert_vm_all_tiers_parity(
        runner: &TrainRunner,
        model: &SonaModelF64,
        view: &DnamBinView<'_>,
        in_l: &[f64],
        in_r: &[f64],
        sr: f64,
        require_os2x: bool,
    ) {
        let n = in_l.len().min(in_r.len());
        let in_l32: Vec<f32> = in_l[..n].iter().map(|&v| v as f32).collect();
        let in_r32: Vec<f32> = in_r[..n].iter().map(|&v| v as f32).collect();
        for (tier, q_count) in [
            (Tier::Lite, 4),
            (Tier::Full, 6),
            (Tier::Pro, 8),
            (Tier::Ultra, 10),
        ] {
            let mut vm =
                SonaVm::<DefaultMathBackend>::from_view_owned(view, tier, sr as f32, false)
                    .unwrap();
            let lat = vm.get_latency_samples();
            let mut in_pad_l = in_l32.clone();
            in_pad_l.resize(n + lat, 0.0);
            let mut in_pad_r = in_r32.clone();
            in_pad_r.resize(n + lat, 0.0);
            let (mut vm_l, mut vm_r) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
            vm.process_block(&in_pad_l, &in_pad_r, &mut vm_l, &mut vm_r)
                .unwrap();
            let buf = eval_model_pass2_audio(runner, model, in_l, in_r, q_count).unwrap();
            if require_os2x {
                assert!(buf.os2x);
            }
            let (mut sig_sq, mut err_sq) = (0.0_f64, 0.0_f64);
            for t in 16..n {
                let (vl, vr) = (f64::from(vm_l[lat + t]), f64::from(vm_r[lat + t]));
                sig_sq += vl * vl + vr * vr;
                err_sq += (buf.pred_l[t] - vl).powi(2) + (buf.pred_r[t] - vr).powi(2);
            }
            let err_db = 10.0 * (err_sq / sig_sq.max(1.0e-18)).max(1.0e-16).log10();
            assert!(
                err_db < -60.0,
                "sr={sr} tier={tier:?} VM parity err={err_db} dB"
            );
        }
    }

    #[test]
    fn test_pass2_os2x_vm_parity_all_tiers_and_central_fd_q6() {
        let runner = TrainRunner::cpu();
        let n = 128_usize;
        let sr = 48_000.0_f64;
        let in_l: Vec<f64> = (0..n).map(|t| 0.42 * ((t as f64) * 0.075).sin()).collect();
        let in_r: Vec<f64> = (0..n).map(|t| 0.36 * ((t as f64) * 0.125).cos()).collect();

        let mut model = SonaModelF64::new(sr);
        model.sense_in_l = [0.6, -0.3, 0.2, 0.1];
        model.sense_in_r = [-0.2, 0.65, 0.15, -0.25];
        model.sense_vca_w = [1.1, -0.7, 0.5, 0.3];
        model.crossbar_op_gains = [0.55, 0.0];
        model.phasor_freq_hz = [110.0, -230.0, 410.0, -780.0];
        model.phasor_stereo_phase = [0.2, -0.3, 0.15, -0.1];
        model.carrier_basis_w[0] = [0.4, -0.25, 0.18, 0.12];
        model.op_p_to_core[0] = [0.25, -0.15, 0.1, 0.08];
        model.op_p_to_core[5] = [-0.18, 0.22, 0.12, -0.05];
        model.phasor_to_core[0] = [0.22, 0.15, -0.12, 0.1];
        model.phasor_to_core[5] = [0.16, -0.2, 0.14, 0.08];
        model.op_n_pre_gamma_bc = 0.35;
        model.ro_pole_48k = 0.92;
        model.direct_s2_u_gain = [0.5, 0.45];
        model.direct_s2_hp_gain = [0.15, 0.12];
        model.pre_conv_u_gain = [0.22, 0.18];
        model.pre_conv_hp_gain = [0.08, -0.06];
        model.active_fir_taps = 4;
        model.fir_l[0] = 0.28;
        model.fir_l[1] = -0.09;
        model.fir_r[0] = 0.25;
        model.fir_r[1] = -0.07;
        model.active_kautz_pairs = 4;
        model.kautz[0].r_low = 0.7;
        model.kautz[0].theta = 0.42;
        model.kautz[0].b_gamma = 0.6;
        model.kautz[0].c_re_l = 0.15;
        model.kautz[0].c_re_r = 0.14;
        for q in 0..10 {
            model.core_quads[q].adaa_drive = [1.3, 0.9, 1.1, 0.8];
            model.w_ro[q * 4][6] = 0.12;
            model.w_ro[q * 4][7] = 0.11;
            model.w_ro[q * 4][0] = 0.09;
            model.w_ro[q * 4][1] = 0.08;
        }
        model.tiles[0].w_odd_4x4[0][0] = 0.25;
        model.tiles[4].w_odd_4x4[0][0] = 0.22;
        model.tiles[14].w_odd_4x4[0][0] = 0.18;
        model.tiles[24].w_odd_4x4[0][0] = 0.15;
        snap_model_fp16(&mut model);

        let bin = encode_model_to_dnam_bin(
            &model,
            Pass5EmitConfig {
                stereo_out: true,
                single_input: false,
                ..Pass5EmitConfig::default()
            },
        )
        .unwrap();
        let view = DnamBinView::parse(&bin).unwrap();
        assert_vm_all_tiers_parity(&runner, &model, &view, &in_l, &in_r, sr, true);

        // Central-FD gradient parity for open-loop 2x at q_count = 6 across all stages.
        let gl: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.21).cos()).collect();
        let gr: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.17).sin()).collect();
        let buf = eval_model_pass2_audio(&runner, &model, &in_l, &in_r, 6).unwrap();
        let grads = assemble_pass2_gradients(
            &runner,
            &Pass2AdjInput {
                model: &model,
                in_l: &in_l,
                in_r: &in_r,
                buf: &buf,
                gl: &gl,
                gr: &gr,
                q_opt: 6,
                k_opt: 4,
            },
        )
        .unwrap();
        let eval_fn = |m: &SonaModelF64| -> f64 {
            let b = eval_model_pass2_audio(&runner, m, &in_l, &in_r, 6).unwrap();
            b.pred_l.iter().zip(&gl).map(|(x, g)| x * g).sum::<f64>()
                + b.pred_r.iter().zip(&gr).map(|(x, g)| x * g).sum::<f64>()
        };
        let eps = 1.0e-5_f64;
        type FdCheck = (&'static str, f64, fn(&mut SonaModelF64, f64));
        let checks: [FdCheck; 7] = [
            ("sense_vca_w[0]", grads.sensory.d_vca_w[0], |m, d| {
                m.sense_vca_w[0] += d
            }),
            ("op_n_pre_gamma_bc", grads.op_n_pre.d_gamma_bc, |m, d| {
                m.op_n_pre_gamma_bc += d
            }),
            (
                "phasor_freq_hz[1]",
                grads.crossbar.d_phasor_freq_hz[1],
                |m, d| m.phasor_freq_hz[1] += d,
            ),
            ("ro_pole_48k", grads.d_ro_pole_48k, |m, d| {
                m.ro_pole_48k += d
            }),
            ("w_ro[20][6]", grads.d_w_ro[20][6], |m, d| {
                m.w_ro[20][6] += d
            }),
            (
                "tiles[4].odd[0][0]",
                grads.tiles[4].w_odd_4x4[0][0],
                |m, d| m.tiles[4].w_odd_4x4[0][0] += d,
            ),
            (
                "core_quads[5].adaa[0]",
                grads.core_quads[5].adaa_drive[0],
                |m, d| m.core_quads[5].adaa_drive[0] += d,
            ),
        ];
        for (name, ana, mut_fn) in checks {
            let step_eps = if name.contains("tiles") {
                1.0e-3_f64
            } else {
                eps
            };
            let (mut mp, mut mm) = (model.clone(), model.clone());
            mut_fn(&mut mp, step_eps);
            mut_fn(&mut mm, -step_eps);
            let fd = (eval_fn(&mp) - eval_fn(&mm)) / (2.0 * step_eps);
            let tol = if name.contains("core_quads") || name.contains("sense_vca") {
                2.0e-2
            } else {
                1.0e-4
            };
            let scale = ana.abs().max(fd.abs()).max(1.0e-3);
            assert!(
                (ana - fd).abs() < tol * scale,
                "os2x {name}: ana={ana} fd={fd}"
            );
        }
    }

    #[test]
    fn test_front_svf_pre_bank_matches_sona_vm_and_central_fd_across_tiers_and_sample_rates() {
        let runner = TrainRunner::cpu();
        let n = 128_usize;
        let in_l: Vec<f64> = (0..n).map(|t| 0.38 * ((t as f64) * 0.09).sin()).collect();
        let in_r: Vec<f64> = (0..n).map(|t| 0.31 * ((t as f64) * 0.14).cos()).collect();

        for &sr in &[44_100.0_f64, 48_000.0, 96_000.0, 192_000.0] {
            let mut model = SonaModelF64::new(sr);
            model.sample_rate_hz = sr;
            model.sense_in_l = [0.55, -0.25, 0.2, 0.15];
            model.sense_in_r = [-0.2, 0.6, 0.15, -0.22];
            model.sense_vca_w = [1.0, -0.6, 0.4, 0.25];
            model.crossbar_op_gains = [0.45, 0.0];
            model.op_p_to_core[0] = [0.22, -0.14, 0.12, 0.08];
            model.op_p_to_core[4] = [-0.16, 0.20, 0.11, -0.07];
            model.op_p_to_core[8] = [0.18, 0.12, -0.15, 0.09];
            model.direct_s2_u_gain = [0.4, 0.35];
            for s in 0..3 {
                model.front_svf[s].front_svf_g = [0.35, 0.55, 0.85, 1.15];
                model.front_svf[s].front_svf_k = [0.45, 0.65, 0.80, 1.05];
                model.front_svf[s].front_c_lp = [0.30, -0.20, 0.15, 0.25];
                model.front_svf[s].front_c_bp = [-0.15, 0.25, -0.18, 0.22];
                model.front_svf[s].front_c_u = [0.40, 0.35, 0.28, 0.22];
            }
            for q in 0..10 {
                model.core_quads[q].adaa_drive = [1.2, 0.9, 1.05, 0.85];
                model.core_quads[q].tone_dir = [1.0; 4];
                for lane in 0..4 {
                    let row = q * 4 + lane;
                    model.w_ro[row][6] = 0.14;
                    model.w_ro[row][7] = 0.12;
                    model.w_ro[row][0] = 0.08;
                    model.w_ro[row][1] = 0.07;
                }
            }
            snap_model_fp16(&mut model);

            let bin = encode_model_to_dnam_bin(
                &model,
                Pass5EmitConfig {
                    stereo_out: true,
                    single_input: false,
                    ..Pass5EmitConfig::default()
                },
            )
            .unwrap();
            let view = DnamBinView::parse(&bin).unwrap();
            assert_vm_all_tiers_parity(&runner, &model, &view, &in_l, &in_r, sr, false);

            if (sr - 48_000.0).abs() < 1.0 || (sr - 96_000.0).abs() < 1.0 {
                let gl: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.19).cos()).collect();
                let gr: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.23).sin()).collect();
                let buf = eval_model_pass2_audio(&runner, &model, &in_l, &in_r, 10).unwrap();
                let grads = assemble_pass2_gradients(
                    &runner,
                    &Pass2AdjInput {
                        model: &model,
                        in_l: &in_l,
                        in_r: &in_r,
                        buf: &buf,
                        gl: &gl,
                        gr: &gr,
                        q_opt: 10,
                        k_opt: 4,
                    },
                )
                .unwrap();
                let eval_fn = |m: &SonaModelF64| -> f64 {
                    let b = eval_model_pass2_audio(&runner, m, &in_l, &in_r, 10).unwrap();
                    b.pred_l.iter().zip(&gl).map(|(x, g)| x * g).sum::<f64>()
                        + b.pred_r.iter().zip(&gr).map(|(x, g)| x * g).sum::<f64>()
                };
                let eps = 2.0e-3_f64;
                type FrontSvfFdCheck = (&'static str, f64, fn(&mut SonaModelF64, f64));
                let checks: [FrontSvfFdCheck; 5] = [
                    (
                        "front_svf[0].g[0]",
                        grads.front_svf[0].front_svf_g[0],
                        |m, d| {
                            m.front_svf[0].front_svf_g[0] += d;
                        },
                    ),
                    (
                        "front_svf[1].k[1]",
                        grads.front_svf[1].front_svf_k[1],
                        |m, d| {
                            m.front_svf[1].front_svf_k[1] += d;
                        },
                    ),
                    (
                        "front_svf[2].c_lp[0]",
                        grads.front_svf[2].front_c_lp[0],
                        |m, d| {
                            m.front_svf[2].front_c_lp[0] += d;
                        },
                    ),
                    (
                        "front_svf[2].c_bp[2]",
                        grads.front_svf[2].front_c_bp[2],
                        |m, d| {
                            m.front_svf[2].front_c_bp[2] += d;
                        },
                    ),
                    (
                        "front_svf[0].c_u[3]",
                        grads.front_svf[0].front_c_u[3],
                        |m, d| {
                            m.front_svf[0].front_c_u[3] += d;
                        },
                    ),
                ];
                for (name, ana, mut_fn) in checks {
                    let (mut mp, mut mm) = (model.clone(), model.clone());
                    mut_fn(&mut mp, eps);
                    mut_fn(&mut mm, -eps);
                    let fd = (eval_fn(&mp) - eval_fn(&mm)) / (2.0 * eps);
                    let scale = ana.abs().max(fd.abs()).max(1.0e-3);
                    assert!(
                        ana.abs() > 1.0e-5 && (ana - fd).abs() < 2.0e-2 * scale,
                        "sr={sr} {name}: ana={ana} fd={fd}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_eval_pass2_stem_group_and_grads_zero_ulp_parity() {
        let runner = TrainRunner::cpu();
        let mut model = SonaModelF64::new(48_000.0);
        model.active_fir_taps = 2;
        model.fir_l[0] = 0.5;
        model.fir_r[0] = 0.5;
        model.core_quads[0].adaa_drive = [1.1; 4];
        model.w_ro[0][0] = 0.2;
        model.w_ro[0][6] = 0.15;
        let n = 256_usize;
        let a: Vec<f64> = (0..n).map(|t| 0.2 * ((t as f64) * 0.05).sin()).collect();
        let b: Vec<f64> = (0..n).map(|t| 0.2 * ((t as f64) * 0.09).cos()).collect();
        let stems = [
            (a.as_slice(), b.as_slice(), a.as_slice(), b.as_slice()),
            (b.as_slice(), a.as_slice(), b.as_slice(), a.as_slice()),
        ];
        let (p_par, g_par) =
            eval_pass2_stem_group_and_grads(&runner, &model, &stems, 4, 2).unwrap();
        let (p_seq, g_seq) = {
            #[cfg(not(target_arch = "wasm32"))]
            let _guard = crate::cpu::core_and_adjoint::enter_parallel_tier();
            eval_pass2_stem_group_and_grads(&runner, &model, &stems, 4, 2).unwrap()
        };
        assert_eq!(
            (&p_par, &g_par.core_quads, &g_par.d_w_ro),
            (&p_seq, &g_seq.core_quads, &g_seq.d_w_ro)
        );
    }
}
