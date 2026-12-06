//! `16,384`-frame (`1x`, `32,768` at `2x`) streaming macro-capsule BPTT facade (`SPEC.md` §3.2)
//! unifying [`open_loop`] (`!CausalLoop`) and [`crate::solver::pass2_opt::causal_loop::chunk_state`]
//! (`CausalLoop == true`).

pub(in crate::solver::pass2_opt) mod core_chunk;
pub(in crate::solver::pass2_opt) mod kautz_chunk;
mod open_loop;

use crate::error::TrainError;
use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossBreakdown, UattLossWeights};
use crate::runner::TrainRunner;
use crate::solver::model::SonaModelF64;
use crate::solver::pass2_opt::causal_loop::{
    CausalLoopStreamingForward, assemble_causal_loop_adjoint_streaming,
    eval_causal_loop_forward_streaming, is_op_t_crossbar_coupled,
};
use crate::solver::pass2_opt::hybrid::windows::STREAMING_CHUNK_FRAMES;

use super::core_adj::Pass2FullGrads as Pass2ParamGrads;
use open_loop::{
    OpenLoopMacroForward, eval_open_loop_backward_streaming, eval_open_loop_forward_streaming,
};

/// Complete forward macro-capsule evaluation supporting decoupled multi-tier snapshot BPTT.
pub(crate) struct MacroCapsuleForward {
    pub pred_l: Vec<f64>,
    pub pred_r: Vec<f64>,
    causal_loop: Option<CausalLoopStreamingForward>,
    open_loop: Option<OpenLoopMacroForward>,
}

/// Evaluates forward audio across explicit `chunk_frames` (`% 256 == 0`) streaming chunks.
pub(crate) fn eval_macro_capsule_forward_streaming_with_chunk(
    runner: &TrainRunner,
    model: &SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
    active_quads: usize,
    chunk_frames: usize,
) -> Result<MacroCapsuleForward, TrainError> {
    let n = in_l.len().min(in_r.len());
    let q_count = active_quads.clamp(1, 10);
    let cf = chunk_frames.max(256);
    if is_op_t_crossbar_coupled(model, q_count) {
        let cl = eval_causal_loop_forward_streaming(model, &in_l[..n], &in_r[..n], q_count, cf);
        return Ok(MacroCapsuleForward {
            pred_l: cl.pred_l.clone(),
            pred_r: cl.pred_r.clone(),
            causal_loop: Some(cl),
            open_loop: None,
        });
    }
    let ol = eval_open_loop_forward_streaming(runner, model, &in_l[..n], &in_r[..n], q_count, cf)?;
    Ok(MacroCapsuleForward {
        pred_l: ol.pred_l.clone(),
        pred_r: ol.pred_r.clone(),
        causal_loop: None,
        open_loop: Some(ol),
    })
}

/// Canonical `16,384`-frame (`1x`) streaming macro forward pass (`SPEC.md` §3.2).
pub(crate) fn eval_macro_capsule_forward_streaming(
    runner: &TrainRunner,
    model: &SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
    active_quads: usize,
) -> Result<MacroCapsuleForward, TrainError> {
    eval_macro_capsule_forward_streaming_with_chunk(
        runner,
        model,
        in_l,
        in_r,
        active_quads,
        STREAMING_CHUNK_FRAMES,
    )
}

/// Runs exact streaming reverse-time macro BPTT from `(gl, gr)` over a [`MacroCapsuleForward`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_macro_capsule_backward_streaming(
    runner: &TrainRunner,
    model: &SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
    fwd: &MacroCapsuleForward,
    gl: &[f64],
    gr: &[f64],
    q_opt: usize,
    k_opt: usize,
) -> Result<Pass2ParamGrads, TrainError> {
    if let Some(ref cl) = fwd.causal_loop {
        return Ok(assemble_causal_loop_adjoint_streaming(
            model, in_l, in_r, cl, gl, gr,
        ));
    }
    let ol = fwd.open_loop.as_ref().expect("open_loop forward");
    eval_open_loop_backward_streaming(runner, model, in_l, in_r, ol, gl, gr, q_opt, k_opt)
}

/// Evaluates forward audio, single full-capsule `SharedUattLossEvaluator` loss + VJP, and
/// exact `16,384`-frame (`1x`) streaming macro-capsule BPTT (`SPEC.md` §3.2).
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub(crate) fn eval_macro_capsule_streaming_and_grad(
    runner: &TrainRunner,
    model: &SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
    loss_eval: &SharedUattLossEvaluator,
    weights: &UattLossWeights,
    q_opt: usize,
    k_opt: usize,
) -> Result<(UattLossBreakdown, Pass2ParamGrads), TrainError> {
    let fwd = eval_macro_capsule_forward_streaming(runner, model, in_l, in_r, q_opt)?;
    let n = fwd.pred_l.len().min(loss_eval.total_len());
    let mut gl = vec![0.0_f64; n];
    let mut gr = vec![0.0_f64; n];
    let bd = loss_eval.eval_and_adjoint(
        &fwd.pred_l[..n],
        &fwd.pred_r[..n],
        weights,
        Some(&mut gl),
        Some(&mut gr),
    )?;
    let grads = eval_macro_capsule_backward_streaming(
        runner, model, in_l, in_r, &fwd, &gl, &gr, q_opt, k_opt,
    )?;
    Ok((bd, grads))
}

#[cfg(test)]
mod tests {
    use super::super::super::super::model::{CoreQuadF64, TransportQuadF64};
    use super::super::{
        Pass2AdjInput, assemble_pass2_gradients, eval_model_pass2_audio_with_checkpoints,
    };
    use super::*;

    fn streaming_parity_model(sr_hz: f64, causal_loop: bool) -> SonaModelF64 {
        let mut m = SonaModelF64::new(sr_hz);
        m.sense_in_l = [0.55, -0.30, 0.22, 0.14];
        m.sense_in_r = [-0.22, 0.62, 0.18, -0.25];
        m.sense_vca_w = [1.1, -0.75, 0.5, 0.35];
        m.crossbar_op_gains = [0.6, if causal_loop { 0.45 } else { 0.0 }];
        m.phasor_freq_hz = [110.0, -230.0, 410.0, -780.0];
        m.phasor_stereo_phase = [0.2, -0.3, 0.15, -0.1];
        m.carrier_basis_w[0] = [0.4, -0.25, 0.18, 0.12];
        m.op_p_to_core[0] = [0.25, -0.15, 0.1, 0.08];
        m.phasor_to_core[0] = [0.22, 0.15, -0.12, 0.1];
        if causal_loop {
            m.opt_to_lr[0] = [0.32, -0.18];
        }
        m.op_n_pre_gamma_bc = 0.42;
        m.op_n_pre_zoh_hold_depth = 0.25;
        m.op_n_pre_beta_q = 2.0;
        m.ro_pole_48k = 0.90;
        m.direct_s2_u_gain = [0.48, 0.43];
        m.direct_s2_hp_gain = [0.14, 0.11];
        m.pre_conv_u_gain = [0.24, 0.19];
        m.pre_conv_hp_gain = [0.09, -0.07];
        m.active_fir_taps = 4;
        m.fir_l[..4].copy_from_slice(&[0.25, -0.08, 0.04, -0.02]);
        m.fir_r[..4].copy_from_slice(&[0.22, -0.06, 0.03, -0.015]);
        m.active_kautz_pairs = 2;
        m.kautz[0].r_low = 0.72;
        m.kautz[0].theta = 0.42;
        m.kautz[0].b_gamma = 0.55;
        m.kautz[0].c_re_l = 0.16;
        m.kautz[0].c_re_r = 0.14;
        m.kautz[1].r_low = 0.85;
        m.kautz[1].theta = 0.88;
        m.kautz[1].b_gamma = 0.35;
        m.kautz[1].c_im_l = 0.12;
        m.kautz[1].c_im_r = -0.10;
        if causal_loop {
            m.transport_quads[0] = TransportQuadF64 {
                delay_samples: [7.4, 11.2, 15.8, 21.3],
                g_loop: 0.48,
                r_dc: 0.992,
                damp_pole: 0.35,
                input_gains: [0.35, -0.25, 0.28, -0.22],
                wet_tap_l: [0.45, 0.18, -0.22, 0.12],
                wet_tap_r: [0.14, -0.40, 0.20, 0.28],
                scat_psi: 0.22,
                ..TransportQuadF64::default()
            };
        }
        for q in 0..6 {
            m.core_quads[q] = CoreQuadF64 {
                adaa_drive: [1.25, 0.95, 1.1, 0.85],
                lru_kappa: [0.15; 4],
                sag_depth: [0.22; 4],
                ..CoreQuadF64::default()
            };
            m.w_ro[q * 4][6] = 0.12;
            m.w_ro[q * 4][7] = 0.11;
            m.w_ro[q * 4][0] = 0.08;
            m.w_ro[q * 4][1] = 0.07;
        }
        m.tiles[0].w_odd_4x4[0][0] = 0.22;
        m.tiles[4].w_odd_4x4[0][0] = 0.18;
        m
    }

    fn assert_grads_rel_close(label: &str, mono: &Pass2ParamGrads, st: &Pass2ParamGrads) {
        let pairs: [(&str, f64, f64); 10] = [
            ("d_ro_pole_48k", mono.d_ro_pole_48k, st.d_ro_pole_48k),
            (
                "d_direct_s2_u[0]",
                mono.d_direct_s2_u[0],
                st.d_direct_s2_u[0],
            ),
            ("d_pre_conv_u[1]", mono.d_pre_conv_u[1], st.d_pre_conv_u[1]),
            (
                "d_op_n_pre.gamma",
                mono.op_n_pre.d_gamma_bc,
                st.op_n_pre.d_gamma_bc,
            ),
            (
                "d_sensory.vca[0]",
                mono.sensory.d_vca_w[0],
                st.sensory.d_vca_w[0],
            ),
            (
                "d_core[0].adaa[0]",
                mono.core_quads[0].adaa_drive[0],
                st.core_quads[0].adaa_drive[0],
            ),
            (
                "d_core[4].svf_g[0]",
                mono.core_quads[4].svf_g[0],
                st.core_quads[4].svf_g[0],
            ),
            (
                "d_tile[0].odd[0][0]",
                mono.tiles[0].w_odd_4x4[0][0],
                st.tiles[0].w_odd_4x4[0][0],
            ),
            ("d_kautz[0][0]", mono.d_kautz[0][0], st.d_kautz[0][0]),
            (
                "d_crossbar.op0",
                mono.crossbar.d_crossbar_op_gains[0],
                st.crossbar.d_crossbar_op_gains[0],
            ),
        ];
        for (name, a, b) in pairs {
            let err = (a - b).abs();
            let scale = a.abs().max(b.abs()).max(1.0e-12);
            assert!(
                err <= 1.0e-12 * scale,
                "{label} {name}: mono={a:.12e} stream={b:.12e} rel={:.3e}",
                err / scale
            );
        }
    }

    #[test]
    fn test_streaming_macro_bptt_matches_monolithic_os2x_and_causal_loop_below_1e12() {
        let runner = TrainRunner::cpu();
        for &(sr, causal_loop) in &[
            (200_000.0_f64, false),
            (48_000.0_f64, false),
            (200_000.0_f64, true),
            (48_000.0_f64, true),
        ] {
            let n = 1_300_usize;
            let chunk = 512_usize;
            let q_opt = 6_usize;
            let model = streaming_parity_model(sr, causal_loop);
            let in_l: Vec<f64> = (0..n).map(|t| 0.35 * ((t as f64) * 0.083).sin()).collect();
            let in_r: Vec<f64> = (0..n).map(|t| -0.29 * ((t as f64) * 0.117).cos()).collect();
            let gl: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.19).cos()).collect();
            let gr: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.13).sin()).collect();

            let mono_fwd =
                eval_model_pass2_audio_with_checkpoints(&runner, &model, &in_l, &in_r, q_opt, true)
                    .unwrap();
            let mono_grads = assemble_pass2_gradients(
                &runner,
                &Pass2AdjInput {
                    model: &model,
                    in_l: &in_l,
                    in_r: &in_r,
                    buf: &mono_fwd,
                    gl: &gl,
                    gr: &gr,
                    q_opt,
                    k_opt: 2,
                },
            )
            .unwrap();

            let st_fwd = eval_macro_capsule_forward_streaming_with_chunk(
                &runner, &model, &in_l, &in_r, q_opt, chunk,
            )
            .unwrap();
            let st_grads = eval_macro_capsule_backward_streaming(
                &runner, &model, &in_l, &in_r, &st_fwd, &gl, &gr, q_opt, 2,
            )
            .unwrap();

            let max_pred_err = mono_fwd
                .pred_l
                .iter()
                .zip(&st_fwd.pred_l)
                .chain(mono_fwd.pred_r.iter().zip(&st_fwd.pred_r))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_pred_err < 1.0e-12,
                "sr={sr} cl={causal_loop}: err={max_pred_err:.3e}"
            );
            assert_grads_rel_close(
                if causal_loop { "cl" } else { "ol" },
                &mono_grads,
                &st_grads,
            );
        }

        // Canonical 16,384-frame streaming chunk boundary (`n = 20_000 > STREAMING_CHUNK_FRAMES`).
        let n_macro = 20_000_usize;
        let model = streaming_parity_model(48_000.0, false);
        let in_l: Vec<f64> = (0..n_macro)
            .map(|t| 0.31 * ((t as f64) * 0.05).sin())
            .collect();
        let in_r: Vec<f64> = (0..n_macro)
            .map(|t| -0.27 * ((t as f64) * 0.07).cos())
            .collect();
        let gl: Vec<f64> = (0..n_macro).map(|t| ((t as f64) * 0.11).cos()).collect();
        let gr: Vec<f64> = (0..n_macro).map(|t| ((t as f64) * 0.13).sin()).collect();
        let mono_fwd =
            eval_model_pass2_audio_with_checkpoints(&runner, &model, &in_l, &in_r, 6, true)
                .unwrap();
        let mono_grads = assemble_pass2_gradients(
            &runner,
            &Pass2AdjInput {
                model: &model,
                in_l: &in_l,
                in_r: &in_r,
                buf: &mono_fwd,
                gl: &gl,
                gr: &gr,
                q_opt: 6,
                k_opt: 2,
            },
        )
        .unwrap();
        let st_fwd =
            eval_macro_capsule_forward_streaming(&runner, &model, &in_l, &in_r, 6).unwrap();
        let st_grads = eval_macro_capsule_backward_streaming(
            &runner, &model, &in_l, &in_r, &st_fwd, &gl, &gr, 6, 2,
        )
        .unwrap();
        assert_grads_rel_close("16384_macro_ol", &mono_grads, &st_grads);
    }
}
