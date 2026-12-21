//! `0.000`-sample-aligned `Strip 0` `S_3` 4-lane virtual-internal-wave extractor and exact
//! `DECIM47_LIVE` (`m_core == 2`) / `SHARP3` (`m_core == 1`) reverse-mode BPTT adjoint injector
//! for `Tier::Lite` wave-splitting homotopy (`ADR-0030`, `ref[train.pipeline.backbone-trajectory-opt]`).

use crate::error::TrainError;
use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::op_t_quad::adjoint::OpTQuadReverseState;
use crate::solver::pooled::op_t_quad::forward::{OpTQuadChunkCheckpoint, OpTQuadStepState};

use super::super::hb31::{Hb31DownStateF64, Sharp3StateF64};
use super::super::t_refl_bptt::{
    TReflChunkTapeF64, TReflReverseCarryF64, pullback_t_refl_chunk_f64,
};
use super::super::{SonaV5EvalConfig, SonaV5EvalGrads, SonaV5EvalState};
use super::frame_step::{
    step_host_frame_forward, step_host_frame_reverse_core_and_front_with_s3,
    step_host_frame_reverse_post_sum,
};
use super::{ResolvedEvalPlan, SonaV5BpttOutput};

/// Extracts `Strip 0`'s 4-lane stereo `S_3` outputs (`tape.l_in[4]`) passed through the exact
/// `DECIM47_LIVE` (`m_core == 2`) or `SHARP3` (`m_core == 1`) output filter so each lane is
/// aligned `0.000` samples with the `1x` host output `Y_c` across `44.1..384 kHz`.
pub(crate) fn eval_v5_lite_s3_aligned_lanes(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    cfg: &SonaV5EvalConfig,
) -> Result<[[Vec<f64>; 4]; 2], TrainError> {
    let n = in_l.len();
    if in_r.len() != n {
        return Err(TrainError::InvalidDimensions {
            context: "eval_v5_lite_s3_aligned_lanes",
            expected: n,
            actual: in_r.len(),
        });
    }
    let plan = ResolvedEvalPlan::build(model, cfg, in_l, in_r);
    let mut state = SonaV5EvalState {
        pooled_p: plan.p_params.initial_state(),
        ..SonaV5EvalState::default()
    };
    let mut op_t_fwd = plan.init_op_t_bank(model, n, cfg.sample_rate_hz.max(44_100.0), false);
    let mut decim_lanes = [Hb31DownStateF64::default(); 4];
    let mut sharp_lanes = [Sharp3StateF64::default(); 4];
    let mut lanes: [[Vec<f64>; 4]; 2] =
        core::array::from_fn(|_| core::array::from_fn(|_| vec![0.0_f64; n]));

    for t in 0..n {
        let (_, _, tape_opt) = step_host_frame_forward(
            t,
            in_l[t],
            in_r[t],
            model,
            cfg,
            &plan,
            &mut state,
            &mut op_t_fwd,
            true,
        );
        let tape = tape_opt.expect("recorded strip0 tape");
        let s3_sub0 = tape.strip0_s3_sub_out(0);
        let s3_sub1 = if plan.m_core == 2 {
            tape.strip0_s3_sub_out(1)
        } else {
            [[0.0; 4]; 2]
        };
        for l in 0..4 {
            let sub0_lr = if plan.mono_4lane {
                [s3_sub0[0][l], s3_sub0[0][l]]
            } else {
                [s3_sub0[0][l], s3_sub0[1][l]]
            };
            let sub1_lr = if plan.mono_4lane {
                [s3_sub1[0][l], s3_sub1[0][l]]
            } else {
                [s3_sub1[0][l], s3_sub1[1][l]]
            };
            let y_lr = if plan.m_core == 2 {
                decim_lanes[l].step_stereo_with_table(sub0_lr, sub1_lr, plan.decim47_table)
            } else {
                sharp_lanes[l].step_stereo(sub0_lr, plan.sharp3_table)
            };
            lanes[0][l][t] = y_lr[0];
            lanes[1][l][t] = y_lr[1];
        }
    }
    Ok(lanes)
}

#[derive(Clone)]
struct S3ChunkCkpt {
    eval_state: SonaV5EvalState,
    op_t_ckpts: [Option<OpTQuadChunkCheckpoint>; 4],
}

/// Evaluates streamed chunked-BPTT on `Tier::Lite` combining the primary output adjoint
/// `(adj_out_l, adj_out_r)` with an auxiliary `0.000`-sample-aligned `1x` `S_3` virtual-wave
/// adjoint `adj_s3_1x_lanes` (`[ch][lane][n]`), pulling `adj_s3_1x_lanes` backwards through the
/// exact `DECIM47_LIVE` (`m_core == 2`) / `SHARP3` (`m_core == 1`) adjoint into `Strip 0`'s `S_3`
/// output in one pass.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_v5_lite_bptt_with_s3_adjoint(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    adj_out_l: &[f64],
    adj_out_r: &[f64],
    adj_s3_1x_lanes: &[[Vec<f64>; 4]; 2],
    cfg: &SonaV5EvalConfig,
) -> Result<SonaV5BpttOutput, TrainError> {
    let n = in_l.len();
    if in_r.len() != n || adj_out_l.len() != n || adj_out_r.len() != n {
        return Err(TrainError::InvalidDimensions {
            context: "eval_v5_lite_bptt_with_s3_adjoint",
            expected: n,
            actual: in_r.len().min(adj_out_l.len()).min(adj_out_r.len()),
        });
    }
    let plan = ResolvedEvalPlan::build(model, cfg, in_l, in_r);
    if n == 0 {
        return Ok(SonaV5BpttOutput {
            out_l: Vec::new(),
            out_r: Vec::new(),
            grads: SonaV5EvalGrads::zero(),
            final_state: SonaV5EvalState::default(),
            num_chunks: 0,
            used_mono_4lane: plan.mono_4lane,
        });
    }

    let sr = cfg.sample_rate_hz.max(44_100.0);
    #[cfg(target_arch = "wasm32")]
    let chunk_sz = cfg
        .chunk_frames
        .clamp(1, super::super::SONA_V5_CHUNK_BPTT_FRAMES_WASM);
    #[cfg(not(target_arch = "wasm32"))]
    let chunk_sz = cfg.chunk_frames.max(1);
    let num_chunks = n.div_ceil(chunk_sz);

    let mut state = SonaV5EvalState {
        pooled_p: plan.p_params.initial_state(),
        ..SonaV5EvalState::default()
    };
    let mut op_t_fwd = plan.init_op_t_bank(model, n, sr, false);
    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];
    let mut checkpoints = Vec::with_capacity(num_chunks);

    for c in 0..num_chunks {
        let start = c * chunk_sz;
        let end = (start + chunk_sz).min(n);
        checkpoints.push(S3ChunkCkpt {
            eval_state: state.clone(),
            op_t_ckpts: core::array::from_fn(|q| {
                op_t_fwd[q]
                    .as_ref()
                    .map(OpTQuadStepState::capture_checkpoint)
            }),
        });
        for t in start..end {
            let (y, _, _) = step_host_frame_forward(
                t,
                in_l[t],
                in_r[t],
                model,
                cfg,
                &plan,
                &mut state,
                &mut op_t_fwd,
                false,
            );
            out_l[t] = y[0];
            out_r[t] = y[1];
        }
    }
    let final_state = state;

    let mut op_t_rev: [Option<OpTQuadReverseState>; 4] =
        core::array::from_fn(|q| op_t_fwd[q].as_ref().map(|_| OpTQuadReverseState::new(n)));
    let mut adj_state = SonaV5EvalState::default();
    let mut adj_decim_lanes = [Hb31DownStateF64::default(); 4];
    let mut adj_sharp_lanes = [Sharp3StateF64::default(); 4];
    let mut t_refl_carry = TReflReverseCarryF64::default();
    let mut grads = SonaV5EvalGrads::zero();

    for c in (0..num_chunks).rev() {
        let start = c * chunk_sz;
        let end = (start + chunk_sz).min(n);
        let chunk_len = end - start;
        let ckpt = &checkpoints[c];
        let mut replay_state = ckpt.eval_state.clone();
        for q in 0..plan.active_quads {
            if let (Some(fw), Some(oc)) = (op_t_fwd[q].as_mut(), ckpt.op_t_ckpts[q].as_ref()) {
                fw.restore_for_chunk_replay(oc, chunk_len);
            }
        }
        let mut t_refl_tape = TReflChunkTapeF64::begin_chunk(
            &model.t_reflections[..],
            plan.n_refl,
            sr,
            &replay_state.t_refl,
            chunk_len,
        );
        let mut chunk_tapes = Vec::with_capacity(chunk_len);
        for t in start..end {
            let (_, y_strips, tape) = step_host_frame_forward(
                t,
                in_l[t],
                in_r[t],
                model,
                cfg,
                &plan,
                &mut replay_state,
                &mut op_t_fwd,
                true,
            );
            t_refl_tape.push_frame(y_strips);
            chunk_tapes.push(tape.expect("chunk tape recorded"));
        }

        let mut adj_sum_pre_q = vec![[0.0_f64; 2]; chunk_len];
        let mut adj_refl = vec![[0.0_f64; 2]; chunk_len];
        for local_i in (0..chunk_len).rev() {
            let t = start + local_i;
            let (asum, arefl) = step_host_frame_reverse_post_sum(
                [adj_out_l[t], adj_out_r[t]],
                model,
                cfg,
                &plan,
                &chunk_tapes[local_i],
                &mut adj_state,
                &mut t_refl_carry,
                &mut grads,
            );
            adj_sum_pre_q[local_i] = asum;
            adj_refl[local_i] = arefl;
        }
        let mut adj_y_strips = adj_sum_pre_q.clone();
        pullback_t_refl_chunk_f64(
            &model.t_reflections[..],
            &t_refl_tape,
            &adj_refl,
            &mut adj_y_strips,
            &mut t_refl_carry,
            &mut grads.t_reflections,
        );

        for local_i in (0..chunk_len).rev() {
            let t = start + local_i;
            let mut adj_s3_subs = [[[0.0_f64; 4]; 2]; 2];
            for l in 0..4 {
                let adj_1x = [adj_s3_1x_lanes[0][l][t], adj_s3_1x_lanes[1][l][t]];
                if plan.m_core == 2 {
                    let (a0, a1) = Hb31DownStateF64::step_stereo_adj_with_table(
                        &mut adj_decim_lanes[l],
                        adj_1x,
                        plan.decim47_table,
                    );
                    adj_s3_subs[0][0][l] = a0[0];
                    adj_s3_subs[0][1][l] = a0[1];
                    adj_s3_subs[1][0][l] = a1[0];
                    adj_s3_subs[1][1][l] = a1[1];
                } else {
                    let a0 = Sharp3StateF64::step_stereo_adj(
                        &mut adj_sharp_lanes[l],
                        adj_1x,
                        plan.sharp3_table,
                    );
                    adj_s3_subs[0][0][l] = a0[0];
                    adj_s3_subs[0][1][l] = a0[1];
                }
            }
            step_host_frame_reverse_core_and_front_with_s3(
                t,
                adj_sum_pre_q[local_i],
                adj_y_strips[local_i],
                Some(&adj_s3_subs),
                model,
                cfg,
                &plan,
                &chunk_tapes[local_i],
                &op_t_fwd,
                &mut op_t_rev,
                &mut adj_state,
                &mut grads,
            );
        }
    }

    for q in 0..plan.active_quads {
        if let (Some(fw), Some(rv)) = (op_t_fwd[q].as_ref(), op_t_rev[q].take()) {
            grads.transport_quads[q] = rv.finalize(fw);
        }
    }

    Ok(SonaV5BpttOutput {
        out_l,
        out_r,
        grads,
        final_state,
        num_chunks,
        used_mono_4lane: plan.mono_4lane,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;
    use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT};

    use super::*;

    #[test]
    fn test_s3_aligned_lanes_and_adjoint_match_central_fd_live2x_and_sharp3_1x() {
        let sr = 48_000.0;
        let n = 256_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.45 * (TAU * 230.0 * t).sin() + 0.25 * (TAU * 1_110.0 * t).cos()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.40 * (TAU * 310.0 * t).cos() - 0.22 * (TAU * 1_490.0 * t).sin()
            })
            .collect();

        for (os, flags) in [
            (2_u16, DNBN_FLAG_STEREO_OUT),
            (1_u16, DNBN_FLAG_SINGLE_INPUT),
        ] {
            let (dl, dr) = if flags == DNBN_FLAG_SINGLE_INPUT {
                (&in_l, &in_l)
            } else {
                (&in_l, &in_r)
            };
            let mut model = SonaV5ModelF64::new(sr);
            model.oversample_factor = os;
            model.header_flags = flags;
            model.strips[0].w_in_mid = [0.8, 0.6, 0.5, 0.4];
            model.strips[0].w_in_side = if flags == DNBN_FLAG_SINGLE_INPUT {
                [0.0; 4]
            } else {
                [0.2, -0.15, 0.12, -0.1]
            };
            model.strips[0].stages_l[0].log2_fc_hz = [7.5, 8.8, 10.1, 11.4];
            model.strips[0].stages_s[0].drive = [2.2, 1.8, 2.7, 1.5];
            model.strips[0].stages_s[0].lin_mix = [0.15; 4];
            model.strips[0].stages_s[3].drive = [1.6, 2.1, 1.3, 1.9];
            model.strips[0].stages_s[3].lin_mix = [0.2; 4];

            let eval_cfg = SonaV5EvalConfig {
                tier: Tier::Lite,
                sample_rate_hz: sr,
                oversample_factor: os,
                ..SonaV5EvalConfig::default()
            };

            let lanes0 = eval_v5_lite_s3_aligned_lanes(&model, dl, dr, &eval_cfg).unwrap();
            let weights: [[f64; 4]; 2] = [[0.4, -0.3, 0.25, 0.15], [-0.2, 0.35, -0.15, 0.3]];
            let eval_obj = |m: &SonaV5ModelF64| -> f64 {
                let lanes = eval_v5_lite_s3_aligned_lanes(m, dl, dr, &eval_cfg).unwrap();
                let mut loss = 0.0_f64;
                for t in 32..n {
                    for ch in 0..2 {
                        let mut v = 0.0_f64;
                        for l in 0..4 {
                            v += weights[ch][l] * lanes[ch][l][t];
                        }
                        loss += 0.5 * v * v;
                    }
                }
                loss
            };

            let mut adj_lanes: [[Vec<f64>; 4]; 2] =
                core::array::from_fn(|_| core::array::from_fn(|_| vec![0.0_f64; n]));
            for t in 32..n {
                for ch in 0..2 {
                    let mut v = 0.0_f64;
                    for l in 0..4 {
                        v += weights[ch][l] * lanes0[ch][l][t];
                    }
                    for l in 0..4 {
                        adj_lanes[ch][l][t] = v * weights[ch][l];
                    }
                }
            }
            let zero_adj = vec![0.0_f64; n];
            let bptt = eval_v5_lite_bptt_with_s3_adjoint(
                &model, dl, dr, &zero_adj, &zero_adj, &adj_lanes, &eval_cfg,
            )
            .unwrap();

            let eps = 1.0e-6_f64;
            for (name, ana, mutate) in [
                (
                    "L0.log2_fc[0]",
                    bptt.grads.strips[0].stages_l[0].log2_fc_hz[0],
                    (|m: &mut SonaV5ModelF64, d: f64| m.strips[0].stages_l[0].log2_fc_hz[0] += d)
                        as fn(&mut SonaV5ModelF64, f64),
                ),
                (
                    "S0.drive[0]",
                    bptt.grads.strips[0].stages_s[0].drive[0],
                    |m, d| m.strips[0].stages_s[0].drive[0] += d,
                ),
                (
                    "S3.drive[1]",
                    bptt.grads.strips[0].stages_s[3].drive[1],
                    |m, d| m.strips[0].stages_s[3].drive[1] += d,
                ),
            ] {
                let mut mp = model.clone();
                let mut mm = model.clone();
                mutate(&mut mp, eps);
                mutate(&mut mm, -eps);
                let fd = (eval_obj(&mp) - eval_obj(&mm)) / (2.0 * eps);
                let rel = (ana - fd).abs() / ana.abs().max(fd.abs()).max(1.0e-7);
                assert!(
                    rel < 1.0e-7,
                    "os={os} flags={flags} S3 adjoint FD mismatch on {name}: ana={ana:.10e} fd={fd:.10e} rel={rel:.3e}"
                );
            }
        }
    }
}
