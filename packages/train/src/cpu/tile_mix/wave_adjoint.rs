//! Deterministic CPU reference for wave-batched reverse BPTT (`Waves 3..=0` +
//! `tile_mix(1,2,3)` + optional `FrontSvfPreBank` adjoint) with chunk-boundary continuity
//! (`ref[train.pipeline.webgpu-scans-and-ozaki]`).

use dnam_kernels::SONA_V4_FRONT_SVF_SLOTS;

use crate::cpu::core_and_adjoint::run_adjoint_scan_wave_into;
use crate::error::TrainError;
use crate::gpu::abi::{
    AdjointScanUniforms, BLOCK_IDX_DIRECT_LINEAR, CORE_INPUT_VEC4_STRIDE,
    EXIT_ADJ_BOUNDARY_VEC4_STRIDE, FEATURE_VEC4_STRIDE, QUAD_PARAMS_VEC4_STRIDE,
    TILE_CKPT_VEC4_STRIDE, TILE_DESC_VEC4_STRIDE, TILE_FRAMES, TILE_MIX_DIR_PULLBACK,
    TILE_WEIGHT_GRAD_FLOATS, TileMixUniforms, block_quad_count,
};
use crate::runner::types::{
    AdjointScanInput, WaveCoreAdjointInput, WaveCoreAdjointOutput, front_svf_count_for_quads,
};

use super::direct_ops::{
    compute_tile_partial_weight_grads_into, compute_tile_weight_grads_direct,
    run_tile_mix_pullback_in_place,
};

fn build_entry_adj_carry(returned: &[[f32; 4]], count: usize) -> Vec<[f32; 4]> {
    const HALF: usize = EXIT_ADJ_BOUNDARY_VEC4_STRIDE / 2;
    let mut out = vec![[0.0_f32; 4]; count * EXIT_ADJ_BOUNDARY_VEC4_STRIDE];
    for qw in 0..count {
        let base = qw * EXIT_ADJ_BOUNDARY_VEC4_STRIDE;
        out[base..base + HALF].copy_from_slice(&returned[base + HALF..base + 2 * HALF]);
    }
    out
}

/// Deterministic CPU reference matching [`WaveCoreAdjointInput`] (`Waves 3..=0` + `tile_mix(1,2,3)` + optional `FrontSvfPreBank`).
pub fn run_wave_core_adjoint_cpu(
    input: &WaveCoreAdjointInput<'_>,
) -> Result<WaveCoreAdjointOutput, TrainError> {
    let num_frames = input.num_frames;
    let num_quads = input.num_quads;
    let num_stems = input.num_stems;
    let active_tiles = input.active_tiles;
    if num_frames == 0 || num_stems == 0 || !(1..=10).contains(&num_quads) {
        return Err(TrainError::InvalidDimensions {
            context: "run_wave_core_adjoint_cpu",
            expected: 1,
            actual: 0,
        });
    }
    let total_q = num_stems * num_quads;
    let num_tiles = num_frames.div_ceil(TILE_FRAMES);
    let need_in = total_q * num_frames * CORE_INPUT_VEC4_STRIDE;
    let need_params = total_q * QUAD_PARAMS_VEC4_STRIDE;
    let need_ckpt = total_q * num_tiles * TILE_CKPT_VEC4_STRIDE;
    let need_feat = total_q * num_frames * FEATURE_VEC4_STRIDE;
    let need_desc = active_tiles * TILE_DESC_VEC4_STRIDE;
    if input.core_inputs.len() < need_in
        || input.quad_params.len() < need_params
        || input.tile_checkpoints.len() < need_ckpt
        || input.d_loss_d_features.len() < need_feat
        || input.feature_outputs.len() < need_feat
    {
        return Err(TrainError::InvalidDimensions {
            context: "run_wave_core_adjoint_cpu(buffers)",
            expected: need_feat,
            actual: input.feature_outputs.len(),
        });
    }
    if input.tile_descriptors.len() < need_desc {
        return Err(TrainError::InvalidDimensions {
            context: "run_wave_core_adjoint_cpu(tile_descriptors)",
            expected: need_desc,
            actual: input.tile_descriptors.len(),
        });
    }

    let num_front = front_svf_count_for_quads(num_quads).min(3);
    let total_front = num_stems * num_front;
    if let Some(fp) = input.front_svf_params {
        let need_fp = total_front * QUAD_PARAMS_VEC4_STRIDE;
        let need_fin = total_front * num_frames * CORE_INPUT_VEC4_STRIDE;
        let need_fckpt = total_front * num_tiles * TILE_CKPT_VEC4_STRIDE;
        let need_ffeat = total_front * num_frames * FEATURE_VEC4_STRIDE;
        let f_in = input
            .front_svf_inputs
            .ok_or(TrainError::InvalidDimensions {
                context: "run_wave_core_adjoint_cpu(front_svf_inputs)",
                expected: need_fin,
                actual: 0,
            })?;
        let f_ckpt = input
            .front_svf_checkpoints
            .ok_or(TrainError::InvalidDimensions {
                context: "run_wave_core_adjoint_cpu(front_svf_checkpoints)",
                expected: need_fckpt,
                actual: 0,
            })?;
        let f_feat = input
            .front_svf_outputs
            .ok_or(TrainError::InvalidDimensions {
                context: "run_wave_core_adjoint_cpu(front_svf_outputs)",
                expected: need_ffeat,
                actual: 0,
            })?;
        if fp.len() < need_fp
            || f_in.len() < need_fin
            || f_ckpt.len() < need_fckpt
            || f_feat.len() < need_ffeat
        {
            return Err(TrainError::InvalidDimensions {
                context: "run_wave_core_adjoint_cpu(front_svf_buffers)",
                expected: need_ffeat,
                actual: f_feat.len(),
            });
        }
        if input.has_next
            && let Some(fe) = input.front_exit_adj
            && fe.len() < total_front * EXIT_ADJ_BOUNDARY_VEC4_STRIDE
        {
            return Err(TrainError::InvalidDimensions {
                context: "run_wave_core_adjoint_cpu(front_exit_adj)",
                expected: total_front * EXIT_ADJ_BOUNDARY_VEC4_STRIDE,
                actual: fe.len(),
            });
        }
    }
    if input.has_next
        && let Some(we) = input.wave_exit_adj
    {
        for (b, slice) in we.iter().enumerate() {
            let need_we =
                num_stems * block_quad_count(b, num_quads) * EXIT_ADJ_BOUNDARY_VEC4_STRIDE;
            if slice.len() < need_we {
                return Err(TrainError::InvalidDimensions {
                    context: "run_wave_core_adjoint_cpu(wave_exit_adj)",
                    expected: need_we,
                    actual: slice.len(),
                });
            }
        }
    }

    let mut cur_dlf = input.d_loss_d_features[..need_feat].to_vec();
    let mut out_du = vec![[0.0_f32; 4]; need_in];
    let mut out_pgrad = vec![[0.0_f32; 4]; total_q * num_tiles * QUAD_PARAMS_VEC4_STRIDE];
    let mut wave_entry_adj: [Vec<[f32; 4]>; 4] = Default::default();
    let mut entry_adj_buf = vec![[0.0_f32; 4]; num_stems * 3 * EXIT_ADJ_BOUNDARY_VEC4_STRIDE];

    for block_idx in (0..4_u32).rev() {
        let wg_x = block_quad_count(block_idx as usize, num_quads);
        if wg_x == 0 {
            continue;
        }
        if block_idx < 3 && active_tiles > 0 {
            run_tile_mix_pullback_in_place(
                &TileMixUniforms {
                    num_frames: num_frames as u32,
                    num_tiles: num_tiles as u32,
                    num_active_tiles: active_tiles as u32,
                    dir_mode: TILE_MIX_DIR_PULLBACK,
                    num_stems: num_stems as u32,
                    block_wave: block_idx,
                    num_quads: num_quads as u32,
                    _pad1: 0,
                },
                &out_du,
                input.tile_descriptors,
                &mut cur_dlf,
            )?;
        }
        let exit_len = num_stems * wg_x * EXIT_ADJ_BOUNDARY_VEC4_STRIDE;
        let exit_seed = if input.has_next {
            input.wave_exit_adj.map(|we| we[block_idx as usize])
        } else {
            None
        };
        run_adjoint_scan_wave_into(
            &AdjointScanInput {
                uniforms: AdjointScanUniforms {
                    num_frames: num_frames as u32,
                    num_tiles: num_tiles as u32,
                    num_quads: num_quads as u32,
                    num_stems: num_stems as u32,
                    pass_mode: 2,
                    soft_rect_eps: input.soft_rect_eps,
                    tiny_crossing_eps: input.tiny_crossing_eps,
                    block_idx,
                },
                core_inputs: input.core_inputs,
                quad_params: input.quad_params,
                tile_checkpoints: input.tile_checkpoints,
                d_loss_d_features: &cur_dlf,
                feature_outputs: input.feature_outputs,
                exit_adj_boundary: exit_seed,
            },
            &mut out_du,
            &mut out_pgrad,
            &mut entry_adj_buf[..exit_len],
        )?;
        if input.has_prev {
            wave_entry_adj[block_idx as usize] =
                build_entry_adj_carry(&entry_adj_buf[..exit_len], num_stems * wg_x);
        }
    }

    let (tile_weight_grads, tile_weight_partials) = if active_tiles > 0 {
        if input.deferred_tile_partials {
            let mut partials =
                vec![0.0_f32; num_stems * active_tiles * num_tiles * TILE_WEIGHT_GRAD_FLOATS];
            compute_tile_partial_weight_grads_into(
                num_frames,
                num_tiles,
                active_tiles,
                num_stems,
                num_quads,
                &out_du,
                input.tile_descriptors,
                input.feature_outputs,
                &mut partials,
                0,
                num_tiles,
                0,
            );
            (Vec::new(), partials)
        } else {
            let tw = compute_tile_weight_grads_direct(
                num_frames,
                num_tiles,
                active_tiles,
                num_stems,
                num_quads,
                &out_du,
                input.tile_descriptors,
                input.feature_outputs,
            );
            (tw, Vec::new())
        }
    } else {
        (Vec::new(), Vec::new())
    };

    let (front_d_loss_d_inputs, front_param_grads, front_entry_adj) = if let Some(f_params) =
        input.front_svf_params
    {
        let mut d_front_feats = vec![[0.0_f32; 4]; total_front * num_frames * FEATURE_VEC4_STRIDE];
        for stem in 0..num_stems {
            for (fi, &cq) in SONA_V4_FRONT_SVF_SLOTS[..num_front].iter().enumerate() {
                for t in 0..num_frames {
                    let in_idx =
                        ((stem * num_quads + cq) * num_frames + t) * CORE_INPUT_VEC4_STRIDE;
                    let f_idx = ((stem * num_front + fi) * num_frames + t) * FEATURE_VEC4_STRIDE;
                    d_front_feats[f_idx + 2] = out_du[in_idx];
                    d_front_feats[f_idx + 3] = out_du[in_idx + 1];
                }
            }
        }
        let mut front_du = vec![[0.0_f32; 4]; total_front * num_frames * CORE_INPUT_VEC4_STRIDE];
        let mut front_pgrad = vec![[0.0_f32; 4]; total_front * num_tiles * QUAD_PARAMS_VEC4_STRIDE];
        let f_ex_len = total_front * EXIT_ADJ_BOUNDARY_VEC4_STRIDE;
        let mut front_entry_buf = vec![[0.0_f32; 4]; f_ex_len];
        run_adjoint_scan_wave_into(
            &AdjointScanInput {
                uniforms: AdjointScanUniforms {
                    num_frames: num_frames as u32,
                    num_tiles: num_tiles as u32,
                    num_quads: num_front as u32,
                    num_stems: num_stems as u32,
                    pass_mode: 2,
                    soft_rect_eps: input.soft_rect_eps,
                    tiny_crossing_eps: input.tiny_crossing_eps,
                    block_idx: BLOCK_IDX_DIRECT_LINEAR,
                },
                core_inputs: input.front_svf_inputs.expect("validated"),
                quad_params: f_params,
                tile_checkpoints: input.front_svf_checkpoints.expect("validated"),
                d_loss_d_features: &d_front_feats,
                feature_outputs: input.front_svf_outputs.expect("validated"),
                exit_adj_boundary: if input.has_next {
                    input.front_exit_adj
                } else {
                    None
                },
            },
            &mut front_du,
            &mut front_pgrad,
            &mut front_entry_buf,
        )?;
        let f_entry = if input.has_prev {
            build_entry_adj_carry(&front_entry_buf, total_front)
        } else {
            Vec::new()
        };
        (front_du, front_pgrad, f_entry)
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };

    let d_crossbar_add = if input.collect_cb {
        let mut cb = out_du.clone();
        if input.front_svf_params.is_some() {
            for stem in 0..num_stems {
                for (fi, &cq) in SONA_V4_FRONT_SVF_SLOTS[..num_front].iter().enumerate() {
                    let src = (stem * num_front + fi) * num_frames * CORE_INPUT_VEC4_STRIDE;
                    let dst = (stem * num_quads + cq) * num_frames * CORE_INPUT_VEC4_STRIDE;
                    let cnt = num_frames * CORE_INPUT_VEC4_STRIDE;
                    cb[dst..dst + cnt].copy_from_slice(&front_d_loss_d_inputs[src..src + cnt]);
                }
            }
        }
        cb
    } else {
        Vec::new()
    };

    Ok(WaveCoreAdjointOutput {
        d_loss_d_inputs: out_du,
        param_grads: out_pgrad,
        tile_weight_grads,
        tile_weight_partials,
        front_d_loss_d_inputs,
        front_param_grads,
        front_entry_adj,
        wave_entry_adj,
        d_crossbar_add,
    })
}

#[cfg(test)]
mod tests {
    use dnam_kernels::{
        CoreQuadV4ParamsStereo4, GpuVec4, KernelVec4, SOFT_RECT_EPS, SonaParaLruDuhemCoeffs4,
        SonaToneFolded3, SonaToneFoldedBlock0, SonaToneWeights4, TINY_CROSSING_EPS, TptSvfCoeffs4,
        prewarp_tan_pi_f_over_fs_f32,
    };

    use super::*;
    use crate::cpu::tile_mix::run_wave_core_cascade_cpu;
    use crate::runner::types::{WaveCoreCascadeInput, pack_core_quad_params, pack_tile_descriptor};

    fn test_quad_params(idx: usize) -> [[f32; 4]; QUAD_PARAMS_VEC4_STRIDE] {
        let g = GpuVec4::splat(prewarp_tan_pi_f_over_fs_f32(0.05 + 0.015 * (idx as f32)));
        let k = GpuVec4::splat(0.75);
        let weights = SonaToneWeights4 {
            lp: GpuVec4::splat(0.45),
            bp: GpuVec4::splat(0.20),
            hp: GpuVec4::splat(-0.08),
            ap: GpuVec4::splat(0.04),
            dir: GpuVec4::splat(0.25),
        };
        let is_block0 = matches!(idx, 0 | 4 | 8);
        let tone = if is_block0 {
            SonaToneFoldedBlock0::from_weights(&weights)
        } else {
            SonaToneFoldedBlock0::from_folded3(&SonaToneFolded3::from_weights(&weights, k))
        };
        pack_core_quad_params(&CoreQuadV4ParamsStereo4 {
            svf: TptSvfCoeffs4::from_gk(g, k),
            tone,
            lru: SonaParaLruDuhemCoeffs4::from_clamped(
                GpuVec4::splat(0.82),
                GpuVec4::splat(0.32),
                GpuVec4::splat(0.24),
                GpuVec4::splat(0.18),
                GpuVec4::splat(0.42),
                GpuVec4::splat(0.15),
            ),
            two_svf_g: g.add(g),
            svf_k_nl: GpuVec4::splat(if is_block0 { 0.2 } else { 0.0 }),
            rect_sign: GpuVec4::from_array([1.0, -1.0, 1.0, -1.0]),
            g0: GpuVec4::splat(0.95),
            g_inf: GpuVec4::splat(1.15),
            d_pre: GpuVec4::splat(0.18),
            se_w_sq: GpuVec4::splat(0.35),
            se_d_bus: GpuVec4::splat(0.22),
            adaa_drive: GpuVec4::splat(1.35),
            lru_bias_drive: GpuVec4::splat(0.08),
            lin_mix: GpuVec4::splat(0.06),
            wavefolder_mix: GpuVec4::splat(0.22),
            glu_mix: GpuVec4::splat(0.30),
            out_gain: GpuVec4::splat(1.05),
        })
    }

    #[test]
    fn test_cpu_wave_cascade_and_adjoint_fd_parity() {
        let num_frames = 300_usize;
        let num_quads = 10_usize;
        let num_stems = 1_usize;
        let mut base_in = vec![[0.0_f32; 4]; num_quads * num_frames * CORE_INPUT_VEC4_STRIDE];
        for q in 0..num_quads {
            for t in 0..num_frames {
                let p = (t as f32) * 0.055 + (q as f32) * 0.27;
                let b = (q * num_frames + t) * CORE_INPUT_VEC4_STRIDE;
                base_in[b] = [0.25 * p.sin(), 0.2 * p.cos(), 0.15 * (0.7 * p).sin(), 0.1];
                base_in[b + 1] = [0.2 * p.cos(), -0.18 * p.sin(), 0.12 * p.sin(), -0.09];
            }
        }
        let params: Vec<[f32; 4]> = (0..num_quads).flat_map(test_quad_params).collect();
        let w = [[0.08_f32, -0.02, 0.01, 0.03]; 4];
        let desc = [
            pack_tile_descriptor(0, 1, 0, 1, &w, &w, &w),
            pack_tile_descriptor(4, 5, 0, 1, &w, &w, &w),
            pack_tile_descriptor(1, 2, 1, 2, &w, &w, &w),
            pack_tile_descriptor(2, 3, 2, 3, &w, &w, &w),
        ]
        .concat();

        let fwd = run_wave_core_cascade_cpu(&WaveCoreCascadeInput {
            num_frames,
            num_quads,
            num_stems,
            active_tiles: 4,
            write_checkpoints: true,
            fixed_point_scan: false,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            base_core_inputs: &base_in,
            quad_params: &params,
            tile_descriptors: &desc,
            has_prev: false,
            has_next: false,
            front_svf_params: None,
            front_seed_ckpt: None,
            wave_seed_ckpt: None,
        })
        .unwrap();

        let dl_feat = vec![[0.15_f32, -0.1, 0.08, -0.05]; fwd.feature_outputs.len()];
        let adj = run_wave_core_adjoint_cpu(&WaveCoreAdjointInput {
            num_frames,
            num_quads,
            num_stems,
            active_tiles: 4,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            core_inputs: &fwd.core_inputs,
            quad_params: &params,
            tile_checkpoints: &fwd.tile_checkpoints,
            d_loss_d_features: &dl_feat,
            feature_outputs: &fwd.feature_outputs,
            tile_descriptors: &desc,
            has_prev: false,
            has_next: false,
            deferred_tile_partials: false,
            collect_cb: false,
            front_svf_params: None,
            front_svf_inputs: None,
            front_svf_checkpoints: None,
            front_svf_outputs: None,
            front_exit_adj: None,
            wave_exit_adj: None,
        })
        .unwrap();
        assert_eq!(adj.tile_weight_grads.len(), 4 * TILE_WEIGHT_GRAD_FLOATS);

        // Central FD check on tile 0 weight w_odd[0][0] through full 4-wave causal cascade.
        let eps = 2.0e-3_f32;
        let eval_w = |delta: f32| -> f64 {
            let mut wm = w;
            wm[0][0] += delta;
            let d = [
                pack_tile_descriptor(0, 1, 0, 1, &wm, &w, &w),
                pack_tile_descriptor(4, 5, 0, 1, &w, &w, &w),
                pack_tile_descriptor(1, 2, 1, 2, &w, &w, &w),
                pack_tile_descriptor(2, 3, 2, 3, &w, &w, &w),
            ]
            .concat();
            let o = run_wave_core_cascade_cpu(&WaveCoreCascadeInput {
                num_frames,
                num_quads,
                num_stems,
                active_tiles: 4,
                write_checkpoints: false,
                fixed_point_scan: false,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                base_core_inputs: &base_in,
                quad_params: &params,
                tile_descriptors: &d,
                has_prev: false,
                has_next: false,
                front_svf_params: None,
                front_seed_ckpt: None,
                wave_seed_ckpt: None,
            })
            .unwrap();
            o.feature_outputs
                .iter()
                .zip(dl_feat.iter())
                .map(|(a, b)| {
                    (0..4)
                        .map(|k| f64::from(a[k]) * f64::from(b[k]))
                        .sum::<f64>()
                })
                .sum()
        };
        let fd = (eval_w(eps) - eval_w(-eps)) / f64::from(2.0 * eps);
        let got = f64::from(adj.tile_weight_grads[0]);
        assert!(
            (got - fd).abs() <= 5.0e-3 * fd.abs().max(1.0),
            "wave cascade/adjoint tile weight FD mismatch: got={got} fd={fd}"
        );

        // Multi-chunk FrontSvfPreBank + deferred_tile_partials + collect_cb parity vs single-chunk resident.
        let front_params: Vec<[f32; 4]> = (0..3).flat_map(test_quad_params).collect();
        let full_n = 2 * TILE_FRAMES;
        let full_in =
            vec![[0.18_f32, -0.11, 0.09, -0.04]; num_quads * full_n * CORE_INPUT_VEC4_STRIDE];
        let full_dlf =
            vec![[0.07_f32, -0.05, 0.03, -0.02]; num_quads * full_n * FEATURE_VEC4_STRIDE];
        let full_fwd = run_wave_core_cascade_cpu(&WaveCoreCascadeInput {
            num_frames: full_n,
            num_quads,
            num_stems: 1,
            active_tiles: 4,
            write_checkpoints: true,
            fixed_point_scan: false,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            base_core_inputs: &full_in,
            quad_params: &params,
            tile_descriptors: &desc,
            has_prev: false,
            has_next: false,
            front_svf_params: Some(&front_params),
            front_seed_ckpt: None,
            wave_seed_ckpt: None,
        })
        .unwrap();
        let full_adj = run_wave_core_adjoint_cpu(&WaveCoreAdjointInput {
            num_frames: full_n,
            num_quads,
            num_stems: 1,
            active_tiles: 4,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            core_inputs: &full_fwd.core_inputs,
            quad_params: &params,
            tile_checkpoints: &full_fwd.tile_checkpoints,
            d_loss_d_features: &full_dlf,
            feature_outputs: &full_fwd.feature_outputs,
            tile_descriptors: &desc,
            has_prev: false,
            has_next: false,
            deferred_tile_partials: true,
            collect_cb: true,
            front_svf_params: Some(&front_params),
            front_svf_inputs: Some(&full_fwd.front_svf_inputs),
            front_svf_checkpoints: Some(&full_fwd.front_svf_checkpoints),
            front_svf_outputs: Some(&full_fwd.front_svf_outputs),
            front_exit_adj: None,
            wave_exit_adj: None,
        })
        .unwrap();
        assert_eq!(full_adj.d_crossbar_add.len(), full_in.len());
        assert_eq!(
            full_adj.tile_weight_partials.len(),
            4 * 2 * TILE_WEIGHT_GRAD_FLOATS
        );

        let slice_q =
            |src: &[[f32; 4]], total_len: usize, start: usize, len: usize, stride: usize| {
                let mut out = Vec::with_capacity(num_quads * len * stride);
                for q in 0..num_quads {
                    let s = (q * total_len + start) * stride;
                    out.extend_from_slice(&src[s..s + len * stride]);
                }
                out
            };
        let c0_in = slice_q(&full_in, full_n, 0, TILE_FRAMES, CORE_INPUT_VEC4_STRIDE);
        let c1_in = slice_q(
            &full_in,
            full_n,
            TILE_FRAMES,
            TILE_FRAMES,
            CORE_INPUT_VEC4_STRIDE,
        );
        let c0_fwd = run_wave_core_cascade_cpu(&WaveCoreCascadeInput {
            num_frames: TILE_FRAMES,
            num_quads,
            num_stems: 1,
            active_tiles: 4,
            write_checkpoints: true,
            fixed_point_scan: false,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            base_core_inputs: &c0_in,
            quad_params: &params,
            tile_descriptors: &desc,
            has_prev: false,
            has_next: true,
            front_svf_params: Some(&front_params),
            front_seed_ckpt: None,
            wave_seed_ckpt: None,
        })
        .unwrap();
        let c1_fwd = run_wave_core_cascade_cpu(&WaveCoreCascadeInput {
            num_frames: TILE_FRAMES,
            num_quads,
            num_stems: 1,
            active_tiles: 4,
            write_checkpoints: true,
            fixed_point_scan: false,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            base_core_inputs: &c1_in,
            quad_params: &params,
            tile_descriptors: &desc,
            has_prev: true,
            has_next: false,
            front_svf_params: Some(&front_params),
            front_seed_ckpt: Some(&c0_fwd.front_exit_ckpt),
            wave_seed_ckpt: Some(&c0_fwd.wave_exit_ckpt),
        })
        .unwrap();
        let c1_dlf = slice_q(
            &full_dlf,
            full_n,
            TILE_FRAMES,
            TILE_FRAMES,
            FEATURE_VEC4_STRIDE,
        );
        let c0_dlf = slice_q(&full_dlf, full_n, 0, TILE_FRAMES, FEATURE_VEC4_STRIDE);
        let c1_adj = run_wave_core_adjoint_cpu(&WaveCoreAdjointInput {
            num_frames: TILE_FRAMES,
            num_quads,
            num_stems: 1,
            active_tiles: 4,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            core_inputs: &c1_fwd.core_inputs,
            quad_params: &params,
            tile_checkpoints: &c1_fwd.tile_checkpoints,
            d_loss_d_features: &c1_dlf,
            feature_outputs: &c1_fwd.feature_outputs,
            tile_descriptors: &desc,
            has_prev: true,
            has_next: false,
            deferred_tile_partials: true,
            collect_cb: true,
            front_svf_params: Some(&front_params),
            front_svf_inputs: Some(&c1_fwd.front_svf_inputs),
            front_svf_checkpoints: Some(&c1_fwd.front_svf_checkpoints),
            front_svf_outputs: Some(&c1_fwd.front_svf_outputs),
            front_exit_adj: None,
            wave_exit_adj: None,
        })
        .unwrap();
        let c0_adj = run_wave_core_adjoint_cpu(&WaveCoreAdjointInput {
            num_frames: TILE_FRAMES,
            num_quads,
            num_stems: 1,
            active_tiles: 4,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            core_inputs: &c0_fwd.core_inputs,
            quad_params: &params,
            tile_checkpoints: &c0_fwd.tile_checkpoints,
            d_loss_d_features: &c0_dlf,
            feature_outputs: &c0_fwd.feature_outputs,
            tile_descriptors: &desc,
            has_prev: false,
            has_next: true,
            deferred_tile_partials: true,
            collect_cb: true,
            front_svf_params: Some(&front_params),
            front_svf_inputs: Some(&c0_fwd.front_svf_inputs),
            front_svf_checkpoints: Some(&c0_fwd.front_svf_checkpoints),
            front_svf_outputs: Some(&c0_fwd.front_svf_outputs),
            front_exit_adj: Some(&c1_adj.front_entry_adj),
            wave_exit_adj: Some([
                &c1_adj.wave_entry_adj[0],
                &c1_adj.wave_entry_adj[1],
                &c1_adj.wave_entry_adj[2],
                &c1_adj.wave_entry_adj[3],
            ]),
        })
        .unwrap();
        let expected_c0_cb = slice_q(
            &full_adj.d_crossbar_add,
            full_n,
            0,
            TILE_FRAMES,
            CORE_INPUT_VEC4_STRIDE,
        );
        for (a, b) in expected_c0_cb.iter().zip(&c0_adj.d_crossbar_add) {
            for k in 0..4 {
                assert!((a[k] - b[k]).abs() <= 1.0e-6);
            }
        }
    }
}
