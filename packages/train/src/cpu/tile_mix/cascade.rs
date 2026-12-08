//! Deterministic CPU wave-batched forward cascade (`Waves 0..=3` + `tile_mix(0)`) and
//! reverse BPTT (`Waves 3..=0` + `tile_mix(1,2,3)`) matching `GpuTrainArena`
//! (`ref[train.pipeline.webgpu-scans-and-ozaki]`).

use crate::cpu::core_and_adjoint::{run_adjoint_scan_wave_into, run_fused_core_scan_wave_into};
use crate::error::TrainError;
use crate::gpu::abi::{
    AdjointScanUniforms, CORE_INPUT_VEC4_STRIDE, EXIT_ADJ_BOUNDARY_VEC4_STRIDE,
    FEATURE_VEC4_STRIDE, FUSED_FLAG_FIXED_POINT_SCAN, FusedScanUniforms, QUAD_PARAMS_VEC4_STRIDE,
    TILE_CKPT_VEC4_STRIDE, TILE_FRAMES, TILE_MIX_DIR_FORWARD, TILE_MIX_DIR_PULLBACK,
    TileMixUniforms, block_quad_count,
};
use crate::runner::types::{
    AdjointScanInput, FusedCoreScanInput, WaveCoreAdjointInput, WaveCoreAdjointOutput,
    WaveCoreCascadeInput, WaveCoreCascadeOutput,
};

use super::direct_ops::{
    compute_tile_weight_grads_direct, run_tile_mix_forward_in_place, run_tile_mix_pullback_in_place,
};

/// Deterministic CPU reference matching [`WaveCoreCascadeInput`] (`Waves 0..=3` + `tile_mix(0)`).
pub fn run_wave_core_cascade_cpu(
    input: &WaveCoreCascadeInput<'_>,
) -> Result<WaveCoreCascadeOutput, TrainError> {
    let num_frames = input.num_frames;
    let num_quads = input.num_quads;
    let num_stems = input.num_stems;
    let active_tiles = input.active_tiles;
    if num_frames == 0 || num_stems == 0 || !(1..=10).contains(&num_quads) {
        return Err(TrainError::InvalidDimensions {
            context: "run_wave_core_cascade_cpu",
            expected: 1,
            actual: 0,
        });
    }
    let total_q = num_stems * num_quads;
    let num_tiles = num_frames.div_ceil(TILE_FRAMES);
    let mut core_inputs =
        input.base_core_inputs[..total_q * num_frames * CORE_INPUT_VEC4_STRIDE].to_vec();
    let mut feature_outputs = vec![[0.0_f32; 4]; total_q * num_frames * FEATURE_VEC4_STRIDE];
    let mut tile_checkpoints = if input.write_checkpoints {
        vec![[0.0_f32; 4]; total_q * num_tiles * TILE_CKPT_VEC4_STRIDE]
    } else {
        Vec::new()
    };
    let fp_flag = if input.fixed_point_scan {
        FUSED_FLAG_FIXED_POINT_SCAN
    } else {
        0
    };

    for block_idx in 0..4_u32 {
        let wg_x = block_quad_count(block_idx as usize, num_quads);
        if wg_x == 0 {
            continue;
        }
        if block_idx > 0 && active_tiles > 0 {
            run_tile_mix_forward_in_place(
                &TileMixUniforms {
                    num_frames: num_frames as u32,
                    num_tiles: num_tiles as u32,
                    num_active_tiles: active_tiles as u32,
                    dir_mode: TILE_MIX_DIR_FORWARD,
                    num_stems: num_stems as u32,
                    block_wave: block_idx,
                    num_quads: num_quads as u32,
                    _pad1: 0,
                },
                &mut core_inputs,
                input.tile_descriptors,
                &feature_outputs,
            )?;
        }
        let ckpt_opt = if input.write_checkpoints {
            Some(tile_checkpoints.as_mut_slice())
        } else {
            None
        };
        run_fused_core_scan_wave_into(
            &FusedCoreScanInput {
                uniforms: FusedScanUniforms {
                    num_frames: num_frames as u32,
                    num_tiles: num_tiles as u32,
                    num_quads: num_quads as u32,
                    num_stems: num_stems as u32,
                    tile_start: 0,
                    soft_rect_eps: input.soft_rect_eps,
                    tiny_crossing_eps: input.tiny_crossing_eps,
                    block_idx: block_idx | fp_flag,
                },
                core_inputs: &core_inputs,
                quad_params: input.quad_params,
                initial_checkpoints: None,
            },
            ckpt_opt,
            &mut feature_outputs,
        )?;
    }

    Ok(WaveCoreCascadeOutput {
        core_inputs,
        tile_checkpoints,
        feature_outputs,
    })
}

/// Deterministic CPU reference matching [`WaveCoreAdjointInput`] (`Waves 3..=0` + `tile_mix(1,2,3)`).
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
    let mut cur_dlf =
        input.d_loss_d_features[..total_q * num_frames * FEATURE_VEC4_STRIDE].to_vec();
    let mut out_du = vec![[0.0_f32; 4]; total_q * num_frames * CORE_INPUT_VEC4_STRIDE];
    let mut out_pgrad = vec![[0.0_f32; 4]; total_q * num_tiles * QUAD_PARAMS_VEC4_STRIDE];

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
                exit_adj_boundary: None,
            },
            &mut out_du,
            &mut out_pgrad,
            &mut entry_adj_buf[..exit_len],
        )?;
    }

    let tile_weight_grads = if active_tiles > 0 {
        compute_tile_weight_grads_direct(
            num_frames,
            num_tiles,
            active_tiles,
            num_stems,
            num_quads,
            &out_du,
            input.tile_descriptors,
            input.feature_outputs,
        )
    } else {
        Vec::new()
    };

    Ok(WaveCoreAdjointOutput {
        d_loss_d_inputs: out_du,
        param_grads: out_pgrad,
        tile_weight_grads,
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
    use crate::gpu::abi::TILE_WEIGHT_GRAD_FLOATS;
    use crate::runner::types::{pack_core_quad_params, pack_tile_descriptor};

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

        // Bit-exact `0 ULP` parity for parallel-threshold (`num_frames >= 2_048`) wave-into paths
        // and `run_tile_mix_{forward,pullback}_in_place` + `tree_sum_f32` stack reduction.
        let n_big = 2_048_usize;
        let big_in: Vec<[f32; 4]> = (0..num_quads * n_big * CORE_INPUT_VEC4_STRIDE)
            .map(|i| {
                let ph = (i as f32) * 0.031;
                [0.2 * ph.sin(), -0.15 * ph.cos(), 0.1 * ph.sin(), 0.05]
            })
            .collect();
        let big_fwd = run_wave_core_cascade_cpu(&WaveCoreCascadeInput {
            num_frames: n_big,
            num_quads,
            num_stems: 1,
            active_tiles: 4,
            write_checkpoints: true,
            fixed_point_scan: false,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            base_core_inputs: &big_in,
            quad_params: &params,
            tile_descriptors: &desc,
        })
        .unwrap();
        let big_fwd_no_ckpt = run_wave_core_cascade_cpu(&WaveCoreCascadeInput {
            num_frames: n_big,
            num_quads,
            num_stems: 1,
            active_tiles: 4,
            write_checkpoints: false,
            fixed_point_scan: false,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            base_core_inputs: &big_in,
            quad_params: &params,
            tile_descriptors: &desc,
        })
        .unwrap();
        assert!(
            big_fwd
                .feature_outputs
                .iter()
                .zip(&big_fwd_no_ckpt.feature_outputs)
                .all(|(a, b)| (0..4).all(|k| a[k].to_bits() == b[k].to_bits()))
        );
        let big_dl = vec![[0.05_f32, -0.04, 0.03, -0.02]; big_fwd.feature_outputs.len()];
        let big_adj = run_wave_core_adjoint_cpu(&WaveCoreAdjointInput {
            num_frames: n_big,
            num_quads,
            num_stems: 1,
            active_tiles: 4,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            core_inputs: &big_fwd.core_inputs,
            quad_params: &params,
            tile_checkpoints: &big_fwd.tile_checkpoints,
            d_loss_d_features: &big_dl,
            feature_outputs: &big_fwd.feature_outputs,
            tile_descriptors: &desc,
        })
        .unwrap();
        assert_eq!(big_adj.tile_weight_grads.len(), 4 * TILE_WEIGHT_GRAD_FLOATS);
    }
}
