//! Deterministic CPU SIMD reference runner for `SONA v4.0` `fused_core_scan_256` with
//! `12 × Vec4` checkpointing (`s_lin` included on Block `0`), `tile_start > 0` resume support,
//! and exact `+0.0` Zero-DC canonicalization (`ref[train.pipeline.webgpu-scans-and-ozaki]`).

use dnam_kernels::{
    CoreQuadV4Block0StateStereo8, CoreQuadV4ChunkHoistedStereo8, InterleavedStereo8, KernelVec4,
    StereoVec8, prepare_alg_adaa1_endpoint_stereo8, step_core_quad_v4_hoisted_stereo8,
    step_core_quad_v4_phs_hoisted_stereo8,
};

use super::{
    UnfusedCoreVec4, params_to_backend, read_checkpoint_backend, unpack_all_quads,
    write_checkpoint_backend, write_vec4_canon,
};
use crate::error::TrainError;
use crate::gpu::abi::{
    BLOCK_IDX_DIRECT_LINEAR, CORE_INPUT_VEC4_STRIDE, FEATURE_VEC4_STRIDE,
    FUSED_FLAG_FIXED_POINT_SCAN, TILE_CKPT_VEC4_STRIDE, TILE_FRAMES, block_quad_count,
    resolve_quad_idx,
};
use crate::runner::types::{FusedCoreScanInput, FusedCoreScanOutput};

#[cfg(any(not(target_arch = "wasm32"), test))]
const PARALLEL_QUAD_MIN_FRAMES: usize = 8_192;

#[allow(clippy::too_many_arguments)]
fn run_fused_core_scan_quad<V: KernelVec4>(
    core_inputs_q: &[[f32; 4]],
    params_q: &dnam_kernels::CoreQuadV4ParamsStereo4<dnam_kernels::GpuVec4>,
    init_ckpts_q: Option<&[[f32; 4]]>,
    mut ckpts_q_out: Option<&mut [[f32; 4]]>,
    feats_q_out: &mut [[f32; 4]],
    num_frames: usize,
    tile_start: usize,
    max_tiles: usize,
    resuming: bool,
    is_phs: bool,
) {
    let params_b = params_to_backend::<V>(params_q);
    let hoisted = if is_phs {
        CoreQuadV4ChunkHoistedStereo8::<InterleavedStereo8<V>>::from_params_phs(&params_b)
    } else {
        CoreQuadV4ChunkHoistedStereo8::<InterleavedStereo8<V>>::from_params(&params_b)
    };
    let mut state = if resuming {
        init_ckpts_q.or(ckpts_q_out.as_deref()).map_or_else(
            CoreQuadV4Block0StateStereo8::<InterleavedStereo8<V>>::zero,
            |ckpts| read_checkpoint_backend::<V>(ckpts, tile_start),
        )
    } else {
        CoreQuadV4Block0StateStereo8::<InterleavedStereo8<V>>::zero()
    };
    let mut adaa_ep = prepare_alg_adaa1_endpoint_stereo8(state.block.adaa_prev);
    for tile in tile_start..max_tiles {
        if !(resuming && tile == tile_start)
            && let Some(ckpts) = ckpts_q_out.as_deref_mut()
        {
            write_checkpoint_backend::<V>(ckpts, tile, &state);
        }
        let base_frame = tile * TILE_FRAMES;
        let end_frame = (base_frame + TILE_FRAMES).min(num_frames);
        if is_phs {
            for t in base_frame..end_frame {
                let in_idx = t * CORE_INPUT_VEC4_STRIDE;
                let u_vec = InterleavedStereo8::from_lr(
                    V::load(&core_inputs_q[in_idx]),
                    V::load(&core_inputs_q[in_idx + 1]),
                );
                let out = step_core_quad_v4_phs_hoisted_stereo8(
                    u_vec,
                    &mut state,
                    &mut adaa_ep,
                    &hoisted,
                );
                let (vl, vr) = out.lru_state.into_lr();
                let (ol, or) = out.o_tilde.into_lr();
                let (el, er) = out.e_tilde.into_lr();
                let f_idx = t * FEATURE_VEC4_STRIDE;
                write_vec4_canon(&mut feats_q_out[f_idx], vl);
                write_vec4_canon(&mut feats_q_out[f_idx + 1], vr);
                write_vec4_canon(&mut feats_q_out[f_idx + 2], ol);
                write_vec4_canon(&mut feats_q_out[f_idx + 3], or);
                write_vec4_canon(&mut feats_q_out[f_idx + 4], el);
                write_vec4_canon(&mut feats_q_out[f_idx + 5], er);
            }
        } else {
            for t in base_frame..end_frame {
                let in_idx = t * CORE_INPUT_VEC4_STRIDE;
                let u_vec = InterleavedStereo8::from_lr(
                    V::load(&core_inputs_q[in_idx]),
                    V::load(&core_inputs_q[in_idx + 1]),
                );
                let out = step_core_quad_v4_hoisted_stereo8(
                    u_vec,
                    &mut state.block,
                    &mut adaa_ep,
                    &hoisted,
                );
                let (vl, vr) = out.lru_state.into_lr();
                let (ol, or) = out.o_tilde.into_lr();
                let (el, er) = out.e_tilde.into_lr();
                let f_idx = t * FEATURE_VEC4_STRIDE;
                write_vec4_canon(&mut feats_q_out[f_idx], vl);
                write_vec4_canon(&mut feats_q_out[f_idx + 1], vr);
                write_vec4_canon(&mut feats_q_out[f_idx + 2], ol);
                write_vec4_canon(&mut feats_q_out[f_idx + 3], or);
                write_vec4_canon(&mut feats_q_out[f_idx + 4], el);
                write_vec4_canon(&mut feats_q_out[f_idx + 5], er);
            }
        }
    }
}

/// Executes active wave quads of `fused_core_scan_256` directly into caller-allocated slices
/// without zero-filling inactive quads (`0 ULP` identical to [`run_fused_core_scan_cpu`]).
pub(crate) fn run_fused_core_scan_wave_into(
    input: &FusedCoreScanInput<'_>,
    mut tile_checkpoints_out: Option<&mut [[f32; 4]]>,
    feature_outputs_out: &mut [[f32; 4]],
) -> Result<(), TrainError> {
    let u = &input.uniforms;
    let num_frames = u.num_frames as usize;
    let num_tiles = (u.num_tiles as usize).max(1);
    let num_quads = u.num_quads as usize;
    let num_stems = u.num_stems as usize;
    let total_q = num_quads * num_stems;
    if num_frames == 0 || num_quads == 0 || num_stems == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "fused_core_scan_256",
            expected: 1,
            actual: 0,
        });
    }
    let needed_in = total_q * num_frames * CORE_INPUT_VEC4_STRIDE;
    if input.core_inputs.len() < needed_in {
        return Err(TrainError::InvalidDimensions {
            context: "fused_core_scan_256(core_inputs)",
            expected: needed_in,
            actual: input.core_inputs.len(),
        });
    }
    let ckpt_stride = num_tiles * TILE_CKPT_VEC4_STRIDE;
    let feat_stride = num_frames * FEATURE_VEC4_STRIDE;
    let in_stride = num_frames * CORE_INPUT_VEC4_STRIDE;
    if let Some(ref ckpts) = tile_checkpoints_out
        && ckpts.len() < total_q * ckpt_stride
    {
        return Err(TrainError::InvalidDimensions {
            context: "fused_core_scan_256(tile_checkpoints_out)",
            expected: total_q * ckpt_stride,
            actual: ckpts.len(),
        });
    }
    if feature_outputs_out.len() < total_q * feat_stride {
        return Err(TrainError::InvalidDimensions {
            context: "fused_core_scan_256(feature_outputs_out)",
            expected: total_q * feat_stride,
            actual: feature_outputs_out.len(),
        });
    }
    let params = unpack_all_quads(input.quad_params, total_q)?;
    let max_tiles = num_frames.div_ceil(TILE_FRAMES).min(num_tiles);
    let tile_start = (u.tile_start as usize).min(max_tiles);
    let resuming = tile_start > 0 && tile_start < num_tiles;
    let is_direct = u.block_idx == BLOCK_IDX_DIRECT_LINEAR;
    let raw_block = if is_direct {
        BLOCK_IDX_DIRECT_LINEAR
    } else {
        u.block_idx & !FUSED_FLAG_FIXED_POINT_SCAN
    };
    let is_phs = !is_direct && (raw_block & 3) == 0;
    let wg_x = if is_direct {
        num_quads
    } else {
        block_quad_count((raw_block & 3) as usize, num_quads)
    };

    let mut active_mask = vec![false; total_q];
    for stem in 0..num_stems {
        for q_local in 0..wg_x {
            let quad_idx = resolve_quad_idx(raw_block, q_local, num_quads);
            if quad_idx < num_quads {
                active_mask[stem * num_quads + quad_idx] = true;
            }
        }
    }
    if let Some(seed) = input.initial_checkpoints
        && let Some(ckpts) = tile_checkpoints_out.as_deref_mut()
    {
        for (qg, &active) in active_mask.iter().enumerate() {
            if !active {
                continue;
            }
            let s0 = qg * ckpt_stride;
            if s0 < seed.len() {
                let copy_n = (seed.len() - s0).min(ckpt_stride);
                ckpts[s0..s0 + copy_n].copy_from_slice(&seed[s0..s0 + copy_n]);
            }
        }
    }

    let mut feat_slots: Vec<Option<&mut [[f32; 4]]>> = feature_outputs_out[..total_q * feat_stride]
        .chunks_exact_mut(feat_stride)
        .enumerate()
        .map(|(qg, s)| active_mask[qg].then_some(s))
        .collect();
    let mut ckpt_slots: Vec<Option<&mut [[f32; 4]]>> = match tile_checkpoints_out {
        Some(ckpts) => ckpts[..total_q * ckpt_stride]
            .chunks_exact_mut(ckpt_stride)
            .enumerate()
            .map(|(qg, s)| active_mask[qg].then_some(s))
            .collect(),
        None => (0..total_q).map(|_| None).collect(),
    };

    let mut tasks = Vec::with_capacity(num_stems * wg_x);
    for q_global in 0..total_q {
        if active_mask[q_global] {
            tasks.push((
                q_global,
                ckpt_slots[q_global].take(),
                feat_slots[q_global].take().expect("active feat slice"),
            ));
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let max_workers = std::thread::available_parallelism().map_or(4, |n| n.get());
        let worker_count = max_workers.min(tasks.len());
        let allow_par = crate::cpu::core_and_adjoint::inner_quad_threads_allowed()
            && worker_count > 1
            && num_frames >= PARALLEL_QUAD_MIN_FRAMES;
        if allow_par {
            let params_slice = params.as_slice();
            let chunk_size = tasks.len().div_ceil(worker_count);
            let mut chunks: Vec<Vec<_>> = Vec::with_capacity(worker_count);
            let mut iter = tasks.into_iter();
            while iter.len() > 0 {
                chunks.push(iter.by_ref().take(chunk_size).collect());
            }
            let mut chunk_iter = chunks.into_iter();
            if let Some(first_chunk) = chunk_iter.next() {
                std::thread::scope(|s| {
                    for chunk in chunk_iter {
                        s.spawn(move || {
                            for (q_global, ckpt_opt, feat_slice) in chunk {
                                let in_slice = &input.core_inputs
                                    [q_global * in_stride..(q_global + 1) * in_stride];
                                let init_q = input.initial_checkpoints.and_then(|seed| {
                                    let s0 = q_global * ckpt_stride;
                                    (s0 + ckpt_stride <= seed.len())
                                        .then(|| &seed[s0..s0 + ckpt_stride])
                                });
                                run_fused_core_scan_quad::<UnfusedCoreVec4>(
                                    in_slice,
                                    &params_slice[q_global],
                                    init_q,
                                    ckpt_opt,
                                    feat_slice,
                                    num_frames,
                                    tile_start,
                                    max_tiles,
                                    resuming,
                                    is_phs,
                                );
                            }
                        });
                    }
                    for (q_global, ckpt_opt, feat_slice) in first_chunk {
                        let in_slice =
                            &input.core_inputs[q_global * in_stride..(q_global + 1) * in_stride];
                        let init_q = input.initial_checkpoints.and_then(|seed| {
                            let s0 = q_global * ckpt_stride;
                            (s0 + ckpt_stride <= seed.len()).then(|| &seed[s0..s0 + ckpt_stride])
                        });
                        run_fused_core_scan_quad::<UnfusedCoreVec4>(
                            in_slice,
                            &params_slice[q_global],
                            init_q,
                            ckpt_opt,
                            feat_slice,
                            num_frames,
                            tile_start,
                            max_tiles,
                            resuming,
                            is_phs,
                        );
                    }
                });
            }
            return Ok(());
        }
    }
    for (q_global, ckpt_opt, feat_slice) in tasks {
        let in_slice = &input.core_inputs[q_global * in_stride..(q_global + 1) * in_stride];
        let init_q = input.initial_checkpoints.and_then(|seed| {
            let s0 = q_global * ckpt_stride;
            (s0 + ckpt_stride <= seed.len()).then(|| &seed[s0..s0 + ckpt_stride])
        });
        run_fused_core_scan_quad::<UnfusedCoreVec4>(
            in_slice,
            &params[q_global],
            init_q,
            ckpt_opt,
            feat_slice,
            num_frames,
            tile_start,
            max_tiles,
            resuming,
            is_phs,
        );
    }
    Ok(())
}

/// Deterministic CPU reference implementation of `SONA v4.0` `fused_core_scan_256`.
pub fn run_fused_core_scan_cpu(
    input: &FusedCoreScanInput<'_>,
) -> Result<FusedCoreScanOutput, TrainError> {
    let u = &input.uniforms;
    let num_frames = u.num_frames as usize;
    let num_tiles = (u.num_tiles as usize).max(1);
    let num_quads = u.num_quads as usize;
    let num_stems = u.num_stems as usize;
    let total_q = num_quads * num_stems;
    if num_frames == 0 || num_quads == 0 || num_stems == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "fused_core_scan_256",
            expected: 1,
            actual: 0,
        });
    }
    let mut tile_checkpoints = vec![[0.0_f32; 4]; total_q * num_tiles * TILE_CKPT_VEC4_STRIDE];
    if let Some(seed) = input.initial_checkpoints {
        let n = seed.len().min(tile_checkpoints.len());
        tile_checkpoints[..n].copy_from_slice(&seed[..n]);
    }
    let mut feature_outputs = vec![[0.0_f32; 4]; total_q * num_frames * FEATURE_VEC4_STRIDE];
    run_fused_core_scan_wave_into(input, Some(&mut tile_checkpoints), &mut feature_outputs)?;
    Ok(FusedCoreScanOutput {
        tile_checkpoints,
        feature_outputs,
    })
}

#[cfg(test)]
mod tests {
    use dnam_kernels::{
        CoreQuadV4ParamsStereo4, GpuVec4, KernelVec4, SOFT_RECT_EPS, SonaParaLruDuhemCoeffs4,
        SonaToneFoldedBlock0, SonaToneWeights4, TINY_CROSSING_EPS, TptSvfCoeffs4,
        prewarp_tan_pi_f_over_fs_f32,
    };

    use super::*;
    use crate::gpu::abi::{FusedScanUniforms, QUAD_PARAMS_VEC4_STRIDE, quad_param_slots};
    use crate::runner::types::pack_core_quad_params;

    #[test]
    fn test_v4_forward_zero_dc_direct_linear_and_fixed_point_flag_parity() {
        let g = GpuVec4::splat(prewarp_tan_pi_f_over_fs_f32(0.1));
        let k = GpuVec4::splat(0.75);
        let params = CoreQuadV4ParamsStereo4 {
            svf: TptSvfCoeffs4::from_gk(g, k),
            tone: SonaToneFoldedBlock0::from_weights(&SonaToneWeights4 {
                lp: GpuVec4::splat(0.4),
                bp: GpuVec4::splat(0.25),
                hp: GpuVec4::splat(-0.1),
                ap: GpuVec4::splat(0.05),
                dir: GpuVec4::splat(0.3),
            }),
            lru: SonaParaLruDuhemCoeffs4::from_clamped(
                GpuVec4::splat(0.9),
                GpuVec4::splat(0.35),
                GpuVec4::splat(0.2),
                GpuVec4::splat(0.15),
                GpuVec4::splat(0.45),
                GpuVec4::splat(0.2),
            ),
            two_svf_g: g.add(g),
            svf_k_nl: GpuVec4::splat(0.8),
            rect_sign: GpuVec4::from_array([1.0, -1.0, 1.0, -1.0]),
            g0: GpuVec4::splat(0.9),
            g_inf: GpuVec4::splat(1.2),
            d_pre: GpuVec4::splat(0.3),
            se_w_sq: GpuVec4::splat(0.4),
            se_d_bus: GpuVec4::splat(0.25),
            adaa_drive: GpuVec4::splat(1.5),
            lru_bias_drive: GpuVec4::splat(0.2),
            lin_mix: GpuVec4::splat(0.1),
            wavefolder_mix: GpuVec4::splat(0.25),
            glu_mix: GpuVec4::splat(0.35),
            out_gain: GpuVec4::splat(1.0),
        };
        let packed = pack_core_quad_params(&params);
        let n = TILE_FRAMES + 16;
        let zero_in = vec![[-0.0_f32; 4]; n * CORE_INPUT_VEC4_STRIDE];
        let zero_out = run_fused_core_scan_cpu(&FusedCoreScanInput {
            uniforms: FusedScanUniforms {
                num_frames: n as u32,
                num_tiles: 2,
                num_quads: 1,
                num_stems: 1,
                tile_start: 0,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                block_idx: 0,
            },
            core_inputs: &zero_in,
            quad_params: &packed,
            initial_checkpoints: None,
        })
        .unwrap();
        assert!(
            zero_out
                .feature_outputs
                .iter()
                .all(|v| v.iter().all(|x| x.to_bits() == 0))
        );

        let mut core_in = vec![[0.0_f32; 4]; n * CORE_INPUT_VEC4_STRIDE];
        for t in 0..n {
            core_in[t * 2] = [(t as f32 * 0.08).sin() * 0.3; 4];
            core_in[t * 2 + 1] = [(t as f32 * 0.11).cos() * 0.3; 4];
        }
        let u_lin = FusedScanUniforms {
            num_frames: n as u32,
            num_tiles: 2,
            num_quads: 1,
            num_stems: 1,
            tile_start: 0,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            block_idx: BLOCK_IDX_DIRECT_LINEAR,
        };
        let dir = run_fused_core_scan_cpu(&FusedCoreScanInput {
            uniforms: u_lin,
            core_inputs: &core_in,
            quad_params: &packed,
            initial_checkpoints: None,
        })
        .unwrap();
        assert_eq!(dir.tile_checkpoints[8..12], [[0.0_f32; 4]; 4]);

        let fp = run_fused_core_scan_cpu(&FusedCoreScanInput {
            uniforms: FusedScanUniforms {
                block_idx: FUSED_FLAG_FIXED_POINT_SCAN,
                ..u_lin
            },
            core_inputs: &core_in,
            quad_params: &packed,
            initial_checkpoints: None,
        })
        .unwrap();
        let nom = run_fused_core_scan_cpu(&FusedCoreScanInput {
            uniforms: FusedScanUniforms {
                block_idx: 0,
                ..u_lin
            },
            core_inputs: &core_in,
            quad_params: &packed,
            initial_checkpoints: None,
        })
        .unwrap();
        assert_eq!(fp.feature_outputs, nom.feature_outputs);
        let _ = (QUAD_PARAMS_VEC4_STRIDE, quad_param_slots::SVF_G);
    }

    #[test]
    fn test_v4_forward_parallel_resume_wave_into_and_dimension_guards() {
        let g = GpuVec4::splat(prewarp_tan_pi_f_over_fs_f32(0.1));
        let k = GpuVec4::splat(0.75);
        let params = CoreQuadV4ParamsStereo4 {
            svf: TptSvfCoeffs4::from_gk(g, k),
            tone: SonaToneFoldedBlock0::from_weights(&SonaToneWeights4 {
                lp: GpuVec4::splat(0.4),
                bp: GpuVec4::splat(0.25),
                hp: GpuVec4::splat(-0.1),
                ap: GpuVec4::splat(0.05),
                dir: GpuVec4::splat(0.3),
            }),
            lru: SonaParaLruDuhemCoeffs4::from_clamped(
                GpuVec4::splat(0.9),
                GpuVec4::splat(0.35),
                GpuVec4::splat(0.2),
                GpuVec4::splat(0.15),
                GpuVec4::splat(0.45),
                GpuVec4::splat(0.2),
            ),
            two_svf_g: g.add(g),
            svf_k_nl: GpuVec4::splat(0.8),
            rect_sign: GpuVec4::from_array([1.0, -1.0, 1.0, -1.0]),
            g0: GpuVec4::splat(0.9),
            g_inf: GpuVec4::splat(1.2),
            d_pre: GpuVec4::splat(0.3),
            se_w_sq: GpuVec4::splat(0.4),
            se_d_bus: GpuVec4::splat(0.25),
            adaa_drive: GpuVec4::splat(1.5),
            lru_bias_drive: GpuVec4::splat(0.2),
            lin_mix: GpuVec4::splat(0.1),
            wavefolder_mix: GpuVec4::splat(0.25),
            glu_mix: GpuVec4::splat(0.35),
            out_gain: GpuVec4::splat(1.0),
        };
        let one_q = pack_core_quad_params(&params);
        let q_count = 2_usize;
        let packed: Vec<[f32; 4]> = (0..q_count).flat_map(|_| one_q.iter().copied()).collect();
        let n = PARALLEL_QUAD_MIN_FRAMES;
        let num_tiles = n.div_ceil(TILE_FRAMES);
        let mut core_in = vec![[0.0_f32; 4]; q_count * n * CORE_INPUT_VEC4_STRIDE];
        for t in 0..core_in.len() {
            core_in[t] = [(t as f32 * 0.03).sin() * 0.25; 4];
        }
        let full = run_fused_core_scan_cpu(&FusedCoreScanInput {
            uniforms: FusedScanUniforms {
                num_frames: n as u32,
                num_tiles: num_tiles as u32,
                num_quads: q_count as u32,
                num_stems: 1,
                tile_start: 0,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                block_idx: BLOCK_IDX_DIRECT_LINEAR,
            },
            core_inputs: &core_in,
            quad_params: &packed,
            initial_checkpoints: None,
        })
        .unwrap();

        let mut wave_feats = vec![[0.0_f32; 4]; q_count * n * FEATURE_VEC4_STRIDE];
        run_fused_core_scan_wave_into(
            &FusedCoreScanInput {
                uniforms: FusedScanUniforms {
                    num_frames: n as u32,
                    num_tiles: num_tiles as u32,
                    num_quads: q_count as u32,
                    num_stems: 1,
                    tile_start: 1,
                    soft_rect_eps: SOFT_RECT_EPS,
                    tiny_crossing_eps: TINY_CROSSING_EPS,
                    block_idx: BLOCK_IDX_DIRECT_LINEAR,
                },
                core_inputs: &core_in,
                quad_params: &packed,
                initial_checkpoints: Some(&full.tile_checkpoints),
            },
            None,
            &mut wave_feats,
        )
        .unwrap();
        let start_f = TILE_FRAMES * FEATURE_VEC4_STRIDE;
        let frame_stride = n * FEATURE_VEC4_STRIDE;
        for q in 0..q_count {
            let off = q * frame_stride + start_f;
            let cnt = (n - TILE_FRAMES) * FEATURE_VEC4_STRIDE;
            assert_eq!(
                wave_feats[off..off + cnt],
                full.feature_outputs[off..off + cnt]
            );
        }

        // Dimension guards on `run_fused_core_scan_cpu` and `run_fused_core_scan_wave_into`.
        let zero_u = FusedScanUniforms {
            num_frames: 0,
            num_tiles: 1,
            num_quads: 1,
            num_stems: 1,
            tile_start: 0,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            block_idx: 0,
        };
        assert!(
            run_fused_core_scan_cpu(&FusedCoreScanInput {
                uniforms: zero_u,
                core_inputs: &[],
                quad_params: &one_q,
                initial_checkpoints: None,
            })
            .is_err()
        );
        assert!(
            run_fused_core_scan_wave_into(
                &FusedCoreScanInput {
                    uniforms: zero_u,
                    core_inputs: &[],
                    quad_params: &one_q,
                    initial_checkpoints: None,
                },
                None,
                &mut [],
            )
            .is_err()
        );
        let one_u = FusedScanUniforms {
            num_frames: 4,
            ..zero_u
        };
        assert!(
            run_fused_core_scan_wave_into(
                &FusedCoreScanInput {
                    uniforms: one_u,
                    core_inputs: &[],
                    quad_params: &one_q,
                    initial_checkpoints: None,
                },
                None,
                &mut wave_feats,
            )
            .is_err()
        );
        let mut tiny_ckpt = vec![[0.0_f32; 4]; 1];
        assert!(
            run_fused_core_scan_wave_into(
                &FusedCoreScanInput {
                    uniforms: one_u,
                    core_inputs: &core_in[..8],
                    quad_params: &one_q,
                    initial_checkpoints: None,
                },
                Some(&mut tiny_ckpt),
                &mut wave_feats,
            )
            .is_err()
        );
        assert!(
            run_fused_core_scan_wave_into(
                &FusedCoreScanInput {
                    uniforms: one_u,
                    core_inputs: &core_in[..8],
                    quad_params: &one_q,
                    initial_checkpoints: None,
                },
                None,
                &mut [],
            )
            .is_err()
        );
    }

    #[test]
    fn test_default_backend_vs_scalar_backend_parity() {
        let g = GpuVec4::splat(prewarp_tan_pi_f_over_fs_f32(0.05));
        let k = GpuVec4::splat(core::f32::consts::SQRT_2);
        let params = CoreQuadV4ParamsStereo4 {
            svf: TptSvfCoeffs4::from_gk(g, k),
            tone: SonaToneFoldedBlock0::from_weights(&SonaToneWeights4 {
                lp: GpuVec4::from_array([0.0, 1.0, 0.0, 0.0]),
                bp: GpuVec4::from_array([0.0, 0.0, core::f32::consts::SQRT_2, 0.0]),
                hp: GpuVec4::from_array([1.0, 0.0, 0.0, 0.0]),
                ap: GpuVec4::zero(),
                dir: GpuVec4::from_array([0.0, 0.0, 0.0, 1.0]),
            }),
            lru: SonaParaLruDuhemCoeffs4::from_clamped(
                GpuVec4::zero(),
                GpuVec4::splat(1.0),
                GpuVec4::zero(),
                GpuVec4::zero(),
                GpuVec4::zero(),
                GpuVec4::zero(),
            ),
            two_svf_g: g.add(g),
            svf_k_nl: GpuVec4::zero(),
            rect_sign: GpuVec4::splat(1.0),
            g0: GpuVec4::splat(1.0),
            g_inf: GpuVec4::splat(1.0),
            d_pre: GpuVec4::zero(),
            se_w_sq: GpuVec4::zero(),
            se_d_bus: GpuVec4::zero(),
            adaa_drive: GpuVec4::splat(1.0 / 32.0),
            lru_bias_drive: GpuVec4::zero(),
            lin_mix: GpuVec4::zero(),
            wavefolder_mix: GpuVec4::zero(),
            glu_mix: GpuVec4::zero(),
            out_gain: GpuVec4::splat(1.0),
        };
        let packed = pack_core_quad_params(&params);
        let unpacked = unpack_all_quads(&packed, 1).unwrap();
        let n = 8_192_usize;
        let max_tiles = n.div_ceil(TILE_FRAMES);
        let mut core_in = vec![[0.0_f32; 4]; n * CORE_INPUT_VEC4_STRIDE];
        for t in 0..n {
            let v = ((t as f32) * 0.07).sin() * 0.25;
            core_in[t * 2] = [v; 4];
            core_in[t * 2 + 1] = [((t as f32) * 0.11).cos() * 0.25; 4];
        }
        for is_phs in [true, false] {
            let mut out_def = vec![[0.0_f32; 4]; n * FEATURE_VEC4_STRIDE];
            let mut out_scl = vec![[0.0_f32; 4]; n * FEATURE_VEC4_STRIDE];
            run_fused_core_scan_quad::<UnfusedCoreVec4>(
                &core_in,
                &unpacked[0],
                None,
                None,
                &mut out_def,
                n,
                0,
                max_tiles,
                false,
                is_phs,
            );
            run_fused_core_scan_quad::<dnam_vm::math::ScalarVec4>(
                &core_in,
                &unpacked[0],
                None,
                None,
                &mut out_scl,
                n,
                0,
                max_tiles,
                false,
                is_phs,
            );
            let max_ulp_diff = out_def
                .iter()
                .zip(&out_scl)
                .flat_map(|(a, b)| {
                    a.iter()
                        .zip(b)
                        .map(|(x, y)| (x.to_bits() != y.to_bits()) as usize)
                })
                .sum::<usize>();
            assert_eq!(
                max_ulp_diff, 0,
                "is_phs={is_phs} max_ulp_diff={max_ulp_diff}"
            );
        }
    }
}
