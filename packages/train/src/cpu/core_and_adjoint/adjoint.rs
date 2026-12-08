//! Deterministic CPU reverse BPTT runner for `SONA v4.0` `adjoint_scan_256` across
//! `12 × Vec4` tile checkpoints, `24 × Vec4` cross-chunk `EXIT_ADJ` boundaries, `28 × Vec4`
//! `param_grads`, Block `0` Pred-Corr PHS, Blocks `1..3` 3-tap folded SVF, and `SE-Bus`.

use dnam_kernels::{KernelVec4, SOFT_RECT_EPS, StereoVec8, TINY_CROSSING_EPS};

use super::adjoint_math::{
    LaneForwardFrame, QuadLaneParams, QuadStage3TileInput, ReverseCarry, ReverseStepContext,
    Stage3LanePre, TileGradAccum, eval_quad_stage3_for_tile_into, flush_zero, needs_b_staging,
    step_lane_forward_v4, step_lane_reverse_v4_with_stage3,
};
use super::{read_checkpoint, unpack_all_quads, write_lane_param_grads};
use crate::error::TrainError;
use crate::gpu::abi::{
    BLOCK_IDX_DIRECT_LINEAR, CORE_INPUT_VEC4_STRIDE, EXIT_ADJ_BOUNDARY_VEC4_STRIDE,
    FEATURE_VEC4_STRIDE, QUAD_PARAMS_VEC4_STRIDE, TILE_CKPT_VEC4_STRIDE, TILE_FRAMES,
    block_quad_count, resolve_quad_idx,
};
use crate::runner::types::{AdjointScanInput, AdjointScanOutput};

#[cfg(any(not(target_arch = "wasm32"), test))]
const PARALLEL_ADJOINT_MIN_FRAMES: usize = 4_096;

#[allow(clippy::too_many_arguments)]
fn run_adjoint_scan_quad(
    input: &AdjointScanInput<'_>,
    q_params: &dnam_kernels::CoreQuadV4ParamsStereo4<dnam_kernels::GpuVec4>,
    q_global: usize,
    num_frames: usize,
    num_tiles: usize,
    tiny_eps: f32,
    is_phs: bool,
    du_q_out: &mut [[f32; 4]],
    pg_q_out: &mut [[f32; 4]],
    exit_q_out: &mut [[f32; 4]],
) {
    let stage_b = needs_b_staging(q_params);
    let lps: [QuadLaneParams; 4] = core::array::from_fn(|c| QuadLaneParams::extract(q_params, c));
    let svf_cs: [_; 4] = core::array::from_fn(|c| lps[c].svf_coeffs());
    let lru_cs: [_; 4] = core::array::from_fn(|c| lps[c].lru_coeffs());
    let mut carries: [ReverseCarry; 4] = core::array::from_fn(|c| {
        let s_exit = exit_q_out[c];
        let s_lin_exit = if is_phs { exit_q_out[8 + c] } else { [0.0; 4] };
        ReverseCarry {
            adj_r_next_l: exit_q_out[6][c],
            adj_r_next_r: exit_q_out[7][c],
            lam_after_l: exit_q_out[4][c],
            lam_after_r: exit_q_out[5][c],
            adj_s_out_l: [s_exit[0], s_exit[1]],
            adj_s_out_r: [s_exit[2], s_exit[3]],
            adj_s_lin_out_l: [s_lin_exit[0], s_lin_exit[1]],
            adj_s_lin_out_r: [s_lin_exit[2], s_lin_exit[3]],
        }
    });

    let mut lane_frames: [Vec<LaneForwardFrame>; 4] =
        core::array::from_fn(|_| Vec::with_capacity(TILE_FRAMES));
    let mut stage3_tile_buf: Vec<[Stage3LanePre; 4]> = Vec::with_capacity(TILE_FRAMES);

    for tile in (0..num_tiles).rev() {
        let tile_base = tile * TILE_FRAMES;
        let valid_len = num_frames.saturating_sub(tile_base).min(TILE_FRAMES);
        if valid_len == 0 {
            continue;
        }
        let ckpt = read_checkpoint(input.tile_checkpoints, q_global, num_tiles, tile);
        let (s1l, s1r) = ckpt.block.svf_s1.into_lr();
        let (s2l, s2r) = ckpt.block.svf_s2.into_lr();
        let (vl, vr) = ckpt.block.lru_v.into_lr();
        let (apl, apr) = ckpt.block.adaa_prev.into_lr();
        let (s1ll, s1lr) = ckpt.svf_lin_s1.into_lr();
        let (s2ll, s2lr) = ckpt.svf_lin_s2.into_lr();

        for c in 0..4 {
            let lp = &lps[c];
            let svf_c = &svf_cs[c];
            let lru_c = &lru_cs[c];
            let mut lane_state = [
                s1l.to_array()[c],
                s2l.to_array()[c],
                s1r.to_array()[c],
                s2r.to_array()[c],
                vl.to_array()[c],
                vr.to_array()[c],
                apl.to_array()[c],
                apr.to_array()[c],
                s1ll.to_array()[c],
                s2ll.to_array()[c],
                s1lr.to_array()[c],
                s2lr.to_array()[c],
            ];
            let frames = &mut lane_frames[c];
            frames.clear();
            for local_t in 0..valid_len {
                let frame = tile_base + local_t;
                let in_base = (q_global * num_frames + frame) * CORE_INPUT_VEC4_STRIDE;
                let u_l = flush_zero(input.core_inputs[in_base][c]);
                let u_r = flush_zero(input.core_inputs[in_base + 1][c]);
                frames.push(step_lane_forward_v4(
                    lp,
                    svf_c,
                    lru_c,
                    u_l,
                    u_r,
                    &mut lane_state,
                    is_phs,
                ));
            }
        }

        eval_quad_stage3_for_tile_into(
            &QuadStage3TileInput {
                params: q_params,
                lps: &lps,
                lane_frames: &lane_frames,
                feature_outputs: input.feature_outputs,
                d_loss_d_features: input.d_loss_d_features,
                q_global,
                num_frames,
                tile_base,
                tiny_eps,
                stage_b,
            },
            &mut stage3_tile_buf,
        );

        let pg_base = tile * QUAD_PARAMS_VEC4_STRIDE;
        for c in 0..4 {
            let ctx = ReverseStepContext {
                d_loss_d_features: input.d_loss_d_features,
                feature_outputs: input.feature_outputs,
                params: q_params,
                lp: &lps[c],
                q_global,
                num_frames,
                c,
                tiny_eps,
                is_phs,
            };
            let mut acc = TileGradAccum::default();
            for local_t in (0..valid_len).rev() {
                let frame = tile_base + local_t;
                let (du_l, du_r) = step_lane_reverse_v4_with_stage3(
                    &ctx,
                    &lane_frames[c][local_t],
                    frame,
                    &stage3_tile_buf[local_t][c],
                    &mut carries[c],
                    &mut acc,
                );
                let out_base = frame * CORE_INPUT_VEC4_STRIDE;
                du_q_out[out_base][c] = du_l;
                du_q_out[out_base + 1][c] = du_r;
            }
            write_lane_param_grads(pg_q_out, pg_base, c, &lps[c], &acc, is_phs);
        }
    }

    for c in 0..4 {
        exit_q_out[12 + c] = [
            carries[c].adj_s_out_l[0],
            carries[c].adj_s_out_l[1],
            carries[c].adj_s_out_r[0],
            carries[c].adj_s_out_r[1],
        ];
        exit_q_out[16][c] = carries[c].lam_after_l;
        exit_q_out[17][c] = carries[c].lam_after_r;
        exit_q_out[18][c] = carries[c].adj_r_next_l;
        exit_q_out[19][c] = carries[c].adj_r_next_r;
        exit_q_out[20 + c] = if is_phs {
            [
                carries[c].adj_s_lin_out_l[0],
                carries[c].adj_s_lin_out_l[1],
                carries[c].adj_s_lin_out_r[0],
                carries[c].adj_s_lin_out_r[1],
            ]
        } else {
            [0.0; 4]
        };
    }
}

/// Executes active wave quads of `adjoint_scan_256` directly into caller-allocated slices
/// without zero-filling inactive quads (`0 ULP` identical to [`run_adjoint_scan_cpu`]).
pub(crate) fn run_adjoint_scan_wave_into(
    input: &AdjointScanInput<'_>,
    d_loss_d_inputs_out: &mut [[f32; 4]],
    param_grads_out: &mut [[f32; 4]],
    entry_adj_boundary_out: &mut [[f32; 4]],
) -> Result<(), TrainError> {
    let u = &input.uniforms;
    let is_phs = u.block_idx != BLOCK_IDX_DIRECT_LINEAR && (u.block_idx & 3) == 0;
    let num_frames = u.num_frames as usize;
    let num_tiles = (u.num_tiles as usize).max(1);
    let num_quads = u.num_quads as usize;
    let num_stems = u.num_stems as usize;
    let total_q = num_quads * num_stems;
    if num_frames == 0 || total_q == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "adjoint_scan_256",
            expected: 1,
            actual: 0,
        });
    }
    let wg_x = if u.block_idx == BLOCK_IDX_DIRECT_LINEAR {
        num_quads
    } else {
        block_quad_count((u.block_idx & 3) as usize, num_quads)
    };
    let exit_vecs = num_stems * wg_x * EXIT_ADJ_BOUNDARY_VEC4_STRIDE;
    let need_in = total_q * num_frames * CORE_INPUT_VEC4_STRIDE;
    let need_feat = total_q * num_frames * FEATURE_VEC4_STRIDE;
    let need_ckpt = total_q * num_tiles * TILE_CKPT_VEC4_STRIDE;
    let need_pg = total_q * QUAD_PARAMS_VEC4_STRIDE * num_tiles;
    if input.core_inputs.len() < need_in
        || input.d_loss_d_features.len() < need_feat
        || input.feature_outputs.len() < need_feat
        || input.tile_checkpoints.len() < need_ckpt
    {
        return Err(TrainError::InvalidDimensions {
            context: "adjoint_scan_256(buffers)",
            expected: need_feat,
            actual: input
                .feature_outputs
                .len()
                .min(input.d_loss_d_features.len()),
        });
    }
    if d_loss_d_inputs_out.len() < need_in
        || param_grads_out.len() < need_pg
        || entry_adj_boundary_out.len() < exit_vecs
    {
        return Err(TrainError::InvalidDimensions {
            context: "adjoint_scan_256(outputs)",
            expected: need_in,
            actual: d_loss_d_inputs_out.len().min(param_grads_out.len()),
        });
    }
    if let Some(seed) = input.exit_adj_boundary {
        if seed.len() < exit_vecs {
            return Err(TrainError::InvalidDimensions {
                context: "adjoint_scan_256(exit_adj_boundary)",
                expected: exit_vecs,
                actual: seed.len(),
            });
        }
        entry_adj_boundary_out[..exit_vecs].copy_from_slice(&seed[..exit_vecs]);
    } else {
        entry_adj_boundary_out[..exit_vecs].fill([0.0_f32; 4]);
    }
    let quads = unpack_all_quads(input.quad_params, total_q)?;
    let tiny_eps = if u.tiny_crossing_eps > 0.0 {
        u.tiny_crossing_eps
    } else {
        TINY_CROSSING_EPS
    };

    let du_stride = num_frames * CORE_INPUT_VEC4_STRIDE;
    let pg_stride = num_tiles * QUAD_PARAMS_VEC4_STRIDE;
    let mut active_exit = vec![None::<usize>; total_q];
    for stem in 0..num_stems {
        for q_local in 0..wg_x {
            let quad_idx = resolve_quad_idx(u.block_idx, q_local, num_quads);
            if quad_idx < num_quads {
                active_exit[stem * num_quads + quad_idx] = Some(stem * wg_x + q_local);
            }
        }
    }

    let mut du_slots: Vec<Option<&mut [[f32; 4]]>> = d_loss_d_inputs_out[..need_in]
        .chunks_exact_mut(du_stride)
        .enumerate()
        .map(|(qg, s)| active_exit[qg].map(|_| s))
        .collect();
    let mut pg_slots: Vec<Option<&mut [[f32; 4]]>> = param_grads_out[..need_pg]
        .chunks_exact_mut(pg_stride)
        .enumerate()
        .map(|(qg, s)| active_exit[qg].map(|_| s))
        .collect();
    let mut exit_slots: Vec<&mut [[f32; 4]]> = entry_adj_boundary_out[..exit_vecs]
        .as_chunks_mut::<EXIT_ADJ_BOUNDARY_VEC4_STRIDE>()
        .0
        .iter_mut()
        .map(|c| c.as_mut_slice())
        .collect();

    let mut tasks = Vec::with_capacity(num_stems * wg_x);
    let mut exit_opts: Vec<Option<&mut [[f32; 4]]>> = exit_slots.drain(..).map(Some).collect();
    for (q_global, maybe_exit) in active_exit.iter().enumerate() {
        if let Some(ex_slot) = maybe_exit {
            tasks.push((
                q_global,
                du_slots[q_global].take().expect("du slice"),
                pg_slots[q_global].take().expect("pg slice"),
                exit_opts[*ex_slot].take().expect("exit slice"),
            ));
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let max_workers = std::thread::available_parallelism().map_or(4, |n| n.get());
        let worker_count = max_workers.min(tasks.len());
        let allow_par = crate::cpu::core_and_adjoint::inner_quad_threads_allowed()
            && worker_count > 1
            && num_frames >= PARALLEL_ADJOINT_MIN_FRAMES;
        if allow_par {
            let quads_slice = quads.as_slice();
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
                            for (q_global, du_s, pg_s, ex_s) in chunk {
                                run_adjoint_scan_quad(
                                    input,
                                    &quads_slice[q_global],
                                    q_global,
                                    num_frames,
                                    num_tiles,
                                    tiny_eps,
                                    is_phs,
                                    du_s,
                                    pg_s,
                                    ex_s,
                                );
                            }
                        });
                    }
                    for (q_global, du_s, pg_s, ex_s) in first_chunk {
                        run_adjoint_scan_quad(
                            input,
                            &quads_slice[q_global],
                            q_global,
                            num_frames,
                            num_tiles,
                            tiny_eps,
                            is_phs,
                            du_s,
                            pg_s,
                            ex_s,
                        );
                    }
                });
            }
            let _ = SOFT_RECT_EPS;
            return Ok(());
        }
    }
    for (q_global, du_s, pg_s, ex_s) in tasks {
        run_adjoint_scan_quad(
            input,
            &quads[q_global],
            q_global,
            num_frames,
            num_tiles,
            tiny_eps,
            is_phs,
            du_s,
            pg_s,
            ex_s,
        );
    }

    let _ = SOFT_RECT_EPS;
    Ok(())
}

/// Deterministic CPU reference implementation of `SONA v4.0` `adjoint_scan_256`.
pub fn run_adjoint_scan_cpu(input: &AdjointScanInput<'_>) -> Result<AdjointScanOutput, TrainError> {
    let u = &input.uniforms;
    let num_frames = u.num_frames as usize;
    let num_tiles = (u.num_tiles as usize).max(1);
    let num_quads = u.num_quads as usize;
    let num_stems = u.num_stems as usize;
    let total_q = num_quads * num_stems;
    if num_frames == 0 || total_q == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "adjoint_scan_256",
            expected: 1,
            actual: 0,
        });
    }
    let wg_x = if u.block_idx == BLOCK_IDX_DIRECT_LINEAR {
        num_quads
    } else {
        block_quad_count((u.block_idx & 3) as usize, num_quads)
    };
    let exit_vecs = num_stems * wg_x * EXIT_ADJ_BOUNDARY_VEC4_STRIDE;
    let mut entry_adj_boundary = vec![[0.0_f32; 4]; exit_vecs];
    let mut d_loss_d_inputs = vec![[0.0_f32; 4]; total_q * num_frames * CORE_INPUT_VEC4_STRIDE];
    let mut param_grads = vec![[0.0_f32; 4]; total_q * QUAD_PARAMS_VEC4_STRIDE * num_tiles];
    run_adjoint_scan_wave_into(
        input,
        &mut d_loss_d_inputs,
        &mut param_grads,
        &mut entry_adj_boundary,
    )?;
    Ok(AdjointScanOutput {
        d_loss_d_inputs,
        param_grads,
        entry_adj_boundary,
    })
}

#[cfg(test)]
mod tests {
    use dnam_kernels::{
        CoreQuadV4ParamsStereo4, GpuVec4, KernelVec4, SonaParaLruDuhemCoeffs4,
        SonaToneFoldedBlock0, SonaToneWeights4, TptSvfCoeffs4, prewarp_tan_pi_f_over_fs_f32,
    };

    use super::*;
    use crate::cpu::core_and_adjoint::run_fused_core_scan_cpu;
    use crate::gpu::abi::{AdjointScanUniforms, FusedScanUniforms};
    use crate::runner::types::{FusedCoreScanInput, pack_core_quad_params};

    #[test]
    fn test_v4_multi_chunk_24_vec4_exit_boundary_matches_resident_bptt() {
        let g = GpuVec4::splat(prewarp_tan_pi_f_over_fs_f32(0.09));
        let k = GpuVec4::splat(0.65);
        let params = CoreQuadV4ParamsStereo4 {
            svf: TptSvfCoeffs4::from_gk(g, k),
            tone: SonaToneFoldedBlock0::from_weights(&SonaToneWeights4 {
                lp: GpuVec4::splat(0.42),
                bp: GpuVec4::splat(0.28),
                hp: GpuVec4::splat(-0.12),
                ap: GpuVec4::splat(0.08),
                dir: GpuVec4::splat(0.22),
            }),
            lru: SonaParaLruDuhemCoeffs4::from_clamped(
                GpuVec4::splat(0.95),
                GpuVec4::splat(0.35),
                GpuVec4::splat(0.30),
                GpuVec4::splat(0.22),
                GpuVec4::splat(0.45),
                GpuVec4::splat(0.20),
            ),
            two_svf_g: g.add(g),
            svf_k_nl: GpuVec4::splat(1.4),
            rect_sign: GpuVec4::from_array([1.0, -1.0, 1.0, -1.0]),
            g0: GpuVec4::splat(0.92),
            g_inf: GpuVec4::splat(1.22),
            d_pre: GpuVec4::splat(0.35),
            se_w_sq: GpuVec4::splat(0.45),
            se_d_bus: GpuVec4::splat(0.30),
            adaa_drive: GpuVec4::splat(1.8),
            lru_bias_drive: GpuVec4::splat(0.18),
            lin_mix: GpuVec4::splat(0.08),
            wavefolder_mix: GpuVec4::splat(0.30),
            glu_mix: GpuVec4::splat(0.40),
            out_gain: GpuVec4::splat(1.0),
        };
        let packed = pack_core_quad_params(&params);
        let n = 2 * TILE_FRAMES;
        let mut core_in = vec![[0.0_f32; 4]; n * 2];
        for t in 0..n {
            let tf = t as f32;
            core_in[t * 2] = [
                0.45 * (0.09 * tf).sin(),
                0.35 * (0.13 * tf).cos(),
                0.25,
                -0.3,
            ];
            core_in[t * 2 + 1] = [
                -0.35 * (0.07 * tf).cos(),
                0.4 * (0.11 * tf).sin(),
                -0.2,
                0.3,
            ];
        }
        let fwd = run_fused_core_scan_cpu(&FusedCoreScanInput {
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
            core_inputs: &core_in,
            quad_params: &packed,
            initial_checkpoints: None,
        })
        .unwrap();
        let dl_feat = vec![[0.12_f32, -0.09, 0.14, -0.07]; n * FEATURE_VEC4_STRIDE];
        let adj_full = run_adjoint_scan_cpu(&AdjointScanInput {
            uniforms: AdjointScanUniforms {
                num_frames: n as u32,
                num_tiles: 2,
                num_quads: 1,
                num_stems: 1,
                pass_mode: 2,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                block_idx: 0,
            },
            core_inputs: &core_in,
            quad_params: &packed,
            tile_checkpoints: &fwd.tile_checkpoints,
            d_loss_d_features: &dl_feat,
            feature_outputs: &fwd.feature_outputs,
            exit_adj_boundary: None,
        })
        .unwrap();

        // Chunk 1 -> Chunk 0 using 24-Vec4 exit boundary (including adj_s_lin_out at 20..24 -> 8..12)
        let adj_c1 = run_adjoint_scan_cpu(&AdjointScanInput {
            uniforms: AdjointScanUniforms {
                num_frames: TILE_FRAMES as u32,
                num_tiles: 1,
                num_quads: 1,
                num_stems: 1,
                pass_mode: 2,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                block_idx: 0,
            },
            core_inputs: &core_in[TILE_FRAMES * 2..],
            quad_params: &packed,
            tile_checkpoints: &fwd.tile_checkpoints[TILE_CKPT_VEC4_STRIDE..],
            d_loss_d_features: &dl_feat[TILE_FRAMES * FEATURE_VEC4_STRIDE..],
            feature_outputs: &fwd.feature_outputs[TILE_FRAMES * FEATURE_VEC4_STRIDE..],
            exit_adj_boundary: None,
        })
        .unwrap();
        let mut seed_c0 = vec![[0.0_f32; 4]; EXIT_ADJ_BOUNDARY_VEC4_STRIDE];
        seed_c0[..12].copy_from_slice(&adj_c1.entry_adj_boundary[12..24]);
        let adj_c0 = run_adjoint_scan_cpu(&AdjointScanInput {
            uniforms: AdjointScanUniforms {
                num_frames: TILE_FRAMES as u32,
                num_tiles: 1,
                num_quads: 1,
                num_stems: 1,
                pass_mode: 2,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                block_idx: 0,
            },
            core_inputs: &core_in[..TILE_FRAMES * 2],
            quad_params: &packed,
            tile_checkpoints: &fwd.tile_checkpoints[..TILE_CKPT_VEC4_STRIDE],
            d_loss_d_features: &dl_feat[..TILE_FRAMES * FEATURE_VEC4_STRIDE],
            feature_outputs: &fwd.feature_outputs[..TILE_FRAMES * FEATURE_VEC4_STRIDE],
            exit_adj_boundary: Some(&seed_c0),
        })
        .unwrap();

        let max_du_diff = adj_full.d_loss_d_inputs[..TILE_FRAMES * 2]
            .iter()
            .zip(adj_c0.d_loss_d_inputs.iter())
            .flat_map(|(a, b)| a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()))
            .fold(0.0_f32, f32::max);
        assert!(max_du_diff <= 1.0e-6, "24-Vec4 exit diff: {max_du_diff}");
    }

    #[test]
    fn test_v4_adjoint_parallel_direct_linear_non_phs_and_dimension_guards() {
        let g = GpuVec4::splat(prewarp_tan_pi_f_over_fs_f32(0.09));
        let k = GpuVec4::splat(0.65);
        let params = CoreQuadV4ParamsStereo4 {
            svf: TptSvfCoeffs4::from_gk(g, k),
            tone: SonaToneFoldedBlock0::from_weights(&SonaToneWeights4 {
                lp: GpuVec4::splat(0.42),
                bp: GpuVec4::splat(0.28),
                hp: GpuVec4::splat(-0.12),
                ap: GpuVec4::splat(0.08),
                dir: GpuVec4::splat(0.22),
            }),
            lru: SonaParaLruDuhemCoeffs4::from_clamped(
                GpuVec4::splat(0.95),
                GpuVec4::splat(0.35),
                GpuVec4::splat(0.30),
                GpuVec4::splat(0.22),
                GpuVec4::splat(0.45),
                GpuVec4::splat(0.20),
            ),
            two_svf_g: g.add(g),
            svf_k_nl: GpuVec4::splat(0.0),
            rect_sign: GpuVec4::from_array([1.0, -1.0, 1.0, -1.0]),
            g0: GpuVec4::splat(0.92),
            g_inf: GpuVec4::splat(1.22),
            d_pre: GpuVec4::splat(0.35),
            se_w_sq: GpuVec4::splat(0.45),
            se_d_bus: GpuVec4::splat(0.30),
            adaa_drive: GpuVec4::splat(1.2),
            lru_bias_drive: GpuVec4::splat(0.18),
            lin_mix: GpuVec4::splat(0.08),
            wavefolder_mix: GpuVec4::splat(0.20),
            glu_mix: GpuVec4::splat(0.30),
            out_gain: GpuVec4::splat(1.0),
        };
        let one_q = pack_core_quad_params(&params);
        let q_count = 2_usize;
        let packed: Vec<[f32; 4]> = (0..q_count).flat_map(|_| one_q.iter().copied()).collect();
        let n = PARALLEL_ADJOINT_MIN_FRAMES;
        let num_tiles = n.div_ceil(TILE_FRAMES);
        let mut core_in = vec![[0.0_f32; 4]; q_count * n * CORE_INPUT_VEC4_STRIDE];
        for t in 0..core_in.len() {
            core_in[t] = [(t as f32 * 0.05).sin() * 0.25; 4];
        }
        let fwd = run_fused_core_scan_cpu(&FusedCoreScanInput {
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
        let dl_feat = vec![[0.08_f32, -0.05, 0.11, -0.06]; q_count * n * FEATURE_VEC4_STRIDE];
        let adj_dir = run_adjoint_scan_cpu(&AdjointScanInput {
            uniforms: AdjointScanUniforms {
                num_frames: n as u32,
                num_tiles: num_tiles as u32,
                num_quads: q_count as u32,
                num_stems: 1,
                pass_mode: 2,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: 0.0,
                block_idx: BLOCK_IDX_DIRECT_LINEAR,
            },
            core_inputs: &core_in,
            quad_params: &packed,
            tile_checkpoints: &fwd.tile_checkpoints,
            d_loss_d_features: &dl_feat,
            feature_outputs: &fwd.feature_outputs,
            exit_adj_boundary: None,
        })
        .unwrap();
        assert!(
            adj_dir
                .d_loss_d_inputs
                .iter()
                .flatten()
                .all(|v| v.is_finite())
        );
        assert_eq!(adj_dir.entry_adj_boundary[20], [0.0; 4]);

        // Dimension guards across zero frames/quads, short inputs, short outputs, and short exit seed.
        let zero_u = AdjointScanUniforms {
            num_frames: 0,
            num_tiles: 1,
            num_quads: 1,
            num_stems: 1,
            pass_mode: 2,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            block_idx: 0,
        };
        assert!(
            run_adjoint_scan_cpu(&AdjointScanInput {
                uniforms: zero_u,
                core_inputs: &[],
                quad_params: &one_q,
                tile_checkpoints: &[],
                d_loss_d_features: &[],
                feature_outputs: &[],
                exit_adj_boundary: None,
            })
            .is_err()
        );
        let mut du = vec![[0.0_f32; 4]; 8];
        let mut pg = vec![[0.0_f32; 4]; QUAD_PARAMS_VEC4_STRIDE];
        let mut ex = vec![[0.0_f32; 4]; EXIT_ADJ_BOUNDARY_VEC4_STRIDE];
        assert!(
            run_adjoint_scan_wave_into(
                &AdjointScanInput {
                    uniforms: zero_u,
                    core_inputs: &[],
                    quad_params: &one_q,
                    tile_checkpoints: &[],
                    d_loss_d_features: &[],
                    feature_outputs: &[],
                    exit_adj_boundary: None,
                },
                &mut du,
                &mut pg,
                &mut ex,
            )
            .is_err()
        );
        let one_u = AdjointScanUniforms {
            num_frames: 4,
            ..zero_u
        };
        assert!(
            run_adjoint_scan_wave_into(
                &AdjointScanInput {
                    uniforms: one_u,
                    core_inputs: &[],
                    quad_params: &one_q,
                    tile_checkpoints: &[],
                    d_loss_d_features: &[],
                    feature_outputs: &[],
                    exit_adj_boundary: None,
                },
                &mut du,
                &mut pg,
                &mut ex,
            )
            .is_err()
        );
        assert!(
            run_adjoint_scan_wave_into(
                &AdjointScanInput {
                    uniforms: one_u,
                    core_inputs: &core_in[..8],
                    quad_params: &one_q,
                    tile_checkpoints: &fwd.tile_checkpoints[..TILE_CKPT_VEC4_STRIDE],
                    d_loss_d_features: &dl_feat[..4 * FEATURE_VEC4_STRIDE],
                    feature_outputs: &fwd.feature_outputs[..4 * FEATURE_VEC4_STRIDE],
                    exit_adj_boundary: None,
                },
                &mut [],
                &mut pg,
                &mut ex,
            )
            .is_err()
        );
        assert!(
            run_adjoint_scan_wave_into(
                &AdjointScanInput {
                    uniforms: one_u,
                    core_inputs: &core_in[..8],
                    quad_params: &one_q,
                    tile_checkpoints: &fwd.tile_checkpoints[..TILE_CKPT_VEC4_STRIDE],
                    d_loss_d_features: &dl_feat[..4 * FEATURE_VEC4_STRIDE],
                    feature_outputs: &fwd.feature_outputs[..4 * FEATURE_VEC4_STRIDE],
                    exit_adj_boundary: Some(&[[0.0; 4]; 1]),
                },
                &mut du,
                &mut pg,
                &mut ex,
            )
            .is_err()
        );
    }
}
