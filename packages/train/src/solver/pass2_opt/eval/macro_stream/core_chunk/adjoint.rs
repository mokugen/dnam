//! Chunked reverse `FrontSvfPreBank` + `CoreQuad` + `InterBlockTile` adjoint execution
//! (`SPEC.md` §3.2).

use dnam_kernels::{SOFT_RECT_EPS, SONA_V4_FRONT_SVF_SLOTS, TINY_CROSSING_EPS};

use crate::cpu::core_and_adjoint::run_adjoint_scan_wave_into;
use crate::cpu::tile_mix::{
    compute_tile_partial_weight_grads_into, compute_tile_weight_grads_direct,
    run_tile_mix_pullback_in_place,
};
use crate::error::TrainError;
use crate::gpu::abi::{
    AdjointScanUniforms, BLOCK_IDX_DIRECT_LINEAR, BLOCK_WAVE_ALL, CORE_INPUT_VEC4_STRIDE,
    EXIT_ADJ_BOUNDARY_VEC4_STRIDE, FEATURE_VEC4_STRIDE, QUAD_PARAMS_VEC4_STRIDE, TILE_FRAMES,
    TILE_MIX_DIR_PARTIAL_WEIGHTS, TILE_MIX_DIR_PULLBACK, TILE_MIX_DIR_REDUCE_WEIGHTS,
    TILE_WEIGHT_GRAD_FLOATS, TileMixUniforms, block_quad_count, resolve_quad_idx,
};
use crate::runner::TrainRunner;
use crate::runner::types::{AdjointScanInput, TileMixInput};

use super::super::super::core_adj::{
    Pass2FullGrads as Pass2ParamGrads, add_v4_front_svf_param_grads,
    add_v4_tile_param_grads_to_quad, add_wave_tile_weight_grads, backprop_local_core_input_frame,
};
use crate::solver::model::SonaModelF64;
use crate::solver::model::cascade::{
    CausalCascadeOutput, front_svf_count_for_quads, pack_front_svf_params,
    pack_wave_quads_and_tiles,
};

pub(in crate::solver::pass2_opt) type CoreChunkAdjointOut =
    (Vec<f64>, Vec<f64>, Vec<[f64; 4]>, Vec<[f64; 4]>);

fn update_entry_boundary_carry(carry: &mut [[f32; 4]], returned_entry: &[[f32; 4]], wg_x: usize) {
    const HALF: usize = EXIT_ADJ_BOUNDARY_VEC4_STRIDE / 2;
    for qw in 0..wg_x {
        let base = qw * EXIT_ADJ_BOUNDARY_VEC4_STRIDE;
        carry[base..base + HALF].copy_from_slice(&returned_entry[base + HALF..base + 2 * HALF]);
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::solver::pass2_opt) fn run_core_and_front_chunk_adjoint(
    runner: &TrainRunner,
    model: &SonaModelF64,
    q_count: usize,
    active_tiles: usize,
    rho_core: f64,
    cascade: &CausalCascadeOutput,
    d_feats_in: &[[f32; 4]],
    c_ux_l: &[f64],
    c_ux_r: &[f64],
    front_exit_adj: &mut [[f32; 4]],
    wave_exit_adj: &mut [Vec<[f32; 4]>; 4],
    has_prev: bool,
    has_next: bool,
    collect_cb: bool,
    deferred_tile_partials: Option<(&mut [f32], usize, usize)>,
    grads: &mut Pass2ParamGrads,
) -> Result<CoreChunkAdjointOut, TrainError> {
    let chunk_frames = c_ux_l.len().min(c_ux_r.len());
    let chunk_tiles = chunk_frames.div_ceil(TILE_FRAMES);
    let (quad_params, tile_descriptors) =
        pack_wave_quads_and_tiles(model, q_count, active_tiles, rho_core);

    let mut cur_dlf = d_feats_in.to_vec();
    let mut out_du = vec![[0.0_f32; 4]; q_count * chunk_frames * CORE_INPUT_VEC4_STRIDE];
    let is_cpu = matches!(runner, TrainRunner::Cpu(_));

    if is_cpu {
        let mut out_pgrad = vec![[0.0_f32; 4]; q_count * chunk_tiles * QUAD_PARAMS_VEC4_STRIDE];
        let mut entry_adj_buf = vec![[0.0_f32; 4]; 3 * EXIT_ADJ_BOUNDARY_VEC4_STRIDE];
        for block_idx in (0..4_u32).rev() {
            let wg_x = block_quad_count(block_idx as usize, q_count);
            if wg_x == 0 {
                continue;
            }
            if block_idx < 3 && active_tiles > 0 {
                run_tile_mix_pullback_in_place(
                    &TileMixUniforms {
                        num_frames: chunk_frames as u32,
                        num_tiles: chunk_tiles as u32,
                        num_active_tiles: active_tiles as u32,
                        dir_mode: TILE_MIX_DIR_PULLBACK,
                        num_stems: 1,
                        block_wave: block_idx,
                        num_quads: q_count as u32,
                        _pad1: 0,
                    },
                    &out_du,
                    &tile_descriptors,
                    &mut cur_dlf,
                )?;
            }
            let exit_len = wg_x * EXIT_ADJ_BOUNDARY_VEC4_STRIDE;
            run_adjoint_scan_wave_into(
                &AdjointScanInput {
                    uniforms: AdjointScanUniforms {
                        num_frames: chunk_frames as u32,
                        num_tiles: chunk_tiles as u32,
                        num_quads: q_count as u32,
                        num_stems: 1,
                        pass_mode: 2,
                        soft_rect_eps: SOFT_RECT_EPS,
                        tiny_crossing_eps: TINY_CROSSING_EPS,
                        block_idx,
                    },
                    core_inputs: &cascade.core_inputs,
                    quad_params: &quad_params,
                    tile_checkpoints: &cascade.tile_checkpoints,
                    d_loss_d_features: &cur_dlf,
                    feature_outputs: &cascade.feature_outputs,
                    exit_adj_boundary: if has_next {
                        Some(&wave_exit_adj[block_idx as usize])
                    } else {
                        None
                    },
                },
                &mut out_du,
                &mut out_pgrad,
                &mut entry_adj_buf[..exit_len],
            )?;
            if has_prev {
                update_entry_boundary_carry(
                    &mut wave_exit_adj[block_idx as usize],
                    &entry_adj_buf[..exit_len],
                    wg_x,
                );
            }
            for q_local in 0..wg_x {
                let q = resolve_quad_idx(block_idx, q_local, q_count);
                if q >= q_count {
                    continue;
                }
                for tile in 0..chunk_tiles {
                    add_v4_tile_param_grads_to_quad(
                        &model.core_quads[q],
                        block_idx,
                        &out_pgrad,
                        (q * chunk_tiles + tile) * QUAD_PARAMS_VEC4_STRIDE,
                        &mut grads.core_quads[q],
                    );
                }
            }
        }
        if active_tiles > 0 {
            if let Some((dst_part, tile_off_global, total_tiles)) = deferred_tile_partials {
                compute_tile_partial_weight_grads_into(
                    chunk_frames,
                    chunk_tiles,
                    active_tiles,
                    1,
                    q_count,
                    &out_du,
                    &tile_descriptors,
                    &cascade.feature_outputs,
                    dst_part,
                    tile_off_global,
                    total_tiles,
                    active_tiles,
                );
            } else {
                let tw = compute_tile_weight_grads_direct(
                    chunk_frames,
                    chunk_tiles,
                    active_tiles,
                    1,
                    q_count,
                    &out_du,
                    &tile_descriptors,
                    &cascade.feature_outputs,
                );
                add_wave_tile_weight_grads(model, q_count, active_tiles, &tw, &mut grads.tiles);
            }
        }
    } else {
        for block_idx in (0..4_u32).rev() {
            let wg_x = block_quad_count(block_idx as usize, q_count);
            if wg_x == 0 {
                continue;
            }
            if block_idx < 3 && active_tiles > 0 {
                let pb = runner.tile_mix_fwd_adj(&TileMixInput {
                    uniforms: TileMixUniforms {
                        num_frames: chunk_frames as u32,
                        num_tiles: chunk_tiles as u32,
                        num_active_tiles: active_tiles as u32,
                        dir_mode: TILE_MIX_DIR_PULLBACK,
                        num_stems: 1,
                        block_wave: block_idx,
                        num_quads: q_count as u32,
                        _pad1: 0,
                    },
                    block_inputs_or_d_loss_d_inputs: &out_du,
                    tile_descriptors: &tile_descriptors,
                    feature_outputs: &cascade.feature_outputs,
                    tile_weight_grads: &[],
                    d_loss_d_features: &cur_dlf,
                })?;
                cur_dlf = pb.d_loss_d_features;
            }
            let adj_out = runner.adjoint_scan_256(&AdjointScanInput {
                uniforms: AdjointScanUniforms {
                    num_frames: chunk_frames as u32,
                    num_tiles: chunk_tiles as u32,
                    num_quads: q_count as u32,
                    num_stems: 1,
                    pass_mode: 2,
                    soft_rect_eps: SOFT_RECT_EPS,
                    tiny_crossing_eps: TINY_CROSSING_EPS,
                    block_idx,
                },
                core_inputs: &cascade.core_inputs,
                quad_params: &quad_params,
                tile_checkpoints: &cascade.tile_checkpoints,
                d_loss_d_features: &cur_dlf,
                feature_outputs: &cascade.feature_outputs,
                exit_adj_boundary: if has_next {
                    Some(&wave_exit_adj[block_idx as usize])
                } else {
                    None
                },
            })?;
            if has_prev {
                update_entry_boundary_carry(
                    &mut wave_exit_adj[block_idx as usize],
                    &adj_out.entry_adj_boundary,
                    wg_x,
                );
            }
            for q_local in 0..wg_x {
                let q = resolve_quad_idx(block_idx, q_local, q_count);
                if q >= q_count {
                    continue;
                }
                let ds = q * chunk_frames * CORE_INPUT_VEC4_STRIDE;
                let dc = chunk_frames * CORE_INPUT_VEC4_STRIDE;
                out_du[ds..ds + dc].copy_from_slice(&adj_out.d_loss_d_inputs[ds..ds + dc]);
                for tile in 0..chunk_tiles {
                    add_v4_tile_param_grads_to_quad(
                        &model.core_quads[q],
                        block_idx,
                        &adj_out.param_grads,
                        (q * chunk_tiles + tile) * QUAD_PARAMS_VEC4_STRIDE,
                        &mut grads.core_quads[q],
                    );
                }
            }
        }

        if active_tiles > 0 {
            let u_part = TileMixUniforms {
                num_frames: chunk_frames as u32,
                num_tiles: chunk_tiles as u32,
                num_active_tiles: active_tiles as u32,
                dir_mode: TILE_MIX_DIR_PARTIAL_WEIGHTS,
                num_stems: 1,
                block_wave: BLOCK_WAVE_ALL,
                num_quads: q_count as u32,
                _pad1: 0,
            };
            let part = runner.tile_mix_fwd_adj(&TileMixInput {
                uniforms: u_part,
                block_inputs_or_d_loss_d_inputs: &out_du,
                tile_descriptors: &tile_descriptors,
                feature_outputs: &cascade.feature_outputs,
                tile_weight_grads: &[],
                d_loss_d_features: &cur_dlf,
            })?;
            if let Some((dst_part, tile_off_global, total_tiles)) = deferred_tile_partials {
                for tile in 0..active_tiles {
                    for ft in 0..chunk_tiles {
                        let src_b =
                            (active_tiles + tile * chunk_tiles + ft) * TILE_WEIGHT_GRAD_FLOATS;
                        let dst_b = (active_tiles + tile * total_tiles + (tile_off_global + ft))
                            * TILE_WEIGHT_GRAD_FLOATS;
                        dst_part[dst_b..dst_b + TILE_WEIGHT_GRAD_FLOATS].copy_from_slice(
                            &part.tile_weight_grads[src_b..src_b + TILE_WEIGHT_GRAD_FLOATS],
                        );
                    }
                }
            } else {
                let red = runner.tile_mix_fwd_adj(&TileMixInput {
                    uniforms: TileMixUniforms {
                        dir_mode: TILE_MIX_DIR_REDUCE_WEIGHTS,
                        ..u_part
                    },
                    block_inputs_or_d_loss_d_inputs: &out_du,
                    tile_descriptors: &tile_descriptors,
                    feature_outputs: &cascade.feature_outputs,
                    tile_weight_grads: &part.tile_weight_grads,
                    d_loss_d_features: &cur_dlf,
                })?;
                add_wave_tile_weight_grads(
                    model,
                    q_count,
                    active_tiles,
                    &red.tile_weight_grads[..active_tiles * TILE_WEIGHT_GRAD_FLOATS],
                    &mut grads.tiles,
                );
            }
        }
    }

    let num_front = front_svf_count_for_quads(q_count).min(3);
    let mut d_front_feats = vec![[0.0_f32; 4]; num_front * chunk_frames * FEATURE_VEC4_STRIDE];
    for (fi, &cq) in SONA_V4_FRONT_SVF_SLOTS[..num_front].iter().enumerate() {
        for t in 0..chunk_frames {
            let in_idx = (cq * chunk_frames + t) * CORE_INPUT_VEC4_STRIDE;
            let f_idx = (fi * chunk_frames + t) * FEATURE_VEC4_STRIDE;
            d_front_feats[f_idx + 2] = out_du[in_idx];
            d_front_feats[f_idx + 3] = out_du[in_idx + 1];
        }
    }
    let front_params = pack_front_svf_params(model, num_front, rho_core);
    let front_adj_input = AdjointScanInput {
        uniforms: AdjointScanUniforms {
            num_frames: chunk_frames as u32,
            num_tiles: chunk_tiles as u32,
            num_quads: num_front as u32,
            num_stems: 1,
            pass_mode: 2,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            block_idx: BLOCK_IDX_DIRECT_LINEAR,
        },
        core_inputs: &cascade.front_svf_inputs,
        quad_params: &front_params,
        tile_checkpoints: &cascade.front_svf_checkpoints,
        d_loss_d_features: &d_front_feats,
        feature_outputs: &cascade.front_svf_outputs,
        exit_adj_boundary: if has_next { Some(front_exit_adj) } else { None },
    };
    let (front_du_slice, front_adj_keep): (&[[f32; 4]], Option<crate::runner::AdjointScanOutput>) =
        if is_cpu {
            let f_du_len = num_front * chunk_frames * CORE_INPUT_VEC4_STRIDE;
            let f_pg_len = num_front * chunk_tiles * QUAD_PARAMS_VEC4_STRIDE;
            let f_ex_len = num_front * EXIT_ADJ_BOUNDARY_VEC4_STRIDE;
            let front_du = &mut cur_dlf[..f_du_len];
            let mut front_pgrad = vec![[0.0_f32; 4]; f_pg_len];
            let mut front_entry_buf = vec![[0.0_f32; 4]; f_ex_len];
            run_adjoint_scan_wave_into(
                &front_adj_input,
                front_du,
                &mut front_pgrad,
                &mut front_entry_buf,
            )?;
            if has_prev {
                update_entry_boundary_carry(front_exit_adj, &front_entry_buf, num_front);
            }
            for fi in 0..num_front {
                for tile in 0..chunk_tiles {
                    add_v4_front_svf_param_grads(
                        &model.front_svf[fi],
                        &front_pgrad,
                        (fi * chunk_tiles + tile) * QUAD_PARAMS_VEC4_STRIDE,
                        &mut grads.front_svf[fi],
                    );
                }
            }
            (&cur_dlf[..f_du_len], None)
        } else {
            let front_adj = runner.adjoint_scan_256(&front_adj_input)?;
            if has_prev {
                update_entry_boundary_carry(
                    front_exit_adj,
                    &front_adj.entry_adj_boundary,
                    num_front,
                );
            }
            for fi in 0..num_front {
                for tile in 0..chunk_tiles {
                    add_v4_front_svf_param_grads(
                        &model.front_svf[fi],
                        &front_adj.param_grads,
                        (fi * chunk_tiles + tile) * QUAD_PARAMS_VEC4_STRIDE,
                        &mut grads.front_svf[fi],
                    );
                }
            }
            (&[], Some(front_adj))
        };
    let front_du_ref: &[[f32; 4]] = match &front_adj_keep {
        Some(a) => &a.d_loss_d_inputs,
        None => front_du_slice,
    };

    let mut g_core_ux_l = vec![0.0_f64; chunk_frames];
    let mut g_core_ux_r = vec![0.0_f64; chunk_frames];
    let mut d_cb_l = if collect_cb {
        vec![[0.0_f64; 4]; q_count * chunk_frames]
    } else {
        Vec::new()
    };
    let mut d_cb_r = if collect_cb {
        vec![[0.0_f64; 4]; q_count * chunk_frames]
    } else {
        Vec::new()
    };
    for q in 0..q_count {
        let front_slot = SONA_V4_FRONT_SVF_SLOTS[..num_front]
            .iter()
            .position(|&sq| sq == q);
        for t in 0..chunk_frames {
            let (gin_l, gin_r) = if let Some(fi) = front_slot {
                let f_in_idx = (fi * chunk_frames + t) * CORE_INPUT_VEC4_STRIDE;
                (front_du_ref[f_in_idx], front_du_ref[f_in_idx + 1])
            } else {
                let in_idx = (q * chunk_frames + t) * CORE_INPUT_VEC4_STRIDE;
                (out_du[in_idx], out_du[in_idx + 1])
            };
            let cb_opt = if collect_cb {
                Some((d_cb_l.as_mut_slice(), d_cb_r.as_mut_slice()))
            } else {
                None
            };
            let (add_l, add_r) = backprop_local_core_input_frame(
                model,
                q,
                t,
                chunk_frames,
                c_ux_l[t],
                c_ux_r[t],
                gin_l,
                gin_r,
                &mut grads.core_quads[q],
                cb_opt,
            );
            g_core_ux_l[t] += add_l;
            g_core_ux_r[t] += add_r;
        }
    }

    Ok((g_core_ux_l, g_core_ux_r, d_cb_l, d_cb_r))
}

#[allow(clippy::too_many_arguments)]
pub(in crate::solver::pass2_opt) fn reduce_deferred_tile_weight_grads(
    runner: &TrainRunner,
    model: &SonaModelF64,
    q_count: usize,
    active_tiles: usize,
    rho_core: f64,
    n_core: usize,
    total_tiles: usize,
    all_part_tw: &[f32],
    grads: &mut Pass2ParamGrads,
) -> Result<(), TrainError> {
    if active_tiles == 0 || total_tiles == 0 {
        return Ok(());
    }
    let (_, tile_descriptors) = pack_wave_quads_and_tiles(model, q_count, active_tiles, rho_core);
    let red = runner.tile_mix_fwd_adj(&TileMixInput {
        uniforms: TileMixUniforms {
            num_frames: n_core as u32,
            num_tiles: total_tiles as u32,
            num_active_tiles: active_tiles as u32,
            dir_mode: TILE_MIX_DIR_REDUCE_WEIGHTS,
            num_stems: 1,
            block_wave: BLOCK_WAVE_ALL,
            num_quads: q_count as u32,
            _pad1: 0,
        },
        block_inputs_or_d_loss_d_inputs: &[],
        tile_descriptors: &tile_descriptors,
        feature_outputs: &[],
        tile_weight_grads: all_part_tw,
        d_loss_d_features: &[],
    })?;
    add_wave_tile_weight_grads(
        model,
        q_count,
        active_tiles,
        &red.tile_weight_grads[..active_tiles * TILE_WEIGHT_GRAD_FLOATS],
        &mut grads.tiles,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::pass2_opt::eval::macro_stream::core_chunk::{
        run_core_and_front_chunk_forward, sample_core_chunk_test_bundle,
    };

    #[test]
    fn test_core_chunk_adjoint_deferred_tiles_carries_and_auto_detect_parity() {
        let chunk_len = TILE_FRAMES;
        let crate::solver::pass2_opt::eval::macro_stream::core_chunk::CoreChunkTestBundle {
            model,
            ux_l,
            ux_r,
            cb_l,
            cb_r,
        } = sample_core_chunk_test_bundle(chunk_len);
        let q_count = 6_usize;
        let active_tiles = 13_usize;
        let rho_core = 0.999_2_f64;
        let cpu = TrainRunner::cpu();
        let fwd = run_core_and_front_chunk_forward(
            &cpu,
            &model,
            q_count,
            active_tiles,
            rho_core,
            &ux_l,
            &ux_r,
            Some((&cb_l, &cb_r)),
            None,
            None,
            false,
            false,
            true,
        )
        .unwrap();

        let d_feats: Vec<[f32; 4]> = (0..q_count * chunk_len * FEATURE_VEC4_STRIDE)
            .map(|i| {
                let b = ((i % 7) as f32 - 3.0) * 0.03;
                [b, -0.5 * b, 0.25 * b, 0.1 * b]
            })
            .collect();

        let make_carries = || {
            let front_exit = vec![[0.01_f32; 4]; 2 * EXIT_ADJ_BOUNDARY_VEC4_STRIDE];
            let wave_exit: [Vec<[f32; 4]>; 4] = core::array::from_fn(|b| {
                let wg = block_quad_count(b, q_count);
                vec![[0.005_f32; 4]; wg * EXIT_ADJ_BOUNDARY_VEC4_STRIDE]
            });
            (front_exit, wave_exit)
        };

        let (mut fe_direct, mut we_direct) = make_carries();
        let mut g_direct = Pass2ParamGrads::with_dims(q_count, 0);
        let (gl_dir, gr_dir, cb_dl, cb_dr) = run_core_and_front_chunk_adjoint(
            &cpu,
            &model,
            q_count,
            active_tiles,
            rho_core,
            &fwd.cascade,
            &d_feats,
            &ux_l,
            &ux_r,
            &mut fe_direct,
            &mut we_direct,
            true,
            true,
            true,
            None,
            &mut g_direct,
        )
        .unwrap();
        assert_eq!(cb_dl.len(), q_count * chunk_len);
        assert_eq!(cb_dr.len(), q_count * chunk_len);
        assert!(gl_dir.iter().all(|v| v.is_finite()));
        assert!(gr_dir.iter().all(|v| v.is_finite()));

        let total_tiles = 1_usize;
        let part_len = (active_tiles + active_tiles * total_tiles) * TILE_WEIGHT_GRAD_FLOATS;
        let mut all_part_tw = vec![0.0_f32; part_len];
        let (mut fe_def, mut we_def) = make_carries();
        let mut g_def = Pass2ParamGrads::with_dims(q_count, 0);
        let _ = run_core_and_front_chunk_adjoint(
            &cpu,
            &model,
            q_count,
            active_tiles,
            rho_core,
            &fwd.cascade,
            &d_feats,
            &ux_l,
            &ux_r,
            &mut fe_def,
            &mut we_def,
            true,
            true,
            false,
            Some((&mut all_part_tw, 0, total_tiles)),
            &mut g_def,
        )
        .unwrap();
        reduce_deferred_tile_weight_grads(
            &cpu,
            &model,
            q_count,
            active_tiles,
            rho_core,
            chunk_len,
            total_tiles,
            &all_part_tw,
            &mut g_def,
        )
        .unwrap();
        reduce_deferred_tile_weight_grads(
            &cpu,
            &model,
            q_count,
            0,
            rho_core,
            chunk_len,
            0,
            &[],
            &mut g_def,
        )
        .unwrap();

        for t in 0..active_tiles {
            for r in 0..4 {
                for c in 0..4 {
                    assert!(
                        (g_direct.tiles[t].w_odd_4x4[r][c] - g_def.tiles[t].w_odd_4x4[r][c]).abs()
                            <= 1.0e-5,
                        "tile {t} ({r},{c}) mismatch"
                    );
                }
            }
        }

        let auto = TrainRunner::auto_detect();
        let (mut fe_auto, mut we_auto) = make_carries();
        let mut g_auto = Pass2ParamGrads::with_dims(q_count, 0);
        let (gl_auto, gr_auto, _, _) = run_core_and_front_chunk_adjoint(
            &auto,
            &model,
            q_count,
            active_tiles,
            rho_core,
            &fwd.cascade,
            &d_feats,
            &ux_l,
            &ux_r,
            &mut fe_auto,
            &mut we_auto,
            true,
            true,
            false,
            None,
            &mut g_auto,
        )
        .unwrap();
        for (&a, &b) in gl_dir.iter().zip(&gl_auto) {
            assert!((a - b).abs() <= 1.0e-3);
        }
        for (&a, &b) in gr_dir.iter().zip(&gr_auto) {
            assert!((a - b).abs() <= 1.0e-3);
        }

        let mut auto_part = vec![0.0_f32; part_len];
        let (mut fe_auto_d, mut we_auto_d) = make_carries();
        let mut g_auto_d = Pass2ParamGrads::with_dims(q_count, 0);
        let _ = run_core_and_front_chunk_adjoint(
            &auto,
            &model,
            q_count,
            active_tiles,
            rho_core,
            &fwd.cascade,
            &d_feats,
            &ux_l,
            &ux_r,
            &mut fe_auto_d,
            &mut we_auto_d,
            true,
            true,
            false,
            Some((&mut auto_part, 0, total_tiles)),
            &mut g_auto_d,
        )
        .unwrap();
        reduce_deferred_tile_weight_grads(
            &auto,
            &model,
            q_count,
            active_tiles,
            rho_core,
            chunk_len,
            total_tiles,
            &auto_part,
            &mut g_auto_d,
        )
        .unwrap();
        for t in 0..active_tiles {
            for r in 0..4 {
                for c in 0..4 {
                    assert!(
                        (g_auto.tiles[t].w_odd_4x4[r][c] - g_auto_d.tiles[t].w_odd_4x4[r][c]).abs()
                            <= 1.0e-4
                    );
                }
            }
        }
    }
}
