//! Chunked forward `FrontSvfPreBank` + `CoreQuad` + `InterBlockTile` execution (`SPEC.md` §3.2).

use dnam_kernels::{SOFT_RECT_EPS, SONA_V4_FRONT_SVF_SLOTS, TINY_CROSSING_EPS};

use crate::cpu::core_and_adjoint::run_fused_core_scan_wave_into;
use crate::cpu::tile_mix::run_tile_mix_forward_in_place;
use crate::error::TrainError;
use crate::gpu::abi::{
    BLOCK_IDX_DIRECT_LINEAR, CORE_INPUT_VEC4_STRIDE, FEATURE_VEC4_STRIDE, FusedScanUniforms,
    TILE_CKPT_VEC4_STRIDE, TILE_FRAMES, TILE_MIX_DIR_FORWARD, TileMixUniforms, block_quad_count,
    resolve_quad_idx,
};
use crate::runner::TrainRunner;
use crate::runner::types::{FusedCoreScanInput, TileMixInput};

use crate::solver::model::SonaModelF64;
use crate::solver::model::cascade::{
    CausalCascadeOutput, front_svf_count_for_quads, pack_front_svf_params,
    pack_wave_quads_and_tiles, sanitize_unit_f64,
};

pub(in crate::solver::pass2_opt) type CrossbarAddSlices<'a> = (&'a [[f64; 4]], &'a [[f64; 4]]);

pub(in crate::solver::pass2_opt) struct CoreChunkForwardOut {
    pub cascade: CausalCascadeOutput,
    pub next_front_ckpt: Vec<[f32; 4]>,
    pub next_wave_ckpt: Vec<[f32; 4]>,
}

fn build_wave_seed_ckpts(
    seed_opt: Option<&[[f32; 4]]>,
    num_quads: usize,
    local_tiles: usize,
) -> Option<Vec<[f32; 4]>> {
    let seed = seed_opt?;
    let mut out = vec![[0.0_f32; 4]; num_quads * local_tiles * TILE_CKPT_VEC4_STRIDE];
    for q in 0..num_quads {
        let src_s = q * TILE_CKPT_VEC4_STRIDE;
        let dst_s = (q * local_tiles + 1) * TILE_CKPT_VEC4_STRIDE;
        if src_s + TILE_CKPT_VEC4_STRIDE <= seed.len() {
            out[dst_s..dst_s + TILE_CKPT_VEC4_STRIDE]
                .copy_from_slice(&seed[src_s..src_s + TILE_CKPT_VEC4_STRIDE]);
        }
    }
    Some(out)
}

fn extract_exit_ckpt(
    all_ckpts: &[[f32; 4]],
    num_quads: usize,
    local_tiles: usize,
    exit_tile: usize,
) -> Vec<[f32; 4]> {
    let mut out = vec![[0.0_f32; 4]; num_quads * TILE_CKPT_VEC4_STRIDE];
    for q in 0..num_quads {
        let src_s = (q * local_tiles + exit_tile) * TILE_CKPT_VEC4_STRIDE;
        let dst_s = q * TILE_CKPT_VEC4_STRIDE;
        if src_s + TILE_CKPT_VEC4_STRIDE <= all_ckpts.len() {
            out[dst_s..dst_s + TILE_CKPT_VEC4_STRIDE]
                .copy_from_slice(&all_ckpts[src_s..src_s + TILE_CKPT_VEC4_STRIDE]);
        }
    }
    out
}

fn strip_pad_frames<T: Copy>(
    src: &[T],
    num_quads: usize,
    local_frames: usize,
    lead_pad: usize,
    chunk_frames: usize,
    stride: usize,
    zero: T,
) -> Vec<T> {
    let mut out = vec![zero; num_quads * chunk_frames * stride];
    for q in 0..num_quads {
        let src_off = (q * local_frames + lead_pad) * stride;
        let dst_off = q * chunk_frames * stride;
        let cnt = chunk_frames * stride;
        out[dst_off..dst_off + cnt].copy_from_slice(&src[src_off..src_off + cnt]);
    }
    out
}

fn strip_pad_ckpts(
    src: &[[f32; 4]],
    num_quads: usize,
    local_tiles: usize,
    tile_off: usize,
    chunk_tiles: usize,
) -> Vec<[f32; 4]> {
    let mut out = vec![[0.0_f32; 4]; num_quads * chunk_tiles * TILE_CKPT_VEC4_STRIDE];
    for q in 0..num_quads {
        let src_off = (q * local_tiles + tile_off) * TILE_CKPT_VEC4_STRIDE;
        let dst_off = q * chunk_tiles * TILE_CKPT_VEC4_STRIDE;
        let cnt = chunk_tiles * TILE_CKPT_VEC4_STRIDE;
        out[dst_off..dst_off + cnt].copy_from_slice(&src[src_off..src_off + cnt]);
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(in crate::solver::pass2_opt) fn run_core_and_front_chunk_forward(
    runner: &TrainRunner,
    model: &SonaModelF64,
    q_count: usize,
    active_tiles: usize,
    rho_core: f64,
    c_ux_l: &[f64],
    c_ux_r: &[f64],
    crossbar_add: Option<CrossbarAddSlices<'_>>,
    front_seed_ckpt: Option<&[[f32; 4]]>,
    wave_seed_ckpt: Option<&[[f32; 4]]>,
    has_prev: bool,
    has_next: bool,
    need_checkpoints: bool,
) -> Result<CoreChunkForwardOut, TrainError> {
    let chunk_frames = c_ux_l.len().min(c_ux_r.len());
    let chunk_tiles = chunk_frames.div_ceil(TILE_FRAMES);
    let tile_off = usize::from(has_prev);
    let lead_pad = if has_prev { TILE_FRAMES } else { 0 };
    let tail_pad = usize::from(has_next);
    let local_frames = lead_pad + chunk_frames + tail_pad;
    let local_tiles = tile_off + chunk_tiles + tail_pad;

    let mut local_base_in = vec![[0.0_f32; 4]; q_count * local_frames * CORE_INPUT_VEC4_STRIDE];
    for q in 0..q_count {
        let quad = &model.core_quads[q];
        let in_mid: [f64; 4] =
            core::array::from_fn(|d| sanitize_unit_f64(quad.in_mid_weight[d], -16.0, 16.0, 0.0));
        let in_side: [f64; 4] =
            core::array::from_fn(|d| sanitize_unit_f64(quad.in_side_weight[d], -16.0, 16.0, 0.0));
        for t in 0..chunk_frames {
            let ul = sanitize_unit_f64(c_ux_l[t], -1.0e6, 1.0e6, 0.0);
            let ur = sanitize_unit_f64(c_ux_r[t], -1.0e6, 1.0e6, 0.0);
            let mid = 0.5 * (ul + ur);
            let side = 0.5 * (ul - ur);
            let cb_idx = q * chunk_frames + t;
            let (cb_l, cb_r) = match crossbar_add {
                Some((cl, cr)) if cb_idx < cl.len() && cb_idx < cr.len() => {
                    (cl[cb_idx], cr[cb_idx])
                }
                _ => ([0.0; 4], [0.0; 4]),
            };
            let mut acc_l = [0.0_f32; 4];
            let mut acc_r = [0.0_f32; 4];
            for d in 0..4 {
                acc_l[d] = (in_mid[d] * mid + in_side[d] * side + cb_l[d]) as f32;
                acc_r[d] = (in_mid[d] * mid - in_side[d] * side + cb_r[d]) as f32;
            }
            let base = (q * local_frames + lead_pad + t) * CORE_INPUT_VEC4_STRIDE;
            local_base_in[base] = acc_l;
            local_base_in[base + 1] = acc_r;
        }
    }

    let num_front = front_svf_count_for_quads(q_count).min(3);
    let mut local_front_in = vec![[0.0_f32; 4]; num_front * local_frames * CORE_INPUT_VEC4_STRIDE];
    for (fi, &cq) in SONA_V4_FRONT_SVF_SLOTS[..num_front].iter().enumerate() {
        let src_off = (cq * local_frames + lead_pad) * CORE_INPUT_VEC4_STRIDE;
        let dst_off = (fi * local_frames + lead_pad) * CORE_INPUT_VEC4_STRIDE;
        let cnt = chunk_frames * CORE_INPUT_VEC4_STRIDE;
        local_front_in[dst_off..dst_off + cnt]
            .copy_from_slice(&local_base_in[src_off..src_off + cnt]);
    }
    let front_params = pack_front_svf_params(model, num_front, rho_core);
    let front_seed_padded = if has_prev {
        build_wave_seed_ckpts(front_seed_ckpt, num_front, local_tiles)
    } else {
        None
    };
    let front_scan = runner.fused_core_scan_256(&FusedCoreScanInput {
        uniforms: FusedScanUniforms {
            num_frames: local_frames as u32,
            num_tiles: local_tiles as u32,
            num_quads: num_front as u32,
            num_stems: 1,
            tile_start: tile_off as u32,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            block_idx: BLOCK_IDX_DIRECT_LINEAR,
        },
        core_inputs: &local_front_in,
        quad_params: &front_params,
        initial_checkpoints: front_seed_padded.as_deref(),
    })?;
    for (fi, &cq) in SONA_V4_FRONT_SVF_SLOTS[..num_front].iter().enumerate() {
        for t in 0..chunk_frames {
            let f_base = (fi * local_frames + lead_pad + t) * FEATURE_VEC4_STRIDE;
            let in_base = (cq * local_frames + lead_pad + t) * CORE_INPUT_VEC4_STRIDE;
            local_base_in[in_base] = front_scan.feature_outputs[f_base + 2];
            local_base_in[in_base + 1] = front_scan.feature_outputs[f_base + 3];
        }
    }
    let next_front_ckpt = if has_next {
        extract_exit_ckpt(
            &front_scan.tile_checkpoints,
            num_front,
            local_tiles,
            tile_off + chunk_tiles,
        )
    } else {
        Vec::new()
    };

    let (quad_params, tile_descriptors) =
        pack_wave_quads_and_tiles(model, q_count, active_tiles, rho_core);
    let mut local_core_in = local_base_in;
    let mut local_feat_out = vec![[0.0_f32; 4]; q_count * local_frames * FEATURE_VEC4_STRIDE];
    let mut local_wave_ckpts = vec![[0.0_f32; 4]; q_count * local_tiles * TILE_CKPT_VEC4_STRIDE];
    let wave_seed_padded = if has_prev {
        build_wave_seed_ckpts(wave_seed_ckpt, q_count, local_tiles)
    } else {
        None
    };

    let is_cpu = matches!(runner, TrainRunner::Cpu(_));
    for block_idx in 0..4_u32 {
        let wg_x = block_quad_count(block_idx as usize, q_count);
        if wg_x == 0 {
            continue;
        }
        if is_cpu {
            if block_idx > 0 && active_tiles > 0 {
                run_tile_mix_forward_in_place(
                    &TileMixUniforms {
                        num_frames: local_frames as u32,
                        num_tiles: local_tiles as u32,
                        num_active_tiles: active_tiles as u32,
                        dir_mode: TILE_MIX_DIR_FORWARD,
                        num_stems: 1,
                        block_wave: block_idx,
                        num_quads: q_count as u32,
                        _pad1: 0,
                    },
                    &mut local_core_in,
                    &tile_descriptors,
                    &local_feat_out,
                )?;
            }
            let ckpt_opt =
                (need_checkpoints || has_next).then_some(local_wave_ckpts.as_mut_slice());
            run_fused_core_scan_wave_into(
                &FusedCoreScanInput {
                    uniforms: FusedScanUniforms {
                        num_frames: local_frames as u32,
                        num_tiles: local_tiles as u32,
                        num_quads: q_count as u32,
                        num_stems: 1,
                        tile_start: tile_off as u32,
                        soft_rect_eps: SOFT_RECT_EPS,
                        tiny_crossing_eps: TINY_CROSSING_EPS,
                        block_idx,
                    },
                    core_inputs: &local_core_in,
                    quad_params: &quad_params,
                    initial_checkpoints: wave_seed_padded.as_deref(),
                },
                ckpt_opt,
                &mut local_feat_out,
            )?;
            continue;
        }
        if block_idx > 0 && active_tiles > 0 {
            let mixed = runner.tile_mix_fwd_adj(&TileMixInput {
                uniforms: TileMixUniforms {
                    num_frames: local_frames as u32,
                    num_tiles: local_tiles as u32,
                    num_active_tiles: active_tiles as u32,
                    dir_mode: TILE_MIX_DIR_FORWARD,
                    num_stems: 1,
                    block_wave: block_idx,
                    num_quads: q_count as u32,
                    _pad1: 0,
                },
                block_inputs_or_d_loss_d_inputs: &local_core_in,
                tile_descriptors: &tile_descriptors,
                feature_outputs: &local_feat_out,
                tile_weight_grads: &[],
                d_loss_d_features: &[],
            })?;
            local_core_in = mixed.block_inputs_or_d_loss_d_inputs;
        }
        let scan_out = runner.fused_core_scan_256(&FusedCoreScanInput {
            uniforms: FusedScanUniforms {
                num_frames: local_frames as u32,
                num_tiles: local_tiles as u32,
                num_quads: q_count as u32,
                num_stems: 1,
                tile_start: tile_off as u32,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                block_idx,
            },
            core_inputs: &local_core_in,
            quad_params: &quad_params,
            initial_checkpoints: wave_seed_padded.as_deref(),
        })?;
        for q_local in 0..wg_x {
            let q = resolve_quad_idx(block_idx, q_local, q_count);
            if q >= q_count {
                continue;
            }
            let fs = q * local_frames * FEATURE_VEC4_STRIDE;
            let fc = local_frames * FEATURE_VEC4_STRIDE;
            local_feat_out[fs..fs + fc].copy_from_slice(&scan_out.feature_outputs[fs..fs + fc]);
            if need_checkpoints || has_next {
                let cs = q * local_tiles * TILE_CKPT_VEC4_STRIDE;
                let cc = local_tiles * TILE_CKPT_VEC4_STRIDE;
                local_wave_ckpts[cs..cs + cc]
                    .copy_from_slice(&scan_out.tile_checkpoints[cs..cs + cc]);
            }
        }
    }

    let next_wave_ckpt = if has_next {
        extract_exit_ckpt(
            &local_wave_ckpts,
            q_count,
            local_tiles,
            tile_off + chunk_tiles,
        )
    } else {
        Vec::new()
    };

    let cascade = CausalCascadeOutput {
        core_inputs: if need_checkpoints {
            strip_pad_frames(
                &local_core_in,
                q_count,
                local_frames,
                lead_pad,
                chunk_frames,
                CORE_INPUT_VEC4_STRIDE,
                [0.0; 4],
            )
        } else {
            Vec::new()
        },
        tile_checkpoints: if need_checkpoints {
            strip_pad_ckpts(
                &local_wave_ckpts,
                q_count,
                local_tiles,
                tile_off,
                chunk_tiles,
            )
        } else {
            Vec::new()
        },
        feature_outputs: strip_pad_frames(
            &local_feat_out,
            q_count,
            local_frames,
            lead_pad,
            chunk_frames,
            FEATURE_VEC4_STRIDE,
            [0.0; 4],
        ),
        front_svf_inputs: if need_checkpoints {
            strip_pad_frames(
                &local_front_in,
                num_front,
                local_frames,
                lead_pad,
                chunk_frames,
                CORE_INPUT_VEC4_STRIDE,
                [0.0; 4],
            )
        } else {
            Vec::new()
        },
        front_svf_checkpoints: if need_checkpoints {
            strip_pad_ckpts(
                &front_scan.tile_checkpoints,
                num_front,
                local_tiles,
                tile_off,
                chunk_tiles,
            )
        } else {
            Vec::new()
        },
        front_svf_outputs: if need_checkpoints {
            strip_pad_frames(
                &front_scan.feature_outputs,
                num_front,
                local_frames,
                lead_pad,
                chunk_frames,
                FEATURE_VEC4_STRIDE,
                [0.0; 4],
            )
        } else {
            Vec::new()
        },
    };
    Ok(CoreChunkForwardOut {
        cascade,
        next_front_ckpt,
        next_wave_ckpt,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::pass2_opt::eval::macro_stream::core_chunk::sample_core_chunk_test_bundle;

    #[test]
    fn test_core_chunk_forward_chunked_boundaries_crossbar_and_auto_detect_parity() {
        let crate::solver::pass2_opt::eval::macro_stream::core_chunk::CoreChunkTestBundle {
            model,
            ux_l,
            ux_r,
            cb_l,
            cb_r,
        } = sample_core_chunk_test_bundle(2 * TILE_FRAMES);
        let q_count = 6_usize;
        let active_tiles = 13_usize;
        let rho_core = 0.999_2_f64;
        let cpu = TrainRunner::cpu();

        let full = run_core_and_front_chunk_forward(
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
            false,
        )
        .unwrap();
        assert!(full.cascade.core_inputs.is_empty());
        assert!(full.next_front_ckpt.is_empty());
        assert!(full.next_wave_ckpt.is_empty());

        let c0_cb_l: Vec<[f64; 4]> = (0..q_count)
            .flat_map(|q| {
                let s = q * 2 * TILE_FRAMES;
                cb_l[s..s + TILE_FRAMES].iter().copied()
            })
            .collect();
        let c0_cb_r: Vec<[f64; 4]> = (0..q_count)
            .flat_map(|q| {
                let s = q * 2 * TILE_FRAMES;
                cb_r[s..s + TILE_FRAMES].iter().copied()
            })
            .collect();
        let c1_cb_l: Vec<[f64; 4]> = (0..q_count)
            .flat_map(|q| {
                let s = q * 2 * TILE_FRAMES + TILE_FRAMES;
                cb_l[s..s + TILE_FRAMES].iter().copied()
            })
            .collect();
        let c1_cb_r: Vec<[f64; 4]> = (0..q_count)
            .flat_map(|q| {
                let s = q * 2 * TILE_FRAMES + TILE_FRAMES;
                cb_r[s..s + TILE_FRAMES].iter().copied()
            })
            .collect();

        let c0 = run_core_and_front_chunk_forward(
            &cpu,
            &model,
            q_count,
            active_tiles,
            rho_core,
            &ux_l[..TILE_FRAMES],
            &ux_r[..TILE_FRAMES],
            Some((&c0_cb_l, &c0_cb_r)),
            None,
            None,
            false,
            true,
            true,
        )
        .unwrap();
        assert!(!c0.next_front_ckpt.is_empty());
        assert!(!c0.next_wave_ckpt.is_empty());

        let c1 = run_core_and_front_chunk_forward(
            &cpu,
            &model,
            q_count,
            active_tiles,
            rho_core,
            &ux_l[TILE_FRAMES..],
            &ux_r[TILE_FRAMES..],
            Some((&c1_cb_l, &c1_cb_r)),
            Some(&c0.next_front_ckpt),
            Some(&c0.next_wave_ckpt),
            true,
            true,
            true,
        )
        .unwrap();
        for q in 0..q_count {
            for t in 0..TILE_FRAMES {
                let full_idx = (q * 2 * TILE_FRAMES + TILE_FRAMES + t) * FEATURE_VEC4_STRIDE;
                let c1_idx = (q * TILE_FRAMES + t) * FEATURE_VEC4_STRIDE;
                for s in 0..FEATURE_VEC4_STRIDE {
                    for c in 0..4 {
                        let d = (full.cascade.feature_outputs[full_idx + s][c]
                            - c1.cascade.feature_outputs[c1_idx + s][c])
                            .abs();
                        assert!(d <= 1.0e-5, "chunked forward diff q={q} t={t} s={s}: {d}");
                    }
                }
            }
        }

        let auto = TrainRunner::auto_detect();
        let auto_c1 = run_core_and_front_chunk_forward(
            &auto,
            &model,
            q_count,
            active_tiles,
            rho_core,
            &ux_l[TILE_FRAMES..],
            &ux_r[TILE_FRAMES..],
            Some((&c1_cb_l, &c1_cb_r)),
            Some(&c0.next_front_ckpt),
            Some(&c0.next_wave_ckpt),
            true,
            true,
            true,
        )
        .unwrap();
        for (idx, (a, b)) in c1
            .cascade
            .feature_outputs
            .iter()
            .zip(&auto_c1.cascade.feature_outputs)
            .enumerate()
        {
            for c in 0..4 {
                let tol = 1.0e-4 * a[c].abs().max(b[c].abs()).max(1.0);
                assert!(
                    (a[c] - b[c]).abs() <= tol,
                    "idx={idx} c={c} cpu={} auto={}",
                    a[c],
                    b[c]
                );
            }
        }
    }
}
