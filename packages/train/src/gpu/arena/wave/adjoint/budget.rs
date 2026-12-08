//! Arena memory budget projection and input validation for wave-batched reverse BPTT.

use core::mem::size_of;

use super::super::super::super::abi::{
    CORE_INPUT_VEC4_STRIDE, EXIT_ADJ_BOUNDARY_VEC4_STRIDE, FEATURE_VEC4_STRIDE,
    QUAD_PARAMS_VEC4_STRIDE, TILE_ADJ_BOUNDARY_VEC4_STRIDE, TILE_CKPT_VEC4_STRIDE,
    TILE_DESC_VEC4_STRIDE, TILE_FRAMES, TILE_WEIGHT_GRAD_FLOATS, block_quad_count,
};
use super::super::super::ArenaState;
use super::super::chunking::validate_descriptors;
use crate::error::TrainError;
use crate::runner::types::{WaveCoreAdjointInput, front_svf_count_for_quads};

#[derive(Clone, Copy)]
pub(in super::super::super) struct AdjointChunkSpec {
    pub num_stems: usize,
    pub num_quads: usize,
    pub chunk_frames: usize,
    pub active_tiles: usize,
    pub has_prev: bool,
    pub has_front: bool,
}

pub(in super::super::super) fn adjoint_chunk_fits(
    st: &ArenaState,
    spec: AdjointChunkSpec,
    cap: u64,
    budget: u64,
) -> bool {
    let cur_q = (spec.num_stems * spec.num_quads) as u64;
    let f = spec.chunk_frames as u64;
    let tiles = spec.chunk_frames.div_ceil(TILE_FRAMES) as u64;
    let du_bytes = cur_q * f * (CORE_INPUT_VEC4_STRIDE as u64) * 16;
    let params_bytes = cur_q * (QUAD_PARAMS_VEC4_STRIDE as u64) * 16;
    let ckpt_bytes = cur_q * tiles * (TILE_CKPT_VEC4_STRIDE as u64) * 16;
    let feat_bytes = cur_q * f * (FEATURE_VEC4_STRIDE as u64) * 16;
    let pgrad_bytes = cur_q * tiles * (QUAD_PARAMS_VEC4_STRIDE as u64) * 16;
    let max_wg_x = (0..4_usize)
        .map(|b| block_quad_count(b, spec.num_quads))
        .max()
        .unwrap_or(0) as u64;
    let max_slot7_bytes = (spec.num_stems as u64)
        * max_wg_x
        * ((EXIT_ADJ_BOUNDARY_VEC4_STRIDE as u64) + tiles * (TILE_ADJ_BOUNDARY_VEC4_STRIDE as u64))
        * 16;

    let mut updates = [(&st.dummy_tiny, 16_u64); 32];
    updates[0] = (&st.core_inputs, du_bytes);
    updates[1] = (&st.quad_params, params_bytes);
    updates[2] = (&st.tile_checkpoints, ckpt_bytes);
    updates[3] = (&st.d_loss_d_features, feat_bytes);
    updates[4] = (&st.feature_outputs, feat_bytes);
    updates[5] = (&st.d_loss_d_inputs, du_bytes);
    updates[6] = (&st.param_grads, pgrad_bytes);
    updates[7] = (&st.tile_adj_boundaries, max_slot7_bytes);
    updates[8] = (&st.readbacks[0], du_bytes);
    updates[9] = (&st.readbacks[1], pgrad_bytes);
    let mut len = 10_usize;

    if spec.active_tiles > 0 {
        let desc_bytes = (spec.active_tiles * TILE_DESC_VEC4_STRIDE * 16) as u64;
        let tw_bytes = (spec.active_tiles
            * (1 + spec.num_stems * (tiles as usize))
            * TILE_WEIGHT_GRAD_FLOATS
            * size_of::<f32>()) as u64;
        updates[len] = (&st.tile_descriptors, desc_bytes);
        updates[len + 1] = (&st.tile_weight_grads, tw_bytes);
        updates[len + 2] = (&st.readbacks[2], tw_bytes);
        len += 3;
    }
    for b in 0..4_usize {
        let wg_x = block_quad_count(b, spec.num_quads);
        if wg_x > 0 {
            let exit_bytes = (spec.num_stems * wg_x * EXIT_ADJ_BOUNDARY_VEC4_STRIDE * 16) as u64;
            updates[len] = (&st.exit_adj_wave[b], exit_bytes);
            len += 1;
            if spec.has_prev {
                updates[len] = (&st.exit_adj_readbacks[b], exit_bytes);
                len += 1;
            }
        }
    }
    if spec.has_front {
        let num_front = front_svf_count_for_quads(spec.num_quads).min(3);
        let cur_f = (spec.num_stems * num_front) as u64;
        let f_du = cur_f * f * (CORE_INPUT_VEC4_STRIDE as u64) * 16;
        let f_par = cur_f * (QUAD_PARAMS_VEC4_STRIDE as u64) * 16;
        let f_ckpt = cur_f * tiles * (TILE_CKPT_VEC4_STRIDE as u64) * 16;
        let f_feat = cur_f * f * (FEATURE_VEC4_STRIDE as u64) * 16;
        let f_pg = cur_f * tiles * (QUAD_PARAMS_VEC4_STRIDE as u64) * 16;
        let f_desc = (num_front * TILE_DESC_VEC4_STRIDE * 16) as u64;
        let f_exit = cur_f * (EXIT_ADJ_BOUNDARY_VEC4_STRIDE as u64) * 16;
        updates[len] = (&st.front_inputs, f_du);
        updates[len + 1] = (&st.front_params, f_par);
        updates[len + 2] = (&st.front_checkpoints, f_ckpt);
        updates[len + 3] = (&st.front_d_loss_d_features, f_feat);
        updates[len + 4] = (&st.front_features, f_feat);
        updates[len + 5] = (&st.front_d_loss_d_inputs, f_du);
        updates[len + 6] = (&st.front_param_grads, f_pg);
        updates[len + 7] = (&st.front_copy_descriptors, f_desc);
        updates[len + 8] = (&st.front_exit_adj, f_exit);
        updates[len + 9] = (&st.readbacks[3], f_du);
        updates[len + 10] = (&st.readbacks[4], f_pg);
        len += 11;
        if spec.has_prev {
            updates[len] = (&st.exit_adj_readbacks[4], f_exit);
            len += 1;
        }
    }
    let (max_single, total) = st.project_allocations(&updates[..len]);
    max_single <= cap && total <= budget
}

pub(super) fn validate_adjoint_inputs(
    input: &WaveCoreAdjointInput<'_>,
) -> Result<(usize, usize, usize, usize, bool), TrainError> {
    let num_frames = input.num_frames;
    let num_quads = input.num_quads;
    let num_stems = input.num_stems;
    let active_tiles = input.active_tiles;
    if num_frames == 0 || num_stems == 0 || !(1..=10).contains(&num_quads) {
        return Err(TrainError::InvalidDimensions {
            context: "run_wave_core_adjoint",
            expected: 1,
            actual: 0,
        });
    }
    let total_q = num_stems * num_quads;
    let num_tiles = num_frames.div_ceil(TILE_FRAMES);
    if input.core_inputs.len() < total_q * num_frames * CORE_INPUT_VEC4_STRIDE
        || input.quad_params.len() < total_q * QUAD_PARAMS_VEC4_STRIDE
        || input.tile_checkpoints.len() < total_q * num_tiles * TILE_CKPT_VEC4_STRIDE
        || input.d_loss_d_features.len() < total_q * num_frames * FEATURE_VEC4_STRIDE
        || input.feature_outputs.len() < total_q * num_frames * FEATURE_VEC4_STRIDE
    {
        return Err(TrainError::InvalidDimensions {
            context: "run_wave_core_adjoint(buffers)",
            expected: total_q * num_frames * FEATURE_VEC4_STRIDE,
            actual: input.feature_outputs.len(),
        });
    }
    validate_descriptors(
        input.tile_descriptors,
        active_tiles,
        "run_wave_core_adjoint(tile_descriptors)",
    )?;

    let num_front = front_svf_count_for_quads(num_quads).min(3);
    let total_front = num_stems * num_front;
    let has_front = input.front_svf_params.is_some();
    if let Some(fp) = input.front_svf_params {
        let need_fp = total_front * QUAD_PARAMS_VEC4_STRIDE;
        let need_fin = total_front * num_frames * CORE_INPUT_VEC4_STRIDE;
        let need_fckpt = total_front * num_tiles * TILE_CKPT_VEC4_STRIDE;
        let need_ffeat = total_front * num_frames * FEATURE_VEC4_STRIDE;
        let f_in = input
            .front_svf_inputs
            .ok_or(TrainError::InvalidDimensions {
                context: "run_wave_core_adjoint(front_svf_inputs)",
                expected: need_fin,
                actual: 0,
            })?;
        let f_ckpt = input
            .front_svf_checkpoints
            .ok_or(TrainError::InvalidDimensions {
                context: "run_wave_core_adjoint(front_svf_checkpoints)",
                expected: need_fckpt,
                actual: 0,
            })?;
        let f_feat = input
            .front_svf_outputs
            .ok_or(TrainError::InvalidDimensions {
                context: "run_wave_core_adjoint(front_svf_outputs)",
                expected: need_ffeat,
                actual: 0,
            })?;
        if fp.len() < need_fp
            || f_in.len() < need_fin
            || f_ckpt.len() < need_fckpt
            || f_feat.len() < need_ffeat
        {
            return Err(TrainError::InvalidDimensions {
                context: "run_wave_core_adjoint(front_svf_buffers)",
                expected: need_ffeat,
                actual: f_feat.len(),
            });
        }
        if input.has_next
            && let Some(fe) = input.front_exit_adj
            && fe.len() < total_front * EXIT_ADJ_BOUNDARY_VEC4_STRIDE
        {
            return Err(TrainError::InvalidDimensions {
                context: "run_wave_core_adjoint(front_exit_adj)",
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
                    context: "run_wave_core_adjoint(wave_exit_adj)",
                    expected: need_we,
                    actual: slice.len(),
                });
            }
        }
    }
    Ok((num_frames, num_quads, num_stems, num_front, has_front))
}
