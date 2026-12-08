//! `FrontSvfPreBank` GPU adjoint preparation, pass encoding, and `d_crossbar_add` assembly.

use core::mem::size_of_val;

use dnam_kernels::SONA_V4_FRONT_SVF_SLOTS;
use zerocopy::IntoBytes;

use super::super::super::super::abi::{
    AdjointScanUniforms, BLOCK_IDX_DIRECT_LINEAR, BLOCK_WAVE_ALL, CORE_INPUT_VEC4_STRIDE,
    EXIT_ADJ_BOUNDARY_VEC4_STRIDE, FEATURE_VEC4_STRIDE, QUAD_PARAMS_VEC4_STRIDE,
    TILE_ADJ_BOUNDARY_VEC4_STRIDE, TILE_CKPT_VEC4_STRIDE, TILE_MIX_DIR_PULLBACK, TileMixUniforms,
};
use super::super::super::super::context::WgpuContext;
use super::super::super::{ArenaLimits, ArenaState, aligned_upload, create_and_record_pass};
use super::super::chunking::{StemFrameSpan, slice_stem_frame_chunk};
use crate::error::TrainError;
use crate::runner::types::WaveCoreAdjointInput;

pub(super) struct FrontAdjointGpu {
    pub bf_in: wgpu::Buffer,
    pub bf_params: wgpu::Buffer,
    pub bf_ckpt: wgpu::Buffer,
    pub bf_dlf: wgpu::Buffer,
    pub bf_feat: wgpu::Buffer,
    pub bf_du: wgpu::Buffer,
    pub bf_pgrad: wgpu::Buffer,
    pub bf_desc: wgpu::Buffer,
    pub bf_exit: wgpu::Buffer,
    pub f_seed_from_buf: bool,
    pub f_du_bytes: usize,
    pub f_feat_bytes: usize,
    pub f_pgrad_bytes: usize,
    pub f_exit_bytes: u64,
}

pub(super) struct FrontAdjointPass<'a> {
    pub num_front: usize,
    pub cur_stems: usize,
    pub num_quads: usize,
    pub chunk_frames: usize,
    pub chunk_tiles: usize,
    pub sub_has_prev: bool,
    pub soft_rect_eps: f32,
    pub tiny_crossing_eps: f32,
    pub dlf_bytes: usize,
    pub b_du: &'a wgpu::Buffer,
    pub b_dlf: &'a wgpu::Buffer,
    pub b_adj_b: &'a wgpu::Buffer,
    pub b_dummy: &'a wgpu::Buffer,
}

pub(super) fn copy_entry_adj_to_exit_slot(
    encoder: &mut wgpu::CommandEncoder,
    b_adj_b: &wgpu::Buffer,
    b_exit_b: &wgpu::Buffer,
    count: usize,
) {
    const HALF_EXIT_ADJ_VEC4: usize = EXIT_ADJ_BOUNDARY_VEC4_STRIDE / 2;
    let exit_bytes = (count * EXIT_ADJ_BOUNDARY_VEC4_STRIDE * 16) as u64;
    encoder.clear_buffer(b_exit_b, 0, Some(exit_bytes));
    for qw in 0..count {
        let src_off = ((qw * EXIT_ADJ_BOUNDARY_VEC4_STRIDE + HALF_EXIT_ADJ_VEC4) * 16) as u64;
        let dst_off = (qw * EXIT_ADJ_BOUNDARY_VEC4_STRIDE * 16) as u64;
        encoder.copy_buffer_to_buffer(
            b_adj_b,
            src_off,
            b_exit_b,
            dst_off,
            (HALF_EXIT_ADJ_VEC4 * 16) as u64,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_front_adjoint_gpu(
    ctx: &WgpuContext,
    st: &mut ArenaState,
    limits: ArenaLimits,
    input: &WaveCoreAdjointInput<'_>,
    f_params: &[[f32; 4]],
    front_copy_desc: &[[f32; 4]],
    span_du: StemFrameSpan,
    num_front: usize,
    num_tiles: usize,
    tile_base: usize,
    is_top_chunk: bool,
) -> Result<FrontAdjointGpu, TrainError> {
    let dev = ctx.device();
    let queue = ctx.queue();
    let cur_front = span_du.cur_stems * num_front;
    let span_f_du = StemFrameSpan {
        num_quads: num_front,
        ..span_du
    };
    let span_f_feat = StemFrameSpan {
        stride: FEATURE_VEC4_STRIDE,
        ..span_f_du
    };
    let span_f_ckpt = StemFrameSpan {
        total_frames: num_tiles,
        frame_start: tile_base,
        chunk_frames: span_du
            .chunk_frames
            .div_ceil(super::super::super::super::abi::TILE_FRAMES),
        stride: TILE_CKPT_VEC4_STRIDE,
        ..span_f_du
    };
    let sub_f_in = slice_stem_frame_chunk(
        input.front_svf_inputs.expect("validated"),
        span_f_du,
        0,
        [0.0_f32; 4],
    );
    let sub_f_ckpt = slice_stem_frame_chunk(
        input.front_svf_checkpoints.expect("validated"),
        span_f_ckpt,
        0,
        [0.0_f32; 4],
    );
    let sub_f_feat = slice_stem_frame_chunk(
        input.front_svf_outputs.expect("validated"),
        span_f_feat,
        0,
        [0.0_f32; 4],
    );
    let fp_off = span_du.stem_start * num_front * QUAD_PARAMS_VEC4_STRIDE;
    let sub_f_params = &f_params[fp_off..fp_off + cur_front * QUAD_PARAMS_VEC4_STRIDE];
    let f_du_bytes = size_of_val(sub_f_in.as_slice());
    let f_feat_bytes = size_of_val(sub_f_feat.as_slice());
    let f_pgrad_bytes = cur_front * span_f_ckpt.chunk_frames * QUAD_PARAMS_VEC4_STRIDE * 16;
    let f_exit_bytes = (cur_front * EXIT_ADJ_BOUNDARY_VEC4_STRIDE * 16) as u64;

    let bf_in = st.front_inputs.ensure_storage(
        dev,
        f_du_bytes as u64,
        limits.cap_bytes,
        limits.budget_bytes,
        &mut st.allocated_bytes,
    )?;
    let bf_params = st.front_params.ensure_storage(
        dev,
        size_of_val(sub_f_params) as u64,
        limits.cap_bytes,
        limits.budget_bytes,
        &mut st.allocated_bytes,
    )?;
    let bf_ckpt = st.front_checkpoints.ensure_storage(
        dev,
        size_of_val(sub_f_ckpt.as_slice()) as u64,
        limits.cap_bytes,
        limits.budget_bytes,
        &mut st.allocated_bytes,
    )?;
    let bf_dlf = st.front_d_loss_d_features.ensure_storage(
        dev,
        f_feat_bytes as u64,
        limits.cap_bytes,
        limits.budget_bytes,
        &mut st.allocated_bytes,
    )?;
    let bf_feat = st.front_features.ensure_storage(
        dev,
        f_feat_bytes as u64,
        limits.cap_bytes,
        limits.budget_bytes,
        &mut st.allocated_bytes,
    )?;
    let bf_du = st.front_d_loss_d_inputs.ensure_storage(
        dev,
        f_du_bytes as u64,
        limits.cap_bytes,
        limits.budget_bytes,
        &mut st.allocated_bytes,
    )?;
    let bf_pgrad = st.front_param_grads.ensure_storage(
        dev,
        f_pgrad_bytes as u64,
        limits.cap_bytes,
        limits.budget_bytes,
        &mut st.allocated_bytes,
    )?;
    let bf_desc = st.front_copy_descriptors.ensure_storage(
        dev,
        size_of_val(front_copy_desc) as u64,
        limits.cap_bytes,
        limits.budget_bytes,
        &mut st.allocated_bytes,
    )?;
    let bf_exit = st.front_exit_adj.ensure_storage(
        dev,
        f_exit_bytes,
        limits.cap_bytes,
        limits.budget_bytes,
        &mut st.allocated_bytes,
    )?;

    aligned_upload(queue, &bf_in, &sub_f_in);
    aligned_upload(queue, &bf_params, sub_f_params);
    aligned_upload(queue, &bf_ckpt, &sub_f_ckpt);
    aligned_upload(queue, &bf_feat, &sub_f_feat);
    aligned_upload(queue, &bf_desc, front_copy_desc);
    let mut f_seed_from_buf = !is_top_chunk;
    if is_top_chunk
        && input.has_next
        && let Some(fe) = input.front_exit_adj
    {
        let s = span_du.stem_start * num_front * EXIT_ADJ_BOUNDARY_VEC4_STRIDE;
        let cnt = cur_front * EXIT_ADJ_BOUNDARY_VEC4_STRIDE;
        aligned_upload(queue, &bf_exit, &fe[s..s + cnt]);
        f_seed_from_buf = true;
    }

    Ok(FrontAdjointGpu {
        bf_in,
        bf_params,
        bf_ckpt,
        bf_dlf,
        bf_feat,
        bf_du,
        bf_pgrad,
        bf_desc,
        bf_exit,
        f_seed_from_buf,
        f_du_bytes,
        f_feat_bytes,
        f_pgrad_bytes,
        f_exit_bytes,
    })
}

pub(super) fn record_front_adjoint_passes(
    dev: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    pipe_adj: &wgpu::ComputePipeline,
    pipe_mix: &wgpu::ComputePipeline,
    front: &FrontAdjointGpu,
    spec: &FrontAdjointPass<'_>,
) {
    let cur_front = spec.cur_stems * spec.num_front;
    let pb_u = TileMixUniforms {
        num_frames: spec.chunk_frames as u32,
        num_tiles: spec.chunk_tiles as u32,
        num_active_tiles: spec.num_front as u32,
        dir_mode: TILE_MIX_DIR_PULLBACK,
        num_stems: spec.cur_stems as u32,
        block_wave: BLOCK_WAVE_ALL,
        num_quads: spec.num_quads as u32,
        _pad1: 0,
    };
    if spec.cur_stems == 1 {
        encoder.clear_buffer(&front.bf_dlf, 0, Some(front.f_feat_bytes as u64));
        create_and_record_pass(
            dev,
            encoder,
            pipe_mix,
            "wave_front_copy_adj",
            (spec.num_front as u32, spec.chunk_tiles as u32, 1),
            pb_u.as_bytes(),
            &[
                spec.b_du,
                &front.bf_desc,
                &front.bf_feat,
                spec.b_dummy,
                &front.bf_dlf,
            ],
        );
    } else {
        encoder.clear_buffer(spec.b_dlf, 0, Some(spec.dlf_bytes as u64));
        create_and_record_pass(
            dev,
            encoder,
            pipe_mix,
            "wave_front_copy_adj",
            (
                spec.num_front as u32,
                spec.chunk_tiles as u32,
                spec.cur_stems as u32,
            ),
            pb_u.as_bytes(),
            &[
                spec.b_du,
                &front.bf_desc,
                &front.bf_feat,
                spec.b_dummy,
                spec.b_dlf,
            ],
        );
        let quad_feat_bytes = (spec.chunk_frames * FEATURE_VEC4_STRIDE * 16) as u64;
        for s in 0..spec.cur_stems {
            for fi in 0..spec.num_front {
                let src_off =
                    ((s * spec.num_quads + fi) * spec.chunk_frames * FEATURE_VEC4_STRIDE * 16)
                        as u64;
                let dst_off =
                    ((s * spec.num_front + fi) * spec.chunk_frames * FEATURE_VEC4_STRIDE * 16)
                        as u64;
                encoder.copy_buffer_to_buffer(
                    spec.b_dlf,
                    src_off,
                    &front.bf_dlf,
                    dst_off,
                    quad_feat_bytes,
                );
            }
        }
    }

    let f_tile_bound_bytes =
        (cur_front * spec.chunk_tiles * TILE_ADJ_BOUNDARY_VEC4_STRIDE * 16) as u64;
    if front.f_seed_from_buf {
        encoder.copy_buffer_to_buffer(&front.bf_exit, 0, spec.b_adj_b, 0, front.f_exit_bytes);
        if f_tile_bound_bytes > 0 {
            encoder.clear_buffer(spec.b_adj_b, front.f_exit_bytes, Some(f_tile_bound_bytes));
        }
    } else {
        encoder.clear_buffer(&front.bf_exit, 0, Some(front.f_exit_bytes));
        encoder.clear_buffer(
            spec.b_adj_b,
            0,
            Some(front.f_exit_bytes + f_tile_bound_bytes),
        );
    }
    encoder.clear_buffer(&front.bf_du, 0, Some(front.f_du_bytes as u64));
    encoder.clear_buffer(&front.bf_pgrad, 0, Some(front.f_pgrad_bytes as u64));

    let f_bindings = [
        &front.bf_in,
        &front.bf_params,
        &front.bf_ckpt,
        &front.bf_dlf,
        &front.bf_du,
        &front.bf_pgrad,
        spec.b_adj_b,
        &front.bf_feat,
    ];
    for (pass_mode, wg_y) in [
        (0_u32, spec.chunk_tiles as u32),
        (1, 1),
        (2, spec.chunk_tiles as u32),
    ] {
        let f_adj_u = AdjointScanUniforms {
            num_frames: spec.chunk_frames as u32,
            num_tiles: spec.chunk_tiles as u32,
            num_quads: spec.num_front as u32,
            num_stems: spec.cur_stems as u32,
            pass_mode,
            soft_rect_eps: spec.soft_rect_eps,
            tiny_crossing_eps: spec.tiny_crossing_eps,
            block_idx: BLOCK_IDX_DIRECT_LINEAR,
        };
        create_and_record_pass(
            dev,
            encoder,
            pipe_adj,
            "wave_front_adjoint_scan",
            (spec.num_front as u32, wg_y, spec.cur_stems as u32),
            f_adj_u.as_bytes(),
            &f_bindings,
        );
    }
    if spec.sub_has_prev {
        copy_entry_adj_to_exit_slot(encoder, spec.b_adj_b, &front.bf_exit, cur_front);
    }
}

pub(super) fn assemble_crossbar_add(
    out_du: &[[f32; 4]],
    out_front_du: &[[f32; 4]],
    num_stems: usize,
    num_quads: usize,
    num_front: usize,
    num_frames: usize,
    has_front: bool,
) -> Vec<[f32; 4]> {
    let mut cb = out_du.to_vec();
    if has_front {
        for stem in 0..num_stems {
            for (fi, &cq) in SONA_V4_FRONT_SVF_SLOTS[..num_front].iter().enumerate() {
                let src = (stem * num_front + fi) * num_frames * CORE_INPUT_VEC4_STRIDE;
                let dst = (stem * num_quads + cq) * num_frames * CORE_INPUT_VEC4_STRIDE;
                let cnt = num_frames * CORE_INPUT_VEC4_STRIDE;
                cb[dst..dst + cnt].copy_from_slice(&out_front_du[src..src + cnt]);
            }
        }
    }
    cb
}
