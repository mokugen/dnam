//! `FrontSvfPreBank` GPU slot preparation and pass encoding for wave-batched forward cascades.

use core::mem::size_of_val;

use dnam_kernels::SONA_V4_FRONT_SVF_SLOTS;
use zerocopy::IntoBytes;

use super::super::super::super::abi::{
    BLOCK_IDX_DIRECT_LINEAR, CORE_INPUT_VEC4_STRIDE, FEATURE_VEC4_STRIDE, FusedScanUniforms,
    QUAD_PARAMS_VEC4_STRIDE, TILE_CKPT_VEC4_STRIDE, TILE_MIX_DIR_FORWARD, TileMixUniforms,
};
use super::super::super::super::context::WgpuContext;
use super::super::super::{ArenaLimits, ArenaState, aligned_upload, create_and_record_pass};
use super::super::chunking::{StemFrameSpan, store_stem_frame_chunk};
use crate::error::TrainError;

pub(super) struct FrontCascadeGpu {
    pub bf_in: wgpu::Buffer,
    pub bf_params: wgpu::Buffer,
    pub bf_ckpt: wgpu::Buffer,
    pub bf_feat: wgpu::Buffer,
    pub bf_desc: wgpu::Buffer,
    pub has_f_seed: bool,
    pub f_ckpt_bytes: usize,
    pub f_feat_bytes: usize,
}

pub(super) struct FrontCascadePrepare<'a> {
    pub f_params: &'a [[f32; 4]],
    pub num_front: usize,
    pub local_frames: usize,
    pub local_tiles: usize,
    pub sub_has_prev: bool,
    pub has_external_prev: bool,
    pub frame_start: usize,
    pub has_external_seed: bool,
    pub write_checkpoints: bool,
    pub local_in: &'a [[f32; 4]],
    pub carry_front_ckpt: &'a [[f32; 4]],
    pub front_copy_desc: &'a [[f32; 4]],
    pub span_in: StemFrameSpan,
}

pub(super) struct FrontCascadePass<'a> {
    pub num_front: usize,
    pub cur_stems: usize,
    pub num_quads: usize,
    pub local_frames: usize,
    pub local_tiles: usize,
    pub sub_has_prev: bool,
    pub fp_flag: u32,
    pub soft_rect_eps: f32,
    pub tiny_crossing_eps: f32,
    pub feat_bytes: usize,
    pub b_in: &'a wgpu::Buffer,
    pub b_feat: &'a wgpu::Buffer,
    pub b_dummy: &'a wgpu::Buffer,
}

pub(super) fn build_local_seed_ckpts(
    carry: &[[f32; 4]],
    cur_q: usize,
    local_tiles: usize,
) -> Vec<[f32; 4]> {
    let mut seed = vec![[0.0_f32; 4]; cur_q * local_tiles * TILE_CKPT_VEC4_STRIDE];
    for ql in 0..cur_q {
        let dst = (ql * local_tiles + 1) * TILE_CKPT_VEC4_STRIDE;
        let src = ql * TILE_CKPT_VEC4_STRIDE;
        seed[dst..dst + TILE_CKPT_VEC4_STRIDE]
            .copy_from_slice(&carry[src..src + TILE_CKPT_VEC4_STRIDE]);
    }
    seed
}

pub(super) fn init_carry_from_seed(
    seed_opt: Option<&[[f32; 4]]>,
    q_offset: usize,
    cur_q: usize,
    context: &'static str,
) -> Result<Vec<[f32; 4]>, TrainError> {
    let mut carry = vec![[0.0_f32; 4]; cur_q * TILE_CKPT_VEC4_STRIDE];
    if let Some(seed) = seed_opt {
        let need = (q_offset + cur_q) * TILE_CKPT_VEC4_STRIDE;
        if seed.len() < need {
            return Err(TrainError::InvalidDimensions {
                context,
                expected: need,
                actual: seed.len(),
            });
        }
        let s = q_offset * TILE_CKPT_VEC4_STRIDE;
        carry.copy_from_slice(&seed[s..s + cur_q * TILE_CKPT_VEC4_STRIDE]);
    }
    Ok(carry)
}

pub(super) fn prepare_front_cascade_gpu(
    ctx: &WgpuContext,
    st: &mut ArenaState,
    limits: ArenaLimits,
    prep: FrontCascadePrepare<'_>,
    out_front_in: &mut [[f32; 4]],
) -> Result<FrontCascadeGpu, TrainError> {
    let dev = ctx.device();
    let queue = ctx.queue();
    let span = prep.span_in;
    let cur_front = span.cur_stems * prep.num_front;
    let mut local_front_in =
        vec![[0.0_f32; 4]; cur_front * prep.local_frames * CORE_INPUT_VEC4_STRIDE];
    for s in 0..span.cur_stems {
        for (fi, &cq) in SONA_V4_FRONT_SVF_SLOTS[..prep.num_front].iter().enumerate() {
            let src_off = ((s * span.num_quads + cq) * prep.local_frames + span.lead_pad)
                * CORE_INPUT_VEC4_STRIDE;
            let dst_off = ((s * prep.num_front + fi) * prep.local_frames + span.lead_pad)
                * CORE_INPUT_VEC4_STRIDE;
            let cnt = span.chunk_frames * CORE_INPUT_VEC4_STRIDE;
            local_front_in[dst_off..dst_off + cnt]
                .copy_from_slice(&prep.local_in[src_off..src_off + cnt]);
        }
    }
    if prep.write_checkpoints {
        let span_fin = StemFrameSpan {
            num_quads: prep.num_front,
            ..span
        };
        store_stem_frame_chunk(out_front_in, &local_front_in, span_fin, prep.local_frames);
    }
    let f_seed_ckpts = if prep.sub_has_prev {
        if prep.has_external_prev && prep.frame_start == 0 && !prep.has_external_seed {
            None
        } else {
            Some(build_local_seed_ckpts(
                prep.carry_front_ckpt,
                cur_front,
                prep.local_tiles,
            ))
        }
    } else {
        None
    };
    let fp_off = span.stem_start * prep.num_front * QUAD_PARAMS_VEC4_STRIDE;
    let sub_f_params = &prep.f_params[fp_off..fp_off + cur_front * QUAD_PARAMS_VEC4_STRIDE];
    let f_in_bytes = size_of_val(local_front_in.as_slice());
    let f_ckpt_bytes = cur_front * prep.local_tiles * TILE_CKPT_VEC4_STRIDE * 16;
    let f_feat_bytes = cur_front * prep.local_frames * FEATURE_VEC4_STRIDE * 16;

    let bf_in = st.front_inputs.ensure_storage(
        dev,
        f_in_bytes as u64,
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
        f_ckpt_bytes as u64,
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
    let bf_desc = st.front_copy_descriptors.ensure_storage(
        dev,
        size_of_val(prep.front_copy_desc) as u64,
        limits.cap_bytes,
        limits.budget_bytes,
        &mut st.allocated_bytes,
    )?;

    aligned_upload(queue, &bf_in, &local_front_in);
    aligned_upload(queue, &bf_params, sub_f_params);
    aligned_upload(queue, &bf_desc, prep.front_copy_desc);
    let has_f_seed = f_seed_ckpts.is_some();
    if let Some(ref f_seed) = f_seed_ckpts {
        aligned_upload(queue, &bf_ckpt, f_seed);
    }

    Ok(FrontCascadeGpu {
        bf_in,
        bf_params,
        bf_ckpt,
        bf_feat,
        bf_desc,
        has_f_seed,
        f_ckpt_bytes,
        f_feat_bytes,
    })
}

pub(super) fn record_front_cascade_passes(
    dev: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    pipe_scan: &wgpu::ComputePipeline,
    pipe_mix: &wgpu::ComputePipeline,
    front: &FrontCascadeGpu,
    spec: &FrontCascadePass<'_>,
) {
    if !front.has_f_seed {
        encoder.clear_buffer(&front.bf_ckpt, 0, Some(front.f_ckpt_bytes as u64));
    }
    encoder.clear_buffer(&front.bf_feat, 0, Some(front.f_feat_bytes as u64));
    let f_scan_u = FusedScanUniforms {
        num_frames: spec.local_frames as u32,
        num_tiles: spec.local_tiles as u32,
        num_quads: spec.num_front as u32,
        num_stems: spec.cur_stems as u32,
        tile_start: u32::from(spec.sub_has_prev),
        soft_rect_eps: spec.soft_rect_eps,
        tiny_crossing_eps: spec.tiny_crossing_eps,
        block_idx: BLOCK_IDX_DIRECT_LINEAR | spec.fp_flag,
    };
    create_and_record_pass(
        dev,
        encoder,
        pipe_scan,
        "wave_front_svf_scan",
        (spec.num_front as u32, 1, spec.cur_stems as u32),
        f_scan_u.as_bytes(),
        &[
            &front.bf_in,
            &front.bf_params,
            &front.bf_ckpt,
            &front.bf_feat,
        ],
    );
    let quad_in_bytes = (spec.local_frames * CORE_INPUT_VEC4_STRIDE * 16) as u64;
    for s in 0..spec.cur_stems {
        for &cq in &SONA_V4_FRONT_SVF_SLOTS[..spec.num_front] {
            let off = ((s * spec.num_quads + cq) * spec.local_frames * CORE_INPUT_VEC4_STRIDE * 16)
                as u64;
            encoder.clear_buffer(spec.b_in, off, Some(quad_in_bytes));
        }
    }
    let mix_feat_buf = if spec.cur_stems == 1 {
        &front.bf_feat
    } else {
        encoder.clear_buffer(spec.b_feat, 0, Some(spec.feat_bytes as u64));
        let quad_feat_bytes = (spec.local_frames * FEATURE_VEC4_STRIDE * 16) as u64;
        for s in 0..spec.cur_stems {
            for fi in 0..spec.num_front {
                let src_off =
                    ((s * spec.num_front + fi) * spec.local_frames * FEATURE_VEC4_STRIDE * 16)
                        as u64;
                let dst_off =
                    ((s * spec.num_quads + fi) * spec.local_frames * FEATURE_VEC4_STRIDE * 16)
                        as u64;
                encoder.copy_buffer_to_buffer(
                    &front.bf_feat,
                    src_off,
                    spec.b_feat,
                    dst_off,
                    quad_feat_bytes,
                );
            }
        }
        spec.b_feat
    };
    let copy_u = TileMixUniforms {
        num_frames: spec.local_frames as u32,
        num_tiles: spec.local_tiles as u32,
        num_active_tiles: spec.num_front as u32,
        dir_mode: TILE_MIX_DIR_FORWARD,
        num_stems: spec.cur_stems as u32,
        block_wave: 0,
        num_quads: spec.num_quads as u32,
        _pad1: 0,
    };
    create_and_record_pass(
        dev,
        encoder,
        pipe_mix,
        "wave_front_copy_in",
        (
            spec.num_front as u32,
            spec.local_tiles as u32,
            spec.cur_stems as u32,
        ),
        copy_u.as_bytes(),
        &[
            spec.b_in,
            &front.bf_desc,
            mix_feat_buf,
            spec.b_dummy,
            spec.b_dummy,
        ],
    );
}
