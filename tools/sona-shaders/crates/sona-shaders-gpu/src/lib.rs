#![cfg_attr(target_arch = "spirv", no_std)]
#![forbid(unsafe_code)]

//! Single-source SPIR-V compute entry points for SONA v5.0 WebGPU training (`<= 4,096 B`
//! workgroup SRAM per entrypoint, `<= 8` storage buffers per stage; `ADR-0030`, `REQ-4.1`–`REQ-4.3`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`).

pub mod abi;
mod inner_opt;
mod ozaki_gram;
mod readout_downsample;
mod reduce;
mod strip_ds_adj;
mod strip_ds_fwd;
mod strip_ds_math;
mod strip_lm_adj;
mod strip_lm_fwd;
mod strip_math;
mod strip_scans;

use abi::{
    InnerOptUniforms, OZAKI_REDUCE_I32_WORDS, OzakiGramUniforms, READOUT_DOWNSAMPLE_BUF_FLOATS,
    ReadoutDownsampleUniforms, STRIP_DS_HALO_FLOATS, STRIP_DS_SCAN_FLOATS, STRIP_LM_SCAN_FLOATS,
    StripDsUniforms, StripLmUniforms,
};
use inner_opt::{
    INNER_OPT_DOT_FLOATS, INNER_OPT_Q_FLOATS, INNER_OPT_SCALAR_FLOATS, inner_opt_step_impl,
};
use ozaki_gram::ozaki_gram_rhs_i32_impl;
use readout_downsample::readout_downsample_256_impl;
use spirv_std::glam::{UVec3, Vec2, Vec4};
use spirv_std::spirv;
use strip_ds_adj::strip_ds_adj_256_impl;
use strip_ds_fwd::strip_ds_fwd_256_impl;
use strip_lm_adj::strip_lm_adj_256_impl;
use strip_lm_fwd::strip_lm_fwd_256_impl;

/// Fused `SONA v5.0` Atom `L` + Atom `M` forward scan (`4,096 B` workgroup SRAM).
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn strip_lm_fwd_256(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(uniform, descriptor_set = 0, binding = 0)] uniforms: &StripLmUniforms,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] inputs: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mod_inputs: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] stage_params: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] tile_checkpoints: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] outputs: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] aux_outputs: &mut [Vec4],
    #[spirv(workgroup)] scan_scratch: &mut [f32; STRIP_LM_SCAN_FLOATS],
) {
    strip_lm_fwd_256_impl(
        wg_id,
        local_id,
        uniforms,
        inputs,
        mod_inputs,
        stage_params,
        tile_checkpoints,
        outputs,
        aux_outputs,
        scan_scratch,
    );
}

#[cfg(not(all(target_arch = "spirv", feature = "subgroups")))]
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn strip_lm_adj_256(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(uniform, descriptor_set = 0, binding = 0)] uniforms: &StripLmUniforms,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] inputs: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mod_inputs: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] stage_params: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] tile_checkpoints: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] upstream_adjs: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] downstream_adjs: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] param_grads: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] tile_adj_boundaries: &mut [Vec4],
    #[spirv(workgroup)] scan_scratch: &mut [f32; STRIP_LM_SCAN_FLOATS],
) {
    strip_lm_adj_256_impl(
        wg_id,
        local_id,
        0,
        uniforms,
        inputs,
        mod_inputs,
        stage_params,
        tile_checkpoints,
        upstream_adjs,
        downstream_adjs,
        param_grads,
        tile_adj_boundaries,
        scan_scratch,
    );
}

#[cfg(all(target_arch = "spirv", feature = "subgroups"))]
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn strip_lm_adj_256(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(subgroup_local_invocation_id)] sg_lid: u32,
    #[spirv(uniform, descriptor_set = 0, binding = 0)] uniforms: &StripLmUniforms,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] inputs: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] mod_inputs: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] stage_params: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] tile_checkpoints: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] upstream_adjs: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] downstream_adjs: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] param_grads: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] tile_adj_boundaries: &mut [Vec4],
    #[spirv(workgroup)] scan_scratch: &mut [f32; STRIP_LM_SCAN_FLOATS],
) {
    strip_lm_adj_256_impl(
        wg_id,
        local_id,
        sg_lid,
        uniforms,
        inputs,
        mod_inputs,
        stage_params,
        tile_checkpoints,
        upstream_adjs,
        downstream_adjs,
        param_grads,
        tile_adj_boundaries,
        scan_scratch,
    );
}

/// Fused `SONA v5.0` Atom `D` + Atom `S` forward scan (`2,064 B` exact workgroup SRAM).
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn strip_ds_fwd_256(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(uniform, descriptor_set = 0, binding = 0)] uniforms: &StripDsUniforms,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] inputs: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] p_carrier: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] cell_params: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] tile_checkpoints: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] y_s_outputs: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] e_outputs: &mut [Vec4],
    #[spirv(workgroup)] scan_scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    #[spirv(workgroup)] halo: &mut [f32; STRIP_DS_HALO_FLOATS],
) {
    strip_ds_fwd_256_impl(
        wg_id,
        local_id,
        uniforms,
        inputs,
        p_carrier,
        cell_params,
        tile_checkpoints,
        y_s_outputs,
        e_outputs,
        scan_scratch,
        halo,
    );
}

#[cfg(not(all(target_arch = "spirv", feature = "subgroups")))]
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn strip_ds_adj_256(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(uniform, descriptor_set = 0, binding = 0)] uniforms: &StripDsUniforms,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] inputs: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] p_carrier: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] cell_params: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] tile_checkpoints: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] upstream_adjs: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] downstream_adjs: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] param_grads: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] tile_adj_boundaries: &mut [Vec4],
    #[spirv(workgroup)] scan_scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    #[spirv(workgroup)] halo: &mut [f32; STRIP_DS_HALO_FLOATS],
) {
    strip_ds_adj_256_impl(
        wg_id,
        local_id,
        0,
        uniforms,
        inputs,
        p_carrier,
        cell_params,
        tile_checkpoints,
        upstream_adjs,
        downstream_adjs,
        param_grads,
        tile_adj_boundaries,
        scan_scratch,
        halo,
    );
}

#[cfg(all(target_arch = "spirv", feature = "subgroups"))]
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn strip_ds_adj_256(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(subgroup_local_invocation_id)] sg_lid: u32,
    #[spirv(uniform, descriptor_set = 0, binding = 0)] uniforms: &StripDsUniforms,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] inputs: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] p_carrier: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] cell_params: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] tile_checkpoints: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] upstream_adjs: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] downstream_adjs: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] param_grads: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] tile_adj_boundaries: &mut [Vec4],
    #[spirv(workgroup)] scan_scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    #[spirv(workgroup)] halo: &mut [f32; STRIP_DS_HALO_FLOATS],
) {
    strip_ds_adj_256_impl(
        wg_id,
        local_id,
        sg_lid,
        uniforms,
        inputs,
        p_carrier,
        cell_params,
        tile_checkpoints,
        upstream_adjs,
        downstream_adjs,
        param_grads,
        tile_adj_boundaries,
        scan_scratch,
        halo,
    );
}

#[cfg(not(all(target_arch = "spirv", feature = "subgroups")))]
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn readout_downsample_256(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(uniform, descriptor_set = 0, binding = 0)] uniforms: &ReadoutDownsampleUniforms,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] l2_taps: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] l4_taps: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] l5_taps: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] readout_params: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] dry_or_upstream_adj: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] primary_out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] s_core_or_l5_adj_out: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] weight_grads: &mut [Vec4],
    #[spirv(workgroup)] buf_l: &mut [f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
    #[spirv(workgroup)] buf_r: &mut [f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
) {
    readout_downsample_256_impl(
        wg_id,
        local_id,
        0,
        uniforms,
        l2_taps,
        l4_taps,
        l5_taps,
        readout_params,
        dry_or_upstream_adj,
        primary_out,
        s_core_or_l5_adj_out,
        weight_grads,
        buf_l,
        buf_r,
    );
}

#[cfg(all(target_arch = "spirv", feature = "subgroups"))]
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn readout_downsample_256(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(subgroup_local_invocation_id)] sg_lid: u32,
    #[spirv(uniform, descriptor_set = 0, binding = 0)] uniforms: &ReadoutDownsampleUniforms,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] l2_taps: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] l4_taps: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] l5_taps: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] readout_params: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] dry_or_upstream_adj: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] primary_out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] s_core_or_l5_adj_out: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] weight_grads: &mut [Vec4],
    #[spirv(workgroup)] buf_l: &mut [f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
    #[spirv(workgroup)] buf_r: &mut [f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
) {
    readout_downsample_256_impl(
        wg_id,
        local_id,
        sg_lid,
        uniforms,
        l2_taps,
        l4_taps,
        l5_taps,
        readout_params,
        dry_or_upstream_adj,
        primary_out,
        s_core_or_l5_adj_out,
        weight_grads,
        buf_l,
        buf_r,
    );
}

#[cfg(not(all(target_arch = "spirv", feature = "subgroups")))]
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn ozaki_gram_rhs_i32(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_index)] lid: u32,
    #[spirv(uniform, descriptor_set = 0, binding = 0)] uniforms: &OzakiGramUniforms,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] features: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] targets: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] col_scales: &[Vec2],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] ozaki_buckets: &mut [i32],
    #[spirv(workgroup)] reduce_i32: &mut [i32; OZAKI_REDUCE_I32_WORDS],
) {
    ozaki_gram_rhs_i32_impl(
        wg_id,
        lid,
        0,
        uniforms,
        features,
        targets,
        col_scales,
        ozaki_buckets,
        reduce_i32,
    );
}

#[cfg(all(target_arch = "spirv", feature = "subgroups"))]
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn ozaki_gram_rhs_i32(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_index)] lid: u32,
    #[spirv(subgroup_local_invocation_id)] sg_lid: u32,
    #[spirv(uniform, descriptor_set = 0, binding = 0)] uniforms: &OzakiGramUniforms,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] features: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] targets: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] col_scales: &[Vec2],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] ozaki_buckets: &mut [i32],
    #[spirv(workgroup)] reduce_i32: &mut [i32; OZAKI_REDUCE_I32_WORDS],
) {
    ozaki_gram_rhs_i32_impl(
        wg_id,
        lid,
        sg_lid,
        uniforms,
        features,
        targets,
        col_scales,
        ozaki_buckets,
        reduce_i32,
    );
}

#[cfg(not(all(target_arch = "spirv", feature = "subgroups")))]
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn inner_opt_step(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_index)] lid: u32,
    #[spirv(uniform, descriptor_set = 0, binding = 0)] uniforms: &InnerOptUniforms,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] theta_candidates: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] grad_candidates: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] param_bounds_and_ste_mask: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] adamw_m_v_or_lbfgs: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] search_dir: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] diag_precond: &[f32],
    #[spirv(workgroup)] scratch_q: &mut [f32; INNER_OPT_Q_FLOATS],
    #[spirv(workgroup)] dot_scratch: &mut [f32; INNER_OPT_DOT_FLOATS],
    #[spirv(workgroup)] lbfgs_scalars: &mut [f32; INNER_OPT_SCALAR_FLOATS],
) {
    inner_opt_step_impl(
        wg_id,
        lid,
        0,
        uniforms,
        theta_candidates,
        grad_candidates,
        param_bounds_and_ste_mask,
        adamw_m_v_or_lbfgs,
        search_dir,
        diag_precond,
        scratch_q,
        dot_scratch,
        lbfgs_scalars,
    );
}

#[cfg(all(target_arch = "spirv", feature = "subgroups"))]
#[allow(clippy::too_many_arguments)]
#[spirv(compute(threads(256, 1, 1)))]
pub fn inner_opt_step(
    #[spirv(workgroup_id)] wg_id: UVec3,
    #[spirv(local_invocation_index)] lid: u32,
    #[spirv(subgroup_local_invocation_id)] sg_lid: u32,
    #[spirv(uniform, descriptor_set = 0, binding = 0)] uniforms: &InnerOptUniforms,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] theta_candidates: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] grad_candidates: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] param_bounds_and_ste_mask: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] adamw_m_v_or_lbfgs: &mut [Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] search_dir: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] diag_precond: &[f32],
    #[spirv(workgroup)] scratch_q: &mut [f32; INNER_OPT_Q_FLOATS],
    #[spirv(workgroup)] dot_scratch: &mut [f32; INNER_OPT_DOT_FLOATS],
    #[spirv(workgroup)] lbfgs_scalars: &mut [f32; INNER_OPT_SCALAR_FLOATS],
) {
    inner_opt_step_impl(
        wg_id,
        lid,
        sg_lid,
        uniforms,
        theta_candidates,
        grad_candidates,
        param_bounds_and_ste_mask,
        adamw_m_v_or_lbfgs,
        search_dir,
        diag_precond,
        scratch_q,
        dot_scratch,
        lbfgs_scalars,
    );
}
