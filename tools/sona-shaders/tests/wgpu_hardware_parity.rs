#![forbid(unsafe_code)]

//! End-to-end real `wgpu` Metal/hardware execution parity and finite-difference verification
//! across both `portable` and `subgroups` variants of all seven SONA v5.0 compute kernels
//! (`ADR-0030`, `REQ-4.1`–`REQ-4.3`, `REQ-7.4`, `ref[train.pipeline.webgpu-scans-and-ozaki]`,
//! `ref[train.pipeline.isomorphism-parity]`).

#[path = "wgpu_hardware_parity/harness.rs"]
mod harness;
#[path = "wgpu_hardware_parity/hier_262k_parity.rs"]
mod hier_262k_parity;
#[path = "wgpu_hardware_parity/inner_opt.rs"]
mod inner_opt;
#[path = "wgpu_hardware_parity/inner_opt_diag.rs"]
mod inner_opt_diag;
#[path = "wgpu_hardware_parity/readout_and_ozaki.rs"]
mod readout_and_ozaki;
#[path = "wgpu_hardware_parity/strip_ds_parity.rs"]
mod strip_ds_parity;
#[path = "wgpu_hardware_parity/strip_lm_parity.rs"]
mod strip_lm_parity;

use harness::init_gpu_context;

/// verify[train.pipeline.webgpu-scans-and-ozaki]
/// verify[train.pipeline.isomorphism-parity]
#[test]
fn test_wgpu_strip_lm_fwd_and_adj_parity_and_fd() {
    let Some(ctx) = init_gpu_context() else {
        return;
    };
    for variant in ctx.variants() {
        strip_lm_parity::verify_strip_lm_fwd_parity_mono_and_coupled_tail(&ctx, variant);
        strip_lm_parity::verify_strip_lm_adj_3pass_fd(&ctx, variant);
    }
}

/// verify[train.pipeline.webgpu-scans-and-ozaki]
/// verify[train.pipeline.isomorphism-parity]
#[test]
fn test_wgpu_strip_ds_fwd_and_adj_parity_and_fd() {
    let Some(ctx) = init_gpu_context() else {
        return;
    };
    for variant in ctx.variants() {
        strip_ds_parity::verify_strip_ds_fwd_parity_and_mono(&ctx, variant);
        strip_ds_parity::verify_strip_ds_adj_3pass_fd(&ctx, variant);
    }
}

/// verify[train.pipeline.webgpu-scans-and-ozaki]
/// verify[arch.bounce.oversampling]
#[test]
fn test_wgpu_readout_downsample_and_ozaki_4kib_parity() {
    let Some(ctx) = init_gpu_context() else {
        return;
    };
    for variant in ctx.variants() {
        readout_and_ozaki::verify_readout_downsample_fwd_phi_and_adj(&ctx, variant);
        readout_and_ozaki::verify_ozaki_4kib_v5_tiers_0ulp(&ctx, variant);
    }
}

#[test]
fn test_wgpu_inner_opt_step_lbfgs_and_bounds() {
    let Some(ctx) = init_gpu_context() else {
        return;
    };
    for variant in ctx.variants() {
        inner_opt::verify_inner_opt_step_lbfgs_and_bounds(&ctx, variant);
    }
}

/// verify[train.pipeline.webgpu-scans-and-ozaki]
#[test]
fn test_wgpu_single_encoder_hierarchical_301_tile_scans() {
    let Some(ctx) = init_gpu_context() else {
        return;
    };
    for variant in ctx.variants() {
        hier_262k_parity::verify_hier_strip_lm_301_tiles(&ctx, variant);
        hier_262k_parity::verify_hier_strip_ds_301_tiles(&ctx, variant);
    }
}
