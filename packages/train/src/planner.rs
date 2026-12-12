//! 2-D (`time_block × stem_group`) VRAM and WebGPU storage binding planner enforcing the strict
//! `<= 128 MiB` single-binding cap and profile total-memory ceilings across browser (`<= 1.5 GiB`),
//! WASM fallback (`<= 512 MiB`), desktop capsule, and streaming host solves (`ADR-0030`, `REQ-4.3`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`).

use core::mem::size_of;

use crate::error::TrainError;
use crate::gpu::abi::{
    DS_CKPT_VEC4_STRIDE, DS_EXIT_ADJ_VEC4_STRIDE, DS_PARAMS_VEC4_STRIDE, DS_TILE_ADJ_VEC4_STRIDE,
    GPU_MAX_STRIPS, LM_CKPT_VEC4_STRIDE, LM_EXIT_ADJ_VEC4_STRIDE, LM_PARAMS_VEC4_STRIDE,
    LM_TILE_ADJ_VEC4_STRIDE, TILE_FRAMES,
};

/// Maximum core frames per chunk in streamed `16,384`-frame chunked BPTT (`64` tiles = `16,384` frames).
pub const WAVE_STREAMING_MAX_FRAMES: usize = 64 * TILE_FRAMES;
/// Strict WebGPU storage buffer single-binding cap (`128 MiB`).
pub const MAX_WEBGPU_BINDING_BYTES: u64 = 128 * 1024 * 1024;
/// Combined host+device memory ceiling in browser WebGPU workers (`1.5 GiB`, `REQ-4.3`).
pub const BROWSER_WEBGPU_BUDGET_BYTES: u64 = 1_536 * 1024 * 1024;
/// CPU SIMD fallback budget ceiling in WASM/resource-constrained workers (`512 MiB`, `REQ-4.3`).
pub const CPU_WASM_BUDGET_BYTES: u64 = 512 * 1024 * 1024;
/// Desktop capsule solve memory ceiling (`512 MiB`).
pub const DESKTOP_CAPSULE_BUDGET_BYTES: u64 = 512 * 1024 * 1024;
/// Default native host streaming memory ceiling (`4 GiB`).
pub const STREAMING_HOST_DEFAULT_BUDGET_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Default streaming single-tensor cap (`1 GiB`).
pub const STREAMING_HOST_MAX_TENSOR_BYTES: u64 = 1024 * 1024 * 1024;
/// Extra checkpoint tile slots provisioned for streamed chunk resume (`+1` boundary exit slot).
pub const STREAMED_CKPT_EXTRA_TILES: usize = 1;

const VEC4_BYTES: u64 = size_of::<[f32; 4]>() as u64;
const STEREO_CH_VEC4_STRIDE: u64 = 2;
const ORTHO_TAPS_STEREO_VEC4_STRIDE: u64 = 6;

const _: () = assert!(TILE_FRAMES == 256);
const _: () = assert!(WAVE_STREAMING_MAX_FRAMES == 16_384);
const _: () = assert!(
    GPU_MAX_STRIPS * WAVE_STREAMING_MAX_FRAMES * (ORTHO_TAPS_STEREO_VEC4_STRIDE as usize) * 16
        == 12_582_912
);
const _: () = assert!(MAX_WEBGPU_BINDING_BYTES == 134_217_728);
const _: () = assert!(CPU_WASM_BUDGET_BYTES <= DESKTOP_CAPSULE_BUDGET_BYTES);
const _: () = assert!(CPU_WASM_BUDGET_BYTES < BROWSER_WEBGPU_BUDGET_BYTES);
const _: () = assert!(BROWSER_WEBGPU_BUDGET_BYTES < STREAMING_HOST_DEFAULT_BUDGET_BYTES);

/// Target memory envelope driving 2-D batching vs streaming selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryBudgetProfile {
    /// Browser WebGPU worker (`<= 128 MiB` per binding, `<= 1.5 GiB` total).
    BrowserWebGpu,
    /// CPU SIMD fallback (`<= 512 MiB` total workspace).
    CpuWasmFallback,
    /// Desktop capsule trainer (`<= 128 MiB` per binding, `<= 512 MiB` total).
    DesktopCapsule,
    /// Multi-minute native capture streaming host (`4..8 GiB` total, configurable tensor cap).
    StreamingHost {
        /// Total combined device + host workspace ceiling in bytes.
        total_budget_bytes: u64,
        /// Per-tensor storage buffer ceiling in bytes.
        max_tensor_bytes: u64,
    },
}

impl MemoryBudgetProfile {
    /// Returns `(default_total_budget_bytes, default_binding_cap_bytes)` for this profile.
    #[inline]
    #[must_use]
    pub const fn limits(self) -> (u64, u64) {
        match self {
            Self::BrowserWebGpu => (BROWSER_WEBGPU_BUDGET_BYTES, MAX_WEBGPU_BINDING_BYTES),
            Self::CpuWasmFallback => (CPU_WASM_BUDGET_BYTES, CPU_WASM_BUDGET_BYTES),
            Self::DesktopCapsule => (DESKTOP_CAPSULE_BUDGET_BYTES, MAX_WEBGPU_BINDING_BYTES),
            Self::StreamingHost {
                total_budget_bytes,
                max_tensor_bytes,
            } => (total_budget_bytes, max_tensor_bytes),
        }
    }
}

/// Selected forward/adjoint execution schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionMode {
    /// Entire workload executes in one resident GPU/CPU pass.
    ResidentBatched,
    /// Workload streams over tiled `(time_block_frames, stem_group)` slices bounded to caps.
    Streamed,
}

/// Input dimensions describing a SONA v5.0 strip scan workload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StripScanWorkload {
    /// Core-rate frames per stem.
    pub num_frames: usize,
    /// Active homogeneous strips (`1, 2, 4, or 8`).
    pub num_strips: usize,
    /// Batched training stems.
    pub num_stems: usize,
    /// Whether `1 -> 1` mono 4-lane fast path (`0.5x` buffer footprint) is active.
    pub mono_4lane: bool,
    /// Whether backward adjoint buffers are provisioned alongside forward buffers.
    pub include_adjoint: bool,
}

/// Per-buffer byte footprints computed for one scheduled SONA v5.0 strip dispatch slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StripScanBindingFootprints {
    /// Storage size of strip `inputs` in bytes.
    pub inputs_bytes: u64,
    /// Storage size of strip `stage_params` / `cell_params` in bytes.
    pub params_bytes: u64,
    /// Storage size of `tile_checkpoints` (worst-case `D + S` 8-Vec4/tile) in bytes.
    pub tile_checkpoints_bytes: u64,
    /// Storage size of ortho tap / stage `outputs` in bytes.
    pub outputs_bytes: u64,
    /// Storage size of adjoint scratch/output buffers when `include_adjoint == true`.
    pub adjoint_workspace_bytes: u64,
    /// Single largest storage buffer binding across the planned dispatch.
    pub max_single_binding_bytes: u64,
    /// Peak combined binding footprint across active workspace buffers.
    pub peak_total_bytes: u64,
}

/// Concrete 2-D `(time_block × stem_group)` execution schedule emitted by [`plan_strip_scan_execution`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StripScanPlan {
    /// Selected execution strategy (`ResidentBatched` or `Streamed`).
    pub mode: ExecutionMode,
    /// Number of stems processed per streamed group (`1..=num_stems`).
    pub stem_group: usize,
    /// Frames processed per time block (`<= num_frames`, multiple of `256` whenever streamed).
    pub time_block_frames: usize,
    /// Tiles processed per time block (`ceil(time_block_frames / 256)`).
    pub time_block_tiles: usize,
    /// Checkpoint tile slots provisioned per dispatch (`time_block_tiles + 1`).
    pub ckpt_slot_tiles: usize,
    /// Effective per-binding limit enforced during planning.
    pub effective_binding_cap_bytes: u64,
    /// Effective combined total memory limit enforced during planning.
    pub effective_total_budget_bytes: u64,
    /// Resulting buffer byte footprints.
    pub footprints: StripScanBindingFootprints,
}

fn evaluate_slice_footprints(
    workload: StripScanWorkload,
    stem_group: usize,
    time_block_frames: usize,
) -> StripScanBindingFootprints {
    let total_ss = (stem_group as u64).saturating_mul(workload.num_strips as u64);
    let frames = time_block_frames as u64;
    let time_tiles = time_block_frames.div_ceil(TILE_FRAMES) as u64;
    let ckpt_tiles = time_tiles.saturating_add(STREAMED_CKPT_EXTRA_TILES as u64);
    let ch_stride = if workload.mono_4lane {
        1_u64
    } else {
        STEREO_CH_VEC4_STRIDE
    };
    let taps_stride = if workload.mono_4lane {
        3_u64
    } else {
        ORTHO_TAPS_STEREO_VEC4_STRIDE
    };

    let inputs_bytes = total_ss
        .saturating_mul(frames)
        .saturating_mul(ch_stride)
        .saturating_mul(VEC4_BYTES);
    let max_param_stride = LM_PARAMS_VEC4_STRIDE.max(DS_PARAMS_VEC4_STRIDE) as u64;
    let params_bytes = total_ss
        .saturating_mul(max_param_stride)
        .saturating_mul(VEC4_BYTES);
    let max_ckpt_stride = LM_CKPT_VEC4_STRIDE.max(DS_CKPT_VEC4_STRIDE) as u64;
    let tile_checkpoints_bytes = total_ss
        .saturating_mul(ckpt_tiles)
        .saturating_mul(max_ckpt_stride)
        .saturating_mul(VEC4_BYTES);
    let outputs_bytes = total_ss
        .saturating_mul(frames)
        .saturating_mul(taps_stride)
        .saturating_mul(VEC4_BYTES);

    let mut max_single = inputs_bytes
        .max(params_bytes)
        .max(tile_checkpoints_bytes)
        .max(outputs_bytes);
    let mut peak_total = inputs_bytes
        .saturating_add(params_bytes)
        .saturating_add(tile_checkpoints_bytes)
        .saturating_add(outputs_bytes);

    let adjoint_workspace_bytes = if workload.include_adjoint {
        let upstream_bytes = outputs_bytes;
        let downstream_bytes = inputs_bytes.saturating_mul(2);
        let param_grads_bytes = total_ss
            .saturating_mul(time_tiles)
            .saturating_mul(max_param_stride)
            .saturating_mul(VEC4_BYTES);
        let exit_stride = LM_EXIT_ADJ_VEC4_STRIDE.max(DS_EXIT_ADJ_VEC4_STRIDE) as u64;
        let tile_adj_stride = LM_TILE_ADJ_VEC4_STRIDE.max(DS_TILE_ADJ_VEC4_STRIDE) as u64;
        let boundaries_bytes = total_ss
            .saturating_mul(exit_stride.saturating_add(time_tiles.saturating_mul(tile_adj_stride)))
            .saturating_mul(VEC4_BYTES);
        max_single = max_single
            .max(upstream_bytes)
            .max(downstream_bytes)
            .max(param_grads_bytes)
            .max(boundaries_bytes);
        let adj_total = upstream_bytes
            .saturating_add(downstream_bytes)
            .saturating_add(param_grads_bytes)
            .saturating_add(boundaries_bytes);
        peak_total = peak_total.saturating_add(adj_total);
        adj_total
    } else {
        0
    };

    StripScanBindingFootprints {
        inputs_bytes,
        params_bytes,
        tile_checkpoints_bytes,
        outputs_bytes,
        adjoint_workspace_bytes,
        max_single_binding_bytes: max_single,
        peak_total_bytes: peak_total,
    }
}

/// Computes an optimal 2-D (`time_block × stem_group`) execution schedule for SONA v5.0 strip
/// forward/adjoint scans obeying both the profile memory ceiling and `<= 128 MiB` binding cap
/// (`REQ-4.3`, `ref[train.pipeline.webgpu-scans-and-ozaki]`).
pub fn plan_strip_scan_execution(
    workload: StripScanWorkload,
    profile: MemoryBudgetProfile,
    device_max_storage_binding_bytes: Option<u64>,
) -> Result<StripScanPlan, TrainError> {
    if workload.num_frames == 0 || workload.num_strips == 0 || workload.num_stems == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "plan_strip_scan_execution",
            expected: 1,
            actual: 0,
        });
    }
    let (profile_total_budget, profile_binding_cap) = profile.limits();
    let effective_binding_cap = match device_max_storage_binding_bytes {
        Some(dev_cap) if dev_cap > 0 => profile_binding_cap.min(dev_cap),
        _ => profile_binding_cap,
    };
    let effective_total_budget =
        profile_total_budget.max(effective_binding_cap.min(profile_total_budget));
    if effective_binding_cap == 0 || effective_total_budget == 0 {
        return Err(TrainError::BindingExceedsCap {
            buffer: "strip_scan_peak_budget",
            bytes: 1,
            cap_bytes: 0,
        });
    }

    let fits = |fp: StripScanBindingFootprints| {
        fp.max_single_binding_bytes <= effective_binding_cap
            && fp.peak_total_bytes <= effective_total_budget
    };

    // 1. Try full resident execution first when frames <= WAVE_STREAMING_MAX_FRAMES.
    if workload.num_frames <= WAVE_STREAMING_MAX_FRAMES {
        let resident_fp =
            evaluate_slice_footprints(workload, workload.num_stems, workload.num_frames);
        if fits(resident_fp) {
            let tiles = workload.num_frames.div_ceil(TILE_FRAMES);
            return Ok(StripScanPlan {
                mode: ExecutionMode::ResidentBatched,
                stem_group: workload.num_stems,
                time_block_frames: workload.num_frames,
                time_block_tiles: tiles,
                ckpt_slot_tiles: tiles + STREAMED_CKPT_EXTRA_TILES,
                effective_binding_cap_bytes: effective_binding_cap,
                effective_total_budget_bytes: effective_total_budget,
                footprints: resident_fp,
            });
        }
    }

    // 2. Otherwise search largest tile-aligned time block (<= WAVE_STREAMING_MAX_FRAMES) and stem group.
    let max_block_tiles = workload
        .num_frames
        .min(WAVE_STREAMING_MAX_FRAMES)
        .div_ceil(TILE_FRAMES)
        .max(1);
    let mut best: Option<(usize, usize, StripScanBindingFootprints)> = None;
    let mut sg = workload.num_stems;
    while sg >= 1 {
        let mut lo = 1_usize;
        let mut hi = max_block_tiles;
        let mut fit_tiles = 0_usize;
        let mut fit_fp = None;
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            let frames = (mid * TILE_FRAMES).min(workload.num_frames);
            let fp = evaluate_slice_footprints(workload, sg, frames);
            if fits(fp) {
                fit_tiles = mid;
                fit_fp = Some(fp);
                lo = mid + 1;
            } else if mid == 1 {
                break;
            } else {
                hi = mid - 1;
            }
        }
        if let Some(fp) = fit_fp {
            let frames = (fit_tiles * TILE_FRAMES).min(workload.num_frames);
            let throughput = sg.saturating_mul(frames);
            let better = match best {
                None => true,
                Some((b_sg, b_fr, _)) => throughput > b_sg.saturating_mul(b_fr),
            };
            if better {
                best = Some((sg, frames, fp));
            }
        }
        if sg == 1 {
            break;
        }
        sg = (sg / 2).max(1);
    }

    if let Some((stem_group, time_block_frames, footprints)) = best {
        let time_block_tiles = time_block_frames.div_ceil(TILE_FRAMES);
        Ok(StripScanPlan {
            mode: ExecutionMode::Streamed,
            stem_group,
            time_block_frames,
            time_block_tiles,
            ckpt_slot_tiles: time_block_tiles + STREAMED_CKPT_EXTRA_TILES,
            effective_binding_cap_bytes: effective_binding_cap,
            effective_total_budget_bytes: effective_total_budget,
            footprints,
        })
    } else {
        let min_fp = evaluate_slice_footprints(workload, 1, workload.num_frames.min(TILE_FRAMES));
        Err(TrainError::BindingExceedsCap {
            buffer: "strip_scan_peak_budget",
            bytes: min_fp.peak_total_bytes.max(min_fp.max_single_binding_bytes),
            cap_bytes: effective_total_budget.min(effective_binding_cap),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_v5_planner_resident_streamed_mono_and_budget_errors() {
        // verify[train.pipeline.webgpu-scans-and-ozaki]
        let fast = plan_strip_scan_execution(
            StripScanWorkload {
                num_frames: 8_192,
                num_strips: 8,
                num_stems: 1,
                mono_4lane: false,
                include_adjoint: true,
            },
            MemoryBudgetProfile::BrowserWebGpu,
            Some(MAX_WEBGPU_BINDING_BYTES),
        )
        .unwrap();
        assert_eq!(fast.mode, ExecutionMode::ResidentBatched);
        assert!(fast.footprints.max_single_binding_bytes <= MAX_WEBGPU_BINDING_BYTES);
        assert!(fast.footprints.peak_total_bytes <= BROWSER_WEBGPU_BUDGET_BYTES);

        // Long 120,000-frame 2x macro capsule forces <= 16,384-frame streaming blocks.
        let macro_plan = plan_strip_scan_execution(
            StripScanWorkload {
                num_frames: 192_000,
                num_strips: 8,
                num_stems: 4,
                mono_4lane: false,
                include_adjoint: true,
            },
            MemoryBudgetProfile::BrowserWebGpu,
            Some(MAX_WEBGPU_BINDING_BYTES),
        )
        .unwrap();
        assert_eq!(macro_plan.mode, ExecutionMode::Streamed);
        assert!(macro_plan.time_block_frames <= WAVE_STREAMING_MAX_FRAMES);
        assert!(macro_plan.footprints.max_single_binding_bytes <= MAX_WEBGPU_BINDING_BYTES);

        // Mono 4-lane fast path halves activation footprints vs stereo 8-lane.
        let mono = plan_strip_scan_execution(
            StripScanWorkload {
                num_frames: 8_192,
                num_strips: 8,
                num_stems: 1,
                mono_4lane: true,
                include_adjoint: false,
            },
            MemoryBudgetProfile::CpuWasmFallback,
            None,
        )
        .unwrap();
        assert_eq!(
            mono.footprints.outputs_bytes * 2,
            fast.footprints.outputs_bytes
        );
        assert!(mono.footprints.peak_total_bytes <= CPU_WASM_BUDGET_BYTES);

        assert!(matches!(
            plan_strip_scan_execution(
                StripScanWorkload {
                    num_frames: 0,
                    num_strips: 1,
                    num_stems: 1,
                    mono_4lane: false,
                    include_adjoint: false,
                },
                MemoryBudgetProfile::DesktopCapsule,
                None,
            ),
            Err(TrainError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            plan_strip_scan_execution(
                StripScanWorkload {
                    num_frames: 1024,
                    num_strips: 8,
                    num_stems: 1,
                    mono_4lane: false,
                    include_adjoint: true,
                },
                MemoryBudgetProfile::StreamingHost {
                    total_budget_bytes: 64,
                    max_tensor_bytes: 64,
                },
                None,
            ),
            Err(TrainError::BindingExceedsCap { .. })
        ));
    }
}
