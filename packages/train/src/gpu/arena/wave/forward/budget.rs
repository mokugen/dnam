//! Arena memory budget projection and occupancy tests for wave-batched forward cascades.

use super::super::super::super::abi::{
    CORE_INPUT_VEC4_STRIDE, FEATURE_VEC4_STRIDE, QUAD_PARAMS_VEC4_STRIDE, TILE_CKPT_VEC4_STRIDE,
    TILE_DESC_VEC4_STRIDE, TILE_FRAMES,
};
use super::super::super::{ArenaLimits, ArenaState};
use crate::runner::types::front_svf_count_for_quads;

#[derive(Clone, Copy)]
pub(in super::super::super) struct CascadeChunkSpec {
    pub num_stems: usize,
    pub num_quads: usize,
    pub chunk_frames: usize,
    pub active_tiles: usize,
    pub write_checkpoints: bool,
    pub has_prev: bool,
    pub has_next: bool,
    pub has_front: bool,
}

pub(in super::super::super) fn cascade_chunk_fits(
    st: &ArenaState,
    spec: CascadeChunkSpec,
    limits: ArenaLimits,
) -> bool {
    let cur_q = (spec.num_stems * spec.num_quads) as u64;
    let lead_pad = usize::from(spec.has_prev) * TILE_FRAMES;
    let tail_pad = usize::from(spec.has_next);
    let local_frames = (lead_pad + spec.chunk_frames + tail_pad) as u64;
    let local_tiles =
        (usize::from(spec.has_prev) + spec.chunk_frames.div_ceil(TILE_FRAMES) + tail_pad) as u64;
    let in_bytes = cur_q * local_frames * (CORE_INPUT_VEC4_STRIDE as u64) * 16;
    let params_bytes = cur_q * (QUAD_PARAMS_VEC4_STRIDE as u64) * 16;
    let ckpt_bytes = cur_q * local_tiles * (TILE_CKPT_VEC4_STRIDE as u64) * 16;
    let feat_bytes = cur_q * local_frames * (FEATURE_VEC4_STRIDE as u64) * 16;
    let need_ckpt_rb = spec.write_checkpoints || spec.has_next;

    let mut updates = [
        (&st.core_inputs, in_bytes),
        (&st.quad_params, params_bytes),
        (&st.tile_checkpoints, ckpt_bytes),
        (&st.feature_outputs, feat_bytes),
        (&st.dummy_tiny, 16),
        (
            &st.readbacks[0],
            if spec.write_checkpoints { in_bytes } else { 0 },
        ),
        (&st.readbacks[1], feat_bytes),
        (&st.tile_descriptors, 0),
        (&st.readbacks[2], 0),
        (&st.front_inputs, 0),
        (&st.front_params, 0),
        (&st.front_checkpoints, 0),
        (&st.front_features, 0),
        (&st.front_copy_descriptors, 0),
        (&st.readbacks[3], 0),
        (&st.readbacks[4], 0),
    ];
    let mut len = 7_usize;
    if spec.active_tiles > 0 {
        updates[len] = (
            &st.tile_descriptors,
            (spec.active_tiles * TILE_DESC_VEC4_STRIDE * 16) as u64,
        );
        len += 1;
    }
    if need_ckpt_rb {
        updates[len] = (&st.readbacks[2], ckpt_bytes);
        len += 1;
    }
    if spec.has_front {
        let num_front = front_svf_count_for_quads(spec.num_quads).min(3);
        let cur_f = (spec.num_stems * num_front) as u64;
        let f_in = cur_f * local_frames * (CORE_INPUT_VEC4_STRIDE as u64) * 16;
        let f_par = cur_f * (QUAD_PARAMS_VEC4_STRIDE as u64) * 16;
        let f_ckpt = cur_f * local_tiles * (TILE_CKPT_VEC4_STRIDE as u64) * 16;
        let f_feat = cur_f * local_frames * (FEATURE_VEC4_STRIDE as u64) * 16;
        let f_desc = (num_front * TILE_DESC_VEC4_STRIDE * 16) as u64;
        updates[len] = (&st.front_inputs, f_in);
        updates[len + 1] = (&st.front_params, f_par);
        updates[len + 2] = (&st.front_checkpoints, f_ckpt);
        updates[len + 3] = (&st.front_features, f_feat);
        updates[len + 4] = (&st.front_copy_descriptors, f_desc);
        len += 5;
        if need_ckpt_rb {
            updates[len] = (&st.readbacks[3], f_ckpt);
            len += 1;
        }
        if spec.write_checkpoints {
            updates[len] = (&st.readbacks[4], f_feat);
            len += 1;
        }
    }
    let (max_single, total) = st.project_allocations(&updates[..len]);
    max_single <= limits.cap_bytes && total <= limits.budget_bytes
}

#[cfg(test)]
mod tests {
    use dnam_kernels::{SOFT_RECT_EPS, TINY_CROSSING_EPS};

    use super::super::super::super::super::abi::{
        EXIT_ADJ_BOUNDARY_VEC4_STRIDE, TILE_ADJ_BOUNDARY_VEC4_STRIDE, block_quad_count,
    };
    use super::super::super::super::super::context::WgpuContext;
    use super::super::super::super::tests::{build_worker_ref, max_abs_diff_vec4};
    use super::super::super::super::{GpuTrainArena, SharedGpuRef};
    use super::super::super::adjoint::{AdjointChunkSpec, adjoint_chunk_fits};
    use super::*;
    use crate::cpu::CpuRunner;
    use crate::planner::MemoryBudgetProfile;
    use crate::runner::types::{WaveCoreAdjointInput, WaveCoreCascadeInput};

    #[test]
    fn test_wave_budget_projection_accounts_for_all_slots_and_non_wave_occupancy() {
        let (browser_total, browser_cap) = MemoryBudgetProfile::BrowserWebGpu.limits();
        let st_browser = ArenaState::new(browser_total);
        let browser_limits = ArenaLimits {
            cap_bytes: browser_cap,
            budget_bytes: browser_total,
        };
        assert!(!cascade_chunk_fits(
            &st_browser,
            CascadeChunkSpec {
                num_stems: 20,
                num_quads: 10,
                chunk_frames: 7_000,
                active_tiles: 37,
                write_checkpoints: true,
                has_prev: false,
                has_next: false,
                has_front: false,
            },
            browser_limits,
        ));
        assert!(cascade_chunk_fits(
            &st_browser,
            CascadeChunkSpec {
                num_stems: 16,
                num_quads: 10,
                chunk_frames: 7_000,
                active_tiles: 37,
                write_checkpoints: true,
                has_prev: false,
                has_next: false,
                has_front: false,
            },
            browser_limits,
        ));
        assert!(cascade_chunk_fits(
            &st_browser,
            CascadeChunkSpec {
                num_stems: 1,
                num_quads: 10,
                chunk_frames: 7_000,
                active_tiles: 37,
                write_checkpoints: true,
                has_prev: false,
                has_next: false,
                has_front: false,
            },
            browser_limits,
        ));
        assert!(!adjoint_chunk_fits(
            &st_browser,
            AdjointChunkSpec {
                num_stems: 20,
                num_quads: 10,
                chunk_frames: 7_000,
                active_tiles: 37,
                has_prev: false,
                has_front: false,
            },
            browser_cap,
            browser_total,
        ));
        assert!(adjoint_chunk_fits(
            &st_browser,
            AdjointChunkSpec {
                num_stems: 16,
                num_quads: 10,
                chunk_frames: 7_000,
                active_tiles: 37,
                has_prev: false,
                has_front: false,
            },
            browser_cap,
            browser_total,
        ));
        assert!(adjoint_chunk_fits(
            &st_browser,
            AdjointChunkSpec {
                num_stems: 1,
                num_quads: 10,
                chunk_frames: 7_000,
                active_tiles: 37,
                has_prev: false,
                has_front: false,
            },
            browser_cap,
            browser_total,
        ));

        let mut st_browser_near_full = ArenaState::new(browser_total);
        st_browser_near_full.allocated_bytes = browser_total - 8 * 1024 * 1024;
        assert!(!cascade_chunk_fits(
            &st_browser_near_full,
            CascadeChunkSpec {
                num_stems: 1,
                num_quads: 10,
                chunk_frames: 7_000,
                active_tiles: 37,
                write_checkpoints: true,
                has_prev: false,
                has_next: false,
                has_front: false,
            },
            browser_limits,
        ));
        assert!(!adjoint_chunk_fits(
            &st_browser_near_full,
            AdjointChunkSpec {
                num_stems: 1,
                num_quads: 10,
                chunk_frames: 7_000,
                active_tiles: 37,
                has_prev: false,
                has_front: false,
            },
            browser_cap,
            browser_total,
        ));

        let Ok(ctx) = WgpuContext::try_new() else {
            return;
        };
        let ctx_ref = SharedGpuRef::new(ctx);
        let tight_arena = GpuTrainArena::with_budget_profile(
            SharedGpuRef::clone(&ctx_ref),
            MemoryBudgetProfile::StreamingHost {
                total_budget_bytes: 230_000,
                max_tensor_bytes: 256_000,
            },
        );
        let tight_limits = ArenaLimits {
            cap_bytes: 256_000,
            budget_bytes: 230_000,
        };
        let full_spec = CascadeChunkSpec {
            num_stems: 1,
            num_quads: 1,
            chunk_frames: 768,
            active_tiles: 0,
            write_checkpoints: true,
            has_prev: false,
            has_next: false,
            has_front: false,
        };
        {
            let mut st = tight_arena.lock_state();
            assert!(cascade_chunk_fits(&st, full_spec, tight_limits));
            assert!(adjoint_chunk_fits(
                &st,
                AdjointChunkSpec {
                    num_stems: 1,
                    num_quads: 1,
                    chunk_frames: 768,
                    active_tiles: 0,
                    has_prev: false,
                    has_front: false,
                },
                256_000,
                230_000,
            ));
            let dev = tight_arena.context().device();
            let budget = st.total_budget_bytes;
            let mut alloc = st.allocated_bytes;
            st.ozaki_buckets
                .ensure_storage(dev, 55_000, 256_000, budget, &mut alloc)
                .unwrap();
            st.allocated_bytes = alloc;
            assert!(!cascade_chunk_fits(&st, full_spec, tight_limits));
            assert!(!adjoint_chunk_fits(
                &st,
                AdjointChunkSpec {
                    num_stems: 1,
                    num_quads: 1,
                    chunk_frames: 768,
                    active_tiles: 0,
                    has_prev: false,
                    has_front: false,
                },
                256_000,
                230_000,
            ));
        }

        let cpu = CpuRunner::detect();
        let wref = build_worker_ref(&cpu, 0, 768);
        let fwd = tight_arena
            .run_wave_core_cascade(&WaveCoreCascadeInput {
                num_frames: 768,
                num_quads: 1,
                num_stems: 1,
                active_tiles: 0,
                write_checkpoints: true,
                fixed_point_scan: false,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                base_core_inputs: &wref.base_core_inputs,
                quad_params: &wref.quad_params,
                tile_descriptors: &[],
                has_prev: false,
                has_next: false,
                front_svf_params: None,
                front_seed_ckpt: None,
                wave_seed_ckpt: None,
            })
            .unwrap();
        assert!(max_abs_diff_vec4(&fwd.feature_outputs, &wref.cpu_fwd.feature_outputs) < 1.0e-4);
        let adj = tight_arena
            .run_wave_core_adjoint(&WaveCoreAdjointInput {
                num_frames: 768,
                num_quads: 1,
                num_stems: 1,
                active_tiles: 0,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                core_inputs: &fwd.core_inputs,
                quad_params: &wref.quad_params,
                tile_checkpoints: &fwd.tile_checkpoints,
                d_loss_d_features: &wref.d_loss_d_features,
                feature_outputs: &fwd.feature_outputs,
                tile_descriptors: &[],
                has_prev: false,
                has_next: false,
                deferred_tile_partials: false,
                collect_cb: false,
                front_svf_params: None,
                front_svf_inputs: None,
                front_svf_checkpoints: None,
                front_svf_outputs: None,
                front_exit_adj: None,
                wave_exit_adj: None,
            })
            .unwrap();
        assert!(max_abs_diff_vec4(&adj.d_loss_d_inputs, &wref.cpu_adj.d_loss_d_inputs) < 1.0e-4);
        assert!(max_abs_diff_vec4(&adj.param_grads, &wref.cpu_adj.param_grads) < 1.0e-4);
        assert!(tight_arena.allocated_bytes() <= 230_000);

        let q10_arena = GpuTrainArena::with_budget_profile(
            ctx_ref,
            MemoryBudgetProfile::StreamingHost {
                total_budget_bytes: 2_048_000,
                max_tensor_bytes: 256_000,
            },
        );
        let q10_params: Vec<[f32; 4]> = (0..10)
            .flat_map(|_| wref.quad_params.iter().copied())
            .collect();
        let q10_in: Vec<[f32; 4]> = (0..10)
            .flat_map(|_| {
                wref.base_core_inputs[..256 * CORE_INPUT_VEC4_STRIDE]
                    .iter()
                    .copied()
            })
            .collect();
        let q10_fwd = q10_arena
            .run_wave_core_cascade(&WaveCoreCascadeInput {
                num_frames: 256,
                num_quads: 10,
                num_stems: 1,
                active_tiles: 0,
                write_checkpoints: true,
                fixed_point_scan: false,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                base_core_inputs: &q10_in,
                quad_params: &q10_params,
                tile_descriptors: &[],
                has_prev: false,
                has_next: false,
                front_svf_params: None,
                front_seed_ckpt: None,
                wave_seed_ckpt: None,
            })
            .unwrap();
        let q10_dlf: Vec<[f32; 4]> = (0..10)
            .flat_map(|_| {
                wref.d_loss_d_features[..256 * FEATURE_VEC4_STRIDE]
                    .iter()
                    .copied()
            })
            .collect();
        let _ = q10_arena
            .run_wave_core_adjoint(&WaveCoreAdjointInput {
                num_frames: 256,
                num_quads: 10,
                num_stems: 1,
                active_tiles: 0,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                core_inputs: &q10_fwd.core_inputs,
                quad_params: &q10_params,
                tile_checkpoints: &q10_fwd.tile_checkpoints,
                d_loss_d_features: &q10_dlf,
                feature_outputs: &q10_fwd.feature_outputs,
                tile_descriptors: &[],
                has_prev: false,
                has_next: false,
                deferred_tile_partials: false,
                collect_cb: false,
                front_svf_params: None,
                front_svf_inputs: None,
                front_svf_checkpoints: None,
                front_svf_outputs: None,
                front_exit_adj: None,
                wave_exit_adj: None,
            })
            .unwrap();
        let max_wave_quads = (0..4_usize)
            .map(|b| block_quad_count(b, 10))
            .max()
            .unwrap_or(0);
        let expected_slot7 = (max_wave_quads
            * (EXIT_ADJ_BOUNDARY_VEC4_STRIDE + TILE_ADJ_BOUNDARY_VEC4_STRIDE)
            * 16) as u64;
        assert_eq!(
            q10_arena.lock_state().tile_adj_boundaries.size(),
            expected_slot7
        );
    }
}
