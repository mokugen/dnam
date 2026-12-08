//! Persistent GPU slot allocation, budget projection, and sentinel sequence tracking for
//! [`super::GpuTrainArena`].

use zerocopy::IntoBytes;
use zerocopy::byteorder::little_endian::U64;

use crate::error::TrainError;

pub(super) const fn align_slot_bytes(need_bytes: u64) -> u64 {
    let clamped = if need_bytes < 16 { 16 } else { need_bytes };
    (clamped + 15) & !15
}

/// Shared `(cap_bytes, budget_bytes)` bounds passed to arena allocation helpers.
#[derive(Clone, Copy)]
pub(super) struct ArenaLimits {
    pub cap_bytes: u64,
    pub budget_bytes: u64,
}

#[derive(Debug)]
pub(super) struct ArenaSlot {
    pub label: &'static str,
    buf: Option<wgpu::Buffer>,
}

impl ArenaSlot {
    pub(super) const fn new(label: &'static str) -> Self {
        Self { label, buf: None }
    }

    pub(super) fn size(&self) -> u64 {
        self.buf.as_ref().map_or(0, wgpu::Buffer::size)
    }

    pub(super) fn ensure_storage(
        &mut self,
        device: &wgpu::Device,
        need_bytes: u64,
        storage_cap_bytes: u64,
        total_budget_bytes: u64,
        allocated_bytes: &mut u64,
    ) -> Result<wgpu::Buffer, TrainError> {
        self.ensure_buffer_with_usage(
            device,
            need_bytes,
            storage_cap_bytes,
            total_budget_bytes,
            allocated_bytes,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        )
    }

    pub(super) fn ensure_readback(
        &mut self,
        device: &wgpu::Device,
        need_bytes: u64,
        storage_cap_bytes: u64,
        total_budget_bytes: u64,
        allocated_bytes: &mut u64,
    ) -> Result<wgpu::Buffer, TrainError> {
        self.ensure_buffer_with_usage(
            device,
            need_bytes,
            storage_cap_bytes,
            total_budget_bytes,
            allocated_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        )
    }

    fn ensure_buffer_with_usage(
        &mut self,
        device: &wgpu::Device,
        need_bytes: u64,
        binding_cap_bytes: u64,
        total_budget_bytes: u64,
        allocated_bytes: &mut u64,
        usage: wgpu::BufferUsages,
    ) -> Result<wgpu::Buffer, TrainError> {
        let aligned = align_slot_bytes(need_bytes);
        if aligned > binding_cap_bytes {
            return Err(TrainError::BindingExceedsCap {
                buffer: self.label,
                bytes: aligned,
                cap_bytes: binding_cap_bytes,
            });
        }
        if let Some(ref existing) = self.buf
            && existing.size() >= aligned
        {
            return Ok(existing.clone());
        }
        let old_size = self.size();
        let next_total = allocated_bytes
            .saturating_sub(old_size)
            .saturating_add(aligned);
        if next_total > total_budget_bytes {
            return Err(TrainError::BindingExceedsCap {
                buffer: "gpu_train_arena_total",
                bytes: next_total,
                cap_bytes: total_budget_bytes,
            });
        }
        // Drop old buffer before allocating larger capacity to avoid transient double-counting in VRAM.
        self.buf = None;
        let created = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(self.label),
            size: aligned,
            usage,
            mapped_at_creation: false,
        });
        *allocated_bytes = next_total;
        self.buf = Some(created.clone());
        Ok(created)
    }
}

#[derive(Debug)]
pub(super) struct ArenaState {
    pub allocated_bytes: u64,
    pub total_budget_bytes: u64,
    pub core_inputs: ArenaSlot,
    pub quad_params: ArenaSlot,
    pub tile_checkpoints: ArenaSlot,
    pub feature_outputs: ArenaSlot,
    pub d_loss_d_features: ArenaSlot,
    pub d_loss_d_inputs: ArenaSlot,
    pub param_grads: ArenaSlot,
    pub tile_adj_boundaries: ArenaSlot,
    pub exit_adj_wave: [ArenaSlot; 4],
    pub tile_descriptors: ArenaSlot,
    pub tile_weight_grads: ArenaSlot,
    pub front_inputs: ArenaSlot,
    pub front_params: ArenaSlot,
    pub front_checkpoints: ArenaSlot,
    pub front_features: ArenaSlot,
    pub front_d_loss_d_features: ArenaSlot,
    pub front_d_loss_d_inputs: ArenaSlot,
    pub front_param_grads: ArenaSlot,
    pub front_copy_descriptors: ArenaSlot,
    pub front_exit_adj: ArenaSlot,
    pub ozaki_features: ArenaSlot,
    pub ozaki_targets: ArenaSlot,
    pub ozaki_scales: ArenaSlot,
    pub ozaki_buckets: ArenaSlot,
    pub opt_theta: ArenaSlot,
    pub opt_grad: ArenaSlot,
    pub opt_bounds: ArenaSlot,
    pub opt_state: ArenaSlot,
    pub opt_dir: ArenaSlot,
    pub opt_diag_precond: ArenaSlot,
    pub prescreen_in: ArenaSlot,
    pub prescreen_tgt: ArenaSlot,
    pub prescreen_seeds: ArenaSlot,
    pub prescreen_losses: ArenaSlot,
    pub dummy_tiny: ArenaSlot,
    pub readbacks: [ArenaSlot; 6],
    pub exit_adj_readbacks: [ArenaSlot; 5],
    pub dispatch_seq: u64,
    pub sentinel_src: Option<wgpu::Buffer>,
    pub sentinel_rb: Option<wgpu::Buffer>,
}

impl ArenaState {
    pub(super) fn new(total_budget_bytes: u64) -> Self {
        Self {
            allocated_bytes: 0,
            total_budget_bytes,
            core_inputs: ArenaSlot::new("arena_core_inputs"),
            quad_params: ArenaSlot::new("arena_quad_params"),
            tile_checkpoints: ArenaSlot::new("arena_tile_checkpoints"),
            feature_outputs: ArenaSlot::new("arena_feature_outputs"),
            d_loss_d_features: ArenaSlot::new("arena_d_loss_d_features"),
            d_loss_d_inputs: ArenaSlot::new("arena_d_loss_d_inputs"),
            param_grads: ArenaSlot::new("arena_param_grads"),
            tile_adj_boundaries: ArenaSlot::new("arena_tile_adj_boundaries"),
            exit_adj_wave: [
                ArenaSlot::new("arena_exit_adj_w0"),
                ArenaSlot::new("arena_exit_adj_w1"),
                ArenaSlot::new("arena_exit_adj_w2"),
                ArenaSlot::new("arena_exit_adj_w3"),
            ],
            tile_descriptors: ArenaSlot::new("arena_tile_descriptors"),
            tile_weight_grads: ArenaSlot::new("arena_tile_weight_grads"),
            front_inputs: ArenaSlot::new("arena_front_inputs"),
            front_params: ArenaSlot::new("arena_front_params"),
            front_checkpoints: ArenaSlot::new("arena_front_checkpoints"),
            front_features: ArenaSlot::new("arena_front_features"),
            front_d_loss_d_features: ArenaSlot::new("arena_front_dlf"),
            front_d_loss_d_inputs: ArenaSlot::new("arena_front_du"),
            front_param_grads: ArenaSlot::new("arena_front_pgrad"),
            front_copy_descriptors: ArenaSlot::new("arena_front_copy_desc"),
            front_exit_adj: ArenaSlot::new("arena_front_exit_adj"),
            ozaki_features: ArenaSlot::new("arena_ozaki_features"),
            ozaki_targets: ArenaSlot::new("arena_ozaki_targets"),
            ozaki_scales: ArenaSlot::new("arena_ozaki_scales"),
            ozaki_buckets: ArenaSlot::new("arena_ozaki_buckets"),
            opt_theta: ArenaSlot::new("arena_opt_theta"),
            opt_grad: ArenaSlot::new("arena_opt_grad"),
            opt_bounds: ArenaSlot::new("arena_opt_bounds"),
            opt_state: ArenaSlot::new("arena_opt_state"),
            opt_dir: ArenaSlot::new("arena_opt_dir"),
            opt_diag_precond: ArenaSlot::new("arena_opt_diag_precond"),
            prescreen_in: ArenaSlot::new("arena_prescreen_in"),
            prescreen_tgt: ArenaSlot::new("arena_prescreen_tgt"),
            prescreen_seeds: ArenaSlot::new("arena_prescreen_seeds"),
            prescreen_losses: ArenaSlot::new("arena_prescreen_losses"),
            dummy_tiny: ArenaSlot::new("arena_dummy_tiny"),
            readbacks: [
                ArenaSlot::new("arena_rb0"),
                ArenaSlot::new("arena_rb1"),
                ArenaSlot::new("arena_rb2"),
                ArenaSlot::new("arena_rb3"),
                ArenaSlot::new("arena_rb4"),
                ArenaSlot::new("arena_rb5"),
            ],
            exit_adj_readbacks: [
                ArenaSlot::new("arena_exit_rb0"),
                ArenaSlot::new("arena_exit_rb1"),
                ArenaSlot::new("arena_exit_rb2"),
                ArenaSlot::new("arena_exit_rb3"),
                ArenaSlot::new("arena_exit_rb_front"),
            ],
            dispatch_seq: 0,
            sentinel_src: None,
            sentinel_rb: None,
        }
    }

    pub(super) fn prepare_sentinel(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (u64, wgpu::Buffer, wgpu::Buffer) {
        self.dispatch_seq = self.dispatch_seq.wrapping_add(1).max(1);
        let seq = self.dispatch_seq;
        let src = self
            .sentinel_src
            .get_or_insert_with(|| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("arena_sentinel_src"),
                    size: 16,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            })
            .clone();
        let rb = self
            .sentinel_rb
            .get_or_insert_with(|| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("arena_sentinel_rb"),
                    size: 16,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .clone();
        let payload = [U64::new(seq), U64::new(!seq)];
        queue.write_buffer(&src, 0, payload.as_bytes());
        (seq, src, rb)
    }

    pub(super) fn project_allocations(&self, updates: &[(&ArenaSlot, u64)]) -> (u64, u64) {
        let mut max_single = 0_u64;
        let mut total = self.allocated_bytes;
        for (slot, need_bytes) in updates {
            let aligned = align_slot_bytes(*need_bytes);
            max_single = max_single.max(aligned);
            let old = slot.size();
            if aligned > old {
                total = total.saturating_sub(old).saturating_add(aligned);
            }
        }
        (max_single, total)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::context::WgpuContext;
    use super::super::{GpuTrainArena, SharedGpuRef};
    use super::*;
    use crate::planner::MemoryBudgetProfile;

    #[test]
    fn test_arena_slot_cap_and_reuse_invariants() {
        let Ok(ctx) = WgpuContext::try_new() else {
            return;
        };
        let arena = GpuTrainArena::with_budget_profile(
            SharedGpuRef::new(ctx),
            MemoryBudgetProfile::StreamingHost {
                total_budget_bytes: 256,
                max_tensor_bytes: 128,
            },
        );
        assert_eq!(arena.total_budget_bytes(), 256);
        assert_eq!(arena.allocated_bytes(), 0);
        let mut st_guard = arena.lock_state();
        let st = &mut *st_guard;
        let dev = arena.context().device();
        let err = st
            .core_inputs
            .ensure_storage(dev, 512, 128, 256, &mut st.allocated_bytes)
            .unwrap_err();
        assert!(matches!(err, TrainError::BindingExceedsCap { .. }));

        st.core_inputs
            .ensure_storage(dev, 64, 128, 256, &mut st.allocated_bytes)
            .unwrap();
        assert_eq!(st.allocated_bytes, 64);
        st.core_inputs
            .ensure_storage(dev, 48, 128, 256, &mut st.allocated_bytes)
            .unwrap();
        assert_eq!(st.allocated_bytes, 64);
    }

    #[test]
    fn test_arena_project_allocations_tracks_alignment_and_growth() {
        let st = ArenaState::new(1024);
        assert_eq!(st.project_allocations(&[(&st.core_inputs, 1)]), (16, 16));
        assert_eq!(
            st.project_allocations(&[(&st.core_inputs, 17), (&st.quad_params, 20)]),
            (32, 64)
        );
    }
}
