//! Zero-allocation in-place latched `AFARS` control target and reset helpers on [`SonaVm`]
//! for deterministic host/solver sweeping (`#![no_std]`, `#![forbid(unsafe_code)]`).

use crate::bin::{AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetKind};
use crate::graph::{GraphBackend, latch_immediate_at_init_or_reset, step_control_tick_3khz};
use crate::types::VmError;

use super::SonaVm;

impl<'a, B: GraphBackend> SonaVm<'a, B> {
    /// Resets DSP/slew state to resting equilibrium, disables `ControlBus`, latches an explicit
    /// slice of `(AfarsTargetKind, delta)` pairs and dense `z_head[0..8]`, and snaps hoisted
    /// registers with `0` allocations.
    #[inline(never)]
    pub fn reset_with_latched_afars_targets(
        &mut self,
        targets: &[(AfarsTargetKind, f32)],
        z_head: &[f32; AFARS_Z_HEAD_DIM],
    ) {
        self.slab.cold_mut().ctrl_bus = None;
        self.reset();
        {
            let cold = self.slab.cold_mut();
            let n = targets.len().min(AFARS_MAX_TARGETS);
            cold.latched_target_count = n;
            cold.latched_target_kinds.fill(None);
            cold.latched_target_deltas.fill(0.0);
            for (i, &(kind, delta)) in targets.iter().take(n).enumerate() {
                cold.latched_target_kinds[i] = Some(kind);
                cold.latched_target_deltas[i] = delta;
            }
            cold.latched_z_head = *z_head;
        }
        latch_immediate_at_init_or_reset(&mut self.slab);
    }

    /// Updates latched `AFARS` target deltas and `z_head[0..8]` in place and steps one `3 kHz`
    /// control slew/hoist tick without resetting delay or filter states.
    #[inline(never)]
    pub fn set_latched_afars_targets_tick(
        &mut self,
        targets: &[(AfarsTargetKind, f32)],
        z_head: &[f32; AFARS_Z_HEAD_DIM],
    ) {
        {
            let cold = self.slab.cold_mut();
            cold.ctrl_bus = None;
            let n = targets.len().min(AFARS_MAX_TARGETS);
            let mut kinds_changed = n != cold.latched_target_count;
            cold.latched_target_count = n;
            for (i, &(kind, delta)) in targets.iter().take(n).enumerate() {
                if cold.latched_target_kinds[i] != Some(kind) {
                    cold.latched_target_kinds[i] = Some(kind);
                    kinds_changed = true;
                }
                cold.latched_target_deltas[i] = delta;
            }
            if n < AFARS_MAX_TARGETS {
                cold.latched_target_kinds[n..].fill(None);
                cold.latched_target_deltas[n..].fill(0.0);
            }
            if kinds_changed {
                cold.hoisted_initialized = false;
            }
            cold.latched_z_head = *z_head;
        }
        step_control_tick_3khz(&mut self.slab);
    }

    /// Resets DSP/slew and `ControlBus` state, applies `ctrl_values` (`(ctrl_idx, phys_val)`), and
    /// immediately snaps all `ControlBus` / slew / hoisted registers with `0` heap allocations.
    pub fn reset_and_set_controls_immediate(
        &mut self,
        ctrl_values: &[(usize, f32)],
    ) -> Result<(), VmError> {
        self.reset();
        self.set_controls_batch(ctrl_values)?;
        latch_immediate_at_init_or_reset(&mut self.slab);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use dnam_kernels::f32_to_fp16;
    use zerocopy::byteorder::little_endian::U16;

    use super::*;
    use crate::bin::{
        AfarsTargetId, ControlBusAfarsV5Wire, DNBN_FLAG_STEREO_OUT, DnamBinBuildInput, StripLParam,
        StripSParam, encode_dnam_bin_into,
    };
    use crate::control::{ControlBusBacking, ControlClampDescriptor};
    use crate::graph::SonaColdTail;
    use crate::math::DefaultMathBackend;
    use crate::types::Tier;
    use crate::vm::SonaVmBacking;

    fn build_stage_latch_test_bin() -> ([u8; 128 + crate::bin::ARENA0_LITE_BYTES + 256], usize) {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        a0.strip_0.w_in_mid_fp16[0] = U16::new(f32_to_fp16(0.5));
        a0.strip_0.w_ro_lr_f32[0][0] = zerocopy::byteorder::little_endian::F32::new(0.5);
        a0.strip_0.w_ro_lr_f32[1][0] = zerocopy::byteorder::little_endian::F32::new(0.5);
        a0.strip_0.stages_l[0].k_fp16[0] = U16::new(f32_to_fp16(0.85));
        a0.strip_0.stages_s[0].drive_fp16[0] = U16::new(f32_to_fp16(1.25));
        a0.strip_0.stages_s[0].wf_mix_fp16[0] = U16::new(f32_to_fp16(0.35));

        let mut afars = ControlBusAfarsV5Wire::active_empty();
        afars.hdr.num_targets = 3;
        afars.target_ids[0] = U16::new(
            AfarsTargetId::encode(AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: StripLParam::Log2Fc,
            })
            .unwrap()
            .0,
        );
        afars.target_ids[1] = U16::new(
            AfarsTargetId::encode(AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: StripLParam::K,
            })
            .unwrap()
            .0,
        );
        afars.target_ids[2] = U16::new(
            AfarsTargetId::encode(AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::Log2Drive,
            })
            .unwrap()
            .0,
        );
        afars.recompute_tier_target_ends().unwrap();
        afars.hdr.num_curves_1d = 1;
        afars.hdr.num_terms_1d = 3;
        afars.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
            0,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.0, 1.0],
            None,
            0,
            3,
        )
        .unwrap();
        for (i, val) in [0.45_f32, -0.15_f32, 0.60_f32].into_iter().enumerate() {
            afars.terms_1d[i].target_slot = i as u8;
            afars.terms_1d[i].curve_idx = 0;
            afars.terms_1d[i].y_knots_fp16[2] = U16::new(f32_to_fp16(val));
        }
        a0.control_bus = afars;
        let raw_desc = ControlClampDescriptor::range(-1.0, 1.0, 0.0, 1, [0.0; 3]).to_wire();

        let input = DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: DNBN_FLAG_STEREO_OUT,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 128,
            dc_blocker_pole_5hz: crate::math::TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 0.0,
            switch_xfade_samples: 0,
            content_hash_prefix: [0; 8],
            controls: &[raw_desc],
            tsyn: &[],
            arena0: &a0,
            arena1: None,
            arena2: None,
            arena3: None,
        };
        let mut buf = [0_u8; 128 + crate::bin::ARENA0_LITE_BYTES + 256];
        let n = encode_dnam_bin_into(&input, &mut buf).unwrap();
        (buf, n)
    }

    #[test]
    fn test_stage_latch_zero_alloc_equivalence_and_tick_stepping() {
        let (buf, n) = build_stage_latch_test_bin();

        let mut cold_ref = [SonaColdTail::<DefaultMathBackend>::empty()];
        let mut descs_ref = [ControlClampDescriptor::empty(); 1];
        let (mut raw_ref, mut cl_ref, mut norm_ref, mut sw_ref) =
            ([0.0; 1], [0.0; 1], [0.0; 1], [0; 1]);
        let ctrl_ref = ControlBusBacking::from_slices(
            &mut descs_ref,
            &mut raw_ref,
            &mut cl_ref,
            &mut norm_ref,
            &mut sw_ref,
            &[],
        )
        .unwrap();
        let mut vm_ref = SonaVm::<DefaultMathBackend>::open_dnam_bin(
            &buf[..n],
            Tier::Lite,
            48_000.0,
            SonaVmBacking {
                control_bus: ctrl_ref,
                refl_ext_ring: &mut [],
                transport_ext_fp16: [&mut [], &mut [], &mut [], &mut []],
                transport_ext_f32: [&mut [], &mut [], &mut [], &mut []],
                transport_schroeder: [&mut [], &mut [], &mut [], &mut []],
                cold_tail: &mut cold_ref,
            },
        )
        .unwrap();

        let mut cold_reuse = [SonaColdTail::<DefaultMathBackend>::empty()];
        let mut descs_reuse = [ControlClampDescriptor::empty(); 1];
        let (mut raw_reuse, mut cl_reuse, mut norm_reuse, mut sw_reuse) =
            ([0.0; 1], [0.0; 1], [0.0; 1], [0; 1]);
        let ctrl_reuse = ControlBusBacking::from_slices(
            &mut descs_reuse,
            &mut raw_reuse,
            &mut cl_reuse,
            &mut norm_reuse,
            &mut sw_reuse,
            &[],
        )
        .unwrap();
        let mut vm_reuse = SonaVm::<DefaultMathBackend>::open_dnam_bin(
            &buf[..n],
            Tier::Lite,
            48_000.0,
            SonaVmBacking {
                control_bus: ctrl_reuse,
                refl_ext_ring: &mut [],
                transport_ext_fp16: [&mut [], &mut [], &mut [], &mut []],
                transport_ext_f32: [&mut [], &mut [], &mut [], &mut []],
                transport_schroeder: [&mut [], &mut [], &mut [], &mut []],
                cold_tail: &mut cold_reuse,
            },
        )
        .unwrap();

        // 1. `reset_and_set_controls_immediate` matches fresh `open_dnam_bin` 0-ULP
        assert!(
            vm_reuse
                .reset_and_set_controls_immediate(&[(99, 0.5)])
                .is_err()
        );
        let _ = vm_reuse.step_frame(0.3, -0.2).unwrap();
        vm_reuse
            .reset_and_set_controls_immediate(&[(0, 0.75)])
            .unwrap();
        vm_ref.set_control_physical(0, 0.75).unwrap();
        latch_immediate_at_init_or_reset(&mut vm_ref.slab);
        for t in 0..64 {
            let x = 0.25 * ((t as f32) * 0.17).sin();
            let y_ref = vm_ref.step_frame(x, -x).unwrap();
            let y_reuse = vm_reuse.step_frame(x, -x).unwrap();
            assert_eq!(y_ref.0.to_bits(), y_reuse.0.to_bits());
            assert_eq!(y_ref.1.to_bits(), y_reuse.1.to_bits());
        }

        // 2. `reset_with_latched_afars_targets` & continuous `set_latched_afars_targets_tick`
        let targets = [
            (
                AfarsTargetKind::StripL {
                    strip: 0,
                    stage: 0,
                    lane: 0,
                    param: StripLParam::Log2Fc,
                },
                0.35_f32,
            ),
            (
                AfarsTargetKind::StripS {
                    strip: 0,
                    cell: 0,
                    lane: 0,
                    param: StripSParam::Log2Drive,
                },
                0.55_f32,
            ),
        ];
        let z_head = [0.1, -0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        vm_ref.reset_with_latched_afars_targets(&targets, &z_head);
        vm_reuse.reset_with_latched_afars_targets(&targets, &z_head);
        for t in 0..32 {
            let x = 0.20 * ((t as f32) * 0.11).cos();
            let y_ref = vm_ref.step_frame(x, x).unwrap();
            let y_reuse = vm_reuse.step_frame(x, x).unwrap();
            assert_eq!(y_ref.0.to_bits(), y_reuse.0.to_bits());
            assert_eq!(y_ref.1.to_bits(), y_reuse.1.to_bits());
        }

        let updated = [
            targets[0],
            (
                AfarsTargetKind::StripS {
                    strip: 0,
                    cell: 0,
                    lane: 0,
                    param: StripSParam::Log2Drive,
                },
                -0.25_f32,
            ),
        ];
        vm_reuse.set_latched_afars_targets_tick(&updated, &z_head);
        let y_tick = vm_reuse.step_frame(0.15, -0.15).unwrap();
        assert!(y_tick.0.is_finite() && y_tick.1.is_finite());
    }
}
