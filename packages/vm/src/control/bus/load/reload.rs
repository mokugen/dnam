//! Zero-allocation in-place `.dnam-bin` v5.0 reload implementation and tests for [`ControlBus`]
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`).

#![forbid(unsafe_code)]

use crate::bin::DnamBinView;
use crate::control::afars::AfarsTargetLookup;
use crate::math::MathBackend;
use crate::types::{Tier, VmError};

use super::super::state::ControlBus;
use super::{decode_control_wire_params, populate_control_backing_from_view};

impl<'a, B: MathBackend> ControlBus<'a, B> {
    /// Checks whether the pre-allocated backing slices have enough capacity to reload `view`
    /// without mutating any runtime state (`0` allocs, fail-closed).
    pub fn check_reload_capacity(&self, view: &DnamBinView<'_>) -> Result<(), VmError> {
        let num_controls = view.header.num_controls.get() as usize;
        let (ctrl_cap, tsyn_cap) = self.backing.capacity_limits();
        if num_controls > ctrl_cap {
            return Err(VmError::InsufficientBackingCapacity);
        }
        if !view.tsyn_entries.is_empty() && view.tsyn_entries.len() > tsyn_cap {
            return Err(VmError::InsufficientBackingCapacity);
        }
        Ok(())
    }

    /// Reloads all descriptors, `"TSYN"` rows, unified Arena 0 `AFARS` table, and LFO parameters
    /// in-place from `view` (`0` heap allocations, `0` drops, fail-closed capacity).
    pub fn reload_from_dnam_bin_in_place(
        &mut self,
        view: &DnamBinView<'_>,
        tier: Tier,
        host_sample_rate_hz: f32,
    ) -> Result<(), VmError> {
        if tier > view.retained_tier {
            return Err(VmError::InvalidTier);
        }
        self.check_reload_capacity(view)?;
        let decoded = decode_control_wire_params(view, &view.arena0.control_bus)?;
        let num_controls = view.header.num_controls.get() as usize;
        populate_control_backing_from_view(view, num_controls, &mut self.backing, true)?;

        self.afars = view.arena0.control_bus;
        self.afars_lookup = AfarsTargetLookup::from_wire(&self.afars);
        self.apply_decoded_state(
            decoded,
            tier,
            host_sample_rate_hz,
            num_controls,
            view.tsyn_entries.len(),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bin::{
        ARENA0_LITE_BYTES, DnamBinBuildInput, DnamBinView, TempoSyncEntryWire, encode_dnam_bin_into,
    };
    use crate::control::{ControlClampDescriptor, ControlTsynBacking};
    use crate::math::f32_to_fp16;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16};

    #[test]
    fn test_in_place_reload_preserves_backing_addrs_and_fails_closed() {
        let mut a0_a = DnamBinBuildInput::default_arena0_lite();
        a0_a.control_bus.hdr.switch_ramp_frames = 24;
        let desc0 = ControlClampDescriptor::range(0.0, 1.0, 0.5, 1, [0.0; 3]).to_wire();
        let ctrls_a = [desc0];
        let in_a = DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: 0,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 4_096,
            dc_blocker_pole_5hz: crate::math::TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 0.0,
            switch_xfade_samples: 0,
            content_hash_prefix: [0; 8],
            controls: &ctrls_a,
            tsyn: &[],
            arena0: &a0_a,
            arena1: None,
            arena2: None,
            arena3: None,
        };
        let mut buf_a = [0_u8; 128 + 256 + ARENA0_LITE_BYTES];
        let len_a = encode_dnam_bin_into(&in_a, &mut buf_a).unwrap();
        let view_a = DnamBinView::parse(&buf_a[..len_a]).unwrap();

        let mut a0_b = DnamBinBuildInput::default_arena0_lite();
        a0_b.control_bus.hdr.switch_ramp_frames = 48;
        a0_b.control_bus.hdr.lfo_skew_fp16[0] = U16::new(f32_to_fp16(0.5));
        let ctrls_b = [desc0, desc0];
        let mut tsyn_row = TempoSyncEntryWire::new_zeroed();
        tsyn_row.ctrl_idx = U16::new(0);
        tsyn_row.flags = zerocopy::byteorder::little_endian::U32::new(1);
        tsyn_row.declared_min = F32::new(100.0);
        tsyn_row.declared_max = F32::new(1000.0);
        tsyn_row.div_ratio = F32::new(1.0);
        tsyn_row.bpm_factor = F32::new(1.0);
        tsyn_row.lobatto_anchors = [F32::new(100.0), F32::new(550.0), F32::new(1000.0)];
        let tsyn_b = [tsyn_row];
        let in_b = DnamBinBuildInput {
            controls: &ctrls_b,
            tsyn: &tsyn_b,
            arena0: &a0_b,
            ..in_a
        };
        let mut buf_b = [0_u8; 128 + 512 + ARENA0_LITE_BYTES];
        let len_b = encode_dnam_bin_into(&in_b, &mut buf_b).unwrap();
        let view_b = DnamBinView::parse(&buf_b[..len_b]).unwrap();

        let ctrls_c = [desc0, desc0, desc0];
        let in_c = DnamBinBuildInput {
            controls: &ctrls_c,
            ..in_a
        };
        let mut buf_c = [0_u8; 128 + 512 + ARENA0_LITE_BYTES];
        let len_c = encode_dnam_bin_into(&in_c, &mut buf_c).unwrap();
        let view_c = DnamBinView::parse(&buf_c[..len_c]).unwrap();

        let mut d = [ControlClampDescriptor::empty(); 2];
        let mut r = [0.0_f32; 2];
        let mut c = [0.0_f32; 2];
        let mut n = [0.0_f32; 2];
        let mut s = [0_u8; 2];
        let mut tsyn_mut = [TempoSyncEntryWire::new_zeroed(); 1];
        let backing = super::super::ControlBusBacking::from_mut_slices(
            &mut d,
            &mut r,
            &mut c,
            &mut n,
            &mut s,
            &mut tsyn_mut,
        )
        .unwrap();
        let mut bus = ControlBus::<crate::math::DefaultMathBackend>::from_dnam_bin(
            &view_a,
            Tier::Lite,
            48_000.0,
            backing,
        )
        .unwrap();
        let addrs_before = bus.backing.backing_storage_addrs();

        assert_eq!(
            bus.reload_from_dnam_bin_in_place(&view_c, Tier::Lite, 48_000.0)
                .unwrap_err(),
            VmError::InsufficientBackingCapacity
        );
        assert_eq!(bus.num_controls, 1);
        assert_eq!(bus.switch_ramp_frames, 24);

        bus.reload_from_dnam_bin_in_place(&view_b, Tier::Lite, 384_000.0)
            .unwrap();
        assert_eq!(bus.backing.backing_storage_addrs(), addrs_before);
        assert_eq!(bus.ctrl_stride, 128);
        assert_eq!(bus.num_controls, 2);
        assert_eq!(bus.tsyn_count, 1);
        assert_eq!(bus.switch_ramp_frames, 48);
        assert_eq!(bus.lfo_skew, [0.5, 0.0, 0.0, 0.0]);
        assert_eq!(bus.apply_tempo_bpm(120.0), 1);

        bus.reload_from_dnam_bin_in_place(&view_a, Tier::Lite, 48_000.0)
            .unwrap();
        assert_eq!(bus.num_controls, 1);
        assert_eq!(bus.tsyn_count, 0);
        assert_eq!(bus.apply_tempo_bpm(120.0), 0);
        assert_eq!(bus.backing.raw_values[1], 0.0);

        let mut d_ro = [ControlClampDescriptor::empty(); 2];
        let mut r_ro = [0.0_f32; 2];
        let mut c_ro = [0.0_f32; 2];
        let mut n_ro = [0.0_f32; 2];
        let mut s_ro = [0_u8; 2];
        let backing_ro = super::super::ControlBusBacking::from_slices(
            &mut d_ro,
            &mut r_ro,
            &mut c_ro,
            &mut n_ro,
            &mut s_ro,
            &[],
        )
        .unwrap();
        assert!(matches!(
            backing_ro.tsyn_entries,
            ControlTsynBacking::ReadOnly(_)
        ));
        let mut bus_ro = ControlBus::<crate::math::DefaultMathBackend>::from_dnam_bin(
            &view_a,
            Tier::Lite,
            48_000.0,
            backing_ro,
        )
        .unwrap();
        assert_eq!(
            bus_ro
                .reload_from_dnam_bin_in_place(&view_b, Tier::Lite, 48_000.0)
                .unwrap_err(),
            VmError::InsufficientBackingCapacity
        );
        bus_ro
            .reload_from_dnam_bin_in_place(&view_a, Tier::Lite, 48_000.0)
            .unwrap();
    }
}
