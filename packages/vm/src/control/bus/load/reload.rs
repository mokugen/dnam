//! Zero-allocation in-place `.dnam-bin` reload implementation and tests for [`ControlBus`]
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, deterministic `GRA` / zero `CEXT`).

#![forbid(unsafe_code)]

use crate::bin::DnamBinView;
use crate::math::MathBackend;
use crate::types::{Tier, VmError};

use super::super::state::ControlBus;
use super::wire_gra::decode_gra_weights;
use super::{
    ControlLoadCounts, decode_control_wire_params, populate_control_backing_from_view,
    required_cp1_contributors,
};

impl<'a, B: MathBackend> ControlBus<'a, B> {
    /// Reloads all descriptors, `CP1` contributors, `"TSYN"` rows, `GRA` / legacy dispatch
    /// matrices, and LFO parameters in-place from `view` (`0` heap allocations, `0` drops,
    /// fail-closed capacity).
    pub fn reload_from_dnam_bin_in_place(
        &mut self,
        view: &DnamBinView<'_>,
        tier: Tier,
        host_sample_rate_hz: f32,
    ) -> Result<(), VmError> {
        if tier > view.retained_tier {
            return Err(VmError::InvalidTier);
        }
        let num_controls = view.header.num_controls.get() as usize;
        let (ctrl_cap, cp1_cap, tsyn_cap) = self.backing.capacity_limits();
        if num_controls > ctrl_cap {
            return Err(VmError::InsufficientBackingCapacity);
        }
        if !view.tsyn_entries.is_empty() && view.tsyn_entries.len() > tsyn_cap {
            return Err(VmError::InsufficientBackingCapacity);
        }
        let req_cp1 = required_cp1_contributors(view)?;
        if req_cp1 > cp1_cap {
            return Err(VmError::InsufficientBackingCapacity);
        }
        let (num_contributors, distinct_contributor_controls) =
            populate_control_backing_from_view(view, tier, num_controls, &mut self.backing, true)?;

        let a0_cb = &view.arena0.control_bus_lite;
        let a3_cb = if tier == Tier::Ultra || view.retained_tier == Tier::Ultra {
            view.arena3.map(|a3| &a3.control_bus_ultra_delta)
        } else {
            None
        };
        decode_gra_weights(
            a0_cb,
            a3_cb,
            view.cp1_overflow,
            &mut self.gra_base,
            &mut self.gra_ultra,
            &mut self.gra_has_ultra,
        )?;

        let decoded = decode_control_wire_params(view, tier);
        self.apply_decoded_state(
            decoded,
            tier,
            host_sample_rate_hz,
            ControlLoadCounts {
                controls: num_controls,
                contributors: num_contributors,
                distinct_controls: distinct_contributor_controls,
                tsyn: view.tsyn_entries.len(),
            },
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bin::{DnamBinBuildInput, DnamBinView, TempoSyncEntryWire, encode_dnam_bin_into};
    use crate::control::{ControlClampDescriptor, ControlTsynBacking, Cp1ContributorSlot};
    use crate::math::f32_to_fp16;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16};

    #[test]
    fn test_in_place_reload_preserves_backing_addrs_and_fails_closed() {
        let mut a0_a = DnamBinBuildInput::default_arena0_lite();
        a0_a.control_bus_lite.tank_dry_mix_fp16 = U16::new(f32_to_fp16(0.25));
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
            ro_pole_48k: 0.99,
            switch_xfade_samples: 0,
            content_hash_prefix: [0; 8],
            controls: &ctrls_a,
            cp1_overflow: &[],
            tsyn: &[],
            cext: None,
            arena0: &a0_a,
            arena1: None,
            arena2: None,
            arena3: None,
        };
        let mut buf_a = [0_u8; 16_384];
        let len_a = encode_dnam_bin_into(&in_a, &mut buf_a).unwrap();
        let view_a = DnamBinView::parse(&buf_a[..len_a]).unwrap();

        let mut a0_b = DnamBinBuildInput::default_arena0_lite();
        a0_b.control_bus_lite.tank_dry_mix_fp16 = U16::new(f32_to_fp16(0.75));
        a0_b.control_bus_lite.lfo_skew_fp16 = [U16::new(f32_to_fp16(0.5)), U16::new(0)];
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
        let mut buf_b = [0_u8; 16_384];
        let len_b = encode_dnam_bin_into(&in_b, &mut buf_b).unwrap();
        let view_b = DnamBinView::parse(&buf_b[..len_b]).unwrap();

        let ctrls_c = [desc0, desc0, desc0];
        let in_c = DnamBinBuildInput {
            controls: &ctrls_c,
            ..in_a
        };
        let mut buf_c = [0_u8; 16_384];
        let len_c = encode_dnam_bin_into(&in_c, &mut buf_c).unwrap();
        let view_c = DnamBinView::parse(&buf_c[..len_c]).unwrap();

        let mut d = [ControlClampDescriptor::empty(); 2];
        let mut r = [0.0_f32; 2];
        let mut c = [0.0_f32; 2];
        let mut n = [0.0_f32; 2];
        let mut s = [0_u8; 2];
        let mut slots = [Cp1ContributorSlot::zero(); 8];
        let mut tsyn_mut = [TempoSyncEntryWire::new_zeroed(); 1];
        let backing = super::super::ControlBusBacking::from_mut_slices(
            &mut d,
            &mut r,
            &mut c,
            &mut n,
            &mut s,
            &mut slots,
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

        assert_eq!(
            bus.reload_from_dnam_bin_in_place(&view_c, Tier::Lite, 48_000.0)
                .unwrap_err(),
            VmError::InsufficientBackingCapacity
        );
        assert_eq!(bus.num_controls, 1);
        assert_eq!(bus.base_tank_dry_mix(), 0.25);

        bus.reload_from_dnam_bin_in_place(&view_b, Tier::Lite, 96_000.0)
            .unwrap();
        assert_eq!(bus.num_controls, 2);
        assert_eq!(bus.tsyn_count, 1);
        assert_eq!(bus.base_tank_dry_mix(), 0.75);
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
        let mut slots_ro = [Cp1ContributorSlot::zero(); 8];
        let backing_ro = super::super::ControlBusBacking::from_slices(
            &mut d_ro,
            &mut r_ro,
            &mut c_ro,
            &mut n_ro,
            &mut s_ro,
            &mut slots_ro,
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
