//! Cold-path `.dnam-bin` v5.0 loader constructors for unified Arena 0 `AFARS` [`super::ControlBus`]
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`, zero overflow streams).

#![forbid(unsafe_code)]

pub mod reload;

use core::marker::PhantomData;

use zerocopy::FromZeros;

use super::dispatch::{ANTI_ZIPPER_SNAP_EPS, DEFAULT_ANTI_ZIPPER_POLE, micro_ramp_alpha_chunk};
use super::state::{AfarsRampBank, ControlBus, ControlBusBacking, HostTempoPhaseLock};
use crate::bin::{
    AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, ControlBusAfarsV5Wire, DnamBinView, TempoSyncEntryWire,
};
use crate::control::afars::{AfarsStaticCache, AfarsTargetLookup};
use crate::control::{ControlClampDescriptor, ControlTsynBacking};
use crate::math::{MathBackend, Q0_192Phase, clamp_finite_f32, fp16_to_f32, round_f64};
use crate::types::{Tier, VmError};

pub(crate) struct DecodedControlWire {
    pub lfo_base_hz: [f32; 4],
    pub lfo_skew_base: [f32; 4],
    pub anti_zipper_scale: f32,
    pub ref_sample_rate_hz: f32,
}

pub(crate) fn decode_control_wire_params(
    view: &DnamBinView<'_>,
    afars: &ControlBusAfarsV5Wire,
) -> Result<DecodedControlWire, VmError> {
    afars.validate()?;
    let mut lfo_base_hz = [0.0_f32; 4];
    let mut lfo_skew_base = [0.0_f32; 4];
    for j in 0..4 {
        lfo_base_hz[j] = clamp_finite_f32(afars.hdr.lfo_base_hz[j].get(), 0.0, 16.0, 0.0);
        lfo_skew_base[j] = clamp_finite_f32(
            fp16_to_f32(afars.hdr.lfo_skew_fp16[j].get()),
            -1.0,
            1.0,
            0.0,
        );
    }
    let anti_zipper_scale = {
        let s = view.arena0.meta_and_pooled_pq.anti_zipper_ramp_scale.get();
        if !s.is_finite() || s <= ANTI_ZIPPER_SNAP_EPS {
            DEFAULT_ANTI_ZIPPER_POLE
        } else {
            s.clamp(ANTI_ZIPPER_SNAP_EPS, 1.0)
        }
    };
    let ref_sample_rate_hz = view.header.reference_sample_rate_hz.get() as f32;
    Ok(DecodedControlWire {
        lfo_base_hz,
        lfo_skew_base,
        anti_zipper_scale,
        ref_sample_rate_hz,
    })
}

pub(crate) fn populate_control_backing_from_view(
    view: &DnamBinView<'_>,
    num_controls: usize,
    backing: &mut ControlBusBacking<'_>,
    overwrite_tsyn: bool,
) -> Result<(), VmError> {
    let _xi_dim = ControlClampDescriptor::total_wire_xi_dim(view.control_descriptors)?;
    for (i, wire_desc) in view.control_descriptors.iter().enumerate() {
        let desc = ControlClampDescriptor::from_wire(wire_desc);
        backing.descriptors[i] = desc;
        backing.raw_values[i] = desc.default_val;
    }
    if num_controls < backing.descriptors.len() {
        backing.descriptors[num_controls..].fill(ControlClampDescriptor::empty());
    }
    if num_controls < backing.raw_values.len() {
        backing.raw_values[num_controls..].fill(0.0);
    }
    if num_controls < backing.clamped_values.len() {
        backing.clamped_values[num_controls..].fill(0.0);
    }
    if num_controls < backing.normalized_values.len() {
        backing.normalized_values[num_controls..].fill(0.0);
    }
    if num_controls < backing.active_switch_options.len() {
        backing.active_switch_options[num_controls..].fill(0);
    }

    if overwrite_tsyn {
        match &mut backing.tsyn_entries {
            ControlTsynBacking::Mutable(buf) => {
                let s = buf.as_mut_slice();
                let n_tsyn = view.tsyn_entries.len();
                s[..n_tsyn].copy_from_slice(view.tsyn_entries);
                if n_tsyn < s.len() {
                    s[n_tsyn..].fill(TempoSyncEntryWire::new_zeroed());
                }
            }
            ControlTsynBacking::ReadOnly(_) => {}
        }
    }
    Ok(())
}

impl<'a, B: MathBackend> ControlBus<'a, B> {
    pub(crate) fn apply_decoded_state(
        &mut self,
        decoded: DecodedControlWire,
        tier: Tier,
        host_sample_rate_hz: f32,
        num_controls: usize,
        tsyn_count: usize,
    ) {
        self.target_deltas = [0.0; AFARS_MAX_TARGETS];
        self.prev_target_deltas = [0.0; AFARS_MAX_TARGETS];
        self.current_targets = [0.0; AFARS_MAX_TARGETS];
        self.target_ramp_deltas = [0.0; AFARS_MAX_TARGETS];
        self.ramp_bank.reset();
        self.z_head_target = [0.0; AFARS_Z_HEAD_DIM];
        self.lfo_phases_q192 = [Q0_192Phase::ZERO; 4];
        self.lfo_phasors = [[1.0, 0.0]; 4];
        self.lfo_base_hz = decoded.lfo_base_hz;
        self.lfo_skew_base = decoded.lfo_skew_base;
        self.lfo_skew = decoded.lfo_skew_base;
        self.lfo_active_mask = 0x03;
        self.lfo_rate_oct_mask = 0;
        self.w_lfo_fm_lt = [0.0; 6];
        self.lfo_alpha_up_3k = [0.5; 4];
        self.lfo_alpha_dn_3k = [0.25; 4];
        self.lfo_alpha_up_eff = [0.5; 4];
        self.lfo_alpha_dn_eff = [0.25; 4];
        self.lfo_rate_delta_state = [0.0; 4];
        self.lfo_phase_q32 = [0; 4];
        self.lfo_inc_vm_q32 = [0; 4];
        self.env_states = [0.0; 4];
        self.prev_switch_opts = [0; 16];
        self.switch_ramp_frames = self.afars.effective_switch_ramp_frames();
        self.switch_toggled_pending = false;
        self.anti_zipper_scale = decoded.anti_zipper_scale;
        self.tier = tier;
        self.ref_sample_rate_hz = decoded.ref_sample_rate_hz;
        self.num_controls = num_controls;
        self.tsyn_count = tsyn_count;
        self.ctrl_sub_counter = 0;
        self.is_dirty = true;
        self.afars_cache.reset();
        self.tempo_lock = HostTempoPhaseLock::new(
            (round_f64(f64::from(host_sample_rate_hz)) as i64).clamp(1, 768_000) as u32,
        );

        self.ramp_bank
            .set_active_target_count(self.active_target_count());
        self.ramp_bank.unramped_psi_slots = self.afars_lookup.psi_slots;
        self.sync_active_afars_lfo_config();
        self.configure_sample_rate(host_sample_rate_hz);
        self.reset();
    }

    /// Constructs a `!alloc` [`ControlBus`] from a validated [`DnamBinView`] and caller-owned backing.
    pub fn from_dnam_bin(
        view: &DnamBinView<'_>,
        tier: Tier,
        host_sample_rate_hz: f32,
        mut backing: ControlBusBacking<'a>,
    ) -> Result<Self, VmError> {
        if tier > view.retained_tier {
            return Err(VmError::InvalidTier);
        }
        let num_controls = view.header.num_controls.get() as usize;
        let (ctrl_cap, _) = backing.capacity_limits();
        if num_controls > ctrl_cap {
            return Err(VmError::InsufficientBackingCapacity);
        }
        if !view.tsyn_entries.is_empty()
            && backing.tsyn_entries.as_slice().len() < view.tsyn_entries.len()
        {
            return Err(VmError::InsufficientBackingCapacity);
        }
        let overwrite_tsyn = matches!(backing.tsyn_entries, ControlTsynBacking::Mutable(_));
        populate_control_backing_from_view(view, num_controls, &mut backing, overwrite_tsyn)?;

        let afars = view.arena0.control_bus;
        let decoded = decode_control_wire_params(view, &afars)?;
        let afars_lookup = AfarsTargetLookup::from_wire(&afars);

        let mut bus = Self {
            target_deltas: [0.0; AFARS_MAX_TARGETS],
            prev_target_deltas: [0.0; AFARS_MAX_TARGETS],
            current_targets: [0.0; AFARS_MAX_TARGETS],
            target_ramp_deltas: [0.0; AFARS_MAX_TARGETS],
            ramp_bank: AfarsRampBank::zeroed(),
            z_head_target: [0.0; AFARS_Z_HEAD_DIM],
            lfo_phases_q192: [Q0_192Phase::ZERO; 4],
            lfo_phasors: [[1.0, 0.0]; 4],
            lfo_skew_base: decoded.lfo_skew_base,
            lfo_skew: decoded.lfo_skew_base,
            lfo_base_hz: decoded.lfo_base_hz,
            lfo_active_mask: 0x03,
            lfo_rate_oct_mask: 0,
            w_lfo_fm_lt: [0.0; 6],
            lfo_alpha_up_3k: [0.5; 4],
            lfo_alpha_dn_3k: [0.25; 4],
            lfo_alpha_up_eff: [0.5; 4],
            lfo_alpha_dn_eff: [0.25; 4],
            lfo_rate_delta_state: [0.0; 4],
            lfo_phase_q32: [0; 4],
            lfo_inc_vm_q32: [0; 4],
            ctrl_dt_2pi_f64: core::f64::consts::TAU * (16.0 / 48_000.0),
            inv_fs_vm_q32: crate::math::Q32_SCALE_F64 / 48_000.0,
            env_states: [0.0; 4],
            prev_switch_opts: [0; 16],
            switch_ramp_frames: afars.effective_switch_ramp_frames(),
            switch_toggled_pending: false,
            anti_zipper_scale: decoded.anti_zipper_scale,
            alpha_ramp: micro_ramp_alpha_chunk(16),
            tier,
            ref_sample_rate_hz: decoded.ref_sample_rate_hz,
            host_sample_rate_hz,
            ctrl_stride: 16,
            ctrl_sub_counter: 0,
            num_controls,
            tsyn_count: view.tsyn_entries.len(),
            has_internal_modulators: false,
            is_dirty: true,
            afars,
            afars_lookup,
            afars_cache: AfarsStaticCache::new(),
            tempo_lock: HostTempoPhaseLock::new(48_000),
            backing,
            _backend: PhantomData,
        };
        bus.apply_decoded_state(
            decoded,
            tier,
            host_sample_rate_hz,
            num_controls,
            view.tsyn_entries.len(),
        );
        Ok(bus)
    }

    /// Allocates owned backing storage (`feature = "alloc"`) and loads from `view`.
    #[cfg(feature = "alloc")]
    pub fn from_dnam_bin_owned(
        view: &DnamBinView<'_>,
        tier: Tier,
        host_sample_rate_hz: f32,
    ) -> Result<ControlBus<'static, B>, VmError> {
        let num_controls = view.header.num_controls.get() as usize;
        let backing = ControlBusBacking::new_owned_with_capacity(
            num_controls,
            view.tsyn_entries.len(),
            view.tsyn_entries,
        );
        ControlBus::from_dnam_bin(view, tier, host_sample_rate_hz, backing)
    }

    /// Allocates owned backing storage with explicit minimum reload headroom (`feature = "alloc"`).
    #[cfg(feature = "alloc")]
    pub fn from_dnam_bin_owned_with_headroom(
        view: &DnamBinView<'_>,
        tier: Tier,
        host_sample_rate_hz: f32,
        min_controls: usize,
        min_tsyn_entries: usize,
    ) -> Result<ControlBus<'static, B>, VmError> {
        let num_controls = view.header.num_controls.get() as usize;
        let backing = ControlBusBacking::new_owned_with_capacity(
            min_controls.max(num_controls),
            min_tsyn_entries.max(view.tsyn_entries.len()),
            view.tsyn_entries,
        );
        ControlBus::from_dnam_bin(view, tier, host_sample_rate_hz, backing)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bin::{DnamBinBuildInput, DnamBinView, encode_dnam_bin_into};
    use crate::math::{ScalarBackend, f32_to_fp16};
    use zerocopy::byteorder::little_endian::U16;

    #[test]
    fn test_from_dnam_bin_rejects_missing_tier_and_decodes_lfo_skew_and_switch_ramp() {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        a0.control_bus.hdr.lfo_skew_fp16 = [
            U16::new(f32_to_fp16(0.5)),
            U16::new(f32_to_fp16(-0.5)),
            U16::new(f32_to_fp16(0.25)),
            U16::new(f32_to_fp16(-0.25)),
        ];
        a0.control_bus.hdr.switch_ramp_frames = 32;
        let input = DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: 0,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 128,
            dc_blocker_pole_5hz: crate::math::TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 0.0,
            switch_xfade_samples: 0,
            content_hash_prefix: [0; 8],
            controls: &[],
            tsyn: &[],
            arena0: &a0,
            arena1: None,
            arena2: None,
            arena3: None,
        };
        let mut buf = [0_u8; 128 + crate::bin::ARENA0_LITE_BYTES];
        let n = encode_dnam_bin_into(&input, &mut buf).unwrap();
        let view = DnamBinView::parse(&buf[..n]).unwrap();

        let (mut d, mut r, mut c, mut nm, mut sw) = (
            [ControlClampDescriptor::empty(); 1],
            [0.0; 1],
            [0.0; 1],
            [0.0; 1],
            [0_u8; 1],
        );
        let backing_bad =
            ControlBusBacking::from_slices(&mut d, &mut r, &mut c, &mut nm, &mut sw, &[]).unwrap();
        assert_eq!(
            ControlBus::<ScalarBackend>::from_dnam_bin(&view, Tier::Full, 48_000.0, backing_bad)
                .unwrap_err(),
            VmError::InvalidTier
        );

        let backing =
            ControlBusBacking::from_slices(&mut d, &mut r, &mut c, &mut nm, &mut sw, &[]).unwrap();
        let bus = ControlBus::<ScalarBackend>::from_dnam_bin(&view, Tier::Lite, 384_000.0, backing)
            .unwrap();
        assert_eq!(bus.ctrl_stride, 128);
        assert_eq!(bus.alpha_ramp, 0.03125);
        assert_eq!(bus.lfo_skew, [0.5, -0.5, 0.25, -0.25]);
        assert_eq!(bus.switch_ramp_frames, 32);
    }
}
