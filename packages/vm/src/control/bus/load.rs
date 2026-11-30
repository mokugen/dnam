//! Cold-path `.dnam-bin` loader constructors for [`super::ControlBus`] (`#![no_std]`, `!alloc`,
//! `#![forbid(unsafe_code)]`, deterministic `GRA`, zero `CEXT`).

#![forbid(unsafe_code)]

pub mod reload;
pub mod wire_gra;

use core::marker::PhantomData;

use zerocopy::{FromBytes, FromZeros};

use super::dispatch::{
    ANTI_ZIPPER_SNAP_EPS, DEFAULT_ANTI_ZIPPER_POLE, STAGE_TARGET_SLOTS, micro_ramp_alpha_chunk,
};
use super::state::{ControlBus, ControlBusBacking, GraRampBank, HostTempoPhaseLock};
use crate::bin::{
    Arena0ControlBusWire, CP1_STREAM_FLAG_HAS_ULTRA, CP1_STREAM_MAGIC, Cp1StreamHeaderWire,
    DnamBinView, TempoSyncEntryWire,
};
use crate::control::cp1::{
    Cp1ContributorSlot, count_distinct_contributor_controls, decode_cp1_contributors,
};
use crate::control::exact_int::{ExactIntFactorAccumulator, MAX_EXACT_CONTRIBUTORS};
use crate::control::gra::{GraBaseWeights, GraStaticCache, GraTierProfile, GraUltraWeights};
use crate::control::{ControlClampDescriptor, ControlTsynBacking};
use crate::math::{
    MathBackend, Q0_192Phase, clamp_finite_f32, fp16_to_f32, round_f64, sanitize_finite_f32,
};
use crate::types::{Tier, VmError};
use wire_gra::{GRA_STREAM_MAGIC, decode_gra_weights};

#[inline]
fn canonical_zero(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

/// Decodes `lfo_skew[0..2]` from `arena0.control_bus_lite.lfo_skew_fp16`, clamping finite values
/// to `[-1.0, 1.0]` with `0.0` fallback (`ref[container.dnam.load-validation]`).
#[inline]
pub(crate) fn decode_lfo_skew(a0_cb: &Arena0ControlBusWire) -> [f32; 2] {
    [0, 1].map(|j| {
        canonical_zero(clamp_finite_f32(
            fp16_to_f32(a0_cb.lfo_skew_fp16[j].get()),
            -1.0,
            1.0,
            0.0,
        ))
    })
}

/// Decodes `base_tank_dry_mix` from `tank_dry_mix_fp16`: `0x0000 -> 0.0`, finite -> `[-2.0, 2.0]`,
/// non-finite -> `1.0` (`ref[container.dnam.load-validation]`).
#[inline]
pub(crate) fn decode_tank_dry_mix(raw_fp16: u16) -> f32 {
    if raw_fp16 == 0 {
        0.0
    } else {
        canonical_zero(clamp_finite_f32(fp16_to_f32(raw_fp16), -2.0, 2.0, 1.0))
    }
}

pub(crate) fn required_cp1_contributors(view: &DnamBinView<'_>) -> Result<usize, VmError> {
    if !view.cp1_overflow.is_empty() && !view.cp1_overflow.starts_with(&GRA_STREAM_MAGIC) {
        let (hdr, _) = Cp1StreamHeaderWire::read_from_prefix(view.cp1_overflow)
            .or(Err(VmError::InvalidCp1Stream))?;
        if hdr.magic != CP1_STREAM_MAGIC
            || (hdr.flags & !CP1_STREAM_FLAG_HAS_ULTRA) != 0
            || hdr.reserved != 0
        {
            return Err(VmError::InvalidCp1Stream);
        }
        let count = usize::from(hdr.count.get());
        if count > MAX_EXACT_CONTRIBUTORS {
            return Err(VmError::InvalidCp1Stream);
        }
        Ok(count)
    } else {
        let count = usize::from(view.arena0.control_bus_lite.cp1_dir.cp1_dir_count.get());
        if count > 8 || view.arena0.control_bus_lite.cp1_dir.flags.get() != 0 {
            return Err(VmError::InvalidCp1Stream);
        }
        Ok(count)
    }
}

pub(crate) struct DecodedControlWire {
    pub u_int_base: [[f32; 8]; 4],
    pub u_int_ultra: [[[f32; 8]; 4]; 3],
    pub w_ctrl: [[f32; 16]; 16],
    pub w_ctrl_ultra: [[f32; 4]; 16],
    pub lfo_dphi_train: [f32; 2],
    pub lfo_skew: [f32; 2],
    pub base_tank_dry_mix: f32,
    pub trust_radius_mh: f32,
    pub anti_zipper_scale: f32,
    pub ref_sample_rate_hz: f32,
}

pub(crate) fn decode_control_wire_params(view: &DnamBinView<'_>, tier: Tier) -> DecodedControlWire {
    let a0_cb = &view.arena0.control_bus_lite;
    let a3_cb = if tier == Tier::Ultra {
        view.arena3.map(|a3| &a3.control_bus_ultra_delta)
    } else {
        None
    };

    let mut u_int_base = [[0.0_f32; 8]; 4];
    for f in 0..4 {
        for d in 0..4 {
            u_int_base[f][d] = sanitize_finite_f32(a0_cb.u_int_base[f][d].get());
        }
    }
    let mut u_int_ultra = [[[0.0_f32; 8]; 4]; 3];
    let mut w_ctrl = [[0.0_f32; 16]; 16];
    for (r, dst_row) in w_ctrl.iter_mut().enumerate() {
        for (c, dst) in dst_row.iter_mut().enumerate() {
            *dst = sanitize_finite_f32(a0_cb.w_ctrl[r][c].get());
        }
    }
    let mut w_ctrl_ultra = [[0.0_f32; 4]; 16];
    if let Some(a3) = a3_cb {
        for f in 0..4 {
            for d in 0..4 {
                u_int_ultra[0][f][d] = sanitize_finite_f32(a3.u_int_ultra[f][d].get());
            }
        }
        for (r, dst_row) in w_ctrl_ultra.iter_mut().enumerate() {
            for (c, dst) in dst_row.iter_mut().enumerate() {
                *dst = sanitize_finite_f32(a3.w_ctrl_ultra[r][c].get());
            }
        }
    }

    let lfo_dphi_train = [
        clamp_finite_f32(
            a0_cb.lfo_dphi_train[0].get(),
            -core::f32::consts::PI,
            core::f32::consts::PI,
            0.0,
        ),
        clamp_finite_f32(
            a0_cb.lfo_dphi_train[1].get(),
            -core::f32::consts::PI,
            core::f32::consts::PI,
            0.0,
        ),
    ];
    let lfo_skew = decode_lfo_skew(a0_cb);
    let base_tank_dry_mix = decode_tank_dry_mix(a0_cb.tank_dry_mix_fp16.get());
    let trust_radius_mh = {
        let tr = a0_cb.trust_radius_mh.get();
        if !tr.is_finite() || tr <= 0.0 {
            1.0
        } else {
            tr.clamp(0.01, 16.0)
        }
    };
    let anti_zipper_scale = {
        let s = view.arena0.crossbar.anti_zipper_ramp_scale.get();
        if !s.is_finite() || s <= ANTI_ZIPPER_SNAP_EPS {
            DEFAULT_ANTI_ZIPPER_POLE
        } else {
            s.clamp(ANTI_ZIPPER_SNAP_EPS, 1.0)
        }
    };
    let ref_sample_rate_hz = view.header.reference_sample_rate_hz.get() as f32;

    DecodedControlWire {
        u_int_base,
        u_int_ultra,
        w_ctrl,
        w_ctrl_ultra,
        lfo_dphi_train,
        lfo_skew,
        base_tank_dry_mix,
        trust_radius_mh,
        anti_zipper_scale,
        ref_sample_rate_hz,
    }
}

pub(crate) fn populate_control_backing_from_view(
    view: &DnamBinView<'_>,
    tier: Tier,
    num_controls: usize,
    backing: &mut ControlBusBacking<'_>,
    overwrite_tsyn: bool,
) -> Result<(usize, usize), VmError> {
    let a0_cb = &view.arena0.control_bus_lite;
    let a3_cb = if tier == Tier::Ultra {
        view.arena3.map(|a3| &a3.control_bus_ultra_delta)
    } else {
        None
    };
    let num_contributors = decode_cp1_contributors(
        a0_cb,
        a3_cb,
        view.cp1_overflow,
        num_controls,
        &mut backing.contributors,
    )?;
    if num_contributors < backing.contributors.len() {
        backing.contributors[num_contributors..].fill(Cp1ContributorSlot::zero());
    }
    let distinct_contributor_controls =
        count_distinct_contributor_controls(&backing.contributors[..num_contributors]);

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
    Ok((num_contributors, distinct_contributor_controls))
}

#[derive(Clone, Copy)]
pub(crate) struct ControlLoadCounts {
    pub controls: usize,
    pub contributors: usize,
    pub distinct_controls: usize,
    pub tsyn: usize,
}

impl<'a, B: MathBackend> ControlBus<'a, B> {
    pub(crate) fn apply_decoded_state(
        &mut self,
        decoded: DecodedControlWire,
        tier: Tier,
        host_sample_rate_hz: f32,
        counts: ControlLoadCounts,
    ) {
        self.stage_targets = [0.0; STAGE_TARGET_SLOTS];
        self.prev_stage_targets = [0.0; STAGE_TARGET_SLOTS];
        self.current_stage_params = [0.0; STAGE_TARGET_SLOTS];
        self.stage_ramp_deltas = [0.0; STAGE_TARGET_SLOTS];
        self.ramp_bank.reset();
        self.z_head = [0.0; 4];
        self.ctrl_basis_4 = [0.0; 4];
        self.z_head_ultra = [0.0; 4];
        self.z_stage_ultra = [0.0; 4];
        self.lfo_phases_q192 = [Q0_192Phase::ZERO; 4];
        self.lfo_dphi_host_bits = [0; 2];
        self.lfo_dphi_train = decoded.lfo_dphi_train;
        self.lfo_phasors = [[1.0, 0.0]; 4];
        self.lfo_skew = [decoded.lfo_skew[0], decoded.lfo_skew[1], 0.0, 0.0];
        self.lfo_base_hz = [0.0; 4];
        self.lfo_active_mask = 0x03;
        self.lfo_rate_oct_mask = 0;
        self.quad_lfo_mode = false;
        self.w_lfo_fm_lt = [0.0; 6];
        self.lfo_alpha_up_3k = [0.5; 4];
        self.lfo_alpha_dn_3k = [0.25; 4];
        self.lfo_alpha_up_eff = [0.5; 4];
        self.lfo_alpha_dn_eff = [0.25; 4];
        self.lfo_rate_delta_state = [0.0; 4];
        self.lfo_phase_q32 = [0; 4];
        self.lfo_inc_vm_q32 = [0; 4];
        self.ctrl_dt_2pi_f64 = 0.0;
        self.inv_fs_vm_q32 = 0.0;
        self.legacy_lfo_inc_vm_q32 = [0; 2];
        self.gra_lfo_rate_state = 0.0;
        self.env_states = [0.0; 4];
        self.base_tank_dry_mix = decoded.base_tank_dry_mix;
        self.trust_radius_mh = decoded.trust_radius_mh;
        self.anti_zipper_scale = decoded.anti_zipper_scale;
        self.alpha_ramp = micro_ramp_alpha_chunk(16);
        self.tier = tier;
        self.ref_sample_rate_hz = decoded.ref_sample_rate_hz;
        self.host_sample_rate_hz = if host_sample_rate_hz.is_finite() && host_sample_rate_hz > 0.0 {
            host_sample_rate_hz
        } else {
            48_000.0
        };
        let fs_u32 =
            (round_f64(f64::from(self.host_sample_rate_hz)) as i64).clamp(1, 768_000) as u32;
        self.tempo_lock = HostTempoPhaseLock::new(fs_u32);
        self.ctrl_stride = 16;
        self.ctrl_sub_counter = 0;
        self.num_controls = counts.controls;
        self.num_contributors = counts.contributors;
        self.distinct_contributor_controls = counts.distinct_controls;
        self.tsyn_count = counts.tsyn;
        self.is_dirty = true;
        self.u_int_base = decoded.u_int_base;
        self.u_int_ultra = decoded.u_int_ultra;
        self.w_ctrl = decoded.w_ctrl;
        self.w_ctrl_ultra = decoded.w_ctrl_ultra;
        self.gra_cache.invalidate();
        self.exact_fm_base = [ExactIntFactorAccumulator::new(counts.contributors); 4];
        self.exact_fm_ultra = [ExactIntFactorAccumulator::new(counts.contributors); 4];
        self.sync_active_gra_lfo_config();
        self.configure_sample_rate(self.host_sample_rate_hz);
        self.reset();
    }

    /// Loads and initializes [`ControlBus`] from a validated [`DnamBinView`] without heap allocation
    /// (provided `backing` capacity meets `num_controls` and decoded `CP1` count).
    pub fn from_dnam_bin(
        view: &DnamBinView<'_>,
        tier: Tier,
        host_sample_rate_hz: f32,
        mut backing: ControlBusBacking<'a>,
    ) -> Result<Self, VmError> {
        crate::math::warm_simd_feature_caches();
        if tier > view.retained_tier {
            return Err(VmError::InvalidTier);
        }
        let num_controls = view.header.num_controls.get() as usize;
        let (ctrl_cap, cp1_cap, tsyn_cap) = backing.capacity_limits();
        let req_cp1 = required_cp1_contributors(view)?;
        let tsyn_needs_copy = matches!(backing.tsyn_entries, ControlTsynBacking::Mutable(_));
        if num_controls > ctrl_cap
            || req_cp1 > cp1_cap
            || (tsyn_needs_copy && view.tsyn_entries.len() > tsyn_cap)
        {
            return Err(VmError::InsufficientBackingCapacity);
        }
        let (num_contributors, distinct_contributor_controls) = populate_control_backing_from_view(
            view,
            tier,
            num_controls,
            &mut backing,
            tsyn_needs_copy,
        )?;
        let decoded = decode_control_wire_params(view, tier);
        let mut bus = Self {
            stage_targets: [0.0; STAGE_TARGET_SLOTS],
            prev_stage_targets: [0.0; STAGE_TARGET_SLOTS],
            current_stage_params: [0.0; STAGE_TARGET_SLOTS],
            stage_ramp_deltas: [0.0; STAGE_TARGET_SLOTS],
            ramp_bank: GraRampBank::zeroed(),
            z_head: [0.0; 4],
            ctrl_basis_4: [0.0; 4],
            z_head_ultra: [0.0; 4],
            z_stage_ultra: [0.0; 4],
            lfo_phases_q192: [Q0_192Phase::ZERO; 4],
            lfo_dphi_host_bits: [0; 2],
            lfo_dphi_train: [0.0; 2],
            lfo_phasors: [[1.0, 0.0]; 4],
            lfo_skew: [0.0; 4],
            lfo_base_hz: [0.0; 4],
            lfo_active_mask: 0x03,
            lfo_rate_oct_mask: 0,
            quad_lfo_mode: false,
            w_lfo_fm_lt: [0.0; 6],
            lfo_alpha_up_3k: [0.5; 4],
            lfo_alpha_dn_3k: [0.25; 4],
            lfo_alpha_up_eff: [0.5; 4],
            lfo_alpha_dn_eff: [0.25; 4],
            lfo_rate_delta_state: [0.0; 4],
            lfo_phase_q32: [0; 4],
            lfo_inc_vm_q32: [0; 4],
            ctrl_dt_2pi_f64: 0.0,
            inv_fs_vm_q32: 0.0,
            legacy_lfo_inc_vm_q32: [0; 2],
            gra_lfo_rate_state: 0.0,
            env_states: [0.0; 4],
            base_tank_dry_mix: 1.0,
            trust_radius_mh: 1.0,
            anti_zipper_scale: DEFAULT_ANTI_ZIPPER_POLE,
            alpha_ramp: micro_ramp_alpha_chunk(16),
            tier,
            ref_sample_rate_hz: 48_000.0,
            host_sample_rate_hz: 48_000.0,
            ctrl_stride: 16,
            ctrl_sub_counter: 0,
            num_controls,
            num_contributors,
            distinct_contributor_controls,
            tsyn_count: view.tsyn_entries.len(),
            has_internal_modulators: false,
            is_dirty: true,
            u_int_base: [[0.0; 8]; 4],
            u_int_ultra: [[[0.0; 8]; 4]; 3],
            w_ctrl: [[0.0; 16]; 16],
            w_ctrl_ultra: [[0.0; 4]; 16],
            gra_base: GraBaseWeights::zeros(GraTierProfile::Lite),
            gra_ultra: GraUltraWeights::zeros(GraTierProfile::Ultra),
            gra_has_ultra: false,
            gra_cache: GraStaticCache::new(),
            tempo_lock: HostTempoPhaseLock::new(48_000),
            exact_fm_base: [ExactIntFactorAccumulator::new(num_contributors); 4],
            exact_fm_ultra: [ExactIntFactorAccumulator::new(num_contributors); 4],
            backing,
            _backend: PhantomData,
        };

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
            &mut bus.gra_base,
            &mut bus.gra_ultra,
            &mut bus.gra_has_ultra,
        )?;
        bus.apply_decoded_state(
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
        Ok(bus)
    }

    /// Allocates owned backing storage with extra reload headroom and initializes [`ControlBus`].
    #[cfg(feature = "alloc")]
    pub fn from_dnam_bin_owned_with_headroom(
        view: &DnamBinView<'a>,
        tier: Tier,
        host_sample_rate_hz: f32,
        min_controls: usize,
        min_contributors: usize,
        min_tsyn_entries: usize,
    ) -> Result<Self, VmError> {
        let num_controls = view.header.num_controls.get() as usize;
        let req_contrib = required_cp1_contributors(view).unwrap_or(8);
        let ctrl_cap = num_controls.max(min_controls);
        let cp1_cap = req_contrib.max(min_contributors);
        let tsyn_cap = view.tsyn_entries.len().max(min_tsyn_entries);
        let backing = ControlBusBacking::new_owned_with_capacity(
            ctrl_cap,
            cp1_cap,
            tsyn_cap,
            view.tsyn_entries,
        );
        Self::from_dnam_bin(view, tier, host_sample_rate_hz, backing)
    }

    /// Allocates owned backing storage and initializes [`ControlBus`] from `view`.
    #[cfg(feature = "alloc")]
    pub fn from_dnam_bin_owned(
        view: &DnamBinView<'a>,
        tier: Tier,
        host_sample_rate_hz: f32,
    ) -> Result<Self, VmError> {
        Self::from_dnam_bin_owned_with_headroom(view, tier, host_sample_rate_hz, 0, 8, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bin::{DnamBinBuildInput, encode_dnam_bin_into};
    use crate::math::f32_to_fp16;
    use zerocopy::byteorder::little_endian::U16;

    #[test]
    fn test_from_dnam_bin_rejects_missing_tier_and_decodes_lfo_skew_and_dry_mix() {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        a0.control_bus_lite.lfo_skew_fp16 =
            [U16::new(f32_to_fp16(0.5)), U16::new(f32_to_fp16(-2.0))];
        a0.control_bus_lite.tank_dry_mix_fp16 = U16::new(f32_to_fp16(0.75));
        assert_eq!(decode_lfo_skew(&a0.control_bus_lite), [0.5, -1.0]);
        assert_eq!(decode_tank_dry_mix(0), 0.0);
        assert_eq!(decode_tank_dry_mix(0x7E00), 1.0);

        let desc = ControlClampDescriptor::range(0.0, 1.0, 0.5, 1, [0.0; 3]).to_wire();
        let controls = [desc];
        let input = DnamBinBuildInput {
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
            controls: &controls,
            cp1_overflow: &[],
            tsyn: &[],
            cext: None,
            arena0: &a0,
            arena1: None,
            arena2: None,
            arena3: None,
        };
        let mut buf = [0_u8; 8_192];
        let len = encode_dnam_bin_into(&input, &mut buf).unwrap();
        let view = DnamBinView::parse(&buf[..len]).unwrap();

        let mut d = [ControlClampDescriptor::empty(); 1];
        let (mut r, mut c, mut n, mut s) = ([0.0; 1], [0.0; 1], [0.0; 1], [0_u8; 1]);
        let mut slots = [Cp1ContributorSlot::zero(); 8];
        let backing_err =
            ControlBusBacking::from_slices(&mut d, &mut r, &mut c, &mut n, &mut s, &mut slots, &[])
                .unwrap();
        assert_eq!(
            ControlBus::<crate::math::DefaultMathBackend>::from_dnam_bin(
                &view,
                Tier::Full,
                48_000.0,
                backing_err
            )
            .unwrap_err(),
            VmError::InvalidTier
        );
        let backing_ok =
            ControlBusBacking::from_slices(&mut d, &mut r, &mut c, &mut n, &mut s, &mut slots, &[])
                .unwrap();
        let bus = ControlBus::<crate::math::DefaultMathBackend>::from_dnam_bin(
            &view,
            Tier::Lite,
            48_000.0,
            backing_ok,
        )
        .unwrap();
        assert_eq!(bus.base_tank_dry_mix(), 0.75);
        assert_eq!(bus.lfo_skew, [0.5, -1.0, 0.0, 0.0]);
    }
}
