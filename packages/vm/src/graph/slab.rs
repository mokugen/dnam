//! Prefix-nested `SONA v5.0` L1D hot execution slab (`3,904 / 6,400 / 11,008 / 19,008 B`),
//! `!alloc` continuous-time hydration, `3 kHz` control latching, and `0-ULP` chunk-split
//! invariant micro-chunking (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`).

#![forbid(unsafe_code)]

pub mod ctrl_latch;
pub mod hot_tiers;
pub mod hydrate;
pub mod layout;
pub mod microchunk;
pub mod strip_hot;

#[allow(unused_imports)]
pub(crate) use ctrl_latch::step_control_tick_3khz_inline;
pub use ctrl_latch::{
    compute_pooled_q_hoisted, hoist_core_quads_and_readouts, latch_immediate_at_init_or_reset,
    step_control_tick_3khz,
};
#[cfg(feature = "alloc")]
pub use hydrate::{SonaSlabOwnedBacking, hydrate_slab_owned, hydrate_slab_owned_with_headroom};
pub use hydrate::{
    VmReloadHeadroom, check_reload_slab_capacity, hydrate_slab_from_dnam_bin,
    reload_slab_from_dnam_bin_in_place, reset_to_dc_equilibrium, retime_sample_rate,
    set_offline_bounce, set_op_t_write_enable, set_quad_write_enable, set_render_mode, switch_tier,
};
pub use layout::{
    AtomicStripParamsHot, AtomicStripStateHot, FLAG_COLD_FIR_EXT, FLAG_CROSSBAR_ACTIVE,
    FLAG_MONO_OUT, FLAG_OS2X, FLAG_SINGLE_INPUT, FLAG_WET_POLARITY_INV, FLAG_XFADE_ACTIVE,
    LModalColdMeta, MAX_L_MODAL_BANKS, MAX_L_MODAL_BIQUADS, SONA_FULL_HOT_DELTA_BYTES,
    SONA_LITE_HOT_BYTES, SONA_PRO_HOT_DELTA_BYTES, SONA_ULTRA_HOT_DELTA_BYTES,
    SONA_V5_STRIP_HOT_PARAMS_BYTES, SONA_V5_STRIP_TOTAL_HOT_BYTES, SonaColdTail, SonaFullHotDelta,
    SonaHotSlab, SonaLiteHotPrefix, SonaProHotDelta, SonaSlabBacking, SonaUltraHotDelta,
    StripColdMeta, TIER_SWITCH_XFADE_SAMPLES, U1X_PDC_RING_CAP, U1X_PDC_RING_MASK,
    apply_strip_ctrl_latch, hydrate_strip_from_wire, retime_strip_core_rate,
};
pub use microchunk::{process_block_sona, process_tick16_const, step_frame_sona};
#[cfg(target_arch = "x86_64")]
pub(crate) use microchunk::{
    process_block_sona_inline, process_tick16_const_inline, step_frame_sona_inline,
};

use crate::graph::GraphBackend;
use crate::types::VmError;

impl<B: GraphBackend> SonaHotSlab<'_, B> {
    /// Processes a fixed `16`-frame (`3 kHz` tick at `48 kHz`) slice (`#[inline(never)]` RT audit root).
    #[inline(never)]
    pub fn process_tick16_const(
        &mut self,
        in_l: &[f32; 16],
        in_r: &[f32; 16],
        out_l: &mut [f32; 16],
        out_r: &mut [f32; 16],
    ) -> Result<(), VmError> {
        process_tick16_const(self, in_l, in_r, out_l, out_r)
    }

    /// Processes an arbitrary-length stereo block with strict `4`-frame micro-chunk gating.
    #[inline]
    pub fn process_block(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> Result<(), VmError> {
        process_block_sona(self, in_l, in_r, out_l, out_r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "alloc")]
    use crate::bin::{
        Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire, DNBN_FLAG_SINGLE_INPUT,
        LModalSvfQuadWire,
    };
    use crate::bin::{DNBN_FLAG_STEREO_OUT, DnamBinBuildInput, DnamBinView, encode_dnam_bin_into};
    use crate::control::{ControlBusBacking, ControlClampDescriptor};
    use crate::math::{DefaultMathBackend, f32_to_fp16};
    use crate::types::Tier;
    use dnam_kernels::QUAD_FLAG_HOST_WRITE_LOCK;
    #[cfg(feature = "alloc")]
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16};

    fn make_lite_bin_bytes() -> ([u8; 128 + crate::bin::ARENA0_LITE_BYTES + 256], usize) {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        a0.transport_lite.delay_samples = [12.0, 17.0, 23.0, 31.0].map(F32::new);
        a0.transport_lite.g_loop = F32::new(0.4);
        a0.control_bus.tank_dry_mix_fp16 = U16::new(f32_to_fp16(1.0));
        a0.transport_lite.input_gains_fp16 = [0.25; 4].map(|v| U16::new(f32_to_fp16(v)));
        a0.transport_lite.wet_tap_l_fp16 = [0.25; 4].map(|v| U16::new(f32_to_fp16(v)));
        a0.transport_lite.wet_tap_r_fp16 = [0.25; 4].map(|v| U16::new(f32_to_fp16(v)));
        a0.meta_and_pooled_pq.g_di_lr = [F32::new(0.25), F32::new(0.25)];
        a0.strip_0.w_in_mid_fp16 = [0.5, 0.25, 0.0, 0.0].map(|v| U16::new(f32_to_fp16(v)));
        a0.strip_0.stages_l[0].k_fp16 = [U16::new(f32_to_fp16(0.7)); 4];
        a0.strip_0.stages_l[0].c_u_fp16 = [U16::new(f32_to_fp16(1.0)); 4];
        a0.strip_0.w_ro_lr_f32[0][16] = F32::new(0.5);
        a0.strip_0.w_ro_lr_f32[1][16] = F32::new(0.5);
        let input = DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: DNBN_FLAG_STEREO_OUT,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 128,
            dc_blocker_pole_5hz: crate::math::TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 100.0,
            switch_xfade_samples: 0,
            content_hash_prefix: [0; 8],
            controls: &[],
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
    fn test_slab_no_alloc_0ulp_chunk_split_zero_dc_and_host_write_lock() {
        let (buf, n) = make_lite_bin_bytes();
        let view = DnamBinView::parse(&buf[..n]).unwrap();

        let make_slab = || {
            let cold = [SonaColdTail::<DefaultMathBackend>::empty()];
            let descs = [ControlClampDescriptor::empty(); 1];
            let (raw, cl, norm, sw) = ([0.0; 1], [0.0; 1], [0.0; 1], [0; 1]);
            (cold, descs, raw, cl, norm, sw)
        };
        let (mut c1, mut d1, mut r1, mut cl1, mut n1, mut sw1) = make_slab();
        let (mut c2, mut d2, mut r2, mut cl2, mut n2, mut sw2) = make_slab();

        let b1 = SonaSlabBacking {
            control_bus: ControlBusBacking::from_slices(
                &mut d1,
                &mut r1,
                &mut cl1,
                &mut n1,
                &mut sw1,
                &[],
            )
            .unwrap(),
            convolver_fir_ext: &mut [],
            transport_ext_fp16: [&mut [], &mut [], &mut [], &mut []],
            transport_ext_f32: [&mut [], &mut [], &mut [], &mut []],
            transport_schroeder: [&mut [], &mut [], &mut [], &mut []],
            cold_tail: &mut c1,
        };
        let b2 = SonaSlabBacking {
            control_bus: ControlBusBacking::from_slices(
                &mut d2,
                &mut r2,
                &mut cl2,
                &mut n2,
                &mut sw2,
                &[],
            )
            .unwrap(),
            convolver_fir_ext: &mut [],
            transport_ext_fp16: [&mut [], &mut [], &mut [], &mut []],
            transport_ext_f32: [&mut [], &mut [], &mut [], &mut []],
            transport_schroeder: [&mut [], &mut [], &mut [], &mut []],
            cold_tail: &mut c2,
        };
        let mut s_one = hydrate_slab_from_dnam_bin(&view, Tier::Lite, 48_000.0, false, b1).unwrap();
        let mut s_blk = hydrate_slab_from_dnam_bin(&view, Tier::Lite, 48_000.0, false, b2).unwrap();

        // Zero-DC equilibrium: output(+0.0) == +0.0 bit-for-bit.
        let (zl, zr) = step_frame_sona(&mut s_one, 0.0, 0.0).unwrap();
        assert_eq!(zl.to_bits(), 0.0_f32.to_bits());
        assert_eq!(zr.to_bits(), 0.0_f32.to_bits());
        reset_to_dc_equilibrium(&mut s_one);

        // 0-ULP process(1) == process(16).
        let in_l: [f32; 16] = core::array::from_fn(|i| 0.3 * ((i as f32) * 0.25).sin());
        let in_r: [f32; 16] = core::array::from_fn(|i| 0.25 * ((i as f32) * 0.31).cos());
        let (mut ol1, mut or1) = ([0.0_f32; 16], [0.0_f32; 16]);
        let (mut ol16, mut or16) = ([0.0_f32; 16], [0.0_f32; 16]);
        for i in 0..16 {
            let (l, r) = step_frame_sona(&mut s_one, in_l[i], in_r[i]).unwrap();
            ol1[i] = l;
            or1[i] = r;
        }
        s_blk
            .process_tick16_const(&in_l, &in_r, &mut ol16, &mut or16)
            .unwrap();
        for i in 0..16 {
            assert_eq!(ol1[i].to_bits(), ol16[i].to_bits());
            assert_eq!(or1[i].to_bits(), or16[i].to_bits());
        }

        // HOST_WRITE_LOCK persists across reset_to_dc_equilibrium.
        set_quad_write_enable(&mut s_one, true);
        assert_ne!(
            s_one.lite.transport_quad0.flags & QUAD_FLAG_HOST_WRITE_LOCK,
            0
        );
        reset_to_dc_equilibrium(&mut s_one);
        assert_ne!(
            s_one.lite.transport_quad0.flags & QUAD_FLAG_HOST_WRITE_LOCK,
            0
        );
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn test_strip0_invariance_across_lite_to_ultra_and_mono_fast_path_0ulp_parity() {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x000F);
        a0.meta_and_pooled_pq.g_di_lr = [F32::new(0.2), F32::new(0.2)];
        a0.strip_0.w_in_mid_fp16 = [0.6, -0.3, 0.2, 0.1].map(|v| U16::new(f32_to_fp16(v)));
        a0.strip_0.stages_l[0].c_lp_fp16 = [U16::new(f32_to_fp16(0.5)); 4];
        a0.strip_0.stages_l[0].c_u_fp16 = [U16::new(f32_to_fp16(0.5)); 4];
        a0.strip_0.stages_s[0].drive_fp16 = [U16::new(f32_to_fp16(1.5)); 4];
        a0.strip_0.stages_s[0].lin_mix_fp16 = [U16::new(f32_to_fp16(0.25)); 4];
        a0.strip_0.w_ro_lr_f32[0][12] = F32::new(0.4);
        a0.strip_0.w_ro_lr_f32[1][12] = F32::new(0.4);
        a0.l_modal_lite[0] = LModalSvfQuadWire::neutral();
        a0.l_modal_lite[0].b_gamma[0] = F32::new(0.5);
        a0.l_modal_lite[0].w_lp_l[0] = F32::new(0.25);
        a0.l_modal_lite[0].w_lp_r[0] = F32::new(0.25);

        let mut a1 = Arena1FullDeltaWire::new_zeroed();
        a1.strip_1 = a0.strip_0;
        let mut a2 = Arena2ProDeltaWire::new_zeroed();
        a2.strips_pro[0] = a0.strip_0;
        a2.strips_pro[1] = a0.strip_0;
        let mut a3 = Arena3UltraDeltaWire::new_zeroed();
        a3.strips_ultra[0] = a0.strip_0;
        a3.strips_ultra[1] = a0.strip_0;
        a3.strips_ultra[2] = a0.strip_0;
        a3.strips_ultra[3] = a0.strip_0;

        let build = |flags: u16| {
            crate::bin::encode_dnam_bin(&DnamBinBuildInput {
                reference_sample_rate_hz: 48_000,
                header_flags: flags,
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
                arena1: Some(&a1),
                arena2: Some(&a2),
                arena3: Some(&a3),
            })
            .unwrap()
        };

        let bin_st = build(DNBN_FLAG_STEREO_OUT);
        let bin_mo = build(DNBN_FLAG_SINGLE_INPUT);
        let view_st = DnamBinView::parse(&bin_st).unwrap();
        let view_mo = DnamBinView::parse(&bin_mo).unwrap();

        let in_l: [f32; 64] = core::array::from_fn(|i| 0.4 * ((i as f32) * 0.17).sin());
        let mut ref_s0 = None;
        for tier in [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra] {
            let mut slab =
                hydrate_slab_owned::<DefaultMathBackend>(&view_st, tier, 48_000.0, false).unwrap();
            let (mut ol, mut or) = ([0.0_f32; 64], [0.0_f32; 64]);
            slab.process_block(&in_l, &in_l, &mut ol, &mut or).unwrap();
            if let Some(prev) = ref_s0 {
                assert_eq!(
                    slab.lite.strip0_state, prev,
                    "Strip 0 state drifted at {tier:?}"
                );
            } else {
                ref_s0 = Some(slab.lite.strip0_state);
            }
        }

        // 0-ULP 1->1 mono fast path == centered 2->2 stereo parity (`REQ-7.4`).
        let mut slab_st =
            hydrate_slab_owned::<DefaultMathBackend>(&view_st, Tier::Lite, 48_000.0, false)
                .unwrap();
        let mut slab_mo =
            hydrate_slab_owned::<DefaultMathBackend>(&view_mo, Tier::Lite, 48_000.0, false)
                .unwrap();
        assert!(slab_mo.can_use_mono_fast_path());
        let (mut sl, mut sr) = ([0.0_f32; 64], [0.0_f32; 64]);
        let (mut ml, mut mr) = ([0.0_f32; 64], [0.0_f32; 64]);
        slab_st
            .process_block(&in_l, &in_l, &mut sl, &mut sr)
            .unwrap();
        slab_mo
            .process_block(&in_l, &in_l, &mut ml, &mut mr)
            .unwrap();
        for i in 0..64 {
            assert_eq!(sl[i].to_bits(), sr[i].to_bits(), "stereo L!=R at {i}");
            assert_eq!(
                ml[i].to_bits(),
                sl[i].to_bits(),
                "mono fast path mismatch at {i}"
            );
            assert_eq!(mr[i].to_bits(), sr[i].to_bits(), "mono R mismatch at {i}");
        }
    }
}
