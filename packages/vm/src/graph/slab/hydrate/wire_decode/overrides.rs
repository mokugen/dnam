//! `ModalConvolver` Early FIR, Kautz SoA, and per-tier prefix-override wire decoders
//! (`#![no_std]`, `#![forbid(unsafe_code)]`, `ref[container.dnam.tier-prefix]`).

#![forbid(unsafe_code)]

use core::mem::{align_of, size_of};

use zerocopy::byteorder::little_endian::{F32, U16};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::bin::{
    CONVOLVER_KAUTZ_BLOCKS_PER_TIER, DnamBinView, LinearReadoutFullWire, LinearReadoutProWire,
    LinearReadoutUltraWire, SONA_META_CONVOLVER_PREFIX_OVERRIDES,
    SONA_META_CONVOLVER_PREFIX_SKIP_FULL, SONA_META_CONVOLVER_PREFIX_SKIP_PRO,
};
use crate::graph::GraphBackend;
use crate::math::{clamp_finite_f32, fp16_to_f32, sanitize_finite_f32};
use crate::types::{Tier, VmError};

use super::super::super::layout::{SonaColdTail, SonaHotSlab};
use super::{
    FULL_CORE_LANES, PRO_CORE_LANES, READOUT_WEIGHTS_PER_LANE, RO_GAINS_SCALAR_COUNT,
    ULTRA_CORE_LANES, clamp_finite_fp16, decode_crossbar_block_snapshot,
    decode_lite_crossbar_snapshot,
};

const fn w_ro_and_mods_override_offset(tier_lanes: usize) -> usize {
    tier_lanes * READOUT_WEIGHTS_PER_LANE + RO_GAINS_SCALAR_COUNT
}

const FULL_OVERRIDE_OFFSET: usize = w_ro_and_mods_override_offset(FULL_CORE_LANES);
const PRO_OVERRIDE_OFFSET: usize = w_ro_and_mods_override_offset(PRO_CORE_LANES);
const ULTRA_OVERRIDE_OFFSET: usize = w_ro_and_mods_override_offset(ULTRA_CORE_LANES);

const LITE_FIR_TAPS: usize = Tier::Lite.early_fir_taps();
const FULL_FIR_TAPS: usize = Tier::Full.early_fir_taps();
const PRO_FIR_TAPS: usize = Tier::Pro.early_fir_taps();
const ULTRA_FIR_TAPS: usize = Tier::Ultra.early_fir_taps();
const FULL_DELTA_FIR_TAPS: usize = FULL_FIR_TAPS - LITE_FIR_TAPS;
const PRO_DELTA_FIR_TAPS: usize = PRO_FIR_TAPS - FULL_FIR_TAPS;
const ULTRA_DELTA_FIR_TAPS: usize = ULTRA_FIR_TAPS - PRO_FIR_TAPS;

const _: () = assert!(FULL_OVERRIDE_OFFSET == 296);
const _: () = assert!(PRO_OVERRIDE_OFFSET == 392);
const _: () = assert!(ULTRA_OVERRIDE_OFFSET == 488);
const _: () = assert!(LITE_FIR_TAPS == 32 && FULL_DELTA_FIR_TAPS == 16);
const _: () = assert!(PRO_DELTA_FIR_TAPS == 48 && ULTRA_DELTA_FIR_TAPS == 32);

#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
struct PrefixOverrideFullWire {
    fir_l: [F32; 16],
    fir_r: [F32; 16],
    c_re_l: [F32; 4],
    c_im_l: [F32; 4],
    c_re_r: [F32; 4],
    c_im_r: [F32; 4],
}

#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
struct PrefixOverrideProWire {
    fir_l: [F32; 32],
    fir_r: [F32; 32],
    c_re_l: [F32; 8],
    c_im_l: [F32; 8],
    c_re_r: [F32; 8],
    c_im_r: [F32; 8],
}

#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
struct PrefixOverrideUltraWire {
    fir_l: [F32; 48],
    fir_r: [F32; 48],
    c_re_l: [F32; 12],
    c_im_l: [F32; 12],
    c_re_r: [F32; 12],
    c_im_r: [F32; 12],
}

const _: () = assert!(
    size_of::<PrefixOverrideFullWire>() == 192 && align_of::<PrefixOverrideFullWire>() == 1
);
const _: () =
    assert!(size_of::<PrefixOverrideProWire>() == 384 && align_of::<PrefixOverrideProWire>() == 1);
const _: () = assert!(
    size_of::<PrefixOverrideUltraWire>() == 576 && align_of::<PrefixOverrideUltraWire>() == 1
);

fn copy_base_fir_and_kautz<B: GraphBackend>(view: &DnamBinView<'_>, slab: &mut SonaHotSlab<'_, B>) {
    let mut base_fir_l = [0.0_f32; ULTRA_FIR_TAPS];
    let mut base_fir_r = [0.0_f32; ULTRA_FIR_TAPS];
    let cold = slab.cold_mut();
    for (i, tap) in view.arena0.conv_fir_lite.fir_l.iter().enumerate() {
        base_fir_l[i] = clamp_finite_f32(tap.get(), -16.0, 16.0, 0.0);
        base_fir_r[i] =
            clamp_finite_f32(view.arena0.conv_fir_lite.fir_r[i].get(), -16.0, 16.0, 0.0);
    }
    cold.wire_kautz[0] = view.arena0.conv_kautz_lite[0];
    cold.wire_kautz[1] = view.arena0.conv_kautz_lite[1];
    cold.wire_er_lite = view.arena0.conv_er_lite;
    for (i, dst) in cold.conv_fir_morph_lite_fp16.iter_mut().enumerate() {
        *dst = clamp_finite_fp16(
            view.arena0.conv_fir_morph_lite_fp16[i].get(),
            -16.0,
            16.0,
            0.0,
        );
    }
    if let Some(a1) = view.arena1 {
        for i in 0..FULL_DELTA_FIR_TAPS {
            base_fir_l[LITE_FIR_TAPS + i] =
                clamp_finite_f32(a1.conv_fir_full.fir_l[i].get(), -16.0, 16.0, 0.0);
            base_fir_r[LITE_FIR_TAPS + i] =
                clamp_finite_f32(a1.conv_fir_full.fir_r[i].get(), -16.0, 16.0, 0.0);
        }
        cold.wire_kautz[2] = a1.conv_kautz_full;
        cold.wire_er_full = a1.conv_er_full;
        for (i, dst) in cold.conv_fir_morph_full_fp16.iter_mut().enumerate() {
            *dst = clamp_finite_fp16(a1.conv_fir_morph_full_fp16[i].get(), -16.0, 16.0, 0.0);
        }
    }
    if let Some(a2) = view.arena2 {
        for i in 0..PRO_DELTA_FIR_TAPS {
            base_fir_l[FULL_FIR_TAPS + i] =
                clamp_finite_f32(a2.conv_fir_pro.fir_l[i].get(), -16.0, 16.0, 0.0);
            base_fir_r[FULL_FIR_TAPS + i] =
                clamp_finite_f32(a2.conv_fir_pro.fir_r[i].get(), -16.0, 16.0, 0.0);
        }
        for b in 0..CONVOLVER_KAUTZ_BLOCKS_PER_TIER[2] {
            cold.wire_kautz[3 + b] = a2.conv_kautz_pro[b];
        }
    }
    if let Some(a3) = view.arena3 {
        for i in 0..ULTRA_DELTA_FIR_TAPS {
            base_fir_l[PRO_FIR_TAPS + i] =
                clamp_finite_f32(a3.conv_fir_ultra.fir_l[i].get(), -16.0, 16.0, 0.0);
            base_fir_r[PRO_FIR_TAPS + i] =
                clamp_finite_f32(a3.conv_fir_ultra.fir_r[i].get(), -16.0, 16.0, 0.0);
        }
        for b in 0..CONVOLVER_KAUTZ_BLOCKS_PER_TIER[3] {
            cold.wire_kautz[6 + b] = a3.conv_kautz_ultra[b];
        }
    }
    let tap_counts = [LITE_FIR_TAPS, FULL_FIR_TAPS, PRO_FIR_TAPS, ULTRA_FIR_TAPS];
    let mut cum_banks = 0_usize;
    for t in 0..=view.retained_tier.index() {
        cum_banks += CONVOLVER_KAUTZ_BLOCKS_PER_TIER[t];
        let tc = tap_counts[t];
        cold.tier_fir_l[t][..tc].copy_from_slice(&base_fir_l[..tc]);
        cold.tier_fir_r[t][..tc].copy_from_slice(&base_fir_r[..tc]);
        for b in 0..cum_banks {
            let blk = &cold.wire_kautz[b];
            for lane in 0..4 {
                let m = b * 4 + lane;
                cold.tier_kautz_b_gamma[t][m] =
                    sanitize_finite_f32(blk.b_gamma[lane].get()).max(0.0);
                cold.tier_kautz_c_l[t][m] = (
                    sanitize_finite_f32(blk.c_re_l[lane].get()),
                    sanitize_finite_f32(blk.c_im_l[lane].get()),
                );
                cold.tier_kautz_c_r[t][m] = (
                    sanitize_finite_f32(blk.c_re_r[lane].get()),
                    sanitize_finite_f32(blk.c_im_r[lane].get()),
                );
            }
        }
    }
}

fn apply_override_slice<
    const N_PRE: usize,
    const N_EXT: usize,
    const K_PRE: usize,
    const K_EXT: usize,
>(
    cold: &mut SonaColdTail<'_, impl GraphBackend>,
    tier_idx: usize,
    ov_fir: (&[F32], &[F32]),
    ov_c: (&[F32], &[F32], &[F32], &[F32]),
    extra: &[U16],
) {
    for i in 0..N_PRE {
        cold.tier_fir_l[tier_idx][i] = clamp_finite_f32(ov_fir.0[i].get(), -16.0, 16.0, 0.0);
        cold.tier_fir_r[tier_idx][i] = clamp_finite_f32(ov_fir.1[i].get(), -16.0, 16.0, 0.0);
    }
    for i in 0..N_EXT {
        cold.tier_fir_l[tier_idx][N_PRE + i] =
            clamp_finite_f32(fp16_to_f32(extra[i].get()), -16.0, 16.0, 0.0);
        cold.tier_fir_r[tier_idx][N_PRE + i] =
            clamp_finite_f32(fp16_to_f32(extra[N_EXT + i].get()), -16.0, 16.0, 0.0);
    }
    for m in 0..K_PRE {
        cold.tier_kautz_c_l[tier_idx][m] = (
            sanitize_finite_f32(ov_c.0[m].get()),
            sanitize_finite_f32(ov_c.1[m].get()),
        );
        cold.tier_kautz_c_r[tier_idx][m] = (
            sanitize_finite_f32(ov_c.2[m].get()),
            sanitize_finite_f32(ov_c.3[m].get()),
        );
    }
    let total_pairs = K_PRE + K_EXT;
    let bg_base = N_EXT * 2;
    for m in 0..total_pairs {
        cold.tier_kautz_b_gamma[tier_idx][m] =
            sanitize_finite_f32(fp16_to_f32(extra[bg_base + m].get())).max(0.0);
    }
    let c_base = bg_base + total_pairs;
    for k in 0..K_EXT {
        let m = K_PRE + k;
        let off = c_base + 4 * k;
        cold.tier_kautz_c_l[tier_idx][m] = (
            sanitize_finite_f32(fp16_to_f32(extra[off].get())),
            sanitize_finite_f32(fp16_to_f32(extra[off + 1].get())),
        );
        cold.tier_kautz_c_r[tier_idx][m] = (
            sanitize_finite_f32(fp16_to_f32(extra[off + 2].get())),
            sanitize_finite_f32(fp16_to_f32(extra[off + 3].get())),
        );
    }
}

pub(in crate::graph::slab::hydrate) fn decode_readout_and_overrides<B: GraphBackend>(
    view: &DnamBinView<'_>,
    slab: &mut SonaHotSlab<'_, B>,
) -> Result<(), VmError> {
    copy_base_fir_and_kautz(view, slab);
    let meta_flags = slab.cold().meta_flags;
    let apply_ov = (meta_flags & SONA_META_CONVOLVER_PREFIX_OVERRIDES) != 0;
    let skip_full = (meta_flags & SONA_META_CONVOLVER_PREFIX_SKIP_FULL) != 0;
    let skip_pro = (meta_flags & SONA_META_CONVOLVER_PREFIX_SKIP_PRO) != 0;

    let cold = slab.cold_mut();
    cold.tier_crossbars[0] = decode_lite_crossbar_snapshot(
        &view.arena0.linear_readout_lite,
        &view.arena0.control_bus_lite.rho_head_and_ctrl_tail,
    );
    if let Some(a1) = view.arena1 {
        let ro: &LinearReadoutFullWire = &a1.linear_readout_full;
        cold.tier_crossbars[1] = decode_crossbar_block_snapshot(
            &a1.crossbar_full,
            &ro.w_ro_and_mods_fp16,
            FULL_CORE_LANES,
        );
        if apply_ov && !skip_full {
            let ov = PrefixOverrideFullWire::ref_from_bytes(&ro.prefix_override)
                .map_err(|_| VmError::InvalidArenaHeader)?;
            apply_override_slice::<16, 16, 4, 4>(
                cold,
                1,
                (&ov.fir_l, &ov.fir_r),
                (&ov.c_re_l, &ov.c_im_l, &ov.c_re_r, &ov.c_im_r),
                &ro.w_ro_and_mods_fp16[FULL_OVERRIDE_OFFSET..],
            );
        }
    }
    if let Some(a2) = view.arena2 {
        let ro: &LinearReadoutProWire = &a2.linear_readout_pro;
        cold.tier_crossbars[2] = decode_crossbar_block_snapshot(
            &a2.crossbar_pro,
            &ro.w_ro_and_mods_fp16,
            PRO_CORE_LANES,
        );
        if apply_ov && !skip_pro {
            let ov = PrefixOverrideProWire::ref_from_bytes(&ro.prefix_override)
                .map_err(|_| VmError::InvalidArenaHeader)?;
            apply_override_slice::<32, 16, 8, 4>(
                cold,
                2,
                (&ov.fir_l, &ov.fir_r),
                (&ov.c_re_l, &ov.c_im_l, &ov.c_re_r, &ov.c_im_r),
                &ro.w_ro_and_mods_fp16[PRO_OVERRIDE_OFFSET..],
            );
        }
    }
    if let Some(a3) = view.arena3 {
        let ro: &LinearReadoutUltraWire = &a3.linear_readout_ultra;
        cold.tier_crossbars[3] = decode_crossbar_block_snapshot(
            &a3.crossbar_ultra,
            &ro.w_ro_and_mods_fp16,
            ULTRA_CORE_LANES,
        );
        if apply_ov {
            let ov = PrefixOverrideUltraWire::ref_from_bytes(&ro.prefix_override)
                .map_err(|_| VmError::InvalidArenaHeader)?;
            apply_override_slice::<48, 48, 12, 12>(
                cold,
                3,
                (&ov.fir_l, &ov.fir_r),
                (&ov.c_re_l, &ov.c_im_l, &ov.c_re_r, &ov.c_im_r),
                &ro.w_ro_and_mods_fp16[ULTRA_OVERRIDE_OFFSET..],
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bin::{
        Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire, DnamBinBuildInput,
        encode_dnam_bin_into,
    };
    use crate::math::{ScalarBackend, f32_to_fp16};
    use crate::types::ColdBuf;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::U32;

    #[test]
    fn test_apply_override_slice_interleaved_residues_and_clamps() {
        let mut cold = SonaColdTail::<ScalarBackend>::empty();
        let ov_l = [F32::new(24.0); 4];
        let ov_r = [F32::new(-24.0); 4];
        let ov_c = [F32::new(0.1); 2];
        let mut extra = [U16::new(0); 32];
        extra[0] = U16::new(f32_to_fp16(20.0));
        extra[2] = U16::new(f32_to_fp16(-20.0));
        extra[12] = U16::new(f32_to_fp16(1.25));
        extra[13] = U16::new(f32_to_fp16(-2.5));
        extra[14] = U16::new(f32_to_fp16(3.5));
        extra[15] = U16::new(f32_to_fp16(-4.25));
        apply_override_slice::<4, 2, 2, 2>(
            &mut cold,
            1,
            (&ov_l, &ov_r),
            (&ov_c, &ov_c, &ov_c, &ov_c),
            &extra,
        );
        assert_eq!(cold.tier_fir_l[1][0], 16.0);
        assert_eq!(cold.tier_fir_r[1][0], -16.0);
        assert_eq!(cold.tier_fir_l[1][4], 16.0);
        assert_eq!(cold.tier_fir_r[1][4], -16.0);
        assert_eq!(cold.tier_kautz_c_l[1][3], (1.25, -2.5));
        assert_eq!(cold.tier_kautz_c_r[1][3], (3.5, -4.25));
    }

    #[test]
    fn test_decode_readout_and_overrides_respects_skip_full_and_skip_pro_zero_ulp() {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        a0.crossbar.cell_desc.tier_flags = U16::new(0x000F);
        for i in 0..32 {
            a0.conv_fir_lite.fir_l[i] = F32::new(0.123_456_7 + (i as f32) * 1.0e-5);
            a0.conv_fir_lite.fir_r[i] = F32::new(-0.098_765_4 - (i as f32) * 1.0e-5);
        }
        for b in 0..2 {
            for lane in 0..4 {
                a0.conv_kautz_lite[b].b_gamma[lane] =
                    F32::new(0.214_305_1 + ((b * 4 + lane) as f32) * 1.0e-4);
                a0.conv_kautz_lite[b].c_re_l[lane] = F32::new(0.046_235_3 + (lane as f32) * 1.0e-4);
                a0.conv_kautz_lite[b].c_im_l[lane] =
                    F32::new(-0.140_634_1 - (lane as f32) * 1.0e-4);
                a0.conv_kautz_lite[b].c_re_r[lane] = F32::new(0.031_415_9 + (lane as f32) * 1.0e-4);
                a0.conv_kautz_lite[b].c_im_r[lane] =
                    F32::new(-0.027_182_8 - (lane as f32) * 1.0e-4);
            }
        }

        let mut a1 = Arena1FullDeltaWire::new_zeroed();
        let mut ov1 = PrefixOverrideFullWire::new_zeroed();
        ov1.fir_l[0] = F32::new(1.5);
        ov1.c_re_l[0] = F32::new(2.5);
        a1.linear_readout_full
            .prefix_override
            .copy_from_slice(ov1.as_bytes());
        a1.linear_readout_full.w_ro_and_mods_fp16[FULL_OVERRIDE_OFFSET] =
            U16::new(f32_to_fp16(3.5));

        let mut a2 = Arena2ProDeltaWire::new_zeroed();
        let mut ov2 = PrefixOverrideProWire::new_zeroed();
        ov2.fir_l[0] = F32::new(-1.25);
        ov2.c_re_l[0] = F32::new(-2.25);
        a2.linear_readout_pro
            .prefix_override
            .copy_from_slice(ov2.as_bytes());
        a2.linear_readout_pro.w_ro_and_mods_fp16[PRO_OVERRIDE_OFFSET] = U16::new(f32_to_fp16(4.5));

        let mut a3 = Arena3UltraDeltaWire::new_zeroed();
        let mut ov3 = PrefixOverrideUltraWire::new_zeroed();
        ov3.fir_l[0] = F32::new(5.25);
        ov3.c_re_l[0] = F32::new(6.25);
        a3.linear_readout_ultra
            .prefix_override
            .copy_from_slice(ov3.as_bytes());
        a3.linear_readout_ultra.w_ro_and_mods_fp16[ULTRA_OVERRIDE_OFFSET] =
            U16::new(f32_to_fp16(7.5));

        let mut a0_a = a0;
        let mf_a = a0_a.crossbar.sona_meta_flags.get()
            | SONA_META_CONVOLVER_PREFIX_OVERRIDES
            | SONA_META_CONVOLVER_PREFIX_SKIP_FULL;
        a0_a.crossbar.sona_meta_flags = U32::new(mf_a);
        a0_a.crossbar.cell_desc.cell_flags = U32::new(mf_a);
        let mut buf_a = [0u8; 128 + 30_720];
        let input_a = DnamBinBuildInput {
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
            controls: &[],
            cp1_overflow: &[],
            tsyn: &[],
            cext: None,
            arena0: &a0_a,
            arena1: Some(&a1),
            arena2: Some(&a2),
            arena3: Some(&a3),
        };
        let n_a = encode_dnam_bin_into(&input_a, &mut buf_a).unwrap();
        let view_a = DnamBinView::parse(&buf_a[..n_a]).unwrap();
        let mut cold_a = SonaColdTail::<ScalarBackend>::empty();
        cold_a.meta_flags = mf_a;
        let mut slab_a =
            SonaHotSlab::empty_with_cold(ColdBuf::borrowed(core::slice::from_mut(&mut cold_a)));
        decode_readout_and_overrides(&view_a, &mut slab_a).unwrap();
        let c = slab_a.cold();
        for i in 0..32 {
            assert_eq!(c.tier_fir_l[1][i].to_bits(), c.tier_fir_l[0][i].to_bits());
            assert_eq!(c.tier_fir_r[1][i].to_bits(), c.tier_fir_r[0][i].to_bits());
        }
        for m in 0..8 {
            assert_eq!(
                c.tier_kautz_b_gamma[1][m].to_bits(),
                c.tier_kautz_b_gamma[0][m].to_bits()
            );
            assert_eq!(
                c.tier_kautz_c_l[1][m].0.to_bits(),
                c.tier_kautz_c_l[0][m].0.to_bits()
            );
            assert_eq!(
                c.tier_kautz_c_l[1][m].1.to_bits(),
                c.tier_kautz_c_l[0][m].1.to_bits()
            );
            assert_eq!(
                c.tier_kautz_c_r[1][m].0.to_bits(),
                c.tier_kautz_c_r[0][m].0.to_bits()
            );
            assert_eq!(
                c.tier_kautz_c_r[1][m].1.to_bits(),
                c.tier_kautz_c_r[0][m].1.to_bits()
            );
        }
        assert_eq!(c.tier_fir_l[2][0], -1.25);
        assert_eq!(c.tier_fir_l[2][32], 4.5);
        assert_eq!(c.tier_kautz_c_l[2][0].0, -2.25);
        assert_eq!(c.tier_fir_l[3][0], 5.25);
        assert_eq!(c.tier_fir_l[3][48], 7.5);
        assert_eq!(c.tier_kautz_c_l[3][0].0, 6.25);

        let mut a1_b = a1;
        a1_b.conv_fir_full.fir_l[0] = F32::new(0.012_345_6);
        a1_b.conv_kautz_full.b_gamma[0] = F32::new(0.345_678_9);
        a1_b.conv_kautz_full.c_re_l[0] = F32::new(-0.065_432_1);
        let mut a2_b = a2;
        a2_b.conv_fir_pro.fir_l[0] = F32::new(-0.023_456_7);
        a2_b.conv_kautz_pro[0].b_gamma[0] = F32::new(0.456_789_1);
        a2_b.conv_kautz_pro[0].c_re_l[0] = F32::new(0.076_543_2);

        let mut a0_b = a0;
        let mf_b = mf_a | SONA_META_CONVOLVER_PREFIX_SKIP_PRO;
        a0_b.crossbar.sona_meta_flags = U32::new(mf_b);
        a0_b.crossbar.cell_desc.cell_flags = U32::new(mf_b);
        let input_b = DnamBinBuildInput {
            arena0: &a0_b,
            arena1: Some(&a1_b),
            arena2: Some(&a2_b),
            ..input_a
        };
        let mut buf_b = [0u8; 128 + 30_720];
        let n_b = encode_dnam_bin_into(&input_b, &mut buf_b).unwrap();
        let view_b = DnamBinView::parse(&buf_b[..n_b]).unwrap();
        let mut cold_b = SonaColdTail::<ScalarBackend>::empty();
        cold_b.meta_flags = mf_b;
        let mut slab_b =
            SonaHotSlab::empty_with_cold(ColdBuf::borrowed(core::slice::from_mut(&mut cold_b)));
        decode_readout_and_overrides(&view_b, &mut slab_b).unwrap();
        let cb = slab_b.cold();
        for i in 0..32 {
            assert_eq!(cb.tier_fir_l[1][i].to_bits(), cb.tier_fir_l[0][i].to_bits());
            assert_eq!(cb.tier_fir_l[2][i].to_bits(), cb.tier_fir_l[0][i].to_bits());
        }
        assert_eq!(cb.tier_fir_l[1][32].to_bits(), 0.012_345_6_f32.to_bits());
        assert_eq!(cb.tier_fir_l[2][32].to_bits(), 0.012_345_6_f32.to_bits());
        assert_eq!(cb.tier_fir_l[2][48].to_bits(), (-0.023_456_7_f32).to_bits());
        assert_eq!(
            cb.tier_kautz_b_gamma[1][8].to_bits(),
            0.345_678_9_f32.to_bits()
        );
        assert_eq!(
            cb.tier_kautz_c_l[1][8].0.to_bits(),
            (-0.065_432_1_f32).to_bits()
        );
        assert_eq!(
            cb.tier_kautz_b_gamma[2][12].to_bits(),
            0.456_789_1_f32.to_bits()
        );
        assert_eq!(
            cb.tier_kautz_c_l[2][12].0.to_bits(),
            0.076_543_2_f32.to_bits()
        );
        assert_eq!(cb.tier_fir_l[3][0], 5.25);
        assert_eq!(cb.tier_fir_l[3][48], 7.5);
        assert_eq!(cb.tier_kautz_c_l[3][0].0, 6.25);
    }
}
