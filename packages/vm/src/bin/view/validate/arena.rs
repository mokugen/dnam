//! Arena `0..=3`, `SonaCrossbarBlockWire`, `TransportQuadWire`, and inline `cp1_dir` validation helpers.

use crate::bin::arena_wire::{
    Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire, CoreQuadWire,
    PIPE_MAGIC_MASK, PIPE_REQUIRED_SONA_MASK, SONA_META_CONVOLVER_PREFIX_OVERRIDES,
    SONA_META_CONVOLVER_PREFIX_SKIP_FULL, SONA_META_CONVOLVER_PREFIX_SKIP_PRO,
    SONA_META_RESERVED_MASK, SonaCrossbarBlockWire, TRANSPORT_FLAG_EXT_F32, TransportQuadWire,
};
use crate::bin::header::{
    DNBN_VERSION_MAJOR, DNBN_VERSION_MINOR, DnamBinRuntimeMetaWire, SONA_CELL_MAGIC,
};
use crate::types::{Tier, VmError};

fn validate_quad(quad: &TransportQuadWire) -> Result<bool, VmError> {
    let packed = quad.lfo_lane_src_packed.get();
    let valid_nibbles = (0..4).all(|k| ((packed >> (k * 4)) & 0x0F) <= 4);
    if (quad.flags & !TRANSPORT_FLAG_EXT_F32) != 0
        || quad.reserved != 0
        || !valid_nibbles
        || !quad.reserved_v4_ext.iter().all(|v| v.get() == 0)
    {
        return Err(VmError::InvalidArenaHeader);
    }
    Ok((quad.flags & TRANSPORT_FLAG_EXT_F32) != 0)
}

fn validate_core_quads_v4(quads: &[CoreQuadWire]) -> Result<(), VmError> {
    for quad in quads {
        if (quad.rect_sign_mask.get() & !0x000F) != 0
            || !quad.reserved_rect_pad.iter().all(|v| v.get() == 0)
            || !quad
                .wavefolder_mix_fp16
                .iter()
                .all(|v| (v.get() & 0x8000) == 0)
        {
            return Err(VmError::InvalidArenaHeader);
        }
    }
    Ok(())
}

fn validate_linear_blocks_zero_k_nl(quads: &[CoreQuadWire]) -> Result<(), VmError> {
    for quad in quads {
        if !quad.svf_k_nl_fp16.iter().all(|v| v.get() == 0)
            || !quad.c_kbp_fp16.iter().all(|v| v.get() == 0)
        {
            return Err(VmError::InvalidArenaHeader);
        }
    }
    Ok(())
}

fn validate_crossbar_block_reserved(block: &SonaCrossbarBlockWire) -> Result<(), VmError> {
    if !block.phasor_stereo_phase_fp16[4..8]
        .iter()
        .all(|v| v.get() == 0)
        || !block.crossbar_reserved_fp16.iter().all(|v| v.get() == 0)
    {
        return Err(VmError::InvalidArenaHeader);
    }
    Ok(())
}

fn validate_inline_cp1_dir(
    arena0: &Arena0LiteWire,
    arena3: Option<&Arena3UltraDeltaWire>,
    num_controls: usize,
) -> Result<(), VmError> {
    let dir_count = arena0.control_bus_lite.cp1_dir.cp1_dir_count.get() as usize;
    if dir_count > 8 || arena0.control_bus_lite.cp1_dir.flags.get() != 0 {
        return Err(VmError::InvalidCp1Stream);
    }
    let mut base_bytes = 0usize;
    let mut ultra_bytes = 0usize;
    for &[c_idx, kl, aux] in &arena0.control_bus_lite.cp1_dir.entries[..dir_count] {
        let ctrl_kind = (kl >> 4) & 0x0F;
        let lanes = usize::from(kl & 0x0F);
        if usize::from(c_idx) >= num_controls || ctrl_kind > 2 || !(1..=3).contains(&lanes) {
            return Err(VmError::InvalidCp1Stream);
        }
        if (ctrl_kind == 1 && lanes != 1) || (ctrl_kind == 2 && usize::from(aux) >= num_controls) {
            return Err(VmError::InvalidCp1Stream);
        }
        base_bytes += 4 * (9 * lanes + 4);
        if arena3.is_some() {
            ultra_bytes += 4 * (8 * lanes + 4);
        }
    }
    if base_bytes > arena0.control_bus_lite.gra_lite.len()
        || ultra_bytes > arena3.map_or(2_432, |a3| a3.control_bus_ultra_delta.gra_ultra_delta.len())
    {
        return Err(VmError::InvalidCp1Stream);
    }
    Ok(())
}

/// Cohesive input bundle for validating arena headers, crossbar blocks, quads, and inline `cp1_dir`.
#[derive(Clone, Copy)]
pub(in crate::bin::view) struct ArenaValidationInput<'a> {
    pub arena0: &'a Arena0LiteWire,
    pub arena1: Option<&'a Arena1FullDeltaWire>,
    pub arena2: Option<&'a Arena2ProDeltaWire>,
    pub arena3: Option<&'a Arena3UltraDeltaWire>,
    pub cp1_overflow_empty: bool,
    pub num_controls: usize,
    pub max_present_tier: usize,
    pub retained_tier: Tier,
    pub meta: &'a DnamBinRuntimeMetaWire,
}

pub(in crate::bin::view) fn validate_arena0_and_quads(
    input: ArenaValidationInput<'_>,
) -> Result<(), VmError> {
    let ArenaValidationInput {
        arena0,
        arena1,
        arena2,
        arena3,
        cp1_overflow_empty,
        num_controls,
        max_present_tier,
        retained_tier,
        meta,
    } = input;
    let pipe = arena0.crossbar.pipeline_flags.get();
    if (pipe & PIPE_MAGIC_MASK) != 0x444E_0000
        || (pipe & PIPE_REQUIRED_SONA_MASK) != PIPE_REQUIRED_SONA_MASK
        || (pipe & 0xFF07) != 0
    {
        return Err(VmError::InvalidArenaHeader);
    }
    let meta_flags = arena0.crossbar.sona_meta_flags.get();
    let skip_full = (meta_flags & SONA_META_CONVOLVER_PREFIX_SKIP_FULL) != 0;
    let skip_pro = (meta_flags & SONA_META_CONVOLVER_PREFIX_SKIP_PRO) != 0;
    if (meta_flags & SONA_META_RESERVED_MASK) != 0
        || ((skip_full || skip_pro) && (meta_flags & SONA_META_CONVOLVER_PREFIX_OVERRIDES) == 0)
        || (skip_pro && !skip_full)
    {
        return Err(VmError::InvalidArenaHeader);
    }
    let cell = &arena0.crossbar.cell_desc;
    let expected_tier_flags = (1_u16 << (max_present_tier + 1)) - 1;
    if cell.magic != SONA_CELL_MAGIC
        || cell.version_major.get() != DNBN_VERSION_MAJOR
        || cell.version_minor.get() != DNBN_VERSION_MINOR
        || cell.tier_flags.get() != expected_tier_flags
        || cell.oversample_factor.get() != 2
        || cell.cell_flags.get() != meta_flags
    {
        return Err(VmError::InvalidArenaHeader);
    }
    if cp1_overflow_empty {
        validate_inline_cp1_dir(arena0, arena3, num_controls)?;
    } else if arena0.control_bus_lite.cp1_dir.flags.get() != 0
        || arena0.control_bus_lite.cp1_dir.cp1_dir_count.get() > 8
    {
        return Err(VmError::InvalidCp1Stream);
    }

    if arena0.control_bus_lite.reserved_ctrl_fp16.get() != 0 {
        return Err(VmError::InvalidArenaHeader);
    }
    if !arena0
        .control_bus_lite
        .reserved_gra_scalars
        .iter()
        .all(|&b| b == 0)
    {
        crate::control::bus::load::wire_gra::validate_inline_gra0(
            &arena0.control_bus_lite,
            arena3.map(|a| &a.control_bus_ultra_delta),
        )?;
    }

    if !arena0._pad_front_svf_lite.iter().all(|&b| b == 0) {
        return Err(VmError::InvalidArenaHeader);
    }

    validate_core_quads_v4(&arena0.core_quads)?;
    validate_linear_blocks_zero_k_nl(&arena0.core_quads[1..4])?;
    let mut any_ext_f32 = validate_quad(&arena0.transport_lite)?;
    if let Some(a1) = arena1 {
        if !a1._pad_front_svf_full.iter().all(|&b| b == 0) {
            return Err(VmError::InvalidArenaHeader);
        }
        validate_core_quads_v4(&a1.core_quads)?;
        validate_linear_blocks_zero_k_nl(&a1.core_quads[1..2])?;
        any_ext_f32 |= validate_quad(&a1.transport_full)?;
        validate_crossbar_block_reserved(&a1.crossbar_full)?;
    }
    if let Some(a2) = arena2 {
        validate_core_quads_v4(&a2.core_quads)?;
        validate_linear_blocks_zero_k_nl(&a2.core_quads)?;
        any_ext_f32 |= validate_quad(&a2.transport_pro[0])?;
        validate_crossbar_block_reserved(&a2.crossbar_pro)?;
    }
    if let Some(a3) = arena3 {
        if !a3._pad_front_svf_ultra.iter().all(|&b| b == 0) {
            return Err(VmError::InvalidArenaHeader);
        }
        validate_core_quads_v4(&a3.core_quads)?;
        validate_linear_blocks_zero_k_nl(&a3.core_quads[1..2])?;
        any_ext_f32 |= validate_quad(&a3.transport_ultra[0])?;
        validate_crossbar_block_reserved(&a3.crossbar_ultra)?;
        if !a3.control_bus_ultra_delta.stage_latent_ctrl_ultra_fp16[160..164]
            .iter()
            .all(|v| v.get() == 0)
        {
            return Err(VmError::InvalidArenaHeader);
        }
    }
    if (any_ext_f32 && meta.ext_ring_format == 0)
        || (retained_tier.index() == max_present_tier
            && meta.ext_ring_format != u8::from(any_ext_f32))
    {
        return Err(VmError::InvalidArenaHeader);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bin::{DnamBinBuildInput, DnamBinView, encode_dnam_bin_into};
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{U16, U32};

    #[test]
    fn test_crossbar_and_arena3_reserved_zero_checks() {
        let a0 = DnamBinBuildInput::default_arena0_lite();
        let a1 = Arena1FullDeltaWire::new_zeroed();
        let a2 = Arena2ProDeltaWire::new_zeroed();
        let a3 = Arena3UltraDeltaWire::new_zeroed();
        let mut a0_ultra = a0;
        a0_ultra.crossbar.cell_desc.tier_flags = U16::new(0x000F);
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
            controls: &[],
            cp1_overflow: &[],
            tsyn: &[],
            cext: None,
            arena0: &a0_ultra,
            arena1: Some(&a1),
            arena2: Some(&a2),
            arena3: Some(&a3),
        };
        let mut buf = [0u8; 128 + 30_720];
        let n = encode_dnam_bin_into(&input, &mut buf).unwrap();
        let view = DnamBinView::parse(&buf[..n]).unwrap();

        let mut bad_a1 = a1;
        bad_a1.crossbar_full.crossbar_reserved_fp16[0] = U16::new(1);
        assert_eq!(
            validate_arena0_and_quads(ArenaValidationInput {
                arena0: view.arena0,
                arena1: Some(&bad_a1),
                arena2: None,
                arena3: None,
                cp1_overflow_empty: true,
                num_controls: 0,
                max_present_tier: 3,
                retained_tier: Tier::Full,
                meta: view.runtime_meta,
            })
            .unwrap_err(),
            VmError::InvalidArenaHeader
        );

        let mut bad_a0 = a0;
        bad_a0.control_bus_lite.reserved_ctrl_fp16 = U16::new(1);
        assert_eq!(
            validate_arena0_and_quads(ArenaValidationInput {
                arena0: &bad_a0,
                arena1: None,
                arena2: None,
                arena3: None,
                cp1_overflow_empty: true,
                num_controls: 0,
                max_present_tier: 0,
                retained_tier: Tier::Lite,
                meta: view.runtime_meta,
            })
            .unwrap_err(),
            VmError::InvalidArenaHeader
        );

        // Retired Arena 3 analog projection `[160..164]` fails closed when non-zero in v4.0.
        let mut a3_ou = a3;
        a3_ou.control_bus_ultra_delta.stage_latent_ctrl_ultra_fp16[160] = U16::new(0x3C00);
        assert_eq!(
            validate_arena0_and_quads(ArenaValidationInput {
                arena0: view.arena0,
                arena1: Some(&a1),
                arena2: Some(&a2),
                arena3: Some(&a3_ou),
                cp1_overflow_empty: true,
                num_controls: 0,
                max_present_tier: 3,
                retained_tier: Tier::Ultra,
                meta: view.runtime_meta,
            })
            .unwrap_err(),
            VmError::InvalidArenaHeader
        );

        // `stage_latent_ctrl_ultra_fp16[164..256]` holds Tardos Role B carriers `5,779..5,871`
        // (`ref[sec.watermark.tardos-code]`) and is ignored cleanly during VM tier hydration.
        let mut a3_tardos_role_b = a3;
        a3_tardos_role_b
            .control_bus_ultra_delta
            .stage_latent_ctrl_ultra_fp16[164] = U16::new(1);
        assert!(
            validate_arena0_and_quads(ArenaValidationInput {
                arena0: view.arena0,
                arena1: Some(&a1),
                arena2: Some(&a2),
                arena3: Some(&a3_tardos_role_b),
                cp1_overflow_empty: true,
                num_controls: 0,
                max_present_tier: 3,
                retained_tier: Tier::Ultra,
                meta: view.runtime_meta,
            })
            .is_ok()
        );

        // Retired bits `1 << 6` (TIER_OS_EXPLICIT) & `1 << 9` (CORE_MODS_PRESENT) fail closed.
        for retired_bit in [1_u32 << 6, 1_u32 << 9] {
            let mut a0_retired = *view.arena0;
            let mf = a0_retired.crossbar.sona_meta_flags.get() | retired_bit;
            a0_retired.crossbar.sona_meta_flags = U32::new(mf);
            a0_retired.crossbar.cell_desc.cell_flags = U32::new(mf);
            assert_eq!(
                validate_arena0_and_quads(ArenaValidationInput {
                    arena0: &a0_retired,
                    arena1: Some(&a1),
                    arena2: Some(&a2),
                    arena3: Some(&a3),
                    cp1_overflow_empty: true,
                    num_controls: 0,
                    max_present_tier: 3,
                    retained_tier: Tier::Ultra,
                    meta: view.runtime_meta,
                })
                .unwrap_err(),
                VmError::InvalidArenaHeader
            );
        }

        // CoreQuad rect_sign_mask reserved bits, signed wavefolder_mix, and non-zero c_kbp on Block 1..3 fail closed.
        let mut bad_rect = *view.arena0;
        bad_rect.core_quads[0].rect_sign_mask = U16::new(0x0010);
        assert_eq!(
            validate_arena0_and_quads(ArenaValidationInput {
                arena0: &bad_rect,
                arena1: Some(&a1),
                arena2: Some(&a2),
                arena3: Some(&a3),
                cp1_overflow_empty: true,
                num_controls: 0,
                max_present_tier: 3,
                retained_tier: Tier::Ultra,
                meta: view.runtime_meta,
            })
            .unwrap_err(),
            VmError::InvalidArenaHeader
        );
        let mut bad_wf = *view.arena0;
        bad_wf.core_quads[0].wavefolder_mix_fp16[0] = U16::new(0x8000);
        assert_eq!(
            validate_arena0_and_quads(ArenaValidationInput {
                arena0: &bad_wf,
                arena1: Some(&a1),
                arena2: Some(&a2),
                arena3: Some(&a3),
                cp1_overflow_empty: true,
                num_controls: 0,
                max_present_tier: 3,
                retained_tier: Tier::Ultra,
                meta: view.runtime_meta,
            })
            .unwrap_err(),
            VmError::InvalidArenaHeader
        );
        let mut bad_ckbp = *view.arena0;
        bad_ckbp.core_quads[2].c_kbp_fp16[0] = U16::new(0x3C00);
        assert_eq!(
            validate_arena0_and_quads(ArenaValidationInput {
                arena0: &bad_ckbp,
                arena1: Some(&a1),
                arena2: Some(&a2),
                arena3: Some(&a3),
                cp1_overflow_empty: true,
                num_controls: 0,
                max_present_tier: 3,
                retained_tier: Tier::Ultra,
                meta: view.runtime_meta,
            })
            .unwrap_err(),
            VmError::InvalidArenaHeader
        );
    }

    #[test]
    fn test_retired_transport_flag_bit0_and_linear_block_k_nl_fail_closed() {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        a0.core_quads[0].svf_k_nl_fp16 = [U16::new(dnam_kernels::f32_to_fp16(4.0)); 4];
        let mut a1 = Arena1FullDeltaWire::new_zeroed();
        a1.core_quads[0].svf_k_nl_fp16 = [U16::new(dnam_kernels::f32_to_fp16(8.0)); 4];
        let a2 = Arena2ProDeltaWire::new_zeroed();
        let a3 = Arena3UltraDeltaWire::new_zeroed();
        let mut a0_ultra = a0;
        a0_ultra.crossbar.cell_desc.tier_flags = U16::new(0x000F);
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
            controls: &[],
            cp1_overflow: &[],
            tsyn: &[],
            cext: None,
            arena0: &a0_ultra,
            arena1: Some(&a1),
            arena2: Some(&a2),
            arena3: Some(&a3),
        };
        let mut buf = [0_u8; 32_768];
        let len = encode_dnam_bin_into(&input, &mut buf).unwrap();
        let view = DnamBinView::parse(&buf[..len]).unwrap();

        let mut bad_a0 = *view.arena0;
        bad_a0.transport_lite.flags = 0x01;
        assert_eq!(
            validate_arena0_and_quads(ArenaValidationInput {
                arena0: &bad_a0,
                arena1: Some(&a1),
                arena2: Some(&a2),
                arena3: Some(&a3),
                cp1_overflow_empty: true,
                num_controls: 0,
                max_present_tier: 3,
                retained_tier: Tier::Ultra,
                meta: view.runtime_meta,
            })
            .unwrap_err(),
            VmError::InvalidArenaHeader
        );

        let mut bad_lin0 = *view.arena0;
        bad_lin0.core_quads[1].svf_k_nl_fp16[0] = U16::new(0x8000);
        assert_eq!(
            validate_arena0_and_quads(ArenaValidationInput {
                arena0: &bad_lin0,
                arena1: Some(&a1),
                arena2: Some(&a2),
                arena3: Some(&a3),
                cp1_overflow_empty: true,
                num_controls: 0,
                max_present_tier: 3,
                retained_tier: Tier::Ultra,
                meta: view.runtime_meta,
            })
            .unwrap_err(),
            VmError::InvalidArenaHeader
        );

        for q in 1..4 {
            let mut bad_q = *view.arena0;
            bad_q.core_quads[q].svf_k_nl_fp16[q] = U16::new(if q == 1 { 0x8000 } else { 0x3C00 });
            assert_eq!(
                validate_arena0_and_quads(ArenaValidationInput {
                    arena0: &bad_q,
                    arena1: Some(&a1),
                    arena2: Some(&a2),
                    arena3: Some(&a3),
                    cp1_overflow_empty: true,
                    num_controls: 0,
                    max_present_tier: 3,
                    retained_tier: Tier::Ultra,
                    meta: view.runtime_meta,
                })
                .unwrap_err(),
                VmError::InvalidArenaHeader
            );
        }

        for slot in 1..=3 {
            for val in [0x3C00_u16, 0x8000_u16] {
                let (mut b1, mut b2, mut b3) = (a1, a2, a3);
                match slot {
                    1 => b1.core_quads[1].svf_k_nl_fp16[2] = U16::new(val),
                    2 => b2.core_quads[1].svf_k_nl_fp16[3] = U16::new(val),
                    _ => b3.core_quads[1].svf_k_nl_fp16[1] = U16::new(val),
                }
                assert_eq!(
                    validate_arena0_and_quads(ArenaValidationInput {
                        arena0: view.arena0,
                        arena1: Some(&b1),
                        arena2: Some(&b2),
                        arena3: Some(&b3),
                        cp1_overflow_empty: true,
                        num_controls: 0,
                        max_present_tier: 3,
                        retained_tier: Tier::Ultra,
                        meta: view.runtime_meta,
                    })
                    .unwrap_err(),
                    VmError::InvalidArenaHeader
                );
            }
            for bad_flag in [0x01_u8, 0x04_u8] {
                let (mut b1, mut b2, mut b3) = (a1, a2, a3);
                match slot {
                    1 => b1.transport_full.flags = bad_flag,
                    2 => b2.transport_pro[0].flags = bad_flag,
                    _ => b3.transport_ultra[0].flags = bad_flag,
                }
                assert_eq!(
                    validate_arena0_and_quads(ArenaValidationInput {
                        arena0: view.arena0,
                        arena1: Some(&b1),
                        arena2: Some(&b2),
                        arena3: Some(&b3),
                        cp1_overflow_empty: true,
                        num_controls: 0,
                        max_present_tier: 3,
                        retained_tier: Tier::Ultra,
                        meta: view.runtime_meta,
                    })
                    .unwrap_err(),
                    VmError::InvalidArenaHeader
                );
            }
        }

        // Non-zero 16 B FrontSvfPreBank alignment pads fail closed with InvalidArenaHeader.
        let mut pad_a0 = *view.arena0;
        pad_a0._pad_front_svf_lite[15] = 1;
        assert_eq!(
            validate_arena0_and_quads(ArenaValidationInput {
                arena0: &pad_a0,
                arena1: Some(&a1),
                arena2: Some(&a2),
                arena3: Some(&a3),
                cp1_overflow_empty: true,
                num_controls: 0,
                max_present_tier: 3,
                retained_tier: Tier::Ultra,
                meta: view.runtime_meta,
            })
            .unwrap_err(),
            VmError::InvalidArenaHeader
        );
        let mut pad_a1 = a1;
        pad_a1._pad_front_svf_full[0] = 0x80;
        assert_eq!(
            validate_arena0_and_quads(ArenaValidationInput {
                arena0: view.arena0,
                arena1: Some(&pad_a1),
                arena2: Some(&a2),
                arena3: Some(&a3),
                cp1_overflow_empty: true,
                num_controls: 0,
                max_present_tier: 3,
                retained_tier: Tier::Ultra,
                meta: view.runtime_meta,
            })
            .unwrap_err(),
            VmError::InvalidArenaHeader
        );
        let mut pad_a3 = a3;
        pad_a3._pad_front_svf_ultra[7] = 3;
        assert_eq!(
            validate_arena0_and_quads(ArenaValidationInput {
                arena0: view.arena0,
                arena1: Some(&a1),
                arena2: Some(&a2),
                arena3: Some(&pad_a3),
                cp1_overflow_empty: true,
                num_controls: 0,
                max_present_tier: 3,
                retained_tier: Tier::Ultra,
                meta: view.runtime_meta,
            })
            .unwrap_err(),
            VmError::InvalidArenaHeader
        );
    }

    #[test]
    fn test_prefix_override_skip_bits_validation() {
        let a0 = DnamBinBuildInput::default_arena0_lite();
        let a1 = Arena1FullDeltaWire::new_zeroed();
        let a2 = Arena2ProDeltaWire::new_zeroed();
        let a3 = Arena3UltraDeltaWire::new_zeroed();
        let mut a0_ultra = a0;
        a0_ultra.crossbar.cell_desc.tier_flags = U16::new(0x000F);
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
            controls: &[],
            cp1_overflow: &[],
            tsyn: &[],
            cext: None,
            arena0: &a0_ultra,
            arena1: Some(&a1),
            arena2: Some(&a2),
            arena3: Some(&a3),
        };
        let mut buf = [0u8; 128 + 30_720];
        let n = encode_dnam_bin_into(&input, &mut buf).unwrap();
        let view = DnamBinView::parse(&buf[..n]).unwrap();
        let base_mf = view.arena0.crossbar.sona_meta_flags.get()
            & !(SONA_META_CONVOLVER_PREFIX_OVERRIDES
                | SONA_META_CONVOLVER_PREFIX_SKIP_FULL
                | SONA_META_CONVOLVER_PREFIX_SKIP_PRO);

        let validate_with_flags = |mf: u32| {
            let mut mod_a0 = *view.arena0;
            mod_a0.crossbar.sona_meta_flags = U32::new(mf);
            mod_a0.crossbar.cell_desc.cell_flags = U32::new(mf);
            validate_arena0_and_quads(ArenaValidationInput {
                arena0: &mod_a0,
                arena1: Some(&a1),
                arena2: Some(&a2),
                arena3: Some(&a3),
                cp1_overflow_empty: true,
                num_controls: 0,
                max_present_tier: 3,
                retained_tier: Tier::Ultra,
                meta: view.runtime_meta,
            })
        };

        assert!(
            validate_with_flags(
                base_mf
                    | SONA_META_CONVOLVER_PREFIX_OVERRIDES
                    | SONA_META_CONVOLVER_PREFIX_SKIP_FULL
            )
            .is_ok()
        );
        assert!(
            validate_with_flags(
                base_mf
                    | SONA_META_CONVOLVER_PREFIX_OVERRIDES
                    | SONA_META_CONVOLVER_PREFIX_SKIP_FULL
                    | SONA_META_CONVOLVER_PREFIX_SKIP_PRO
            )
            .is_ok()
        );
        assert_eq!(
            validate_with_flags(base_mf | SONA_META_CONVOLVER_PREFIX_SKIP_FULL).unwrap_err(),
            VmError::InvalidArenaHeader
        );
        assert_eq!(
            validate_with_flags(base_mf | SONA_META_CONVOLVER_PREFIX_SKIP_PRO).unwrap_err(),
            VmError::InvalidArenaHeader
        );
        assert_eq!(
            validate_with_flags(
                base_mf
                    | SONA_META_CONVOLVER_PREFIX_OVERRIDES
                    | SONA_META_CONVOLVER_PREFIX_SKIP_PRO
            )
            .unwrap_err(),
            VmError::InvalidArenaHeader
        );
        assert_eq!(
            validate_with_flags(base_mf | (1 << 12)).unwrap_err(),
            VmError::InvalidArenaHeader
        );
    }
}
