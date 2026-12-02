#![forbid(unsafe_code)]
//! `CP1` / `GRA` / stage-latent contraction helpers for `[CLAMP-DYNAMIC]` and `[STAB-ZERO-DC]`
//! auditing (`dnam_capture::audit::dynamic_and_panama::contract`).

use dnam_engine::schema::DnamError;
use dnam_kernels::fp16_to_f32;
use dnam_train::solver::model::stage_latent::{
    STAGE_LATENT_GLOBAL_MODS_START, STAGE_LATENT_LITE_LRU_START, STAGE_LATENT_ULTRA_ACTIVE_END,
};
use dnam_vm::bin::{
    Arena0LiteWire, Arena3UltraDeltaWire, DnamBinBuildInput, DnamBinView, encode_dnam_bin,
};
use dnam_vm::control::bus::load::wire_gra::{
    GRA_INLINE_MAGIC, decode_gra_weights, encode_inline_gra0_lite, encode_overflow_gra_stream_into,
    encoded_profile_block_len, extract_overflow_gra_slice, inline_cp1_byte_spans,
};
use dnam_vm::control::gra::eval::GraWeights;
use dnam_vm::control::{GRA_OUT_DELTA_DIM, GraBaseWeights, GraUltraWeights};
use dnam_vm::math::f32_to_fp16;
use zerocopy::byteorder::little_endian::{F32, U16};

use super::{ViolationSlots, map_err};

const STAGE_LATENT_LITE_MODS_END: usize = STAGE_LATENT_LITE_LRU_START + 16;

const _: () = assert!(STAGE_LATENT_LITE_MODS_END == 80);
const _: () = assert!(STAGE_LATENT_ULTRA_ACTIVE_END == 160);

pub(super) fn scale_fp16_slice(slice: &mut [U16], scale: f32) -> bool {
    let mut changed = false;
    for w in slice {
        let v = fp16_to_f32(w.get());
        if v != 0.0 || !v.is_finite() {
            let next = if v.is_finite() { v * scale } else { 0.0 };
            *w = U16::new(f32_to_fp16(next));
            changed = true;
        }
    }
    changed
}

pub(super) fn zero_reserved_u16_slice(slice: &mut [U16]) -> bool {
    let mut changed = false;
    for w in slice {
        if w.get() != 0 {
            *w = U16::new(0);
            changed = true;
        }
    }
    changed
}

fn contract_stage_latent_tables(
    a0: &mut Arena0LiteWire,
    a3: Option<&mut Arena3UltraDeltaWire>,
    scale: f32,
) -> bool {
    let mut changed = scale_fp16_slice(
        &mut a0.linear_readout_lite.stage_latent_mods_fp16
            [STAGE_LATENT_GLOBAL_MODS_START..STAGE_LATENT_LITE_MODS_END],
        scale,
    );
    if let Some(a3w) = a3 {
        changed |= scale_fp16_slice(
            &mut a3w.control_bus_ultra_delta.stage_latent_ctrl_ultra_fp16
                [..STAGE_LATENT_ULTRA_ACTIVE_END],
            scale,
        );
        changed |= zero_reserved_u16_slice(
            &mut a3w.control_bus_ultra_delta.stage_latent_ctrl_ultra_fp16
                [STAGE_LATENT_ULTRA_ACTIVE_END..],
        );
    }
    changed
}

fn scale_gra_row_dyn_gate<
    const D_CAP: usize,
    const H_CAP: usize,
    const M_CAP: usize,
    const R_CAP: usize,
>(
    gra: &mut GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>,
    row: usize,
    scale: f32,
) -> bool {
    if !gra.active || row >= GRA_OUT_DELTA_DIM {
        return false;
    }
    let mut changed = false;
    for j in 0..8 {
        let v = gra.dyn_gate.dyn_to_out[row][j];
        if v != 0.0 || !v.is_finite() {
            gra.dyn_gate.dyn_to_out[row][j] = if v.is_finite() { v * scale } else { 0.0 };
            changed = true;
        }
    }
    for j in 0..4 {
        let v = gra.dyn_gate.dyn_to_out_lfo_ext[row][j];
        if v != 0.0 || !v.is_finite() {
            gra.dyn_gate.dyn_to_out_lfo_ext[row][j] = if v.is_finite() { v * scale } else { 0.0 };
            changed = true;
        }
    }
    changed
}

fn scale_gra_row_static<
    const D_CAP: usize,
    const H_CAP: usize,
    const M_CAP: usize,
    const R_CAP: usize,
>(
    gra: &mut GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>,
    row: usize,
    scale: f32,
) -> bool {
    if !gra.active || row >= GRA_OUT_DELTA_DIM {
        return false;
    }
    let mut changed = false;
    for proto in 1..M_CAP {
        let v = gra.v_proto[proto][row];
        if v != 0.0 || !v.is_finite() {
            gra.v_proto[proto][row] = if v.is_finite() { v * scale } else { 0.0 };
            changed = true;
        }
    }
    if gra.has_rat_direct {
        for proto in 0..M_CAP {
            let v = gra.w_rat_direct[row][proto];
            if v != 0.0 || !v.is_finite() {
                gra.w_rat_direct[row][proto] = if v.is_finite() { v * scale } else { 0.0 };
                changed = true;
            }
        }
    }
    changed
}

fn scale_gra_row<const D_CAP: usize, const H_CAP: usize, const M_CAP: usize, const R_CAP: usize>(
    gra: &mut GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>,
    row: usize,
    scale: f32,
) -> bool {
    let mut changed = scale_gra_row_static(gra, row, scale);
    changed |= scale_gra_row_dyn_gate(gra, row, scale);
    changed
}

fn reencode_gra_into_wire(
    view_overflow: &[u8],
    a0: &mut Arena0LiteWire,
    base: &GraBaseWeights,
    ultra: &GraUltraWeights,
    has_ultra: bool,
) -> Result<Vec<u8>, DnamError> {
    let cp1_prefix_len = extract_overflow_gra_slice(view_overflow)
        .map_or(view_overflow.len(), |gra| view_overflow.len() - gra.len());
    let mut overflow = view_overflow[..cp1_prefix_len].to_vec();
    if extract_overflow_gra_slice(view_overflow).is_none()
        && !(has_ultra && ultra.active)
        && base.active
        && encode_inline_gra0_lite(base, GRA_OUT_DELTA_DIM, false, &mut a0.control_bus_lite).is_ok()
    {
        return Ok(overflow);
    }
    a0.control_bus_lite.reserved_gra_scalars.fill(0);
    let (cp1_base_bytes, _) = inline_cp1_byte_spans(&a0.control_bus_lite).map_err(map_err)?;
    let gra_start = ((cp1_base_bytes + 1) & !1).min(a0.control_bus_lite.gra_lite.len());
    a0.control_bus_lite.gra_lite[gra_start..].fill(0);
    let base_opt = base.active.then_some(base);
    let ultra_opt = (has_ultra && ultra.active).then_some(ultra);
    if base_opt.is_none() && ultra_opt.is_none() {
        return Ok(overflow);
    }
    let cap = 16
        + base_opt.map_or(0, |b| encoded_profile_block_len(b, GRA_OUT_DELTA_DIM, true))
        + ultra_opt.map_or(0, |u| encoded_profile_block_len(u, GRA_OUT_DELTA_DIM, true));
    let mut buf = vec![0_u8; cap];
    let n = encode_overflow_gra_stream_into(base_opt, ultra_opt, &mut buf).map_err(map_err)?;
    overflow.extend_from_slice(&buf[..n]);
    Ok(overflow)
}

fn scale_f32_slice(slice: &mut [F32], scale: f32) -> bool {
    let mut changed = false;
    for w in slice {
        let v = w.get();
        if v != 0.0 || !v.is_finite() {
            let next = if v.is_finite() { v * scale } else { 0.0 };
            *w = F32::new(next);
            changed = true;
        }
    }
    changed
}

fn reencode_view_with_control_edits(
    view: &DnamBinView<'_>,
    a0: &Arena0LiteWire,
    a3: Option<&Arena3UltraDeltaWire>,
    cp1_overflow: &[u8],
) -> Result<Vec<u8>, DnamError> {
    encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: view.header.reference_sample_rate_hz.get(),
        header_flags: view.header.flags.get(),
        ext_ring_pow2_frames: view.runtime_meta.ext_ring_pow2_frames,
        ext_ring_lines: view.runtime_meta.ext_ring_lines,
        ext_ring_format: view.runtime_meta.ext_ring_format,
        declared_max_delay_48k: view.runtime_meta.declared_max_delay_48k.get(),
        dc_blocker_pole_5hz: view.runtime_meta.dc_blocker_pole_5hz.get(),
        tail_time_ms: view.runtime_meta.tail_time_ms.get(),
        ro_pole_48k: view.runtime_meta.ro_pole_48k.get(),
        switch_xfade_samples: view.runtime_meta.switch_xfade_samples.get(),
        content_hash_prefix: view.runtime_meta.content_hash_prefix,
        controls: view.control_descriptors,
        cp1_overflow,
        tsyn: view.tsyn_entries,
        cext: None,
        arena0: a0,
        arena1: view.arena1,
        arena2: view.arena2,
        arena3: a3,
    })
    .map_err(map_err)
}

pub(super) fn contract_dynamic_violation_slots(
    dnam_bin: &mut Vec<u8>,
    slots: &ViolationSlots,
    static_breach_mask: u32,
    delta_32: &[f64; 32],
    scale: f32,
) -> Result<bool, DnamError> {
    let view = DnamBinView::parse(dnam_bin).map_err(map_err)?;
    let mut a0 = *view.arena0;
    let mut a3 = view.arena3.copied();
    let has_gra = extract_overflow_gra_slice(view.cp1_overflow).is_some()
        || a0.control_bus_lite.reserved_gra_scalars[..4] == GRA_INLINE_MAGIC;
    let mut gra_base = GraBaseWeights::zeros(dnam_vm::GraTierProfile::Lite);
    let mut gra_ultra = GraUltraWeights::zeros(dnam_vm::GraTierProfile::Ultra);
    let mut has_ultra_gra = false;
    if has_gra {
        decode_gra_weights(
            &a0.control_bus_lite,
            a3.as_ref().map(|w| &w.control_bus_ultra_delta),
            view.cp1_overflow,
            &mut gra_base,
            &mut gra_ultra,
            &mut has_ultra_gra,
        )
        .map_err(map_err)?;
    }
    let mut gra_changed = false;
    let mut changed = false;

    if has_gra && slots.contract_slot31_and_all_gra {
        for row in [31_usize, 32] {
            gra_changed |= scale_gra_row(&mut gra_base, row, scale);
            if has_ultra_gra {
                gra_changed |= scale_gra_row(&mut gra_ultra, row, scale);
            }
        }
    }

    let gra_active = has_gra && (gra_base.active || (has_ultra_gra && gra_ultra.active));
    for slot in 0..31_usize {
        if (slots.slot_mask & (1_u32 << slot)) == 0 {
            continue;
        }
        let dyn_only = delta_32[slot] > 0.0 && (static_breach_mask & (1_u32 << slot)) == 0;
        let mut gra_slot_changed = false;
        if gra_active {
            gra_slot_changed |= scale_gra_row_dyn_gate(&mut gra_base, slot, scale);
            if has_ultra_gra {
                gra_slot_changed |= scale_gra_row_dyn_gate(&mut gra_ultra, slot, scale);
            }
            if !dyn_only || !gra_slot_changed {
                gra_slot_changed |= scale_gra_row_static(&mut gra_base, slot, scale);
                if has_ultra_gra {
                    gra_slot_changed |= scale_gra_row_static(&mut gra_ultra, slot, scale);
                }
            }
            gra_changed |= gra_slot_changed;
        }
        let mut w_ctrl_changed = false;
        if slot < 16 && !gra_base.active {
            w_ctrl_changed |= scale_f32_slice(&mut a0.control_bus_lite.w_ctrl[slot][8..16], scale);
            if !dyn_only || (!w_ctrl_changed && !gra_slot_changed) {
                w_ctrl_changed |=
                    scale_f32_slice(&mut a0.control_bus_lite.w_ctrl[slot][0..8], scale);
                if let Some(ref mut a3w) = a3 {
                    w_ctrl_changed |=
                        scale_f32_slice(&mut a3w.control_bus_ultra_delta.w_ctrl_ultra[slot], scale);
                }
            }
        }
        changed |= w_ctrl_changed || gra_slot_changed;
    }

    if gra_active && slots.gra_ext_mask != 0 {
        for row in 32..GRA_OUT_DELTA_DIM {
            if (slots.gra_ext_mask & (1_u64 << (row - 32))) == 0 {
                continue;
            }
            let dyn_only = scale_gra_row_dyn_gate(&mut gra_base, row, scale)
                | (has_ultra_gra && scale_gra_row_dyn_gate(&mut gra_ultra, row, scale));
            gra_changed |= dyn_only;
            if !dyn_only {
                gra_changed |= scale_gra_row_static(&mut gra_base, row, scale);
                if has_ultra_gra {
                    gra_changed |= scale_gra_row_static(&mut gra_ultra, row, scale);
                }
            }
        }
    }

    if (slots.scale_global_stage_latent && !changed && !gra_changed) || slots.scale_all_stage_latent
    {
        changed |= contract_stage_latent_tables(&mut a0, a3.as_mut(), scale);
    }

    if changed || gra_changed {
        let next_overflow = if gra_changed {
            reencode_gra_into_wire(
                view.cp1_overflow,
                &mut a0,
                &gra_base,
                &gra_ultra,
                has_ultra_gra,
            )?
        } else {
            view.cp1_overflow.to_vec()
        };
        *dnam_bin = reencode_view_with_control_edits(&view, &a0, a3.as_ref(), &next_overflow)?;
    }
    Ok(changed || gra_changed)
}

pub(super) fn contract_all_control_excursions(
    dnam_bin: &mut Vec<u8>,
    scale: f32,
) -> Result<bool, DnamError> {
    let view = DnamBinView::parse(dnam_bin).map_err(map_err)?;
    let mut a0 = *view.arena0;
    let mut a3 = view.arena3.copied();
    let has_gra = extract_overflow_gra_slice(view.cp1_overflow).is_some()
        || a0.control_bus_lite.reserved_gra_scalars[..4] == GRA_INLINE_MAGIC;
    let mut gra_base = GraBaseWeights::zeros(dnam_vm::GraTierProfile::Lite);
    let mut gra_ultra = GraUltraWeights::zeros(dnam_vm::GraTierProfile::Ultra);
    let mut has_ultra_gra = false;
    if has_gra {
        decode_gra_weights(
            &a0.control_bus_lite,
            a3.as_ref().map(|w| &w.control_bus_ultra_delta),
            view.cp1_overflow,
            &mut gra_base,
            &mut gra_ultra,
            &mut has_ultra_gra,
        )
        .map_err(map_err)?;
    }
    let mut changed = false;
    let mut gra_changed = false;

    for row in &mut a0.control_bus_lite.w_ctrl {
        changed |= scale_f32_slice(row, scale);
    }
    if let Some(ref mut a3w) = a3 {
        for row in &mut a3w.control_bus_ultra_delta.w_ctrl_ultra {
            changed |= scale_f32_slice(row, scale);
        }
    }
    changed |= contract_stage_latent_tables(&mut a0, a3.as_mut(), scale);
    if has_gra {
        for row in 0..GRA_OUT_DELTA_DIM {
            gra_changed |= scale_gra_row(&mut gra_base, row, scale);
            if has_ultra_gra {
                gra_changed |= scale_gra_row(&mut gra_ultra, row, scale);
            }
        }
    }

    if changed || gra_changed {
        let next_overflow = if gra_changed {
            reencode_gra_into_wire(
                view.cp1_overflow,
                &mut a0,
                &gra_base,
                &gra_ultra,
                has_ultra_gra,
            )?
        } else {
            view.cp1_overflow.to_vec()
        };
        *dnam_bin = reencode_view_with_control_edits(&view, &a0, a3.as_ref(), &next_overflow)?;
    }
    Ok(changed || gra_changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proj::vault::initialize_backbone_dnam_bin_if_needed;
    use dnam_vm::GraTierProfile;
    use dnam_vm::bin::{Arena1FullDeltaWire, Arena2ProDeltaWire, ControlClampDescriptorWire};
    use dnam_vm::control::ControlClampDescriptor;

    fn encode_test_dnam_bin(
        v0: &DnamBinView<'_>,
        controls: &[ControlClampDescriptorWire],
        cp1_overflow: &[u8],
        arena0: &Arena0LiteWire,
        arena1: Option<&Arena1FullDeltaWire>,
        arena2: Option<&Arena2ProDeltaWire>,
        arena3: Option<&Arena3UltraDeltaWire>,
    ) -> Vec<u8> {
        encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: v0.header.reference_sample_rate_hz.get(),
            header_flags: v0.header.flags.get(),
            ext_ring_pow2_frames: v0.runtime_meta.ext_ring_pow2_frames,
            ext_ring_lines: v0.runtime_meta.ext_ring_lines,
            ext_ring_format: v0.runtime_meta.ext_ring_format,
            declared_max_delay_48k: v0.runtime_meta.declared_max_delay_48k.get(),
            dc_blocker_pole_5hz: v0.runtime_meta.dc_blocker_pole_5hz.get(),
            tail_time_ms: v0.runtime_meta.tail_time_ms.get(),
            ro_pole_48k: v0.runtime_meta.ro_pole_48k.get(),
            switch_xfade_samples: v0.runtime_meta.switch_xfade_samples.get(),
            content_hash_prefix: v0.runtime_meta.content_hash_prefix,
            controls,
            cp1_overflow,
            tsyn: &[],
            cext: None,
            arena0,
            arena1,
            arena2,
            arena3,
        })
        .unwrap()
    }

    fn assert_corners_stable_for_lite_and_ultra(audited: &DnamBinView<'_>) {
        use super::super::corners::build_extreme_valid_corners;
        use dnam_train::{
            check_corner_dynamic_stability, compute_dynamic_excursion_bounds_32,
            eval_static_control_bus_targets,
        };
        use dnam_vm::Tier;
        use dnam_vm::control::ControlBus;
        use dnam_vm::math::DefaultMathBackend;

        let n_ctrl = usize::from(audited.header.num_controls.get());
        let corners = build_extreme_valid_corners(audited.control_descriptors, n_ctrl);
        let delta_32 = compute_dynamic_excursion_bounds_32(audited);
        for tier in [Tier::Lite, Tier::Ultra] {
            let mut bus =
                ControlBus::<DefaultMathBackend>::from_dnam_bin_owned(audited, tier, 48_000.0)
                    .unwrap();
            for corner in &corners {
                let (static_t, static_z) =
                    eval_static_control_bus_targets(&mut bus, corner).unwrap();
                let rep = check_corner_dynamic_stability(
                    audited, tier, &static_t, &static_z, &delta_32, true,
                );
                assert!(
                    rep.passed && rep.violations.is_empty(),
                    "tier={tier:?} retained violations: {:?}",
                    rep.violations
                );
            }
        }
    }

    #[test]
    fn test_gra_overflow_contract_slot31_and_excursion_edges() {
        let base_bin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let v0 = DnamBinView::parse(&base_bin).unwrap();
        let mut a0 = *v0.arena0;
        let mut a3 = *v0.arena3.unwrap();
        a0.control_bus_lite.w_ctrl[4][0] = F32::new(1.5);
        a3.control_bus_ultra_delta.w_ctrl_ultra[4][0] = F32::new(0.75);
        let mut nan_f32 = [F32::new(f32::NAN)];
        assert!(scale_f32_slice(&mut nan_f32, 0.5));
        assert_eq!(nan_f32[0].get(), 0.0);

        let mut gra_base = GraBaseWeights::zeros(GraTierProfile::Lite);
        gra_base.active = true;
        gra_base.has_rat_direct = true;
        gra_base.xi_dim = 1;
        gra_base.w_in[0][0] = 1.0;
        gra_base.v_proto[1][31] = 2.0;
        gra_base.w_rat_direct[31][0] = 1.5;
        gra_base.dyn_gate.dyn_to_out[31][0] = 0.25;

        let mut gra_nan = gra_base;
        gra_nan.dyn_gate.dyn_to_out[31][0] = f32::NAN;
        assert!(scale_gra_row(&mut gra_nan, 31, 0.5));
        assert_eq!(gra_nan.dyn_gate.dyn_to_out[31][0], 0.0);

        let mut gra_ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
        gra_ultra.active = true;
        gra_ultra.has_rat_direct = true;
        gra_ultra.xi_dim = 1;
        gra_ultra.w_in[0][0] = 1.0;
        gra_ultra.v_proto[1][31] = 3.0;
        gra_ultra.w_rat_direct[31][0] = -1.0;
        gra_ultra.dyn_gate.dyn_to_out[31][1] = 0.5;

        assert!(!scale_gra_row(
            &mut GraBaseWeights::zeros(GraTierProfile::Lite),
            0,
            0.5
        ));
        assert!(!scale_gra_row(&mut gra_base, GRA_OUT_DELTA_DIM, 0.5));
        assert!(
            reencode_gra_into_wire(
                &[],
                &mut a0,
                &GraBaseWeights::zeros(GraTierProfile::Lite),
                &GraUltraWeights::zeros(GraTierProfile::Ultra),
                false,
            )
            .unwrap()
            .is_empty()
        );

        let overflow = reencode_gra_into_wire(&[], &mut a0, &gra_base, &gra_ultra, true).unwrap();
        assert!(extract_overflow_gra_slice(&overflow).is_some());

        let mut d = ControlClampDescriptor::empty();
        d.ctrl_kind = 0;
        d.lobatto_degree = 3;
        d.safe_min_base = 0.0;
        d.safe_max_base = 1.0;
        let ctrls = [d.to_wire()];
        let mut dbin =
            encode_test_dnam_bin(&v0, &ctrls, &overflow, &a0, v0.arena1, v0.arena2, Some(&a3));

        let slots = ViolationSlots {
            slot_mask: 1_u32 << 4,
            gra_ext_mask: 0,
            scale_global_stage_latent: false,
            contract_slot31_and_all_gra: true,
            scale_all_stage_latent: false,
        };
        assert!(contract_dynamic_violation_slots(&mut dbin, &slots, 0, &[0.0; 32], 0.5).unwrap());
        assert!(contract_all_control_excursions(&mut dbin, 0.5).unwrap());
        assert!(contract_all_control_excursions(&mut dbin, 0.0).unwrap());
        assert!(!contract_all_control_excursions(&mut dbin, 0.5).unwrap());
    }

    #[test]
    fn test_gra_base_and_ultra_shared_slot30_both_contract_for_lite_and_ultra() {
        use super::super::audit_dynamic_corners_and_zero_dc;
        use crate::proj::schema::DnamProjManifest;

        let base_bin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let v0 = DnamBinView::parse(&base_bin).unwrap();
        let mut a0 = *v0.arena0;
        let a3 = *v0.arena3.unwrap();

        let mut gra_base = GraBaseWeights::zeros(GraTierProfile::Lite);
        gra_base.active = true;
        gra_base.xi_dim = 1;
        gra_base.w_in[0][0] = 2.0;
        gra_base.w_g[0][0] = 2.0;
        gra_base.w_v[0][0] = 2.0;
        gra_base.w_o[0][0] = 2.0;
        gra_base.w_num[1][0] = 4.0;
        gra_base.v_proto[1][30] = 2.5;

        let mut gra_ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
        gra_ultra.active = true;
        gra_ultra.xi_dim = 1;
        gra_ultra.w_in[0][0] = 2.0;
        gra_ultra.w_g[0][0] = 2.0;
        gra_ultra.w_v[0][0] = 2.0;
        gra_ultra.w_o[0][0] = 2.0;
        gra_ultra.w_num[1][0] = 4.0;
        gra_ultra.v_proto[1][30] = 2.5;

        let overflow = reencode_gra_into_wire(&[], &mut a0, &gra_base, &gra_ultra, true).unwrap();
        assert!(extract_overflow_gra_slice(&overflow).is_some());

        let mut d = ControlClampDescriptor::empty();
        d.ctrl_kind = 0;
        d.lobatto_degree = 3;
        d.safe_min_base = 0.0;
        d.safe_max_base = 1.0;
        let ctrls = [d.to_wire()];
        let mut dbin =
            encode_test_dnam_bin(&v0, &ctrls, &overflow, &a0, v0.arena1, v0.arena2, Some(&a3));

        let mut manifest = DnamProjManifest::default_reference();
        audit_dynamic_corners_and_zero_dc(&mut manifest, &mut dbin, true).unwrap();

        let audited = DnamBinView::parse(&dbin).unwrap();
        let mut dec_base = GraBaseWeights::zeros(GraTierProfile::Lite);
        let mut dec_ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
        let mut has_ultra = false;
        decode_gra_weights(
            &audited.arena0.control_bus_lite,
            audited.arena3.map(|w| &w.control_bus_ultra_delta),
            audited.cp1_overflow,
            &mut dec_base,
            &mut dec_ultra,
            &mut has_ultra,
        )
        .unwrap();
        assert!(has_ultra);
        assert!(dec_base.v_proto[1][30].abs() > 0.0 && dec_base.v_proto[1][30].abs() <= 1.0);
        assert!(dec_ultra.v_proto[1][30].abs() > 0.0 && dec_ultra.v_proto[1][30].abs() <= 1.0);

        assert_corners_stable_for_lite_and_ultra(&audited);
    }

    #[test]
    fn test_gra_slot13_dyn_only_contracts_with_residual_w_ctrl_for_lite_and_ultra() {
        use super::super::audit_dynamic_corners_and_zero_dc;
        use crate::proj::schema::DnamProjManifest;

        let base_bin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let v0 = DnamBinView::parse(&base_bin).unwrap();
        let mut a0 = *v0.arena0;
        let mut a1 = *v0.arena1.unwrap();
        let mut a2 = *v0.arena2.unwrap();
        let mut a3 = *v0.arena3.unwrap();
        // Residual `w_ctrl[13][8]` ignored by active `GRA` (Path 1 `clear_dynamic_w_ctrl == false`).
        a0.control_bus_lite.w_ctrl[13][8] = F32::new(0.25);
        // Set positive base `g_loop = 0.5` across all active transport quads so `dyn_to_out`
        // contracts to a non-zero safe envelope.
        a0.transport_lite.g_loop = F32::new(0.5);
        a1.transport_full.g_loop = F32::new(0.5);
        a2.transport_pro[0].g_loop = F32::new(0.5);
        a3.transport_ultra[0].g_loop = F32::new(0.5);

        let mut gra_base = GraBaseWeights::zeros(GraTierProfile::Lite);
        gra_base.active = true;
        gra_base.xi_dim = 1;
        gra_base.w_in[0][0] = 2.0;
        gra_base.w_g[0][0] = 2.0;
        gra_base.w_v[0][0] = 2.0;
        gra_base.w_o[0][0] = 2.0;
        gra_base.w_num[1][0] = 4.0;
        gra_base.v_proto[1][13] = 0.25;
        gra_base.dyn_gate.w_lfo_base[0] = 1.0;
        gra_base.dyn_gate.dyn_to_out[13][0] = 2.0;

        let mut gra_ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
        gra_ultra.active = true;
        gra_ultra.xi_dim = 1;
        gra_ultra.w_in[0][0] = 2.0;
        gra_ultra.w_g[0][0] = 2.0;
        gra_ultra.w_v[0][0] = 2.0;
        gra_ultra.w_o[0][0] = 2.0;
        gra_ultra.w_num[1][0] = 4.0;
        gra_ultra.v_proto[1][13] = 0.25;
        gra_ultra.dyn_gate.w_lfo_base[0] = 1.0;
        gra_ultra.dyn_gate.dyn_to_out[13][0] = 2.0;

        let overflow = reencode_gra_into_wire(&[], &mut a0, &gra_base, &gra_ultra, true).unwrap();
        assert!(extract_overflow_gra_slice(&overflow).is_some());

        let mut d = ControlClampDescriptor::empty();
        d.ctrl_kind = 0;
        d.lobatto_degree = 3;
        d.safe_min_base = 0.0;
        d.safe_max_base = 1.0;
        let ctrls = [d.to_wire()];
        let mut dbin =
            encode_test_dnam_bin(&v0, &ctrls, &overflow, &a0, Some(&a1), Some(&a2), Some(&a3));

        let mut manifest = DnamProjManifest::default_reference();
        audit_dynamic_corners_and_zero_dc(&mut manifest, &mut dbin, true).unwrap();

        let audited = DnamBinView::parse(&dbin).unwrap();
        let mut dec_base = GraBaseWeights::zeros(GraTierProfile::Lite);
        let mut dec_ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
        let mut has_ultra = false;
        decode_gra_weights(
            &audited.arena0.control_bus_lite,
            audited.arena3.map(|w| &w.control_bus_ultra_delta),
            audited.cp1_overflow,
            &mut dec_base,
            &mut dec_ultra,
            &mut has_ultra,
        )
        .unwrap();
        assert!(has_ultra);
        assert!(
            dec_base.dyn_gate.dyn_to_out[13][0] > 0.0 && dec_base.dyn_gate.dyn_to_out[13][0] < 2.0
        );
        assert!(
            dec_ultra.dyn_gate.dyn_to_out[13][0] > 0.0
                && dec_ultra.dyn_gate.dyn_to_out[13][0] < 2.0
        );
        // Dynamic-only contraction must not disturb valid static prototype targets.
        assert_eq!(dec_base.v_proto[1][13].to_bits(), 0.25_f32.to_bits());
        assert_eq!(dec_ultra.v_proto[1][13].to_bits(), 0.25_f32.to_bits());

        assert_corners_stable_for_lite_and_ultra(&audited);

        // Also verify rail-saturated base `g_loop = TANK_MAX_G_LIN_F32` case (`0` dynamic headroom
        // requires full `dyn_to_out -> 0.0` contraction under bipolar `[-g_lim, +g_lim]`).
        let rail_g = dnam_kernels::TANK_MAX_G_LIN_F32;
        a0.transport_lite.g_loop = F32::new(rail_g);
        a1.transport_full.g_loop = F32::new(rail_g);
        a2.transport_pro[0].g_loop = F32::new(rail_g);
        a3.transport_ultra[0].g_loop = F32::new(rail_g);
        gra_base.v_proto[1][13] = 0.0;
        gra_ultra.v_proto[1][13] = 0.0;
        let overflow_zero =
            reencode_gra_into_wire(&[], &mut a0, &gra_base, &gra_ultra, true).unwrap();
        let mut dbin_zero = encode_test_dnam_bin(
            &v0,
            &ctrls,
            &overflow_zero,
            &a0,
            Some(&a1),
            Some(&a2),
            Some(&a3),
        );
        let mut manifest_zero = DnamProjManifest::default_reference();
        audit_dynamic_corners_and_zero_dc(&mut manifest_zero, &mut dbin_zero, true).unwrap();
        let audited_zero = DnamBinView::parse(&dbin_zero).unwrap();
        let mut dec_base_z = GraBaseWeights::zeros(GraTierProfile::Lite);
        let mut dec_ultra_z = GraUltraWeights::zeros(GraTierProfile::Ultra);
        let mut has_ultra_z = false;
        decode_gra_weights(
            &audited_zero.arena0.control_bus_lite,
            audited_zero.arena3.map(|w| &w.control_bus_ultra_delta),
            audited_zero.cp1_overflow,
            &mut dec_base_z,
            &mut dec_ultra_z,
            &mut has_ultra_z,
        )
        .unwrap();
        assert_eq!(dec_base_z.dyn_gate.dyn_to_out[13][0], 0.0);
        assert_eq!(dec_ultra_z.dyn_gate.dyn_to_out[13][0], 0.0);
    }

    #[test]
    fn test_reencode_gra_overflow_preserves_inline_cp1_contributors_for_dual_and_hybrid_gra() {
        use super::super::audit_dynamic_corners_and_zero_dc;
        use crate::proj::schema::DnamProjManifest;
        use dnam_train::{eval_static_control_bus_targets, pack_cp1_slots_into_wire};
        use dnam_vm::Tier;
        use dnam_vm::control::ControlBus;
        use dnam_vm::control::cp1::Cp1ContributorSlot;
        use dnam_vm::math::DefaultMathBackend;

        let base_bin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let v0 = DnamBinView::parse(&base_bin).unwrap();
        let mut d = ControlClampDescriptor::empty();
        d.ctrl_kind = 0;
        d.lobatto_degree = 3;
        d.safe_min_base = 0.0;
        d.safe_max_base = 1.0;
        let ctrls = [d.to_wire()];

        let mut cp1_slot = Cp1ContributorSlot::zero();
        cp1_slot.control_idx = 0;
        cp1_slot.ctrl_kind = 0;
        cp1_slot.lanes = 1;
        cp1_slot.aux = 0xFF;
        cp1_slot.has_ultra = true;
        cp1_slot.main_base[0][0] = 1.0;
        cp1_slot.main_base[0][4] = 1.0;

        let build_container = |dual_active: bool| -> (Vec<u8>, Vec<u8>) {
            let mut a0 = *v0.arena0;
            let mut a1 = *v0.arena1.unwrap();
            let mut a2 = *v0.arena2.unwrap();
            let mut a3 = *v0.arena3.unwrap();
            let cp1_ov = pack_cp1_slots_into_wire(
                &[cp1_slot],
                1,
                true,
                &mut a0.control_bus_lite,
                &mut a3.control_bus_ultra_delta,
            )
            .unwrap();
            assert!(cp1_ov.is_empty());
            let (cp1_base_bytes, _) = inline_cp1_byte_spans(&a0.control_bus_lite).unwrap();
            assert_eq!(cp1_base_bytes, 52);
            let cp1_snapshot = a0.control_bus_lite.gra_lite[..cp1_base_bytes].to_vec();

            let mut gra_base = GraBaseWeights::zeros(GraTierProfile::Lite);
            let mut gra_ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
            gra_ultra.active = true;
            gra_ultra.xi_dim = 1;
            gra_ultra.w_in[0][0] = 2.0;
            gra_ultra.w_g[0][0] = 2.0;
            gra_ultra.w_v[0][0] = 2.0;
            gra_ultra.w_o[0][0] = 2.0;
            gra_ultra.w_num[1][0] = 4.0;
            if dual_active {
                a0.transport_lite.g_loop = F32::new(0.5);
                a1.transport_full.g_loop = F32::new(0.5);
                a2.transport_pro[0].g_loop = F32::new(0.5);
                a3.transport_ultra[0].g_loop = F32::new(0.5);
                gra_base.active = true;
                gra_base.xi_dim = 1;
                gra_base.w_in[0][0] = 2.0;
                gra_base.w_g[0][0] = 2.0;
                gra_base.w_v[0][0] = 2.0;
                gra_base.w_o[0][0] = 2.0;
                gra_base.w_num[1][0] = 4.0;
                gra_base.dyn_gate.w_lfo_base[0] = 1.0;
                gra_base.dyn_gate.dyn_to_out[13][0] = 2.0;
                gra_ultra.dyn_gate.w_lfo_base[0] = 1.0;
                gra_ultra.dyn_gate.dyn_to_out[13][0] = 2.0;
            } else {
                a0.control_bus_lite.w_ctrl[13][0] = F32::new(2.5);
                gra_ultra.v_proto[1][13] = 2.5;
            }
            let overflow =
                reencode_gra_into_wire(&[], &mut a0, &gra_base, &gra_ultra, true).unwrap();
            assert!(extract_overflow_gra_slice(&overflow).is_some());
            assert_eq!(
                &a0.control_bus_lite.gra_lite[..cp1_base_bytes],
                &cp1_snapshot[..]
            );
            let bin =
                encode_test_dnam_bin(&v0, &ctrls, &overflow, &a0, Some(&a1), Some(&a2), Some(&a3));
            (bin, cp1_snapshot)
        };

        for dual_active in [true, false] {
            let (mut dbin, cp1_snapshot) = build_container(dual_active);
            let before_view = DnamBinView::parse(&dbin).unwrap();
            let mut before_z_stages = [[0.0_f32; 8]; 2];
            for (idx, tier) in [Tier::Lite, Tier::Ultra].iter().copied().enumerate() {
                let mut bus = ControlBus::<DefaultMathBackend>::from_dnam_bin_owned(
                    &before_view,
                    tier,
                    48_000.0,
                )
                .unwrap();
                let (_, z_stage) = eval_static_control_bus_targets(&mut bus, &[(0, 1.0)]).unwrap();
                assert_eq!(bus.z_head, [1.0, 0.0, 0.0, 0.0]);
                before_z_stages[idx] = z_stage;
            }

            let mut manifest = DnamProjManifest::default_reference();
            audit_dynamic_corners_and_zero_dc(&mut manifest, &mut dbin, true).unwrap();

            let audited = DnamBinView::parse(&dbin).unwrap();
            assert_eq!(
                audited.arena0.control_bus_lite.cp1_dir.cp1_dir_count.get(),
                1
            );
            assert_eq!(
                &audited.arena0.control_bus_lite.gra_lite[..cp1_snapshot.len()],
                &cp1_snapshot[..]
            );
            for (idx, tier) in [Tier::Lite, Tier::Ultra].iter().copied().enumerate() {
                let mut bus =
                    ControlBus::<DefaultMathBackend>::from_dnam_bin_owned(&audited, tier, 48_000.0)
                        .unwrap();
                let (_, z_stage) = eval_static_control_bus_targets(&mut bus, &[(0, 1.0)]).unwrap();
                assert_eq!(bus.z_head, [1.0, 0.0, 0.0, 0.0]);
                assert_eq!(z_stage, before_z_stages[idx]);
            }
            assert_corners_stable_for_lite_and_ultra(&audited);
        }
    }
}
