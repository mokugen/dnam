#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Phase-3 `[CLAMP-DYNAMIC]` extreme-corner auditing, 256-frame `[STAB-ZERO-DC]` verification,
//! and deterministic `< 10 ms` `PANAMA` corner prescriptions (`dnam_capture::audit::dynamic_and_panama`).

mod contract;
mod corners;
mod gra_bibo;
mod panama;

use contract::{contract_all_control_excursions, contract_dynamic_violation_slots};
pub use corners::build_extreme_valid_corners;
pub use panama::append_panama_prescriptions;

use dnam_engine::schema::DnamError;
use dnam_train::{
    DynamicCornerViolation, check_corner_dynamic_stability_67,
    compute_dynamic_excursion_bounds_67_for_tier, eval_static_control_bus_targets_67,
    verify_extreme_corners_zero_dc_256,
};
use dnam_vm::Tier;
use dnam_vm::bin::DnamBinView;
use dnam_vm::control::{ControlBus, GRA_OUT_DELTA_DIM};
use dnam_vm::math::DefaultMathBackend;

use crate::proj::schema::DnamProjManifest;

const DYNAMIC_CONTRACT_MAX_ITERS: usize = 12;
const ZERO_DC_CONTRACT_MAX_ITERS: usize = 8;

#[inline]
fn map_err(err: impl core::fmt::Display) -> DnamError {
    DnamError::SchemaValidationError(format!("{err}"))
}

#[inline]
fn checked_tiers(retained: Tier) -> Vec<Tier> {
    if retained == Tier::Ultra {
        vec![Tier::Lite, Tier::Ultra]
    } else {
        vec![Tier::Lite]
    }
}

#[inline]
fn push_unique_tag(tags: &mut Vec<String>, tag: &str) {
    if !tags.iter().any(|existing| existing == tag) {
        tags.push(tag.to_string());
    }
}

#[derive(Default)]
struct ViolationSlots {
    slot_mask: u32,
    gra_ext_mask: u64,
    scale_global_stage_latent: bool,
    contract_slot31_and_all_gra: bool,
    scale_all_stage_latent: bool,
}

fn collect_violation_slots(violations: &[DynamicCornerViolation]) -> ViolationSlots {
    let mut out = ViolationSlots::default();
    for v in violations {
        match *v {
            DynamicCornerViolation::RawStageTargetBound { slot, .. } => {
                if slot < 31 {
                    out.slot_mask |= 1_u32 << slot;
                } else {
                    out.contract_slot31_and_all_gra = true;
                }
            }
            DynamicCornerViolation::GraExtendedRowBound { row, .. } => {
                if (32..GRA_OUT_DELTA_DIM).contains(&row) {
                    out.gra_ext_mask |= 1_u64 << (row - 32);
                }
            }
            DynamicCornerViolation::KautzPoleRadius { .. } => {
                out.slot_mask |= 1_u32 << 11;
                out.scale_global_stage_latent = true;
            }
            DynamicCornerViolation::TransportDampPole { quad_index, .. } => {
                out.slot_mask |= 1_u32 << 21;
                if quad_index < 4 {
                    out.gra_ext_mask |= 1_u64 << (51 + quad_index * 4 + 2 - 32);
                }
            }
            DynamicCornerViolation::TransportDelayFloor { quad_index, .. } => {
                out.slot_mask |= (1_u32 << 12) | (1_u32 << 17) | (1_u32 << 20);
                if quad_index < 4 {
                    out.gra_ext_mask |= 1_u64 << (51 + quad_index * 4 - 32);
                }
            }
            DynamicCornerViolation::TransportLoopGain { quad_index, .. } => {
                out.slot_mask |= 1_u32 << 13;
                if quad_index < 4 {
                    out.gra_ext_mask |= 1_u64 << (51 + quad_index * 4 + 1 - 32);
                }
            }
            DynamicCornerViolation::TransportAllpassGain { .. } => {
                out.slot_mask |= 1_u32 << 25;
            }
            DynamicCornerViolation::OpNPreZohHoldDepth { .. } => {
                out.slot_mask |= 1_u32 << 27;
            }
            DynamicCornerViolation::PhasorRateOctave { .. } => {
                out.slot_mask |= 1_u32 << 29;
            }
            DynamicCornerViolation::SensoryVcaGainDelta { .. } => {
                out.slot_mask |= 1_u32 << 30;
            }
            DynamicCornerViolation::StageLatentTableBound { .. } => {
                out.scale_all_stage_latent = true;
            }
            _ => {}
        }
    }
    out
}

/// Runs closed-form `[CLAMP-DYNAMIC]` extreme-corner excursion verification and conservative
/// `0-ULP StarCenter` contraction, followed by 256-frame extreme-corner `[STAB-ZERO-DC]` runtime
/// certification across `Lite` and (when present) `Ultra` (`ref[train.audit.phase3.clamp-dynamic]`,
/// `ref[train.audit.phase3.numeric-envelope]`).
pub fn audit_dynamic_corners_and_zero_dc(
    manifest: &mut DnamProjManifest,
    dnam_bin: &mut Vec<u8>,
    full_backbone: bool,
) -> Result<(), DnamError> {
    let _ = full_backbone;
    for iter in 0..=DYNAMIC_CONTRACT_MAX_ITERS {
        let view = DnamBinView::parse(dnam_bin).map_err(map_err)?;
        let n_ctrl = usize::from(view.header.num_controls.get());
        let corners = build_extreme_valid_corners(view.control_descriptors, n_ctrl);
        let mut delta_32_max = [0.0_f64; 32];

        let mut all_violations = Vec::new();
        let mut extra_bad_slots = Vec::new();
        let mut static_breach_mask = 0_u32;
        for tier in checked_tiers(view.retained_tier) {
            let delta_67 = compute_dynamic_excursion_bounds_67_for_tier(&view, tier);
            for (dst, &src) in delta_32_max.iter_mut().zip(delta_67[..32].iter()) {
                if !dst.is_finite() || !src.is_finite() {
                    *dst = f64::INFINITY;
                } else {
                    *dst = (*dst).max(src);
                }
            }
            if let Some(gra_res) = gra_bibo::audit_gra_tier_hull_if_active(&view, tier, 5.0, true)?
            {
                let static_slots = collect_violation_slots(&gra_res.static_violations);
                static_breach_mask |= static_slots.slot_mask;
                all_violations.extend(gra_res.all_violations);
                extra_bad_slots.extend(gra_res.extra_violating_slots);
                continue;
            }
            let mut bus =
                ControlBus::<DefaultMathBackend>::from_dnam_bin_owned(&view, tier, 48_000.0)
                    .map_err(map_err)?;
            for corner in &corners {
                let (static_t, static_z) =
                    eval_static_control_bus_targets_67(&mut bus, corner).map_err(map_err)?;
                let rep = check_corner_dynamic_stability_67(
                    &view, tier, &static_t, &static_z, &delta_67, true,
                );
                if !rep.passed {
                    let static_rep = check_corner_dynamic_stability_67(
                        &view,
                        tier,
                        &static_t,
                        &static_z,
                        &[0.0; GRA_OUT_DELTA_DIM],
                        true,
                    );
                    let static_slots = collect_violation_slots(&static_rep.violations);
                    static_breach_mask |= static_slots.slot_mask;
                    all_violations.extend(rep.violations);
                }
            }
        }

        if all_violations.is_empty() && extra_bad_slots.is_empty() {
            break;
        }
        if iter < DYNAMIC_CONTRACT_MAX_ITERS {
            let mut slots = collect_violation_slots(&all_violations);
            for slot in extra_bad_slots {
                match slot {
                    0..=31 => slots.slot_mask |= 1_u32 << slot,
                    32 => {
                        slots.gra_ext_mask |= 1;
                        slots.contract_slot31_and_all_gra = true;
                    }
                    33..=44 => {
                        slots.gra_ext_mask |= 1_u64 << (slot - 32);
                        slots.scale_global_stage_latent = true;
                        slots.scale_all_stage_latent = true;
                    }
                    45..=66 => {
                        slots.gra_ext_mask |= 1_u64 << (slot - 32);
                    }
                    _ => {}
                }
            }
            let scale = if iter + 1 < DYNAMIC_CONTRACT_MAX_ITERS {
                0.5
            } else {
                0.0
            };
            let contracted = contract_dynamic_violation_slots(
                dnam_bin,
                &slots,
                static_breach_mask,
                &delta_32_max,
                scale,
            )?;
            if contracted {
                let ar = manifest.audit_report.get_or_insert_with(Default::default);
                push_unique_tag(&mut ar.phase3_clamps, "CLAMP-DYNAMIC");
                continue;
            }
        }
        return Err(DnamError::SchemaValidationError(format!(
            "[CLAMP-DYNAMIC] extreme-corner stability verification failed after contraction ({} violation(s): {:?})",
            all_violations.len(),
            all_violations.first()
        )));
    }

    for attempt in 0..=ZERO_DC_CONTRACT_MAX_ITERS {
        let view = DnamBinView::parse(dnam_bin).map_err(map_err)?;
        let n_ctrl = usize::from(view.header.num_controls.get());
        let corners = build_extreme_valid_corners(view.control_descriptors, n_ctrl);

        let mut all_passed = true;
        let mut worst_abs = 0.0_f32;
        for tier in checked_tiers(view.retained_tier) {
            let rep = verify_extreme_corners_zero_dc_256(&view, tier, &corners).map_err(map_err)?;
            worst_abs = worst_abs.max(rep.max_abs_dc);
            if !rep.passed {
                all_passed = false;
                break;
            }
        }
        if all_passed {
            return Ok(());
        }
        if attempt < ZERO_DC_CONTRACT_MAX_ITERS {
            let scale = if attempt + 1 < ZERO_DC_CONTRACT_MAX_ITERS {
                0.5
            } else {
                0.0
            };
            let contracted = contract_all_control_excursions(dnam_bin, scale)?;
            if contracted {
                let ar = manifest.audit_report.get_or_insert_with(Default::default);
                push_unique_tag(&mut ar.phase1_clamps, "CLAMP-STABILITY");
                continue;
            }
        }
        return Err(DnamError::SchemaValidationError(format!(
            "[STAB-ZERO-DC] extreme-corner 256-frame zero-DC verification failed (peak={worst_abs:.6e} > 1e-5)"
        )));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::contract::{scale_fp16_slice, zero_reserved_u16_slice};
    use super::*;
    use crate::proj::vault::initialize_backbone_dnam_bin_if_needed;
    use dnam_kernels::fp16_to_f32;
    use dnam_train::compute_dynamic_excursion_bounds_67;
    use dnam_vm::bin::{Arena0LiteWire, Arena3UltraDeltaWire, DnamBinBuildInput, encode_dnam_bin};
    use dnam_vm::control::bus::load::wire_gra::{
        decode_gra_weights, encode_inline_gra0_lite, encode_overflow_gra_stream_into,
    };
    use dnam_vm::control::{
        ControlClampDescriptor, GRA_OUT_DELTA_DIM, GraBaseWeights, GraUltraWeights,
    };
    use dnam_vm::math::f32_to_fp16;
    use dnam_vm::{GraTierProfile, SonaVm};
    use zerocopy::byteorder::little_endian::{F32, U16};

    fn encode_single_knob_test_bin(
        v0: &DnamBinView<'_>,
        a0: &mut Arena0LiteWire,
        a3: &Arena3UltraDeltaWire,
        gra_base: Option<&GraBaseWeights>,
    ) -> Vec<u8> {
        let mut d = ControlClampDescriptor::empty();
        d.ctrl_kind = 0;
        d.lobatto_degree = 3;
        d.safe_min_base = 0.0;
        d.safe_max_base = 1.0;
        let ctrls = [d.to_wire()];
        if let Some(gra) = gra_base {
            encode_inline_gra0_lite(gra, GRA_OUT_DELTA_DIM, false, &mut a0.control_bus_lite)
                .unwrap();
        }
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
            controls: &ctrls,
            cp1_overflow: &[],
            tsyn: &[],
            cext: None,
            arena0: a0,
            arena1: v0.arena1,
            arena2: v0.arena2,
            arena3: Some(a3),
        })
        .unwrap()
    }

    fn mk_test_gra_base() -> GraBaseWeights {
        let mut gra = GraBaseWeights::zeros(GraTierProfile::Lite);
        gra.active = true;
        gra.xi_dim = 1;
        gra.w_in[0][0] = 2.0;
        gra.w_g[0][0] = 2.0;
        gra.w_v[0][0] = 2.0;
        gra.w_o[0][0] = 2.0;
        gra.w_num[1][0] = 4.0;
        gra
    }

    fn render_star_impulse(bin: &[u8]) -> Vec<[f32; 2]> {
        let mut vm =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(bin, Tier::Ultra, 48_000.0).unwrap();
        vm.reset();
        (0..64)
            .map(|i| {
                let x = if i == 0 { 0.5 } else { 0.0 };
                let (l, r) = vm.step_frame(x, x).unwrap();
                [l, r]
            })
            .collect()
    }

    #[test]
    fn test_audit_dynamic_corners_contracts_excess_excursion_with_zero_ulp_star_and_zero_dc() {
        let base_bin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let v0 = DnamBinView::parse(&base_bin).unwrap();
        let mut a0 = *v0.arena0;
        let a3 = *v0.arena3.unwrap();
        a0.conv_kautz_lite[0].r_low = [F32::new(0.8); 4];
        a0.conv_kautz_lite[0].b_gamma = [F32::new(1.0); 4];
        a0.control_bus_lite.w_ctrl[13][8] = F32::new(1.6);
        let mut gra = mk_test_gra_base();
        gra.v_proto[1][30] = 2.5;
        let mut dbin = encode_single_knob_test_bin(&v0, &mut a0, &a3, Some(&gra));

        let star_before = render_star_impulse(&dbin);
        let mut manifest = DnamProjManifest::default_reference();
        audit_dynamic_corners_and_zero_dc(&mut manifest, &mut dbin, true).unwrap();
        let star_after = render_star_impulse(&dbin);

        for (b, a) in star_before.iter().zip(star_after.iter()) {
            assert_eq!(b[0].to_bits(), a[0].to_bits());
            assert_eq!(b[1].to_bits(), a[1].to_bits());
        }
        let ar = manifest.audit_report.as_ref().unwrap();
        assert!(ar.phase3_clamps.iter().any(|t| t == "CLAMP-DYNAMIC"));
    }

    #[test]
    fn test_audit_dynamic_corners_contracts_slot27_zoh_and_ultra_stage_latent_tables() {
        let base_bin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let v0 = DnamBinView::parse(&base_bin).unwrap();
        let mut a0 = *v0.arena0;
        let mut a3 = *v0.arena3.unwrap();
        a0.crossbar.op_n_pre_base.zoh_hold_depth = F32::new(0.6);
        a3.control_bus_ultra_delta.stage_latent_ctrl_ultra_fp16[159] = U16::new(f32_to_fp16(6.0));
        // Slot 27 (`op_n_pre_zoh_hold_delta`) violates `OpNPreZohHoldDepth`;
        // benign slot 28 (`op_n_pre_beta_q_delta`) must remain untouched.
        let mut gra = mk_test_gra_base();
        gra.v_proto[1][27] = 1.6;
        gra.v_proto[1][28] = 0.25;
        let mut dbin = encode_single_knob_test_bin(&v0, &mut a0, &a3, Some(&gra));

        let star_before = render_star_impulse(&dbin);
        let mut manifest = DnamProjManifest::default_reference();
        audit_dynamic_corners_and_zero_dc(&mut manifest, &mut dbin, true).unwrap();
        let star_after = render_star_impulse(&dbin);

        for (b, a) in star_before.iter().zip(star_after.iter()) {
            assert_eq!(b[0].to_bits(), a[0].to_bits());
            assert_eq!(b[1].to_bits(), a[1].to_bits());
        }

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
        assert!(dec_base.v_proto[1][27] < 1.6);
        assert_eq!(dec_base.v_proto[1][28].to_bits(), 0.25_f32.to_bits());
        let audited_a3 = audited.arena3.unwrap();
        assert!(
            fp16_to_f32(
                audited_a3
                    .control_bus_ultra_delta
                    .stage_latent_ctrl_ultra_fp16[159]
                    .get()
            )
            .abs()
                <= 2.0
        );
        assert_eq!(
            audited_a3
                .control_bus_ultra_delta
                .stage_latent_ctrl_ultra_fp16[160]
                .get(),
            0
        );

        let n_ctrl = usize::from(audited.header.num_controls.get());
        let corners = build_extreme_valid_corners(audited.control_descriptors, n_ctrl);
        let delta_67 = compute_dynamic_excursion_bounds_67(&audited);
        for tier in [Tier::Lite, Tier::Ultra] {
            let mut bus =
                ControlBus::<DefaultMathBackend>::from_dnam_bin_owned(&audited, tier, 48_000.0)
                    .unwrap();
            for corner in &corners {
                let (static_t, static_z) =
                    eval_static_control_bus_targets_67(&mut bus, corner).unwrap();
                let rep = check_corner_dynamic_stability_67(
                    &audited, tier, &static_t, &static_z, &delta_67, true,
                );
                assert!(rep.passed && rep.violations.is_empty());
            }
        }

        let ar = manifest.audit_report.as_ref().unwrap();
        assert!(ar.phase3_clamps.iter().any(|t| t == "CLAMP-DYNAMIC"));
    }

    #[test]
    fn test_violation_slots_fp16_sanitize_and_contract_all_paths() {
        assert_eq!(checked_tiers(Tier::Lite), vec![Tier::Lite]);
        assert_eq!(checked_tiers(Tier::Ultra), vec![Tier::Lite, Tier::Ultra]);

        let mut fp16_words = [U16::new(0x7FFF), U16::new(f32_to_fp16(2.0)), U16::new(0)];
        assert!(scale_fp16_slice(&mut fp16_words, 0.5));
        assert_eq!(fp16_words[0].get(), 0);
        assert!(zero_reserved_u16_slice(&mut [U16::new(42), U16::new(0)]));
        assert!(!zero_reserved_u16_slice(&mut [U16::new(0)]));

        let all = [
            DynamicCornerViolation::RawStageTargetBound {
                slot: 31,
                value: 0.0,
                lo: 0.0,
                hi: 0.0,
            },
            DynamicCornerViolation::RawStageTargetBound {
                slot: 5,
                value: 2.0,
                lo: 0.0,
                hi: 1.0,
            },
            DynamicCornerViolation::KautzPoleRadius {
                mode_index: 0,
                r_eff: 1.0,
                max_allowed: 0.9995,
            },
            DynamicCornerViolation::TransportDampPole {
                quad_index: 0,
                damp_eff: 1.0,
                max_allowed: 0.99995,
            },
            DynamicCornerViolation::TransportDelayFloor {
                quad_index: 0,
                lane: 0,
                tau_min: 1.0,
                tau_floor: 5.0,
            },
            DynamicCornerViolation::TransportLoopGain {
                quad_index: 0,
                g_lo: 0.0,
                g_hi: 1.1,
                max_allowed: 0.999,
            },
            DynamicCornerViolation::TransportAllpassGain {
                quad_index: 0,
                lane: 0,
                abs_max: 0.9,
                max_allowed: 0.75,
            },
            DynamicCornerViolation::OpNPreZohHoldDepth {
                zoh_lo: 0.0,
                zoh_hi: 1.2,
                max_allowed: 0.9999,
            },
            DynamicCornerViolation::PhasorRateOctave {
                abs_max: 5.0,
                max_allowed: 4.0,
            },
            DynamicCornerViolation::SensoryVcaGainDelta {
                abs_max: 2.0,
                max_allowed: 1.0,
            },
            DynamicCornerViolation::StageLatentTableBound {
                table: "stage_latent_mods_fp16",
                index: 0,
                value: 8.0,
            },
            DynamicCornerViolation::TransportSigmaKnee {
                quad_index: 0,
                bits: 0x3C00,
                max_bits: 0x3BE0,
            },
        ];
        let slots = collect_violation_slots(&all);
        assert!(
            slots.contract_slot31_and_all_gra
                && slots.scale_global_stage_latent
                && slots.scale_all_stage_latent
        );

        let base_bin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let v0 = DnamBinView::parse(&base_bin).unwrap();
        let mut a0 = *v0.arena0;
        a0.control_bus_lite.w_ctrl[0][12] = F32::new(1.5);
        let a3 = *v0.arena3.unwrap();
        let mut gra = mk_test_gra_base();
        gra.v_proto[1][31] = 1.5;
        let mut dbin = encode_single_knob_test_bin(&v0, &mut a0, &a3, Some(&gra));
        assert!(contract_dynamic_violation_slots(&mut dbin, &slots, 0, &[0.0; 32], 0.5).unwrap());
        assert!(contract_all_control_excursions(&mut dbin, 0.5).unwrap());
        let after_c = DnamBinView::parse(&dbin).unwrap();
        let mut dec_base = GraBaseWeights::zeros(GraTierProfile::Lite);
        let mut dec_ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
        let mut has_ultra = false;
        decode_gra_weights(
            &after_c.arena0.control_bus_lite,
            after_c.arena3.map(|w| &w.control_bus_ultra_delta),
            after_c.cp1_overflow,
            &mut dec_base,
            &mut dec_ultra,
            &mut has_ultra,
        )
        .unwrap();
        assert!(dec_base.v_proto[1][31].abs() < 1.5);
        assert!(after_c.arena0.control_bus_lite.w_ctrl[0][12].get().abs() < 1.5);

        let mut manifest = DnamProjManifest::default_reference();
        audit_dynamic_corners_and_zero_dc(&mut manifest, &mut dbin, false).unwrap();
        assert!(
            !contract_dynamic_violation_slots(
                &mut dbin,
                &ViolationSlots::default(),
                0,
                &[0.0; 32],
                0.5
            )
            .unwrap()
        );
    }

    #[test]
    fn test_audit_dynamic_corners_fails_closed_when_violation_cannot_contract() {
        let base_bin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let v0 = DnamBinView::parse(&base_bin).unwrap();
        let mut a0 = *v0.arena0;
        let a3 = *v0.arena3.unwrap();
        // `sigma_knee_fp16 = 0x3C00` (1.0) violates `TransportSigmaKnee` on base static fields
        // which cannot be cleared by control-bus contraction.
        a0.transport_lite.sigma_knee_fp16 = U16::new(0x3C00);
        let mut dbin = encode_single_knob_test_bin(&v0, &mut a0, &a3, None);
        let mut manifest = DnamProjManifest::default_reference();
        let err = audit_dynamic_corners_and_zero_dc(&mut manifest, &mut dbin, true).unwrap_err();
        assert!(format!("{err}").contains("[CLAMP-DYNAMIC]"));
    }

    #[test]
    fn test_audit_dynamic_corners_contracts_lite_base_gra_when_ultra_is_small() {
        let base_bin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let v0 = DnamBinView::parse(&base_bin).unwrap();
        let mut a0 = *v0.arena0;
        let a1 = *v0.arena1.unwrap();
        let a2 = *v0.arena2.unwrap();
        let a3 = *v0.arena3.unwrap();
        a0.transport_lite.g_loop = F32::new(0.5);

        let mut gra_base = mk_test_gra_base();
        gra_base.dyn_gate.w_lfo_base[0] = 1.0;
        gra_base.dyn_gate.dyn_to_out[13][0] = 0.8;

        let mut gra_ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
        gra_ultra.active = true;
        gra_ultra.xi_dim = 1;
        gra_ultra.w_in[0][0] = 2.0;
        gra_ultra.w_g[0][0] = 2.0;
        gra_ultra.w_v[0][0] = 2.0;
        gra_ultra.w_o[0][0] = 2.0;
        gra_ultra.w_num[1][0] = 4.0;
        gra_ultra.dyn_gate.w_lfo_base[0] = 1.0;
        gra_ultra.dyn_gate.dyn_to_out[13][0] = 0.1;

        let mut d = ControlClampDescriptor::empty();
        d.ctrl_kind = 0;
        d.lobatto_degree = 3;
        d.safe_min_base = 0.0;
        d.safe_max_base = 1.0;
        let ctrls = [d.to_wire()];
        let mut overflow = vec![0_u8; 16_384];
        let ov_len =
            encode_overflow_gra_stream_into(Some(&gra_base), Some(&gra_ultra), &mut overflow)
                .unwrap();
        let mut dbin = encode_dnam_bin(&DnamBinBuildInput {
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
            controls: &ctrls,
            cp1_overflow: &overflow[..ov_len],
            tsyn: &[],
            cext: None,
            arena0: &a0,
            arena1: Some(&a1),
            arena2: Some(&a2),
            arena3: Some(&a3),
        })
        .unwrap();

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
        assert!(dec_base.dyn_gate.dyn_to_out[13][0] < 0.8);
        let ar = manifest.audit_report.as_ref().unwrap();
        assert!(ar.phase3_clamps.iter().any(|t| t == "CLAMP-DYNAMIC"));
    }
}
