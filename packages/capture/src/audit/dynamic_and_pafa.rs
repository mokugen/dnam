#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Phase-3 `[CLAMP-DYNAMIC]` extreme-corner auditing, `< 1.5 µs` cubic-Bernstein `AFARS` BIBO
//! projection, `256`-frame `[STAB-ZERO-DC]` verification, and deterministic `< 1.5 ms` `PAFA`
//! (`uatt_jnd`) probe prescriptions (`dnam_capture::audit::dynamic_and_pafa`).

mod afars_bibo;
mod contract;
mod corners;
mod pafa;

use contract::{contract_all_control_excursions, project_v5_control_bus_bibo};
pub use corners::build_extreme_valid_corners;
pub use pafa::append_pafa_prescriptions;

use dnam_engine::schema::DnamError;
use dnam_train::{
    check_corner_dynamic_stability, compute_dynamic_excursion_bounds_afars_for_tier,
    eval_static_control_bus_targets, verify_extreme_corners_zero_dc_256,
};
use dnam_vm::Tier;
use dnam_vm::bin::DnamBinView;

use crate::proj::schema::DnamProjManifest;

const DYNAMIC_CONTRACT_MAX_ITERS: usize = 8;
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

/// Runs closed-form `< 1.5 µs` `[CLAMP-DYNAMIC]` cubic-Bernstein BIBO projection and extreme-corner
/// excursion verification (`0-ULP DefaultOrigin` invariance), followed by `256`-frame extreme-corner
/// `[STAB-ZERO-DC]` runtime certification across `Lite` and (when present) `Ultra`
/// (`ref[train.audit.phase3.clamp-dynamic]`, `ref[train.audit.phase3.numeric-envelope]`).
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

        let mut all_violations = Vec::new();
        let mut extra_bad_rows = Vec::new();
        for tier in checked_tiers(view.retained_tier) {
            if let Some(afars_res) = afars_bibo::audit_v5_afars_if_active(dnam_bin, &view, tier)? {
                all_violations.extend(afars_res.all_violations);
                extra_bad_rows.extend(afars_res.extra_violating_rows);
                continue;
            }
            let delta_afars = compute_dynamic_excursion_bounds_afars_for_tier(&view, tier);
            for corner in &corners {
                let (static_t, _static_z) =
                    eval_static_control_bus_targets(&view, tier, corner).map_err(map_err)?;
                let rep =
                    check_corner_dynamic_stability(&view, tier, &static_t, &delta_afars, true);
                if !rep.passed() {
                    all_violations.extend(rep.violations);
                }
            }
        }

        if all_violations.is_empty() && extra_bad_rows.is_empty() {
            break;
        }
        if iter < DYNAMIC_CONTRACT_MAX_ITERS {
            let changed = if iter == 0 {
                project_v5_control_bus_bibo(dnam_bin)?
            } else {
                let scale = if iter + 1 < DYNAMIC_CONTRACT_MAX_ITERS {
                    0.5
                } else {
                    0.0
                };
                contract_all_control_excursions(dnam_bin, scale)?
            };
            if changed {
                let ar = manifest.audit_report.get_or_insert_with(Default::default);
                push_unique_tag(&mut ar.phase3_clamps, "CLAMP-DYNAMIC");
                continue;
            }
        }
        return Err(DnamError::SchemaValidationError(format!(
            "[CLAMP-DYNAMIC] extreme-corner stability verification failed after projection ({} violation(s): {:?}, {} hull row(s))",
            all_violations.len(),
            all_violations.first(),
            extra_bad_rows.len(),
        )));
    }

    for attempt in 0..=ZERO_DC_CONTRACT_MAX_ITERS {
        let retained_tier = DnamBinView::parse(dnam_bin).map_err(map_err)?.retained_tier;

        let mut all_passed = true;
        let mut worst_abs = 0.0_f64;
        for tier in checked_tiers(retained_tier) {
            let rep =
                verify_extreme_corners_zero_dc_256(dnam_bin, tier, 48_000.0).map_err(map_err)?;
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
    use super::*;
    use dnam_train::{SonaV5ModelF64, encode_v5_model_to_dnam_bin};
    use dnam_vm::SonaVm;
    use dnam_vm::bin::{
        AfarsSpline1DTermWire, AfarsTargetId, AfarsTargetKind, ControlBusAfarsV5Wire, OpTQuadParam,
    };
    use dnam_vm::control::ControlClampDescriptor;
    use dnam_vm::math::{DefaultMathBackend, f32_to_fp16};
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::U16;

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
    fn test_v5_audit_dynamic_corners_projects_with_zero_ulp_star_and_zero_dc() {
        let mut d = ControlClampDescriptor::empty();
        d.ctrl_kind = 0;
        d.lobatto_degree = 3;
        d.safe_min_base = 0.0;
        d.safe_max_base = 1.0;

        let mut cb = ControlBusAfarsV5Wire::active_empty();
        let tid = AfarsTargetId::encode(AfarsTargetKind::OpTQuad {
            quad: 0,
            param: OpTQuadParam::GLoop,
        })
        .unwrap();
        cb.hdr.num_targets = 1;
        cb.target_ids[0] = U16::new(tid.0);
        cb.recompute_tier_target_ends().unwrap();
        cb.hdr.num_curves_1d = 1;
        cb.hdr.num_terms_1d = 1;
        cb.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
            0,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.0, 1.0],
            None,
            0,
            1,
        )
        .unwrap();
        let mut term = AfarsSpline1DTermWire::new_zeroed();
        term.target_slot = 0;
        term.curve_idx = 0;
        term.y_knots_fp16[0] = U16::new(f32_to_fp16(-4.0));
        term.y_knots_fp16[1] = U16::new(0);
        term.y_knots_fp16[2] = U16::new(f32_to_fp16(4.0)); // Exceeds TANK_MAX_G_LIN
        cb.terms_1d[0] = term;

        let mut model = SonaV5ModelF64::new(48_000.0);
        model.controls = vec![d.to_wire()];
        *model.control_bus = cb;
        let mut dbin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).unwrap();

        let star_before = render_star_impulse(&dbin);
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.controls_schema = vec![
            serde_json::from_value(serde_json::json!({
                "id": "gain", "name": "Gain", "type": "range",
                "lobatto_degree": 3, "declared_range": [0.0, 1.0],
                "safe_clamped_range": [0.0, 1.0], "default": 0.0
            }))
            .unwrap(),
        ];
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
    fn test_dynamic_audit_lite_tier_inactive_bus_and_tag_dedup() {
        assert_eq!(checked_tiers(Tier::Lite), vec![Tier::Lite]);
        assert_eq!(checked_tiers(Tier::Ultra), vec![Tier::Lite, Tier::Ultra]);

        let mut tags = vec!["CLAMP-DYNAMIC".to_string()];
        push_unique_tag(&mut tags, "CLAMP-DYNAMIC");
        push_unique_tag(&mut tags, "CLAMP-STABILITY");
        assert_eq!(tags.len(), 2);

        let mut d = ControlClampDescriptor::empty();
        d.ctrl_kind = 0;
        d.lobatto_degree = 2;
        d.safe_min_base = 0.0;
        d.safe_max_base = 1.0;
        let mut model = SonaV5ModelF64::new(48_000.0);
        model.controls = vec![d.to_wire()];
        let ultra = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).unwrap();
        let mut lite = dnam_vm::bin::strip_dnam_bin_to_tier(&ultra, Tier::Lite)
            .unwrap()
            .to_vec();
        let mut manifest = DnamProjManifest::default_reference();
        audit_dynamic_corners_and_zero_dc(&mut manifest, &mut lite, false).unwrap();
    }
}
