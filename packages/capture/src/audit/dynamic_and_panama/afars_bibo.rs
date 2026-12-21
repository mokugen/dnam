#![forbid(unsafe_code)]
//! `< 1.5 µs` cubic-Bernstein convex-box Phase-3 dynamic BIBO verification for unified Arena 0
//! `ControlBusAfarsV5Wire` (`ref[dsp.ctrl.afars.bibo-convex-hull]`,
//! `ref[train.audit.phase3.clamp-dynamic]`).

use dnam_engine::schema::DnamError;
use dnam_train::{
    DynamicCornerViolation, build_afars_physical_bases_from_view, decode_dnam_bin_to_v5_model,
};
use dnam_vm::Tier;
use dnam_vm::bin::{AFARS_MAX_TARGETS, DnamBinView};
use dnam_vm::control::ControlClampDescriptor;
use dnam_vm::control::afars::audit_afars_bibo_with_bases_f32;

pub(super) struct AfarsBiboAuditResult {
    pub all_violations: Vec<DynamicCornerViolation>,
    pub extra_violating_rows: Vec<usize>,
}

/// Evaluates `< 1.5 µs` cubic-Bernstein convex-box BIBO bounds over all active targets of unified
/// Arena 0 `ControlBusAfarsV5Wire` for `tier`. Returns `Ok(None)` when `ControlBusAfarsV5Wire` is
/// inactive.
pub(super) fn audit_v5_afars_if_active(
    dnam_bin: &[u8],
    view: &DnamBinView<'_>,
    tier: Tier,
) -> Result<Option<AfarsBiboAuditResult>, DnamError> {
    if !view.arena0.control_bus.is_active() {
        return Ok(None);
    }
    let model = decode_dnam_bin_to_v5_model(dnam_bin)
        .map_err(|e| DnamError::SchemaValidationError(format!("{e}")))?;
    let bases =
        build_afars_physical_bases_from_view(view, tier, model.is_temporal_crossbar_coupled());
    let descs: Vec<ControlClampDescriptor> = view
        .control_descriptors
        .iter()
        .map(ControlClampDescriptor::from_wire)
        .collect();
    let min_tau = if model.is_temporal_crossbar_coupled() {
        dnam_train::MIN_DELAY_CROSSBAR_SAMP as f32
    } else {
        dnam_train::MIN_DELAY_STANDALONE_SAMP as f32
    };
    let rep = audit_afars_bibo_with_bases_f32(
        &view.arena0.control_bus,
        &descs,
        tier,
        min_tau,
        Some(&bases),
    );
    let mut extra_violating_rows = Vec::new();
    if !rep.is_bibo_safe {
        for slot in 0..rep.active_targets.min(AFARS_MAX_TARGETS) {
            if rep.violating_slots[slot] {
                extra_violating_rows.push(slot);
            }
        }
        if extra_violating_rows.is_empty() {
            extra_violating_rows.push(0);
        }
    }
    Ok(Some(AfarsBiboAuditResult {
        all_violations: Vec::new(),
        extra_violating_rows,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_train::control::{
        ControlKindSpec, ControlSpec, StageStabilityConstraint, audit_phase1_controls,
    };
    use dnam_train::{SonaV5ModelF64, encode_v5_model_to_dnam_bin};
    use dnam_vm::bin::{
        AfarsSpline1DTermWire, AfarsTargetId, AfarsTargetKind, ControlBusAfarsV5Wire, OpTQuadParam,
    };
    use dnam_vm::math::f32_to_fp16;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::U16;

    fn build_p16_v5_afars_bin(g_loop_delta: f32) -> Vec<u8> {
        let specs: Vec<ControlSpec> = (0..16)
            .map(|_| ControlSpec {
                kind: ControlKindSpec::Range {
                    declared_min: -1.0,
                    declared_max: 1.0,
                    default_val: 0.0,
                    obs_min: -1.0,
                    obs_max: 1.0,
                    unique_values: 5,
                    lobatto_anchors: [-1.0, 0.0, 1.0],
                },
            })
            .collect();
        let phase1 = audit_phase1_controls(&specs, &StageStabilityConstraint::default()).unwrap();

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
        term.y_knots_fp16[0] = U16::new(f32_to_fp16(-g_loop_delta));
        term.y_knots_fp16[1] = U16::new(0);
        term.y_knots_fp16[2] = U16::new(f32_to_fp16(g_loop_delta));
        cb.terms_1d[0] = term;

        let mut model = SonaV5ModelF64::new(48_000.0);
        model.controls = phase1.wire_descriptors;
        *model.control_bus = cb;
        encode_v5_model_to_dnam_bin(&model, Tier::Ultra).unwrap()
    }

    #[test]
    fn test_v5_afars_p16_bernstein_bibo_catches_violation_and_projects_cleanly() {
        let bin_bad = build_p16_v5_afars_bin(4.0);
        let view = DnamBinView::parse(&bin_bad).unwrap();
        let res = audit_v5_afars_if_active(&bin_bad, &view, Tier::Lite)
            .unwrap()
            .expect("AFARS active");
        assert!(res.extra_violating_rows.contains(&0));

        let mut projected = bin_bad;
        let mut manifest = crate::proj::schema::DnamProjManifest::default_reference();
        super::super::audit_dynamic_corners_and_zero_dc(&mut manifest, &mut projected, false)
            .unwrap();
        let view_ok = DnamBinView::parse(&projected).unwrap();
        let res_ok = audit_v5_afars_if_active(&projected, &view_ok, Tier::Lite)
            .unwrap()
            .expect("AFARS active after BIBO projection");
        assert!(res_ok.all_violations.is_empty());
        assert!(res_ok.extra_violating_rows.is_empty());

        let bin_ok = build_p16_v5_afars_bin(0.25);
        let view_safe = DnamBinView::parse(&bin_ok).unwrap();
        let res_safe = audit_v5_afars_if_active(&bin_ok, &view_safe, Tier::Lite)
            .unwrap()
            .expect("AFARS active");
        assert!(res_safe.all_violations.is_empty());
        assert!(res_safe.extra_violating_rows.is_empty());
    }
}
