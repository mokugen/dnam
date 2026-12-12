#![forbid(unsafe_code)]
//! `O(P + M)` convex-hull Phase-3 dynamic BIBO verification for unified Arena 0
//! `ControlBusV5Wire` (`81`-row `GRA(u)`, `ref[dsp.ctrl.gra.bibo-convex-hull]`,
//! `ref[train.audit.phase3.clamp-dynamic]`).

use dnam_engine::schema::DnamError;
use dnam_kernels::fp16_to_f32;
use dnam_train::control::gra_bibo::GraBiboProjectionBounds;
use dnam_train::{
    DynamicCornerViolation, check_corner_dynamic_stability, decode_dnam_bin_to_v5_model,
};
use dnam_vm::Tier;
use dnam_vm::bin::DnamBinView;
use dnam_vm::control::gra::bibo::{audit_gra_bibo_hull_12ch_f32, quad_lfo_q2_bounds};
use dnam_vm::control::gra::{
    GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE, GRA_OFF_Z_STAGE, GRA_OUT_DELTA_DIM,
    GRA_Z_STAGE_DIM, GraWeights,
};
use dnam_vm::control::{GraTierProfile, STAGE_TARGET_SLOTS};

const CONTROL_BUS_ENV_MAX: f32 = 1.0;

const _: () = assert!(GRA_OUT_DELTA_DIM == 81);

pub(super) struct GraHullAuditResult {
    pub all_violations: Vec<DynamicCornerViolation>,
    pub extra_violating_rows: Vec<usize>,
}

/// Evaluates `O(P + M)` convex-hull BIBO bounds over all `81` rows of unified Arena 0
/// `ControlBusV5Wire` (`max_q3 = [1.0; 4]`) and checks all Phase-3 dynamic stability constraints
/// across hull endpoints for `tier`. Returns `Ok(None)` when `ControlBusV5Wire` is inactive.
pub(super) fn audit_v5_gra_hull_if_active(
    dnam_bin: &[u8],
    view: &DnamBinView<'_>,
    tier: Tier,
) -> Result<Option<GraHullAuditResult>, DnamError> {
    let mut gra =
        GraWeights::<GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE>::zeros(GraTierProfile::Ultra);
    if view.arena0.control_bus.decode_into(&mut gra).is_err() || !gra.active {
        return Ok(None);
    }
    let model = decode_dnam_bin_to_v5_model(dnam_bin)
        .map_err(|e| DnamError::SchemaValidationError(format!("{e}")))?;
    let bounds = GraBiboProjectionBounds::from_v5_model(&model);
    let skew = [
        fp16_to_f32(view.arena0.control_bus.lfo_skew_fp16[0].get()),
        fp16_to_f32(view.arena0.control_bus.lfo_skew_fp16[1].get()),
        gra.dyn_gate.lfo_skew_ext[0],
        gra.dyn_gate.lfo_skew_ext[1],
    ];
    let (q2_01, q2_23) = quad_lfo_q2_bounds(skew);
    let q3_max = [CONTROL_BUS_ENV_MAX; 4];

    let rep = audit_gra_bibo_hull_12ch_f32(&gra, &bounds.stage_bounds, q2_01, q2_23, q3_max);
    let mut extra_violating_rows = Vec::new();
    for r in 0..GRA_OUT_DELTA_DIM {
        let lo = rep.total_min[r];
        let hi = rep.total_max[r];
        if !lo.is_finite() || !hi.is_finite() || lo < bounds.min[r] || hi > bounds.max[r] {
            extra_violating_rows.push(r);
        }
    }

    let t_min: [f32; STAGE_TARGET_SLOTS] = core::array::from_fn(|i| rep.total_min[i]);
    let t_max: [f32; STAGE_TARGET_SLOTS] = core::array::from_fn(|i| rep.total_max[i]);
    let z_min: [f32; GRA_Z_STAGE_DIM] =
        core::array::from_fn(|i| rep.total_min[GRA_OFF_Z_STAGE + i]);
    let z_max: [f32; GRA_Z_STAGE_DIM] =
        core::array::from_fn(|i| rep.total_max[GRA_OFF_Z_STAGE + i]);
    let dyn_zero = [0.0_f64; STAGE_TARGET_SLOTS];

    let mut cross_a = t_min;
    cross_a[11] = t_max[11];
    cross_a[17] = t_max[17];
    let mut cross_b = t_max;
    cross_b[11] = t_min[11];
    cross_b[17] = t_min[17];

    let coupled = model.is_temporal_crossbar_coupled();
    let mut all_violations = Vec::new();
    for (t_vec, z_vec) in [
        (&t_min, &z_min),
        (&t_max, &z_max),
        (&cross_a, &z_min),
        (&cross_b, &z_max),
    ] {
        let corner_rep =
            check_corner_dynamic_stability(view, tier, t_vec, z_vec, &dyn_zero, coupled);
        if !corner_rep.passed() {
            all_violations.extend(corner_rep.violations);
        }
    }

    Ok(Some(GraHullAuditResult {
        all_violations,
        extra_violating_rows,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_train::control::{
        ControlKindSpec, ControlSpec, StageStabilityConstraint, audit_phase1_controls,
    };
    use dnam_train::{GraParamsF64, SonaV5ModelF64, encode_v5_model_to_dnam_bin};

    fn build_p16_v5_gra_bin(w_rat_slot1: f64) -> Vec<u8> {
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

        let mut gra = GraParamsF64::zeros(32);
        gra.active = true;
        gra.has_rat_direct = true;
        gra.mat.w_in[0][0] = 1.0;
        gra.mat.w_num[1][0] = 2.0;
        gra.mat.w_rat_direct[1][1] = w_rat_slot1;

        let mut model = SonaV5ModelF64::new(48_000.0);
        model.controls = phase1.wire_descriptors;
        *model.control_bus = gra.to_wire().unwrap();
        encode_v5_model_to_dnam_bin(&model, Tier::Ultra).unwrap()
    }

    #[test]
    fn test_v5_gra_p16_bibo_hull_catches_violation_and_projects_cleanly() {
        let bin_bad = build_p16_v5_gra_bin(6.0);
        let view = DnamBinView::parse(&bin_bad).unwrap();
        let res = audit_v5_gra_hull_if_active(&bin_bad, &view, Tier::Lite)
            .unwrap()
            .expect("GRA active");
        assert!(res.extra_violating_rows.contains(&1));

        let mut projected = bin_bad;
        let mut manifest = crate::proj::schema::DnamProjManifest::default_reference();
        super::super::audit_dynamic_corners_and_zero_dc(&mut manifest, &mut projected, false)
            .unwrap();
        let view_ok = DnamBinView::parse(&projected).unwrap();
        let res_ok = audit_v5_gra_hull_if_active(&projected, &view_ok, Tier::Lite)
            .unwrap()
            .expect("GRA active after BIBO projection");
        assert!(res_ok.all_violations.is_empty());
        assert!(res_ok.extra_violating_rows.is_empty());

        let bin_ok = build_p16_v5_gra_bin(0.01);
        let view_safe = DnamBinView::parse(&bin_ok).unwrap();
        let res_safe = audit_v5_gra_hull_if_active(&bin_ok, &view_safe, Tier::Lite)
            .unwrap()
            .expect("GRA active");
        assert!(res_safe.all_violations.is_empty());
        assert!(res_safe.extra_violating_rows.is_empty());
    }
}
