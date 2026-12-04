#![forbid(unsafe_code)]
//! `O(P + M)` convex-hull Phase-3 dynamic BIBO verification for `ControlBus v4 (GRA)`
//! (`ref[dsp.ctrl.gra.bibo-convex-hull]`, `ref[train.audit.phase3.clamp-dynamic]`),
//! replacing `64`-corner `3^P` sampling whenever `"GRA0"` or `"GRA\0"` weights are active.

use dnam_engine::schema::DnamError;
use dnam_kernels::fp16_to_f32;
use dnam_train::MIN_DELAY_CROSSBAR_SAMP;
use dnam_train::control::DynamicCornerViolation;
use dnam_train::control::clamp::check_corner_dynamic_stability_67;
use dnam_vm::Tier;
use dnam_vm::bin::DnamBinView;
use dnam_vm::control::bus::load::wire_gra::decode_gra_weights;
use dnam_vm::control::gra::bibo::{
    GraBiboReportF32, GraStageTargetBoundsF32, audit_gra_bibo_hull_12ch_f32, quad_lfo_q2_bounds,
};
use dnam_vm::control::gra::{GRA_MAX_M, GraWeights};
use dnam_vm::control::{
    GRA_OUT_DELTA_DIM, GraBaseWeights, GraTierProfile, GraUltraWeights, STAGE_TARGET_SLOTS,
};
use dnam_vm::graph::sensory::CONTROL_BUS_ENV_MAX;

const _: () = assert!(GRA_OUT_DELTA_DIM == 67);
const _: () = assert!(CONTROL_BUS_ENV_MAX == 1.0);

pub(super) struct GraHullAuditResult {
    pub all_violations: Vec<DynamicCornerViolation>,
    pub static_violations: Vec<DynamicCornerViolation>,
    pub extra_violating_slots: Vec<usize>,
}

fn eval_rat_bnd_rows<
    const D_CAP: usize,
    const H_CAP: usize,
    const M_CAP: usize,
    const R_CAP: usize,
>(
    weights: &GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>,
    y_rat_bound: &[f32; GRA_MAX_M],
) -> [f64; GRA_OUT_DELTA_DIM] {
    let mut out = [0.0_f64; GRA_OUT_DELTA_DIM];
    if !weights.has_rat_direct {
        return out;
    }
    let m = weights.profile.dims().2.min(M_CAP);
    for r in 0..GRA_OUT_DELTA_DIM {
        let mut sum = 0.0_f64;
        for k in 0..m {
            sum += f64::from(weights.w_rat_direct[r][k].abs()) * f64::from(y_rat_bound[k]);
        }
        out[r] = sum;
    }
    out
}

/// Evaluates `O(P + M)` convex-hull BIBO bounds over `max_q3 = [1.0; 4]` and checks all Phase-3
/// dynamic + wire stability constraints across hull endpoints for `tier`. Returns `Ok(None)` for
/// legacy `CP1`-only blobs so callers keep the `CP1` corner path.
pub(super) fn audit_gra_tier_hull_if_active(
    view: &DnamBinView<'_>,
    tier: Tier,
    min_delay_samples: f64,
    crossbar_coupled: bool,
) -> Result<Option<GraHullAuditResult>, DnamError> {
    let cb = &view.arena0.control_bus_lite;
    let mut gra_base = GraBaseWeights::zeros(GraTierProfile::Lite);
    let mut gra_ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
    let mut has_ultra = false;
    let ok = decode_gra_weights(
        cb,
        view.arena3.map(|a3| &a3.control_bus_ultra_delta),
        view.cp1_overflow,
        &mut gra_base,
        &mut gra_ultra,
        &mut has_ultra,
    )
    .is_ok();
    let use_ultra = tier == Tier::Ultra && has_ultra && gra_ultra.active;
    if !ok || (!use_ultra && !gra_base.active) {
        return Ok(None);
    }

    let skew_ext = if use_ultra {
        gra_ultra.dyn_gate.lfo_skew_ext
    } else {
        gra_base.dyn_gate.lfo_skew_ext
    };
    let skew = [
        fp16_to_f32(cb.lfo_skew_fp16[0].get()),
        fp16_to_f32(cb.lfo_skew_fp16[1].get()),
        skew_ext[0],
        skew_ext[1],
    ];
    let (q2_01, q2_23) = quad_lfo_q2_bounds(skew);
    let q3_max = [CONTROL_BUS_ENV_MAX; 4];

    let delay_floor = if crossbar_coupled {
        MIN_DELAY_CROSSBAR_SAMP
    } else {
        4.0
    };
    let min_tau = min_delay_samples.max(delay_floor) as f32;
    let bounds = GraStageTargetBoundsF32::canonical_v4(min_tau);

    let (rep, rat_bnd): (GraBiboReportF32, [f64; GRA_OUT_DELTA_DIM]) = if use_ultra {
        let rep = audit_gra_bibo_hull_12ch_f32(&gra_ultra, &bounds, q2_01, q2_23, q3_max);
        let rat = eval_rat_bnd_rows(&gra_ultra, &rep.y_rat_bound);
        (rep, rat)
    } else {
        let rep = audit_gra_bibo_hull_12ch_f32(&gra_base, &bounds, q2_01, q2_23, q3_max);
        let rat = eval_rat_bnd_rows(&gra_base, &rep.y_rat_bound);
        (rep, rat)
    };

    let mut total_min = [0.0_f64; GRA_OUT_DELTA_DIM];
    let mut total_max = [0.0_f64; GRA_OUT_DELTA_DIM];
    let mut static_min = [0.0_f64; GRA_OUT_DELTA_DIM];
    let mut static_max = [0.0_f64; GRA_OUT_DELTA_DIM];
    for r in 0..GRA_OUT_DELTA_DIM {
        let t_lo = f64::from(rep.total_min[r]);
        let t_hi = f64::from(rep.total_max[r]);
        total_min[r] = if t_lo.is_finite() { t_lo } else { f64::NAN };
        total_max[r] = if t_hi.is_finite() { t_hi } else { f64::NAN };
        let s_lo = f64::from(rep.attn_min[r]) - rat_bnd[r];
        let s_hi = f64::from(rep.attn_max[r]) + rat_bnd[r];
        static_min[r] = if s_lo.is_finite() { s_lo } else { f64::NAN };
        static_max[r] = if s_hi.is_finite() { s_hi } else { f64::NAN };
    }

    let z_min: [f32; 8] = core::array::from_fn(|i| total_min[33 + i] as f32);
    let z_max: [f32; 8] = core::array::from_fn(|i| total_max[33 + i] as f32);
    let z_static_min: [f32; 8] = core::array::from_fn(|i| static_min[33 + i] as f32);
    let z_static_max: [f32; 8] = core::array::from_fn(|i| static_max[33 + i] as f32);
    let dyn_zero = [0.0_f64; GRA_OUT_DELTA_DIM];

    let mut all_violations = Vec::new();
    let mut static_violations = Vec::new();
    let mut extra_violating_slots = Vec::new();

    // Check hull endpoints + cross-pair extremes `(min_10/12, max_11/17)` and `(max_10/12, min_11/17)`.
    let mut cross_a = total_min;
    cross_a[11] = total_max[11];
    cross_a[17] = total_max[17];
    let mut cross_b = total_max;
    cross_b[11] = total_min[11];
    cross_b[17] = total_min[17];

    for (t_vec, z_vec) in [
        (&total_min, &z_min),
        (&total_max, &z_max),
        (&cross_a, &z_min),
        (&cross_b, &z_max),
    ] {
        let rep = check_corner_dynamic_stability_67(view, tier, t_vec, z_vec, &dyn_zero, true);
        if !rep.passed {
            all_violations.extend(rep.violations);
        }
    }

    for r in 0..GRA_OUT_DELTA_DIM {
        let lo = total_min[r];
        let hi = total_max[r];
        let ok_row = lo.is_finite()
            && hi.is_finite()
            && if r < STAGE_TARGET_SLOTS {
                lo >= f64::from(bounds.min[r]) && hi <= f64::from(bounds.max[r])
            } else if r == 32 {
                lo >= f64::from(bounds.min[31]) && hi <= f64::from(bounds.max[31])
            } else if (45..51).contains(&r) {
                lo >= -1.0 && hi <= 1.0
            } else if (51..67).contains(&r) {
                lo >= -4.0 && hi <= 4.0
            } else {
                lo >= -16.0 && hi <= 16.0
            };
        if !ok_row {
            extra_violating_slots.push(r);
        }
    }

    for (s_vec, zs_vec) in [(&static_min, &z_static_min), (&static_max, &z_static_max)] {
        let srep = check_corner_dynamic_stability_67(view, tier, s_vec, zs_vec, &dyn_zero, true);
        if !srep.passed {
            static_violations.extend(srep.violations);
        }
    }

    Ok(Some(GraHullAuditResult {
        all_violations,
        static_violations,
        extra_violating_slots,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_train::control::gra::model::{GraParams, GraTierProfile as TrainGraTierProfile};
    use dnam_train::control::gra::wire::pack_gra_into_wire;
    use dnam_train::control::{
        ControlKindSpec, ControlSpec, StageStabilityConstraint, audit_phase1_controls,
    };
    use dnam_vm::bin::{DnamBinBuildInput, encode_dnam_bin};
    use zerocopy::FromZeros;

    fn build_p16_gra_bin(w_rat_slot1: f64, nan_weight: bool) -> Vec<u8> {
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

        let mut gra = GraParams::zeros(TrainGraTierProfile::Lite, 32);
        gra.w_in[0][0] = 1.0;
        gra.w_num[1][0] = 2.0;
        gra.w_rat_direct[1][1] = if nan_weight { f64::NAN } else { w_rat_slot1 };

        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        let mut a3_cb = dnam_vm::bin::Arena3ControlBusWire::new_zeroed();
        let mut overflow = Vec::new();
        pack_gra_into_wire(
            Some(&gra),
            None,
            &mut a0.control_bus_lite,
            &mut a3_cb,
            &mut overflow,
        )
        .unwrap();

        encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: 0,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 4_096,
            dc_blocker_pole_5hz: 0.999_345_7,
            tail_time_ms: 40.0,
            ro_pole_48k: 0.9,
            switch_xfade_samples: 64,
            content_hash_prefix: [1; 8],
            controls: &phase1.wire_descriptors,
            cp1_overflow: &overflow,
            tsyn: &[],
            cext: None,
            arena0: &a0,
            arena1: None,
            arena2: None,
            arena3: None,
        })
        .unwrap()
    }

    #[test]
    fn test_gra_p16_bibo_hull_catches_violation_and_contracts_cleanly() {
        let bin_bad = build_p16_gra_bin(2.0, false);
        let view = DnamBinView::parse(&bin_bad).unwrap();
        let res = audit_gra_tier_hull_if_active(&view, Tier::Lite, 5.0, true)
            .unwrap()
            .expect("GRA active");
        assert!(res.extra_violating_slots.contains(&1));

        let mut contracted = bin_bad;
        let mut manifest = crate::proj::schema::DnamProjManifest::default_reference();
        super::super::audit_dynamic_corners_and_zero_dc(&mut manifest, &mut contracted, false)
            .unwrap();
        let view_ok = DnamBinView::parse(&contracted).unwrap();
        let res_ok = audit_gra_tier_hull_if_active(&view_ok, Tier::Lite, 5.0, true)
            .unwrap()
            .expect("GRA active after contraction");
        assert!(res_ok.all_violations.is_empty());
        assert!(res_ok.extra_violating_slots.is_empty());

        let bin_ok = build_p16_gra_bin(0.01, false);
        let view_safe = DnamBinView::parse(&bin_ok).unwrap();
        let res_safe = audit_gra_tier_hull_if_active(&view_safe, Tier::Lite, 5.0, true)
            .unwrap()
            .expect("GRA active");
        assert!(res_safe.all_violations.is_empty());
        assert!(res_safe.extra_violating_slots.is_empty());

        let bin_nan = build_p16_gra_bin(0.0, true);
        let view_nan = DnamBinView::parse(&bin_nan).unwrap();
        let res_nan = audit_gra_tier_hull_if_active(&view_nan, Tier::Lite, 5.0, true).unwrap();
        assert!(res_nan.is_some());
    }
}
