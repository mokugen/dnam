#![forbid(unsafe_code)]
//! 3-Phase `81`-row `GRA` BIBO convex-hull audit, extreme-corner zero-DC verification, and
//! out-of-box `[CLAMP-RANGE]` / `[CLAMP-SWITCH]` / `[CLAMP-CORNER]` runtime clamping & finite-rail
//! safety verification (`ADR-0030`, `REQ-7.1`, `REQ-7.2`).

use dnam_capture::audit::build_extreme_valid_corners;
use dnam_capture::proj::{DnamProjView, export_runtime_dnam};
use dnam_engine::container::strip_container_to_tier;
use dnam_engine::provenance::DefaultCryptoProvider;
use dnam_engine::{DnamEngine, Tier};
use dnam_kernels::fp16_to_f32;
use dnam_train::control::gra_bibo::GraBiboProjectionBounds;
use dnam_train::{
    check_corner_dynamic_stability, decode_dnam_bin_to_v5_model, verify_extreme_corners_zero_dc_256,
};
use dnam_vm::bin::DnamBinView;
use dnam_vm::control::gra::bibo::{audit_gra_bibo_hull_12ch_f32, quad_lfo_q2_bounds};
use dnam_vm::control::gra::{
    GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE, GRA_OFF_Z_STAGE, GRA_OUT_DELTA_DIM,
    GRA_Z_STAGE_DIM, GraWeights,
};
use dnam_vm::control::{GraTierProfile, STAGE_TARGET_SLOTS};
use dnam_vm::math::DefaultMathBackend;

pub(super) fn check_gra_bibo_81_and_corners(
    proj_bytes: &[u8],
    dbin_bytes: &[u8],
    num_controls: usize,
    failures: &mut Vec<String>,
) -> bool {
    if num_controls == 0 {
        return true;
    }
    let Ok(view) = DnamBinView::parse(dbin_bytes) else {
        failures.push("structural GRA BIBO: DnamBinView parse failed".to_string());
        return false;
    };
    let mut gra =
        GraWeights::<GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE>::zeros(GraTierProfile::Ultra);
    if view.arena0.control_bus.decode_into(&mut gra).is_err() || !gra.active {
        return check_out_of_box_clamp_and_rail_safety(proj_bytes, num_controls, failures);
    }
    let Ok(model) = decode_dnam_bin_to_v5_model(dbin_bytes) else {
        failures.push("structural GRA BIBO: decode_dnam_bin_to_v5_model failed".to_string());
        return false;
    };
    let bounds = GraBiboProjectionBounds::from_v5_model(&model);
    let skew = [
        fp16_to_f32(view.arena0.control_bus.lfo_skew_fp16[0].get()),
        fp16_to_f32(view.arena0.control_bus.lfo_skew_fp16[1].get()),
        gra.dyn_gate.lfo_skew_ext[0],
        gra.dyn_gate.lfo_skew_ext[1],
    ];
    let (q2_01, q2_23) = quad_lfo_q2_bounds(skew);
    let hull = audit_gra_bibo_hull_12ch_f32(&gra, &bounds.stage_bounds, q2_01, q2_23, [1.0; 4]);
    let mut bad_rows = Vec::new();
    for r in 0..GRA_OUT_DELTA_DIM {
        let lo = hull.total_min[r];
        let hi = hull.total_max[r];
        if !lo.is_finite() || !hi.is_finite() || lo < bounds.min[r] || hi > bounds.max[r] {
            bad_rows.push(r);
        }
    }
    if !bad_rows.is_empty() {
        failures.push(format!(
            "structural 81-row GRA BIBO hull violated on rows {bad_rows:?}"
        ));
        return false;
    }

    let t_min: [f32; STAGE_TARGET_SLOTS] = core::array::from_fn(|i| hull.total_min[i]);
    let t_max: [f32; STAGE_TARGET_SLOTS] = core::array::from_fn(|i| hull.total_max[i]);
    let z_min: [f32; GRA_Z_STAGE_DIM] =
        core::array::from_fn(|i| hull.total_min[GRA_OFF_Z_STAGE + i]);
    let z_max: [f32; GRA_Z_STAGE_DIM] =
        core::array::from_fn(|i| hull.total_max[GRA_OFF_Z_STAGE + i]);
    let coupled = model.is_temporal_crossbar_coupled();
    for tier in [Tier::Lite, Tier::Ultra] {
        for (tv, zv) in [(&t_min, &z_min), (&t_max, &z_max)] {
            let rep = check_corner_dynamic_stability(
                &view,
                tier,
                tv,
                zv,
                &[0.0; STAGE_TARGET_SLOTS],
                coupled,
            );
            if !rep.passed() {
                failures.push(format!(
                    "structural 3-Phase corner dynamic stability failed on {tier:?}: {:?}",
                    rep.violations.first()
                ));
                return false;
            }
        }
        match verify_extreme_corners_zero_dc_256(dbin_bytes, tier, 48_000.0) {
            Ok(zdc) if zdc.passed => {}
            Ok(zdc) => {
                failures.push(format!(
                    "structural extreme-corner zero-DC failed on {tier:?}: peak={:.3e}",
                    zdc.max_abs_dc
                ));
                return false;
            }
            Err(e) => {
                failures.push(format!(
                    "structural extreme-corner zero-DC error on {tier:?}: {e:?}"
                ));
                return false;
            }
        }
    }
    let _ = build_extreme_valid_corners(
        view.control_descriptors,
        usize::from(view.header.num_controls.get()),
    );
    check_out_of_box_clamp_and_rail_safety(proj_bytes, num_controls, failures)
}

fn check_out_of_box_clamp_and_rail_safety(
    proj_bytes: &[u8],
    num_controls: usize,
    failures: &mut Vec<String>,
) -> bool {
    if num_controls == 0 {
        return true;
    }
    let crypto = DefaultCryptoProvider::default();
    let Ok(proj_view) = DnamProjView::from_bytes(proj_bytes, &crypto) else {
        return false;
    };
    let schema = &proj_view.manifest.base.controls_schema;
    let Ok(ultra_dnam) = export_runtime_dnam(proj_bytes, Some(Tier::Ultra)) else {
        return false;
    };
    let Ok(lite_dnam) = strip_container_to_tier(&ultra_dnam, Tier::Lite) else {
        return false;
    };
    let mono_only = proj_view.manifest.base.io_config.output_mode == "mono";

    // 1. Out-of-range ±100.0 control inputs must stay finite across Ultra & Lite-stripped .dnam.
    for (tier, bytes) in [
        (Tier::Ultra, ultra_dnam.as_slice()),
        (Tier::Lite, lite_dnam.as_slice()),
    ] {
        let Ok(mut eng) = DnamEngine::<DefaultMathBackend>::from_bytes_owned(bytes, tier, 48_000)
        else {
            return false;
        };
        eng.reset_to_dc_equilibrium();
        for p in 0..num_controls {
            eng.set_control_immediate(p, if p % 2 == 0 { 100.0 } else { -100.0 });
        }
        for n in 0..64 {
            let x = 0.35 * ((n as f32) * 0.21).sin();
            let y = eng.step_frame_sona(x, -0.7 * x, mono_only);
            if !y[0].is_finite() || (!mono_only && !y[1].is_finite()) {
                failures.push(format!(
                    "structural [CLAMP-RANGE]/[CLAMP-CORNER]: ±100 control probe non-finite on {tier:?}"
                ));
                return false;
            }
        }
    }

    // 2. Verify any conditional_bounds rule ([CLAMP-CORNER]) clamps out-of-box values 0-ULP
    //    bit-identically to the audited conditional boundary.
    for (ctrl_idx, ctrl) in schema.iter().enumerate() {
        let Some(rule) = ctrl.conditional_bounds.first() else {
            continue;
        };
        let mut clamped_vec: Vec<f32> = schema
            .iter()
            .map(|c| match c.kind {
                dnam_engine::schema::ControlKind::Range => c.default.as_f64().unwrap_or(0.0) as f32,
                dnam_engine::schema::ControlKind::Switch => {
                    let def_s = c.default.as_str().unwrap_or("");
                    c.declared_options
                        .as_ref()
                        .and_then(|opts| opts.iter().position(|o| o == def_s))
                        .unwrap_or(0) as f32
                }
            })
            .collect();
        for (sw_id, opt_str) in &rule.when {
            if let Some(sw_idx) = schema.iter().position(|c| &c.id == sw_id)
                && let Some(opt_i) = schema[sw_idx]
                    .declared_options
                    .as_ref()
                    .and_then(|opts| opts.iter().position(|o| o == opt_str))
            {
                clamped_vec[sw_idx] = opt_i as f32;
            }
        }
        let safe = ctrl.safe_clamped_range.unwrap_or([-1.0, 1.0]);
        let (boundary, oob) = if let Some(hi) = rule.max {
            let b = (hi as f32).clamp(safe[0], safe[1]);
            (b, b + 0.50)
        } else if let Some(lo) = rule.min {
            let b = (lo as f32).clamp(safe[0], safe[1]);
            (b, b - 0.50)
        } else {
            continue;
        };
        let mut oob_vec = clamped_vec.clone();
        clamped_vec[ctrl_idx] = boundary;
        oob_vec[ctrl_idx] = oob;

        let mut eng_b =
            DnamEngine::<DefaultMathBackend>::from_bytes_owned(&ultra_dnam, Tier::Ultra, 48_000)
                .unwrap();
        let mut eng_o =
            DnamEngine::<DefaultMathBackend>::from_bytes_owned(&ultra_dnam, Tier::Ultra, 48_000)
                .unwrap();
        eng_b.reset_to_dc_equilibrium();
        eng_o.reset_to_dc_equilibrium();
        for (p, (&vb, &vo)) in clamped_vec.iter().zip(&oob_vec).enumerate() {
            eng_b.set_control_immediate(p, vb);
            eng_o.set_control_immediate(p, vo);
        }
        for n in 0..32 {
            let x = 0.25 * ((n as f32) * 0.29).sin();
            let yb = eng_b.step_frame_sona(x, x, mono_only);
            let yo = eng_o.step_frame_sona(x, x, mono_only);
            if yb[0].to_bits() != yo[0].to_bits()
                || (!mono_only && yb[1].to_bits() != yo[1].to_bits())
            {
                failures.push(format!(
                    "structural [CLAMP-CORNER]: out-of-box control '{}' ({oob}) failed 0-ULP clamp to boundary ({boundary})",
                    ctrl.id
                ));
                return false;
            }
        }
    }
    true
}
