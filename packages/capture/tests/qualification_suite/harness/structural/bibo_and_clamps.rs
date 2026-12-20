#![forbid(unsafe_code)]
//! 3-Phase `81`-row `GRA` BIBO convex-hull audit, extreme-corner zero-DC verification, and
//! out-of-box `[CLAMP-RANGE]` / `[CLAMP-SWITCH]` / `[CLAMP-CORNER]` runtime clamping & finite-rail
//! safety verification (`ADR-0030`, `REQ-7.1`, `REQ-7.2`).

use dnam_capture::audit::build_extreme_valid_corners;
use dnam_capture::proj::{DnamProjView, export_runtime_dnam};
use dnam_engine::container::strip_container_to_tier;
use dnam_engine::provenance::DefaultCryptoProvider;
use dnam_engine::{DnamEngine, Tier};
use dnam_train::{
    MIN_DELAY_CROSSBAR_SAMP, MIN_DELAY_STANDALONE_SAMP, build_afars_physical_bases_from_view,
    decode_dnam_bin_to_v5_model, verify_extreme_corners_zero_dc_256,
};
use dnam_vm::bin::DnamBinView;
use dnam_vm::control::ControlClampDescriptor;
use dnam_vm::control::afars::audit_afars_bibo_with_bases_f32;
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
        failures.push("structural AFARS BIBO: DnamBinView parse failed".to_string());
        return false;
    };
    if !view.arena0.control_bus.is_active() {
        return check_out_of_box_clamp_and_rail_safety(proj_bytes, num_controls, failures);
    }
    let Ok(model) = decode_dnam_bin_to_v5_model(dbin_bytes) else {
        failures.push("structural AFARS BIBO: decode_dnam_bin_to_v5_model failed".to_string());
        return false;
    };
    let coupled = model.is_temporal_crossbar_coupled();
    let min_tau = if coupled {
        MIN_DELAY_CROSSBAR_SAMP as f32
    } else {
        MIN_DELAY_STANDALONE_SAMP as f32
    };
    let descs: Vec<ControlClampDescriptor> = view
        .control_descriptors
        .iter()
        .map(ControlClampDescriptor::from_wire)
        .collect();
    for tier in [Tier::Lite, Tier::Ultra] {
        let bases = build_afars_physical_bases_from_view(&view, tier, coupled);
        let rep = audit_afars_bibo_with_bases_f32(
            &view.arena0.control_bus,
            &descs,
            tier,
            min_tau,
            Some(&bases),
        );
        if !rep.is_bibo_safe {
            failures.push(format!(
                "structural AFARS cubic-Bernstein BIBO violated on {tier:?}: violating_count={}",
                rep.violating_count
            ));
            return false;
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
