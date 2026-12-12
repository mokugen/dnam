#![forbid(unsafe_code)]
//! Unified Arena 0 `ControlBusV5Wire` (`81`-row `GRA(u)`) `< 5 us` `O(P + M)` convex-hull BIBO
//! projection and `0-ULP StarCenter` contraction helpers for `[CLAMP-DYNAMIC]` and `[STAB-ZERO-DC]`
//! auditing (`dnam_capture::audit::dynamic_and_panama::contract`).

use dnam_engine::schema::DnamError;
use dnam_train::control::gra_bibo::{GraBiboProjectionBounds, project_control_bus_v5_wire_bibo};
use dnam_train::{GraParamsF64, decode_dnam_bin_to_v5_model};
use dnam_vm::bin::{Arena0LiteWire, DnamBinBuildInput, DnamBinView, encode_dnam_bin};
use dnam_vm::control::gra::{GRA_MAX_M, GRA_OUT_DELTA_DIM};

use super::map_err;

fn reencode_view_with_control_bus(
    view: &DnamBinView<'_>,
    a0: &Arena0LiteWire,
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
        switch_xfade_samples: view.runtime_meta.switch_xfade_samples.get(),
        content_hash_prefix: view.runtime_meta.content_hash_prefix,
        controls: view.control_descriptors,
        tsyn: view.tsyn_entries,
        arena0: a0,
        arena1: view.arena1,
        arena2: view.arena2,
        arena3: view.arena3,
    })
    .map_err(map_err)
}

/// Applies `< 5 us` `O(P + M)` `81`-row convex-hull BIBO projection directly to unified Arena 0
/// `ControlBusV5Wire`, preserving `0-ULP StarCenter` invariance (`V_0 == 0` and zero mutations on
/// strips, `T_dense`, `L_modal`, `T_sparse_ER`, and `Op-T` arenas).
pub(super) fn project_v5_control_bus_bibo(dnam_bin: &mut Vec<u8>) -> Result<bool, DnamError> {
    let view = DnamBinView::parse(dnam_bin).map_err(map_err)?;
    let model = decode_dnam_bin_to_v5_model(dnam_bin).map_err(map_err)?;
    let bounds = GraBiboProjectionBounds::from_v5_model(&model);
    let mut a0 = *view.arena0;
    let orig_cb = a0.control_bus;
    let rep = project_control_bus_v5_wire_bibo(
        &mut a0.control_bus,
        &bounds,
        Some(view.control_descriptors),
    )
    .map_err(map_err)?;
    let changed = rep.projected_rows > 0 || a0.control_bus != orig_cb;
    if changed {
        *dnam_bin = reencode_view_with_control_bus(&view, &a0)?;
    }
    Ok(changed)
}

/// Geometrically contracts all non-anchor (`m >= 1`) `GRA(u)` static, rational-direct, and
/// dynamic modulation rows by `scale` while keeping `V_0 == 0` (`0-ULP StarCenter`) locked.
pub(super) fn contract_all_control_excursions(
    dnam_bin: &mut Vec<u8>,
    scale: f64,
) -> Result<bool, DnamError> {
    let view = DnamBinView::parse(dnam_bin).map_err(map_err)?;
    let mut gra = GraParamsF64::from_wire(&view.arena0.control_bus).map_err(map_err)?;
    if !gra.active {
        return Ok(false);
    }
    let mut changed = false;
    for r in 0..GRA_OUT_DELTA_DIM {
        for m in 1..GRA_MAX_M {
            let v = gra.mat.v_proto[m][r];
            if v != 0.0 || !v.is_finite() {
                gra.mat.v_proto[m][r] = if v.is_finite() { v * scale } else { 0.0 };
                changed = true;
            }
        }
        if gra.has_rat_direct {
            for m in 0..GRA_MAX_M {
                let v = gra.mat.w_rat_direct[r][m];
                if v != 0.0 || !v.is_finite() {
                    gra.mat.w_rat_direct[r][m] = if v.is_finite() { v * scale } else { 0.0 };
                    changed = true;
                }
            }
        }
        for c in 0..8 {
            let v = gra.mat.dyn_gate.dyn_to_out[r][c];
            if v != 0.0 || !v.is_finite() {
                gra.mat.dyn_gate.dyn_to_out[r][c] = if v.is_finite() { v * scale } else { 0.0 };
                changed = true;
            }
        }
        for c in 0..4 {
            let v = gra.mat.dyn_gate.dyn_to_out_lfo_ext[r][c];
            if v != 0.0 || !v.is_finite() {
                gra.mat.dyn_gate.dyn_to_out_lfo_ext[r][c] =
                    if v.is_finite() { v * scale } else { 0.0 };
                changed = true;
            }
        }
    }
    gra.enforce_anchor_invariant();
    if changed {
        let mut a0 = *view.arena0;
        a0.control_bus = gra.to_wire().map_err(map_err)?;
        *dnam_bin = reencode_view_with_control_bus(&view, &a0)?;
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_train::{SonaV5ModelF64, encode_v5_model_to_dnam_bin};
    use dnam_vm::Tier;
    use dnam_vm::control::ControlClampDescriptor;

    #[test]
    fn test_contract_excursions_and_bibo_projection_branches() {
        let mut d = ControlClampDescriptor::empty();
        d.ctrl_kind = 0;
        d.lobatto_degree = 3;
        d.safe_min_base = 0.0;
        d.safe_max_base = 1.0;

        // Inactive ControlBus returns Ok(false) on both projection and contraction.
        let mut model = SonaV5ModelF64::new(48_000.0);
        model.controls = vec![d.to_wire()];
        let mut dbin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).unwrap();
        assert!(!contract_all_control_excursions(&mut dbin, 0.5).unwrap());
        assert!(!project_v5_control_bus_bibo(&mut dbin).unwrap());

        // Active GRA with static, rat_direct, dyn_to_out, and lfo_ext weights contracts by 0.5
        // while keeping V_0 (StarCenter anchor) strictly 0.0.
        let mut gra = GraParamsF64::zeros(1);
        gra.active = true;
        gra.has_rat_direct = true;
        gra.mat.w_in[0][0] = 1.0;
        gra.mat.w_g[0][0] = 1.0;
        gra.mat.w_v[0][0] = 1.0;
        gra.mat.w_o[0][0] = 1.0;
        gra.mat.w_num[1][0] = 1.0;
        gra.mat.v_proto[1][0] = 0.8;
        gra.mat.w_rat_direct[0][1] = 0.6;
        gra.mat.dyn_gate.dyn_to_out[0][0] = 0.4;
        gra.mat.dyn_gate.dyn_to_out_lfo_ext[0][0] = 0.2;
        *model.control_bus = gra.to_wire().unwrap();
        let mut active_bin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).unwrap();

        assert!(contract_all_control_excursions(&mut active_bin, 0.5).unwrap());
        let after =
            GraParamsF64::from_wire(&DnamBinView::parse(&active_bin).unwrap().arena0.control_bus)
                .unwrap();
        assert_eq!(after.mat.v_proto[0][0], 0.0);
        assert!((after.mat.v_proto[1][0] - 0.4).abs() < 1.0e-2);
        assert!((after.mat.w_rat_direct[0][1] - 0.3).abs() < 1.0e-2);
        assert!((after.mat.dyn_gate.dyn_to_out[0][0] - 0.2).abs() < 1.0e-2);
        assert!((after.mat.dyn_gate.dyn_to_out_lfo_ext[0][0] - 0.1).abs() < 1.0e-2);

        // Contracting to 0.0 zeroes all rows cleanly so a subsequent pass returns false.
        assert!(contract_all_control_excursions(&mut active_bin, 0.0).unwrap());
        assert!(!contract_all_control_excursions(&mut active_bin, 0.5).unwrap());
    }
}
