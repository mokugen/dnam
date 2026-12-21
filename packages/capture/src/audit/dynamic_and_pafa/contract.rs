#![forbid(unsafe_code)]
//! Unified Arena 0 `ControlBusAfarsV5Wire` `< 1.5 µs` cubic-Bernstein convex-box BIBO projection
//! and `0-ULP DefaultOrigin` contraction helpers for `[CLAMP-DYNAMIC]` and `[STAB-ZERO-DC]` auditing
//! (`dnam_capture::audit::dynamic_and_pafa::contract`).

use dnam_engine::schema::DnamError;
use dnam_train::{
    MIN_DELAY_CROSSBAR_SAMP, MIN_DELAY_STANDALONE_SAMP, build_afars_physical_bases_from_model,
    decode_dnam_bin_to_v5_model, project_afars_wire_bibo_in_place,
};
use dnam_vm::bin::{
    AFARS_CURVE1D_Z_HEAD_COUNT, AFARS_DYN_CHANNELS, AFARS_MAX_KNOTS, AFARS_MAX_TARGETS,
    AFARS_Z_HEAD_DIM, Arena0LiteWire, DnamBinBuildInput, DnamBinView, encode_dnam_bin,
};
use dnam_vm::math::{f32_to_fp16, fp16_to_f32};
use zerocopy::byteorder::little_endian::U16;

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

#[inline]
fn scale_fp16_slot(slot: &mut U16, scale: f32) -> bool {
    let raw = slot.get();
    if (raw & 0x7FFF) == 0 {
        return false;
    }
    let val = fp16_to_f32(raw);
    let next = if val.is_finite() { val * scale } else { 0.0 };
    let next_bits = f32_to_fp16(next);
    if next_bits != raw {
        *slot = U16::new(next_bits);
        true
    } else {
        false
    }
}

/// Applies `< 1.5 µs` cubic-Bernstein convex-box BIBO projection directly to unified Arena 0
/// `ControlBusAfarsV5Wire`, preserving `0-ULP DefaultOrigin` invariance (`AFARS(s_0, u_0) === 0`
/// and zero mutations on strips, `1x` `T` reflections, and `Op-T` arenas).
pub(super) fn project_v5_control_bus_bibo(dnam_bin: &mut Vec<u8>) -> Result<bool, DnamError> {
    let view = DnamBinView::parse(dnam_bin).map_err(map_err)?;
    if !view.arena0.control_bus.is_active() {
        return Ok(false);
    }
    let model = decode_dnam_bin_to_v5_model(dnam_bin).map_err(map_err)?;
    let bases = build_afars_physical_bases_from_model(&model);
    let min_tau = if model.is_temporal_crossbar_coupled() {
        MIN_DELAY_CROSSBAR_SAMP as f32
    } else {
        MIN_DELAY_STANDALONE_SAMP as f32
    };
    let mut a0 = *view.arena0;
    let orig_cb = a0.control_bus;
    let rep = project_afars_wire_bibo_in_place(
        &mut a0.control_bus,
        view.control_descriptors,
        view.retained_tier,
        min_tau,
        Some(&bases),
    )
    .map_err(map_err)?;
    let changed = rep.projected_targets > 0 || a0.control_bus != orig_cb;
    if changed {
        *dnam_bin = reencode_view_with_control_bus(&view, &a0)?;
    }
    Ok(changed)
}

/// Geometrically contracts all non-anchor `AFARS` Levels 1–4 coefficients by `scale` while
/// keeping `AFARS(s_0, u_0) === 0` (`y_knots[anchor_idx] === 0`) locked at `0-ULP`.
pub(super) fn contract_all_control_excursions(
    dnam_bin: &mut Vec<u8>,
    scale: f64,
) -> Result<bool, DnamError> {
    let view = DnamBinView::parse(dnam_bin).map_err(map_err)?;
    if !view.arena0.control_bus.is_active() {
        return Ok(false);
    }
    let sc = scale.clamp(0.0, 1.0) as f32;
    let mut a0 = *view.arena0;
    let cb = &mut a0.control_bus;
    let mut changed = false;

    let n_sw = usize::from(cb.hdr.num_sw_rows).min(cb.sw_rows.len());
    let n_targets = usize::from(cb.hdr.num_targets).min(AFARS_MAX_TARGETS);
    for r in 0..n_sw {
        for slot in 0..n_targets {
            changed |= scale_fp16_slot(&mut cb.sw_rows[r].deltas_fp16[slot], sc);
        }
        for m in 0..AFARS_Z_HEAD_DIM {
            changed |= scale_fp16_slot(&mut cb.sw_z_head_fp16[r][m], sc);
        }
    }

    let n_terms = usize::from(cb.hdr.num_terms_1d).min(cb.terms_1d.len());
    for t in 0..n_terms {
        let c_idx = usize::from(cb.terms_1d[t].curve_idx);
        let a_idx = cb
            .curves_1d
            .get(c_idx)
            .map_or(AFARS_MAX_KNOTS, |ch| usize::from(ch.anchor_idx));
        for k in 0..AFARS_MAX_KNOTS {
            if k != a_idx {
                changed |= scale_fp16_slot(&mut cb.terms_1d[t].y_knots_fp16[k], sc);
            } else {
                cb.terms_1d[t].y_knots_fp16[k] = U16::new(0);
            }
            changed |= scale_fp16_slot(&mut cb.terms_1d[t].s_knots_fp16[k], sc);
        }
    }

    let n_curves = usize::from(cb.hdr.num_curves_1d).min(AFARS_CURVE1D_Z_HEAD_COUNT);
    for c in 0..n_curves {
        let a_idx = usize::from(cb.curves_1d[c].anchor_idx);
        for k in 0..AFARS_MAX_KNOTS {
            for m in 0..AFARS_Z_HEAD_DIM {
                if k != a_idx {
                    changed |= scale_fp16_slot(&mut cb.curve1d_z_head_fp16[c][k][m], sc);
                } else {
                    cb.curve1d_z_head_fp16[c][k][m] = U16::new(0);
                }
                changed |=
                    scale_fp16_slot(&mut cb.curve1d_z_head_fp16[c][AFARS_MAX_KNOTS + k][m], sc);
            }
        }
    }

    let n_cterms = usize::from(cb.hdr.num_clique_terms).min(cb.clique_terms.len());
    for t in 0..n_cterms {
        for oct in 0..8 {
            changed |= scale_fp16_slot(&mut cb.clique_terms[t].coeffs_fp16[oct], sc);
        }
    }
    let n_cliques = usize::from(cb.hdr.num_cliques).min(cb.cliques.len());
    for c in 0..n_cliques {
        for oct in 0..8 {
            for m in 0..AFARS_Z_HEAD_DIM {
                changed |= scale_fp16_slot(&mut cb.clique_z_head_fp16[c][oct][m], sc);
            }
        }
    }

    let n_dyn = usize::from(cb.hdr.num_dyn_terms).min(cb.dyn_terms.len());
    for e in 0..n_dyn {
        changed |= scale_fp16_slot(&mut cb.dyn_terms[e].weight_fp16, sc);
    }
    for ch in 0..AFARS_DYN_CHANNELS {
        for m in 0..AFARS_Z_HEAD_DIM {
            changed |= scale_fp16_slot(&mut cb.dyn_z_head_fp16[ch][m], sc);
        }
    }

    if changed {
        *dnam_bin = reencode_view_with_control_bus(&view, &a0)?;
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_train::{SonaV5ModelF64, encode_v5_model_to_dnam_bin};
    use dnam_vm::Tier;
    use dnam_vm::bin::{
        AfarsDynTermWire, AfarsSpline1DTermWire, AfarsTargetId, AfarsTargetKind,
        ControlBusAfarsV5Wire, StripLParam,
    };
    use dnam_vm::control::ControlClampDescriptor;
    use zerocopy::FromZeros;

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

        // Active AFARS with 1D spline and dynamic term contracts by 0.5 while keeping anchor 0.0.
        let mut cb = ControlBusAfarsV5Wire::active_empty();
        let tid = AfarsTargetId::encode(AfarsTargetKind::StripL {
            strip: 0,
            stage: 4,
            lane: 0,
            param: StripLParam::Log2Fc,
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
        let mut t0 = AfarsSpline1DTermWire::new_zeroed();
        t0.target_slot = 0;
        t0.curve_idx = 0;
        t0.y_knots_fp16[0] = U16::new(f32_to_fp16(-0.8));
        t0.y_knots_fp16[1] = U16::new(0);
        t0.y_knots_fp16[2] = U16::new(f32_to_fp16(0.8));
        cb.terms_1d[0] = t0;
        cb.hdr.num_dyn_terms = 1;
        cb.dyn_terms[0] = AfarsDynTermWire {
            target_slot: 0,
            dyn_ch: 0,
            weight_fp16: U16::new(f32_to_fp16(0.4)),
        };
        *model.control_bus = cb;
        let mut active_bin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).unwrap();

        assert!(contract_all_control_excursions(&mut active_bin, 0.5).unwrap());
        let after = DnamBinView::parse(&active_bin).unwrap().arena0.control_bus;
        assert_eq!(after.terms_1d[0].y_knots_fp16[1].get(), 0);
        assert!((fp16_to_f32(after.terms_1d[0].y_knots_fp16[2].get()) - 0.4).abs() < 1.0e-2);
        assert!((fp16_to_f32(after.dyn_terms[0].weight_fp16.get()) - 0.2).abs() < 1.0e-2);

        // Contracting to 0.0 zeroes all rows cleanly so a subsequent pass returns false.
        assert!(contract_all_control_excursions(&mut active_bin, 0.0).unwrap());
        assert!(!contract_all_control_excursions(&mut active_bin, 0.5).unwrap());
    }
}
