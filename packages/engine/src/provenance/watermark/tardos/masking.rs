//! Normative Role B masking for fixed-offset Arena 0 `ControlBusAfarsV5Wire` dense `z_head[0..8]`
//! Tardos coordinates (`k == anchor_knot_idx`, inactive curves/knots, inactive switches, inactive
//! cliques/octants, and inactive `dyn_z_head[0]`, `ref[sec.watermark.tardos-code]`).

use dnam_vm::bin::{
    AFARS_MAX_KNOTS, AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind,
    Arena0LiteWire, ControlBusAfarsV5Wire,
};
use zerocopy::FromBytes;

use crate::provenance::TARDOS_CASCADE_WEIGHTS;

use super::TardosCodebook7680;
use super::layout_7680::{
    AFARS_TARDOS_CLIQUE_OCTS, T0_AFARS_CLIQUE_Z_HEAD_END, T0_AFARS_CLIQUE_Z_HEAD_START,
    T0_AFARS_CURVE1D_Z_HEAD_END, T0_AFARS_CURVE1D_Z_HEAD_START, T0_AFARS_DYN_Z_HEAD_START,
    T0_AFARS_SW_Z_HEAD_END, T0_AFARS_SW_Z_HEAD_START, T0_END, TARDOS_FP16_SPANS,
};

/// First Role B Tardos coordinate of Arena 0 `ControlBusAfarsV5Wire::sw_z_head_fp16[0..8]` (`64`).
pub const TARDOS_AFARS_SW_Z_HEAD_START: usize = T0_AFARS_SW_Z_HEAD_START;
/// Exclusive end coordinate of `ControlBusAfarsV5Wire::sw_z_head_fp16[0..8]`.
pub const TARDOS_AFARS_SW_Z_HEAD_END: usize = T0_AFARS_SW_Z_HEAD_END;
/// First Role B Tardos coordinate of Arena 0 `ControlBusAfarsV5Wire::curve1d_z_head_fp16[0..9][0..5]` (`360`).
pub const TARDOS_AFARS_CURVE1D_Z_HEAD_START: usize = T0_AFARS_CURVE1D_Z_HEAD_START;
/// Exclusive end coordinate of `ControlBusAfarsV5Wire::curve1d_z_head_fp16[0..9][0..5]`.
pub const TARDOS_AFARS_CURVE1D_Z_HEAD_END: usize = T0_AFARS_CURVE1D_Z_HEAD_END;
/// First Role B Tardos coordinate of Arena 0 `ControlBusAfarsV5Wire::clique_z_head_fp16[0..2][0..4]` (`64`).
pub const TARDOS_AFARS_CLIQUE_Z_HEAD_START: usize = T0_AFARS_CLIQUE_Z_HEAD_START;
/// Exclusive end coordinate of `ControlBusAfarsV5Wire::clique_z_head_fp16[0..2][0..4]`.
pub const TARDOS_AFARS_CLIQUE_Z_HEAD_END: usize = T0_AFARS_CLIQUE_Z_HEAD_END;
/// First Role B Tardos coordinate of Arena 0 `ControlBusAfarsV5Wire::dyn_z_head_fp16[0]` (`8`).
pub const TARDOS_AFARS_DYN_Z_HEAD_START: usize = T0_AFARS_DYN_Z_HEAD_START;
/// Exclusive end coordinate of `ControlBusAfarsV5Wire::dyn_z_head_fp16[0]`.
pub const TARDOS_AFARS_DYN_Z_HEAD_END: usize = T0_END;
/// Magnitude threshold constant retained for perceptual Role B masking policy (`1e-4`).
pub const TARDOS_ACTIVE_LATENT_MASK_THRESH: f32 = 1.0e-4;

const _: () = assert!(TARDOS_FP16_SPANS[1].start_idx == TARDOS_AFARS_SW_Z_HEAD_START);
const _: () = assert!(TARDOS_FP16_SPANS[1].end_idx == TARDOS_AFARS_SW_Z_HEAD_END);
const _: () = assert!(TARDOS_FP16_SPANS[2].start_idx == TARDOS_AFARS_CURVE1D_Z_HEAD_START);
const _: () = assert!(TARDOS_FP16_SPANS[10].end_idx == TARDOS_AFARS_CURVE1D_Z_HEAD_END);
const _: () = assert!(TARDOS_FP16_SPANS[11].start_idx == TARDOS_AFARS_CLIQUE_Z_HEAD_START);
const _: () = assert!(TARDOS_FP16_SPANS[12].end_idx == TARDOS_AFARS_CLIQUE_Z_HEAD_END);
const _: () = assert!(TARDOS_FP16_SPANS[13].start_idx == TARDOS_AFARS_DYN_Z_HEAD_START);
const _: () = assert!(TARDOS_FP16_SPANS[13].end_idx == TARDOS_AFARS_DYN_Z_HEAD_END);

#[inline]
fn dyn_ch0_is_active(cb: &ControlBusAfarsV5Wire) -> bool {
    if (cb.hdr.lfo_active_mask & 0x01) == 0 {
        return false;
    }
    if (cb.hdr.dyn_gate_base_fp16[0].get() & 0x7FFF) != 0 {
        return true;
    }
    let n_targets = usize::from(cb.hdr.num_targets).min(AFARS_MAX_TARGETS);
    for slot in 0..n_targets {
        if matches!(
            AfarsTargetId(cb.target_ids[slot].get()).decode(),
            Some(AfarsTargetKind::DynGateCh { ch: 0 })
        ) {
            return true;
        }
    }
    false
}

/// Returns `true` iff Role B coordinate `idx` inside `[TARDOS_AFARS_SW_Z_HEAD_START..T0_END)`
/// must be masked (`c_i = 0.0`, `A_{ji} = 0.0`) so Tardos never perturbs `k == anchor_knot_idx`,
/// inactive curves/switches/cliques/dyn rows, or `0`-MAC idle execution at `DefaultOrigin`.
#[inline]
pub(crate) fn should_mask_afars_z_head_coord(cb: &ControlBusAfarsV5Wire, idx: usize) -> bool {
    if !(TARDOS_AFARS_SW_Z_HEAD_START..TARDOS_AFARS_DYN_Z_HEAD_END).contains(&idx) {
        return false;
    }
    if !cb.is_active() {
        return true;
    }
    if idx < TARDOS_AFARS_SW_Z_HEAD_END {
        let row = (idx - TARDOS_AFARS_SW_Z_HEAD_START) / AFARS_Z_HEAD_DIM;
        row >= usize::from(cb.hdr.num_sw_rows) || cb.sw_rows[row].match_mask.get() == 0
    } else if idx < TARDOS_AFARS_CURVE1D_Z_HEAD_END {
        let rel = idx - TARDOS_AFARS_CURVE1D_Z_HEAD_START;
        let curve = rel / (AFARS_MAX_KNOTS * AFARS_Z_HEAD_DIM);
        let knot = (rel % (AFARS_MAX_KNOTS * AFARS_Z_HEAD_DIM)) / AFARS_Z_HEAD_DIM;
        if curve >= usize::from(cb.hdr.num_curves_1d) {
            return true;
        }
        let hdr = &cb.curves_1d[curve];
        let k_cnt = usize::from(hdr.num_knots);
        k_cnt == 0 || knot >= k_cnt || knot == usize::from(hdr.anchor_idx)
    } else if idx < TARDOS_AFARS_CLIQUE_Z_HEAD_END {
        let rel = idx - TARDOS_AFARS_CLIQUE_Z_HEAD_START;
        let clique = rel / (AFARS_TARDOS_CLIQUE_OCTS * AFARS_Z_HEAD_DIM);
        let oct = (rel % (AFARS_TARDOS_CLIQUE_OCTS * AFARS_Z_HEAD_DIM)) / AFARS_Z_HEAD_DIM;
        if clique >= usize::from(cb.hdr.num_cliques) {
            return true;
        }
        let arity = usize::from(cb.cliques[clique].arity);
        arity == 0 || arity > 3 || oct >= (1_usize << arity)
    } else {
        !dyn_ch0_is_active(cb)
    }
}

/// Masks `AFARS` dense `z_head` Role B coordinates belonging to `k == anchor_knot_idx`, inactive
/// curves/knots, inactive switches, inactive cliques, or inactive `dyn_z_head[0]` post codebook
/// generation (`chips`, `accusation_weights`, and optional `envelopes`), ensuring `0`-MAC idle
/// execution at `DefaultOrigin` (`default_pose` `(s_0, u_0)`) and `ControlBusAfarsV5Wire::validate()` are never perturbed
/// (`ref[sec.watermark.tardos-code]`).
pub fn mask_tardos_afars_z_head_inactive_coords(
    master_arena: &[u8],
    codebook: &mut TardosCodebook7680,
    mut envelopes: Option<&mut [f32; TARDOS_CASCADE_WEIGHTS]>,
) -> usize {
    let Ok((a0, _)) = Arena0LiteWire::ref_from_prefix(master_arena) else {
        return 0;
    };
    let cb = &a0.control_bus;
    let cb_len = codebook.chips.len().min(codebook.accusation_weights.len());
    let mut masked = 0_usize;
    for idx in TARDOS_AFARS_SW_Z_HEAD_START..TARDOS_AFARS_DYN_Z_HEAD_END {
        if !should_mask_afars_z_head_coord(cb, idx) {
            continue;
        }
        let mut changed = false;
        if idx < cb_len && (codebook.chips[idx] != 0.0 || codebook.accusation_weights[idx] != 0.0) {
            codebook.chips[idx] = 0.0;
            codebook.accusation_weights[idx] = 0.0;
            changed = true;
        }
        if let Some(env) = envelopes.as_deref_mut()
            && idx < env.len()
            && env[idx] != 0.0
        {
            env[idx] = 0.0;
            changed = true;
        }
        if changed {
            masked += 1;
        }
    }
    masked
}

/// Normative alias forwarding to [`mask_tardos_afars_z_head_inactive_coords`] (`ref[sec.watermark.tardos-code]`).
#[inline]
pub fn mask_tardos_stage_latent_active_coords(
    master_arena: &[u8],
    codebook: &mut TardosCodebook7680,
    envelopes: Option<&mut [f32; TARDOS_CASCADE_WEIGHTS]>,
) -> usize {
    mask_tardos_afars_z_head_inactive_coords(master_arena, codebook, envelopes)
}

#[cfg(test)]
mod tests {
    use dnam_kernels::f32_to_fp16;
    use dnam_vm::bin::{Arena0LiteWire, ControlBusAfarsV5Wire};
    use zerocopy::IntoBytes;
    use zerocopy::byteorder::little_endian::U16;

    use super::*;
    use crate::provenance::watermark::tardos::{
        apply_tardos_watermark_7680_envelopes, compute_emr_masked_tardos_envelopes,
        for_each_tardos_fp16_offset_up_to, generate_tardos_code_7680, read_u16_le,
    };

    fn fp16_offset_for_idx(arena_len: usize, target_idx: usize) -> usize {
        let mut found = None;
        for_each_tardos_fp16_offset_up_to(arena_len, |idx, off| {
            if idx == target_idx {
                found = Some(off);
            }
        });
        found.expect("target index present in arena tier")
    }

    #[test]
    fn test_mask_tardos_afars_z_head_protects_anchor_knots_and_inactive_entries() {
        let mut a0 = Arena0LiteWire::default_v5();
        let cb = &mut a0.control_bus;
        *cb = ControlBusAfarsV5Wire::active_empty();
        cb.hdr.switch_ctrl_mask = U16::new(1 << 2);
        cb.hdr.num_sw_rows = 1;
        cb.sw_rows[0].match_mask = U16::new(1 << 2);
        cb.sw_rows[0].match_opts[2] = 1;
        cb.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
            0,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.0, 1.0],
            None,
            0,
            0,
        )
        .unwrap();
        cb.hdr.num_curves_1d = 1;
        cb.cliques[0] = ControlBusAfarsV5Wire::build_clique_header(
            &[0, 1],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[1.0, 1.0],
            None,
            0,
            0,
        )
        .unwrap();
        cb.hdr.num_cliques = 1;
        cb.hdr.lfo_active_mask = 0x01;
        cb.hdr.dyn_gate_base_fp16[0] = U16::new(f32_to_fp16(1.0));
        cb.validate().unwrap();

        let master = a0.as_bytes().to_vec();
        let idx_sw0_active = TARDOS_AFARS_SW_Z_HEAD_START + 2;
        let idx_sw1_inactive = TARDOS_AFARS_SW_Z_HEAD_START + AFARS_Z_HEAD_DIM;
        let idx_c0_k0_active = TARDOS_AFARS_CURVE1D_Z_HEAD_START + 3;
        let idx_c0_anchor = TARDOS_AFARS_CURVE1D_Z_HEAD_START + AFARS_Z_HEAD_DIM + 1;
        let idx_c0_k3_inactive = TARDOS_AFARS_CURVE1D_Z_HEAD_START + 3 * AFARS_Z_HEAD_DIM;
        let idx_c1_inactive = TARDOS_AFARS_CURVE1D_Z_HEAD_START + 5 * AFARS_Z_HEAD_DIM;
        let idx_cl0_active = TARDOS_AFARS_CLIQUE_Z_HEAD_START + 5;
        let idx_cl1_inactive = TARDOS_AFARS_CLIQUE_Z_HEAD_START + 4 * AFARS_Z_HEAD_DIM;
        let idx_dyn0_active = TARDOS_AFARS_DYN_Z_HEAD_START + 4;
        let idx_wro_head = 200;

        let mut code = generate_tardos_code_7680(&[0x42; 32], "model_v5", "lic_v5");
        let gram = [1.0_f64; 256];
        let mut env = compute_emr_masked_tardos_envelopes(&gram, [1.0e-4, 1.0e-4]);
        let masked_count =
            mask_tardos_stage_latent_active_coords(&master, &mut code, Some(&mut env));
        // 496 total AFARS coords - (8 sw0 + 16 curve0 non-anchor + 32 clique0 + 8 dyn0) = 432 masked.
        assert_eq!(masked_count, 496 - 64);

        for masked_idx in [
            idx_sw1_inactive,
            idx_c0_anchor,
            idx_c0_k3_inactive,
            idx_c1_inactive,
            idx_cl1_inactive,
        ] {
            assert_eq!(code.chips[masked_idx], 0.0);
            assert_eq!(code.accusation_weights[masked_idx], 0.0);
            assert_eq!(env[masked_idx], 0.0);
        }
        for active_idx in [
            idx_sw0_active,
            idx_c0_k0_active,
            idx_cl0_active,
            idx_dyn0_active,
            idx_wro_head,
        ] {
            assert_ne!(code.chips[active_idx], 0.0);
            assert_ne!(code.accusation_weights[active_idx], 0.0);
            assert!(env[active_idx] >= 5.0e-5);
        }

        // Embedding with the masked codebook leaves anchor knot bit-identical 0.0 so validate() passes.
        let mut buyer = master.clone();
        apply_tardos_watermark_7680_envelopes(&mut buyer, &code.chips, &env).unwrap();
        let (buyer_a0, _) = Arena0LiteWire::ref_from_prefix(&buyer).unwrap();
        assert!(buyer_a0.control_bus.validate().is_ok());
        for protected_idx in [
            idx_sw1_inactive,
            idx_c0_anchor,
            idx_c1_inactive,
            idx_cl1_inactive,
        ] {
            let off = fp16_offset_for_idx(master.len(), protected_idx);
            assert_eq!(read_u16_le(&master, off), read_u16_le(&buyer, off));
        }

        // Inactive AFARS masks all 496 AFARS coords cleanly.
        let inactive = Arena0LiteWire::default_v5();
        let mut code_inact = generate_tardos_code_7680(&[0x42; 32], "model_v5", "lic_inact");
        assert_eq!(
            mask_tardos_afars_z_head_inactive_coords(inactive.as_bytes(), &mut code_inact, None),
            496
        );
    }
}
