//! Normative Role B masking for active `ControlBusV5Wire` `GRA` linear strip-gain (`g_strip`)
//! weights inside `v_proto_fp16[*][49..65]` and `w_rat_direct_fp16[49..65][*]`
//! (`ref[sec.watermark.tardos-code]`).

use dnam_kernels::fp16_to_f32;
use dnam_vm::control::gra::{GRA_MAX_M, GRA_Z_HEAD_DIM};

use crate::provenance::TARDOS_CASCADE_WEIGHTS;

use super::layout_7680::{
    T0_END, T0_GRA_V_PROTO_END, T0_GRA_V_PROTO_START, T0_GRA_W_RAT_START, TARDOS_FP16_SPANS,
    TARDOS_GRA_LINEAR_ROWS,
};
use super::{TardosCodebook7680, for_each_tardos_fp16_offset_up_to, read_u16_le};

/// First Role B Tardos coordinate of Arena 0 `ControlBusV5Wire::v_proto_fp16[*][49..65]` (`15 x 16 = 240`).
pub const TARDOS_GRA_V_PROTO_START: usize = T0_GRA_V_PROTO_START;
/// Exclusive end coordinate of `ControlBusV5Wire::v_proto_fp16[*][49..65]`.
pub const TARDOS_GRA_V_PROTO_END: usize = T0_GRA_V_PROTO_END;
/// First Role B Tardos coordinate of Arena 0 `ControlBusV5Wire::w_rat_direct_fp16[49..65][*]` (`16 x 16 = 256`).
pub const TARDOS_GRA_W_RAT_DIRECT_START: usize = T0_GRA_W_RAT_START;
/// Exclusive end coordinate of `ControlBusV5Wire::w_rat_direct_fp16[49..65][*]`.
pub const TARDOS_GRA_W_RAT_DIRECT_END: usize = T0_END;
/// Minimum active strip-gain weight magnitude triggering Role B Tardos masking (`>= 1e-4`).
pub const TARDOS_ACTIVE_LATENT_MASK_THRESH: f32 = 1.0e-4;

const _: () = assert!(TARDOS_FP16_SPANS[1].start_idx == TARDOS_GRA_V_PROTO_START);
const _: () = assert!(TARDOS_FP16_SPANS[15].end_idx == TARDOS_GRA_V_PROTO_END);
const _: () = assert!(TARDOS_FP16_SPANS[16].start_idx == TARDOS_GRA_W_RAT_DIRECT_START);
const _: () = assert!(TARDOS_FP16_SPANS[16].end_idx == TARDOS_GRA_W_RAT_DIRECT_END);

#[inline]
const fn is_gra_stage_target_coord(idx: usize) -> bool {
    if idx >= TARDOS_GRA_V_PROTO_START && idx < TARDOS_GRA_V_PROTO_END {
        let linear_col = (idx - TARDOS_GRA_V_PROTO_START) % TARDOS_GRA_LINEAR_ROWS;
        linear_col >= GRA_Z_HEAD_DIM
    } else if idx >= TARDOS_GRA_W_RAT_DIRECT_START && idx < TARDOS_GRA_W_RAT_DIRECT_END {
        let linear_row = (idx - TARDOS_GRA_W_RAT_DIRECT_START) / GRA_MAX_M;
        linear_row >= GRA_Z_HEAD_DIM
    } else {
        false
    }
}

/// Masks Role B coordinates belonging to active nonzero `ControlBusV5Wire` `g_strip[0..8]`
/// strip-gain weights (`|w_i| >= 1e-4` in `v_proto_fp16[*][57..65]` and
/// `w_rat_direct_fp16[57..65][*]`) post codebook generation (`chips`, `accusation_weights`, and
/// optional `envelopes`), preserving all linear readout (`w_ro_lr_f32`, `w_ro_head_fp16`),
/// `1x` `T` reflection tap gains, and `z_head[0..8]` carriers.
pub fn mask_tardos_stage_latent_active_coords(
    master_arena: &[u8],
    codebook: &mut TardosCodebook7680,
    mut envelopes: Option<&mut [f32; TARDOS_CASCADE_WEIGHTS]>,
) -> usize {
    let cb_len = codebook.chips.len().min(codebook.accusation_weights.len());
    let mut masked = 0_usize;
    for_each_tardos_fp16_offset_up_to(master_arena.len(), |idx, byte_off| {
        if !is_gra_stage_target_coord(idx) {
            return;
        }
        let w = fp16_to_f32(read_u16_le(master_arena, byte_off));
        if !w.is_finite() || w.abs() >= TARDOS_ACTIVE_LATENT_MASK_THRESH {
            let mut changed = false;
            if idx < cb_len
                && (codebook.chips[idx] != 0.0 || codebook.accusation_weights[idx] != 0.0)
            {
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
    });
    masked
}

#[cfg(test)]
mod tests {
    use dnam_kernels::f32_to_fp16;
    use dnam_vm::bin::ARENA_TIER_BYTES;

    use super::*;
    use crate::provenance::watermark::tardos::{
        apply_tardos_watermark_7680_envelopes, compute_emr_masked_tardos_envelopes,
        generate_tardos_code_7680, write_u16_le,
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
    fn test_mask_tardos_stage_latent_active_coords_protects_active_gra_stage_targets() {
        let mut master = alloc::vec![0_u8; ARENA_TIER_BYTES[3]];
        let idx_vproto_active = TARDOS_GRA_V_PROTO_START + GRA_Z_HEAD_DIM; // g_strip[0]
        let idx_vproto_zhead = TARDOS_GRA_V_PROTO_START + 3; // z_head[3]
        let idx_wrat_active = TARDOS_GRA_W_RAT_DIRECT_START + (GRA_Z_HEAD_DIM + 2) * GRA_MAX_M; // g_strip[2]
        let idx_wrat_small = TARDOS_GRA_W_RAT_DIRECT_START + (GRA_Z_HEAD_DIM + 3) * GRA_MAX_M; // below threshold
        let idx_wro_head = 200; // strip_0.w_ro_head_fp16

        let master_len = master.len();
        write_u16_le(
            &mut master,
            fp16_offset_for_idx(master_len, idx_vproto_active),
            f32_to_fp16(0.25),
        );
        write_u16_le(
            &mut master,
            fp16_offset_for_idx(master_len, idx_vproto_zhead),
            f32_to_fp16(0.5),
        );
        write_u16_le(
            &mut master,
            fp16_offset_for_idx(master_len, idx_wrat_active),
            f32_to_fp16(-0.5),
        );
        write_u16_le(
            &mut master,
            fp16_offset_for_idx(master_len, idx_wrat_small),
            f32_to_fp16(5.0e-5),
        );
        write_u16_le(
            &mut master,
            fp16_offset_for_idx(master_len, idx_wro_head),
            f32_to_fp16(0.35),
        );

        let mut cb = generate_tardos_code_7680(&[0x42; 32], "model_v5", "lic_v5");
        let gram = [1.0_f64; 256];
        let mut env = compute_emr_masked_tardos_envelopes(&gram, [1.0e-4, 1.0e-4]);
        let masked_count = mask_tardos_stage_latent_active_coords(&master, &mut cb, Some(&mut env));
        assert_eq!(masked_count, 2);

        for active in [idx_vproto_active, idx_wrat_active] {
            assert_eq!(cb.chips[active], 0.0);
            assert_eq!(cb.accusation_weights[active], 0.0);
            assert_eq!(env[active], 0.0);
        }
        for untouched in [idx_vproto_zhead, idx_wrat_small, idx_wro_head] {
            assert_ne!(cb.chips[untouched], 0.0);
            assert_ne!(cb.accusation_weights[untouched], 0.0);
            assert!(env[untouched] >= 5.0e-5);
        }

        let mut buyer = master.clone();
        apply_tardos_watermark_7680_envelopes(&mut buyer, &cb.chips, &env).unwrap();
        for protected_idx in [idx_vproto_active, idx_wrat_active] {
            let off = fp16_offset_for_idx(master.len(), protected_idx);
            assert_eq!(read_u16_le(&master, off), read_u16_le(&buyer, off));
        }
    }
}
