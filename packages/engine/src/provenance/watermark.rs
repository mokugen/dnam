//! 3-Layer Buyer Watermarking (`Test 8H`: Layer 1 Live-Carrier Two-Seed Arcsine Tardos,
//! Layer 2 `0.000000 ULP` Signed-Permutation & Intra-Tier Strip-Permutation Buyer Gauge +
//! Continuous `SO(4)`/`SO(8)` Buyer Gauge + Post-`S_3` `[L_4, L_5]` Modal Pole-Angle Phase Coding)
//! & Prefix-Composable `4 × 56-D = 224-D` Structural Hash.

use core::mem::{offset_of, size_of};

use crate::schema::DnamError;
use dnam_kernels::{
    SONA_V5_FEATURES_PER_STRIP, SONA_V5_L4_READOUT_OFFSET, SONA_V5_L5_READOUT_OFFSET, f32_to_fp16,
    fp16_to_f32,
};
use dnam_vm::bin::{
    AFARS_Z_HEAD_DIM, ARENA_TIER_BYTES, Arena0LiteWire, SONA_V5_STRIP_WIRE_BYTES, STRIP_BASES,
    STRIP_POST_S3_MODAL_BIQUADS, SonaV5AtomicStripWire, StripLStageWire,
};
use zerocopy::FromBytes;
use zerocopy::byteorder::little_endian::{F32, U16};

const ARENA_LITE_BYTES: usize = ARENA_TIER_BYTES[0];
const ARENA_FULL_BYTES: usize = ARENA_TIER_BYTES[1];
const ARENA_PRO_BYTES: usize = ARENA_TIER_BYTES[2];
const ARENA_ULTRA_BYTES: usize = ARENA_TIER_BYTES[3];

pub(crate) mod phase;
pub(crate) mod sona_gauge;
pub(crate) mod tardos;

pub use dnam_vm::bin::T_REFL_BASES as STAGE3_EARLY_FIR_BASES;

const STRIP_L4_OFFSET_IN_STRIP: usize =
    offset_of!(SonaV5AtomicStripWire, stages_l) + 4 * size_of::<StripLStageWire>();

/// Byte offset of the first post-`S_3` `L_4` [`StripLStageWire`] block in each tier (`Lite..Ultra`).
pub const STAGE3_KAUTZ_BASES: [usize; 4] = [
    STRIP_BASES[0] + STRIP_L4_OFFSET_IN_STRIP,
    STRIP_BASES[1] + STRIP_L4_OFFSET_IN_STRIP,
    STRIP_BASES[2] + STRIP_L4_OFFSET_IN_STRIP,
    STRIP_BASES[3] + STRIP_L4_OFFSET_IN_STRIP,
];

/// Added 4-lane post-`S_3` `[L_4, L_5]` modal [`StripLStageWire`] blocks per tier (`[2, 2, 4, 8]`
/// across `[1, 1, 2, 4]` added strips = `[8, 8, 16, 32]` added / `64` cumulative modal biquads).
pub const STAGE3_KAUTZ_BLOCKS_PER_TIER: [usize; 4] = [2, 2, 4, 8];

/// Cumulative post-`S_3` `[L_4, L_5]` modal biquad channel start index across `Lite..Ultra`.
pub const STAGE3_KAUTZ_TIER_CHANNEL_BASE: [usize; 4] = [0, 8, 16, 32];

pub use phase::{
    PHASE_CODING_MAX_RAD, apply_phase_coding_watermark, score_phase_coding_arena,
    score_phase_coding_blackbox,
};
pub use sona_gauge::{
    SONA_SIGN_LANES_PER_TIER, SONA_TOTAL_LANES, apply_sona_intra_tier_strip_permutation_gauge,
    apply_sona_sign_gauge_watermark, apply_sona_signed_permutation_gauge,
    derive_sona_intra_tier_strip_perm, derive_sona_sign_gauge_40, derive_sona_sign_gauge_128,
    derive_sona_strip_pair_perm_8,
};
#[cfg(feature = "crypto")]
pub use tardos::reframe_buyer_dau2_container_with_dbin;
pub use tardos::{
    TARDOS_ACTIVE_COORDS, TARDOS_ACTIVE_LATENT_MASK_THRESH, TARDOS_AFARS_CLIQUE_Z_HEAD_END,
    TARDOS_AFARS_CLIQUE_Z_HEAD_START, TARDOS_AFARS_CURVE1D_Z_HEAD_END,
    TARDOS_AFARS_CURVE1D_Z_HEAD_START, TARDOS_AFARS_DYN_Z_HEAD_END, TARDOS_AFARS_DYN_Z_HEAD_START,
    TARDOS_AFARS_SW_Z_HEAD_END, TARDOS_AFARS_SW_Z_HEAD_START, TARDOS_CASCADE_RANGES,
    TARDOS_W_READOUT_FP16_RANGES, TardosCodebook7680, apply_cascade_head_gauge,
    apply_tardos_w_readout_fp16, apply_tardos_watermark_7680,
    apply_tardos_watermark_7680_envelopes, compute_emr_masked_tardos_envelopes,
    for_each_tardos_f32_offset_up_to, for_each_tardos_fp16_offset_up_to, fp16_ulp,
    generate_tardos_code_7680, generate_tardos_codebook_7680, is_role_a_cascade_index,
    mask_tardos_afars_z_head_inactive_coords, mask_tardos_stage_latent_active_coords,
    reframe_buyer_container_with_dbin, role_b_head_slot_for_index, score_tardos_w_readout_fp16,
    score_tardos_watermark_7680, score_tardos_watermark_7680_with_buyer_gauge,
    score_tardos_watermark_7680_with_so8_gauge,
};

pub use super::fingerprint::{extract_structural_hash_224d, structural_cosine_similarity};

const STRIPS_PER_TIER_CUMULATIVE: [usize; 4] = [1, 2, 4, 8];

/// Exact byte offsets of all `8` `SonaV5AtomicStripWire` strips (`0..8`) across `Arena 0..3`.
pub(crate) const STRIP_WIRE_OFFSETS_8: [usize; 8] = [
    STRIP_BASES[0],
    STRIP_BASES[1],
    STRIP_BASES[2],
    STRIP_BASES[2] + SONA_V5_STRIP_WIRE_BYTES,
    STRIP_BASES[3],
    STRIP_BASES[3] + SONA_V5_STRIP_WIRE_BYTES,
    STRIP_BASES[3] + 2 * SONA_V5_STRIP_WIRE_BYTES,
    STRIP_BASES[3] + 3 * SONA_V5_STRIP_WIRE_BYTES,
];

#[inline]
pub(crate) const fn max_tiers_for_arena_len(arena_len: usize) -> usize {
    if arena_len >= ARENA_ULTRA_BYTES {
        4
    } else if arena_len >= ARENA_PRO_BYTES {
        3
    } else if arena_len >= ARENA_FULL_BYTES {
        2
    } else if arena_len >= ARENA_LITE_BYTES {
        1
    } else {
        0
    }
}

/// Returns the byte offset of the `40 B` post-`S_3` [`StripLStageWire`] block (`L_4` when
/// `block_idx & 1 == 0`, `L_5` when `block_idx & 1 == 1`) for `(tier, block_idx)`.
#[inline]
pub const fn kautz_soa_byte_offset(tier: usize, block_idx: usize) -> usize {
    let t = if tier < 4 { tier } else { 3 };
    let strip_in_tier = block_idx >> 1;
    let stage_in_post_s3 = block_idx & 1;
    STRIP_BASES[t]
        + strip_in_tier * SONA_V5_STRIP_WIRE_BYTES
        + STRIP_L4_OFFSET_IN_STRIP
        + stage_in_post_s3 * size_of::<StripLStageWire>()
}

#[inline]
pub(crate) const fn post_s3_mode_for_feature(feat: usize) -> Option<usize> {
    if feat < SONA_V5_L4_READOUT_OFFSET || feat >= SONA_V5_FEATURES_PER_STRIP {
        None
    } else if feat < SONA_V5_L5_READOUT_OFFSET {
        Some((feat - SONA_V5_L4_READOUT_OFFSET) & 3)
    } else {
        Some(4 + ((feat - SONA_V5_L5_READOUT_OFFSET) & 3))
    }
}

#[inline]
pub(crate) fn transpose_4x4(q: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut qt = [[0.0_f32; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            qt[r][c] = q[c][r];
        }
    }
    qt
}

#[inline]
pub(crate) fn transpose_8x8(q: &[[f32; 8]; 8]) -> [[f32; 8]; 8] {
    let mut qt = [[0.0_f32; 8]; 8];
    for r in 0..8 {
        for c in 0..8 {
            qt[r][c] = q[c][r];
        }
    }
    qt
}

#[inline]
fn embed_so4_in_so8(q4: &[[f32; 4]; 4]) -> [[f32; 8]; 8] {
    let mut q8 = [[0.0_f32; 8]; 8];
    for r in 0..4 {
        for c in 0..4 {
            q8[r][c] = q4[r][c];
        }
    }
    for i in 4..8 {
        q8[i][i] = 1.0;
    }
    q8
}

/// Applies `v' = Q * (scale * v)` (`Q` in `SO(8)`) to an 8-element `fp16` vector in a single
/// `f64 -> fp16` rounding pass, avoiding double `fp16` quantization when paired with reciprocal
/// modal scaling (`ref[sec.watermark.orthogonal-gauge]`).
#[inline]
fn rotate_scaled_vec8_fp16(vec: &mut [U16; 8], q: &[[f32; 8]; 8], scale: f64) {
    let mut old = [0.0_f64; 8];
    let mut any_nz = false;
    for i in 0..8 {
        let bits = vec[i].get();
        if (bits & 0x7FFF) != 0 {
            old[i] = f64::from(fp16_to_f32(bits)) * scale;
            any_nz = true;
        }
    }
    if !any_nz {
        return;
    }
    for r in 0..8 {
        let mut acc = 0.0_f64;
        for c in 0..8 {
            acc += f64::from(q[r][c]) * old[c];
        }
        vec[r] = U16::new(f32_to_fp16(acc as f32));
    }
}

/// Applies `v' = Q * v` (`Q` in `SO(8)`) to an 8-element `fp16` vector (`f64` dot accumulation).
#[inline]
fn rotate_vec8_fp16(vec: &mut [U16; 8], q: &[[f32; 8]; 8]) {
    rotate_scaled_vec8_fp16(vec, q, 1.0);
}

/// Rotates the coupled `z_head[0..8]` latent basis across `ControlBusAfarsV5Wire`
/// (`sw_z_head_fp16`, `curve1d_z_head_fp16` knot values and slopes, `clique_z_head_fp16`,
/// `dyn_z_head_fp16`) and every retained strip's `w_ro_head_fp16[0..8][ch][f]` by `Q in SO(8)` so
/// `(Q z_head)^T (Q W_ro_head) === z_head^T W_ro_head` across all `(s, u, t)`
/// (`ref[sec.watermark.orthogonal-gauge]`).
pub(crate) fn apply_z_head_so8_rotation(
    arena: &mut [u8],
    q8: &[[f32; 8]; 8],
) -> Result<(), DnamError> {
    let max_tiers = max_tiers_for_arena_len(arena.len());
    if max_tiers == 0 {
        return Err(DnamError::BufferTooSmall {
            expected: ARENA_LITE_BYTES,
            actual: arena.len(),
        });
    }
    // 1. Arena 0 ControlBusAfarsV5Wire fixed-offset dense `z_head[0..8]` sub-block
    if let Ok((a0, _)) = Arena0LiteWire::mut_from_prefix(arena) {
        let cb = &mut a0.control_bus;
        for row in &mut cb.sw_z_head_fp16 {
            rotate_vec8_fp16(row, q8);
        }
        // Rotate both `y_knots` (`0..5`) and `s_knots` (`5..10`) linearly under shared `w_j`.
        for curve in &mut cb.curve1d_z_head_fp16 {
            for knot_or_slope in curve {
                rotate_vec8_fp16(knot_or_slope, q8);
            }
        }
        for clique in &mut cb.clique_z_head_fp16 {
            for octant in clique {
                rotate_vec8_fp16(octant, q8);
            }
        }
        for dyn_row in &mut cb.dyn_z_head_fp16 {
            rotate_vec8_fp16(dyn_row, q8);
        }
    }

    // 2. Every retained strip's `w_ro_head_fp16[0..8][ch][f]`
    let num_strips = STRIPS_PER_TIER_CUMULATIVE[max_tiers - 1];
    for &base in &STRIP_WIRE_OFFSETS_8[..num_strips] {
        if let Ok((strip, _)) = SonaV5AtomicStripWire::mut_from_prefix(&mut arena[base..]) {
            for ch in 0..2 {
                for f in 0..dnam_kernels::SONA_V5_FEATURES_PER_STRIP {
                    let mut col8 = [U16::new(0); 8];
                    for m in 0..AFARS_Z_HEAD_DIM {
                        col8[m] = strip.w_ro_head_fp16[m][ch][f];
                    }
                    rotate_vec8_fp16(&mut col8, q8);
                    for m in 0..AFARS_Z_HEAD_DIM {
                        strip.w_ro_head_fp16[m][ch][f] = col8[m];
                    }
                }
            }
        }
    }
    Ok(())
}

/// Applies `SO(4)` rotation `q4` embedded in the leading `z_head[0..4]` subspace (`diag(Q_4, I_4)`).
pub(crate) fn apply_z_head_so4_rotation(
    arena: &mut [u8],
    q4: &[[f32; 4]; 4],
) -> Result<(), DnamError> {
    let q8 = embed_so4_in_so8(q4);
    apply_z_head_so8_rotation(arena, &q8)
}

/// Deterministically derives an orthogonal matrix `Q in SO(8)` (`Q^T Q = I_8`, `det(Q) = +1`)
/// from a 32-byte buyer seed as a product of 16 Givens plane rotations (zero `libm`).
#[must_use]
pub fn derive_so8_buyer_gauge(buyer_seed: &[u8; 32]) -> [[f32; 8]; 8] {
    const PAIRS: [(usize, usize); 16] = [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (0, 2),
        (1, 3),
        (4, 6),
        (5, 7),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
        (0, 7),
        (1, 6),
        (2, 5),
        (3, 4),
    ];
    let mut msg_a = [0_u8; 52];
    msg_a[..32].copy_from_slice(buyer_seed);
    msg_a[32..52].copy_from_slice(b"dnam-so8-gauge-v5-a!");
    let digest_a = super::sha256::sha256_digest(&msg_a);
    let mut msg_b = msg_a;
    msg_b[50] = b'b';
    let digest_b = super::sha256::sha256_digest(&msg_b);

    let mut q = [[0.0_f64; 8]; 8];
    for i in 0..8 {
        q[i][i] = 1.0;
    }
    for (idx, &(a, b)) in PAIRS.iter().enumerate() {
        let src = if idx < 8 { &digest_a } else { &digest_b };
        let off = (idx & 7) * 4;
        let phase_word =
            zerocopy::byteorder::little_endian::U32::read_from_prefix(&src[off..off + 4])
                .map(|(w, _)| w.get())
                .unwrap_or(0x1234_5679);
        let (c, s) = super::preview_synth::unit_rotor_f64_from_q32(phase_word | 0x0400_0001);
        for col in 0..8 {
            let qa = q[a][col];
            let qb = q[b][col];
            q[a][col] = c * qa - s * qb;
            q[b][col] = s * qa + c * qb;
        }
    }
    let mut out = [[0.0_f32; 8]; 8];
    for r in 0..8 {
        for c in 0..8 {
            out[r][c] = q[r][c] as f32;
        }
    }
    out
}

/// Applies **Layer 2 Reciprocal Post-`S_3` Modal + `SO(4)` `z_head` Buyer Gauge** in-place on
/// `Arena 0..3`:
/// 1. Scales each strip's `post_s3_b_modal_f32[0..8]` by $\kappa_m$ and post-`S_3` `[L_4, L_5]`
///    readout features (`w_ro_lr_f32[*][8..28]` and `w_ro_head_fp16[*][*][8..28]`) by $\kappa_m^{-1}$.
/// 2. Rotates `ControlBusAfarsV5Wire` dense `z_head[0..4]` and every retained strip's
///    `w_ro_head_fp16[0..4]` by `q_buyer_4x4 in SO(4)` (`(Q z)^T (Q W) === z^T W`,
///    `ref[sec.watermark.orthogonal-gauge]`).
pub fn apply_isometric_gauge_watermark(
    arena: &mut [u8],
    kappa: &[f32],
    q_buyer_4x4: &[[f32; 4]; 4],
) -> Result<(), DnamError> {
    let q8 = embed_so4_in_so8(q_buyer_4x4);
    apply_so8_buyer_gauge_watermark(arena, kappa, &q8)
}

/// Applies **Layer 2 Reciprocal Post-`S_3` Modal + Continuous `SO(8)` `z_head` Buyer Gauge**
/// in-place on `Arena 0..3` (`ref[sec.watermark.orthogonal-gauge]`, `ref[sec.watermark.reciprocal-gauge]`).
pub fn apply_so8_buyer_gauge_watermark(
    arena: &mut [u8],
    kappa: &[f32],
    q_buyer_8x8: &[[f32; 8]; 8],
) -> Result<(), DnamError> {
    let max_tiers = max_tiers_for_arena_len(arena.len());
    if max_tiers == 0 {
        return Err(DnamError::BufferTooSmall {
            expected: ARENA_LITE_BYTES,
            actual: arena.len(),
        });
    }
    let required_channels = STAGE3_KAUTZ_TIER_CHANNEL_BASE[max_tiers - 1]
        + STAGE3_KAUTZ_BLOCKS_PER_TIER[max_tiers - 1] * 4;
    if kappa.len() < required_channels {
        return Err(DnamError::BufferTooSmall {
            expected: required_channels,
            actual: kappa.len(),
        });
    }

    // 1. Arena 0 ControlBusAfarsV5Wire fixed-offset dense `z_head[0..8]` rotation
    if let Ok((a0, _)) = Arena0LiteWire::mut_from_prefix(arena) {
        let cb = &mut a0.control_bus;
        for row in &mut cb.sw_z_head_fp16 {
            rotate_vec8_fp16(row, q_buyer_8x8);
        }
        for curve in &mut cb.curve1d_z_head_fp16 {
            for knot_or_slope in curve {
                rotate_vec8_fp16(knot_or_slope, q_buyer_8x8);
            }
        }
        for clique in &mut cb.clique_z_head_fp16 {
            for octant in clique {
                rotate_vec8_fp16(octant, q_buyer_8x8);
            }
        }
        for dyn_row in &mut cb.dyn_z_head_fp16 {
            rotate_vec8_fp16(dyn_row, q_buyer_8x8);
        }
    }

    // 2. Post-S_3 `[L_4, L_5]` reciprocal modal gauge fused with single-pass `SO(8)` `w_ro_head_fp16`
    let num_strips = STRIPS_PER_TIER_CUMULATIVE[max_tiers - 1];
    for (s_idx, &base) in STRIP_WIRE_OFFSETS_8[..num_strips].iter().enumerate() {
        let Ok((strip, _)) = SonaV5AtomicStripWire::mut_from_prefix(&mut arena[base..]) else {
            continue;
        };
        let mut inv_k = [1.0_f64; STRIP_POST_S3_MODAL_BIQUADS];
        for m in 0..STRIP_POST_S3_MODAL_BIQUADS {
            let k_val = kappa[s_idx * STRIP_POST_S3_MODAL_BIQUADS + m];
            let prev_b = {
                let raw = strip.post_s3_b_modal_f32[m].get();
                if raw == 0.0 { 1.0 } else { raw }
            };
            strip.post_s3_b_modal_f32[m] = F32::new(prev_b * k_val);
            inv_k[m] = 1.0_f64 / f64::from(k_val);
        }
        for ch in 0..2 {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                let scale = post_s3_mode_for_feature(f).map_or(1.0_f64, |m| inv_k[m]);
                if f >= SONA_V5_L4_READOUT_OFFSET {
                    let v = strip.w_ro_lr_f32[ch][f].get();
                    if v != 0.0 {
                        strip.w_ro_lr_f32[ch][f] = F32::new((f64::from(v) * scale) as f32);
                    }
                }
                let mut col8 = [U16::new(0); 8];
                for head in 0..AFARS_Z_HEAD_DIM {
                    col8[head] = strip.w_ro_head_fp16[head][ch][f];
                }
                rotate_scaled_vec8_fp16(&mut col8, q_buyer_8x8, scale);
                for head in 0..AFARS_Z_HEAD_DIM {
                    strip.w_ro_head_fp16[head][ch][f] = col8[head];
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use zerocopy::IntoBytes;

    #[inline]
    fn read_f32_wire(arena: &[u8], byte_offset: usize) -> f32 {
        arena
            .get(byte_offset..)
            .and_then(|s| F32::read_from_prefix(s).ok())
            .map_or(0.0, |(v, _)| v.get())
    }

    #[inline]
    fn write_f32_le(arena: &mut [u8], byte_offset: usize, val: f32) {
        if let Some(dst) = arena.get_mut(byte_offset..) {
            let _ = F32::new(val).write_to_prefix(dst);
        }
    }

    #[test]
    fn test_tardos_4buyer_collusion_gauge_and_phase_coding() {
        let mut short = [0u8; 1024];
        assert!(apply_isometric_gauge_watermark(&mut short, &[1.0; 16], &[[0.0; 4]; 4]).is_err());
        assert!(extract_structural_hash_224d(&short).is_err());
        assert!(apply_tardos_watermark_7680(&mut short, &[1.0; 7680], 1e-4).is_err());
        assert!(score_tardos_watermark_7680(&short, &short, &[1.0; 7680]).is_err());
        assert!(
            apply_phase_coding_watermark(&mut short, &[0x11; 32], PHASE_CODING_MAX_RAD).is_err()
        );
        assert!(score_phase_coding_arena(&short, &short, &[0x11; 32]).is_err());
        assert!(score_phase_coding_blackbox(&[0.1; 2], &[0.1; 2], &[0x11; 32]).is_err());

        let mut valid_lite = [0u8; ARENA_LITE_BYTES];
        assert!(
            apply_isometric_gauge_watermark(&mut valid_lite, &[1.0; 2], &[[0.0; 4]; 4]).is_err()
        );
        assert!(apply_tardos_watermark_7680(&mut valid_lite, &[1.0; 100], 1e-4).is_err());
        assert!(score_tardos_watermark_7680(&valid_lite, &valid_lite, &[1.0; 100]).is_err());

        let mut master = alloc::vec![0u8; ARENA_ULTRA_BYTES];
        for_each_tardos_f32_offset_up_to(master.len(), |idx, off| {
            let v = (((idx * 37) % 101) as f32 - 50.0) * 0.002;
            write_f32_le(&mut master, off, v);
        });
        for_each_tardos_fp16_offset_up_to(master.len(), |idx, off| {
            let v = (((idx * 23) % 89) as f32 - 44.0) * 0.001;
            let bits = f32_to_fp16(v);
            tardos::write_u16_le(&mut master, off, bits);
        });

        let mp_secret = [0x5Au8; 32];
        let c1 = generate_tardos_code_7680(&mp_secret, "mdl-1", "buyer-1");
        let c2 = generate_tardos_code_7680(&mp_secret, "mdl-1", "buyer-2");
        let c3 = generate_tardos_code_7680(&mp_secret, "mdl-1", "buyer-3");
        let c4 = generate_tardos_code_7680(&mp_secret, "mdl-1", "buyer-4");
        let c_innocent = generate_tardos_code_7680(&mp_secret, "mdl-1", "buyer-innocent");

        for &(start, _, byte_base) in &TARDOS_CASCADE_RANGES {
            for idx in start..start + 16 {
                assert_eq!(c1.chips[idx], 0.0);
                assert_eq!(c1.accusation_weights[idx], 0.0);
            }
            let _ = byte_base;
        }

        let mut b1 = master.clone();
        let mut b2 = master.clone();
        let mut b3 = master.clone();
        let mut b4 = master.clone();
        apply_tardos_watermark_7680(&mut b1, &c1, 2e-4).unwrap();
        apply_tardos_watermark_7680(&mut b2, &c2, 2e-4).unwrap();
        apply_tardos_watermark_7680(&mut b3, &c3, 2e-4).unwrap();
        apply_tardos_watermark_7680(&mut b4, &c4, 2e-4).unwrap();

        for &(_, _, byte_base) in &TARDOS_CASCADE_RANGES {
            assert_eq!(
                b1[byte_base..byte_base + 64],
                master[byte_base..byte_base + 64]
            );
        }

        let mut pirated_avg = master.clone();
        let mut pirated_maj = master.clone();
        for_each_tardos_f32_offset_up_to(master.len(), |idx, off| {
            let (v1, v2, v3, v4) = (
                read_f32_wire(&b1, off),
                read_f32_wire(&b2, off),
                read_f32_wire(&b3, off),
                read_f32_wire(&b4, off),
            );
            write_f32_le(&mut pirated_avg, off, 0.25 * (v1 + v2 + v3 + v4));
            let vm = read_f32_wire(&master, off);
            let votes = [v1 - vm, v2 - vm, v3 - vm, v4 - vm]
                .iter()
                .fold(0_i32, |acc, &d| {
                    acc + if d > 1e-7 {
                        1
                    } else if d < -1e-7 {
                        -1
                    } else {
                        0
                    }
                });
            let maj = if votes > 0 {
                v1.max(v2).max(v3).max(v4)
            } else if votes < 0 {
                v1.min(v2).min(v3).min(v4)
            } else {
                [v1, v2, v3, v4][idx & 3]
            };
            write_f32_le(&mut pirated_maj, off, maj);
        });
        for_each_tardos_fp16_offset_up_to(master.len(), |idx, off| {
            let read_h = |buf: &[u8]| fp16_to_f32(tardos::read_u16_le(buf, off));
            let (v1, v2, v3, v4) = (read_h(&b1), read_h(&b2), read_h(&b3), read_h(&b4));
            tardos::write_u16_le(
                &mut pirated_avg,
                off,
                f32_to_fp16(0.25 * (v1 + v2 + v3 + v4)),
            );
            let vm = read_h(&master);
            let votes = [v1 - vm, v2 - vm, v3 - vm, v4 - vm]
                .iter()
                .fold(0_i32, |acc, &d| {
                    acc + if d > 1e-7 {
                        1
                    } else if d < -1e-7 {
                        -1
                    } else {
                        0
                    }
                });
            let maj = if votes > 0 {
                v1.max(v2).max(v3).max(v4)
            } else if votes < 0 {
                v1.min(v2).min(v3).min(v4)
            } else {
                [v1, v2, v3, v4][idx & 3]
            };
            tardos::write_u16_le(&mut pirated_maj, off, f32_to_fp16(maj));
        });

        for code in [&c1, &c2, &c3, &c4] {
            let z_avg = score_tardos_watermark_7680(&master, &pirated_avg, code).unwrap();
            assert!(
                z_avg > 8.5,
                "Linear-avg colluder Z-score too low: {z_avg:.2}"
            );
            let z_maj = score_tardos_watermark_7680(&master, &pirated_maj, code).unwrap();
            assert!(
                z_maj > 7.5,
                "Majority-vote colluder Z-score too low: {z_maj:.2}"
            );
            let z_ro_avg = score_tardos_w_readout_fp16(&master, &pirated_avg, code).unwrap();
            assert!(
                z_ro_avg > 5.0,
                "fp16 Role B colluder Z-score too low: {z_ro_avg:.2}"
            );
        }
        assert!(
            score_tardos_watermark_7680(&master, &pirated_avg, &c_innocent)
                .unwrap()
                .abs()
                < 4.5
        );

        // Verify SO(4) Q_buyer rotation leaves Tardos Z-score detectable via Q_buyer^T unrotation
        let ang = 0.7_f32;
        let q = [
            [ang.cos(), -ang.sin(), 0.0, 0.0],
            [ang.sin(), ang.cos(), 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let mut rotated_b1 = b1.clone();
        apply_isometric_gauge_watermark(&mut rotated_b1, &[1.0; 64], &q).unwrap();
        let z_unrot =
            score_tardos_watermark_7680_with_buyer_gauge(&master, &rotated_b1, &c1, Some(&q))
                .unwrap();
        assert!(
            z_unrot > 15.0,
            "Q_buyer^T Tardos Z-score too low: {z_unrot:.2}"
        );

        // Verify SO(8) derivation orthogonality + SO(8) unrotation across dense AFARS z_head.
        let q8 = derive_so8_buyer_gauge(&[0x55_u8; 32]);
        for r in 0..8 {
            for c in 0..8 {
                let mut dot = 0.0_f64;
                for k in 0..8 {
                    dot += f64::from(q8[k][r]) * f64::from(q8[k][c]);
                }
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1.0e-5,
                    "SO(8) Q^T Q[{r}][{c}]={dot}"
                );
            }
        }
        let mut rotated8 = b1.clone();
        apply_so8_buyer_gauge_watermark(&mut rotated8, &[1.0; 64], &q8).unwrap();
        let z_unrot8 =
            score_tardos_watermark_7680_with_so8_gauge(&master, &rotated8, &c1, &q8).unwrap();
        assert!(
            z_unrot8 > 15.0,
            "SO(8) Q_buyer^T Tardos Z-score too low: {z_unrot8:.2}"
        );
    }
}
