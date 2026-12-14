//! 224-D gauge-invariant structural fingerprinting and cosine similarity.
//!
//! Canonical Reference: `docs/specs/security/watermarking_and_marketplace.md` (`ref[sec.anticlone.cabinet-fingerprint]`).

use dnam_kernels::{
    SONA_V5_FEATURES_PER_STRIP, SONA_V5_L4_READOUT_OFFSET, SONA_V5_L5_READOUT_OFFSET, fp16_to_f32,
};
use zerocopy::FromBytes;

use crate::schema::DnamError;
use dnam_vm::bin::{
    ARENA_TIER_BYTES, SonaV5AtomicStripWire, TRANSPORT_DELAY_BASES, TransportQuadWire,
};
use dnam_vm::math::floor_f64;

use super::watermark::{STRIP_WIRE_OFFSETS_8, max_tiers_for_arena_len, post_s3_mode_for_feature};
use super::{STRUCTURAL_HASH_DIM, STRUCTURAL_HASH_TIER_DIM};

#[inline]
pub(crate) fn quantize_pole_angle_1e2(theta: f64) -> f64 {
    // Aligns 1:1 with the `10^-2` `[0.2, 0.8]` floor-cell guard band in `phase.rs` (`ref[sec.watermark.seed-derivation]`).
    floor_f64(theta * 100.0) * 0.01
}

/// Strip indices belonging to each tier (`Lite: 0..1`, `Full: 1..2`, `Pro: 2..4`, `Ultra: 4..8`).
const STRIP_RANGE_BY_TIER: [(usize, usize); 4] = [(0, 1), (1, 2), (2, 4), (4, 8)];

#[derive(Clone, Copy)]
struct ModalSlotInvariant {
    k_damp: f64,
    pole_sig: f64,
    lp_prod: f64,
    bp_prod: f64,
}

impl ModalSlotInvariant {
    const ZERO: Self = Self {
        k_damp: f64::INFINITY,
        pole_sig: 0.0,
        lp_prod: 0.0,
        bp_prod: 0.0,
    };
}

/// Extracts the 224-dimensional prefix-composable gauge-invariant structural hash vector $\mathbf{f}_{\text{struct}} \in \mathbb{R}^{224}$.
///
/// Ordered strictly by tier $t \in \{0, 1, 2, 3\}$ (`[56*t .. 56*(t+1)]`):
/// - `[0..16]`: top-16 Q-ranked post-`S_3` `[L_4, L_5]` composite pole signatures $k_{t,m} + 0.1\,\lfloor\log_2 f_{c,t,m}\rfloor_{10^{-2}}$ (zero-padded to 16 on `Lite` and `Full`),
/// - `[16..32]`: gauge-invariant lowpass magnitudes $|b_{\text{modal},t,m} \cdot (w_{\text{lp},L,t,m} + w_{\text{lp},R,t,m})|$,
/// - `[32..48]`: gauge-invariant bandpass magnitudes $|b_{\text{modal},t,m} \cdot (w_{\text{bp},L,t,m} + w_{\text{bp},R,t,m})|$,
/// - `[48..52]`: 4 `TransportQuadWire::delay_samples` invariants for tier $t$ (`f32le` widened to `f64`, `0.0` when non-finite),
/// - `[52..56]`: 4 reciprocal-compensated strip readout squared-norm invariants (`[0..8, 8..16, 16..24, 24..28]` summed across `L+R` and all added strips in tier $t$, invariant under 128-lane sign flips, `(0,1)<->(2,3)` lane-pair swaps, intra-tier `SO(k)` strip swaps, `post_s3_b_modal` reciprocal scaling, `SO(4)`/`SO(8)` `z_head` rotations, and Layer 2 phase coding).
pub fn extract_structural_hash_224d(arena: &[u8]) -> Result<[f64; STRUCTURAL_HASH_DIM], DnamError> {
    let max_tiers = max_tiers_for_arena_len(arena.len());
    if max_tiers == 0 {
        return Err(DnamError::BufferTooSmall {
            expected: ARENA_TIER_BYTES[0],
            actual: arena.len(),
        });
    }
    let mut vec224 = [0.0_f64; STRUCTURAL_HASH_DIM];

    for tier in 0..max_tiers {
        let t_base = tier * STRUCTURAL_HASH_TIER_DIM;
        let (s_start, s_end) = STRIP_RANGE_BY_TIER[tier];
        let mut slots = [ModalSlotInvariant::ZERO; 32];
        let mut slot_cnt = 0_usize;
        let mut energy = [0.0_f64; 4];

        for &strip_base in &STRIP_WIRE_OFFSETS_8[s_start..s_end] {
            let Some(strip_tail) = arena.get(strip_base..) else {
                continue;
            };
            let Ok((strip, _)) = SonaV5AtomicStripWire::ref_from_prefix(strip_tail) else {
                continue;
            };

            let mut b_modal = [1.0_f64; 8];
            for (m, dst) in b_modal.iter_mut().enumerate() {
                let raw = f64::from(strip.post_s3_b_modal_f32[m].get());
                *dst = if !raw.is_finite() || raw == 0.0 {
                    1.0
                } else {
                    raw
                };
            }

            // Collect all 8 post-S_3 modal biquads (`L_4` lanes 0..4, `L_5` lanes 0..4) on this strip.
            for post_stage in 0..2 {
                let stage_l = &strip.stages_l[4 + post_stage];
                let ro_lp_base = if post_stage == 0 {
                    SONA_V5_L4_READOUT_OFFSET
                } else {
                    SONA_V5_L5_READOUT_OFFSET
                };
                for lane in 0..4 {
                    let m_idx = post_stage * 4 + lane;
                    let k_raw = f64::from(fp16_to_f32(stage_l.k_fp16[lane].get()));
                    let fc_raw = f64::from(stage_l.log2_fc_hz[lane].get());
                    if !k_raw.is_finite() || !fc_raw.is_finite() || (k_raw == 0.0 && fc_raw == 0.0)
                    {
                        continue;
                    }
                    let log2_fc = quantize_pole_angle_1e2(fc_raw);
                    let pole_sig = k_raw + 0.1 * log2_fc;
                    let bm = b_modal[m_idx];
                    let w_lp_l = f64::from(strip.w_ro_lr_f32[0][ro_lp_base + lane].get());
                    let w_lp_r = f64::from(strip.w_ro_lr_f32[1][ro_lp_base + lane].get());
                    let w_bp_l = f64::from(strip.w_ro_lr_f32[0][ro_lp_base + 4 + lane].get());
                    let w_bp_r = f64::from(strip.w_ro_lr_f32[1][ro_lp_base + 4 + lane].get());
                    let lp_prod = (bm * (w_lp_l + w_lp_r)).abs();
                    let bp_prod = (bm * (w_bp_l + w_bp_r)).abs();
                    if slot_cnt < slots.len() {
                        slots[slot_cnt] = ModalSlotInvariant {
                            k_damp: k_raw.abs(),
                            pole_sig: if pole_sig.is_finite() { pole_sig } else { 0.0 },
                            lp_prod: if lp_prod.is_finite() { lp_prod } else { 0.0 },
                            bp_prod: if bp_prod.is_finite() { bp_prod } else { 0.0 },
                        };
                        slot_cnt += 1;
                    }
                }
            }

            // 4 gauge-invariant readout squared-norm segments `[0..8, 8..16, 16..24, 24..28]`.
            for ch in 0..2 {
                for f_idx in 0..SONA_V5_FEATURES_PER_STRIP {
                    let v = f64::from(strip.w_ro_lr_f32[ch][f_idx].get());
                    if !v.is_finite() {
                        continue;
                    }
                    let scale = post_s3_mode_for_feature(f_idx).map_or(1.0, |m| b_modal[m]);
                    let prod = scale * v;
                    let seg = if f_idx < 8 {
                        0
                    } else if f_idx < 16 {
                        1
                    } else if f_idx < 24 {
                        2
                    } else {
                        3
                    };
                    if prod.is_finite() {
                        energy[seg] += prod * prod;
                    }
                }
            }
        }

        // Canonical Q-ranked ordering (lowest `k_damp` = highest `Q`, deterministic tie-break on `pole_sig` & `lp_prod`)
        // so intra-tier strip permutations and lane-pair swaps produce bit-identical top-16 vectors.
        slots[..slot_cnt].sort_by(|a, b| {
            a.k_damp
                .total_cmp(&b.k_damp)
                .then_with(|| b.pole_sig.total_cmp(&a.pole_sig))
                .then_with(|| b.lp_prod.total_cmp(&a.lp_prod))
                .then_with(|| b.bp_prod.total_cmp(&a.bp_prod))
        });
        for (i, slot) in slots.iter().take(slot_cnt.min(16)).enumerate() {
            vec224[t_base + i] = slot.pole_sig;
            vec224[t_base + 16 + i] = slot.lp_prod;
            vec224[t_base + 32 + i] = slot.bp_prod;
        }

        // 4 transport delay invariants for this tier (`f32le` widened to `f64`, `0.0` if non-finite)
        if let Some(delay_tail) = arena.get(TRANSPORT_DELAY_BASES[tier]..)
            && let Ok((tq, _)) = TransportQuadWire::ref_from_prefix(delay_tail)
        {
            for lane in 0..4 {
                let f = tq.delay_samples[lane].get();
                vec224[t_base + 48 + lane] = if f.is_finite() {
                    let v = f64::from(f);
                    if v == 0.0 { 0.0 } else { v }
                } else {
                    0.0
                };
            }
        }

        for (seg, &e) in energy.iter().enumerate() {
            vec224[t_base + 52 + seg] = e;
        }
    }

    Ok(vec224)
}

#[inline]
fn populated_tier_count(v: &[f64; STRUCTURAL_HASH_DIM]) -> usize {
    let mut tiers = 1_usize;
    for t in 1..4 {
        let slice = &v[t * STRUCTURAL_HASH_TIER_DIM..(t + 1) * STRUCTURAL_HASH_TIER_DIM];
        if slice.iter().any(|&x| x.abs() > 1e-30) {
            tiers = t + 1;
        }
    }
    tiers
}

/// Computes the prefix-composable cosine similarity $\cos(\mathbf{f}_1, \mathbf{f}_2) \in [-1, +1]$
/// over the shared populated tier prefix (`56 * min(tiers_a, tiers_b)` dimensions).
pub fn structural_cosine_similarity(
    a: &[f64; STRUCTURAL_HASH_DIM],
    b: &[f64; STRUCTURAL_HASH_DIM],
) -> f64 {
    let shared_tiers = populated_tier_count(a).min(populated_tier_count(b));
    let active_dim = shared_tiers * STRUCTURAL_HASH_TIER_DIM;
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    let mut i = 0;
    while i < active_dim {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
        i += 1;
    }
    let denom = crate::schema::cold_sqrt_f64(na * nb);
    if denom <= 1e-30 { 0.0 } else { dot / denom }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn prop_structural_cosine_similarity_scale_and_prefix_invariance(
            base_val in 0.05_f64..10.0_f64,
            scale in 0.1_f64..20.0_f64,
            extra_val in 0.05_f64..10.0_f64,
        ) {
            let mut f_lite = [0.0_f64; STRUCTURAL_HASH_DIM];
            let mut f_full = [0.0_f64; STRUCTURAL_HASH_DIM];
            for i in 0..STRUCTURAL_HASH_TIER_DIM {
                f_lite[i] = base_val * ((i + 1) as f64);
                f_full[i] = f_lite[i] * scale;
                f_full[STRUCTURAL_HASH_TIER_DIM + i] = extra_val * ((i + 1) as f64);
            }
            let sim = structural_cosine_similarity(&f_lite, &f_full);
            prop_assert!((sim - 1.0).abs() < 1e-12, "Expected 1.0, got {}", sim);
        }
    }

    #[test]
    fn test_extract_structural_hash_224d_transport_f32le_and_strip_readout() {
        use zerocopy::byteorder::little_endian::F32;

        let mut arena = alloc::vec![0u8; ARENA_TIER_BYTES[3]];
        let (tq0, _) =
            TransportQuadWire::mut_from_prefix(&mut arena[TRANSPORT_DELAY_BASES[0]..]).unwrap();
        tq0.delay_samples = [
            F32::new(42.5_f32),
            F32::new(f32::NAN),
            F32::new(f32::INFINITY),
            F32::new(-0.0_f32),
        ];

        let (strip0, _) =
            SonaV5AtomicStripWire::mut_from_prefix(&mut arena[STRIP_WIRE_OFFSETS_8[0]..]).unwrap();
        strip0.w_ro_lr_f32[0][0] = F32::new(1.5);
        strip0.w_ro_lr_f32[0][12] = F32::new(-2.0);

        let hash = extract_structural_hash_224d(&arena).unwrap();
        assert!((hash[48] - 42.5).abs() < 1e-12);
        assert_eq!(hash[49], 0.0);
        assert_eq!(hash[50], 0.0);
        assert_eq!(hash[51], 0.0);
        assert!((hash[52] - 2.25).abs() < 1e-6);
        assert!((hash[53] - 4.0).abs() < 1e-6);
    }
}
