//! 224-D gauge-invariant structural fingerprinting and cosine similarity.
//!
//! Canonical Reference: `docs/specs/security/watermarking_and_marketplace.md`.

use dnam_kernels::fp16_to_f32;
use zerocopy::FromBytes;

use crate::schema::DnamError;
use dnam_vm::bin::{
    ARENA_TIER_BYTES, CONVOLVER_KAUTZ_BLOCKS_PER_TIER, LModalSvfQuadWire, SonaV5AtomicStripWire,
    TRANSPORT_DELAY_BASES, TransportQuadWire,
};
use dnam_vm::math::floor_f64;

use super::watermark::{STRIP_WIRE_OFFSETS_8, kautz_soa_byte_offset, max_tiers_for_arena_len};
use super::{STRUCTURAL_HASH_DIM, STRUCTURAL_HASH_TIER_DIM};

#[inline]
pub(crate) fn quantize_pole_angle_1e2(theta: f64) -> f64 {
    // Aligns 1:1 with the `10^-2` `[0.2, 0.8]` floor-cell guard band in `phase.rs` (`ref[sec.watermark.seed-derivation]`).
    floor_f64(theta * 100.0) * 0.01
}

/// Strip indices belonging to each tier (`Lite: 0..1`, `Full: 1..2`, `Pro: 2..4`, `Ultra: 4..8`).
const STRIP_RANGE_BY_TIER: [(usize, usize); 4] = [(0, 1), (1, 2), (2, 4), (4, 8)];

/// Extracts the 224-dimensional prefix-composable gauge-invariant structural hash vector $\mathbf{f}_{\text{struct}} \in \mathbb{R}^{224}$.
///
/// Ordered strictly by tier $t \in \{0, 1, 2, 3\}$ (`[56*t .. 56*(t+1)]`):
/// - `[0..16]`: `L_modal` invariant composite pole signatures $k_{b,c} + 0.1\,\lfloor\log_2 f_{c,b,c}\rceil_{10^{-2}}$,
/// - `[16..32]`: gauge-invariant lowpass products $I_{\text{lp},b,c} = b_{\gamma,b,c} \cdot (w_{\text{lp},L,b,c} + w_{\text{lp},R,b,c})$,
/// - `[32..48]`: gauge-invariant bandpass products $I_{\text{bp},b,c} = b_{\gamma,b,c} \cdot (w_{\text{bp},L,b,c} + w_{\text{bp},R,b,c})$,
/// - `[48..52]`: 4 `TransportQuadWire::delay_samples` invariants for tier $t$ (IEEE-754 `f32le` widened to `f64`, `0.0` when non-finite),
/// - `[52..56]`: 4 strip `w_ro_lr_f32` readout energy invariants for tier $t$ (invariant under `sona_gauge` signed-permutation & `SO(4)`/`SO(8)` buyer gauge).
///
/// Any stripped higher tier remains zero-filled, enabling exact prefix cosine similarity across tier-stripped containers.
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
        let blocks = CONVOLVER_KAUTZ_BLOCKS_PER_TIER[tier];
        for blk in 0..blocks {
            let base = kautz_soa_byte_offset(tier, blk);
            let Ok((m_blk, _)) = LModalSvfQuadWire::ref_from_prefix(&arena[base..]) else {
                continue;
            };
            for lane in 0..4 {
                let ch_in_tier = blk * 4 + lane;
                let k_val = f64::from(fp16_to_f32(m_blk.k_fp16[lane].get()));
                let log2_fc = quantize_pole_angle_1e2(f64::from(m_blk.log2_fc_hz[lane].get()));
                let b_gamma = f64::from(m_blk.b_gamma[lane].get());
                let w_lp_l = f64::from(m_blk.w_lp_l[lane].get());
                let w_lp_r = f64::from(m_blk.w_lp_r[lane].get());
                let w_bp_l = f64::from(m_blk.w_bp_l[lane].get());
                let w_bp_r = f64::from(m_blk.w_bp_r[lane].get());

                let pole_sig = k_val + 0.1 * log2_fc;
                let lp_prod = b_gamma * (w_lp_l + w_lp_r);
                let bp_prod = b_gamma * (w_bp_l + w_bp_r);
                vec224[t_base + ch_in_tier] = if pole_sig.is_finite() { pole_sig } else { 0.0 };
                vec224[t_base + 16 + ch_in_tier] = if lp_prod.is_finite() { lp_prod } else { 0.0 };
                vec224[t_base + 32 + ch_in_tier] = if bp_prod.is_finite() { bp_prod } else { 0.0 };
            }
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

        // 4 `w_ro_lr_f32` readout energy invariants across the tier's atomic strips
        // (`[L_2 Left, L_4 Left, L_2 Right, L_4 Right]`, strictly invariant under signed-permutation gauge)
        let (s_start, s_end) = STRIP_RANGE_BY_TIER[tier];
        let mut energy = [0.0_f64; 4];
        for &strip_base in &STRIP_WIRE_OFFSETS_8[s_start..s_end] {
            if let Some(strip_tail) = arena.get(strip_base..)
                && let Ok((strip, _)) = SonaV5AtomicStripWire::ref_from_prefix(strip_tail)
            {
                for ch in 0..2 {
                    for f_idx in 0..12 {
                        let v0 = f64::from(strip.w_ro_lr_f32[ch][f_idx].get());
                        if v0.is_finite() {
                            energy[ch * 2] += v0 * v0;
                        }
                        let v1 = f64::from(strip.w_ro_lr_f32[ch][12 + f_idx].get());
                        if v1.is_finite() {
                            energy[ch * 2 + 1] += v1 * v1;
                        }
                    }
                }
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
