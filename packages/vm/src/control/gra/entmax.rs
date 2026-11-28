//! Compile-time `INV_K_F32`, branchless compare-exchange sorting networks (`M = 8` 19 ops,
//! `M = 16` 60 ops), shift-invariant Welford `1.5-Entmax` scan with `k* == 1` `0-ULP` fast-exit,
//! and single-`rsqrt_nr3_f32` evaluation (`0 FDIV`, `0 FSQRT`, `#![no_std]`, `#![forbid(unsafe_code)]`,
//! `ref[dsp.ctrl.gra.rational-and-entmax]`, `ref[repo.code.constant-eval-and-derivations]`).

#![forbid(unsafe_code)]

use crate::math::rsqrt_nr3_f32;

/// Maximum prototype count (`M = 16` for `Ultra`, `M = 8` for `Lite..Pro`).
pub const GRA_MAX_M: usize = 16;

const fn build_inv_k_f32() -> [f32; GRA_MAX_M + 1] {
    let mut out = [0.0_f32; GRA_MAX_M + 1];
    let mut k = 1_usize;
    while k <= GRA_MAX_M {
        out[k] = (1.0_f64 / (k as f64)) as f32;
        k += 1;
    }
    out
}

/// Compile-time reciprocals `1 / k` (`k = 1..=16`) in `binary32`.
pub const INV_K_F32: [f32; GRA_MAX_M + 1] = build_inv_k_f32();

/// Optimal 19-comparator Batcher sorting network for `M = 8` lanes.
pub const SORT_NET_8: [(usize, usize); 19] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (1, 2),
    (5, 6),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
    (2, 4),
    (3, 5),
    (1, 2),
    (3, 4),
    (5, 6),
];

/// Optimal 60-comparator Green sorting network for `M = 16` lanes.
pub const SORT_NET_16: [(usize, usize); 60] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (8, 9),
    (10, 11),
    (12, 13),
    (14, 15),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (8, 10),
    (9, 11),
    (12, 14),
    (13, 15),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
    (8, 12),
    (9, 13),
    (10, 14),
    (11, 15),
    (0, 8),
    (1, 9),
    (2, 10),
    (3, 11),
    (4, 12),
    (5, 13),
    (6, 14),
    (7, 15),
    (5, 10),
    (6, 9),
    (3, 12),
    (13, 14),
    (7, 11),
    (1, 2),
    (4, 8),
    (1, 4),
    (7, 13),
    (2, 8),
    (11, 14),
    (2, 4),
    (5, 6),
    (9, 10),
    (11, 13),
    (3, 8),
    (7, 12),
    (6, 8),
    (3, 5),
    (7, 9),
    (10, 12),
    (3, 4),
    (5, 6),
    (7, 8),
    (9, 10),
    (11, 12),
    (6, 7),
    (8, 9),
];

const _: () = assert!(SORT_NET_8.len() == 19 && SORT_NET_16.len() == 60);
const _: () = assert!(INV_K_F32[8].to_bits() == 0.125_f32.to_bits());
const _: () = assert!(INV_K_F32[16].to_bits() == 0.0625_f32.to_bits());

/// Canonicalizes signed `-0.0` to `+0.0` in `binary32`.
#[inline(always)]
#[must_use]
pub const fn canonicalize_zero_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline(always)]
fn cmp_swap_desc_f32(vals: &mut [f32], i: usize, j: usize) {
    let a = vals[i];
    let b = vals[j];
    let swap = a < b;
    vals[i] = if swap { b } else { a };
    vals[j] = if swap { a } else { b };
}

/// Branchless 19-comparator descending sort for `M = 8`.
#[inline]
pub fn sort_desc_8_f32(vals: &mut [f32; 8]) {
    for &(i, j) in &SORT_NET_8 {
        cmp_swap_desc_f32(vals, i, j);
    }
}

/// Branchless 60-comparator descending sort for `M = 16`.
#[inline]
pub fn sort_desc_16_f32(vals: &mut [f32; 16]) {
    for &(i, j) in &SORT_NET_16 {
        cmp_swap_desc_f32(vals, i, j);
    }
}

/// Evaluates `1.5-Entmax` over `M in {8, 16}` logits in `binary32` using branchless sorting,
/// shift-invariant Welford scan (`±1e9` safe), `k* == 1` `0-ULP` fast-exit, and a single
/// `rsqrt_nr3_f32` call (`0 FDIV`, `0 FSQRT`, `ref[dsp.ctrl.gra.rational-and-entmax]`).
#[must_use]
pub fn entmax15_forward_f32(scores: &[f32]) -> ([f32; GRA_MAX_M], usize) {
    let m = scores.len();
    debug_assert!(m == 8 || m == 16);
    if m != 8 && m != 16 {
        let mut fallback = [0.0_f32; GRA_MAX_M];
        fallback[0] = 1.0_f32;
        return (fallback, 1);
    }

    let mut s_tilde = [0.0_f32; GRA_MAX_M];
    let mut sorted = [f32::NEG_INFINITY; GRA_MAX_M];
    for i in 0..m {
        let val = if scores[i].is_finite() {
            0.5_f32 * scores[i]
        } else {
            0.0_f32
        };
        s_tilde[i] = val;
        sorted[i] = val;
    }

    if m == 8 {
        let mut s8 = [0.0_f32; 8];
        s8.copy_from_slice(&sorted[..8]);
        sort_desc_8_f32(&mut s8);
        sorted[..8].copy_from_slice(&s8);
    } else {
        sort_desc_16_f32(&mut sorted);
    }

    let mut probs = [0.0_f32; GRA_MAX_M];
    if sorted[0] - sorted[1] >= 1.0_f32 {
        let mut winner = 0_usize;
        let mut best = s_tilde[0];
        for (i, &val) in s_tilde.iter().enumerate().take(m).skip(1) {
            if val > best {
                best = val;
                winner = i;
            }
        }
        probs[winner] = 1.0_f32;
        return (probs, 1);
    }

    let s_max = sorted[0];
    let mut mu_rel = 0.0_f32;
    let mut m2 = 0.0_f32;
    let mut best_k = 1_usize;
    let mut best_mu_rel = 0.0_f32;
    let mut best_rem = 1.0_f32;
    for (j, &x) in sorted.iter().enumerate().take(m).skip(1) {
        let x_rel = x - s_max;
        if !x_rel.is_finite() {
            break;
        }
        let k = j + 1;
        let delta1 = x_rel - mu_rel;
        mu_rel += delta1 * INV_K_F32[k];
        let delta2 = x_rel - mu_rel;
        m2 += delta1 * delta2;
        let rem = 1.0_f32 - m2;
        if rem <= 0.0_f32 || !rem.is_finite() {
            break;
        }
        let diff = mu_rel - x_rel;
        if rem > (k as f32) * diff * diff {
            best_k = k;
            best_mu_rel = mu_rel;
            best_rem = rem;
        }
    }

    let rad = (best_rem * INV_K_F32[best_k]).max(1.0e-12_f32);
    let sqrt_rad = rad * rsqrt_nr3_f32(rad);
    let tau_rel = best_mu_rel - sqrt_rad;
    for i in 0..m {
        let s_tilde_rel = s_tilde[i] - s_max;
        let qm = (s_tilde_rel - tau_rel).max(0.0_f32);
        probs[i] = canonicalize_zero_f32(qm * qm);
    }
    (probs, best_k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sorting_networks_exhaustive_01_principle() {
        for mask in 0_u8..=255 {
            let mut a = core::array::from_fn(|i| f32::from((mask >> i) & 1));
            sort_desc_8_f32(&mut a);
            for w in a.windows(2) {
                assert!(w[0] >= w[1]);
            }
        }
        for mask in 0_u32..65_536 {
            let mut a = core::array::from_fn(|i| ((mask >> i) & 1) as f32);
            sort_desc_16_f32(&mut a);
            for w in a.windows(2) {
                assert!(w[0] >= w[1]);
            }
        }
    }

    #[test]
    fn test_entmax15_fast_exit_uniform_and_extreme_shift_invariance() {
        let s_fast = [2.2_f32, 0.0, -0.5, 0.1, -1.0, 0.0, 0.0, 0.0];
        let (p_fast, k_fast) = entmax15_forward_f32(&s_fast);
        assert_eq!(k_fast, 1);
        assert_eq!(p_fast[0].to_bits(), 1.0_f32.to_bits());
        assert!(p_fast[1..8].iter().all(|v| v.to_bits() == 0));

        let (p_unif, k_unif) = entmax15_forward_f32(&[0.0_f32; 16]);
        assert_eq!(k_unif, 16);
        for &p in &p_unif[..16] {
            assert!((p - 0.0625_f32).abs() < 1.0e-6);
        }

        for shift in [1.0e5_f32, 1.0e7_f32, 1.0e9_f32] {
            let s = [shift, shift, shift - 1.0, -shift, 0.0, 0.0, 0.0, 0.0];
            let (p, k) = entmax15_forward_f32(&s);
            let sum: f32 = p[..8].iter().sum();
            assert!((sum - 1.0).abs() < 1.0e-5, "shift={shift} k={k} sum={sum}");
            assert!(p[..8].iter().all(|v| v.is_finite() && *v >= 0.0));
            assert!((p[0] - p[1]).abs() < 1.0e-6);
        }
        let (p_tie2, k_tie2) =
            entmax15_forward_f32(&[1.0e5, 1.0e5, 1.0e5 - 10.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(k_tie2, 2);
        assert!((p_tie2[0] - 0.5).abs() < 1.0e-6 && (p_tie2[1] - 0.5).abs() < 1.0e-6);
    }
}
