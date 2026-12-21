//! Curvature-ordered backward Cholesky Babai Nearest-Plane (`GPTQ`) lattice wire quantization
//! (`ADR-0030`, `REQ-5.6`, `REQ-8.5`, `ref[train.pipeline.nested-varpro-schur]`).
//!
//! Minimizes Gram-weighted quantization distortion `||R (q - w)||_2^2 = (q - w)^T G (q - w)`
//! across unlocked linear parameters (`< 30 us`) by ordering free columns in ascending diagonal
//! curvature `G[c, c]` (so the highest-curvature columns sit at the end of the permuted upper
//! Cholesky factor `R` and are quantized first in the backward sweep `i = m - 1 .. 0`, allowing
//! lower-curvature correlated columns to cancel their rounding error).
//!
//! Wire precision partition (`0-ULP` prefix & anchor invariance):
//! - `f64 -> f32` Babai: `w_ro_lr_f32`, `g_di_lr`, and `t_reflections.gain_{l,r}_f32` (keeping
//!   locked lower-tier `Arena 0..t-1` columns `0..unlock_from_col` strictly untouched at `0-ULP`).
//! - `f64 -> fp16` Babai: `w_ro_head_fp16[1..8]` (pinning `Head 0` at `0-ULP` for exact
//!   `z_head[0] = -1.0` linear mute) and `AFARS` `*_z_head_fp16` (pinning `y_knots[anchor_idx] === 0.0`).

use dnam_kernels::{f32_to_fp16, fp16_to_f32};

use crate::error::TrainError;
use crate::linalg::cholesky::factorize_uplo_u_cholesky_exact_no_ridge;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

/// Quantizes `v` to exact IEEE-754 `f32` round-to-nearest-even (`RNE`), returned as `f64`.
#[inline]
#[must_use]
pub fn quantize_wire_f32(v: f64) -> f64 {
    if v.is_finite() {
        f64::from(v as f32)
    } else {
        0.0
    }
}

/// Quantizes `v` to exact IEEE-754 binary16 (`fp16`) RNE matching `dnam_kernels`, returned as `f64`.
#[inline]
#[must_use]
pub fn quantize_wire_fp16(v: f64) -> f64 {
    if v.is_finite() {
        f64::from(fp16_to_f32(f32_to_fp16(v as f32)))
    } else {
        0.0
    }
}

/// Evaluates the exact Gram quadratic distortion `(q - w)^T G (q - w)` for packed `uplo='U'` `G`.
#[must_use]
pub fn gram_quantization_loss_uplo_u(gram_uplo: &[f64], w: &[f64], q: &[f64]) -> f64 {
    let dim = w.len().min(q.len());
    if dim == 0 || gram_uplo.len() != uplo_u_packed_len(dim) {
        return 0.0;
    }
    let mut loss = 0.0_f64;
    for j in 0..dim {
        let ej = q[j] - w[j];
        let col_off = uplo_u_index(0, j);
        for i in 0..j {
            loss += 2.0 * (q[i] - w[i]) * gram_uplo[col_off + i] * ej;
        }
        loss += ej * gram_uplo[col_off + j] * ej;
    }
    loss.max(0.0)
}

#[inline]
fn gram_entry(gram_uplo: &[f64], r: usize, c: usize) -> f64 {
    if r <= c {
        gram_uplo[uplo_u_index(r, c)]
    } else {
        gram_uplo[uplo_u_index(c, r)]
    }
}

/// Core curvature-ordered backward Cholesky Babai Nearest-Plane quantizer over an arbitrary subset
/// of unpinned columns (`pinned_mask[i] == true` stays bit-for-bit `0-ULP` identical to `w[i]`).
fn babai_nearest_plane_pinned_core<F>(
    gram_uplo: &[f64],
    w: &[f64],
    pinned_mask: &[bool],
    quantize: F,
) -> Result<Vec<f64>, TrainError>
where
    F: Fn(f64) -> f64,
{
    let dim = w.len();
    let expected = uplo_u_packed_len(dim);
    if gram_uplo.len() != expected || pinned_mask.len() != dim {
        return Err(TrainError::InvalidDimensions {
            context: "babai_nearest_plane_uplo_u",
            expected,
            actual: gram_uplo.len(),
        });
    }
    if !gram_uplo.iter().all(|v| v.is_finite()) || !w.iter().all(|v| v.is_finite()) {
        return Err(TrainError::NonFiniteInput {
            context: "babai_nearest_plane_uplo_u",
        });
    }
    if dim == 0 {
        return Ok(Vec::new());
    }

    // Collect unlocked indices and sort ascending by diagonal curvature `G[c, c]` (tie-breaking by
    // original index) so the highest-curvature columns sit at the end of the permuted Cholesky
    // factor and are rounded FIRST in the backward sweep (`i = m - 1 .. 0`), propagating their
    // quantization residual into correlated lower-curvature columns (GPTQ descending curvature).
    let mut free_cols: Vec<usize> = (0..dim).filter(|&c| !pinned_mask[c]).collect();
    if free_cols.is_empty() {
        return Ok(w.to_vec());
    }
    free_cols.sort_by(|&a, &b| {
        let da = gram_uplo[uplo_u_index(a, a)];
        let db = gram_uplo[uplo_u_index(b, b)];
        da.total_cmp(&db).then_with(|| a.cmp(&b))
    });

    // Baseline elementwise RNE on unpinned columns (pinned columns stay exact 0-ULP `w[c]`).
    let mut q_rne = w.to_vec();
    for &c in &free_cols {
        q_rne[c] = quantize(w[c]);
    }

    let m = free_cols.len();
    let mut g_perm = vec![0.0_f64; uplo_u_packed_len(m)];
    let mut dmax = 0.0_f64;
    for j in 0..m {
        let cj = free_cols[j];
        let diag = gram_uplo[uplo_u_index(cj, cj)].max(0.0);
        dmax = dmax.max(diag);
        for i in 0..=j {
            let ci = free_cols[i];
            g_perm[uplo_u_index(i, j)] = gram_entry(gram_uplo, ci, cj);
        }
    }
    if dmax <= 1.0e-30 {
        return Ok(q_rne);
    }

    // Factorize `G_perm` (`uplo='U'`), adding minimal jitter only if rank-deficient.
    let r_perm = match factorize_uplo_u_cholesky_exact_no_ridge(m, &g_perm) {
        Ok(r) => r,
        Err(_) => {
            let jitter = (dmax * 1.0e-12).max(1.0e-18);
            let mut g_jit = g_perm;
            for i in 0..m {
                g_jit[uplo_u_index(i, i)] += jitter;
            }
            match factorize_uplo_u_cholesky_exact_no_ridge(m, &g_jit) {
                Ok(r) => r,
                Err(_) => return Ok(q_rne),
            }
        }
    };

    // Backward Cholesky Babai Nearest-Plane sweep:
    // `w_i_adj = w_i - (1 / R_{i,i}) * sum_{j = i+1..m} R_{i,j} * (q_j - w_j)`, `q_i = Q(w_i_adj)`.
    let mut q_perm = vec![0.0_f64; m];
    let mut err_perm = vec![0.0_f64; m];
    for i in (0..m).rev() {
        let wi = w[free_cols[i]];
        let r_ii = r_perm[uplo_u_index(i, i)];
        let mut corr = 0.0_f64;
        for j in (i + 1)..m {
            corr += r_perm[uplo_u_index(i, j)] * err_perm[j];
        }
        let target = if r_ii > 1.0e-15 { wi - corr / r_ii } else { wi };
        let qi = quantize(target);
        q_perm[i] = qi;
        err_perm[i] = qi - wi;
    }

    let mut q_babai = w.to_vec();
    for (p_idx, &orig_c) in free_cols.iter().enumerate() {
        q_babai[orig_c] = q_perm[p_idx];
    }

    // Monotone safeguard: never worsen Gram distortion relative to elementwise RNE.
    let loss_babai = gram_quantization_loss_uplo_u(gram_uplo, w, &q_babai);
    let loss_rne = gram_quantization_loss_uplo_u(gram_uplo, w, &q_rne);
    if loss_babai.is_finite() && loss_babai <= loss_rne + 1.0e-30 {
        Ok(q_babai)
    } else {
        Ok(q_rne)
    }
}

/// Curvature-ordered backward Cholesky Babai Nearest-Plane (`GPTQ`) `f64 -> f32` quantizer for
/// `w_ro_lr_f32`, `g_di_lr`, and `t_reflections.gain_{l,r}_f32`.
///
/// Columns `0..unlock_from_col` (`Arena 0..t-1`) remain bit-for-bit untouched (`0-ULP`).
pub fn babai_nearest_plane_uplo_u_f32(
    gram_uplo: &[f64],
    w: &[f64],
    unlock_from_col: usize,
) -> Result<Vec<f64>, TrainError> {
    let dim = w.len();
    let start = unlock_from_col.min(dim);
    let mut pinned = vec![false; dim];
    pinned[..start].fill(true);
    babai_nearest_plane_pinned_core(gram_uplo, w, &pinned, quantize_wire_f32)
}

/// Curvature-ordered backward Cholesky Babai Nearest-Plane (`GPTQ`) `f64 -> fp16` quantizer for
/// `w_ro_head_fp16[1..8]` (`Arena 0..t-1` prefix `0..unlock_from_col` untouched at `0-ULP`).
pub fn babai_nearest_plane_uplo_u_fp16(
    gram_uplo: &[f64],
    w: &[f64],
    unlock_from_col: usize,
) -> Result<Vec<f64>, TrainError> {
    let dim = w.len();
    let start = unlock_from_col.min(dim);
    let mut pinned = vec![false; dim];
    pinned[..start].fill(true);
    babai_nearest_plane_pinned_core(gram_uplo, w, &pinned, quantize_wire_fp16)
}

/// Curvature-ordered backward Cholesky Babai Nearest-Plane (`GPTQ`) `f64 -> fp16` quantizer with
/// an explicit `pinned_mask` (`pinned_mask[i] == true` stays exact `0-ULP`, e.g. `AFARS`
/// `y_knots[anchor_idx] === 0.0` or `Head 0` linear-mute anchors).
pub fn babai_nearest_plane_uplo_u_fp16_pinned(
    gram_uplo: &[f64],
    w: &[f64],
    pinned_mask: &[bool],
) -> Result<Vec<f64>, TrainError> {
    babai_nearest_plane_pinned_core(gram_uplo, w, pinned_mask, quantize_wire_fp16)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_correlated_ill_conditioned_gram(dim: usize) -> Vec<f64> {
        let mut g = vec![0.0_f64; uplo_u_packed_len(dim)];
        for j in 0..dim {
            let sj = 0.3 + 4.5 * ((j as f64) / (dim.max(2) as f64));
            for i in 0..=j {
                let si = 0.3 + 4.5 * ((i as f64) / (dim.max(2) as f64));
                let rho = if i == j {
                    1.0 + 1.0e-5
                } else {
                    0.96_f64.powi((j - i) as i32)
                };
                g[uplo_u_index(i, j)] = si * sj * rho;
            }
        }
        g
    }

    #[test]
    fn test_babai_gptq_strictly_beats_rne_on_f32_and_fp16_with_0ulp_prefix_and_anchor_pins() {
        let dim = 16_usize;
        let g = build_correlated_ill_conditioned_gram(dim);
        let make_w = |seed: usize| -> Vec<f64> {
            (0..dim)
                .map(|i| {
                    let x = ((i + 1) as f64) * (0.371_928_3 + 0.193 * (seed as f64))
                        + 0.133_711_9 * ((seed + 1) as f64);
                    1.35 * x.sin() + 0.42 * (2.3 * x).cos()
                })
                .collect()
        };

        // 1. `f64 -> fp16` Babai beats blind `fp16` RNE sharply across 16 deterministic vectors.
        let mut sum_babai_16 = 0.0_f64;
        let mut sum_rne_16 = 0.0_f64;
        for seed in 0..16 {
            let w = make_w(seed);
            let q_fp16 = babai_nearest_plane_uplo_u_fp16(&g, &w, 0).unwrap();
            let rne_fp16: Vec<f64> = w.iter().map(|&v| quantize_wire_fp16(v)).collect();
            let lb = gram_quantization_loss_uplo_u(&g, &w, &q_fp16);
            let lr = gram_quantization_loss_uplo_u(&g, &w, &rne_fp16);
            assert!(lb <= lr + 1.0e-24);
            for &v in &q_fp16 {
                assert_eq!(v.to_bits(), quantize_wire_fp16(v).to_bits());
            }
            sum_babai_16 += lb;
            sum_rne_16 += lr;
        }
        assert!(
            sum_babai_16 < 0.25 * sum_rne_16,
            "fp16 Babai must sharply beat RNE: babai={sum_babai_16:.3e} rne={sum_rne_16:.3e}"
        );

        // 2. `f64 -> f32` Babai beats blind `f32` RNE while keeping `0..6` (`Arena 0..t-1`) 0-ULP!
        let unlock = 6_usize;
        let mut sum_babai_32 = 0.0_f64;
        let mut sum_rne_32 = 0.0_f64;
        for seed in 0..16 {
            let w = make_w(seed);
            let q_f32 = babai_nearest_plane_uplo_u_f32(&g, &w, unlock).unwrap();
            let mut rne_f32 = w.clone();
            for c in unlock..dim {
                rne_f32[c] = quantize_wire_f32(w[c]);
            }
            for c in 0..unlock {
                assert_eq!(
                    q_f32[c].to_bits(),
                    w[c].to_bits(),
                    "locked prefix col {c} must remain 0-ULP untouched"
                );
            }
            for c in unlock..dim {
                assert_eq!(q_f32[c].to_bits(), quantize_wire_f32(q_f32[c]).to_bits());
            }
            let lb = gram_quantization_loss_uplo_u(&g, &w, &q_f32);
            let lr = gram_quantization_loss_uplo_u(&g, &w, &rne_f32);
            assert!(lb <= lr + 1.0e-24);
            sum_babai_32 += lb;
            sum_rne_32 += lr;
        }
        assert!(
            sum_babai_32 < 0.25 * sum_rne_32,
            "f32 Babai must sharply beat RNE: babai={sum_babai_32:.3e} rne={sum_rne_32:.3e}"
        );

        // 3. Pinned `fp16` Babai keeps `y_knots[anchor_idx] === 0.0` exact at `0-ULP`.
        let w = make_w(1);
        let mut w_knot = w.clone();
        w_knot[4] = 0.0;
        let mut pinned = vec![false; dim];
        pinned[4] = true;
        let q_pin = babai_nearest_plane_uplo_u_fp16_pinned(&g, &w_knot, &pinned).unwrap();
        assert_eq!(q_pin[4].to_bits(), 0.0_f64.to_bits());
        let mut rne_pin = w_knot.clone();
        for c in 0..dim {
            if !pinned[c] {
                rne_pin[c] = quantize_wire_fp16(w_knot[c]);
            }
        }
        assert!(
            gram_quantization_loss_uplo_u(&g, &w_knot, &q_pin)
                < gram_quantization_loss_uplo_u(&g, &w_knot, &rne_pin)
        );

        // 4. Degenerate / error guards.
        assert!(
            babai_nearest_plane_uplo_u_f32(&[], &[], 0)
                .unwrap()
                .is_empty()
        );
        assert!(babai_nearest_plane_uplo_u_f32(&g[..4], &w, 0).is_err());
        let mut w_nan = w;
        w_nan[0] = f64::NAN;
        assert!(babai_nearest_plane_uplo_u_f32(&g, &w_nan, 0).is_err());
        assert_eq!(quantize_wire_f32(f64::NAN), 0.0);
        assert_eq!(quantize_wire_fp16(f64::INFINITY), 0.0);
    }
}
