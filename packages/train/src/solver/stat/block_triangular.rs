//! `< 0.2 ms` Block-Triangular Residual `STAT` `uplo='U'` solver and zero-WAV per-stem sufficient
//! statistic merger (`ADR-0030`, `REQ-5.3`, `REQ-5.6`, `ref[container.proj.stat-uplo-u]`).
//!
//! Solves sequential nested readout blocks $t \in \{0, 1, 2, 3\}$ (`[30, 28, 56, 112]`, sum `226 <= 256`):
//! $$G_{tt} w_t^* = c_t - \sum_{j < t} G_{tj} w_j^*$$
//! guaranteeing zero lower-tier mutations (`0` `PrefixOverride` bytes) and exact agreement (`< 1e-10`)
//! with sequential residual `VarPro`.

use crate::error::TrainError;
use crate::linalg::cholesky::{
    factorize_uplo_u_cholesky, solve_factorized_uplo_u, solve_uplo_u_cholesky,
};
use crate::solver::varpro::{SONA_V5_TIER_BLOCK_DIMS, SONA_V5_TIER_CUMULATIVE_DIMS};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

/// Maximum `STAT` Gram dimension (`256`, matching `Wide192` / `Ozaki` `256 x 256` upper-triangular tiles).
pub const STAT_MAX_DIM: usize = 256;

/// Canonical SONA v5.0 nested block widths `[30, 28, 56, 112]` (cumulative `[30, 58, 114, 226]`).
pub const STAT_SONA_V5_BLOCK_DIMS: [usize; 4] = SONA_V5_TIER_BLOCK_DIMS;

const _: () = assert!(SONA_V5_TIER_CUMULATIVE_DIMS[3] == 226);
const _: () = assert!(SONA_V5_TIER_CUMULATIVE_DIMS[3] <= STAT_MAX_DIM);

/// Frozen-feature Block-Triangular `uplo='U'` `STAT` sufficient-statistic payload (`<= 256` dims).
#[derive(Clone, Debug, PartialEq)]
pub struct BlockTriangularStatPayload {
    /// Active basis dimension (`30`, `58`, `114`, or `226 <= 256`).
    pub dim: usize,
    /// Ordered nested tier block widths summing to `dim` (e.g., `[30, 28, 56, 112]`).
    pub block_dims: Vec<usize>,
    /// Packed `uplo='U'` Left Gram matrix (`dim * (dim + 1) / 2` `f64` elements).
    pub gram_l: Vec<f64>,
    /// Packed `uplo='U'` Right Gram matrix (`dim * (dim + 1) / 2` `f64` elements).
    pub gram_r: Vec<f64>,
    /// Left channel cross-correlation RHS vector `c_L = Psi_L^T y_L` (`dim`).
    pub rhs_l: Vec<f64>,
    /// Right channel cross-correlation RHS vector `c_R = Psi_R^T y_R` (`dim`).
    pub rhs_r: Vec<f64>,
    /// Canonical `DNAM-GRAM-INPUT-V3` SHA-256 transcript digest of the contracted inputs.
    pub input_digest_v3: [u8; 32],
    /// `true` when Left and Right share an identical Gram matrix (`mono_4lane`).
    pub mono_shared_gram: bool,
}

impl BlockTriangularStatPayload {
    /// Validates packed `uplo='U'` dimensions and block-sum invariants.
    pub fn validate(&self) -> Result<(), TrainError> {
        if self.dim == 0 || self.dim > STAT_MAX_DIM {
            return Err(TrainError::InvalidDimensions {
                context: "BlockTriangularStatPayload::dim",
                expected: STAT_MAX_DIM,
                actual: self.dim,
            });
        }
        let sum_blocks: usize = self.block_dims.iter().sum();
        if sum_blocks != self.dim {
            return Err(TrainError::InvalidDimensions {
                context: "BlockTriangularStatPayload::block_dims",
                expected: self.dim,
                actual: sum_blocks,
            });
        }
        let packed = uplo_u_packed_len(self.dim);
        if self.gram_l.len() != packed || self.gram_r.len() != packed {
            return Err(TrainError::InvalidDimensions {
                context: "BlockTriangularStatPayload::gram",
                expected: packed,
                actual: self.gram_l.len().min(self.gram_r.len()),
            });
        }
        if self.rhs_l.len() != self.dim || self.rhs_r.len() != self.dim {
            return Err(TrainError::InvalidDimensions {
                context: "BlockTriangularStatPayload::rhs",
                expected: self.dim,
                actual: self.rhs_l.len().min(self.rhs_r.len()),
            });
        }
        Ok(())
    }

    /// Solves stereo `(w_l, w_r)` across all nested blocks in `< 0.2 ms` via Block-Triangular
    /// Residual `STAT` (`G_tt w_t* = c_t - sum_{j < t} G_tj w_j*`, `0` `PrefixOverride`).
    pub fn solve_stereo(&self, ridge_rel: f64) -> Result<(Vec<f64>, Vec<f64>), TrainError> {
        self.validate()?;
        if self.mono_shared_gram {
            if self.rhs_l == self.rhs_r {
                let w_l = solve_block_triangular_stat_1ch(
                    &self.gram_l,
                    &self.rhs_l,
                    &self.block_dims,
                    ridge_rel,
                )?;
                let w_r = w_l.clone();
                return Ok((w_l, w_r));
            }
            return solve_block_triangular_stat_shared_gram_2ch(
                &self.gram_l,
                &self.rhs_l,
                &self.rhs_r,
                &self.block_dims,
                ridge_rel,
            );
        }
        let w_l = solve_block_triangular_stat_1ch(
            &self.gram_l,
            &self.rhs_l,
            &self.block_dims,
            ridge_rel,
        )?;
        let w_r = solve_block_triangular_stat_1ch(
            &self.gram_r,
            &self.rhs_r,
            &self.block_dims,
            ridge_rel,
        )?;
        Ok((w_l, w_r))
    }
}

/// Solves a single-channel `uplo='U'` Block-Triangular Residual `STAT` system sequentially across
/// `block_dims`:
/// $$G_{tt} w_t^* = c_t - \sum_{j < t} G_{tj} w_j^*$$
/// using `f64` `uplo='U'` Cholesky on each diagonal block $G_{tt}$ (`< 0.1 ms` for `[30, 28, 56, 112]`).
pub fn solve_block_triangular_stat_1ch(
    gram_uplo: &[f64],
    rhs: &[f64],
    block_dims: &[usize],
    ridge_rel: f64,
) -> Result<Vec<f64>, TrainError> {
    let dim: usize = block_dims.iter().sum();
    let expected_packed = uplo_u_packed_len(dim);
    if gram_uplo.len() != expected_packed || rhs.len() != dim {
        return Err(TrainError::InvalidDimensions {
            context: "solve_block_triangular_stat_1ch",
            expected: expected_packed,
            actual: gram_uplo.len(),
        });
    }

    let mut w = vec![0.0_f64; dim];
    let mut offset = 0_usize;
    let mut g_tt = Vec::new();
    let mut b_t = Vec::new();

    for &d_t in block_dims {
        if d_t == 0 {
            continue;
        }
        let packed_t = uplo_u_packed_len(d_t);
        g_tt.resize(packed_t, 0.0);
        b_t.resize(d_t, 0.0);

        let mut dmax = 0.0_f64;
        for lc in 0..d_t {
            let gc = offset + lc;
            let col_off_full = uplo_u_index(0, gc);
            // Residual RHS: b_t[lc] = c_t[lc] - sum_{prev < offset} G[prev, gc] * w[prev].
            let mut acc = rhs[gc];
            if offset > 0 {
                let cross_col = &gram_uplo[col_off_full..col_off_full + offset];
                let w_prev = &w[..offset];
                let mut s0 = 0.0_f64;
                let mut s1 = 0.0_f64;
                let mut k = 0_usize;
                while k + 2 <= offset {
                    s0 += cross_col[k] * w_prev[k];
                    s1 += cross_col[k + 1] * w_prev[k + 1];
                    k += 2;
                }
                if k < offset {
                    s0 += cross_col[k] * w_prev[k];
                }
                acc -= s0 + s1;
            }
            b_t[lc] = acc;

            // Extract upper-triangular diagonal block G_tt[:, lc] directly from contiguous slice!
            let dst_off = uplo_u_index(0, lc);
            g_tt[dst_off..dst_off + lc + 1]
                .copy_from_slice(&gram_uplo[col_off_full + offset..col_off_full + offset + lc + 1]);
            dmax = dmax.max(g_tt[dst_off + lc]);
        }

        let ridge = if dmax > 0.0 {
            (dmax * ridge_rel.max(0.0)).max(1.0e-12)
        } else {
            1.0
        };
        let w_t = solve_uplo_u_cholesky(&g_tt, &b_t, ridge)?;
        w[offset..offset + d_t].copy_from_slice(&w_t);
        offset += d_t;
    }

    Ok(w)
}

/// Solves a shared-Gram stereo (`rhs_l != rhs_r`) `uplo='U'` Block-Triangular Residual `STAT`
/// system by factoring each diagonal block $G_{tt}$ once and back-substituting both stereo
/// channels with `0-ULP` parity against [`solve_block_triangular_stat_1ch`].
fn solve_block_triangular_stat_shared_gram_2ch(
    gram_uplo: &[f64],
    rhs_l: &[f64],
    rhs_r: &[f64],
    block_dims: &[usize],
    ridge_rel: f64,
) -> Result<(Vec<f64>, Vec<f64>), TrainError> {
    let dim: usize = block_dims.iter().sum();
    let expected_packed = uplo_u_packed_len(dim);
    if gram_uplo.len() != expected_packed || rhs_l.len() != dim || rhs_r.len() != dim {
        return Err(TrainError::InvalidDimensions {
            context: "solve_block_triangular_stat_shared_gram_2ch",
            expected: expected_packed,
            actual: gram_uplo.len(),
        });
    }

    let mut w_l = vec![0.0_f64; dim];
    let mut w_r = vec![0.0_f64; dim];
    let mut offset = 0_usize;
    let mut g_tt = Vec::new();
    let mut b_l = Vec::new();
    let mut b_r = Vec::new();

    for &d_t in block_dims {
        if d_t == 0 {
            continue;
        }
        let packed_t = uplo_u_packed_len(d_t);
        g_tt.resize(packed_t, 0.0);
        b_l.resize(d_t, 0.0);
        b_r.resize(d_t, 0.0);

        let mut dmax = 0.0_f64;
        for lc in 0..d_t {
            let gc = offset + lc;
            let col_off_full = uplo_u_index(0, gc);
            let mut acc_l = rhs_l[gc];
            let mut acc_r = rhs_r[gc];
            if offset > 0 {
                let cross_col = &gram_uplo[col_off_full..col_off_full + offset];
                let wl_prev = &w_l[..offset];
                let wr_prev = &w_r[..offset];
                let (mut sl0, mut sl1) = (0.0_f64, 0.0_f64);
                let (mut sr0, mut sr1) = (0.0_f64, 0.0_f64);
                let mut k = 0_usize;
                while k + 2 <= offset {
                    let g0 = cross_col[k];
                    let g1 = cross_col[k + 1];
                    sl0 += g0 * wl_prev[k];
                    sl1 += g1 * wl_prev[k + 1];
                    sr0 += g0 * wr_prev[k];
                    sr1 += g1 * wr_prev[k + 1];
                    k += 2;
                }
                if k < offset {
                    let g0 = cross_col[k];
                    sl0 += g0 * wl_prev[k];
                    sr0 += g0 * wr_prev[k];
                }
                acc_l -= sl0 + sl1;
                acc_r -= sr0 + sr1;
            }
            b_l[lc] = acc_l;
            b_r[lc] = acc_r;

            let dst_off = uplo_u_index(0, lc);
            g_tt[dst_off..dst_off + lc + 1]
                .copy_from_slice(&gram_uplo[col_off_full + offset..col_off_full + offset + lc + 1]);
            dmax = dmax.max(g_tt[dst_off + lc]);
        }

        let ridge = if dmax > 0.0 {
            (dmax * ridge_rel.max(0.0)).max(1.0e-12)
        } else {
            1.0
        };
        let r_upper = factorize_uplo_u_cholesky(d_t, &g_tt, ridge)?;
        let wt_l = solve_factorized_uplo_u(d_t, &r_upper, &b_l)?;
        let wt_r = solve_factorized_uplo_u(d_t, &r_upper, &b_r)?;
        w_l[offset..offset + d_t].copy_from_slice(&wt_l);
        w_r[offset..offset + d_t].copy_from_slice(&wt_r);
        offset += d_t;
    }

    Ok((w_l, w_r))
}

/// Per-stem toggleable sufficient-statistic capsule for `< 0.2 ms` zero-WAV `.dnam-proj` Vault
/// stem-toggle and trim re-solves (`REQ-5.3`, `ref[container.proj.stat-uplo-u]`).
#[derive(Clone, Debug)]
pub struct StatStemSufficientStats {
    /// Frozen-feature `uplo='U'` sufficient statistics for this stem.
    pub payload: BlockTriangularStatPayload,
    /// Non-negative stem weight (`1.0` default).
    pub weight: f64,
    /// When `false`, this stem is excluded from the zero-WAV re-solve without re-reading audio.
    pub enabled: bool,
}

/// Merges enabled per-stem `STAT` payloads in canonical index order (`0-ULP` deterministic) and
/// solves stereo Block-Triangular `STAT` in `< 0.2 ms` without reading any WAV audio.
pub fn merge_stat_stems_and_solve(
    stems: &[StatStemSufficientStats],
    ridge_rel: f64,
) -> Result<(BlockTriangularStatPayload, Vec<f64>, Vec<f64>), TrainError> {
    let first = stems.iter().find(|s| s.enabled && s.weight > 0.0).ok_or(
        TrainError::InvalidDimensions {
            context: "merge_stat_stems_and_solve: no enabled stems",
            expected: 1,
            actual: 0,
        },
    )?;
    first.payload.validate()?;

    let dim = first.payload.dim;
    let block_dims = first.payload.block_dims.clone();
    let packed = uplo_u_packed_len(dim);
    let mut gram_l = vec![0.0_f64; packed];
    let mut gram_r = vec![0.0_f64; packed];
    let mut rhs_l = vec![0.0_f64; dim];
    let mut rhs_r = vec![0.0_f64; dim];
    let mut mono_shared_gram = true;

    for stem in stems {
        if !stem.enabled || stem.weight <= 0.0 {
            continue;
        }
        stem.payload.validate()?;
        if stem.payload.dim != dim || stem.payload.block_dims != block_dims {
            return Err(TrainError::InvalidDimensions {
                context: "merge_stat_stems_and_solve: stem dimension mismatch",
                expected: dim,
                actual: stem.payload.dim,
            });
        }
        let w = stem.weight;
        mono_shared_gram &= stem.payload.mono_shared_gram;
        for i in 0..packed {
            gram_l[i] += w * stem.payload.gram_l[i];
            gram_r[i] += w * stem.payload.gram_r[i];
        }
        for i in 0..dim {
            rhs_l[i] += w * stem.payload.rhs_l[i];
            rhs_r[i] += w * stem.payload.rhs_r[i];
        }
    }

    let merged = BlockTriangularStatPayload {
        dim,
        block_dims,
        gram_l,
        gram_r,
        rhs_l,
        rhs_r,
        input_digest_v3: first.payload.input_digest_v3,
        mono_shared_gram,
    };
    let (wl, wr) = merged.solve_stereo(ridge_rel)?;
    Ok((merged, wl, wr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_block_triangular_stat_validation_zero_block_odd_offset_and_errors() {
        let valid = BlockTriangularStatPayload {
            dim: 3,
            block_dims: vec![1, 0, 2],
            gram_l: vec![2.0, 0.1, 3.0, 0.2, 0.3, 4.0],
            gram_r: vec![2.0, 0.1, 3.0, 0.2, 0.3, 4.0],
            rhs_l: vec![1.0, 2.0, 3.0],
            rhs_r: vec![1.0, 2.0, 3.0],
            input_digest_v3: [0; 32],
            mono_shared_gram: true,
        };
        let (wl, wr) = valid.solve_stereo(1e-6).unwrap();
        assert_eq!(wl, wr);

        let zero_g = solve_block_triangular_stat_1ch(&[0.0; 6], &[0.0; 3], &[1, 2], 1e-6).unwrap();
        assert_eq!(zero_g, vec![0.0; 3]);

        let mut bad_dim = valid.clone();
        bad_dim.dim = 0;
        assert!(bad_dim.validate().is_err());

        let mut bad_blocks = valid.clone();
        bad_blocks.block_dims = vec![2, 2];
        assert!(bad_blocks.validate().is_err());

        let mut bad_gram = valid.clone();
        bad_gram.gram_l.pop();
        assert!(bad_gram.validate().is_err());

        let mut bad_rhs = valid.clone();
        bad_rhs.rhs_r.pop();
        assert!(bad_rhs.validate().is_err());

        assert!(solve_block_triangular_stat_1ch(&[1.0], &[1.0, 2.0], &[2], 1e-6).is_err());

        let disabled = StatStemSufficientStats {
            payload: valid.clone(),
            weight: 1.0,
            enabled: false,
        };
        assert!(merge_stat_stems_and_solve(core::slice::from_ref(&disabled), 1e-6).is_err());

        let s_ok = StatStemSufficientStats {
            payload: valid.clone(),
            weight: 1.0,
            enabled: true,
        };
        let mut p2 = valid.clone();
        p2.dim = 2;
        p2.block_dims = vec![2];
        p2.gram_l = vec![1.0, 0.0, 1.0];
        p2.gram_r = vec![1.0, 0.0, 1.0];
        p2.rhs_l = vec![1.0, 1.0];
        p2.rhs_r = vec![1.0, 1.0];
        let s_mismatch = StatStemSufficientStats {
            payload: p2,
            weight: 1.0,
            enabled: true,
        };
        assert!(merge_stat_stems_and_solve(&[s_ok, disabled, s_mismatch], 1e-6).is_err());
    }

    #[test]
    fn test_shared_gram_stereo_solve_is_0ulp_exact_against_independent_1ch_solves() {
        let block_dims = STAT_SONA_V5_BLOCK_DIMS.to_vec();
        let dim: usize = block_dims.iter().sum();
        let packed = uplo_u_packed_len(dim);
        let mut gram = vec![0.0_f64; packed];
        for j in 0..dim {
            for i in 0..=j {
                let idx = uplo_u_index(i, j);
                gram[idx] = if i == j {
                    2.5 + 0.03 * (j as f64)
                } else {
                    0.02 / ((1 + j - i) as f64)
                };
            }
        }
        let rhs_l: Vec<f64> = (0..dim).map(|i| ((i as f64) * 0.17).sin()).collect();
        let rhs_r: Vec<f64> = (0..dim).map(|i| ((i as f64) * 0.23).cos()).collect();
        let payload = BlockTriangularStatPayload {
            dim,
            block_dims: block_dims.clone(),
            gram_l: gram.clone(),
            gram_r: gram.clone(),
            rhs_l: rhs_l.clone(),
            rhs_r: rhs_r.clone(),
            input_digest_v3: [0; 32],
            mono_shared_gram: true,
        };
        let (wl, wr) = payload.solve_stereo(1.0e-6).unwrap();
        let ref_l = solve_block_triangular_stat_1ch(&gram, &rhs_l, &block_dims, 1.0e-6).unwrap();
        let ref_r = solve_block_triangular_stat_1ch(&gram, &rhs_r, &block_dims, 1.0e-6).unwrap();
        for i in 0..dim {
            assert_eq!(wl[i].to_bits(), ref_l[i].to_bits(), "L mismatch at {i}");
            assert_eq!(wr[i].to_bits(), ref_r[i].to_bits(), "R mismatch at {i}");
        }
    }
}
