//! Audio-Gram-whitened `PiSSA-DoRA` magnitude-direction readout basis construction for `Strip 0`
//! `w_ro_head[0..8]` (`ADR-0030`, `REQ-1.6`, `REQ-1.9`,
//! `ref[train.pipeline.backbone-trajectory-opt]`, `ref[train.pipeline.control-projection-fit]`).
//!
//! Partitions the rank-8 `SO(8)` adapter into:
//! - Head `0`: radial magnitude / `0-ULP` linear-mute carrier pinned along `w_base` when active,
//! - Heads `1..8`: `\tilde{G}_0`-orthonormal directional timbre vectors strictly `\tilde{G}_0`-orthogonal
//!   to `w_base` extracted via sequential subspace-novelty `1.5-Entmax` and completed by
//!   `\tilde{G}_0`-Gram–Schmidt over whitened canonical tap patterns.

use dnam_kernels::SONA_V5_FEATURES_PER_STRIP;
use dnam_vm::bin::AFARS_Z_HEAD_DIM;

use crate::error::TrainError;
use crate::linalg::cholesky::factorize_uplo_u_cholesky_exact_no_ridge;
use crate::solver::model::SonaV5StripF64;
use crate::solver::varpro::{babai_nearest_plane_uplo_u_fp16, quantize_wire_fp16};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::attention::{SubspaceNoveltyCandidate, extract_subspace_novelty_heads};
use super::canonical_tap_mode_head_pattern_28;

/// Relative metric Gram ridge (`1e-2 * max_i G_{0,ii}`) bounding `\kappa(R_c) <= 10` during
/// inverse-Cholesky unwhitening so quiet tap columns never blow up `fp16` `w_ro_head` magnitudes.
pub const METRIC_GRAM_REL_RIDGE: f64 = 1.0e-2;

/// Maximum absolute `w_ro_head` entry magnitude enforced via uniform directional rescaling (`4.0`),
/// preserving exact `\tilde{G}_0`-orthogonality and `\kappa(B_{1..7}^T \tilde{G}_0 B_{1..7}) == 1`.
pub const PISSA_DORA_MAX_HEAD_ABS: f64 = 4.0;

const MIN_ACTIVE_BASE_NORM: f64 = 1.0e-6;
const HEAD_VEC_LEN: usize = 2 * SONA_V5_FEATURES_PER_STRIP;
/// Minimum non-collinear residual variance fraction `R_{ii}^2 / \tilde{G}_{ii} = 1 / VIF_i`
/// (`VIF_i <= 4.0`) for a column to count as an independent active audio pivot.
const NON_COLLINEAR_PIVOT_FRAC_SQ: f64 = 0.25;
/// Minimum independent active feature columns (`>= 50%` of the 28-feature strip = `14`) required
/// to unwhiten zero-base (`w_base == 0`) canonical tap completions through `R^{-1}` without
/// amplifying collinear zero-drive post-saturation tap duplicates (`c=8..27`, leaving only `<= 8`
/// independent pre-drive taps).
const MIN_WHITENED_ZERO_BASE_ACTIVE_COLS: usize = SONA_V5_FEATURES_PER_STRIP / 2;

const _: () = assert!(METRIC_GRAM_REL_RIDGE > 0.0 && METRIC_GRAM_REL_RIDGE <= 0.1);
const _: () = assert!(PISSA_DORA_MAX_HEAD_ABS >= 1.0 && PISSA_DORA_MAX_HEAD_ABS <= 16.0);
const _: () = assert!(NON_COLLINEAR_PIVOT_FRAC_SQ > 0.0 && NON_COLLINEAR_PIVOT_FRAC_SQ < 1.0);
const _: () = assert!(
    MIN_WHITENED_ZERO_BASE_ACTIVE_COLS > AFARS_Z_HEAD_DIM
        && MIN_WHITENED_ZERO_BASE_ACTIVE_COLS < SONA_V5_FEATURES_PER_STRIP
);

/// Adds `METRIC_GRAM_REL_RIDGE * max_i G_{ii}` diagonal regularization to an unregularized
/// `28 x 28` `uplo='U'` channel Gram matrix, returning `\tilde{G}_c` and its `max_diag`.
#[must_use]
pub(super) fn regularize_metric_gram_28(gram_raw: &[f64]) -> (Vec<f64>, f64) {
    let dim = SONA_V5_FEATURES_PER_STRIP;
    let expected = uplo_u_packed_len(dim);
    let mut g = if gram_raw.len() == expected {
        gram_raw.to_vec()
    } else {
        vec![0.0_f64; expected]
    };
    let mut max_diag = 0.0_f64;
    for c in 0..dim {
        let d = g[uplo_u_index(c, c)];
        if d.is_finite() && d > max_diag {
            max_diag = d;
        }
    }
    let ridge = (max_diag * METRIC_GRAM_REL_RIDGE).max(1.0e-12);
    for c in 0..dim {
        g[uplo_u_index(c, c)] += ridge;
    }
    (g, max_diag.max(ridge))
}

/// Evaluates upper-triangular whitening `u = R * v` for a `28`-element vector (`R^T R = \tilde{G}`).
#[inline]
pub(super) fn whiten_28(r_upper: &[f64], v: &[f64; SONA_V5_FEATURES_PER_STRIP]) -> [f64; 28] {
    let mut u = [0.0_f64; SONA_V5_FEATURES_PER_STRIP];
    for i in 0..SONA_V5_FEATURES_PER_STRIP {
        let mut sum = 0.0_f64;
        for (j, &vj) in v.iter().enumerate().skip(i) {
            sum += r_upper[uplo_u_index(i, j)] * vj;
        }
        u[i] = sum;
    }
    u
}

/// Evaluates upper-triangular inverse unwhitening `v = R^{-1} * u` (`R * v = u`) via backward
/// substitution so `(R^{-1} u_j)^T \tilde{G} (R^{-1} u_k) = u_j^T u_k`.
#[inline]
pub(super) fn unwhiten_28(r_upper: &[f64], u: &[f64; SONA_V5_FEATURES_PER_STRIP]) -> [f64; 28] {
    let mut v = [0.0_f64; SONA_V5_FEATURES_PER_STRIP];
    for i in (0..SONA_V5_FEATURES_PER_STRIP).rev() {
        let mut rhs = u[i];
        for j in (i + 1)..SONA_V5_FEATURES_PER_STRIP {
            rhs -= r_upper[uplo_u_index(i, j)] * v[j];
        }
        let diag = r_upper[uplo_u_index(i, i)];
        v[i] = if diag.abs() > 1.0e-15 {
            rhs / diag
        } else {
            0.0
        };
    }
    v
}

/// Cholesky metric whitener `R^T R = \tilde{G}_0` for `Strip 0` (`28`-D mono or `56`-D stereo).
pub(super) struct MetricWhitener {
    pub r_l: Vec<f64>,
    pub r_r: Vec<f64>,
    pub is_stereo: bool,
    pub max_diag: f64,
}

impl MetricWhitener {
    /// Builds `uplo='U'` Cholesky whitening factors from raw `ReferencePivot` channel Grams.
    pub(super) fn build(
        gram_l_raw: &[f64],
        gram_r_raw: Option<&[f64]>,
        is_stereo: bool,
    ) -> Result<Self, TrainError> {
        let (gl_reg, max_dl) = regularize_metric_gram_28(gram_l_raw);
        let r_l = factorize_uplo_u_cholesky_exact_no_ridge(SONA_V5_FEATURES_PER_STRIP, &gl_reg)?;
        let (r_r, max_dr) = if is_stereo {
            if let Some(gr_raw) = gram_r_raw {
                let (gr_reg, md_r) = regularize_metric_gram_28(gr_raw);
                let rr =
                    factorize_uplo_u_cholesky_exact_no_ridge(SONA_V5_FEATURES_PER_STRIP, &gr_reg)?;
                (rr, md_r)
            } else {
                (r_l.clone(), max_dl)
            }
        } else {
            (r_l.clone(), max_dl)
        };
        Ok(Self {
            r_l,
            r_r,
            is_stereo,
            max_diag: max_dl.max(max_dr),
        })
    }

    #[inline]
    pub(super) fn dim(&self) -> usize {
        if self.is_stereo {
            HEAD_VEC_LEN
        } else {
            SONA_V5_FEATURES_PER_STRIP
        }
    }

    /// Counts excited, non-collinear Cholesky columns (`\tilde{G}_{ii} > 2 * lambda_metric` and
    /// scale-invariant `R_{ii}^2 / \tilde{G}_{ii} = 1 - R_{mult,i}^2 = 1 / VIF_i >= 0.25`,
    /// `VIF_i <= 4.0`) to distinguish identical-lane collinearity from diagonal scale spread.
    pub(super) fn active_gram_rank(&self) -> usize {
        let floor_sq = 2.0 * METRIC_GRAM_REL_RIDGE * self.max_diag.max(1.0e-12);
        let is_independent_active = |r: &[f64], i: usize| -> bool {
            let mut g_ii = 0.0_f64;
            for k in 0..=i {
                let rik = r[uplo_u_index(k, i)];
                g_ii += rik * rik;
            }
            let r_ii = r[uplo_u_index(i, i)];
            g_ii > floor_sq && (r_ii * r_ii) >= NON_COLLINEAR_PIVOT_FRAC_SQ * g_ii
        };
        (0..SONA_V5_FEATURES_PER_STRIP)
            .filter(|&i| {
                is_independent_active(&self.r_l, i)
                    || (self.is_stereo && is_independent_active(&self.r_r, i))
            })
            .count()
    }

    /// Maps physical `(dw_l, dw_r)` into whitened coordinates `\tilde{v} = R v`.
    pub(super) fn whiten_pair(
        &self,
        dw_l: &[f64; SONA_V5_FEATURES_PER_STRIP],
        dw_r: &[f64; SONA_V5_FEATURES_PER_STRIP],
    ) -> Vec<f64> {
        let ul = whiten_28(&self.r_l, dw_l);
        if self.is_stereo {
            let ur = whiten_28(&self.r_r, dw_r);
            let mut out = Vec::with_capacity(HEAD_VEC_LEN);
            out.extend_from_slice(&ul);
            out.extend_from_slice(&ur);
            out
        } else {
            ul.to_vec()
        }
    }

    /// Maps a whitened vector back into physical `(b_l, b_r) = (R_l^{-1} u_l, R_r^{-1} u_r)`.
    pub(super) fn unwhiten_to_lr(&self, u: &[f64]) -> ([f64; 28], [f64; 28]) {
        let mut ul = [0.0_f64; SONA_V5_FEATURES_PER_STRIP];
        ul.copy_from_slice(&u[..SONA_V5_FEATURES_PER_STRIP]);
        let bl = unwhiten_28(&self.r_l, &ul);
        if self.is_stereo {
            let mut ur = [0.0_f64; SONA_V5_FEATURES_PER_STRIP];
            ur.copy_from_slice(&u[SONA_V5_FEATURES_PER_STRIP..HEAD_VEC_LEN]);
            let br = unwhiten_28(&self.r_r, &ur);
            (bl, br)
        } else {
            (bl, bl)
        }
    }
}

/// Writes `\tilde{G}_0`-whitened `PiSSA-DoRA` `w_ro_head[0..8]` into `strip` using off-pivot
/// displacements `(dw_l, dw_r, r2, audibility)` and returns the count of extracted empirical heads.
pub(super) fn assemble_pissa_dora_heads(
    strip: &mut SonaV5StripF64,
    whitener: &MetricWhitener,
    observations: &[([f64; 28], [f64; 28], f64, f64)],
    max_empirical_heads: usize,
) -> usize {
    let dim = whitener.dim();
    let base_l = strip.w_ro_lr[0];
    let base_r = if whitener.is_stereo {
        strip.w_ro_lr[1]
    } else {
        strip.w_ro_lr[0]
    };
    let base_norm_phys = if whitener.is_stereo {
        (base_l.iter().map(|&v| v * v).sum::<f64>() + base_r.iter().map(|&v| v * v).sum::<f64>())
            .sqrt()
    } else {
        base_l.iter().map(|&v| v * v).sum::<f64>().sqrt()
    };
    let pin_head0 = base_norm_phys > MIN_ACTIVE_BASE_NORM;

    let mut u0_whitened: Option<Vec<f64>> = None;
    let mut base_whitened_norm = 0.0_f64;
    if pin_head0 {
        let mut u0 = whitener.whiten_pair(&base_l, &base_r);
        let n0 = u0.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if n0 > 1.0e-12 {
            for v in &mut u0 {
                *v /= n0;
            }
            u0_whitened = Some(u0);
            base_whitened_norm = n0;
        }
    }

    // Build whitened, u0-orthogonal subspace-novelty candidates from off-pivot displacements.
    // Scale each candidate's directional explained variance by its orthogonal energy fraction
    // `eta_perp = ||w_t_perp||^2 / ||w_t||^2` so pure scalar-gain stems (`dw || w_base`,
    // `eta_perp < 0.05`) never amplify numerical projection residuals into directional heads.
    const MIN_DIRECTIONAL_ENERGY_FRAC: f64 = 0.05;
    let mut novelty_cands: Vec<SubspaceNoveltyCandidate> = Vec::with_capacity(observations.len());
    for &(dw_l, dw_r, r2, audibility) in observations {
        let mut w_t = whitener.whiten_pair(&dw_l, &dw_r);
        let raw_sq: f64 = w_t.iter().map(|&v| v * v).sum();
        if raw_sq <= 1.0e-18 {
            continue;
        }
        if let Some(ref u0) = u0_whitened {
            let dot: f64 = w_t.iter().zip(u0).map(|(&a, &b)| a * b).sum();
            for (v, &u0i) in w_t.iter_mut().zip(u0) {
                *v -= dot * u0i;
            }
        }
        let perp_sq: f64 = w_t.iter().map(|&v| v * v).sum();
        let eta_perp = (perp_sq / raw_sq).clamp(0.0, 1.0);
        if u0_whitened.is_some() && eta_perp < MIN_DIRECTIONAL_ENERGY_FRAC {
            continue;
        }
        let nrm = perp_sq.sqrt();
        if nrm > 1.0e-9 {
            for v in &mut w_t {
                *v /= nrm;
            }
            novelty_cands.push(SubspaceNoveltyCandidate {
                unit_dir: w_t,
                explained_r2: r2 * eta_perp,
                audibility,
            });
        }
    }

    let emp_budget = max_empirical_heads.min(if u0_whitened.is_some() {
        AFARS_Z_HEAD_DIM - 1
    } else {
        AFARS_Z_HEAD_DIM
    });
    let emp_unit = extract_subspace_novelty_heads(&novelty_cands, dim, emp_budget);

    // Collect orthonormal basis vectors in whitened space: `[u0, u_1..u_m, u_{m+1}..u_7]`.
    let mut basis_u: Vec<Vec<f64>> = Vec::with_capacity(AFARS_Z_HEAD_DIM);
    let dir_start = if let Some(ref u0) = u0_whitened {
        basis_u.push(u0.clone());
        1_usize
    } else {
        0_usize
    };

    let mut empirical_count = 0_usize;
    for mut cand in emp_unit {
        if basis_u.len() >= AFARS_Z_HEAD_DIM {
            break;
        }
        orthogonalize_against(&mut cand, &basis_u);
        let nrm = cand.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if nrm > 1.0e-6 {
            for v in &mut cand {
                *v /= nrm;
            }
            basis_u.push(cand);
            empirical_count += 1;
        }
    }

    if u0_whitened.is_none() && whitener.active_gram_rank() < MIN_WHITENED_ZERO_BASE_ACTIVE_COLS {
        // When `w_base == 0` over a collinear strip seed (`< 50%` of the 28 features independently
        // excited — e.g. zero-drive unity passthrough where the 20 post-drive/nonlinear taps
        // duplicate the 8 pre-drive filter taps), `R^{-1}` amplifies nullspace tap completions by
        // `1 / sqrt(lambda_metric) = 10x`. Keep empirical novelty directions unwhitened and
        // complete remaining slots in physical tap-mode space at canonical unit norm (`0.25 * sqrt(8)`).
        let target_norm = (AFARS_Z_HEAD_DIM as f64).sqrt() * 0.25;
        let mut phys_basis: Vec<Vec<f64>> = Vec::with_capacity(AFARS_Z_HEAD_DIM);
        for u in basis_u.iter() {
            let (bl, br) = whitener.unwhiten_to_lr(u);
            let mut v = Vec::with_capacity(dim);
            v.extend_from_slice(&bl);
            if whitener.is_stereo {
                v.extend_from_slice(&br);
            }
            orthogonalize_against(&mut v, &phys_basis);
            let nrm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if nrm > 1.0e-9 {
                for x in &mut v {
                    *x /= nrm;
                }
                phys_basis.push(v);
            }
        }
        let mut canonical_phys: Vec<Vec<f64>> = Vec::with_capacity(2 * AFARS_Z_HEAD_DIM);
        for p_idx in 0..AFARS_Z_HEAD_DIM {
            let p28 = canonical_tap_mode_head_pattern_28(p_idx);
            let mut v = Vec::with_capacity(dim);
            v.extend_from_slice(&p28);
            if whitener.is_stereo {
                v.extend_from_slice(&p28);
            }
            canonical_phys.push(v);
        }
        if whitener.is_stereo {
            for p_idx in 0..AFARS_Z_HEAD_DIM {
                let p28 = canonical_tap_mode_head_pattern_28(p_idx);
                let mut v = Vec::with_capacity(dim);
                v.extend_from_slice(&p28);
                for &x in &p28 {
                    v.push(-x);
                }
                canonical_phys.push(v);
            }
        }
        let mut used_phys = vec![false; canonical_phys.len()];
        while phys_basis.len() < AFARS_Z_HEAD_DIM {
            let mut best_idx = None;
            let mut best_norm = -1.0_f64;
            let mut best_vec = Vec::new();
            for (idx, pat) in canonical_phys.iter().enumerate() {
                if used_phys[idx] {
                    continue;
                }
                let mut cand = pat.clone();
                let raw_nrm = cand.iter().map(|&x| x * x).sum::<f64>().sqrt().max(1.0e-12);
                for x in &mut cand {
                    *x /= raw_nrm;
                }
                orthogonalize_against(&mut cand, &phys_basis);
                let nrm = cand.iter().map(|&x| x * x).sum::<f64>().sqrt();
                if nrm > best_norm {
                    best_norm = nrm;
                    best_idx = Some(idx);
                    best_vec = cand;
                }
            }
            if let Some(idx) = best_idx
                && best_norm > 1.0e-6
            {
                used_phys[idx] = true;
                for x in &mut best_vec {
                    *x /= best_norm;
                }
                phys_basis.push(best_vec);
            } else {
                break;
            }
        }
        let inv_s2 = if whitener.is_stereo {
            1.0
        } else {
            core::f64::consts::FRAC_1_SQRT_2
        };
        for (k, v) in phys_basis.iter().take(AFARS_Z_HEAD_DIM).enumerate() {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                let vl = v[f] * target_norm * inv_s2;
                let vr = if whitener.is_stereo {
                    v[SONA_V5_FEATURES_PER_STRIP + f] * target_norm
                } else {
                    vl
                };
                strip.w_ro_head[k][0][f] =
                    vl.clamp(-PISSA_DORA_MAX_HEAD_ABS, PISSA_DORA_MAX_HEAD_ABS);
                strip.w_ro_head[k][1][f] =
                    vr.clamp(-PISSA_DORA_MAX_HEAD_ABS, PISSA_DORA_MAX_HEAD_ABS);
            }
        }
        return empirical_count;
    }

    // Complete remaining directional heads via greedy \tilde{G}_0-Gram-Schmidt over whitened
    // canonical tap-mode patterns (plus stereo L-R contrast patterns when stereo).
    let mut canonical_pool: Vec<Vec<f64>> = Vec::with_capacity(2 * AFARS_Z_HEAD_DIM);
    for p_idx in 0..AFARS_Z_HEAD_DIM {
        let p28 = canonical_tap_mode_head_pattern_28(p_idx);
        canonical_pool.push(whitener.whiten_pair(&p28, &p28));
    }
    if whitener.is_stereo {
        for p_idx in 0..AFARS_Z_HEAD_DIM {
            let p28 = canonical_tap_mode_head_pattern_28(p_idx);
            let mut neg_p28 = [0.0_f64; SONA_V5_FEATURES_PER_STRIP];
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                neg_p28[f] = -p28[f];
            }
            canonical_pool.push(whitener.whiten_pair(&p28, &neg_p28));
        }
    }
    let mut used = vec![false; canonical_pool.len()];
    while basis_u.len() < AFARS_Z_HEAD_DIM {
        let mut best_idx = None;
        let mut best_norm = -1.0_f64;
        let mut best_vec = Vec::new();
        for (idx, pat) in canonical_pool.iter().enumerate() {
            if used[idx] {
                continue;
            }
            let mut cand = pat.clone();
            let raw_nrm = cand.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1.0e-12);
            for v in &mut cand {
                *v /= raw_nrm;
            }
            orthogonalize_against(&mut cand, &basis_u);
            let nrm = cand.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if nrm > best_norm {
                best_norm = nrm;
                best_idx = Some(idx);
                best_vec = cand;
            }
        }
        if let Some(idx) = best_idx
            && best_norm > 1.0e-6
        {
            used[idx] = true;
            for v in &mut best_vec {
                *v /= best_norm;
            }
            basis_u.push(best_vec);
        } else {
            break;
        }
    }

    // Fallback elementary coordinate completion if canonical pool ever leaves a slot unfilled.
    let mut coord = 0_usize;
    while basis_u.len() < AFARS_Z_HEAD_DIM && coord < dim {
        let mut e = vec![0.0_f64; dim];
        e[coord] = 1.0;
        coord += 1;
        orthogonalize_against(&mut e, &basis_u);
        let nrm = e.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if nrm > 1.0e-6 {
            for v in &mut e {
                *v /= nrm;
            }
            basis_u.push(e);
        }
    }

    // Compute uniform directional scale `\sigma_head`, unwhiten via `R^{-1}`, and uniformly cap
    // directional head entries at `<= 4.0` so `\kappa(B_{1..7}^T \tilde{G}_0 B_{1..7}) === 1.0`.
    let sigma_head = if u0_whitened.is_some() {
        base_whitened_norm / (AFARS_Z_HEAD_DIM as f64).sqrt()
    } else {
        (whitener.max_diag.sqrt() * 0.5).max(1.0e-3)
    };

    let mut unwhitened_dir: Vec<([f64; 28], [f64; 28])> =
        Vec::with_capacity(basis_u.len().saturating_sub(dir_start));
    let mut max_dir_abs = 0.0_f64;
    for u in basis_u.iter().skip(dir_start) {
        let (mut bl, mut br) = whitener.unwhiten_to_lr(u);
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            bl[f] *= sigma_head;
            br[f] *= sigma_head;
            max_dir_abs = max_dir_abs.max(bl[f].abs()).max(br[f].abs());
        }
        unwhitened_dir.push((bl, br));
    }
    let dir_scale = if max_dir_abs > PISSA_DORA_MAX_HEAD_ABS {
        PISSA_DORA_MAX_HEAD_ABS / max_dir_abs
    } else {
        1.0
    };

    if u0_whitened.is_some() {
        strip.w_ro_head[0][0] = base_l;
        strip.w_ro_head[0][1] = base_r;
    }
    for (offset, (bl, br)) in unwhitened_dir.into_iter().enumerate() {
        let k = dir_start + offset;
        if k >= AFARS_Z_HEAD_DIM {
            break;
        }
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            strip.w_ro_head[k][0][f] = bl[f] * dir_scale;
            strip.w_ro_head[k][1][f] = br[f] * dir_scale;
        }
    }

    empirical_count
}

/// Quantizes directional readout adapter heads `w_ro_head_fp16` via curvature-ordered backward
/// Cholesky Babai Nearest-Plane (`GPTQ`, `f64 -> fp16`) under the regularized `28 x 28` channel
/// audio Gram `\tilde{G}_0`, strictly pinning `Head 0` at `0-ULP` when `pin_head0` is `true` so
/// `z_head[0] = -1.0` preserves exact linear mute (`ADR-0030`, `REQ-8.5`).
pub fn quantize_strip_w_ro_head_babai_fp16(
    strip: &mut SonaV5StripF64,
    gram_l_raw: &[f64],
    gram_r_raw: Option<&[f64]>,
    is_stereo: bool,
    pin_head0: bool,
) -> Result<(), TrainError> {
    let (g_l, _) = regularize_metric_gram_28(gram_l_raw);
    let g_r = if is_stereo {
        gram_r_raw
            .map(|gr| regularize_metric_gram_28(gr).0)
            .unwrap_or_else(|| g_l.clone())
    } else {
        g_l.clone()
    };
    let start_head = usize::from(pin_head0);
    for k in start_head..AFARS_Z_HEAD_DIM {
        let ql = babai_nearest_plane_uplo_u_fp16(&g_l, &strip.w_ro_head[k][0], 0)?;
        let qr = if is_stereo {
            babai_nearest_plane_uplo_u_fp16(&g_r, &strip.w_ro_head[k][1], 0)?
        } else {
            ql.clone()
        };
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            strip.w_ro_head[k][0][f] =
                ql[f].clamp(-PISSA_DORA_MAX_HEAD_ABS, PISSA_DORA_MAX_HEAD_ABS);
            strip.w_ro_head[k][1][f] =
                qr[f].clamp(-PISSA_DORA_MAX_HEAD_ABS, PISSA_DORA_MAX_HEAD_ABS);
        }
    }
    if pin_head0 {
        // Leave `Head 0` strictly untouched (0-ULP pinned to radial carrier / `w_base` linear mute).
        let _ = quantize_wire_fp16;
    }
    Ok(())
}

fn orthogonalize_against(cand: &mut [f64], basis: &[Vec<f64>]) {
    // Two-pass modified Gram-Schmidt for machine-precision orthogonality.
    for _pass in 0..2 {
        for prev in basis {
            let dot: f64 = cand.iter().zip(prev).map(|(&a, &b)| a * b).sum();
            for (cv, &pv) in cand.iter_mut().zip(prev) {
                *cv -= dot * pv;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::cholesky::symv_uplo_u;
    use crate::solver::afars::attention::symmetric_jacobi_eigen_sorted;

    fn make_correlated_gram_28() -> Vec<f64> {
        let mut g = vec![0.0_f64; uplo_u_packed_len(SONA_V5_FEATURES_PER_STRIP)];
        for c in 0..SONA_V5_FEATURES_PER_STRIP {
            let sc = 0.05 + 1.5 * (((c * 7) % 11) as f64) / 10.0;
            for r in 0..=c {
                let sr = 0.05 + 1.5 * (((r * 7) % 11) as f64) / 10.0;
                let corr = if r == c {
                    1.0
                } else {
                    0.55_f64.powi((c - r) as i32)
                };
                g[uplo_u_index(r, c)] = sc * sr * corr;
            }
        }
        g
    }

    #[test]
    fn test_pissa_dora_basis_is_g_tilde_orthonormal_orthogonal_to_base_and_0ulp_linear_mute() {
        let g_raw = make_correlated_gram_28();
        let (g_tilde, _) = regularize_metric_gram_28(&g_raw);
        let whitener = MetricWhitener::build(&g_raw, None, false).unwrap();

        let mut strip = SonaV5StripF64::identity();
        strip.w_ro_lr[0][16] = 0.85;
        strip.w_ro_lr[0][20] = -0.35;
        strip.w_ro_lr[1] = strip.w_ro_lr[0];

        // 12 identical clones of Voice A + 1 rare distinct Voice B -> both must enter empirical heads.
        let mut voice_a = [0.0_f64; 28];
        voice_a[8] = 0.6;
        voice_a[9] = -0.4;
        let mut voice_b = [0.0_f64; 28];
        voice_b[24] = 0.7;
        voice_b[25] = 0.5;
        let mut obs = Vec::new();
        for _ in 0..12 {
            obs.push((voice_a, voice_a, 0.85, 0.9));
        }
        obs.push((voice_b, voice_b, 0.85, 0.9));

        let n_emp = assemble_pissa_dora_heads(&mut strip, &whitener, &obs, 4);
        assert_eq!(
            n_emp, 2,
            "12:1 clones + 1 rare voice must yield 2 empirical heads"
        );

        // 1. Head 0 pinned at w_base -> exact 0-ULP linear mute at z_head[0] = -1.0.
        assert_eq!(strip.w_ro_head[0][0], strip.w_ro_lr[0]);
        let z_mute = -1.0_f64;
        for f in 0..28 {
            assert_eq!(strip.w_ro_lr[0][f] + z_mute * strip.w_ro_head[0][0][f], 0.0);
        }

        // 2. Heads 1..8 strictly \tilde{G}_0-orthogonal to w_base and bounded by <= 4.0.
        let g_wbase = symv_uplo_u(28, &g_tilde, &strip.w_ro_lr[0]);
        let wbase_g_norm = strip.w_ro_lr[0]
            .iter()
            .zip(&g_wbase)
            .map(|(&a, &b)| a * b)
            .sum::<f64>()
            .sqrt();
        for k in 1..AFARS_Z_HEAD_DIM {
            let max_abs = strip.w_ro_head[k][0]
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            assert!(max_abs <= PISSA_DORA_MAX_HEAD_ABS + 1.0e-12);
            let dot_g: f64 = strip.w_ro_head[k][0]
                .iter()
                .zip(&g_wbase)
                .map(|(&a, &b)| a * b)
                .sum();
            assert!(
                dot_g.abs() < 1.0e-11 * wbase_g_norm.max(1.0),
                "head {k} must be G_tilde-orthogonal to w_base: dot_g={dot_g:.3e}"
            );
        }

        // 3. Condition number of `B_{1..7}^T \tilde{G}_0 B_{1..7}` must be <= 1.01 (<< 2.5).
        let mut gram_7 = vec![0.0_f64; 49];
        for i in 0..7 {
            let g_bi = symv_uplo_u(28, &g_tilde, &strip.w_ro_head[1 + i][0]);
            for j in 0..7 {
                let dot: f64 = strip.w_ro_head[1 + j][0]
                    .iter()
                    .zip(&g_bi)
                    .map(|(&a, &b)| a * b)
                    .sum();
                gram_7[i * 7 + j] = dot;
            }
        }
        let eig = symmetric_jacobi_eigen_sorted(&gram_7, 7);
        let cond = eig[0].0 / eig[6].0.max(1.0e-18);
        assert!(
            cond <= 1.05,
            "expected kappa(B_{{1..7}}^T G_tilde B_{{1..7}}) ~ 1.0, got {cond:.4}"
        );

        // 4. Zero-base fallback (`||w_base|| == 0`) still fills all 8 full-rank G_tilde-orthonormal heads.
        let mut zero_strip = SonaV5StripF64::identity();
        zero_strip.w_ro_lr = [[0.0; 28]; 2];
        let n_zero = assemble_pissa_dora_heads(&mut zero_strip, &whitener, &obs, 4);
        assert_eq!(n_zero, 2);
        let mut gram_8 = vec![0.0_f64; 64];
        for i in 0..8 {
            let g_bi = symv_uplo_u(28, &g_tilde, &zero_strip.w_ro_head[i][0]);
            for j in 0..8 {
                gram_8[i * 8 + j] = zero_strip.w_ro_head[j][0]
                    .iter()
                    .zip(&g_bi)
                    .map(|(&a, &b)| a * b)
                    .sum();
            }
        }
        let eig8 = symmetric_jacobi_eigen_sorted(&gram_8, 8);
        let cond8 = eig8[0].0 / eig8[7].0.max(1.0e-18);
        assert!(
            cond8 <= 1.05,
            "zero-base 8-head kappa expected ~1.0, got {cond8:.4}"
        );
        assert!(
            whitener.active_gram_rank() >= MIN_WHITENED_ZERO_BASE_ACTIVE_COLS,
            "non-collinear correlated Gram with scale spread must retain >= {MIN_WHITENED_ZERO_BASE_ACTIVE_COLS} active cols, got {}",
            whitener.active_gram_rank()
        );
    }

    #[test]
    fn test_zero_base_collinear_gram_uses_bounded_physical_tap_completion() {
        // Rank-8 collinear Gram mirroring zero-drive unity passthrough where post-drive banks
        // `c=8..23` duplicate the 8 pre-drive filter taps `c=0..7` and `c=24..27` are collinear.
        let mut g_collinear = vec![0.0_f64; uplo_u_packed_len(SONA_V5_FEATURES_PER_STRIP)];
        for c in 0..SONA_V5_FEATURES_PER_STRIP {
            let tap_c = c % AFARS_Z_HEAD_DIM;
            for r in 0..=c {
                let tap_r = r % AFARS_Z_HEAD_DIM;
                let corr = if tap_r == tap_c { 1.0 } else { 0.15 };
                g_collinear[uplo_u_index(r, c)] = corr;
            }
        }
        let whitener = MetricWhitener::build(&g_collinear, None, false).unwrap();
        assert_eq!(
            whitener.active_gram_rank(),
            AFARS_Z_HEAD_DIM,
            "rank-8 zero-drive collinear Gram must measure exact 8 independent pre-drive columns"
        );
        assert!(whitener.active_gram_rank() < MIN_WHITENED_ZERO_BASE_ACTIVE_COLS);
        let mut strip = SonaV5StripF64::identity();
        strip.w_ro_lr = [[0.0; 28]; 2];
        let n_emp = assemble_pissa_dora_heads(&mut strip, &whitener, &[], 4);
        assert_eq!(n_emp, 0);
        // Physical completion keeps all 8 heads bounded and orthogonal without 10x nullspace blowup.
        for k in 0..AFARS_Z_HEAD_DIM {
            let norm_sq: f64 = strip.w_ro_head[k][0].iter().map(|&v| v * v).sum();
            assert!(
                norm_sq > 0.1 && norm_sq <= 1.5,
                "head {k} physical norm_sq should remain bounded, got {norm_sq:.4}"
            );
        }
    }

    #[test]
    fn test_babai_fp16_quantizes_directional_heads_1_to_7_and_pins_head0_0ulp() {
        let g_raw = make_correlated_gram_28();
        let (g_tilde, _) = regularize_metric_gram_28(&g_raw);
        let whitener = MetricWhitener::build(&g_raw, None, false).unwrap();

        let mut strip = SonaV5StripF64::identity();
        strip.w_ro_lr[0][16] = 0.851_234_567;
        strip.w_ro_lr[0][20] = -0.351_987_654;
        strip.w_ro_lr[1] = strip.w_ro_lr[0];
        let _ = assemble_pissa_dora_heads(&mut strip, &whitener, &[], 0);
        let head0_before = strip.w_ro_head[0];
        let before_heads = strip.w_ro_head;

        quantize_strip_w_ro_head_babai_fp16(&mut strip, &g_raw, None, false, true).unwrap();

        // Head 0 remains strictly 0-ULP pinned for exact `z_head[0] = -1.0` linear mute.
        for ch in 0..2 {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                assert_eq!(
                    strip.w_ro_head[0][ch][f].to_bits(),
                    head0_before[ch][f].to_bits()
                );
            }
        }
        // Heads 1..8 are exact fp16 wire values with total Gram distortion strictly <= RNE.
        let mut babai_total = 0.0_f64;
        let mut rne_total = 0.0_f64;
        for k in 1..AFARS_Z_HEAD_DIM {
            let rne: Vec<f64> = before_heads[k][0]
                .iter()
                .map(|&v| quantize_wire_fp16(v))
                .collect();
            for &v in &strip.w_ro_head[k][0] {
                assert_eq!(v.to_bits(), quantize_wire_fp16(v).to_bits());
            }
            babai_total += crate::solver::varpro::gram_quantization_loss_uplo_u(
                &g_tilde,
                &before_heads[k][0],
                &strip.w_ro_head[k][0],
            );
            rne_total += crate::solver::varpro::gram_quantization_loss_uplo_u(
                &g_tilde,
                &before_heads[k][0],
                &rne,
            );
        }
        assert!(
            babai_total < rne_total,
            "fp16 Babai on w_ro_head[1..8] must beat RNE: babai={babai_total:.3e} rne={rne_total:.3e}"
        );
    }
}
