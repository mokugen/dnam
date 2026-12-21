//! Sequential unexplained residual-subspace novelty `1.5-Entmax` head extractor and
//! deterministic cyclic Jacobi eigensolver (`ADR-0030`, `ref[train.pipeline.physics-probe]`,
//! `ref[train.pipeline.offline-attention]`).

use crate::linalg::entmax::entmax15_forward_into;

/// Temperature $\tau_{\text{svd}} = 0.25$ for sequential subspace-novelty `1.5-Entmax` weighting.
pub const SVD_NOVELTY_TAU: f64 = 0.25;
/// Minimum unexplained residual-subspace novelty $\varepsilon_{\text{novel}} = 10^{-3}$ required
/// to extract an additional empirical head.
pub const SVD_NOVELTY_EPS: f64 = 1.0e-3;

const _: () = assert!(SVD_NOVELTY_TAU > 0.0 && SVD_NOVELTY_TAU <= 1.0);
const _: () = assert!(SVD_NOVELTY_EPS > 0.0 && SVD_NOVELTY_EPS < 0.1);

/// One candidate readout displacement observation for [`extract_subspace_novelty_heads`].
#[derive(Clone, Debug)]
pub struct SubspaceNoveltyCandidate {
    /// Unit-norm displacement direction $\hat{\mathbf{u}}_w \in \mathbb{R}^D$ (e.g. whitened).
    pub unit_dir: Vec<f64>,
    /// Explained ridge variance $r_w^2 \in (0, 1]$.
    pub explained_r2: f64,
    /// Audibility weight $a_w \in (0, 1]$.
    pub audibility: f64,
}

/// Computes all eigenpairs `(eigenvalue, unit_eigenvector)` of a dense `dim x dim` symmetric
/// matrix sorted descending by eigenvalue with canonical deterministic sign orientation.
#[must_use]
pub fn symmetric_jacobi_eigen_sorted(mat_in: &[f64], dim: usize) -> Vec<(f64, Vec<f64>)> {
    if dim == 0 || mat_in.len() < dim * dim {
        return Vec::new();
    }
    let mut a = mat_in[..dim * dim].to_vec();
    let mut v = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        v[i * dim + i] = 1.0;
    }
    for _sweep in 0..14 {
        let mut max_off = 0.0_f64;
        for p in 0..dim {
            for q in (p + 1)..dim {
                max_off = max_off.max(a[p * dim + q].abs());
            }
        }
        if max_off < 1.0e-14 {
            break;
        }
        for p in 0..dim {
            for q in (p + 1)..dim {
                let apq = a[p * dim + q];
                if apq.abs() < 1.0e-15 {
                    continue;
                }
                let app = a[p * dim + p];
                let aqq = a[q * dim + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * dim + p] = app - t * apq;
                a[q * dim + q] = aqq + t * apq;
                a[p * dim + q] = 0.0;
                a[q * dim + p] = 0.0;
                for r in 0..dim {
                    if r != p && r != q {
                        let arp = a[r * dim + p];
                        let arq = a[r * dim + q];
                        a[r * dim + p] = c * arp - s * arq;
                        a[p * dim + r] = a[r * dim + p];
                        a[r * dim + q] = s * arp + c * arq;
                        a[q * dim + r] = a[r * dim + q];
                    }
                    let vrp = v[r * dim + p];
                    let vrq = v[r * dim + q];
                    v[r * dim + p] = c * vrp - s * vrq;
                    v[r * dim + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let mut pairs: Vec<(f64, Vec<f64>)> = (0..dim)
        .map(|col| {
            let ev = a[col * dim + col].max(0.0);
            let mut vec_c: Vec<f64> = (0..dim).map(|r| v[r * dim + col]).collect();
            let norm = vec_c.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if norm > 1.0e-15 {
                let mut best_i = 0_usize;
                let mut best_abs = -1.0_f64;
                for (i, &x) in vec_c.iter().enumerate() {
                    if x.abs() > best_abs + 1.0e-14 {
                        best_abs = x.abs();
                        best_i = i;
                    }
                }
                let sign = if vec_c[best_i] < 0.0 { -1.0 } else { 1.0 };
                let scale = sign / norm;
                for x in &mut vec_c {
                    *x *= scale;
                }
            }
            (ev, vec_c)
        })
        .collect();
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    pairs
}

/// Extracts up to `max_heads` mutually orthonormal empirical head directions via sequential
/// unexplained residual-subspace novelty `1.5-Entmax` (`tau_svd = 0.25`, `eps_novel = 1e-3`).
///
/// Guarantees `N:1` clone invariance: `12` identical clones of one voice produce head `0` and
/// `0.0` residual novelty on step `m = 1`, automatically reserving head `1` for any rare distinct
/// switch/EQ voice (`ref[train.pipeline.offline-attention]`).
#[must_use]
pub fn extract_subspace_novelty_heads(
    candidates: &[SubspaceNoveltyCandidate],
    dim: usize,
    max_heads: usize,
) -> Vec<Vec<f64>> {
    if dim == 0 || max_heads == 0 || candidates.is_empty() {
        return Vec::new();
    }

    // Filter valid finite unit-normalizable candidates and copy into normalized local storage.
    let mut valid_dirs: Vec<Vec<f64>> = Vec::with_capacity(candidates.len());
    let mut valid_weights: Vec<f64> = Vec::with_capacity(candidates.len());
    for cand in candidates {
        if cand.unit_dir.len() != dim
            || !cand.explained_r2.is_finite()
            || !cand.audibility.is_finite()
            || cand.explained_r2 <= 0.0
            || cand.audibility <= 0.0
            || !cand.unit_dir.iter().all(|v| v.is_finite())
        {
            continue;
        }
        let nrm = cand.unit_dir.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if nrm <= 1.0e-12 {
            continue;
        }
        valid_dirs.push(cand.unit_dir.iter().map(|&v| v / nrm).collect());
        valid_weights.push(cand.explained_r2.clamp(0.0, 1.0) * cand.audibility.clamp(0.0, 1.0));
    }
    let m_obs = valid_dirs.len();
    if m_obs == 0 {
        return Vec::new();
    }

    let mut heads: Vec<Vec<f64>> = Vec::with_capacity(max_heads);
    let mut proj: Vec<Vec<f64>> = vec![vec![0.0_f64; dim]; m_obs];
    let mut novelties = vec![0.0_f64; m_obs];
    let mut logits = vec![0.0_f64; m_obs];
    let mut probs = vec![0.0_f64; m_obs];
    let mut q_buf = vec![0.0_f64; m_obs];
    let mut em_scratch = Vec::with_capacity(m_obs);
    let mut cov = vec![0.0_f64; dim * dim];

    for _m in 0..max_heads {
        let mut nu_max = 0.0_f64;
        for w in 0..m_obs {
            proj[w].copy_from_slice(&valid_dirs[w]);
            for h in &heads {
                let dot: f64 = proj[w].iter().zip(h).map(|(&a, &b)| a * b).sum();
                for (pv, &hv) in proj[w].iter_mut().zip(h) {
                    *pv -= dot * hv;
                }
            }
            let perp_sq: f64 = proj[w].iter().map(|&x| x * x).sum();
            let nu = valid_weights[w] * perp_sq;
            novelties[w] = nu;
            if nu > nu_max {
                nu_max = nu;
            }
        }
        if !nu_max.is_finite() || nu_max <= SVD_NOVELTY_EPS {
            break;
        }

        let inv_scale = 1.0 / (SVD_NOVELTY_TAU * nu_max);
        for w in 0..m_obs {
            logits[w] = novelties[w] * inv_scale;
        }
        if entmax15_forward_into(&logits, &mut probs, &mut q_buf, &mut em_scratch).is_err() {
            break;
        }

        cov.fill(0.0);
        for w in 0..m_obs {
            let alpha = probs[w];
            if alpha <= 0.0 {
                continue;
            }
            let pw = &proj[w];
            for r in 0..dim {
                let a_pr = alpha * pw[r];
                let row_off = r * dim;
                for c in 0..dim {
                    cov[row_off + c] += a_pr * pw[c];
                }
            }
        }

        let eig = symmetric_jacobi_eigen_sorted(&cov, dim);
        let Some((top_ev, mut top_vec)) = eig.into_iter().next() else {
            break;
        };
        if !top_ev.is_finite() || top_ev <= 1.0e-12 {
            break;
        }
        // Modified Gram-Schmidt re-orthogonalization against existing heads for machine precision.
        for h in &heads {
            let dot: f64 = top_vec.iter().zip(h).map(|(&a, &b)| a * b).sum();
            for (tv, &hv) in top_vec.iter_mut().zip(h) {
                *tv -= dot * hv;
            }
        }
        let nrm = top_vec.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if !nrm.is_finite() || nrm <= 1.0e-6 {
            break;
        }
        let mut best_i = 0_usize;
        let mut best_abs = -1.0_f64;
        for (i, &x) in top_vec.iter().enumerate() {
            if x.abs() > best_abs + 1.0e-14 {
                best_abs = x.abs();
                best_i = i;
            }
        }
        let sign = if top_vec[best_i] < 0.0 { -1.0 } else { 1.0 };
        let scale = sign / nrm;
        for x in &mut top_vec {
            *x *= scale;
        }
        heads.push(top_vec);
    }

    heads
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn test_subspace_novelty_12_to_1_clone_invariance_and_clean_termination() {
        let dim = 16;
        let mut voice_a = vec![0.0_f64; dim];
        voice_a[0] = 0.8;
        voice_a[1] = 0.6;
        let mut voice_b = vec![0.0_f64; dim];
        voice_b[4] = 1.0;

        let mut cands = Vec::new();
        for _ in 0..12 {
            cands.push(SubspaceNoveltyCandidate {
                unit_dir: voice_a.clone(),
                explained_r2: 0.92,
                audibility: 1.0,
            });
        }
        cands.push(SubspaceNoveltyCandidate {
            unit_dir: voice_b.clone(),
            explained_r2: 0.85,
            audibility: 0.95,
        });

        let heads = extract_subspace_novelty_heads(&cands, dim, 4);
        assert_eq!(
            heads.len(),
            2,
            "must terminate cleanly after 2 distinct voices"
        );
        let dot_a: f64 = heads[0].iter().zip(&voice_a).map(|(x, y)| x * y).sum();
        let dot_b: f64 = heads[1].iter().zip(&voice_b).map(|(x, y)| x * y).sum();
        assert!(
            dot_a.abs() > 1.0 - 1.0e-12,
            "head 0 must capture voice A: {dot_a}"
        );
        assert!(
            dot_b.abs() > 1.0 - 1.0e-12,
            "head 1 must capture rare voice B: {dot_b}"
        );
        let cross: f64 = heads[0].iter().zip(&heads[1]).map(|(x, y)| x * y).sum();
        assert!(
            cross.abs() < 1.0e-12,
            "heads must be mutually orthonormal: {cross}"
        );

        // Compare against 1:1 (single copy of A + single copy of B): identical span!
        let heads_1to1 = extract_subspace_novelty_heads(&cands[11..], dim, 4);
        assert_eq!(heads_1to1.len(), 2);
        let match_b: f64 = heads_1to1[1].iter().zip(&voice_b).map(|(x, y)| x * y).sum();
        assert!(match_b.abs() > 1.0 - 1.0e-12);
    }

    proptest! {
        #[test]
        fn prop_subspace_novelty_heads_are_orthonormal_and_bounded(
            v0 in prop::collection::vec(-2.0_f64..2.0, 8..=8),
            v1 in prop::collection::vec(-2.0_f64..2.0, 8..=8),
            v2 in prop::collection::vec(-2.0_f64..2.0, 8..=8),
        ) {
            let cands = [
                SubspaceNoveltyCandidate { unit_dir: v0, explained_r2: 0.9, audibility: 1.0 },
                SubspaceNoveltyCandidate { unit_dir: v1, explained_r2: 0.8, audibility: 0.9 },
                SubspaceNoveltyCandidate { unit_dir: v2, explained_r2: 0.7, audibility: 0.8 },
            ];
            let heads = extract_subspace_novelty_heads(&cands, 8, 4);
            prop_assert!(heads.len() <= 3);
            for (i, hi) in heads.iter().enumerate() {
                let nrm: f64 = hi.iter().map(|x| x * x).sum::<f64>().sqrt();
                prop_assert!((nrm - 1.0).abs() <= 1.0e-10);
                for hj in heads.iter().skip(i + 1) {
                    let dot: f64 = hi.iter().zip(hj).map(|(a, b)| a * b).sum();
                    prop_assert!(dot.abs() <= 1.0e-10);
                }
            }
        }
    }
}
