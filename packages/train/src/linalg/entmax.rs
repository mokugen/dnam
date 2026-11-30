//! Arbitrary-length `M >= 1` shift-invariant `1.5-Entmax` sparse attention, closed-form
//! `0-sqrt` reverse-mode VJP, overflow-safe `logsumexp`, and `log_softmax` operators
//! (`ref[train.pipeline.backbone-trajectory-opt]`).

use crate::error::TrainError;

/// Canonicalize `-0.0` to `+0.0` for deterministic outputs.
#[inline]
#[must_use]
const fn canonicalize_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

/// Forward `1.5-Entmax` output and cached support state for exact `0-sqrt` VJP.
#[derive(Clone, Debug, PartialEq)]
pub struct Entmax15Result {
    /// Normalized probability weights `p_i = q_i^2` (`sum p_i == 1.0`).
    pub probs: Vec<f64>,
    /// Unsquared active support offsets `q_i = max(0, 0.5 * s_i - tau)`.
    pub q: Vec<f64>,
    /// Learned threshold `tau`.
    pub tau: f64,
    /// Active support size `k* in 1..=scores.len()`.
    pub k_star: usize,
}

/// Evaluates shift-invariant `1.5-Entmax` for arbitrary `M >= 1`, writing `probs` and `q` in
/// place with reusable `scratch` workspace and returning `(tau, k_star)`.
///
/// Uses a single `sqrt` only when `k* > 1` and handles `M == 1` or near-tie logits cleanly.
pub fn entmax15_forward_into(
    scores: &[f64],
    probs: &mut [f64],
    q: &mut [f64],
    scratch: &mut Vec<f64>,
) -> Result<(f64, usize), TrainError> {
    let m = scores.len();
    if m == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "entmax15_forward_into(scores)",
            expected: 1,
            actual: 0,
        });
    }
    if probs.len() != m {
        return Err(TrainError::InvalidDimensions {
            context: "entmax15_forward_into(probs)",
            expected: m,
            actual: probs.len(),
        });
    }
    if q.len() != m {
        return Err(TrainError::InvalidDimensions {
            context: "entmax15_forward_into(q)",
            expected: m,
            actual: q.len(),
        });
    }
    for &v in scores {
        if !v.is_finite() {
            return Err(TrainError::NonFiniteInput {
                context: "entmax15_forward_into(scores)",
            });
        }
    }

    if m == 1 {
        probs[0] = 1.0;
        q[0] = 1.0;
        return Ok((0.5 * scores[0] - 1.0, 1));
    }

    scratch.clear();
    scratch.extend(scores.iter().map(|&v| 0.5 * v));
    scratch.sort_by(|a, b| b.total_cmp(a));

    let s_max = scratch[0];
    if s_max - scratch[1] >= 1.0 {
        let mut winner = 0_usize;
        let mut best = 0.5 * scores[0];
        for (i, &s) in scores.iter().enumerate().skip(1) {
            let st = 0.5 * s;
            if st > best {
                best = st;
                winner = i;
            }
        }
        probs.fill(0.0);
        q.fill(0.0);
        probs[winner] = 1.0;
        q[winner] = 1.0;
        return Ok((s_max - 1.0, 1));
    }

    // Shift by `s_max` before Welford scan so `tau_rel` subtraction is shift-invariant.
    let mut mu_rel = 0.0_f64;
    let mut m2 = 0.0_f64;
    let mut best_k = 1_usize;
    let mut best_mu_rel = 0.0_f64;
    let mut best_rem = 1.0_f64;
    for (j, &x) in scratch.iter().enumerate().skip(1) {
        let x_rel = x - s_max;
        let k = j + 1;
        let inv_k = 1.0 / (k as f64);
        let delta1 = x_rel - mu_rel;
        mu_rel += delta1 * inv_k;
        let delta2 = x_rel - mu_rel;
        m2 += delta1 * delta2;
        let rem = 1.0 - m2;
        if rem <= 0.0 || !rem.is_finite() {
            break;
        }
        let diff = mu_rel - x_rel;
        if rem > (k as f64) * diff * diff {
            best_k = k;
            best_mu_rel = mu_rel;
            best_rem = rem;
        }
    }

    let tau_rel = best_mu_rel - (best_rem / (best_k as f64)).sqrt();
    let tau = s_max + tau_rel;
    for i in 0..m {
        let qm = ((0.5 * scores[i] - s_max) - tau_rel).max(0.0);
        q[i] = canonicalize_zero(qm);
        probs[i] = canonicalize_zero(qm * qm);
    }
    Ok((tau, best_k))
}

/// Allocates and evaluates shift-invariant `1.5-Entmax` for arbitrary `M >= 1`.
pub fn entmax15_forward(scores: &[f64]) -> Result<Entmax15Result, TrainError> {
    let m = scores.len();
    let mut probs = vec![0.0_f64; m];
    let mut q = vec![0.0_f64; m];
    let mut scratch = Vec::with_capacity(m);
    let (tau, k_star) = entmax15_forward_into(scores, &mut probs, &mut q, &mut scratch)?;
    Ok(Entmax15Result {
        probs,
        q,
        tau,
        k_star,
    })
}

/// Exact closed-form `0-sqrt` reverse-mode VJP for `1.5-Entmax` wrt raw logits `scores`:
/// `dL/ds_i = q_i * (g_i - g_bar)`, where `g_bar = sum_j(q_j * g_j) / sum_j(q_j)`.
pub fn entmax15_vjp_into(
    q: &[f64],
    grad_probs: &[f64],
    grad_scores: &mut [f64],
) -> Result<(), TrainError> {
    let m = q.len();
    if grad_probs.len() != m {
        return Err(TrainError::InvalidDimensions {
            context: "entmax15_vjp_into(grad_probs)",
            expected: m,
            actual: grad_probs.len(),
        });
    }
    if grad_scores.len() != m {
        return Err(TrainError::InvalidDimensions {
            context: "entmax15_vjp_into(grad_scores)",
            expected: m,
            actual: grad_scores.len(),
        });
    }
    let mut sum_q = 0.0_f64;
    let mut sum_qg = 0.0_f64;
    for (&qi, &gi) in q.iter().zip(grad_probs) {
        if qi > 0.0 {
            sum_q += qi;
            sum_qg += qi * gi;
        }
    }
    if sum_q <= 0.0 {
        grad_scores.fill(0.0);
        return Ok(());
    }
    let g_bar = sum_qg / sum_q;
    for ((&qi, &gi), dst) in q.iter().zip(grad_probs).zip(grad_scores.iter_mut()) {
        *dst = if qi > 0.0 {
            canonicalize_zero(qi * (gi - g_bar))
        } else {
            0.0
        };
    }
    Ok(())
}

/// Computes overflow-safe `log(sum_i exp(xs[i]))` via max-shifting.
/// Returns `f64::NEG_INFINITY` when `xs` is empty or all elements are `-inf`.
#[must_use]
pub fn logsumexp(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mut max_x = f64::NEG_INFINITY;
    for &x in xs {
        if x.is_nan() {
            return f64::NAN;
        }
        if x > max_x {
            max_x = x;
        }
    }
    if max_x == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if max_x == f64::INFINITY {
        return f64::INFINITY;
    }
    let sum_exp: f64 = xs.iter().map(|&x| (x - max_x).exp()).sum();
    max_x + sum_exp.ln()
}

/// Evaluates `log_softmax(scores)` in place into `out` and returns `logsumexp(scores)`.
pub fn log_softmax_into(scores: &[f64], out: &mut [f64]) -> Result<f64, TrainError> {
    let m = scores.len();
    if m == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "log_softmax_into(scores)",
            expected: 1,
            actual: 0,
        });
    }
    if out.len() != m {
        return Err(TrainError::InvalidDimensions {
            context: "log_softmax_into(out)",
            expected: m,
            actual: out.len(),
        });
    }
    for &v in scores {
        if !v.is_finite() {
            return Err(TrainError::NonFiniteInput {
                context: "log_softmax_into(scores)",
            });
        }
    }
    let lse = logsumexp(scores);
    for (&s, dst) in scores.iter().zip(out.iter_mut()) {
        *dst = s - lse;
    }
    Ok(lse)
}

/// Exact reverse-mode VJP of `y = log_softmax(scores)`:
/// `dL/ds_i = g_i - exp(y_i) * sum_j g_j`.
pub fn log_softmax_vjp_into(
    log_probs: &[f64],
    grad_log_probs: &[f64],
    grad_scores: &mut [f64],
) -> Result<(), TrainError> {
    let m = log_probs.len();
    if grad_log_probs.len() != m {
        return Err(TrainError::InvalidDimensions {
            context: "log_softmax_vjp_into(grad_log_probs)",
            expected: m,
            actual: grad_log_probs.len(),
        });
    }
    if grad_scores.len() != m {
        return Err(TrainError::InvalidDimensions {
            context: "log_softmax_vjp_into(grad_scores)",
            expected: m,
            actual: grad_scores.len(),
        });
    }
    let sum_g: f64 = grad_log_probs.iter().sum();
    for ((&lp, &gi), dst) in log_probs
        .iter()
        .zip(grad_log_probs)
        .zip(grad_scores.iter_mut())
    {
        *dst = canonicalize_zero(gi - lp.exp() * sum_g);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn test_entmax15_and_log_softmax_fd_across_dimensions_and_near_ties() {
        let dims = [1_usize, 4, 32, 36, 64, 144];
        for &m in &dims {
            let mut scores = Vec::with_capacity(m);
            for i in 0..m {
                // Mix active near-tie cluster and sparse inactive entries.
                let val = if i < (m / 3).max(1) {
                    1.2 - 0.15 * (i as f64)
                } else {
                    -2.5 - 0.1 * (i as f64)
                };
                scores.push(val);
            }
            let res = entmax15_forward(&scores).unwrap();
            let p_sum: f64 = res.probs.iter().sum();
            assert!((p_sum - 1.0).abs() < 1.0e-12, "m={m} sum={p_sum}");
            assert!(res.probs.iter().all(|&p| (0.0..=1.0).contains(&p)));

            let grad_p: Vec<f64> = (0..m).map(|i| ((i as f64) * 0.43 + 0.17).sin()).collect();
            let mut grad_s = vec![0.0_f64; m];
            entmax15_vjp_into(&res.q, &grad_p, &mut grad_s).unwrap();

            let eps = 1.0e-6_f64;
            let mut max_rel = 0.0_f64;
            for i in 0..m {
                let mut sp = scores.clone();
                let mut sm = scores.clone();
                sp[i] += eps;
                sm[i] -= eps;
                let rp = entmax15_forward(&sp).unwrap();
                let rm = entmax15_forward(&sm).unwrap();
                let lp: f64 = rp.probs.iter().zip(&grad_p).map(|(a, b)| a * b).sum();
                let lm: f64 = rm.probs.iter().zip(&grad_p).map(|(a, b)| a * b).sum();
                let fd = (lp - lm) / (2.0 * eps);
                let denom = fd.abs().max(grad_s[i].abs()).max(1.0e-12);
                let rel = (grad_s[i] - fd).abs() / denom;
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            assert!(max_rel < 1.0e-8, "entmax15 FD m={m}: max_rel={max_rel:.3e}");

            // Log-softmax FD check.
            let mut log_p = vec![0.0_f64; m];
            let lse = log_softmax_into(&scores, &mut log_p).unwrap();
            assert!((log_p.iter().map(|v| v.exp()).sum::<f64>() - 1.0).abs() < 1.0e-12);
            assert!(lse.is_finite());
            let mut grad_ls = vec![0.0_f64; m];
            log_softmax_vjp_into(&log_p, &grad_p, &mut grad_ls).unwrap();
            let eps_lsm = 6.0e-5_f64;
            let mut max_rel_lsm = 0.0_f64;
            let mut max_abs_lsm = 0.0_f64;
            for i in 0..m {
                let mut sp = scores.clone();
                let mut sm = scores.clone();
                sp[i] += eps_lsm;
                sm[i] -= eps_lsm;
                let (mut lpp, mut lpm) = (vec![0.0; m], vec![0.0; m]);
                log_softmax_into(&sp, &mut lpp).unwrap();
                log_softmax_into(&sm, &mut lpm).unwrap();
                let lp: f64 = lpp.iter().zip(&grad_p).map(|(a, b)| a * b).sum();
                let lm: f64 = lpm.iter().zip(&grad_p).map(|(a, b)| a * b).sum();
                let fd = (lp - lm) / (2.0 * eps_lsm);
                let abs_e = (grad_ls[i] - fd).abs();
                let denom = fd.abs().max(grad_ls[i].abs()).max(1.0e-2);
                max_abs_lsm = max_abs_lsm.max(abs_e);
                max_rel_lsm = max_rel_lsm.max(abs_e / denom);
            }
            assert!(
                max_rel_lsm < 1.0e-8 && max_abs_lsm < 1.0e-8,
                "log_softmax FD m={m}: max_rel={max_rel_lsm:.3e} max_abs={max_abs_lsm:.3e}"
            );
        }

        // Near-tie threshold boundary and near-tie active cluster (`k* == 2`).
        for &(near_tie, rel_tol) in &[
            ([2.0_f64, 1.9999, -1.0, -5.0], 1.0e-8_f64),
            ([2.0_f64, 1.0e-3, -1.0, -5.0], 1.0e-7_f64),
        ] {
            let nt_res = entmax15_forward(&near_tie).unwrap();
            assert_eq!(nt_res.k_star, 2);
            let grad_p = [0.7, -0.4, 0.2, 0.9];
            let mut grad_s = [0.0; 4];
            entmax15_vjp_into(&nt_res.q, &grad_p, &mut grad_s).unwrap();
            let eps = 1.0e-6_f64;
            for i in 0..4 {
                let mut sp = near_tie;
                let mut sm = near_tie;
                sp[i] += eps;
                sm[i] -= eps;
                let rp = entmax15_forward(&sp).unwrap();
                let rm = entmax15_forward(&sm).unwrap();
                let fd = (rp
                    .probs
                    .iter()
                    .zip(&grad_p)
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    - rm.probs
                        .iter()
                        .zip(&grad_p)
                        .map(|(a, b)| a * b)
                        .sum::<f64>())
                    / (2.0 * eps);
                let diff = (grad_s[i] - fd).abs();
                assert!(
                    diff <= 1.0e-9 || diff <= rel_tol * fd.abs().max(grad_s[i].abs()).max(1.0e-12),
                    "near-tie i={i} ana={} fd={fd} diff={diff:.3e}",
                    grad_s[i]
                );
            }
        }

        // Error checks.
        assert!(matches!(
            entmax15_forward(&[]),
            Err(TrainError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            entmax15_forward(&[f64::NAN, 1.0]),
            Err(TrainError::NonFiniteInput { .. })
        ));
        assert_eq!(logsumexp(&[]), f64::NEG_INFINITY);
        assert_eq!(
            logsumexp(&[f64::NEG_INFINITY, f64::NEG_INFINITY]),
            f64::NEG_INFINITY
        );
    }

    proptest! {
        #[test]
        fn prop_entmax15_simplex_shift_invariance_and_sparsity(
            scores in prop::collection::vec(-50.0_f64..50.0_f64, 1..64),
            shift in -1.0e5_f64..1.0e5_f64,
        ) {
            let base = entmax15_forward(&scores).unwrap();
            let sum_p: f64 = base.probs.iter().sum();
            prop_assert!((sum_p - 1.0).abs() <= 1.0e-11);
            prop_assert!(base.k_star >= 1 && base.k_star <= scores.len());
            for (&p, &q) in base.probs.iter().zip(&base.q) {
                prop_assert!(p >= 0.0 && q >= 0.0);
                prop_assert!((p - q * q).abs() <= 1.0e-14);
            }
            let active_count = base.probs.iter().filter(|&&p| p > 0.0).count();
            prop_assert!(active_count <= base.k_star);

            let shifted_scores: Vec<f64> = scores.iter().map(|&s| s + shift).collect();
            let shifted = entmax15_forward(&shifted_scores).unwrap();
            for (&a, &b) in base.probs.iter().zip(&shifted.probs) {
                prop_assert!((a - b).abs() <= 1.0e-10);
            }
        }
    }
}
