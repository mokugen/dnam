//! Tapered `1.5-entmax` FiLM disentanglement loss `L_disent` and its exact
//! analytical VJP via [`entmax15_forward_into`] / [`entmax15_vjp_into`].

use core::f64::consts::PI;

use crate::TrainError;
use crate::linalg::entmax::{entmax15_forward_into, entmax15_vjp_into};

/// Hyperparameters governing the tapered `1.5-entmax` cross-stem FiLM
/// disentanglement regularizer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DisentanglementConfig {
    /// Positive softmax/entmax temperature dividing lane FiLM squared energy `e_{s,l}`.
    pub tau: f64,
    /// Weight penalizing lane-routing overlap between cosine-orthogonal stem pairs.
    pub alpha_ortho: f64,
    /// Weight encouraging sparse unimodal lane routing (`1 - ||p_s||_2^2`).
    pub alpha_sparse: f64,
    /// Gentle quadratic L2 prior on per-stem FiLM deltas `delta_phi`.
    pub alpha_l2: f64,
    /// Number of active `CoreQuad` / `Op-T` lanes `L`.
    pub num_lanes: usize,
    /// Number of FiLM delta features per `(stem, lane)` slot.
    pub lane_stride: usize,
}

impl Default for DisentanglementConfig {
    fn default() -> Self {
        Self {
            tau: 0.25,
            alpha_ortho: 0.05,
            alpha_sparse: 0.01,
            alpha_l2: 1e-4,
            num_lanes: 4,
            lane_stride: 5,
        }
    }
}

/// Smooth cosine taper on Phase 2B normalized progress `p` in `[0, 1]`.
///
/// Returns `1.0` for `p <= 0.0`, `0.5 * (1 + cos(pi * p))` for `0.0 < p < 1.0`,
/// and exact `0.0` for `p >= 1.0` so Phase 2C starts with `L_disent == 0.0`.
#[must_use]
pub fn disentanglement_taper(phase_progress: f64) -> f64 {
    if !phase_progress.is_finite() || phase_progress >= 1.0 {
        0.0
    } else if phase_progress <= 0.0 {
        1.0
    } else {
        0.5 * (1.0 + (PI * phase_progress).cos())
    }
}

/// Evaluates `L_disent` and writes its exact analytical gradient wrt `delta_phi`
/// into `grad_delta_phi`.
///
/// `delta_phi` has row-major shape `[k_rep, config.num_lanes, config.lane_stride]`.
/// `cosine_rep` is the `k_rep x k_rep` pairwise similarity matrix among the selected
/// representative stems.
pub fn eval_disentanglement_loss_and_vjp(
    delta_phi: &[f64],
    cosine_rep: &[Vec<f64>],
    phase_progress: f64,
    config: &DisentanglementConfig,
    grad_delta_phi: &mut [f64],
) -> Result<f64, TrainError> {
    if grad_delta_phi.len() != delta_phi.len() {
        return Err(TrainError::InvalidDimensions {
            context: "eval_disentanglement_loss_and_vjp.grad_delta_phi",
            expected: delta_phi.len(),
            actual: grad_delta_phi.len(),
        });
    }
    grad_delta_phi.fill(0.0);

    if config.num_lanes == 0 || config.lane_stride == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "eval_disentanglement_loss_and_vjp.config_lanes",
            expected: 1,
            actual: 0,
        });
    }
    if !config.tau.is_finite() || config.tau <= 0.0 {
        return Err(TrainError::NonFiniteInput {
            context: "eval_disentanglement_loss_and_vjp.tau",
        });
    }
    let stem_stride = config.num_lanes * config.lane_stride;
    if !delta_phi.len().is_multiple_of(stem_stride) {
        return Err(TrainError::InvalidDimensions {
            context: "eval_disentanglement_loss_and_vjp.delta_phi",
            expected: stem_stride,
            actual: delta_phi.len(),
        });
    }

    let k_rep = delta_phi.len() / stem_stride;
    let taper = disentanglement_taper(phase_progress);
    if k_rep == 0 || taper == 0.0 {
        return Ok(0.0);
    }
    if cosine_rep.len() != k_rep || cosine_rep.iter().any(|row| row.len() != k_rep) {
        return Err(TrainError::InvalidDimensions {
            context: "eval_disentanglement_loss_and_vjp.cosine_rep",
            expected: k_rep,
            actual: cosine_rep.len(),
        });
    }

    let num_lanes = config.num_lanes;
    let lane_stride = config.lane_stride;
    let inv_tau = 1.0 / config.tau;

    let mut energies = vec![0.0_f64; num_lanes];
    let mut probs = vec![vec![0.0_f64; num_lanes]; k_rep];
    let mut qs = vec![vec![0.0_f64; num_lanes]; k_rep];
    let mut scratch = Vec::with_capacity(num_lanes);

    for s in 0..k_rep {
        let stem_slice = &delta_phi[s * stem_stride..(s + 1) * stem_stride];
        for l in 0..num_lanes {
            let lane_slice = &stem_slice[l * lane_stride..(l + 1) * lane_stride];
            energies[l] = inv_tau * lane_slice.iter().map(|&v| v * v).sum::<f64>();
        }
        entmax15_forward_into(&energies, &mut probs[s], &mut qs[s], &mut scratch)?;
    }

    let mut loss_ortho = 0.0_f64;
    let pair_scale = if k_rep >= 2 {
        2.0 / ((k_rep * (k_rep - 1)) as f64)
    } else {
        0.0
    };
    if k_rep >= 2 && config.alpha_ortho != 0.0 {
        for s in 0..k_rep {
            for sp in (s + 1)..k_rep {
                let weight = 1.0 - cosine_rep[s][sp].abs().min(1.0);
                let dot: f64 = probs[s]
                    .iter()
                    .zip(probs[sp].iter())
                    .map(|(a, b)| a * b)
                    .sum();
                loss_ortho += weight * dot;
            }
        }
        loss_ortho *= config.alpha_ortho * pair_scale;
    }

    let stem_scale = 1.0 / (k_rep as f64);
    let mut loss_sparse = 0.0_f64;
    if config.alpha_sparse != 0.0 {
        for p_s in &probs {
            let norm_sq: f64 = p_s.iter().map(|&p| p * p).sum();
            loss_sparse += 1.0 - norm_sq;
        }
        loss_sparse *= config.alpha_sparse * stem_scale;
    }

    let elem_scale = 1.0 / (delta_phi.len() as f64);
    let mut loss_l2 = 0.0_f64;
    if config.alpha_l2 != 0.0 {
        loss_l2 = config.alpha_l2 * elem_scale * delta_phi.iter().map(|&v| v * v).sum::<f64>();
    }

    let total_loss = taper * (loss_ortho + loss_sparse + loss_l2);

    let mut grad_p = vec![0.0_f64; num_lanes];
    let mut grad_e = vec![0.0_f64; num_lanes];
    for s in 0..k_rep {
        grad_p.fill(0.0);
        if k_rep >= 2 && config.alpha_ortho != 0.0 {
            let ortho_coeff = taper * config.alpha_ortho * pair_scale;
            for sp in 0..k_rep {
                if sp == s {
                    continue;
                }
                let weight = ortho_coeff * (1.0 - cosine_rep[s][sp].abs().min(1.0));
                for l in 0..num_lanes {
                    grad_p[l] += weight * probs[sp][l];
                }
            }
        }
        if config.alpha_sparse != 0.0 {
            let sparse_coeff = -2.0 * taper * config.alpha_sparse * stem_scale;
            for l in 0..num_lanes {
                grad_p[l] += sparse_coeff * probs[s][l];
            }
        }
        entmax15_vjp_into(&qs[s], &grad_p, &mut grad_e)?;

        let l2_coeff = 2.0 * taper * config.alpha_l2 * elem_scale;
        let stem_in = &delta_phi[s * stem_stride..(s + 1) * stem_stride];
        let stem_out = &mut grad_delta_phi[s * stem_stride..(s + 1) * stem_stride];
        for l in 0..num_lanes {
            let de_scale = 2.0 * inv_tau * grad_e[l];
            let lane_in = &stem_in[l * lane_stride..(l + 1) * lane_stride];
            let lane_out = &mut stem_out[l * lane_stride..(l + 1) * lane_stride];
            for f in 0..lane_stride {
                lane_out[f] = de_scale * lane_in[f] + l2_coeff * lane_in[f];
            }
        }
    }

    Ok(total_loss)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_disentanglement_taper_smooth_and_zero_before_phase2c() {
        assert_eq!(disentanglement_taper(-0.2), 1.0);
        assert_eq!(disentanglement_taper(0.0), 1.0);
        assert!((disentanglement_taper(0.5) - 0.5).abs() < 1e-12);
        assert!(disentanglement_taper(0.25) > disentanglement_taper(0.75));
        assert_eq!(disentanglement_taper(1.0), 0.0);
        assert_eq!(disentanglement_taper(1.5), 0.0);
    }

    #[test]
    fn test_disentanglement_loss_and_vjp_central_fd_parity() {
        let cfg = DisentanglementConfig {
            tau: 0.3,
            alpha_ortho: 0.12,
            alpha_sparse: 0.05,
            alpha_l2: 0.01,
            num_lanes: 4,
            lane_stride: 3,
        };
        let k_rep = 3_usize;
        let delta_phi = vec![
            0.18, -0.07, 0.04, 0.02, 0.01, -0.02, -0.11, 0.09, 0.03, 0.01, -0.03, 0.02, 0.03, 0.02,
            -0.01, 0.21, -0.14, 0.08, 0.05, -0.04, 0.01, -0.02, 0.06, -0.03, -0.04, 0.01, 0.02,
            -0.05, 0.03, -0.01, 0.24, -0.16, 0.07, 0.09, -0.02, 0.05,
        ];
        let cosine_rep = vec![
            vec![1.0, 0.1, -0.85],
            vec![0.1, 1.0, 0.25],
            vec![-0.85, 0.25, 1.0],
        ];
        let mut grad = vec![0.0_f64; delta_phi.len()];
        let loss =
            eval_disentanglement_loss_and_vjp(&delta_phi, &cosine_rep, 0.35, &cfg, &mut grad)
                .expect("loss+vjp");
        assert!(loss.is_finite() && loss > 0.0);

        let eps = 1e-5;
        let mut tmp_grad = vec![0.0_f64; delta_phi.len()];
        for i in 0..delta_phi.len() {
            let mut p = delta_phi.clone();
            let mut m = delta_phi.clone();
            p[i] += eps;
            m[i] -= eps;
            let lp = eval_disentanglement_loss_and_vjp(&p, &cosine_rep, 0.35, &cfg, &mut tmp_grad)
                .expect("lp");
            let lm = eval_disentanglement_loss_and_vjp(&m, &cosine_rep, 0.35, &cfg, &mut tmp_grad)
                .expect("lm");
            let fd = (lp - lm) / (2.0 * eps);
            let rel_err = (grad[i] - fd).abs() / grad[i].abs().max(fd.abs()).max(1e-12);
            assert!(
                rel_err < 1e-6,
                "VJP FD mismatch at {i}: analytic={}, fd={}, rel_err={rel_err}",
                grad[i],
                fd
            );
        }

        // At p >= 1.0 both loss and gradient must vanish identically.
        let loss_end =
            eval_disentanglement_loss_and_vjp(&delta_phi, &cosine_rep, 1.0, &cfg, &mut grad)
                .expect("taper end");
        assert_eq!(loss_end, 0.0);
        assert!(grad.iter().all(|&g| g == 0.0));
        let _ = k_rep;
    }

    #[test]
    fn test_disentanglement_errors_empty_single_stem_and_zero_weight_branches() {
        assert_eq!(disentanglement_taper(f64::NAN), 0.0);

        let cfg = DisentanglementConfig::default();
        let mut grad = vec![0.0_f64; 20];
        assert!(matches!(
            eval_disentanglement_loss_and_vjp(&[0.0; 20], &[], 0.5, &cfg, &mut grad[..10]),
            Err(TrainError::InvalidDimensions { .. })
        ));
        let bad_lanes = DisentanglementConfig {
            num_lanes: 0,
            ..cfg
        };
        assert!(matches!(
            eval_disentanglement_loss_and_vjp(&[0.0; 20], &[], 0.5, &bad_lanes, &mut grad),
            Err(TrainError::InvalidDimensions { .. })
        ));
        let bad_tau = DisentanglementConfig { tau: 0.0, ..cfg };
        assert!(matches!(
            eval_disentanglement_loss_and_vjp(&[0.0; 20], &[], 0.5, &bad_tau, &mut grad),
            Err(TrainError::NonFiniteInput { .. })
        ));
        let mut bad_grad = vec![0.0_f64; 19];
        assert!(matches!(
            eval_disentanglement_loss_and_vjp(&[0.0; 19], &[], 0.5, &cfg, &mut bad_grad),
            Err(TrainError::InvalidDimensions { .. })
        ));
        let mut empty_grad = Vec::new();
        assert_eq!(
            eval_disentanglement_loss_and_vjp(&[], &[], 0.5, &cfg, &mut empty_grad).unwrap(),
            0.0
        );
        assert!(matches!(
            eval_disentanglement_loss_and_vjp(&[0.0; 20], &[vec![1.0, 0.0]], 0.5, &cfg, &mut grad),
            Err(TrainError::InvalidDimensions { .. })
        ));

        // Single stem (`k_rep == 1`) skips `alpha_ortho` and covers zeroed regularizers.
        let single_cfg = DisentanglementConfig {
            alpha_ortho: 0.0,
            alpha_sparse: 0.0,
            alpha_l2: 0.0,
            ..cfg
        };
        let mut single_phi = vec![0.1_f64; 20];
        single_phi[0] = 0.4;
        let zero_loss = eval_disentanglement_loss_and_vjp(
            &single_phi,
            &[vec![1.0]],
            0.25,
            &single_cfg,
            &mut grad,
        )
        .unwrap();
        assert_eq!(zero_loss, 0.0);
        assert!(grad.iter().all(|&g| g == 0.0));
    }
}
