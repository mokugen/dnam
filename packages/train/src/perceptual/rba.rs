//! Attention Mechanism `#1`: Noise-Floored 2D Residual-Band Attention (`2D-RBA`) over
//! `36 ERB bands x 4 dynamic zones` (`144` cells) with `-30 dB` global floor anchor,
//! `1.5-Entmax` sparse weights, and exact `0-sqrt` reverse-mode VJP
//! (`ref[train.pipeline.offline-attention]`).

use crate::error::TrainError;
use crate::linalg::entmax::{entmax15_forward_into, entmax15_vjp_into};
use crate::perceptual::erblet::N_ERB_BANDS;

/// Number of input-level dynamic zones (`Zone 0..3`).
pub const N_ZONES: usize = 4;

/// Total cells in the `36 ERB x 4 Zone` 2D-RBA grid (`144`).
pub const RBA_CELLS: usize = N_ERB_BANDS * N_ZONES;

/// `-30 dB` global mean target-energy anchor ratio preventing silent-band leakage capture.
pub const RBA_GLOBAL_FLOOR_RATIO: f64 = 1.0e-3;

const _: () = assert!(N_ZONES == 4);
const _: () = assert!(RBA_CELLS == 144);
const _: () = assert!(RBA_GLOBAL_FLOOR_RATIO == 1.0e-3);

/// Configuration for `#1 2D-RBA` attention temperature and `-30 dB` global energy floor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RbaConfig {
    /// Softness temperature `tau > 0` dividing normalized residual scores.
    pub tau: f64,
    /// Relative floor ratio multiplied by mean cell energy (`1e-3` = `-30 dB`).
    pub global_floor_ratio: f64,
}

impl Default for RbaConfig {
    fn default() -> Self {
        Self {
            tau: 0.5,
            global_floor_ratio: RBA_GLOBAL_FLOOR_RATIO,
        }
    }
}

/// Reusable workspace for zero-alloc `#1 2D-RBA` attention evaluation.
#[derive(Clone, Debug)]
pub struct RbaWorkspace {
    anchors: [f64; RBA_CELLS],
    scores: [f64; RBA_CELLS],
    q: [f64; RBA_CELLS],
    grad_scores: [f64; RBA_CELLS],
    scratch: Vec<f64>,
}

impl Default for RbaWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl RbaWorkspace {
    /// Creates a reusable `144`-cell RBA workspace.
    #[must_use]
    pub fn new() -> Self {
        Self {
            anchors: [0.0_f64; RBA_CELLS],
            scores: [0.0_f64; RBA_CELLS],
            q: [0.0_f64; RBA_CELLS],
            grad_scores: [0.0_f64; RBA_CELLS],
            scratch: Vec::with_capacity(RBA_CELLS),
        }
    }
}

/// Computes frozen `144`-cell `2D-RBA` `1.5-Entmax` attention weights (`sum == 1.0`) for
/// WebGPU `Pass 2` kernel / `UattSummary` hotspot attribution.
pub fn compute_rba_weights(
    err_cells: &[f64; RBA_CELLS],
    target_e: &[f64; RBA_CELLS],
    noise_e: &[f64; RBA_CELLS],
    cfg: RbaConfig,
    ws: &mut RbaWorkspace,
) -> Result<[f64; RBA_CELLS], TrainError> {
    let (_, alphas) = rba_loss_and_vjp(err_cells, target_e, noise_e, cfg, ws, None)?;
    Ok(alphas)
}

/// Evaluates differentiable `#1 2D-RBA` attention loss `sum_{b,z} alpha[b,z] * err[b,z]`
/// using `1.5-Entmax` over `-30 dB`-floored normalized residual scores and backpropagates
/// exact reverse-mode gradients into `grad_err_cells`.
pub fn rba_loss_and_vjp(
    err_cells: &[f64; RBA_CELLS],
    target_e: &[f64; RBA_CELLS],
    noise_e: &[f64; RBA_CELLS],
    cfg: RbaConfig,
    ws: &mut RbaWorkspace,
    grad_err_cells: Option<&mut [f64; RBA_CELLS]>,
) -> Result<(f64, [f64; RBA_CELLS]), TrainError> {
    let inv_tau = 1.0 / cfg.tau.max(1.0e-6);
    let mean_y = target_e.iter().map(|&v| v.max(0.0)).sum::<f64>() / (RBA_CELLS as f64);
    let global_floor = cfg.global_floor_ratio.max(0.0) * mean_y + 1.0e-18;

    for i in 0..RBA_CELLS {
        let anchor = (target_e[i].max(0.0) + noise_e[i].max(0.0) + global_floor).max(1.0e-18);
        ws.anchors[i] = anchor;
        ws.scores[i] = (err_cells[i] / anchor) * inv_tau;
    }

    let mut alphas = [0.0_f64; RBA_CELLS];
    let (_, _) = entmax15_forward_into(&ws.scores, &mut alphas, &mut ws.q, &mut ws.scratch)?;
    let loss: f64 = alphas.iter().zip(err_cells).map(|(&a, &e)| a * e).sum();

    if let Some(grad_out) = grad_err_cells {
        entmax15_vjp_into(&ws.q, err_cells, &mut ws.grad_scores)?;
        for i in 0..RBA_CELLS {
            grad_out[i] = alphas[i] + ws.grad_scores[i] * inv_tau / ws.anchors[i];
        }
    }

    Ok((loss, alphas))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rba_36x4_floor_sparsity_and_fd_vjp() {
        let mut err = [0.0_f64; RBA_CELLS];
        let mut tgt = [0.0_f64; RBA_CELLS];
        let mut nse = [0.0_f64; RBA_CELLS];
        for i in 0..RBA_CELLS {
            tgt[i] = if i < 16 {
                1.0e-6
            } else {
                0.05 * ((i % 7) as f64 + 1.0)
            };
            nse[i] = 1.0e-4;
            err[i] = if i == 0 {
                // Silent-band tiny leak that must be suppressed by -30 dB global floor.
                2.0e-5
            } else {
                0.01 + 0.03 * (((i * 3) % 11) as f64) / 10.0
            };
        }

        let cfg = RbaConfig::default();
        let mut ws = RbaWorkspace::new();
        let frozen = compute_rba_weights(&err, &tgt, &nse, cfg, &mut ws).unwrap();
        assert!((frozen.iter().sum::<f64>() - 1.0).abs() < 1.0e-12);
        // Silent band i == 0 is suppressed by -30 dB floor (`global_floor ~ 2e-4`).
        assert!(
            frozen[0] < 1.0e-2,
            "silent band leaked weight: {}",
            frozen[0]
        );

        let mut grad = [0.0_f64; RBA_CELLS];
        let (l0, alphas) =
            rba_loss_and_vjp(&err, &tgt, &nse, cfg, &mut ws, Some(&mut grad)).unwrap();
        assert_eq!(frozen, alphas);
        assert!(l0 > 0.0);

        let eps = 1.0e-7_f64;
        let mut max_rel = 0.0_f64;
        for i in [0_usize, 1, 17, 45, 99, 143] {
            let (mut ep, mut em) = (err, err);
            ep[i] += eps;
            em[i] -= eps;
            let (lp, _) = rba_loss_and_vjp(&ep, &tgt, &nse, cfg, &mut ws, None).unwrap();
            let (lm, _) = rba_loss_and_vjp(&em, &tgt, &nse, cfg, &mut ws, None).unwrap();
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (grad[i] - fd).abs() / fd.abs().max(grad[i].abs()).max(1.0e-12);
            max_rel = max_rel.max(rel);
        }
        assert!(
            max_rel < 1.0e-7,
            "2D-RBA FD mismatch: max_rel={max_rel:.3e}"
        );
    }
}
