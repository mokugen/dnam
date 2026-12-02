//! LOOCV nonlinear-whitened Mahalanobis metric `M_met` (`N_int >= 2`) and `A.1` `1.5-Entmax`
//! prototype seed selection `(k_m, beta_m, V_m)` for `54-D` `NW-PANAMA`
//! (`ref[train.audit.report.prescription]`).

use crate::error::TrainError;
use crate::linalg::{
    checked_uplo_u_packed_len, factorize_uplo_u_cholesky, solve_factorized_uplo_u,
};
use crate::wide_gram::uplo_u_index;

use super::{
    PANAMA_LAMBDA_CP1, PANAMA_MAX_PROTOTYPE_SEEDS, PANAMA_TARGET_DIM, PanamaPrototypeSeed,
};

/// Whitened Mahalanobis precision factor `(0.9 * C_loo / trace_scale + 0.1 * I)^{-1}` when
/// `N_int >= 2`, or unwhitened diagonal fallback when `N_int < 2`.
#[derive(Clone, Debug)]
pub(super) struct PanamaWhiteningMetric {
    pub is_whitened: bool,
    pub uplo_u_factor: Vec<f64>,
    pub active_count: usize,
}

pub(super) struct WhiteningBuildCtx<'a> {
    pub axes_dim: usize,
    pub anchor_gram: &'a [f64],
    pub anchor_rhs: &'a [f64],
    pub interior_indices: &'a [usize],
    pub psi_rows: &'a [Vec<f64>],
    pub targets: &'a [[f64; PANAMA_TARGET_DIM]],
    pub w_sens: &'a [f64; PANAMA_TARGET_DIM],
}

impl PanamaWhiteningMetric {
    fn unwhitened(active_count: usize) -> Self {
        Self {
            is_whitened: false,
            uplo_u_factor: Vec::new(),
            active_count,
        }
    }

    /// Evaluates `delta^T M_met delta` (`delta` already sensitivity-scaled by `w_sens`).
    pub(super) fn quadratic_form(
        &self,
        delta: &[f64; PANAMA_TARGET_DIM],
    ) -> Result<f64, TrainError> {
        if !self.is_whitened {
            return Ok(delta.iter().map(|&d| d * d).sum::<f64>());
        }
        let solved = solve_factorized_uplo_u(PANAMA_TARGET_DIM, &self.uplo_u_factor, delta)?;
        let q = delta
            .iter()
            .zip(solved.iter())
            .map(|(&a, &b)| a * b)
            .sum::<f64>();
        Ok(if q.is_finite() { q.max(0.0) } else { 0.0 })
    }
}

/// Builds the LOOCV nonlinear residual covariance whitening factor `M_met` when `N_int >= 2`.
/// Falls back cleanly to unwhitened diagonal `W_sens` when `N_int < 2` or zero active slots exist.
pub(super) fn build_loocv_whitening_metric(
    ctx: &WhiteningBuildCtx<'_>,
) -> Result<PanamaWhiteningMetric, TrainError> {
    let active_count = ctx.w_sens.iter().filter(|&&w| w > 0.0).count();
    let n_int = ctx.interior_indices.len();
    if n_int < 2 || active_count == 0 {
        return Ok(PanamaWhiteningMetric::unwhitened(active_count));
    }

    let d = ctx.axes_dim;
    let mut g_all = ctx.anchor_gram.to_vec();
    let mut r_all = ctx.anchor_rhs.to_vec();
    for &row_idx in ctx.interior_indices {
        let psi = &ctx.psi_rows[row_idx];
        let tgt = &ctx.targets[row_idx];
        for j in 0..d {
            let pj = psi[j];
            for (i, &pi) in psi.iter().enumerate().take(j + 1) {
                g_all[uplo_u_index(i, j)] += pi * pj;
            }
        }
        for r in 0..PANAMA_TARGET_DIM {
            if ctx.w_sens[r] == 0.0 || tgt[r] == 0.0 {
                continue;
            }
            let base = r * d;
            for c in 0..d {
                r_all[base + c] += psi[c] * tgt[r];
            }
        }
    }

    let r_factor = factorize_uplo_u_cholesky(d, &g_all, PANAMA_LAMBDA_CP1)?;
    let mut theta = vec![0.0_f64; PANAMA_TARGET_DIM * d];
    for r in 0..PANAMA_TARGET_DIM {
        if ctx.w_sens[r] == 0.0 {
            continue;
        }
        let solved = solve_factorized_uplo_u(d, &r_factor, &r_all[r * d..(r + 1) * d])?;
        theta[r * d..(r + 1) * d].copy_from_slice(&solved);
    }

    let pack_54 =
        checked_uplo_u_packed_len(PANAMA_TARGET_DIM).ok_or(TrainError::InvalidDimensions {
            context: "panama_whitening_cov",
            expected: usize::MAX,
            actual: PANAMA_TARGET_DIM,
        })?;
    let mut cov_uplo = vec![0.0_f64; pack_54];
    let inv_n = 1.0 / (n_int as f64);

    for &row_idx in ctx.interior_indices {
        let psi = &ctx.psi_rows[row_idx];
        let tgt = &ctx.targets[row_idx];
        let g_inv_psi = solve_factorized_uplo_u(d, &r_factor, psi)?;
        let h_i = psi
            .iter()
            .zip(g_inv_psi.iter())
            .map(|(&a, &b)| a * b)
            .sum::<f64>()
            .clamp(0.0, 0.95);
        let loo_scale = 1.0 / (1.0 - h_i);

        let mut e_loo = [0.0_f64; PANAMA_TARGET_DIM];
        for r in 0..PANAMA_TARGET_DIM {
            let ws = ctx.w_sens[r];
            if ws == 0.0 {
                continue;
            }
            let pred_r: f64 = theta[r * d..(r + 1) * d]
                .iter()
                .zip(psi.iter())
                .map(|(&w, &p)| w * p)
                .sum();
            e_loo[r] = ws * (tgt[r] - pred_r) * loo_scale;
        }

        for j in 0..PANAMA_TARGET_DIM {
            let ej = e_loo[j] * inv_n;
            if ej == 0.0 {
                continue;
            }
            for (i, &ei) in e_loo.iter().enumerate().take(j + 1) {
                if ei != 0.0 {
                    cov_uplo[uplo_u_index(i, j)] += ei * ej;
                }
            }
        }
    }

    let mut trace = 0.0_f64;
    for (r, &ws) in ctx.w_sens.iter().enumerate() {
        if ws > 0.0 {
            trace += cov_uplo[uplo_u_index(r, r)].max(0.0);
        }
    }
    let trace_scale = (trace / (active_count as f64)).max(1.0e-9);
    let mut reg_uplo = vec![0.0_f64; pack_54];
    for j in 0..PANAMA_TARGET_DIM {
        if ctx.w_sens[j] == 0.0 {
            reg_uplo[uplo_u_index(j, j)] = 1.0;
            continue;
        }
        for i in 0..=j {
            if ctx.w_sens[i] == 0.0 {
                continue;
            }
            let c_ij = cov_uplo[uplo_u_index(i, j)] / trace_scale;
            let diag_shift = if i == j { 0.1 } else { 0.0 };
            reg_uplo[uplo_u_index(i, j)] = 0.9 * c_ij + diag_shift;
        }
    }

    let uplo_u_factor = factorize_uplo_u_cholesky(PANAMA_TARGET_DIM, &reg_uplo, 0.0)?;
    Ok(PanamaWhiteningMetric {
        is_whitened: true,
        uplo_u_factor,
        active_count,
    })
}

/// Emits `A.1` `1.5-Entmax` prototype seeds `(k_m, beta_m, V_m)` anchored at `StarCenter` (`m = 0`)
/// and expanded greedily via farthest-point distance in whitened target space.
pub(super) fn select_entmax_prototype_seeds(
    axes_dim: usize,
    psi_rows: &[Vec<f64>],
    targets: &[[f64; PANAMA_TARGET_DIM]],
    w_sens: &[f64; PANAMA_TARGET_DIM],
    metric: &PanamaWhiteningMetric,
) -> Result<Vec<PanamaPrototypeSeed>, TrainError> {
    let mut seeds = Vec::new();
    seeds.push(PanamaPrototypeSeed {
        k_m: vec![0.0_f64; axes_dim],
        beta_m: 1.0,
        v_m: [0.0_f64; PANAMA_TARGET_DIM],
    });
    if psi_rows.is_empty() || metric.active_count == 0 {
        return Ok(seeds);
    }

    let mut selected: Vec<usize> = Vec::new();
    let max_extra = PANAMA_MAX_PROTOTYPE_SEEDS.saturating_sub(1);
    for _ in 0..max_extra {
        let mut best_idx: Option<usize> = None;
        let mut best_dist = 1.0e-12_f64;

        for (idx, tgt) in targets.iter().enumerate() {
            if selected.contains(&idx) {
                continue;
            }
            let psi_norm_sq: f64 = psi_rows[idx].iter().map(|v| v * v).sum();
            if psi_norm_sq <= 1.0e-12 {
                continue;
            }
            let mut min_d = {
                let mut diff = [0.0_f64; PANAMA_TARGET_DIM];
                for r in 0..PANAMA_TARGET_DIM {
                    diff[r] = w_sens[r] * tgt[r];
                }
                metric.quadratic_form(&diff)?
            };
            for &prev in &selected {
                let mut diff = [0.0_f64; PANAMA_TARGET_DIM];
                for r in 0..PANAMA_TARGET_DIM {
                    diff[r] = w_sens[r] * (tgt[r] - targets[prev][r]);
                }
                let d_prev = metric.quadratic_form(&diff)?;
                if d_prev < min_d {
                    min_d = d_prev;
                }
            }
            if min_d > best_dist {
                best_dist = min_d;
                best_idx = Some(idx);
            }
        }

        let Some(chosen) = best_idx else {
            break;
        };
        selected.push(chosen);
        let psi = &psi_rows[chosen];
        let inv_norm = 1.0 / psi.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0e-12);
        let k_m: Vec<f64> = psi.iter().map(|&v| v * inv_norm).collect();
        let beta_m = (1.0 / best_dist.sqrt().max(0.25)).clamp(0.5, 8.0);
        seeds.push(PanamaPrototypeSeed {
            k_m,
            beta_m,
            v_m: targets[chosen],
        });
    }

    Ok(seeds)
}
