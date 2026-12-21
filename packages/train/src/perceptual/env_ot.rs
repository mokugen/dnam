//! Attention Mechanism `#3`: `36`-Band Huber-Smoothed Temporal `EnvOT` (`O(M_phys)` suffix-sum
//! quotient-rule VJP) and Separable `64 x 32` Log-Domain `TF-Sinkhorn` Divergence with Unrolled
//! Reverse-Mode VJP (`ref[train.pipeline.offline-attention]`).

mod spectral_ot;

use crate::error::TrainError;
use crate::linalg::entmax::logsumexp;
use crate::perceptual::erblet::N_ERB_BANDS;

pub use spectral_ot::{SPECTRAL_OT_NOISE_FLOOR_REL, SPECTRAL_OT_NUM_BINS, SpectralOtPlan};

/// Separable `TF-Sinkhorn` temporal frame bin count (`T = 64`).
pub const TF_SINKHORN_T: usize = 64;

/// Separable `TF-Sinkhorn` spectral ERB bin count (`F = 32`).
pub const TF_SINKHORN_F: usize = 32;

/// Total mass grid cells in `64 x 32` `TF-Sinkhorn` (`2,048`).
pub const TF_SINKHORN_CELLS: usize = TF_SINKHORN_T * TF_SINKHORN_F;

const _: () = assert!(TF_SINKHORN_T == 64);
const _: () = assert!(TF_SINKHORN_F == 32);
const _: () = assert!(TF_SINKHORN_CELLS == 2_048);

/// Evaluates `O(M_phys)` Huber-smoothed temporal Wasserstein-1 (`EnvOT`) between non-negative
/// model band energy `e_hat` and target band energy `e_tgt`, with exact suffix-sum quotient-rule VJP.
pub fn env_ot_band_loss_and_vjp(
    e_hat: &[f64],
    e_tgt: &[f64],
    huber_delta: f64,
    grad_e_hat: Option<&mut [f64]>,
) -> Result<f64, TrainError> {
    let m_len = e_hat.len();
    if m_len == 0 || e_tgt.len() != m_len {
        return Err(TrainError::InvalidDimensions {
            context: "env_ot_band_loss_and_vjp",
            expected: m_len.max(1),
            actual: e_tgt.len(),
        });
    }
    let eps = 1.0e-12_f64;
    let delta = huber_delta.max(1.0e-9);
    let s_hat = e_hat.iter().map(|&v| v.max(0.0)).sum::<f64>() + eps;
    let s_tgt = e_tgt.iter().map(|&v| v.max(0.0)).sum::<f64>() + eps;
    let inv_m = 1.0 / (m_len as f64);

    let mut cdf_hat = 0.0_f64;
    let mut cdf_tgt = 0.0_f64;
    let mut w1 = 0.0_f64;
    let mut d_cdf = vec![0.0_f64; m_len];
    for m in 0..m_len {
        cdf_hat += e_hat[m].max(0.0) / s_hat;
        cdf_tgt += e_tgt[m].max(0.0) / s_tgt;
        let diff = cdf_hat - cdf_tgt;
        let rad = (diff * diff + delta * delta).sqrt();
        w1 += inv_m * (rad - delta);
        d_cdf[m] = inv_m * (diff / rad);
    }

    if let Some(grad) = grad_e_hat {
        if grad.len() != m_len {
            return Err(TrainError::InvalidDimensions {
                context: "env_ot_band_loss_and_vjp(grad)",
                expected: m_len,
                actual: grad.len(),
            });
        }
        let mut suffix = vec![0.0_f64; m_len];
        let mut acc = 0.0_f64;
        for m in (0..m_len).rev() {
            acc += d_cdf[m];
            suffix[m] = acc;
        }
        let dot: f64 = (0..m_len)
            .map(|m| suffix[m] * e_hat[m].max(0.0) / s_hat)
            .sum();
        for m in 0..m_len {
            grad[m] = if e_hat[m] >= 0.0 {
                (suffix[m] - dot) / s_hat
            } else {
                0.0
            };
        }
    }

    Ok(w1)
}

/// Configuration for separable `64 x 32` log-domain `TF-Sinkhorn` divergence.
#[derive(Clone, Debug, PartialEq)]
pub struct TfSinkhornConfig {
    /// Entropic regularization schedule across stages (e.g., `[0.4, 0.15, 0.05]`).
    pub eps_schedule: Vec<f64>,
    /// Unrolled Sinkhorn iterations per epsilon stage (`>= 1`).
    pub steps_per_stage: usize,
    /// Temporal ground-cost weight (`(t1 - t2)^2 / T^2`).
    pub time_cost_weight: f64,
    /// Frequency ground-cost weight (`(f1 - f2)^2 / F^2`).
    pub freq_cost_weight: f64,
    /// Stability mass floor added before normalization.
    pub mass_eps: f64,
}

impl Default for TfSinkhornConfig {
    fn default() -> Self {
        Self {
            eps_schedule: vec![0.40, 0.15, 0.05],
            steps_per_stage: 2,
            time_cost_weight: 1.0,
            freq_cost_weight: 1.0,
            mass_eps: 1.0e-8,
        }
    }
}

impl TfSinkhornConfig {
    /// Fast single-epsilon configuration (`K = 4` unrolled steps at `eps = 0.08`).
    #[must_use]
    pub fn fast_single_stage() -> Self {
        Self {
            eps_schedule: vec![0.08],
            steps_per_stage: 4,
            ..Self::default()
        }
    }
}

/// Precomputed separable `(64x64, 32x32)` ground-cost tables for `TF-Sinkhorn`.
#[derive(Clone, Debug, PartialEq)]
pub struct TfSinkhornPlan {
    /// Temporal cost `c_t[t1 * 64 + t2]`.
    pub cost_t: Vec<f64>,
    /// Frequency cost `c_f[f1 * 32 + f2]`.
    pub cost_f: Vec<f64>,
    /// Unrolled epsilon values per step (`len = eps_schedule.len() * steps_per_stage`).
    pub step_eps: Vec<f64>,
    /// Mass stabilization floor.
    pub mass_eps: f64,
}

#[derive(Clone, Debug)]
struct SinkhornTraceStep {
    eps: f64,
    v_in: Vec<f64>,
    phi: Vec<f64>,
    psi: Vec<f64>,
    u_mid: Vec<f64>,
    alpha: Vec<f64>,
    beta: Vec<f64>,
}

/// Evaluates separable `64 x 32` log-domain Sinkhorn optimal transport cost `OT_eps(p, q)`
/// and optionally pulls back exact unrolled reverse-mode gradients wrt `(p, q)`.
fn ot_eps_forward_and_unrolled_vjp(
    plan: &TfSinkhornPlan,
    p: &[f64],
    q: &[f64],
    need_grad: bool,
) -> (f64, Vec<f64>, Vec<f64>) {
    const T: usize = TF_SINKHORN_T;
    const F: usize = TF_SINKHORN_F;
    const TF: usize = TF_SINKHORN_CELLS;

    let mut a = vec![0.0_f64; TF];
    let mut b = vec![0.0_f64; TF];
    for i in 0..TF {
        a[i] = p[i].max(1.0e-30).ln();
        b[i] = q[i].max(1.0e-30).ln();
    }

    let mut u = vec![0.0_f64; TF];
    let mut v = vec![0.0_f64; TF];
    let mut trace: Vec<SinkhornTraceStep> = if need_grad {
        Vec::with_capacity(plan.step_eps.len())
    } else {
        Vec::new()
    };

    let mut tmp_f = [0.0_f64; F];
    let mut tmp_t = [0.0_f64; T];
    let mut phi = vec![0.0_f64; TF];
    let mut psi = vec![0.0_f64; TF];
    let mut alpha = vec![0.0_f64; TF];
    let mut beta = vec![0.0_f64; TF];

    for &eps in &plan.step_eps {
        let inv_eps = 1.0 / eps;
        let v_in = if need_grad { v.clone() } else { Vec::new() };

        // 1. Update u: phi[t2, f1] = LSE_f2(v[t2, f2] - c_f[f1, f2]/eps)
        for t2 in 0..T {
            for f1 in 0..F {
                for f2 in 0..F {
                    tmp_f[f2] = v[t2 * F + f2] - plan.cost_f[f1 * F + f2] * inv_eps;
                }
                phi[t2 * F + f1] = logsumexp(&tmp_f);
            }
        }
        // psi[t1, f1] = LSE_t2(phi[t2, f1] - c_t[t1, t2]/eps)
        for f1 in 0..F {
            for t1 in 0..T {
                for t2 in 0..T {
                    tmp_t[t2] = phi[t2 * F + f1] - plan.cost_t[t1 * T + t2] * inv_eps;
                }
                psi[t1 * F + f1] = logsumexp(&tmp_t);
            }
        }
        for i in 0..TF {
            u[i] = a[i] - psi[i];
        }

        let u_mid = if need_grad { u.clone() } else { Vec::new() };

        // 2. Update v: alpha[t1, f2] = LSE_f1(u[t1, f1] - c_f[f1, f2]/eps)
        for t1 in 0..T {
            for f2 in 0..F {
                for f1 in 0..F {
                    tmp_f[f1] = u[t1 * F + f1] - plan.cost_f[f1 * F + f2] * inv_eps;
                }
                alpha[t1 * F + f2] = logsumexp(&tmp_f);
            }
        }
        // beta[t2, f2] = LSE_t1(alpha[t1, f2] - c_t[t1, t2]/eps)
        for f2 in 0..F {
            for t2 in 0..T {
                for t1 in 0..T {
                    tmp_t[t1] = alpha[t1 * F + f2] - plan.cost_t[t1 * T + t2] * inv_eps;
                }
                beta[t2 * F + f2] = logsumexp(&tmp_t);
            }
        }
        for i in 0..TF {
            v[i] = b[i] - beta[i];
        }

        if need_grad {
            trace.push(SinkhornTraceStep {
                eps,
                v_in,
                phi: phi.clone(),
                psi: psi.clone(),
                u_mid,
                alpha: alpha.clone(),
                beta: beta.clone(),
            });
        }
    }

    // Primal transport cost <P, C> at final (u, v) and final eps.
    let eps_last = *plan.step_eps.last().unwrap_or(&0.05);
    let inv_eps_last = 1.0 / eps_last;

    // Stabilized contraction via max-shifts so exp() arguments stay <= 0.
    let mut e_v = vec![0.0_f64; TF];
    let mut f_v = vec![0.0_f64; TF];
    let mut m_v = vec![0.0_f64; TF];
    for t2 in 0..T {
        for f1 in 0..F {
            let mut mx = f64::NEG_INFINITY;
            for f2 in 0..F {
                let val = v[t2 * F + f2] - plan.cost_f[f1 * F + f2] * inv_eps_last;
                if val > mx {
                    mx = val;
                }
            }
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            for f2 in 0..F {
                let cf = plan.cost_f[f1 * F + f2];
                let w = (v[t2 * F + f2] - cf * inv_eps_last - mx).exp();
                s0 += w;
                s1 += cf * w;
            }
            m_v[t2 * F + f1] = mx;
            e_v[t2 * F + f1] = s0;
            f_v[t2 * F + f1] = s1;
        }
    }

    let mut cost = 0.0_f64;
    let mut g_u = vec![0.0_f64; TF];
    let mut g_v = vec![0.0_f64; TF];
    let mut g_ev = vec![0.0_f64; TF];
    let mut g_fv = vec![0.0_f64; TF];

    for t1 in 0..T {
        for f1 in 0..F {
            let u_val = u[t1 * F + f1];
            let mut term_sum = 0.0_f64;
            for t2 in 0..T {
                let ct = plan.cost_t[t1 * T + t2];
                let exp_t = (u_val - ct * inv_eps_last + m_v[t2 * F + f1]).exp();
                let inner = ct * e_v[t2 * F + f1] + f_v[t2 * F + f1];
                let term = exp_t * inner;
                term_sum += term;
                if need_grad {
                    g_ev[t2 * F + f1] += exp_t * ct;
                    g_fv[t2 * F + f1] += exp_t;
                }
            }
            cost += term_sum;
            if need_grad {
                g_u[t1 * F + f1] += term_sum;
            }
        }
    }

    if !need_grad {
        return (cost, Vec::new(), Vec::new());
    }

    for t2 in 0..T {
        for f1 in 0..F {
            let mx = m_v[t2 * F + f1];
            let gev = g_ev[t2 * F + f1];
            let gfv = g_fv[t2 * F + f1];
            for f2 in 0..F {
                let cf = plan.cost_f[f1 * F + f2];
                let w = (v[t2 * F + f2] - cf * inv_eps_last - mx).exp();
                g_v[t2 * F + f2] += w * (gev + cf * gfv);
            }
        }
    }

    // Unrolled reverse-mode backpropagation through every Sinkhorn step.
    let mut g_a = vec![0.0_f64; TF];
    let mut g_b = vec![0.0_f64; TF];
    let mut g_beta = vec![0.0_f64; TF];
    let mut g_alpha = vec![0.0_f64; TF];
    let mut g_psi = vec![0.0_f64; TF];
    let mut g_phi = vec![0.0_f64; TF];

    for step in trace.iter().rev() {
        let inv_eps = 1.0 / step.eps;

        // Backward through `v = b - beta`.
        for i in 0..TF {
            g_b[i] += g_v[i];
            g_beta[i] = -g_v[i];
        }
        g_v.fill(0.0);

        // Backward through `beta[t2, f2] = LSE_t1(alpha[t1, f2] - c_t[t1, t2]/eps)`.
        g_alpha.fill(0.0);
        for f2 in 0..F {
            for t2 in 0..T {
                let gb = g_beta[t2 * F + f2];
                let b_val = step.beta[t2 * F + f2];
                for t1 in 0..T {
                    let w = (step.alpha[t1 * F + f2] - plan.cost_t[t1 * T + t2] * inv_eps - b_val)
                        .exp();
                    g_alpha[t1 * F + f2] += gb * w;
                }
            }
        }

        // Backward through `alpha[t1, f2] = LSE_f1(u_mid[t1, f1] - c_f[f1, f2]/eps)`.
        for t1 in 0..T {
            for f2 in 0..F {
                let ga = g_alpha[t1 * F + f2];
                let a_val = step.alpha[t1 * F + f2];
                for f1 in 0..F {
                    let w = (step.u_mid[t1 * F + f1] - plan.cost_f[f1 * F + f2] * inv_eps - a_val)
                        .exp();
                    g_u[t1 * F + f1] += ga * w;
                }
            }
        }

        // Backward through `u_mid = a - psi`.
        for i in 0..TF {
            g_a[i] += g_u[i];
            g_psi[i] = -g_u[i];
        }
        g_u.fill(0.0);

        // Backward through `psi[t1, f1] = LSE_t2(phi[t2, f1] - c_t[t1, t2]/eps)`.
        g_phi.fill(0.0);
        for f1 in 0..F {
            for t1 in 0..T {
                let gp = g_psi[t1 * F + f1];
                let p_val = step.psi[t1 * F + f1];
                for t2 in 0..T {
                    let w =
                        (step.phi[t2 * F + f1] - plan.cost_t[t1 * T + t2] * inv_eps - p_val).exp();
                    g_phi[t2 * F + f1] += gp * w;
                }
            }
        }

        // Backward through `phi[t2, f1] = LSE_f2(v_in[t2, f2] - c_f[f1, f2]/eps)`.
        for t2 in 0..T {
            for f1 in 0..F {
                let gph = g_phi[t2 * F + f1];
                let ph_val = step.phi[t2 * F + f1];
                for f2 in 0..F {
                    let w = (step.v_in[t2 * F + f2] - plan.cost_f[f1 * F + f2] * inv_eps - ph_val)
                        .exp();
                    g_v[t2 * F + f2] += gph * w;
                }
            }
        }
    }

    let mut gp = vec![0.0_f64; TF];
    let mut gq = vec![0.0_f64; TF];
    for i in 0..TF {
        gp[i] = g_a[i] / p[i].max(1.0e-30);
        gq[i] = g_b[i] / q[i].max(1.0e-30);
    }
    (cost, gp, gq)
}

impl TfSinkhornPlan {
    /// Builds a `64 x 32` separable Sinkhorn plan from `cfg`.
    pub fn new(cfg: &TfSinkhornConfig) -> Result<Self, TrainError> {
        if cfg.eps_schedule.is_empty() || cfg.steps_per_stage == 0 {
            return Err(TrainError::InvalidDimensions {
                context: "TfSinkhornPlan::new(empty schedule)",
                expected: 1,
                actual: 0,
            });
        }
        let mut step_eps = Vec::with_capacity(cfg.eps_schedule.len() * cfg.steps_per_stage);
        for &e in &cfg.eps_schedule {
            if !e.is_finite() || e <= 0.0 {
                return Err(TrainError::NonFiniteInput {
                    context: "TfSinkhornPlan::new(eps)",
                });
            }
            for _ in 0..cfg.steps_per_stage {
                step_eps.push(e);
            }
        }
        let mut cost_t = vec![0.0_f64; TF_SINKHORN_T * TF_SINKHORN_T];
        for t1 in 0..TF_SINKHORN_T {
            for t2 in 0..TF_SINKHORN_T {
                let dt = (t1 as f64 - t2 as f64) / (TF_SINKHORN_T as f64);
                cost_t[t1 * TF_SINKHORN_T + t2] = cfg.time_cost_weight * dt * dt;
            }
        }
        let mut cost_f = vec![0.0_f64; TF_SINKHORN_F * TF_SINKHORN_F];
        for f1 in 0..TF_SINKHORN_F {
            for f2 in 0..TF_SINKHORN_F {
                let df = (f1 as f64 - f2 as f64) / (TF_SINKHORN_F as f64);
                cost_f[f1 * TF_SINKHORN_F + f2] = cfg.freq_cost_weight * df * df;
            }
        }
        Ok(Self {
            cost_t,
            cost_f,
            step_eps,
            mass_eps: cfg.mass_eps.max(1.0e-12),
        })
    }

    /// Computes debiased `64 x 32` Sinkhorn divergence `S(e_hat, e_tgt) = OT(p, q) - 0.5*OT(p, p) - 0.5*OT(q, q)`
    /// over non-negative `2,048`-element `(64 x 32)` energy grids, with exact unrolled VJP wrt `e_hat`.
    pub fn sinkhorn_divergence_and_vjp(
        &self,
        e_hat: &[f64],
        e_tgt: &[f64],
        precomputed_ot_qq: Option<f64>,
        grad_e_hat: Option<&mut [f64]>,
    ) -> Result<(f64, f64), TrainError> {
        if e_hat.len() != TF_SINKHORN_CELLS || e_tgt.len() != TF_SINKHORN_CELLS {
            return Err(TrainError::InvalidDimensions {
                context: "TfSinkhornPlan::sinkhorn_divergence_and_vjp",
                expected: TF_SINKHORN_CELLS,
                actual: e_hat.len().min(e_tgt.len()),
            });
        }
        let mut p = vec![0.0_f64; TF_SINKHORN_CELLS];
        let mut q = vec![0.0_f64; TF_SINKHORN_CELLS];
        let mut s_p = 0.0_f64;
        let mut s_q = 0.0_f64;
        for i in 0..TF_SINKHORN_CELLS {
            let pv = e_hat[i].max(0.0) + self.mass_eps;
            let qv = e_tgt[i].max(0.0) + self.mass_eps;
            p[i] = pv;
            q[i] = qv;
            s_p += pv;
            s_q += qv;
        }
        for i in 0..TF_SINKHORN_CELLS {
            p[i] /= s_p;
            q[i] /= s_q;
        }

        let need_grad = grad_e_hat.is_some();
        let (ot_pq, gp_pq, _) = ot_eps_forward_and_unrolled_vjp(self, &p, &q, need_grad);
        let (ot_pp, gp_pp_a, gp_pp_b) = ot_eps_forward_and_unrolled_vjp(self, &p, &p, need_grad);
        let ot_qq = match precomputed_ot_qq {
            Some(v) => v,
            None => ot_eps_forward_and_unrolled_vjp(self, &q, &q, false).0,
        };
        let div = (ot_pq - 0.5 * ot_pp - 0.5 * ot_qq).max(0.0);

        if let Some(grad) = grad_e_hat {
            let mut dot = 0.0_f64;
            let mut gp = vec![0.0_f64; TF_SINKHORN_CELLS];
            for i in 0..TF_SINKHORN_CELLS {
                let g = gp_pq[i] - 0.5 * (gp_pp_a[i] + gp_pp_b[i]);
                gp[i] = g;
                dot += g * p[i];
            }
            for i in 0..TF_SINKHORN_CELLS {
                grad[i] = if e_hat[i] >= 0.0 {
                    (gp[i] - dot) / s_p
                } else {
                    0.0
                };
            }
        }

        Ok((div, ot_qq))
    }
}

/// Pools `(36 ERB bands, m_phys)` energies onto a `64 x 32` `TF-Sinkhorn` grid using uniform
/// area binning in time and linear ERB-to-32 mapping (`0..36 -> 0..32`), and pulls back adjoints.
pub fn downsample_erblet_to_tf64x32(
    band_energies: &[&[f64]],
    m_phys: &[usize],
    out_grid: &mut [f64],
) -> Result<(), TrainError> {
    if band_energies.len() != N_ERB_BANDS
        || m_phys.len() != N_ERB_BANDS
        || out_grid.len() != TF_SINKHORN_CELLS
    {
        return Err(TrainError::InvalidDimensions {
            context: "downsample_erblet_to_tf64x32",
            expected: N_ERB_BANDS,
            actual: band_energies.len(),
        });
    }
    out_grid.fill(0.0);
    for (b, (&eb, &mp)) in band_energies.iter().zip(m_phys).enumerate() {
        let f_bin = (b * TF_SINKHORN_F) / N_ERB_BANDS;
        let len = mp.min(eb.len()).max(1);
        for (m, &val) in eb.iter().enumerate().take(len) {
            let t_bin = ((m * TF_SINKHORN_T) / len).min(TF_SINKHORN_T - 1);
            out_grid[t_bin * TF_SINKHORN_F + f_bin] += val;
        }
    }
    Ok(())
}

/// Exact linear transpose of [`downsample_erblet_to_tf64x32`], scattering `grad_grid` back into
/// per-band frame gradients.
pub fn pullback_tf64x32_to_erblet(
    grad_grid: &[f64],
    m_phys: &[usize],
    grad_bands: &mut [&mut [f64]],
) -> Result<(), TrainError> {
    if grad_bands.len() != N_ERB_BANDS
        || m_phys.len() != N_ERB_BANDS
        || grad_grid.len() != TF_SINKHORN_CELLS
    {
        return Err(TrainError::InvalidDimensions {
            context: "pullback_tf64x32_to_erblet",
            expected: N_ERB_BANDS,
            actual: grad_bands.len(),
        });
    }
    for (b, (gb, &mp)) in grad_bands.iter_mut().zip(m_phys).enumerate() {
        let f_bin = (b * TF_SINKHORN_F) / N_ERB_BANDS;
        let len = mp.min(gb.len()).max(1);
        for (m, dst) in gb.iter_mut().enumerate().take(len) {
            let t_bin = ((m * TF_SINKHORN_T) / len).min(TF_SINKHORN_T - 1);
            *dst += grad_grid[t_bin * TF_SINKHORN_F + f_bin];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_env_ot_and_tf_sinkhorn_unrolled_vjp_fd() {
        // 1. EnvOT 36-band O(M_phys) Wasserstein-1 FD check.
        let m = 96_usize;
        let e_hat: Vec<f64> = (0..m)
            .map(|i| 0.05 + (-(i as f64) / 22.0).exp() + 0.02 * ((i as f64) * 0.21).sin().powi(2))
            .collect();
        let e_tgt: Vec<f64> = (0..m)
            .map(|i| 0.03 + (-(i as f64) / 34.0).exp() + 0.01 * ((i as f64) * 0.17).cos().powi(2))
            .collect();
        let mut g_env = vec![0.0_f64; m];
        let l0 = env_ot_band_loss_and_vjp(&e_hat, &e_tgt, 1.0e-4, Some(&mut g_env)).unwrap();
        assert!(l0 > 0.0);

        let eps = 1.0e-6_f64;
        let mut max_rel_env = 0.0_f64;
        for i in [0_usize, 5, 19, 47, 73, 95] {
            let (mut ep, mut em) = (e_hat.clone(), e_hat.clone());
            ep[i] += eps;
            em[i] -= eps;
            let lp = env_ot_band_loss_and_vjp(&ep, &e_tgt, 1.0e-4, None).unwrap();
            let lm = env_ot_band_loss_and_vjp(&em, &e_tgt, 1.0e-4, None).unwrap();
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (g_env[i] - fd).abs() / fd.abs().max(g_env[i].abs()).max(1.0e-12);
            max_rel_env = max_rel_env.max(rel);
        }
        assert!(
            max_rel_env < 1.0e-7,
            "EnvOT FD mismatch: max_rel={max_rel_env:.3e}"
        );

        // 2. Separable 64x32 TF-Sinkhorn unrolled VJP central-FD check (both single-stage & 3-stage).
        for cfg in [
            TfSinkhornConfig::fast_single_stage(),
            TfSinkhornConfig::default(),
        ] {
            let plan = TfSinkhornPlan::new(&cfg).unwrap();
            let mut grid_hat = vec![0.0_f64; TF_SINKHORN_CELLS];
            let mut grid_tgt = vec![0.0_f64; TF_SINKHORN_CELLS];
            for t in 0..TF_SINKHORN_T {
                for f in 0..TF_SINKHORN_F {
                    let idx = t * TF_SINKHORN_F + f;
                    grid_hat[idx] = 0.1
                        + (-((t as f64) - 18.0).powi(2) / 90.0).exp()
                            * (-((f as f64) - 10.0).powi(2) / 30.0).exp();
                    grid_tgt[idx] = 0.1
                        + (-((t as f64) - 28.0).powi(2) / 110.0).exp()
                            * (-((f as f64) - 16.0).powi(2) / 35.0).exp();
                }
            }
            let (div_id, _) = plan
                .sinkhorn_divergence_and_vjp(&grid_tgt, &grid_tgt, None, None)
                .unwrap();
            assert!(div_id < 1.0e-12, "debiased self-divergence={div_id:.3e}");

            let mut g_tf = vec![0.0_f64; TF_SINKHORN_CELLS];
            let (d0, ot_qq) = plan
                .sinkhorn_divergence_and_vjp(&grid_hat, &grid_tgt, None, Some(&mut g_tf))
                .unwrap();
            assert!(d0 > 0.0);

            let eps_tf = 3.0e-5_f64;
            let max_g = g_tf.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let mut max_rel_tf = 0.0_f64;
            let mut worst = (0_usize, 0_usize, 0.0_f64, 0.0_f64);
            for &idx in &[0_usize, 18 * 32 + 10, 28 * 32 + 16, 55 * 32 + 27, 2047] {
                let (mut gp, mut gm) = (grid_hat.clone(), grid_hat.clone());
                gp[idx] += eps_tf;
                gm[idx] -= eps_tf;
                let (lp, _) = plan
                    .sinkhorn_divergence_and_vjp(&gp, &grid_tgt, Some(ot_qq), None)
                    .unwrap();
                let (lm, _) = plan
                    .sinkhorn_divergence_and_vjp(&gm, &grid_tgt, Some(ot_qq), None)
                    .unwrap();
                let fd = (lp - lm) / (2.0 * eps_tf);
                let denom = fd
                    .abs()
                    .max(g_tf[idx].abs())
                    .max(1.0e-3 * max_g)
                    .max(1.0e-9);
                let rel = (g_tf[idx] - fd).abs() / denom;
                if rel > max_rel_tf {
                    max_rel_tf = rel;
                    worst = (plan.step_eps.len(), idx, g_tf[idx], fd);
                }
            }
            assert!(
                max_rel_tf < 1.0e-6,
                "TF-Sinkhorn unrolled FD mismatch: max_rel={max_rel_tf:.3e} steps={} idx={} ana={:.6e} fd={:.6e}",
                worst.0,
                worst.1,
                worst.2,
                worst.3
            );
        }

        // Dimension and finite-input guard checks across 1-D OT, TF-Sinkhorn, and downsampling.
        assert!(env_ot_band_loss_and_vjp(&[], &[], 1.0, None).is_err());
        let mut short_g = [0.0_f64; 1];
        assert!(
            env_ot_band_loss_and_vjp(&[1.0, 2.0], &[1.0, 2.0], 1.0, Some(&mut short_g)).is_err()
        );
        assert!(
            TfSinkhornPlan::new(&TfSinkhornConfig {
                eps_schedule: vec![],
                ..TfSinkhornConfig::default()
            })
            .is_err()
        );
        assert!(
            TfSinkhornPlan::new(&TfSinkhornConfig {
                eps_schedule: vec![-0.1],
                ..TfSinkhornConfig::default()
            })
            .is_err()
        );
        let plan = TfSinkhornPlan::new(&TfSinkhornConfig::fast_single_stage()).unwrap();
        assert!(
            plan.sinkhorn_divergence_and_vjp(&[1.0; 4], &[1.0; 4], None, None)
                .is_err()
        );
        let mut out_grid = [0.0_f64; TF_SINKHORN_CELLS];
        assert!(downsample_erblet_to_tf64x32(&[&[1.0_f64; 8][..]], &[8], &mut out_grid).is_err());
        let mut band0 = [0.0_f64; 8];
        let mut empty_bands: [&mut [f64]; 1] = [&mut band0[..]];
        assert!(pullback_tf64x32_to_erblet(&out_grid, &[8], &mut empty_bands).is_err());
    }
}
