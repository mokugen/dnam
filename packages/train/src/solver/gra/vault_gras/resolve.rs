//! `< 10 ms` zero-WAV Path-1 Capture Vault stem-toggle and re-weighting re-solver over cached
//! `64 B`-aligned `"GRAS"` summaries (`ADR-0023`, `ADR-0030`, `REQ-5.3`,
//! `ref[train.resume.two-tier-execution]`, `ref[container.proj.stat-uplo-u]`).

use dnam_vm::bin::{ControlBusV5Wire, ControlClampDescriptorWire};
use dnam_vm::control::gra::{GRA_MAX_M, GRA_MAX_XI, GRA_OUT_DELTA_DIM};

use crate::control::gra_bibo::{
    GraBiboProjectionBounds, GraBiboProjectionReport, project_control_bus_v5_wire_bibo,
};
use crate::error::TrainError;
use crate::linalg::{factorize_uplo_u_cholesky, solve_factorized_uplo_u};
use crate::wide_gram::uplo_u_index;

use super::super::forward_bwd::{eval_gra_static_forward_f64, eval_gra_static_reverse_f64};
use super::super::{GraGradsF64, GraParamsF64};
use super::capture::extract_readout_phi;
use super::{GRAS_FLAG_ENABLED, GRAS_FLAG_STAR_CENTER, GrasVaultSummaryWire, READOUT_DIM};

/// Configuration for `< 10 ms` zero-WAV Path-1 Capture Vault stem-toggle / re-weighting re-solve.
#[derive(Clone, Copy, Debug)]
pub struct GrasResolveConfig {
    /// Tikhonov ridge added to per-stem `81 x 81` Gauss-Newton curvature (`1e-3` default).
    pub hessian_ridge: f64,
    /// Anchor ridge pulling readout weights gently toward the starting `ControlBusV5Wire` (`1e-2`).
    pub param_ridge: f64,
    /// Coupled full-Hessian refinement steps following the closed-form `31 x 31` Cholesky readout
    /// solve (`6` default, keeping total wall-clock `< 2 ms`).
    pub refine_steps: usize,
    /// Step size for coupled-Hessian refinement (`0.15` default).
    pub refine_lr: f64,
}

impl Default for GrasResolveConfig {
    fn default() -> Self {
        Self {
            hessian_ridge: 1.0e-3,
            param_ridge: 1.0e-2,
            refine_steps: 6,
            refine_lr: 0.15,
        }
    }
}

/// Result of [`resolve_gra_from_vault_gras_zero_wav`].
#[derive(Clone, Debug)]
pub struct GrasResolveResult {
    /// Updated double-precision unified Arena 0 `GRA(u)` (`V_0 == 0` locked).
    pub gra: GraParamsF64,
    /// Validated post-`fp16` BIBO-safe [`ControlBusV5Wire`].
    pub control_bus_wire: ControlBusV5Wire,
    /// Post-quantization `< 5 us` `O(P + M)` BIBO projection report (`vm_audit_safe == true`).
    pub bibo_report: GraBiboProjectionReport,
    /// Initial weighted `"GRAS"` quadratic surrogate objective across enabled stems.
    pub initial_surrogate: f64,
    /// Final weighted `"GRAS"` quadratic surrogate objective across enabled stems.
    pub final_surrogate: f64,
    /// Number of active non-center stems included in the zero-WAV re-solve.
    pub active_stem_count: usize,
}

/// Re-solves unified Arena 0 [`ControlBusV5Wire`] directly from cached `64 B`-aligned `"GRAS"`
/// Vault summaries under updated per-stem toggle/re-weighting multipliers (`stem_weights_override`)
/// in `< 10 ms` with **zero WAV access**, **zero DSP replay**, `0-ULP` `StarCenter` invariance
/// (`V_0 == 0` locked), and guaranteed `< 5 us` `O(P + M)` convex-hull BIBO safety (`REQ-5.3`,
/// `ref[train.resume.two-tier-execution]`, `ref[container.proj.stat-uplo-u]`).
pub fn resolve_gra_from_vault_gras_zero_wav(
    initial_wire: &ControlBusV5Wire,
    summaries: &[&GrasVaultSummaryWire],
    stem_weights_override: Option<&[f64]>,
    bounds: &GraBiboProjectionBounds,
    descriptors: Option<&[ControlClampDescriptorWire]>,
    cfg: &GrasResolveConfig,
) -> Result<GrasResolveResult, TrainError> {
    let mut gra = GraParamsF64::from_wire(initial_wire)?;
    gra.has_rat_direct = true;
    gra.enforce_anchor_invariant();

    // Collect active non-center stems with positive effective weights.
    let mut active: Vec<(&GrasVaultSummaryWire, f64, [f64; GRA_MAX_XI])> =
        Vec::with_capacity(summaries.len());
    for (idx, &sum) in summaries.iter().enumerate() {
        sum.validate()?;
        if (sum.flags.get() & GRAS_FLAG_STAR_CENTER) != 0 {
            continue;
        }
        let w = if let Some(ov) = stem_weights_override {
            ov.get(idx).copied().unwrap_or(0.0)
        } else if (sum.flags.get() & GRAS_FLAG_ENABLED) != 0 {
            sum.stem_weight.get()
        } else {
            0.0
        };
        if !w.is_finite() || w <= 0.0 {
            continue;
        }
        let xi: [f64; GRA_MAX_XI] = core::array::from_fn(|i| sum.xi_64[i].get());
        active.push((sum, w, xi));
    }

    if active.is_empty() || !gra.active {
        if active.is_empty() && !summaries.is_empty() {
            for row in &mut gra.mat.v_proto {
                row.fill(0.0);
            }
            for row in &mut gra.mat.w_rat_direct {
                row.fill(0.0);
            }
        }
        let mut wire = gra.to_wire()?;
        let bibo_report = project_control_bus_v5_wire_bibo(&mut wire, bounds, descriptors)?;
        gra = GraParamsF64::from_wire(&wire)?;
        return Ok(GrasResolveResult {
            gra,
            control_bus_wire: wire,
            bibo_report,
            initial_surrogate: 0.0,
            final_surrogate: 0.0,
            active_stem_count: 0,
        });
    }

    // 1. Evaluate initial surrogate loss & extract frozen trunk features phi_s = [probs[1..16], y_rat[0..16]] (31-D).
    let mut initial_surrogate = 0.0_f64;
    let mut phis: Vec<[f64; READOUT_DIM]> = Vec::with_capacity(active.len());
    let mut targets_81: Vec<[f64; GRA_OUT_DELTA_DIM]> = Vec::with_capacity(active.len());
    let mut diag_w_81: Vec<[f64; GRA_OUT_DELTA_DIM]> = Vec::with_capacity(active.len());

    for (sum, w, xi) in &active {
        let (tape, y_hat) = eval_gra_static_forward_f64(&gra, xi);
        let (q_loss, _) = sum.eval_quadratic_surrogate(&y_hat, cfg.hessian_ridge);
        initial_surrogate += *w * q_loss;
        phis.push(extract_readout_phi(&tape));

        // Coupled 81x81 Rayleigh-quotient warm-start target y_star = y_ref - eta * g where
        // eta = (g^T g) / (g^T (H + ridge*I) g), accounting for cross-row gain collinearity.
        let g: [f64; GRA_OUT_DELTA_DIM] = core::array::from_fn(|r| sum.grad_81[r].get());
        let y_plus_g: [f64; GRA_OUT_DELTA_DIM] =
            core::array::from_fn(|r| sum.y_ref_81[r].get() + g[r]);
        let (_, g_plus_hg) = sum.eval_quadratic_surrogate(&y_plus_g, cfg.hessian_ridge);
        let mut g_norm_sq = 0.0_f64;
        let mut g_h_g = 0.0_f64;
        for r in 0..GRA_OUT_DELTA_DIM {
            let hg_r = g_plus_hg[r] - g[r];
            g_norm_sq += g[r] * g[r];
            g_h_g += g[r] * hg_r;
        }
        let eta = if g_h_g > 1.0e-18 {
            g_norm_sq / g_h_g
        } else {
            0.0
        };
        let mut y_star = [0.0_f64; GRA_OUT_DELTA_DIM];
        let mut dw = [0.0_f64; GRA_OUT_DELTA_DIM];
        for r in 0..GRA_OUT_DELTA_DIM {
            let h_rr = sum.hess_diag_81[r].get().max(0.0) + cfg.hessian_ridge;
            let step = (eta * g[r]).clamp(-2.0, 2.0);
            y_star[r] = sum.y_ref_81[r].get() - step;
            dw[r] = *w * h_rr;
        }
        targets_81.push(y_star);
        diag_w_81.push(dw);
    }

    // 2. Closed-form 31x31 uplo='U' Cholesky solve per row (sub-millisecond warm-start).
    let mut cand = gra.clone();
    let packed_len = (READOUT_DIM * (READOUT_DIM + 1)) / 2;
    let mut g_uplo = vec![0.0_f64; packed_len];
    let mut rhs = [0.0_f64; READOUT_DIM];
    let mut prior = [0.0_f64; READOUT_DIM];
    let p_ridge = cfg.param_ridge.max(1.0e-6);

    for r in 0..GRA_OUT_DELTA_DIM {
        for k in 0..15 {
            prior[k] = gra.mat.v_proto[k + 1][r];
        }
        prior[15..(GRA_MAX_M + 15)].copy_from_slice(&gra.mat.w_rat_direct[r][..GRA_MAX_M]);
        g_uplo.fill(0.0);
        rhs.fill(0.0);
        for s_idx in 0..active.len() {
            let wr = diag_w_81[s_idx][r];
            let yr = targets_81[s_idx][r];
            let phi = &phis[s_idx];
            for j in 0..READOUT_DIM {
                let pj = phi[j];
                let w_pj = wr * pj;
                rhs[j] += w_pj * yr;
                let base = (j * (j + 1)) / 2;
                for i in 0..=j {
                    g_uplo[base + i] += phi[i] * w_pj;
                }
            }
        }
        for j in 0..READOUT_DIM {
            g_uplo[uplo_u_index(j, j)] += p_ridge;
            rhs[j] += p_ridge * prior[j];
        }
        if let Ok(chol) = factorize_uplo_u_cholesky(READOUT_DIM, &g_uplo, 1.0e-12)
            && let Ok(sol) = solve_factorized_uplo_u(READOUT_DIM, &chol, &rhs)
        {
            for k in 0..15 {
                cand.mat.v_proto[k + 1][r] = sol[k];
            }
            cand.mat.w_rat_direct[r][..GRA_MAX_M].copy_from_slice(&sol[15..(GRA_MAX_M + 15)]);
        }
    }
    cand.enforce_anchor_invariant();
    let _ = cand.project_bibo_in_place(bounds, descriptors);

    // Evaluate warm-start against full coupled 81x81 uplo='U' surrogate; keep only if improved.
    let eval_surrogate = |g_cand: &GraParamsF64| -> (f64, GraGradsF64) {
        let mut tot = 0.0_f64;
        let mut grads = GraGradsF64::zero();
        for (sum, w, xi) in &active {
            let (tape, y_hat) = eval_gra_static_forward_f64(g_cand, xi);
            let (q_loss, mut g81) = sum.eval_quadratic_surrogate(&y_hat, cfg.hessian_ridge);
            tot += *w * q_loss;
            for v in &mut g81 {
                *v *= *w;
            }
            eval_gra_static_reverse_f64(g_cand, &tape, &g81, &[0.0; 16], &mut grads);
        }
        for k in 1..GRA_MAX_M {
            for r in 0..GRA_OUT_DELTA_DIM {
                let diff = g_cand.mat.v_proto[k][r] - gra.mat.v_proto[k][r];
                tot += 0.5 * p_ridge * diff * diff;
                grads.mat.v_proto[k][r] += p_ridge * diff;
            }
        }
        for r in 0..GRA_OUT_DELTA_DIM {
            for k in 0..GRA_MAX_M {
                let diff = g_cand.mat.w_rat_direct[r][k] - gra.mat.w_rat_direct[r][k];
                tot += 0.5 * p_ridge * diff * diff;
                grads.mat.w_rat_direct[r][k] += p_ridge * diff;
            }
        }
        (tot, grads)
    };

    let (init_tot, _) = eval_surrogate(&gra);
    let (cand_tot, _) = eval_surrogate(&cand);
    let mut cur = if cand_tot < init_tot {
        cand
    } else {
        gra.clone()
    };
    let mut best_loss = cand_tot.min(init_tot);
    let mut best_gra = cur.clone();

    // 3. Fast coupled-Hessian projected gradient refinement (zero WAV, sub-millisecond).
    let mut lr = cfg.refine_lr;
    for _ in 0..cfg.refine_steps {
        let (cur_loss, grads) = eval_surrogate(&cur);
        if cur_loss < best_loss {
            best_loss = cur_loss;
            best_gra = cur.clone();
        }
        let mut g_sq = 0.0_f64;
        for k in 1..GRA_MAX_M {
            for r in 0..GRA_OUT_DELTA_DIM {
                let g = grads.mat.v_proto[k][r];
                g_sq += g * g;
            }
        }
        for r in 0..GRA_OUT_DELTA_DIM {
            for k in 0..GRA_MAX_M {
                let g = grads.mat.w_rat_direct[r][k];
                g_sq += g * g;
            }
        }
        let g_norm = g_sq.sqrt();
        if g_norm < 1.0e-10 {
            break;
        }
        let step_scale = lr / (1.0 + g_norm);
        let mut trial = cur.clone();
        for k in 1..GRA_MAX_M {
            for r in 0..GRA_OUT_DELTA_DIM {
                trial.mat.v_proto[k][r] -= step_scale * grads.mat.v_proto[k][r];
            }
        }
        for r in 0..GRA_OUT_DELTA_DIM {
            for k in 0..GRA_MAX_M {
                trial.mat.w_rat_direct[r][k] -= step_scale * grads.mat.w_rat_direct[r][k];
            }
        }
        trial.enforce_anchor_invariant();
        let _ = trial.project_bibo_in_place(bounds, descriptors);
        let (trial_loss, _) = eval_surrogate(&trial);
        if trial_loss < cur_loss {
            cur = trial;
            if trial_loss < best_loss {
                best_loss = trial_loss;
                best_gra = cur.clone();
            }
        } else {
            lr *= 0.5;
        }
    }

    let mut wire = best_gra.to_wire()?;
    let bibo_report = project_control_bus_v5_wire_bibo(&mut wire, bounds, descriptors)?;
    let final_gra = GraParamsF64::from_wire(&wire)?;
    let (final_surrogate, _) = eval_surrogate(&final_gra);

    Ok(GrasResolveResult {
        gra: final_gra,
        control_bus_wire: wire,
        bibo_report,
        initial_surrogate,
        final_surrogate,
        active_stem_count: active.len(),
    })
}
