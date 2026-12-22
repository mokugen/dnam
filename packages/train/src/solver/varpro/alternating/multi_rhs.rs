//! Multi-RHS (`K_rep <= 4`) shared-backbone `M_0..M_4` & `L/D/S` `VarPro` co-training
//! (`ADR-0030`, `REQ-1.6`, `REQ-1.9`, `ref[train.pipeline.backbone-trajectory-opt]`).
//!
//! When `P >= 1` captures supply up to `3` diverse off-pivot shared-`INPC` stems alongside
//! `ReferencePivot` (`k = 0`), one strip forward pass extracts the `28`-column basis
//! `\Phi(u_dry; \Theta_shared)` and one `<= 30 x 30` `uplo = 'U'` Cholesky factorization solves
//! all `K_rep <= 4` per-stem readouts in `< 0.2 ms`. The outer loop pulls back the weighted
//! Envelope-Theorem gradient `0.55 * L_0 + (0.45 / (K_rep - 1)) * sum_{k>=1} scale_k * L_k` into
//! shared `M_0..M_4` and `L/D/S` while locking `model.strips[0].w_ro_lr` strictly to stem `0`
//! (`ReferencePivot`) for `0-ULP` pivot readout exactness.

mod upper_locked;

use core::f64::consts::FRAC_1_SQRT_2;

use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT};

use crate::error::TrainError;
use crate::linalg::cholesky::{factorize_uplo_u_cholesky_exact_no_ridge, solve_factorized_uplo_u};
use crate::solver::eval::{
    LowerTierStripCache, SonaV5EvalConfig, SonaV5EvalGrads, eval_v5_model_chunked_bptt_cached,
    eval_v5_model_forward_cached, extract_v5_basis_matrix_1x_cached,
};
use crate::solver::model::SonaV5ModelF64;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::basis::{
    SONA_V5_G_DI_COL, SonaV5BasisMatrix, extract_v5_basis_matrix_1x, filter_basis_by_t_reflections,
    pack_model_readout_weights,
};
use super::fast_proj::{
    PreweightedVarProContext, ProjectedVarProEval, apply_unclamped_readout_weights,
    has_active_post_tank_or_q, slot31_non_unit, weight_basis_columns_from_col,
};

/// Maximum number of off-pivot auxiliary shared-`INPC` stems co-trained alongside `ReferencePivot`
/// (`K_rep = 1 + MAX_MULTI_RHS_AUX_STEMS = 4`).
pub const MAX_MULTI_RHS_AUX_STEMS: usize = 3;

/// Fixed objective share anchored on `ReferencePivot` (`stem 0`, `0.55`).
pub const MULTI_RHS_PIVOT_WEIGHT: f64 = 0.55;

/// Total objective share distributed equally across off-pivot stems `1..K_rep` (`0.45`).
pub const MULTI_RHS_AUX_TOTAL_WEIGHT: f64 = 1.0 - MULTI_RHS_PIVOT_WEIGHT;

const _: () = assert!(
    MAX_MULTI_RHS_AUX_STEMS == 3
        && MULTI_RHS_PIVOT_WEIGHT > 0.5
        && MULTI_RHS_AUX_TOTAL_WEIGHT > 0.0
        && (MULTI_RHS_PIVOT_WEIGHT + MULTI_RHS_AUX_TOTAL_WEIGHT) == 1.0
);

type FreeWeightPair = (Vec<f64>, Vec<f64>);

struct RenderedStemProj {
    w_l: Vec<f64>,
    w_r: Vec<f64>,
    out_l: Vec<f64>,
    out_r: Vec<f64>,
    loss: f64,
}

/// Owned PDC-aligned stereo target waveform for one off-pivot shared-`INPC` stem co-trained in
/// Multi-RHS `VarPro` backbone boosting (`Tier::Lite`).
#[derive(Clone, Debug)]
pub struct MultiRhsAuxStem {
    /// PDC-aligned Left target waveform matching the active `ReferencePivot` dry buffer.
    pub target_l: Vec<f64>,
    /// PDC-aligned Right target waveform matching the active `ReferencePivot` dry buffer.
    pub target_r: Vec<f64>,
}

/// Pre-weighted auxiliary stem targets sharing `PreweightedVarProContext`'s `(erb_filter, sqrt_zone)`
/// operator so one shared `uplo = 'U'` Cholesky factor solves all `K_rep <= 4` stems simultaneously.
#[derive(Clone, Debug)]
pub struct MultiRhsVarProContext {
    /// Pre-weighted auxiliary stem targets `(yw_l, yw_r)` (`len <= 3`).
    aux_yw_l: Vec<Vec<f64>>,
    aux_yw_r: Vec<Vec<f64>>,
    /// Optional per-stem frozen wire-evaluated lower-tier trajectory `(lo_l, lo_r)` for upper
    /// tiers (`Full..Ultra`), paired with pre-weighted residual `W (y_k - lo_k)`.
    aux_locked_out_lr: Vec<Option<(Vec<f64>, Vec<f64>)>>,
    aux_res_yw_lr: Vec<Option<(Vec<f64>, Vec<f64>)>>,
    /// Constant `theta`-independent objective weight `omega_k = (0.45 / (K_rep - 1)) * energy_scale_k`.
    aux_weights: Vec<f64>,
    /// Pivot objective weight (`0.55` when `!aux.is_empty()`, `1.0` otherwise).
    pivot_weight: f64,
}

/// Output of a single Multi-RHS (`K_rep <= 4`) shared-Cholesky `VarPro` trial evaluation.
#[derive(Clone, Debug)]
pub struct MultiRhsProjectedEval {
    /// Weighted joint reduced-manifold objective `0.55 * L_0 + sum_{k>=1} omega_k * L_k`.
    pub joint_loss: f64,
    /// `ReferencePivot` (`stem 0`) exact projection result (written into `model`).
    pub pivot: ProjectedVarProEval,
    /// Per-auxiliary-stem solved readout weights `(w_l, w_r)` (NOT written into `model`).
    pub aux_w_lr: Vec<(Vec<f64>, Vec<f64>)>,
    /// Per-auxiliary-stem rendered `1x` outputs `(out_l, out_r)`.
    pub aux_out_lr: Vec<(Vec<f64>, Vec<f64>)>,
}

impl MultiRhsVarProContext {
    /// Pre-weights up to `MAX_MULTI_RHS_AUX_STEMS` (`3`) auxiliary stems using `base`'s cached
    /// `erb_filter` and `sqrt_zone`, freezing constant `theta`-independent energy-balanced weights.
    #[must_use]
    pub fn build(base: &PreweightedVarProContext, aux_stems: &[MultiRhsAuxStem]) -> Self {
        Self::build_with_locked_lower(base, aux_stems, &[])
    }

    /// Variant of [`Self::build`] accepting per-auxiliary-stem frozen lower-tier trajectories
    /// `y_hat_k^{(<t)}` so upper tiers (`Full..Ultra`) fit `Delta y_t` against each stem's own
    /// control-modulated lower-tier residual rather than the pivot's (`ADR-0030`, `REQ-5.6`).
    #[must_use]
    pub fn build_with_locked_lower(
        base: &PreweightedVarProContext,
        aux_stems: &[MultiRhsAuxStem],
        locked_lower_out_lr: &[Option<(Vec<f64>, Vec<f64>)>],
    ) -> Self {
        let built = upper_locked::build_multi_rhs_aux_buffers(base, aux_stems, locked_lower_out_lr);
        Self {
            aux_yw_l: built.aux_yw_l,
            aux_yw_r: built.aux_yw_r,
            aux_locked_out_lr: built.aux_locked_out_lr,
            aux_res_yw_lr: built.aux_res_yw_lr,
            aux_weights: built.aux_weights,
            pivot_weight: built.pivot_weight,
        }
    }

    /// Returns total number of active stems `K_rep = 1 + aux_count` (`1..=4`).
    #[inline]
    #[must_use]
    pub fn num_stems(&self) -> usize {
        1 + self.aux_yw_l.len()
    }

    /// Returns `true` when at least one valid off-pivot stem is active (`K_rep >= 2`).
    #[inline]
    #[must_use]
    pub fn is_multi_rhs(&self) -> bool {
        !self.aux_yw_l.is_empty()
    }

    /// Runs **1** strip forward pass (`extract_v5_basis_matrix_1x_cached`) and **1** `uplo = 'U'`
    /// Cholesky factorization solving all `K_rep <= 4` stems simultaneously, locking `model`'s
    /// `w_ro_lr` and `g_di_lr` strictly to stem `0` (`ReferencePivot`).
    pub fn project_readout_multi_rhs_cached(
        &self,
        base: &PreweightedVarProContext,
        model: &mut SonaV5ModelF64,
        dry_l: &[f64],
        dry_r: &[f64],
        eval_cfg: &SonaV5EvalConfig,
        lower_cache: Option<&LowerTierStripCache>,
    ) -> Result<MultiRhsProjectedEval, TrainError> {
        if self.aux_yw_l.is_empty() {
            let pivot = base.project_readout_exact_cholesky_cached(
                model,
                dry_l,
                dry_r,
                eval_cfg,
                lower_cache,
            )?;
            return Ok(MultiRhsProjectedEval {
                joint_loss: pivot.vp_loss,
                pivot,
                aux_w_lr: Vec::new(),
                aux_out_lr: Vec::new(),
            });
        }

        let n = base.num_frames.min(dry_l.len()).min(dry_r.len());
        let phi = if let Some(cache) = lower_cache {
            extract_v5_basis_matrix_1x_cached(
                model,
                &dry_l[..n],
                &dry_r[..n],
                eval_cfg,
                Some(cache),
            )?
        } else {
            extract_v5_basis_matrix_1x(model, &dry_l[..n], &dry_r[..n], eval_cfg)?
        };
        let psi = filter_basis_by_t_reflections(&phi, model, eval_cfg);
        let start_col = base.unlock_from_col.min(psi.dim);
        let mut psi_w = weight_basis_columns_from_col(
            &psi,
            start_col,
            &base.sqrt_zone,
            &base.erb_filter,
            base.warmup_frames,
        );
        let dim = psi_w.dim;
        let free_dim = dim - start_col;
        if base.lock_g_di_zero && start_col <= SONA_V5_G_DI_COL && SONA_V5_G_DI_COL < dim {
            let g0 = SONA_V5_G_DI_COL * n;
            psi_w.cols_l[g0..g0 + n].fill(0.0);
            psi_w.cols_r[g0..g0 + n].fill(0.0);
        }
        let (cur_wl, cur_wr) = pack_model_readout_weights(model, eval_cfg.tier);
        let stereo_out = (model.header_flags & DNBN_FLAG_STEREO_OUT) != 0;
        let single_input = (model.header_flags & DNBN_FLAG_SINGLE_INPUT) != 0;
        let nl_post = has_active_post_tank_or_q(model, eval_cfg);

        // Build target list `[stem 0 (pivot), stem 1..K_rep]` subtracting any locked/post-tank base.
        let (base_l0, base_r0) = base.compute_residual_targets(
            model,
            (&dry_l[..n], &dry_r[..n]),
            eval_cfg,
            &psi,
            (&cur_wl, &cur_wr),
            lower_cache,
        )?;
        let delta_base_l: Vec<f64> = (0..n).map(|i| base.yw_l[i] - base_l0[i]).collect();
        let delta_base_r: Vec<f64> = (0..n).map(|i| base.yw_r[i] - base_r0[i]).collect();

        let k_rep = self.num_stems();
        let mut targets_l: Vec<Vec<f64>> = Vec::with_capacity(k_rep);
        let mut targets_r: Vec<Vec<f64>> = Vec::with_capacity(k_rep);
        targets_l.push(base_l0);
        targets_r.push(base_r0);
        for k in 0..self.aux_yw_l.len() {
            if let Some((ref rywl, ref rywr)) = self.aux_res_yw_lr[k] {
                targets_l.push(rywl.clone());
                targets_r.push(rywr.clone());
            } else {
                let tl: Vec<f64> = (0..n)
                    .map(|i| self.aux_yw_l[k][i] - delta_base_l[i])
                    .collect();
                let tr: Vec<f64> = (0..n)
                    .map(|i| self.aux_yw_r[k][i] - delta_base_r[i])
                    .collect();
                targets_l.push(tl);
                targets_r.push(tr);
            }
        }

        // Factorize ONE shared Gram Cholesky per channel topology and solve all `K_rep` RHS columns!
        let free_solutions = solve_multi_rhs_free_channels(
            base,
            &psi_w,
            &targets_l,
            &targets_r,
            stereo_out,
            single_input,
        )?;

        let render_stem = |w_free_l: &[f64],
                           w_free_r: &[f64],
                           yw_l_tgt: &[f64],
                           yw_r_tgt: &[f64],
                           locked_lo: Option<(&[f64], &[f64])>|
         -> Result<RenderedStemProj, TrainError> {
            let mut wl = cur_wl.clone();
            let mut wr = cur_wr.clone();
            wl[start_col..dim].copy_from_slice(w_free_l);
            wr[start_col..dim].copy_from_slice(w_free_r);
            if base.lock_g_di_zero && SONA_V5_G_DI_COL < dim {
                wl[SONA_V5_G_DI_COL] = 0.0;
                wr[SONA_V5_G_DI_COL] = 0.0;
            }
            let (ol, or) = if let Some((lo_l, lo_r)) = locked_lo {
                upper_locked::reconstruct_locked_lower_plus_free(
                    &psi,
                    start_col,
                    &wl[start_col..dim],
                    &wr[start_col..dim],
                    lo_l,
                    lo_r,
                    stereo_out,
                )
            } else if nl_post || slot31_non_unit(eval_cfg) {
                let mut m_k = model.clone();
                apply_unclamped_readout_weights(&mut m_k, eval_cfg.tier, &wl, &wr, start_col);
                let fwd = eval_v5_model_forward_cached(
                    &m_k,
                    &dry_l[..n],
                    &dry_r[..n],
                    eval_cfg,
                    lower_cache,
                )?;
                (fwd.out_l, fwd.out_r)
            } else {
                let (mut ol, mut or) = psi.contract_weights(&wl, &wr);
                if !stereo_out {
                    for i in 0..n {
                        let m = 0.5 * (ol[i] + or[i]);
                        ol[i] = m;
                        or[i] = m;
                    }
                }
                (ol, or)
            };
            let loss_k = eval_vp_loss_against_target(
                base, &ol, &or, yw_l_tgt, yw_r_tgt, w_free_l, w_free_r, free_dim,
            );
            Ok(RenderedStemProj {
                w_l: wl,
                w_r: wr,
                out_l: ol,
                out_r: or,
                loss: loss_k,
            })
        };

        let p0 = render_stem(
            &free_solutions[0].0,
            &free_solutions[0].1,
            &base.yw_l,
            &base.yw_r,
            None,
        )?;

        let mut joint_loss = self.pivot_weight * p0.loss;
        let mut aux_w_lr = Vec::with_capacity(self.aux_yw_l.len());
        let mut aux_out_lr = Vec::with_capacity(self.aux_yw_l.len());
        for k in 0..self.aux_yw_l.len() {
            let lo_ref = self.aux_locked_out_lr[k]
                .as_ref()
                .map(|(l, r)| (l.as_slice(), r.as_slice()));
            let pk = render_stem(
                &free_solutions[1 + k].0,
                &free_solutions[1 + k].1,
                &self.aux_yw_l[k],
                &self.aux_yw_r[k],
                lo_ref,
            )?;
            joint_loss += self.aux_weights[k] * pk.loss;
            aux_w_lr.push((pk.w_l, pk.w_r));
            aux_out_lr.push((pk.out_l, pk.out_r));
        }

        // Strictly lock `model` readouts to stem 0 (`ReferencePivot`)!
        apply_unclamped_readout_weights(model, eval_cfg.tier, &p0.w_l, &p0.w_r, start_col);

        Ok(MultiRhsProjectedEval {
            joint_loss,
            pivot: ProjectedVarProEval {
                vp_loss: p0.loss,
                out_l: p0.out_l,
                out_r: p0.out_r,
                w_l: p0.w_l,
                w_r: p0.w_r,
            },
            aux_w_lr,
            aux_out_lr,
        })
    }

    /// Pulls back the exact weighted Multi-RHS Envelope-Theorem gradient
    /// `0.55 * grad_0 + sum_{k>=1} omega_k * grad_k` into shared `M_0..M_4` and `L/D/S` grads.
    pub fn eval_multi_rhs_bptt_grads_cached(
        &self,
        base: &PreweightedVarProContext,
        model_pivot: &SonaV5ModelF64,
        proj: &MultiRhsProjectedEval,
        dry_lr: (&[f64], &[f64]),
        eval_cfg: &SonaV5EvalConfig,
        lower_cache: Option<&LowerTierStripCache>,
    ) -> Result<SonaV5EvalGrads, TrainError> {
        let (dry_l, dry_r) = dry_lr;
        let n = base.num_frames.min(dry_l.len()).min(dry_r.len());
        let start_col = base.unlock_from_col;
        if let Some(cache) = lower_cache
            && let Some(fast_grads) = upper_locked::try_eval_multi_rhs_bptt_single_pass(
                self,
                base,
                model_pivot,
                proj,
                dry_lr,
                eval_cfg,
                cache,
            )?
        {
            return Ok(fast_grads);
        }

        let mut gl = vec![0.0_f64; n];
        let mut gr = vec![0.0_f64; n];
        compute_vp_adjoints_for_target(
            base,
            &proj.pivot.out_l,
            &proj.pivot.out_r,
            &base.yw_l,
            &base.yw_r,
            self.pivot_weight,
            &mut gl,
            &mut gr,
        );
        let mut acc = eval_v5_model_chunked_bptt_cached(
            model_pivot,
            &dry_l[..n],
            &dry_r[..n],
            &gl,
            &gr,
            eval_cfg,
            lower_cache,
        )?
        .grads;

        for (k, ((wlk, wrk), (olk, ork))) in proj.aux_w_lr.iter().zip(&proj.aux_out_lr).enumerate()
        {
            let wk = self.aux_weights[k];
            if wk <= 0.0 {
                continue;
            }
            compute_vp_adjoints_for_target(
                base,
                olk,
                ork,
                &self.aux_yw_l[k],
                &self.aux_yw_r[k],
                wk,
                &mut gl,
                &mut gr,
            );
            let mut m_k = model_pivot.clone();
            apply_unclamped_readout_weights(&mut m_k, eval_cfg.tier, wlk, wrk, start_col);
            let bptt_k = eval_v5_model_chunked_bptt_cached(
                &m_k,
                &dry_l[..n],
                &dry_r[..n],
                &gl,
                &gr,
                eval_cfg,
                lower_cache,
            )?;
            acc.add_assign(&bptt_k.grads);
        }
        Ok(acc)
    }
}

fn factorize_shared_gram_1ch(
    cols: &[f64],
    n: usize,
    start_col: usize,
    free_dim: usize,
    warmup: usize,
    fixed_ridge: f64,
    diag_ridge: Option<&[f64]>,
) -> Result<Vec<f64>, TrainError> {
    let w_start = warmup.min(n);
    let mut gram = vec![0.0_f64; uplo_u_packed_len(free_dim)];
    for c in 0..free_dim {
        let col_c = &cols[(start_col + c) * n + w_start..(start_col + c) * n + n];
        let col_off = uplo_u_index(0, c);
        let g_col = &mut gram[col_off..col_off + c + 1];
        for (r, dst) in g_col.iter_mut().enumerate() {
            let col_r = &cols[(start_col + r) * n + w_start..(start_col + r) * n + n];
            let mut sum = 0.0_f64;
            for (&a, &b) in col_r.iter().zip(col_c) {
                sum += a * b;
            }
            *dst = sum;
        }
    }
    if let Some(dr) = diag_ridge
        && dr.len() == free_dim
    {
        for (c, &rc) in dr.iter().enumerate() {
            gram[uplo_u_index(c, c)] += rc.max(1.0e-12);
        }
    } else {
        let ridge = fixed_ridge.max(1.0e-12);
        for c in 0..free_dim {
            gram[uplo_u_index(c, c)] += ridge;
        }
    }
    if let Ok(r) = factorize_uplo_u_cholesky_exact_no_ridge(free_dim, &gram) {
        return Ok(r);
    }
    let mut dmax = 0.0_f64;
    for c in 0..free_dim {
        dmax = dmax.max(gram[uplo_u_index(c, c)]);
    }
    let jitter = (dmax * 1.0e-10).max(1.0e-12);
    for c in 0..free_dim {
        gram[uplo_u_index(c, c)] += jitter;
    }
    factorize_uplo_u_cholesky_exact_no_ridge(free_dim, &gram)
}

fn solve_rhs_against_factor(
    cols: &[f64],
    n: usize,
    start_col: usize,
    free_dim: usize,
    warmup: usize,
    r_upper: &[f64],
    target: &[f64],
) -> Result<Vec<f64>, TrainError> {
    let w_start = warmup.min(n);
    let t_slice = &target[w_start..n];
    let mut rhs = vec![0.0_f64; free_dim];
    for c in 0..free_dim {
        let col_c = &cols[(start_col + c) * n + w_start..(start_col + c) * n + n];
        let mut r_sum = 0.0_f64;
        for (&a, &b) in col_c.iter().zip(t_slice) {
            r_sum += a * b;
        }
        rhs[c] = r_sum;
    }
    solve_factorized_uplo_u(free_dim, r_upper, &rhs)
}

fn solve_multi_rhs_free_channels(
    base: &PreweightedVarProContext,
    psi_w: &SonaV5BasisMatrix,
    targets_l: &[Vec<f64>],
    targets_r: &[Vec<f64>],
    stereo_out: bool,
    single_input: bool,
) -> Result<Vec<FreeWeightPair>, TrainError> {
    let n = psi_w.num_frames;
    let dim = psi_w.dim;
    let start_col = base.unlock_from_col.min(dim);
    let free_dim = dim - start_col;
    let k_rep = targets_l.len();
    if free_dim == 0 {
        return Ok(vec![(Vec::new(), Vec::new()); k_rep]);
    }
    let col_ridges = base.active_col_ridges(free_dim);
    let mut out = Vec::with_capacity(k_rep);

    if stereo_out {
        let r_l = factorize_shared_gram_1ch(
            &psi_w.cols_l,
            n,
            start_col,
            free_dim,
            base.warmup_frames,
            base.fixed_ridge,
            col_ridges.map(|(sl, _)| sl),
        )?;
        let r_r = factorize_shared_gram_1ch(
            &psi_w.cols_r,
            n,
            start_col,
            free_dim,
            base.warmup_frames,
            base.fixed_ridge,
            col_ridges.map(|(_, sr)| sr),
        )?;
        for k in 0..k_rep {
            let wl = solve_rhs_against_factor(
                &psi_w.cols_l,
                n,
                start_col,
                free_dim,
                base.warmup_frames,
                &r_l,
                &targets_l[k],
            )?;
            let wr = solve_rhs_against_factor(
                &psi_w.cols_r,
                n,
                start_col,
                free_dim,
                base.warmup_frames,
                &r_r,
                &targets_r[k],
            )?;
            out.push((wl, wr));
        }
        return Ok(out);
    }

    if psi_w.mono_4lane || single_input || psi_w.cols_l == psi_w.cols_r {
        let avg_ridge: Option<Vec<f64>> =
            col_ridges.map(|(sl, sr)| sl.iter().zip(sr).map(|(&a, &b)| 0.5 * (a + b)).collect());
        let r_m = factorize_shared_gram_1ch(
            &psi_w.cols_l,
            n,
            start_col,
            free_dim,
            base.warmup_frames,
            base.fixed_ridge,
            avg_ridge.as_deref(),
        )?;
        for k in 0..k_rep {
            let avg_t: Vec<f64> = targets_l[k]
                .iter()
                .zip(&targets_r[k])
                .map(|(&a, &b)| 0.5 * (a + b))
                .collect();
            let wl = solve_rhs_against_factor(
                &psi_w.cols_l,
                n,
                start_col,
                free_dim,
                base.warmup_frames,
                &r_m,
                &avg_t,
            )?;
            let wr = wl.clone();
            out.push((wl, wr));
        }
        return Ok(out);
    }

    // `2 -> 1` stereo-input / mono-output shared Cholesky factor.
    let mut joint_cols = vec![0.0_f64; 2 * free_dim * n];
    for c in 0..free_dim {
        let sl = &psi_w.cols_l[(start_col + c) * n..(start_col + c + 1) * n];
        let sr = &psi_w.cols_r[(start_col + c) * n..(start_col + c + 1) * n];
        for i in base.warmup_frames..n {
            joint_cols[c * n + i] = FRAC_1_SQRT_2 * sl[i];
            joint_cols[(free_dim + c) * n + i] = FRAC_1_SQRT_2 * sr[i];
        }
    }
    let joint_ridge: Option<Vec<f64>> = col_ridges.map(|(sl, sr)| {
        let mut v = Vec::with_capacity(2 * free_dim);
        v.extend_from_slice(sl);
        v.extend_from_slice(sr);
        v
    });
    let r_joint = factorize_shared_gram_1ch(
        &joint_cols,
        n,
        0,
        2 * free_dim,
        base.warmup_frames,
        base.fixed_ridge,
        joint_ridge.as_deref(),
    )?;
    for k in 0..k_rep {
        let jt: Vec<f64> = targets_l[k]
            .iter()
            .zip(&targets_r[k])
            .map(|(&a, &b)| FRAC_1_SQRT_2 * (a + b))
            .collect();
        let wj = solve_rhs_against_factor(
            &joint_cols,
            n,
            0,
            2 * free_dim,
            base.warmup_frames,
            &r_joint,
            &jt,
        )?;
        out.push((wj[..free_dim].to_vec(), wj[free_dim..].to_vec()));
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn eval_vp_loss_against_target(
    base: &PreweightedVarProContext,
    out_l: &[f64],
    out_r: &[f64],
    yw_l_tgt: &[f64],
    yw_r_tgt: &[f64],
    w_free_l: &[f64],
    w_free_r: &[f64],
    free_dim: usize,
) -> f64 {
    let n = base.num_frames.min(out_l.len()).min(out_r.len());
    let mut ye_l = vec![0.0_f64; n];
    let mut ye_r = vec![0.0_f64; n];
    base.erb_filter
        .apply_pair(&out_l[..n], &out_r[..n], &mut ye_l, &mut ye_r);
    let mut quad = 0.0_f64;
    for i in base.warmup_frames..n {
        let sw = base.sqrt_zone[i];
        let rl = sw * ye_l[i] - yw_l_tgt[i];
        let rr = sw * ye_r[i] - yw_r_tgt[i];
        quad += rl * rl + rr * rr;
    }
    let reg_term = if let Some((sl, sr)) = base.active_col_ridges(free_dim) {
        let mut acc = 0.0_f64;
        for ((&wl, &wr), (&rl, &rr)) in w_free_l.iter().zip(w_free_r).zip(sl.iter().zip(sr)) {
            acc += rl * wl * wl + rr * wr * wr;
        }
        0.5 * acc
    } else {
        let reg: f64 = w_free_l
            .iter()
            .zip(w_free_r)
            .map(|(&a, &b)| a * a + b * b)
            .sum();
        0.5 * base.fixed_ridge * reg
    };
    0.5 * quad + reg_term
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_vp_adjoints_for_target(
    base: &PreweightedVarProContext,
    out_l: &[f64],
    out_r: &[f64],
    yw_l_tgt: &[f64],
    yw_r_tgt: &[f64],
    scale: f64,
    adj_l: &mut [f64],
    adj_r: &mut [f64],
) {
    let n = base
        .num_frames
        .min(out_l.len())
        .min(out_r.len())
        .min(adj_l.len())
        .min(adj_r.len());
    let mut ye_l = vec![0.0_f64; n];
    let mut ye_r = vec![0.0_f64; n];
    base.erb_filter
        .apply_pair(&out_l[..n], &out_r[..n], &mut ye_l, &mut ye_r);
    let mut rt_l = vec![0.0_f64; n];
    let mut rt_r = vec![0.0_f64; n];
    for i in base.warmup_frames..n {
        let sw = base.sqrt_zone[i];
        rt_l[i] = scale * sw * (sw * ye_l[i] - yw_l_tgt[i]);
        rt_r[i] = scale * sw * (sw * ye_r[i] - yw_r_tgt[i]);
    }
    base.erb_filter
        .apply_pair(&rt_l, &rt_r, &mut adj_l[..n], &mut adj_r[..n]);
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;

    use crate::solver::model::StereoTrainingPairs;

    use super::*;

    #[test]
    fn test_macro_frozen_equivariant_ridge_and_multi_rhs_envelope_fd_below_1e7() {
        let sr = 48_000.0;
        let n = 384_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.45 * (TAU * 230.0 * t).sin() + 0.28 * (TAU * 870.0 * t).cos()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.40 * (TAU * 310.0 * t).cos() - 0.24 * (TAU * 1_190.0 * t).sin()
            })
            .collect();
        let tgt0_l: Vec<f64> = in_l.iter().map(|&x| (2.1 * x).tanh() * 0.7).collect();
        let tgt0_r: Vec<f64> = in_r.iter().map(|&x| (1.9 * x).tanh() * 0.65).collect();
        let tgt1_l: Vec<f64> = in_l
            .iter()
            .map(|&x| (3.2 * x).tanh() * 0.55 + 0.15 * x * x)
            .collect();
        let tgt1_r: Vec<f64> = in_r
            .iter()
            .map(|&x| (2.8 * x).tanh() * 0.50 - 0.12 * x * x)
            .collect();
        let tgt2_l: Vec<f64> = in_l
            .iter()
            .map(|&x| 0.4 * x + 0.35 * (4.0 * x).sin())
            .collect();
        let tgt2_r: Vec<f64> = in_r
            .iter()
            .map(|&x| 0.35 * x - 0.30 * (3.5 * x).sin())
            .collect();

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 1;
        model.header_flags = DNBN_FLAG_STEREO_OUT;
        model.strips[0].w_in_mid = [0.8, 0.6, 0.4, 0.3];
        model.strips[0].w_in_side = [0.25, -0.2, 0.15, 0.1];
        model.strips[0].stages_l[0].log2_fc_hz = [7.5, 8.8, 10.2, 11.6];
        model.strips[0].stages_m[0].cols[0][1] = 0.24;
        model.strips[0].stages_s[0].drive = [1.8, 2.2, 1.5, 2.5];
        model.strips[0].stages_s[0].lin_mix = [0.2; 4];

        let mut vp_ctx = PreweightedVarProContext::build(
            StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt0_l,
                target_r: &tgt0_r,
            },
            sr,
            32,
            1.0e-5,
            0.95,
            0,
        )
        .unwrap();
        // Freeze macro-block scale-equivariant column-energy ridge once before intra-block FD.
        vp_ctx
            .freeze_equivariant_column_ridge_for_model(&model, &in_l, &in_r, &eval_cfg, None)
            .unwrap();
        assert!(vp_ctx.frozen_col_ridge_l.is_some());

        let aux = vec![
            MultiRhsAuxStem {
                target_l: tgt1_l,
                target_r: tgt1_r,
            },
            MultiRhsAuxStem {
                target_l: tgt2_l,
                target_r: tgt2_r,
            },
        ];
        let mr_ctx = MultiRhsVarProContext::build(&vp_ctx, &aux);
        assert_eq!(mr_ctx.num_stems(), 3);
        assert!(mr_ctx.is_multi_rhs());

        let mut m0 = model.clone();
        let proj = mr_ctx
            .project_readout_multi_rhs_cached(&vp_ctx, &mut m0, &in_l, &in_r, &eval_cfg, None)
            .unwrap();
        // Confirm `model` readouts match stem 0 (`ReferencePivot`) bit-for-bit!
        let mut m_ref = model.clone();
        let p_ref = vp_ctx
            .project_readout_exact_cholesky(&mut m_ref, &in_l, &in_r, &eval_cfg)
            .unwrap();
        for f in 0..28 {
            assert!((m0.strips[0].w_ro_lr[0][f] - p_ref.w_l[f]).abs() < 1.0e-12);
            assert!((m0.strips[0].w_ro_lr[1][f] - p_ref.w_r[f]).abs() < 1.0e-12);
        }

        let grads = mr_ctx
            .eval_multi_rhs_bptt_grads_cached(&vp_ctx, &m0, &proj, (&in_l, &in_r), &eval_cfg, None)
            .unwrap();
        let eps = 3.0e-6_f64;
        for (name, ana, mutate) in [
            (
                "L0.log2_fc[0]",
                grads.strips[0].stages_l[0].log2_fc_hz[0],
                (|m: &mut SonaV5ModelF64, d: f64| m.strips[0].stages_l[0].log2_fc_hz[0] += d)
                    as fn(&mut SonaV5ModelF64, f64),
            ),
            (
                "M0.cols[0][1]",
                grads.strips[0].stages_m[0].cols[0][1],
                |m, d| m.strips[0].stages_m[0].cols[0][1] += d,
            ),
            (
                "S0.drive[0]",
                grads.strips[0].stages_s[0].drive[0],
                |m, d| m.strips[0].stages_s[0].drive[0] += d,
            ),
        ] {
            let mut mp = m0.clone();
            let mut mm = m0.clone();
            mutate(&mut mp, eps);
            mutate(&mut mm, -eps);
            let lp = mr_ctx
                .project_readout_multi_rhs_cached(&vp_ctx, &mut mp, &in_l, &in_r, &eval_cfg, None)
                .unwrap()
                .joint_loss;
            let lm = mr_ctx
                .project_readout_multi_rhs_cached(&vp_ctx, &mut mm, &in_l, &in_r, &eval_cfg, None)
                .unwrap()
                .joint_loss;
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (ana - fd).abs() / ana.abs().max(fd.abs()).max(1.0e-6);
            assert!(
                rel < 1.0e-7,
                "Multi-RHS + frozen equivariant ridge FD mismatch on {name}: ana={ana:.10e} fd={fd:.10e} rel={rel:.3e}"
            );
        }
    }
}
