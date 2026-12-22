//! Pre-weighted `< 0.5 ms` tier-block `VarPro` Cholesky projector and exact Envelope-Theorem
//! reduced-manifold quadratic objective + self-adjoint ERB output gradient (`ADR-0030`,
//! `ref[train.pipeline.backbone-trajectory-opt]`, `ref[train.pipeline.nested-varpro-schur]`).

mod ridge;

use core::f64::consts::FRAC_1_SQRT_2;

use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT};

use crate::error::TrainError;
use crate::solver::eval::{
    LowerTierStripCache, SonaV5EvalConfig, eval_v5_model_forward_cached,
    extract_v5_basis_matrix_1x_cached,
};
use crate::solver::model::{SonaV5ModelF64, StereoTrainingPairs};
use crate::solver::pooled::op_t_quad::is_op_t_quad_active;

use super::super::basis::{
    SONA_V5_G_DI_COL, SonaV5BasisMatrix, extract_v5_basis_matrix_1x, filter_basis_by_t_reflections,
    pack_model_readout_weights, unpack_readout_weights_into_model,
};
use super::super::weights::{DryGuideZoneWeights, Erb36WhiteningFilter};

use ridge::compute_equivariant_col_ridges;
pub(super) use ridge::{
    form_gram_and_rhs_1ch, solve_exact_diag_ridge_1ch, solve_exact_fixed_ridge_1ch,
    weight_basis_columns, weight_basis_columns_from_col,
};

/// Precomputed `DryGuide` Zone-0..3 + zero-phase `36`-ERB whitening operator and target vectors
/// cached across outer reduced-manifold iterations for `< 0.5 ms` inner `VarPro` Cholesky solves.
#[derive(Clone, Debug)]
pub struct PreweightedVarProContext {
    /// Active frame length `N`.
    pub num_frames: usize,
    /// Warmup prefix excluded from Gram/loss contractions.
    pub warmup_frames: usize,
    /// First unlocked basis column (`0` on `Lite`, `tier_basis_dim(prev)` on `Full..Ultra`).
    pub unlock_from_col: usize,
    /// Fixed $\boldsymbol{\theta}$-independent `f64` diagonal Cholesky ridge $\lambda_{\text{fixed}}$
    /// preserving the exact Envelope-Theorem identity $\partial_{\boldsymbol{\alpha}} \mathcal{L}_{\mathrm{VP}} \equiv \mathbf{0}$.
    pub fixed_ridge: f64,
    /// Relative ridge ratio used to compute macro-block-frozen scale-equivariant column ridges
    /// `s_c = ridge_rel * (||psi_{W,c}(theta_block)||_2^2 + eps_0)`.
    pub ridge_rel: f64,
    /// Optional per-column frozen scale-equivariant ridge weights for Left unlocked columns
    /// (`len == free_dim`), refreshed strictly at `L-BFGS` macro-block boundaries (`0` intra-block
    /// `theta` dependence -> exact `< 1e-7` Envelope-Theorem FD).
    pub frozen_col_ridge_l: Option<Vec<f64>>,
    /// Optional per-column frozen scale-equivariant ridge weights for Right unlocked columns.
    pub frozen_col_ridge_r: Option<Vec<f64>>,
    /// Precomputed `DryGuide` Zone-0..3 per-frame weights.
    pub zone_weights: DryGuideZoneWeights,
    /// Per-frame `sqrt(w_zone[t])` (`0.0` on `0..warmup_frames`).
    pub sqrt_zone: Vec<f64>,
    /// Precomputed zero-phase self-adjoint `36`-ERB whitening filter.
    pub erb_filter: Erb36WhiteningFilter,
    /// Pre-weighted Left target $\mathbf{D}_{\sqrt{w}} \mathbf{F}_{\mathrm{ERB}} \mathbf{y}_L$.
    pub yw_l: Vec<f64>,
    /// Pre-weighted Right target $\mathbf{D}_{\sqrt{w}} \mathbf{F}_{\mathrm{ERB}} \mathbf{y}_R$.
    pub yw_r: Vec<f64>,
    /// Lock direct-dry `G_di` (`col = 28`) strictly to `0.0` during Cholesky projection.
    pub lock_g_di_zero: bool,
}

/// Output of an exact Envelope-Theorem reduced-manifold `VarPro` projection at $\boldsymbol{\theta}$.
#[derive(Clone, Debug)]
pub struct ProjectedVarProEval {
    /// Exact reduced-manifold Zone+ERB quadratic + ridge objective $\tilde{\mathcal{L}}_{\mathrm{VP}}(\boldsymbol{\theta})$.
    pub vp_loss: f64,
    /// Rendered `1x` Left prediction at $\boldsymbol{\alpha}^*(\boldsymbol{\theta})$.
    pub out_l: Vec<f64>,
    /// Rendered `1x` Right prediction at $\boldsymbol{\alpha}^*(\boldsymbol{\theta})$.
    pub out_r: Vec<f64>,
    /// Solved `[30, 58, 114, 226]` Left readout vector.
    pub w_l: Vec<f64>,
    /// Solved `[30, 58, 114, 226]` Right readout vector.
    pub w_r: Vec<f64>,
}

impl PreweightedVarProContext {
    /// Builds and caches the Zone+ERB pre-weighting operator and fixed ridge once for `audio`.
    pub fn build(
        audio: StereoTrainingPairs<'_>,
        sample_rate_hz: f64,
        warmup_frames: usize,
        ridge_rel: f64,
        mean_gamma_phase_sq: f64,
        unlock_from_col: usize,
    ) -> Result<Self, TrainError> {
        let n = audio.aligned_len();
        let w_start = warmup_frames.min(n);
        let zone_weights = DryGuideZoneWeights::build(
            &audio.in_l[..n],
            &audio.in_r[..n],
            &audio.target_l[..n],
            &audio.target_r[..n],
            w_start,
            sample_rate_hz,
        );
        let erb_filter = Erb36WhiteningFilter::build(
            &audio.target_l[..n],
            &audio.target_r[..n],
            None,
            mean_gamma_phase_sq,
            sample_rate_hz,
        )?;
        let mut yw_l = vec![0.0_f64; n];
        let mut yw_r = vec![0.0_f64; n];
        erb_filter.apply_pair(
            &audio.target_l[..n],
            &audio.target_r[..n],
            &mut yw_l,
            &mut yw_r,
        );
        let mut sqrt_zone = vec![0.0_f64; n];
        let mut yw_energy = 0.0_f64;
        for i in w_start..n {
            let sw = zone_weights.frame_weights[i].max(0.0).sqrt();
            sqrt_zone[i] = sw;
            yw_l[i] *= sw;
            yw_r[i] *= sw;
            yw_energy += yw_l[i] * yw_l[i] + yw_r[i] * yw_r[i];
        }
        yw_l[..w_start].fill(0.0);
        yw_r[..w_start].fill(0.0);
        let active_n = (n - w_start).max(1) as f64;
        let mean_p = (yw_energy / (2.0 * active_n)).max(1.0e-4);
        let ridge_rel_clamped = ridge_rel.max(1.0e-9);
        let fixed_ridge = (active_n * mean_p * ridge_rel_clamped).max(1.0e-10);

        Ok(Self {
            num_frames: n,
            warmup_frames: w_start,
            unlock_from_col,
            fixed_ridge,
            ridge_rel: ridge_rel_clamped,
            frozen_col_ridge_l: None,
            frozen_col_ridge_r: None,
            zone_weights,
            sqrt_zone,
            erb_filter,
            yw_l,
            yw_r,
            lock_g_di_zero: false,
        })
    }

    /// Freezes scale-equivariant column-energy ridge weights
    /// `s_c = ridge_rel * (||psi_{W,c}(theta_block)||_2^2 + eps_0)` across unlocked columns at an
    /// `L-BFGS` macro-block boundary so `s_c` has zero intra-block `theta`-dependence (`< 1e-7`
    /// Envelope-Theorem FD preserved while making `T_refl` scaling gauge-equivariant).
    pub fn freeze_equivariant_column_ridge(&mut self, psi_w: &SonaV5BasisMatrix) {
        if let Some((sl, sr)) = compute_equivariant_col_ridges(
            psi_w,
            self.num_frames,
            self.warmup_frames,
            self.unlock_from_col,
            self.fixed_ridge,
            self.ridge_rel,
        ) {
            self.frozen_col_ridge_l = Some(sl);
            self.frozen_col_ridge_r = Some(sr);
        } else {
            self.frozen_col_ridge_l = None;
            self.frozen_col_ridge_r = None;
        }
    }

    /// Extracts `psi_w` at `model` and freezes macro-block scale-equivariant column-energy ridges.
    pub fn freeze_equivariant_column_ridge_for_model(
        &mut self,
        model: &SonaV5ModelF64,
        dry_l: &[f64],
        dry_r: &[f64],
        eval_cfg: &SonaV5EvalConfig,
        lower_cache: Option<&LowerTierStripCache>,
    ) -> Result<(), TrainError> {
        let n = self.num_frames.min(dry_l.len()).min(dry_r.len());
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
        let psi_w = weight_basis_columns_from_col(
            &psi,
            self.unlock_from_col,
            &self.sqrt_zone,
            &self.erb_filter,
            self.warmup_frames,
        );
        self.freeze_equivariant_column_ridge(&psi_w);
        Ok(())
    }

    /// Clears frozen per-column ridges, reverting to scalar `fixed_ridge`.
    pub fn clear_frozen_column_ridge(&mut self) {
        self.frozen_col_ridge_l = None;
        self.frozen_col_ridge_r = None;
    }

    #[inline]
    pub(super) fn active_col_ridges(&self, free_dim: usize) -> Option<(&[f64], &[f64])> {
        match (&self.frozen_col_ridge_l, &self.frozen_col_ridge_r) {
            (Some(sl), Some(sr)) if sl.len() == free_dim && sr.len() == free_dim => Some((sl, sr)),
            _ => None,
        }
    }

    /// Configures whether direct-dry `G_di` (`col = 28`) is locked strictly to `0.0`.
    #[inline]
    #[must_use]
    pub const fn with_lock_g_di_zero(mut self, lock: bool) -> Self {
        self.lock_g_di_zero = lock;
        self
    }

    /// Projects unlocked `[W_ro,t, G_di]` analytically onto the exact `uplo='U'` Cholesky normal
    /// equations (`0` clamping sweeps) across `2->2`, `1->1`, and `2->1` channel topologies, and
    /// evaluates $\tilde{\mathcal{L}}_{\mathrm{VP}}(\boldsymbol{\theta})$.
    pub fn project_readout_exact_cholesky(
        &self,
        model: &mut SonaV5ModelF64,
        dry_l: &[f64],
        dry_r: &[f64],
        eval_cfg: &SonaV5EvalConfig,
    ) -> Result<ProjectedVarProEval, TrainError> {
        self.project_readout_exact_cholesky_cached(model, dry_l, dry_r, eval_cfg, None)
    }

    /// Projects unlocked `[W_ro,t, G_di]` analytically onto the exact `uplo='U'` Cholesky normal
    /// equations using an optional [`LowerTierStripCache`] (`0-ULP` bit-identical to
    /// [`Self::project_readout_exact_cholesky`]).
    pub fn project_readout_exact_cholesky_cached(
        &self,
        model: &mut SonaV5ModelF64,
        dry_l: &[f64],
        dry_r: &[f64],
        eval_cfg: &SonaV5EvalConfig,
        lower_cache: Option<&LowerTierStripCache>,
    ) -> Result<ProjectedVarProEval, TrainError> {
        let n = self.num_frames.min(dry_l.len()).min(dry_r.len());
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
        let start_col = self.unlock_from_col.min(psi.dim);
        let mut psi_w = weight_basis_columns_from_col(
            &psi,
            start_col,
            &self.sqrt_zone,
            &self.erb_filter,
            self.warmup_frames,
        );
        let dim = psi_w.dim;
        if self.lock_g_di_zero && start_col <= SONA_V5_G_DI_COL && SONA_V5_G_DI_COL < dim {
            let g0 = SONA_V5_G_DI_COL * n;
            psi_w.cols_l[g0..g0 + n].fill(0.0);
            psi_w.cols_r[g0..g0 + n].fill(0.0);
        }
        let (cur_wl, cur_wr) = pack_model_readout_weights(model, eval_cfg.tier);
        let stereo_out = (model.header_flags & DNBN_FLAG_STEREO_OUT) != 0;

        let nl_post = has_active_post_tank_or_q(model, eval_cfg);
        let (base_yw_l, base_yw_r) = self.compute_residual_targets(
            model,
            (&dry_l[..n], &dry_r[..n]),
            eval_cfg,
            &psi,
            (&cur_wl, &cur_wr),
            lower_cache,
        )?;

        let single_input = (model.header_flags & DNBN_FLAG_SINGLE_INPUT) != 0;
        let (w_free_l, w_free_r) = self.solve_free_readout_channels(
            &psi_w,
            &base_yw_l,
            &base_yw_r,
            stereo_out,
            single_input,
        )?;

        let mut w_l = cur_wl;
        let mut w_r = cur_wr;
        w_l[start_col..dim].copy_from_slice(&w_free_l);
        w_r[start_col..dim].copy_from_slice(&w_free_r);
        if self.lock_g_di_zero && SONA_V5_G_DI_COL < dim {
            w_l[SONA_V5_G_DI_COL] = 0.0;
            w_r[SONA_V5_G_DI_COL] = 0.0;
        }
        apply_unclamped_readout_weights(model, eval_cfg.tier, &w_l, &w_r, start_col);

        let (out_l, out_r) = if nl_post || slot31_non_unit(eval_cfg) {
            let fwd = eval_v5_model_forward_cached(
                model,
                &dry_l[..n],
                &dry_r[..n],
                eval_cfg,
                lower_cache,
            )?;
            (fwd.out_l, fwd.out_r)
        } else {
            let (mut ol, mut or) = psi.contract_weights(&w_l, &w_r);
            if !stereo_out {
                for i in 0..n {
                    let m = 0.5 * (ol[i] + or[i]);
                    ol[i] = m;
                    or[i] = m;
                }
            }
            (ol, or)
        };

        let vp_loss = self.eval_vp_loss_from_outputs(&out_l, &out_r, &w_free_l, &w_free_r);
        Ok(ProjectedVarProEval {
            vp_loss,
            out_l,
            out_r,
            w_l,
            w_r,
        })
    }

    pub(super) fn compute_residual_targets(
        &self,
        model: &SonaV5ModelF64,
        dry_lr: (&[f64], &[f64]),
        eval_cfg: &SonaV5EvalConfig,
        psi: &SonaV5BasisMatrix,
        cur_w_lr: (&[f64], &[f64]),
        lower_cache: Option<&LowerTierStripCache>,
    ) -> Result<(Vec<f64>, Vec<f64>), TrainError> {
        let (dry_l, dry_r) = dry_lr;
        let (cur_wl, cur_wr) = cur_w_lr;
        let nl_post = has_active_post_tank_or_q(model, eval_cfg);
        let stereo_out = (model.header_flags & DNBN_FLAG_STEREO_OUT) != 0;
        let n = dry_l.len();
        let dim = psi.dim;
        let start_col = self.unlock_from_col.min(dim);
        let mut base_yw_l = self.yw_l[..n].to_vec();
        let mut base_yw_r = self.yw_r[..n].to_vec();
        if nl_post {
            let mut zero_m = model.clone();
            unpack_readout_weights_into_model(
                &mut zero_m,
                eval_cfg.tier,
                &vec![0.0; dim],
                &vec![0.0; dim],
                start_col,
            );
            let fwd_base =
                eval_v5_model_forward_cached(&zero_m, dry_l, dry_r, eval_cfg, lower_cache)?;
            let mut bw_l = vec![0.0_f64; n];
            let mut bw_r = vec![0.0_f64; n];
            self.erb_filter
                .apply_pair(&fwd_base.out_l, &fwd_base.out_r, &mut bw_l, &mut bw_r);
            for i in self.warmup_frames..n {
                base_yw_l[i] -= self.sqrt_zone[i] * bw_l[i];
                base_yw_r[i] -= self.sqrt_zone[i] * bw_r[i];
            }
        } else if start_col > 0 {
            // Contract locked prefix `0..start_col` once in time domain and apply a single
            // zero-phase ERB whitening pair (algebraically identical to whitening each locked
            // column individually, avoiding `start_col` redundant FFT pairs on `Full..Ultra`).
            let mut lock_raw_l = vec![0.0_f64; n];
            let mut lock_raw_r = vec![0.0_f64; n];
            for c in 0..start_col {
                let gl = cur_wl[c];
                let gr = cur_wr[c];
                if gl != 0.0 {
                    let cl = psi.col_l(c);
                    for i in 0..n {
                        lock_raw_l[i] += gl * cl[i];
                    }
                }
                if gr != 0.0 {
                    let cr = psi.col_r(c);
                    for i in 0..n {
                        lock_raw_r[i] += gr * cr[i];
                    }
                }
            }
            let (lock_l, lock_r) = if self.erb_filter.is_active {
                let mut wl = vec![0.0_f64; n];
                let mut wr = vec![0.0_f64; n];
                self.erb_filter
                    .apply_pair(&lock_raw_l, &lock_raw_r, &mut wl, &mut wr);
                (wl, wr)
            } else {
                (lock_raw_l, lock_raw_r)
            };
            for i in self.warmup_frames..n {
                let sw = self.sqrt_zone[i];
                if stereo_out {
                    base_yw_l[i] -= sw * lock_l[i];
                    base_yw_r[i] -= sw * lock_r[i];
                } else {
                    let m = 0.5 * sw * (lock_l[i] + lock_r[i]);
                    base_yw_l[i] -= m;
                    base_yw_r[i] -= m;
                }
            }
        }
        Ok((base_yw_l, base_yw_r))
    }

    pub(super) fn solve_free_readout_channels(
        &self,
        psi_w: &SonaV5BasisMatrix,
        base_yw_l: &[f64],
        base_yw_r: &[f64],
        stereo_out: bool,
        single_input: bool,
    ) -> Result<(Vec<f64>, Vec<f64>), TrainError> {
        let n = psi_w.num_frames;
        let dim = psi_w.dim;
        let start_col = self.unlock_from_col.min(dim);
        let free_dim = dim - start_col;
        if free_dim == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let col_ridges = self.active_col_ridges(free_dim);
        if stereo_out {
            let wl = solve_exact_diag_ridge_1ch(
                &psi_w.cols_l,
                n,
                start_col,
                free_dim,
                base_yw_l,
                self.warmup_frames,
                self.fixed_ridge,
                col_ridges.map(|(sl, _)| sl),
            )?;
            let wr = solve_exact_diag_ridge_1ch(
                &psi_w.cols_r,
                n,
                start_col,
                free_dim,
                base_yw_r,
                self.warmup_frames,
                self.fixed_ridge,
                col_ridges.map(|(_, sr)| sr),
            )?;
            return Ok((wl, wr));
        }
        if psi_w.mono_4lane || single_input || psi_w.cols_l == psi_w.cols_r {
            let avg_yw: Vec<f64> = base_yw_l
                .iter()
                .zip(base_yw_r)
                .map(|(&a, &b)| 0.5 * (a + b))
                .collect();
            let avg_ridge: Option<Vec<f64>> = col_ridges
                .map(|(sl, sr)| sl.iter().zip(sr).map(|(&a, &b)| 0.5 * (a + b)).collect());
            let wl = solve_exact_diag_ridge_1ch(
                &psi_w.cols_l,
                n,
                start_col,
                free_dim,
                &avg_yw,
                self.warmup_frames,
                self.fixed_ridge,
                avg_ridge.as_deref(),
            )?;
            let wr = wl.clone();
            return Ok((wl, wr));
        }
        // `2 -> 1` stereo-input / mono-output: joint `(2 * free_dim)` system matching
        // `out_m = 0.5 * (Psi_L w_L + Psi_R w_R)` with exact Envelope-Theorem stationarity.
        let mut joint_cols = vec![0.0_f64; 2 * free_dim * n];
        for c in 0..free_dim {
            let sl = &psi_w.cols_l[(start_col + c) * n..(start_col + c + 1) * n];
            let sr = &psi_w.cols_r[(start_col + c) * n..(start_col + c + 1) * n];
            for i in self.warmup_frames..n {
                joint_cols[c * n + i] = FRAC_1_SQRT_2 * sl[i];
                joint_cols[(free_dim + c) * n + i] = FRAC_1_SQRT_2 * sr[i];
            }
        }
        let joint_target: Vec<f64> = base_yw_l
            .iter()
            .zip(base_yw_r)
            .map(|(&a, &b)| FRAC_1_SQRT_2 * (a + b))
            .collect();
        let joint_ridge: Option<Vec<f64>> = col_ridges.map(|(sl, sr)| {
            let mut v = Vec::with_capacity(2 * free_dim);
            v.extend_from_slice(sl);
            v.extend_from_slice(sr);
            v
        });
        let w_joint = solve_exact_diag_ridge_1ch(
            &joint_cols,
            n,
            0,
            2 * free_dim,
            &joint_target,
            self.warmup_frames,
            self.fixed_ridge,
            joint_ridge.as_deref(),
        )?;
        Ok((w_joint[..free_dim].to_vec(), w_joint[free_dim..].to_vec()))
    }

    /// Computes $\tilde{\mathcal{L}}_{\mathrm{VP}}$ from rendered `(out_l, out_r)` and free weights.
    #[must_use]
    pub fn eval_vp_loss_from_outputs(
        &self,
        out_l: &[f64],
        out_r: &[f64],
        w_free_l: &[f64],
        w_free_r: &[f64],
    ) -> f64 {
        let n = self.num_frames.min(out_l.len()).min(out_r.len());
        let mut ye_l = vec![0.0_f64; n];
        let mut ye_r = vec![0.0_f64; n];
        self.erb_filter
            .apply_pair(&out_l[..n], &out_r[..n], &mut ye_l, &mut ye_r);
        let mut quad = 0.0_f64;
        for i in self.warmup_frames..n {
            let sw = self.sqrt_zone[i];
            let rl = sw * ye_l[i] - self.yw_l[i];
            let rr = sw * ye_r[i] - self.yw_r[i];
            quad += rl * rl + rr * rr;
        }
        let reg_term = if let Some((sl, sr)) = self.active_col_ridges(w_free_l.len()) {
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
            0.5 * self.fixed_ridge * reg
        };
        0.5 * quad + reg_term
    }

    /// Computes the exact self-adjoint output sensitivities
    /// $(\mathbf{g}_{\hat{y},L}, \mathbf{g}_{\hat{y},R}) = \mathbf{F}_{\mathrm{ERB}}^\top \mathbf{D}_w (\mathbf{F}_{\mathrm{ERB}} \hat{\mathbf{y}} - \mathbf{F}_{\mathrm{ERB}} \mathbf{y})$
    /// so `eval_v5_model_chunked_bptt` yields the exact Envelope-Theorem gradient $\nabla_{\boldsymbol{\theta}} \tilde{\mathcal{L}}_{\mathrm{VP}}(\boldsymbol{\theta})$.
    pub fn compute_vp_output_adjoints(
        &self,
        out_l: &[f64],
        out_r: &[f64],
        adj_l: &mut [f64],
        adj_r: &mut [f64],
    ) {
        let n = self
            .num_frames
            .min(out_l.len())
            .min(out_r.len())
            .min(adj_l.len())
            .min(adj_r.len());
        let mut ye_l = vec![0.0_f64; n];
        let mut ye_r = vec![0.0_f64; n];
        self.erb_filter
            .apply_pair(&out_l[..n], &out_r[..n], &mut ye_l, &mut ye_r);
        let mut rt_l = vec![0.0_f64; n];
        let mut rt_r = vec![0.0_f64; n];
        for i in self.warmup_frames..n {
            let sw = self.sqrt_zone[i];
            rt_l[i] = sw * (sw * ye_l[i] - self.yw_l[i]);
            rt_r[i] = sw * (sw * ye_r[i] - self.yw_r[i]);
        }
        self.erb_filter
            .apply_pair(&rt_l, &rt_r, &mut adj_l[..n], &mut adj_r[..n]);
    }
}

#[inline]
pub(super) fn slot31_non_unit(c: &SonaV5EvalConfig) -> bool {
    (c.slot31_lr[0] - 1.0).abs() > 1.0e-12 || (c.slot31_lr[1] - 1.0).abs() > 1.0e-12
}

#[inline]
pub(super) fn has_active_post_tank_or_q(model: &SonaV5ModelF64, cfg: &SonaV5EvalConfig) -> bool {
    if model.pooled_q.post_mix > 0.0 || model.pooled_p.crossbar_op_gains[1].abs() > 1.0e-12 {
        return true;
    }
    if cfg.wet_scale != 0.0 {
        let n_q = SonaV5ModelF64::tier_transport_quad_count(cfg.tier);
        if (0..n_q).any(|q| is_op_t_quad_active(&model.transport_quads[q])) {
            return true;
        }
    }
    false
}

pub(super) fn apply_unclamped_readout_weights(
    model: &mut SonaV5ModelF64,
    tier: dnam_vm::Tier,
    w_l: &[f64],
    w_r: &[f64],
    unlock_from_col: usize,
) {
    let active_strips = SonaV5ModelF64::tier_strip_count(tier);
    for s in 0..active_strips {
        let base = super::super::basis::strip_basis_col_offset(s);
        for f in 0..dnam_kernels::SONA_V5_FEATURES_PER_STRIP {
            let col = base + f;
            if col >= unlock_from_col && col < w_l.len() && col < w_r.len() {
                model.strips[s].w_ro_lr[0][f] = w_l[col];
                model.strips[s].w_ro_lr[1][f] = w_r[col];
            }
        }
    }
    if SONA_V5_G_DI_COL >= unlock_from_col && SONA_V5_G_DI_COL < w_l.len() {
        model.g_di_lr[0] = w_l[SONA_V5_G_DI_COL];
        model.g_di_lr[1] = w_r[SONA_V5_G_DI_COL];
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;
    use dnam_vm::bin::DNBN_FLAG_SINGLE_INPUT;

    use crate::solver::eval::eval_v5_model_chunked_bptt;

    use super::*;

    #[test]
    fn test_envelope_theorem_varpro_reduced_grad_matches_reprojected_fd() {
        let sr = 48_000.0;
        let n = 512;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.5 * (TAU * 220.0 * t).sin() + 0.3 * (TAU * 910.0 * t).cos()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.45 * (TAU * 310.0 * t).cos() - 0.25 * (TAU * 1_240.0 * t).sin()
            })
            .collect();
        let target_l: Vec<f64> = in_l.iter().map(|&x| (2.3 * x).tanh() * 0.7).collect();
        let target_r: Vec<f64> = in_r.iter().map(|&x| (1.9 * x).tanh() * 0.65).collect();

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 2,
            ..SonaV5EvalConfig::default()
        };
        let ctx = PreweightedVarProContext::build(
            StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &target_l,
                target_r: &target_r,
            },
            sr,
            32,
            1.0e-5,
            0.95,
            0,
        )
        .unwrap();

        for flags in [DNBN_FLAG_STEREO_OUT, 0_u16] {
            let mut model = SonaV5ModelF64::new(sr);
            model.header_flags = flags;
            model.strips[0].w_in_mid = [0.8, 0.6, 0.4, 0.3];
            model.strips[0].w_in_side = [0.25, -0.2, 0.15, 0.1];
            model.strips[0].stages_l[0].log2_fc_hz = [7.5, 8.8, 10.2, 11.6];
            model.strips[0].stages_m[0].cols[0][1] = 0.22;
            model.strips[0].stages_m[0].ms_couple = 0.18;
            model.strips[0].stages_d[0].tau_rel_inv_hz = [40.0, 80.0, 160.0, 320.0];
            model.strips[0].stages_d[0].beta_rect = [0.8; 4];
            model.strips[0].stages_d[0].vca_c_knee = [0.0625; 4];
            model.strips[0].stages_d[0].vca_l_scale = [-4.0; 4];
            model.strips[0].stages_d[0].vca_slope = [0.45, -0.30, 0.25, -0.20];
            model.strips[0].stages_l[1].env_w_g = [0.35, -0.25, 0.20, -0.15];
            model.strips[0].stages_s[0].drive = [1.8, 2.4, 1.3, 3.1];
            model.strips[0].stages_s[0].lin_mix = [0.15; 4];

            let proj = ctx
                .project_readout_exact_cholesky(&mut model, &in_l, &in_r, &eval_cfg)
                .unwrap();
            let mut adj_l = vec![0.0_f64; n];
            let mut adj_r = vec![0.0_f64; n];
            ctx.compute_vp_output_adjoints(&proj.out_l, &proj.out_r, &mut adj_l, &mut adj_r);
            let bptt = eval_v5_model_chunked_bptt(&model, &in_l, &in_r, &adj_l, &adj_r, &eval_cfg)
                .unwrap();

            for ch in 0..2 {
                for f in 0..dnam_kernels::SONA_V5_FEATURES_PER_STRIP {
                    let resid = bptt.grads.strips[0].w_ro_lr[ch][f]
                        + ctx.fixed_ridge * model.strips[0].w_ro_lr[ch][f];
                    assert!(
                        resid.abs() < 1.0e-10,
                        "flags={flags} W_ro stationarity resid={resid:.3e}"
                    );
                }
            }

            let eps = 5.0e-7;
            for (name, ana, mutate) in [
                (
                    "L0.log2_fc[0]",
                    bptt.grads.strips[0].stages_l[0].log2_fc_hz[0],
                    (|m: &mut SonaV5ModelF64, d: f64| m.strips[0].stages_l[0].log2_fc_hz[0] += d)
                        as fn(&mut SonaV5ModelF64, f64),
                ),
                (
                    "M0.cols[0][1]",
                    bptt.grads.strips[0].stages_m[0].cols[0][1],
                    |m, d| m.strips[0].stages_m[0].cols[0][1] += d,
                ),
                (
                    "D0.vca_slope[0]",
                    bptt.grads.strips[0].stages_d[0].vca_slope[0],
                    |m, d| m.strips[0].stages_d[0].vca_slope[0] += d,
                ),
                (
                    "L1.env_w_g[0]",
                    bptt.grads.strips[0].stages_l[1].env_w_g[0],
                    |m, d| m.strips[0].stages_l[1].env_w_g[0] += d,
                ),
                (
                    "S0.drive[0]",
                    bptt.grads.strips[0].stages_s[0].drive[0],
                    |m, d| m.strips[0].stages_s[0].drive[0] += d,
                ),
            ] {
                let mut mp = model.clone();
                let mut mm = model.clone();
                mutate(&mut mp, eps);
                mutate(&mut mm, -eps);
                let lp = ctx
                    .project_readout_exact_cholesky(&mut mp, &in_l, &in_r, &eval_cfg)
                    .unwrap()
                    .vp_loss;
                let lm = ctx
                    .project_readout_exact_cholesky(&mut mm, &in_l, &in_r, &eval_cfg)
                    .unwrap()
                    .vp_loss;
                let fd = (lp - lm) / (2.0 * eps);
                let rel = (ana - fd).abs() / ana.abs().max(fd.abs()).max(1.0e-6);
                assert!(
                    rel < 2.0e-7,
                    "flags={flags} Envelope-Theorem FD mismatch on {name}: ana={ana:.10e} fd={fd:.10e} rel={rel:.3e}"
                );
            }
        }

        // Also exercise 1->1 mono_4lane fast path + incremental locked-prefix branch.
        let mono_ctx = PreweightedVarProContext::build(
            StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_l,
                target_l: &target_l,
                target_r: &target_l,
            },
            sr,
            32,
            1.0e-5,
            0.95,
            0,
        )
        .unwrap();
        let mut mono_m = SonaV5ModelF64::new(sr);
        mono_m.header_flags = DNBN_FLAG_SINGLE_INPUT;
        mono_m.strips[0].w_in_mid = [1.0, 0.7, 0.5, 0.3];
        let mono_proj = mono_ctx
            .project_readout_exact_cholesky(&mut mono_m, &in_l, &in_l, &eval_cfg)
            .unwrap();
        assert_eq!(mono_proj.w_l, mono_proj.w_r);

        // Verify `lock_g_di_zero` forces `g_di_lr == [0.0, 0.0]` while preserving Envelope-Theorem FD.
        let locked_ctx = mono_ctx.with_lock_g_di_zero(true);
        let mut locked_m = SonaV5ModelF64::new(sr);
        locked_m.header_flags = DNBN_FLAG_SINGLE_INPUT;
        locked_m.strips[0].w_in_mid = [1.0, 0.7, 0.5, 0.3];
        locked_m.strips[0].stages_l[0].log2_fc_hz = [7.5, 8.8, 10.2, 11.6];
        locked_m.strips[0].stages_s[0].drive = [1.8, 2.2, 1.4, 2.6];
        locked_m.strips[0].stages_s[0].lin_mix = [0.2; 4];
        let locked_proj = locked_ctx
            .project_readout_exact_cholesky(&mut locked_m, &in_l, &in_l, &eval_cfg)
            .unwrap();
        assert_eq!(locked_m.g_di_lr, [0.0, 0.0]);
        let mut adj_l = vec![0.0_f64; n];
        let mut adj_r = vec![0.0_f64; n];
        locked_ctx.compute_vp_output_adjoints(
            &locked_proj.out_l,
            &locked_proj.out_r,
            &mut adj_l,
            &mut adj_r,
        );
        let bptt_lk =
            eval_v5_model_chunked_bptt(&locked_m, &in_l, &in_l, &adj_l, &adj_r, &eval_cfg).unwrap();
        let max_out_diff = locked_proj
            .out_l
            .iter()
            .zip(&bptt_lk.out_l)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_out_diff < 1.0e-11,
            "locked G_di forward parity mismatch: max_out_diff={max_out_diff:.3e}"
        );
        for f in 0..dnam_kernels::SONA_V5_FEATURES_PER_STRIP {
            let resid = bptt_lk.grads.strips[0].w_ro_lr[0][f]
                + 2.0 * locked_ctx.fixed_ridge * locked_m.strips[0].w_ro_lr[0][f];
            assert!(
                resid.abs() < 1.0e-9,
                "locked G_di mono W_ro[{f}] stationarity resid={resid:.3e} w={:.3e} g={:.3e}",
                locked_m.strips[0].w_ro_lr[0][f],
                bptt_lk.grads.strips[0].w_ro_lr[0][f],
            );
        }
        let eps = 5.0e-7;
        let mut mp = locked_m.clone();
        let mut mm = locked_m.clone();
        mp.strips[0].stages_l[0].log2_fc_hz[0] += eps;
        mm.strips[0].stages_l[0].log2_fc_hz[0] -= eps;
        let lp = locked_ctx
            .project_readout_exact_cholesky(&mut mp, &in_l, &in_l, &eval_cfg)
            .unwrap()
            .vp_loss;
        let lm = locked_ctx
            .project_readout_exact_cholesky(&mut mm, &in_l, &in_l, &eval_cfg)
            .unwrap()
            .vp_loss;
        let fd = (lp - lm) / (2.0 * eps);
        let ana = bptt_lk.grads.strips[0].stages_l[0].log2_fc_hz[0];
        let rel = (ana - fd).abs() / ana.abs().max(fd.abs()).max(1.0e-6);
        assert!(
            rel < 2.0e-7,
            "locked G_di Envelope-Theorem FD mismatch: ana={ana:.10e} fd={fd:.10e} rel={rel:.3e} vp_loss={:.6e} lp-lm={:.6e} mono={}",
            locked_proj.vp_loss,
            lp - lm,
            bptt_lk.used_mono_4lane,
        );
    }
}
