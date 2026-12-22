//! Observable Rank-$r$ `PiSSA` Subspace + Marquardt-Damped Gauss-Newton Trust-Region
//! Levenberg-Marquardt (`Subspace-LM`) solver primitives (`ADR-0030`, `REQ-4.3`,
//! `ref[train.pipeline.control-projection-fit]`).
//!
//! Restricts per-setting natural-coordinate optimization strictly to an orthonormal observable
//! subspace `U_r in R^{D x r}` (`r = min(D, max(12, 2P + 6)) <= 24`) spanned by Wave-1 1D sweep
//! tangents, nonzero warm-start displacement, 4-group `8-Domain UATT` root-loss Jacobian rows,
//! and top sensitivity coordinates, ensuring zero drift in the orthogonal nullspace
//! `(I - U_r U_r^T)` while supporting optional `(I - U_r U_r^T)` nullspace consensus priors.

mod trust_region;

pub(super) use trust_region::{SubspaceLmState, extract_wave1_curve_tangent};

use crate::perceptual::loss::{UattLossBreakdown, UattLossWeights};

/// Minimum observable subspace rank cap when `D >= 12` (`ref[train.pipeline.control-projection-fit]`).
pub const SUBSPACE_LM_MIN_RANK: usize = 12;

/// Maximum observable subspace rank cap (`r <= 24`, keeping `uplo='U'` Cholesky under `3 us`).
pub const SUBSPACE_LM_MAX_RANK: usize = 24;

/// Number of disjoint physical `8-Domain UATT` root-loss Jacobian groups (`Spectral`, `Nonlinear`,
/// `Dynamic/Temporal`, `Mod/Spatial`).
pub const SUBSPACE_LM_GROUP_COUNT: usize = 4;

const MGS_MIN_NORM: f64 = 1.0e-10;
const SENS_REL_FLOOR: f64 = 1.0e-9;
const SENS_ABS_FLOOR: f64 = 1.0e-12;

const _: () = assert!(SUBSPACE_LM_MIN_RANK == 12 && SUBSPACE_LM_MAX_RANK == 24);
const _: () = assert!(SUBSPACE_LM_GROUP_COUNT == 4);

/// Returns the observable `PiSSA` subspace rank cap `r = min(D, max(12, 2P + 6)) <= 24`.
#[inline]
#[must_use]
pub const fn observable_subspace_rank_cap(n_coords: usize, num_controls: usize) -> usize {
    let scaled = 2 * num_controls + 6;
    let clamped = if scaled < SUBSPACE_LM_MIN_RANK {
        SUBSPACE_LM_MIN_RANK
    } else if scaled > SUBSPACE_LM_MAX_RANK {
        SUBSPACE_LM_MAX_RANK
    } else {
        scaled
    };
    if n_coords < clamped {
        n_coords
    } else {
        clamped
    }
}

/// Optional configuration hooks for observable rank-$r$ `PiSSA` `Subspace-LM` single-setting
/// solves, including Wave-1 1D sweep tangent seeding and `(I - U_r U_r^T)` nullspace prior
/// projection (`ref[train.pipeline.control-projection-fit]`).
#[derive(Clone, Copy, Debug)]
pub struct SubspaceLmSolveOptions<'a> {
    /// Solved Wave-1 Pass-A 1D sweep tangent vectors (`len == n_coords` each) seeded into `U_r`.
    pub sweep_tangents: &'a [Vec<f64>],
    /// Optional nullspace consensus prior projected strictly onto `(I - U_r U_r^T)`.
    pub theta_prior: Option<&'a [f64]>,
    /// Non-negative proximal weight pulling `(I - U_r U_r^T) theta` toward `theta_prior`.
    pub lambda_nullspace: f64,
    /// Optional control count `P` override for `r = min(D, max(12, 2P + 6)) <= 24`.
    pub num_controls_hint: Option<usize>,
    /// Optional explicit override enabling or disabling `>= 32,768`-frame macro-horizon polish.
    pub force_macro_polish: Option<bool>,
    /// Lock `Strip 0` `z_head[0..8]` to zero and skip `z_head_varpro` (used when `Arena 0`
    /// `z_head` is already `0-ULP` locked during upper-tier exclusive `AFARS` slice solves).
    pub lock_z_head_zero: bool,
}

impl Default for SubspaceLmSolveOptions<'_> {
    fn default() -> Self {
        Self {
            sweep_tangents: &[],
            theta_prior: None,
            lambda_nullspace: 0.0,
            num_controls_hint: None,
            force_macro_polish: None,
            lock_z_head_zero: false,
        }
    }
}

/// Partitions active `8-Domain UATT` weights into `4` disjoint physical domain groups whose sum
/// equals `base` identically (excluding `w_mse` and `w_tf_sinkhorn`):
/// `[Spectral, Nonlinear, Dynamic/Temporal, Mod/Spatial]`.
#[must_use]
pub const fn split_uatt_four_domain_groups(
    base: &UattLossWeights,
) -> [UattLossWeights; SUBSPACE_LM_GROUP_COUNT] {
    [
        UattLossWeights {
            w_phase_lock: base.w_phase_lock,
            w_ltas_erb: base.w_ltas_erb,
            w_rba: base.w_rba,
            w_oob: base.w_oob,
            ..UattLossWeights::zero()
        },
        UattLossWeights {
            w_harm_fine: base.w_harm_fine,
            w_skew_5view: base.w_skew_5view,
            ..UattLossWeights::zero()
        },
        UattLossWeights {
            w_dyn_env: base.w_dyn_env,
            w_env_ot: base.w_env_ot,
            ..UattLossWeights::zero()
        },
        UattLossWeights {
            w_mod_am: base.w_mod_am,
            w_bispectrum: base.w_bispectrum,
            w_fm_spin: base.w_fm_spin,
            w_stereo: base.w_stereo,
            ..UattLossWeights::zero()
        },
    ]
}

/// Returns `true` when at least one domain weight inside a [`UattLossWeights`] group is positive.
#[inline]
#[must_use]
pub fn group_weights_active(w: &UattLossWeights) -> bool {
    w.w_phase_lock > 0.0
        || w.w_ltas_erb > 0.0
        || w.w_harm_fine > 0.0
        || w.w_skew_5view > 0.0
        || w.w_dyn_env > 0.0
        || w.w_mod_am > 0.0
        || w.w_bispectrum > 0.0
        || w.w_fm_spin > 0.0
        || w.w_stereo > 0.0
        || w.w_env_ot > 0.0
        || w.w_oob > 0.0
        || w.w_rba > 0.0
}

/// Extracts the `4`-group root-loss residual vector `r_g = sqrt(2 * L_g)` from a
/// [`UattLossBreakdown`] (`sum_g 0.5 * r_g^2 == bd.total` whenever `w_mse == w_tf_sinkhorn == 0`).
#[inline]
#[must_use]
pub fn uatt_four_group_root_residuals(bd: &UattLossBreakdown) -> [f64; SUBSPACE_LM_GROUP_COUNT] {
    let l0 = (bd.phase_lock + bd.ltas_erb + bd.rba + bd.oob).max(0.0);
    let l1 = (bd.harm_fine + bd.skew_5view).max(0.0);
    let l2 = (bd.dyn_env + bd.env_ot).max(0.0);
    let l3 = (bd.mod_am + bd.bispectrum + bd.fm_spin + bd.stereo).max(0.0);
    [
        (2.0 * l0).sqrt(),
        (2.0 * l1).sqrt(),
        (2.0 * l2).sqrt(),
        (2.0 * l3).sqrt(),
    ]
}

#[inline]
pub(super) fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn coord_step_span(bound: (f64, f64)) -> f64 {
    0.25 * (bound.1 - bound.0).abs().clamp(0.25, 2.0)
}

/// Orthonormal observable `PiSSA` subspace basis `U_r in R^{D x r}` (`U_r^T U_r = I_r`).
#[derive(Clone, Debug)]
pub struct ObservableSubspaceBasis {
    dim: usize,
    cols: Vec<Vec<f64>>,
    col_spans: Vec<f64>,
}

impl ObservableSubspaceBasis {
    /// Builds `U_r` via two-pass re-orthogonalized Modified Gram-Schmidt from Wave-1 1D sweep
    /// tangents, nonzero warm-start displacement `theta_pred`, initial 4-group `UATT` root-loss
    /// Jacobian rows, and top sensitivity coordinates up to `r = min(D, max(12, 2P + 6)) <= 24`.
    #[must_use]
    pub fn build(
        n_coords: usize,
        num_controls: usize,
        sweep_tangents: &[Vec<f64>],
        theta_pred: &[f64],
        jacobian_rows: &[Vec<f64>],
        init_grad: &[f64],
        bounds: &[(f64, f64)],
    ) -> Self {
        let r_cap = observable_subspace_rank_cap(n_coords, num_controls);
        let mut basis = Self {
            dim: n_coords,
            cols: Vec::with_capacity(r_cap),
            col_spans: Vec::with_capacity(r_cap),
        };
        if n_coords == 0 || r_cap == 0 {
            return basis;
        }

        for tan in sweep_tangents {
            if basis.cols.len() >= r_cap {
                break;
            }
            if tan.len() == n_coords {
                basis.try_push_dir(tan, bounds);
            }
        }

        if basis.cols.len() < r_cap && theta_pred.len() >= n_coords {
            let pred_slice = &theta_pred[..n_coords];
            let pred_norm = dot_f64(pred_slice, pred_slice).sqrt();
            if pred_norm.is_finite() && pred_norm > 1.0e-8 {
                basis.try_push_dir(pred_slice, bounds);
            }
        }

        for row in jacobian_rows {
            if basis.cols.len() >= r_cap {
                break;
            }
            if row.len() == n_coords {
                basis.try_push_dir(row, bounds);
            }
        }

        if basis.cols.len() < r_cap && init_grad.len() >= n_coords {
            let mut ranked: Vec<(usize, f64)> = (0..n_coords)
                .map(|i| {
                    let g = init_grad[i];
                    let sp = bounds.get(i).copied().map_or(0.5, coord_step_span);
                    let score = if g.is_finite() { g.abs() * sp } else { 0.0 };
                    (i, score)
                })
                .collect();
            let max_sens = ranked.iter().map(|&(_, s)| s).fold(0.0_f64, f64::max);
            if max_sens > SENS_ABS_FLOOR {
                ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let thresh = (SENS_REL_FLOOR * max_sens).max(SENS_ABS_FLOOR);
                let mut unit = vec![0.0_f64; n_coords];
                for (coord_idx, score) in ranked {
                    if basis.cols.len() >= r_cap || score <= thresh {
                        break;
                    }
                    unit[coord_idx] = 1.0;
                    basis.try_push_dir(&unit, bounds);
                    unit[coord_idx] = 0.0;
                }
            }
        }

        basis
    }

    fn try_push_dir(&mut self, dir: &[f64], bounds: &[(f64, f64)]) {
        if dir.len() != self.dim || !dir.iter().all(|v| v.is_finite()) {
            return;
        }
        let mut w = dir.to_vec();
        for _pass in 0..2 {
            for q in &self.cols {
                let proj = dot_f64(&w, q);
                for (wi, &qi) in w.iter_mut().zip(q) {
                    *wi -= proj * qi;
                }
            }
        }
        let norm = dot_f64(&w, &w).sqrt();
        if !norm.is_finite() || norm <= MGS_MIN_NORM {
            return;
        }
        let inv_n = 1.0 / norm;
        for wi in &mut w {
            *wi *= inv_n;
        }
        let mut inv_span_sq = 0.0_f64;
        for (i, &ui) in w.iter().enumerate() {
            let sp = bounds.get(i).copied().map_or(0.5, coord_step_span);
            inv_span_sq += (ui * ui) / (sp * sp);
        }
        let col_span = if inv_span_sq > 1.0e-12 {
            (1.0 / inv_span_sq).sqrt().clamp(0.05, 2.0)
        } else {
            0.5
        };
        self.cols.push(w);
        self.col_spans.push(col_span);
    }

    /// Ambient target dimension `D`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Orthonormal observable basis rank `r <= 24`.
    #[inline]
    #[must_use]
    pub fn rank(&self) -> usize {
        self.cols.len()
    }

    /// Returns the orthonormal basis columns `u_0..u_{r-1}` in `R^D`.
    #[inline]
    #[must_use]
    pub fn columns(&self) -> &[Vec<f64>] {
        &self.cols
    }

    #[inline]
    pub(super) fn col_spans(&self) -> &[f64] {
        &self.col_spans
    }

    /// Projects a full-space vector `v in R^D` into subspace coordinates `U_r^T v in R^r`.
    #[must_use]
    pub fn project_vector(&self, v: &[f64]) -> Vec<f64> {
        self.cols.iter().map(|q| dot_f64(q, v)).collect()
    }

    /// Lifts subspace coordinates `xi in R^r` back to ambient displacement `U_r xi in R^D`.
    #[must_use]
    pub fn reconstruct_delta(&self, xi: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0_f64; self.dim];
        for (q, &c) in self.cols.iter().zip(xi) {
            if c != 0.0 {
                for (o, &qi) in out.iter_mut().zip(q) {
                    *o += c * qi;
                }
            }
        }
        out
    }

    /// Projects `v in R^D` strictly onto the orthogonal nullspace `(I - U_r U_r^T) v`.
    #[must_use]
    pub fn project_nullspace(&self, v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0_f64; self.dim];
        let copy_len = self.dim.min(v.len());
        out[..copy_len].copy_from_slice(&v[..copy_len]);
        for _pass in 0..2 {
            for q in &self.cols {
                let proj = dot_f64(&out, q);
                for (o, &qi) in out.iter_mut().zip(q) {
                    *o -= proj * qi;
                }
            }
        }
        out
    }

    /// Applies the closed-form `(I - U_r U_r^T)` nullspace consensus prior proximal update:
    /// `anchor_eff = clamp(anchor + (lambda / (1 + lambda)) * (I - U_r U_r^T)(prior - anchor))`.
    #[must_use]
    pub fn apply_nullspace_prior(
        &self,
        anchor: &[f64],
        theta_prior: Option<&[f64]>,
        lambda_nullspace: f64,
        bounds: &[(f64, f64)],
    ) -> Vec<f64> {
        let Some(prior) = theta_prior else {
            return anchor.to_vec();
        };
        if !lambda_nullspace.is_finite() || lambda_nullspace <= 0.0 || self.dim == 0 {
            return anchor.to_vec();
        }
        let mut diff = vec![0.0_f64; self.dim];
        for i in 0..self.dim {
            let p = prior.get(i).copied().unwrap_or(anchor[i]);
            diff[i] = if p.is_finite() { p - anchor[i] } else { 0.0 };
        }
        let null_diff = self.project_nullspace(&diff);
        let weight = lambda_nullspace / (1.0 + lambda_nullspace);
        let mut out = anchor.to_vec();
        for i in 0..self.dim {
            let cand = anchor[i] + weight * null_diff[i];
            out[i] = if let Some(&(lo, hi)) = bounds.get(i) {
                cand.clamp(lo, hi)
            } else {
                cand
            };
        }
        out
    }

    /// Projects a proposed subspace step `delta_xi in R^r` from the current box-feasible point
    /// `theta = anchor + U_r xi` onto the active box-face tangent inside `span(U_r)` and clips
    /// along the resulting feasible ray so that:
    /// 1. `cand_theta == anchor + U_r cand_xi` (exact zero orthogonal nullspace drift),
    /// 2. `lo_i <= cand_theta[i] <= hi_i` for all `i in 0..D`,
    /// 3. Active box faces are slid along smoothly without ambient-clamping discontinuities.
    ///
    /// Returns `(ray_scale, step_xi, cand_xi, cand_theta)`.
    #[must_use]
    pub fn project_box_feasible_step(
        &self,
        anchor: &[f64],
        theta: &[f64],
        xi: &[f64],
        delta_xi: &[f64],
        grad_theta_sub: &[f64],
        bounds: &[(f64, f64)],
    ) -> (f64, Vec<f64>, Vec<f64>, Vec<f64>) {
        let r = self.cols.len();
        if r == 0 || self.dim == 0 || delta_xi.len() < r || xi.len() < r {
            return (0.0, vec![0.0; r], xi.to_vec(), theta.to_vec());
        }
        let mut proj = self.project_dir_onto_active_box_faces(theta, &delta_xi[..r], bounds);
        if grad_theta_sub.len() >= r && dot_f64(&proj, &grad_theta_sub[..r]) >= 0.0 {
            let neg_g: Vec<f64> = grad_theta_sub[..r].iter().map(|&g| -g).collect();
            let mut sd = self.project_dir_onto_active_box_faces(theta, &neg_g, bounds);
            let sd_norm = dot_f64(&sd, &sd).sqrt();
            let orig_norm = dot_f64(&delta_xi[..r], &delta_xi[..r]).sqrt();
            if sd_norm > 1.0e-14 && orig_norm > 1.0e-14 && sd_norm > orig_norm {
                let sc = orig_norm / sd_norm;
                for v in &mut sd {
                    *v *= sc;
                }
            }
            proj = sd;
        }
        let d = self.reconstruct_delta(&proj);
        let mut tau = 1.0_f64;
        for (i, &di) in d.iter().enumerate() {
            if let Some(&(lo, hi)) = bounds.get(i) {
                if di > 1.0e-14 {
                    let slack = (hi - theta[i]).max(0.0);
                    tau = tau.min(slack / di);
                } else if di < -1.0e-14 {
                    let slack = (theta[i] - lo).max(0.0);
                    tau = tau.min(slack / (-di));
                }
            }
        }
        tau = if tau.is_finite() {
            tau.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let step_xi: Vec<f64> = proj.iter().map(|&v| tau * v).collect();
        let cand_xi: Vec<f64> = xi[..r].iter().zip(&step_xi).map(|(&a, &b)| a + b).collect();
        let cand_delta = self.reconstruct_delta(&cand_xi);
        let mut cand_theta = vec![0.0_f64; self.dim];
        for i in 0..self.dim {
            let v = anchor[i] + cand_delta[i];
            cand_theta[i] = if let Some(&(lo, hi)) = bounds.get(i) {
                v.clamp(lo, hi)
            } else {
                v
            };
        }
        (tau, step_xi, cand_xi, cand_theta)
    }

    fn project_dir_onto_active_box_faces(
        &self,
        theta: &[f64],
        dir_xi: &[f64],
        bounds: &[(f64, f64)],
    ) -> Vec<f64> {
        let r = self.cols.len();
        let mut proj = dir_xi[..r].to_vec();
        let mut face_basis: Vec<Vec<f64>> = Vec::new();
        for _pass in 0..r {
            let d = self.reconstruct_delta(&proj);
            let mut added = false;
            for (i, &di) in d.iter().enumerate() {
                let Some(&(lo, hi)) = bounds.get(i) else {
                    continue;
                };
                let pushes_hi = theta[i] >= hi - 1.0e-11 && di > 1.0e-14;
                let pushes_lo = theta[i] <= lo + 1.0e-11 && di < -1.0e-14;
                if !pushes_hi && !pushes_lo {
                    continue;
                }
                let mut normal: Vec<f64> = self.cols.iter().map(|col| col[i]).collect();
                for _mgs in 0..2 {
                    for q in &face_basis {
                        let p = dot_f64(&normal, q);
                        for (ni, &qi) in normal.iter_mut().zip(q) {
                            *ni -= p * qi;
                        }
                    }
                }
                let norm = dot_f64(&normal, &normal).sqrt();
                if norm.is_finite() && norm > MGS_MIN_NORM {
                    let inv_n = 1.0 / norm;
                    for ni in &mut normal {
                        *ni *= inv_n;
                    }
                    face_basis.push(normal);
                    added = true;
                    if face_basis.len() >= r {
                        break;
                    }
                }
            }
            if !added {
                break;
            }
            for _mgs in 0..2 {
                for q in &face_basis {
                    let p = dot_f64(&proj, q);
                    for (vi, &qi) in proj.iter_mut().zip(q) {
                        *vi -= p * qi;
                    }
                }
            }
        }
        proj
    }

    /// Evaluates `clamp(anchor + U_r xi, lo, hi)` in `R^D`.
    #[must_use]
    pub fn apply_subspace_step(
        &self,
        anchor: &[f64],
        xi: &[f64],
        bounds: &[(f64, f64)],
    ) -> Vec<f64> {
        let delta = self.reconstruct_delta(xi);
        let mut out = vec![0.0_f64; self.dim];
        for i in 0..self.dim {
            let v = anchor[i] + delta[i];
            out[i] = if let Some(&(lo, hi)) = bounds.get(i) {
                v.clamp(lo, hi)
            } else {
                v
            };
        }
        out
    }

    /// Returns `max_{j, k} |(U_r^T U_r - I_r)_{j, k}|` for orthogonality verification.
    #[must_use]
    pub fn max_orthogonality_error(&self) -> f64 {
        let mut max_err = 0.0_f64;
        for (j, qj) in self.cols.iter().enumerate() {
            for (k, qk) in self.cols.iter().enumerate() {
                let target = if j == k { 1.0 } else { 0.0 };
                max_err = max_err.max((dot_f64(qj, qk) - target).abs());
            }
        }
        max_err
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_observable_rank_cap_and_mgs_orthonormality() {
        assert_eq!(observable_subspace_rank_cap(60, 0), 12);
        assert_eq!(observable_subspace_rank_cap(60, 1), 12);
        assert_eq!(observable_subspace_rank_cap(60, 4), 14);
        assert_eq!(observable_subspace_rank_cap(128, 9), 24);
        assert_eq!(observable_subspace_rank_cap(128, 16), 24);
        assert_eq!(observable_subspace_rank_cap(5, 4), 5);

        let d = 16;
        let bounds = vec![(-3.0, 3.0); d];
        let mut t0 = vec![0.0; d];
        t0[0] = 1.0;
        t0[1] = 0.5;
        let mut t1 = vec![0.0; d];
        t1[0] = 1.0;
        t1[1] = 0.500_01;
        t1[2] = 0.25;
        let mut pred = vec![0.0; d];
        pred[3] = 0.4;
        let mut j0 = vec![0.0; d];
        j0[4] = 2.0;
        let mut g0 = vec![0.0; d];
        g0[5] = -3.0;
        g0[0] = 1.5;

        let basis = ObservableSubspaceBasis::build(d, 2, &[t0, t1], &pred, &[j0], &g0, &bounds);
        assert_eq!(basis.rank(), 6);
        assert!(basis.max_orthogonality_error() < 1.0e-13);

        let probe: Vec<f64> = (0..d).map(|i| (i as f64) + 1.0).collect();
        let null_p = basis.project_nullspace(&probe);
        for &v in &null_p[..6] {
            assert!(
                v.abs() < 1.0e-13,
                "observable component not annihilated: {v}"
            );
        }
        for i in 6..d {
            assert!((null_p[i] - probe[i]).abs() < 1.0e-13);
        }
    }

    #[test]
    fn test_nullspace_prior_pulls_unobservable_coords_with_zero_observable_bias() {
        let d = 8;
        let bounds = vec![(-4.0, 4.0); d];
        let mut j0 = vec![0.0; d];
        j0[0] = 1.0;
        j0[1] = 1.0;
        let mut g0 = vec![0.0; d];
        g0[0] = 2.0;
        g0[1] = 2.0;
        let basis = ObservableSubspaceBasis::build(d, 1, &[], &[], &[j0], &g0, &bounds);
        assert_eq!(basis.rank(), 2);

        let anchor = vec![0.5, -0.5, 0.0, 0.0, 1.0, -1.0, 0.25, -0.25];
        let prior = vec![2.5, 1.5, 2.0, -2.0, 3.0, 1.0, -1.75, 0.75];

        let eff0 = basis.apply_nullspace_prior(&anchor, Some(&prior), 0.0, &bounds);
        assert_eq!(eff0, anchor);

        let eff3 = basis.apply_nullspace_prior(&anchor, Some(&prior), 3.0, &bounds);
        assert!((eff3[0] - anchor[0]).abs() < 1.0e-14);
        assert!((eff3[1] - anchor[1]).abs() < 1.0e-14);
        for i in 2..d {
            let expected = anchor[i] + 0.75 * (prior[i] - anchor[i]);
            assert!((eff3[i] - expected).abs() < 1.0e-13);
        }
    }

    #[test]
    fn test_four_group_split_partition_exact() {
        let mut w = UattLossWeights::homotopy_at(1.0);
        w.w_mse = 0.0;
        let groups = split_uatt_four_domain_groups(&w);
        assert!(groups.iter().all(group_weights_active));
        assert!(!group_weights_active(&UattLossWeights::zero()));
        assert!(
            (groups.iter().map(|g| g.w_phase_lock).sum::<f64>() - w.w_phase_lock).abs() < 1e-15
        );
        assert!((groups.iter().map(|g| g.w_ltas_erb).sum::<f64>() - w.w_ltas_erb).abs() < 1e-15);
        assert!((groups.iter().map(|g| g.w_harm_fine).sum::<f64>() - w.w_harm_fine).abs() < 1e-15);
        assert!((groups.iter().map(|g| g.w_dyn_env).sum::<f64>() - w.w_dyn_env).abs() < 1e-15);
        assert!((groups.iter().map(|g| g.w_stereo).sum::<f64>() - w.w_stereo).abs() < 1e-15);
    }

    #[test]
    fn test_project_box_feasible_step_slides_along_face_with_zero_nullspace_drift() {
        let d = 6;
        let bounds = vec![(-1.0, 1.0); d];
        let mut t0 = vec![0.0; d];
        t0[0] = 1.0;
        t0[1] = 0.5;
        let mut t1 = vec![0.0; d];
        t1[1] = 1.0;
        t1[2] = 1.0;
        let basis = ObservableSubspaceBasis::build(d, 1, &[t0, t1], &[], &[], &[], &bounds);
        assert_eq!(basis.rank(), 2);

        let anchor = vec![0.0, 0.0, 0.0, 0.3, -0.4, 0.2];
        let mut xi = vec![0.0; 2];
        let mut theta = anchor.clone();

        // Step 1 hits the single upper box face `theta[0] == 1.0` (`theta[1] == 0.5` stays interior).
        let (tau1, _, xi1, th1) = basis.project_box_feasible_step(
            &anchor,
            &theta,
            &xi,
            &[3.0, 0.0],
            &[-1.0, -1.0],
            &bounds,
        );
        assert!(tau1 > 0.0 && tau1 < 1.0);
        assert!((th1[0] - 1.0).abs() < 1.0e-12);
        assert!(th1[1] < 0.9);
        assert!(th1.iter().all(|&v| (-1.0..=1.0).contains(&v)));
        let diff1: Vec<f64> = th1.iter().zip(&anchor).map(|(&a, &b)| a - b).collect();
        let null1: f64 = basis
            .project_nullspace(&diff1)
            .iter()
            .map(|&v| v * v)
            .sum::<f64>()
            .sqrt();
        assert!(null1 < 1.0e-13, "nullspace drift on ray hit: {null1}");
        xi = xi1;
        theta = th1;

        // Step 2 pushes further outward on the active face; tangent projection slides inside `U_r`.
        let (tau2, step2, _xi2, th2) = basis.project_box_feasible_step(
            &anchor,
            &theta,
            &xi,
            &[1.0, 0.8],
            &[-1.0, -0.8],
            &bounds,
        );
        assert!(tau2 > 0.0);
        assert!(dot_f64(&step2, &step2).sqrt() > 1.0e-3);
        assert!(th2.iter().all(|&v| (-1.0..=1.0).contains(&v)));
        let diff2: Vec<f64> = th2.iter().zip(&anchor).map(|(&a, &b)| a - b).collect();
        let null2: f64 = basis
            .project_nullspace(&diff2)
            .iter()
            .map(|&v| v * v)
            .sum::<f64>()
            .sqrt();
        assert!(null2 < 1.0e-13, "nullspace drift on face slide: {null2}");
        for k in 3..d {
            assert!((th2[k] - anchor[k]).abs() < 1.0e-14);
        }
    }
}
