//! Marquardt-damped Gauss-Newton / Powell-damped BFGS trust-region solver state
//! (`SubspaceLmState`), safeguarded Broyden rank-1 + secant curvature updates, `"CTLC"` pullback
//! export, and Wave-1 curve tangent extraction (`ADR-0030`,
//! `ref[train.pipeline.control-projection-fit]`).

use dnam_vm::bin::AFARS_Z_HEAD_DIM;

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::super::ctlc_capsule::CTLC_MAX_RANK;
use super::{ObservableSubspaceBasis, SUBSPACE_LM_GROUP_COUNT, dot_f64};

const SUBSPACE_LM_INIT_LAMBDA: f64 = 0.15;
const SUBSPACE_LM_MIN_LAMBDA: f64 = 1.0e-6;
const SUBSPACE_LM_MAX_LAMBDA: f64 = 1.0e6;
const SUBSPACE_LM_RHO_EXPAND: f64 = 0.65;
const SUBSPACE_LM_RHO_RELAX: f64 = 0.25;
const SUBSPACE_LM_RHO_SHRINK: f64 = 0.10;
const SUBSPACE_LM_EXPAND_DIV: f64 = 5.0;
const SUBSPACE_LM_RELAX_MUL: f64 = 0.50;
const SUBSPACE_LM_ACCEPT_SHRINK_MUL: f64 = 2.0;
const SUBSPACE_LM_REJECT_SHRINK_MUL: f64 = 3.5;
const SUBSPACE_LM_MAX_STEP_NORM: f64 = 1.5;
const POWELL_BFGS_MIN_CURV_RATIO: f64 = 0.20;
const BROYDEN_NO_FOLD_FRAC: f64 = 0.25;
const MAX_SECANT_ROWS: usize = CTLC_MAX_RANK - SUBSPACE_LM_GROUP_COUNT;

const _: () = assert!(MAX_SECANT_ROWS == 4);
const _: () =
    assert!(SUBSPACE_LM_MIN_LAMBDA > 0.0 && SUBSPACE_LM_INIT_LAMBDA > SUBSPACE_LM_MIN_LAMBDA);
const _: () = assert!(SUBSPACE_LM_MAX_LAMBDA > SUBSPACE_LM_INIT_LAMBDA);
const _: () = assert!(
    SUBSPACE_LM_RHO_SHRINK > 0.0
        && SUBSPACE_LM_RHO_SHRINK < SUBSPACE_LM_RHO_RELAX
        && SUBSPACE_LM_RHO_RELAX < SUBSPACE_LM_RHO_EXPAND
);
const _: () = assert!(
    SUBSPACE_LM_EXPAND_DIV > 1.0
        && SUBSPACE_LM_RELAX_MUL > 0.0
        && SUBSPACE_LM_RELAX_MUL < 1.0
        && SUBSPACE_LM_ACCEPT_SHRINK_MUL > 1.0
        && SUBSPACE_LM_REJECT_SHRINK_MUL > 1.0
);
const _: () = assert!(POWELL_BFGS_MIN_CURV_RATIO > 0.0 && POWELL_BFGS_MIN_CURV_RATIO < 1.0);

fn build_gn_uplo(
    d: usize,
    j_groups: &[Vec<f64>; SUBSPACE_LM_GROUP_COUNT],
    col_spans: &[f64],
) -> Vec<f64> {
    let mut gram = vec![0.0_f64; uplo_u_packed_len(d)];
    for row in j_groups {
        if row.len() != d {
            continue;
        }
        for c in 0..d {
            let rc = row[c];
            if rc == 0.0 {
                continue;
            }
            for r in 0..=c {
                gram[uplo_u_index(r, c)] += row[r] * rc;
            }
        }
    }
    let mut max_h = 0.0_f64;
    for k in 0..d {
        max_h = max_h.max(gram[uplo_u_index(k, k)]);
    }
    let floor = (1.0e-2 * max_h).max(1.0e-3);
    for k in 0..d {
        let sp = col_spans[k].max(0.10);
        gram[uplo_u_index(k, k)] += floor / (sp * sp);
    }
    gram
}

fn sym_uplo_matvec(d: usize, uplo: &[f64], v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; d];
    for c in 0..d {
        let vc = v[c];
        for r in 0..c {
            let a = uplo[uplo_u_index(r, c)];
            out[r] += a * vc;
            out[c] += a * v[r];
        }
        out[c] += uplo[uplo_u_index(c, c)] * vc;
    }
    out
}

/// Marquardt-damped Gauss-Newton trust-region solver state inside `span(U_r) x z_head_free`.
pub(in super::super) struct SubspaceLmState {
    pub(in super::super) r_theta: usize,
    pub(in super::super) z_indices: Vec<usize>,
    pub(in super::super) dim: usize,
    pub(in super::super) j_groups: [Vec<f64>; SUBSPACE_LM_GROUP_COUNT],
    pub(in super::super) h_uplo: Vec<f64>,
    pub(in super::super) secant_rows: Vec<Vec<f64>>,
    pub(in super::super) col_spans: Vec<f64>,
    pub(in super::super) lambda_lm: f64,
}

impl SubspaceLmState {
    /// Initializes trust-region state from `basis`, active `z_head` indices, and `4`-group
    /// subspace Jacobian rows `J_r^(0) = [B^(0) U_r, B_z^(0)]`.
    #[must_use]
    pub(in super::super) fn new(
        basis: &ObservableSubspaceBasis,
        z_indices: Vec<usize>,
        z_prec: &[f32; AFARS_Z_HEAD_DIM],
        init_b_theta: &[Vec<f64>; SUBSPACE_LM_GROUP_COUNT],
        init_b_z: &[[f64; AFARS_Z_HEAD_DIM]; SUBSPACE_LM_GROUP_COUNT],
    ) -> Self {
        let r_theta = basis.rank();
        let dim = r_theta + z_indices.len();
        let mut col_spans = Vec::with_capacity(dim);
        col_spans.extend_from_slice(basis.col_spans());
        for &zk in &z_indices {
            let pr = f64::from(z_prec[zk.min(AFARS_Z_HEAD_DIM - 1)]).max(0.0);
            col_spans.push(0.5 / (1.0 + pr).sqrt());
        }
        let j_groups = core::array::from_fn(|g| {
            let mut row = Vec::with_capacity(dim);
            if init_b_theta[g].len() == basis.dim() {
                row.extend(basis.project_vector(&init_b_theta[g]));
            } else {
                row.resize(r_theta, 0.0);
            }
            for &zk in &z_indices {
                let v = init_b_z[g][zk];
                row.push(if v.is_finite() { v } else { 0.0 });
            }
            row
        });
        let h_uplo = build_gn_uplo(dim, &j_groups, &col_spans);
        Self {
            r_theta,
            z_indices,
            dim,
            j_groups,
            h_uplo,
            secant_rows: Vec::with_capacity(MAX_SECANT_ROWS),
            col_spans,
            lambda_lm: SUBSPACE_LM_INIT_LAMBDA,
        }
    }

    /// Replaces the `4`-group subspace Jacobian rows from a fresh exact multi-group pullback.
    pub(in super::super) fn refresh_group_rows(
        &mut self,
        basis: &ObservableSubspaceBasis,
        b_theta: &[Vec<f64>; SUBSPACE_LM_GROUP_COUNT],
        b_z: &[[f64; AFARS_Z_HEAD_DIM]; SUBSPACE_LM_GROUP_COUNT],
    ) {
        for g in 0..SUBSPACE_LM_GROUP_COUNT {
            let row = &mut self.j_groups[g];
            row.clear();
            if b_theta[g].len() == basis.dim() {
                row.extend(basis.project_vector(&b_theta[g]));
            } else {
                row.resize(self.r_theta, 0.0);
            }
            for &zk in &self.z_indices {
                let v = b_z[g][zk];
                row.push(if v.is_finite() { v } else { 0.0 });
            }
        }
    }

    /// Resets accumulated quasi-Newton curvature back to `J_r^T J_r` after an external jump.
    pub(in super::super) fn reset_secant_history(&mut self) {
        self.secant_rows.clear();
        self.h_uplo = build_gn_uplo(self.dim, &self.j_groups, &self.col_spans);
        self.lambda_lm = SUBSPACE_LM_INIT_LAMBDA;
    }

    /// Applies safeguarded Broyden rank-1 updates to `J_r`, performs an exact full-rank
    /// Powell-damped BFGS SPD update on `h_uplo`, and records positive-curvature secant rows for
    /// `"CTLC"` pullback export.
    pub(in super::super) fn update_broyden_and_secant(
        &mut self,
        step: &[f64],
        prev_r: &[f64; SUBSPACE_LM_GROUP_COUNT],
        delta_r: &[f64; SUBSPACE_LM_GROUP_COUNT],
        delta_g: &[f64],
    ) {
        let d = self.dim;
        if d == 0 || step.len() != d || delta_g.len() != d {
            return;
        }
        let step_norm_sq = dot_f64(step, step);
        if !step_norm_sq.is_finite() || step_norm_sq <= 1.0e-18 {
            return;
        }

        // Safeguarded Broyden rank-1 update on `J_r` strictly away from `sqrt(2 L_g)` zero-fold.
        for (g, row) in self.j_groups.iter_mut().enumerate() {
            let dr = delta_r[g];
            let r_old = prev_r[g];
            if !dr.is_finite() || !r_old.is_finite() || r_old <= 1.0e-9 {
                continue;
            }
            let pred = dot_f64(row, step);
            if r_old + pred <= BROYDEN_NO_FOLD_FRAC * r_old {
                continue;
            }
            let corr = (dr - pred) / step_norm_sq;
            if corr.is_finite() {
                for (jk, &sk) in row.iter_mut().zip(step) {
                    *jk = (*jk + corr * sk).clamp(-1.0e4, 1.0e4);
                }
            }
        }

        // Full-rank Powell-damped BFGS update keeping `h_uplo` strictly positive definite.
        let bs = sym_uplo_matvec(d, &self.h_uplo, step);
        let sbs = dot_f64(step, &bs);
        let sy = dot_f64(step, delta_g);
        if sbs.is_finite() && sbs > 1.0e-18 && sy.is_finite() {
            let theta = if sy >= POWELL_BFGS_MIN_CURV_RATIO * sbs {
                1.0
            } else {
                ((1.0 - POWELL_BFGS_MIN_CURV_RATIO) * sbs / (sbs - sy)).clamp(0.0, 1.0)
            };
            let r_vec: Vec<f64> = (0..d)
                .map(|k| theta * delta_g[k] + (1.0 - theta) * bs[k])
                .collect();
            let sr = dot_f64(step, &r_vec);
            if sr.is_finite() && sr > 1.0e-18 {
                let inv_sbs = 1.0 / sbs;
                let inv_sr = 1.0 / sr;
                for c in 0..d {
                    let bsc = bs[c] * inv_sbs;
                    let rc = r_vec[c] * inv_sr;
                    for r in 0..=c {
                        let idx = uplo_u_index(r, c);
                        let upd = self.h_uplo[idx] - bs[r] * bsc + r_vec[r] * rc;
                        if upd.is_finite() {
                            self.h_uplo[idx] = upd;
                        }
                    }
                }
            }
        }

        // Record orthogonal positive-curvature secant row for `"CTLC"` pullback export.
        if sy.is_finite() && sy > 1.0e-12 {
            let mut gn_s = vec![0.0_f64; d];
            for row in &self.j_groups {
                let rs = dot_f64(row, step);
                for (dst, &rk) in gn_s.iter_mut().zip(row) {
                    *dst += rs * rk;
                }
            }
            let w: Vec<f64> = (0..d).map(|k| delta_g[k] - gn_s[k]).collect();
            let sw = dot_f64(step, &w);
            if sw.is_finite() && sw > 1.0e-8 * sy {
                let inv_root = 1.0 / sw.sqrt();
                let sec_row: Vec<f64> = w
                    .iter()
                    .map(|&v| {
                        let s = v * inv_root;
                        if s.is_finite() {
                            s.clamp(-1.0e4, 1.0e4)
                        } else {
                            0.0
                        }
                    })
                    .collect();
                if self.secant_rows.len() >= MAX_SECANT_ROWS {
                    self.secant_rows.remove(0);
                }
                self.secant_rows.push(sec_row);
            }
        }
    }

    /// Solves `(H_r + lambda_LM D_r) delta = -grad_sub` via `uplo='U'` `f64` Cholesky and returns
    /// `(delta, q_pred)` with strictly positive quadratic predicted reduction `q_pred`.
    #[must_use]
    pub(in super::super) fn solve_trust_step(&self, grad_sub: &[f64]) -> Option<(Vec<f64>, f64)> {
        let d = self.dim;
        if d == 0 || grad_sub.len() != d || !grad_sub.iter().all(|v| v.is_finite()) {
            return None;
        }
        let solve_with_h = |base_h: &[f64]| -> Option<(Vec<f64>, f64)> {
            let mut gram = base_h.to_vec();
            let mut max_h = 0.0_f64;
            for k in 0..d {
                max_h = max_h.max(gram[uplo_u_index(k, k)]);
            }
            let scale_floor = (1.0e-4 * max_h).max(1.0e-6);
            let mut damp_diag = vec![0.0_f64; d];
            for k in 0..d {
                let h_kk = gram[uplo_u_index(k, k)].max(0.0);
                let sp = self.col_spans[k].max(0.05);
                let d_kk = h_kk.max(scale_floor / (sp * sp));
                damp_diag[k] = d_kk;
                gram[uplo_u_index(k, k)] = h_kk + self.lambda_lm * d_kk;
            }
            let neg_g: Vec<f64> = grad_sub.iter().map(|&g| -g).collect();
            let mut delta = solve_uplo_u_cholesky(&gram, &neg_g, 1.0e-12).ok()?;
            if !delta.iter().all(|v| v.is_finite()) {
                return None;
            }
            let dg_raw = dot_f64(&delta, grad_sub);
            if !dg_raw.is_finite() || dg_raw >= 0.0 {
                return None;
            }
            let d_norm = dot_f64(&delta, &delta).sqrt();
            let clipped = d_norm > SUBSPACE_LM_MAX_STEP_NORM && d_norm.is_finite();
            if clipped {
                let sc = SUBSPACE_LM_MAX_STEP_NORM / d_norm;
                for v in &mut delta {
                    *v *= sc;
                }
            }
            let q_pred = if !clipped {
                let mut acc = 0.0_f64;
                for k in 0..d {
                    acc += delta[k] * (self.lambda_lm * damp_diag[k] * delta[k] - grad_sub[k]);
                }
                (0.5 * acc).max(1.0e-12)
            } else {
                let dg = dot_f64(&delta, grad_sub);
                let hd = sym_uplo_matvec(d, base_h, &delta);
                let quad = dot_f64(&delta, &hd).max(0.0);
                (-dg - 0.5 * quad).max(0.25 * (-dg).max(1.0e-12))
            };
            Some((delta, q_pred))
        };

        solve_with_h(&self.h_uplo).or_else(|| {
            let gn_h = build_gn_uplo(d, &self.j_groups, &self.col_spans);
            solve_with_h(&gn_h)
        })
    }

    /// Evaluates the quadratic model's predicted loss reduction for a realized feasible step.
    #[must_use]
    pub(in super::super) fn predicted_reduction(
        &self,
        actual_step: &[f64],
        grad_sub: &[f64],
    ) -> f64 {
        let d = self.dim;
        if d == 0 || actual_step.len() != d || grad_sub.len() != d {
            return 1.0e-12;
        }
        let dg = dot_f64(actual_step, grad_sub);
        let hd = sym_uplo_matvec(d, &self.h_uplo, actual_step);
        let quad = dot_f64(actual_step, &hd).max(0.0);
        (-dg - 0.5 * quad).max(0.25 * (-dg).max(1.0e-12))
    }

    /// Updates trust-region Marquardt damping parameter `lambda_LM` from reduction ratio `rho_tr`.
    pub(in super::super) fn update_lambda(&mut self, accepted: bool, rho_tr: f64) {
        if !accepted || !rho_tr.is_finite() {
            self.lambda_lm =
                (self.lambda_lm * SUBSPACE_LM_REJECT_SHRINK_MUL).min(SUBSPACE_LM_MAX_LAMBDA);
        } else if rho_tr > SUBSPACE_LM_RHO_EXPAND {
            self.lambda_lm = (self.lambda_lm / SUBSPACE_LM_EXPAND_DIV).max(SUBSPACE_LM_MIN_LAMBDA);
        } else if rho_tr >= SUBSPACE_LM_RHO_RELAX {
            self.lambda_lm = (self.lambda_lm * SUBSPACE_LM_RELAX_MUL).max(SUBSPACE_LM_MIN_LAMBDA);
        } else if rho_tr < SUBSPACE_LM_RHO_SHRINK {
            self.lambda_lm =
                (self.lambda_lm * SUBSPACE_LM_ACCEPT_SHRINK_MUL).min(SUBSPACE_LM_MAX_LAMBDA);
        }
    }

    /// Exports converged `"CTLC"` pullback factors `(hess_diag, pullback_b_rows)` (`<= 8` rows),
    /// combining exact `4`-group ambient rows (when available) with `U_r`-lifted converged secant
    /// curvature rows.
    #[must_use]
    pub(in super::super) fn export_ctlc_pullback(
        &self,
        basis: &ObservableSubspaceBasis,
        exact_b_theta: Option<&[Vec<f64>; SUBSPACE_LM_GROUP_COUNT]>,
    ) -> (Vec<f64>, Vec<Vec<f32>>) {
        let n_coords = basis.dim();
        let mut hess_diag = vec![1.0e-4_f64; n_coords];
        let mut b_rows: Vec<Vec<f32>> = Vec::with_capacity(CTLC_MAX_RANK);

        let mut push_ambient = |vec: &[f64]| {
            if b_rows.len() >= CTLC_MAX_RANK || vec.len() != n_coords {
                return;
            }
            let mut row = vec![0.0_f32; n_coords];
            let mut norm_sq = 0.0_f64;
            for i in 0..n_coords {
                let v = if vec[i].is_finite() {
                    vec[i].clamp(-1.0e4, 1.0e4)
                } else {
                    0.0
                };
                row[i] = v as f32;
                norm_sq += v * v;
                hess_diag[i] += v * v;
            }
            if norm_sq > 1.0e-10 {
                b_rows.push(row);
            }
        };

        if let Some(exact) = exact_b_theta {
            for row in exact {
                push_ambient(row);
            }
        } else {
            for row in &self.j_groups {
                if row.len() >= self.r_theta && self.r_theta > 0 {
                    let ambient = basis.reconstruct_delta(&row[..self.r_theta]);
                    push_ambient(&ambient);
                }
            }
        }

        for srow in &self.secant_rows {
            if srow.len() >= self.r_theta && self.r_theta > 0 {
                let ambient = basis.reconstruct_delta(&srow[..self.r_theta]);
                push_ambient(&ambient);
            }
        }

        (hess_diag, b_rows)
    }
}

/// Extracts the centered linear tangent slope vector `c1 in R^{n_coords}` across a solved Wave-1
/// 1D sweep axis curve (`pts = [(u_k, theta_k, z_k), ...]`) for seeding Wave-2 `Subspace-LM`
/// observable bases `U_r`.
#[must_use]
pub(in super::super) fn extract_wave1_curve_tangent(
    pts: &[(f64, Vec<f64>, [f64; AFARS_Z_HEAD_DIM])],
    n_coords: usize,
) -> Option<Vec<f64>> {
    if pts.len() < 2 || n_coords == 0 {
        return None;
    }
    let inv_m = 1.0 / (pts.len() as f64);
    let u_mean: f64 = pts.iter().map(|(u, _, _)| *u).sum::<f64>() * inv_m;
    let var_u: f64 = pts.iter().map(|(u, _, _)| (u - u_mean).powi(2)).sum();
    if !var_u.is_finite() || var_u <= 1.0e-8 {
        return None;
    }
    let mut slope = vec![0.0_f64; n_coords];
    let mut norm_sq = 0.0_f64;
    for i in 0..n_coords {
        let th_mean: f64 = pts
            .iter()
            .map(|(_, th, _)| th.get(i).copied().unwrap_or(0.0))
            .sum::<f64>()
            * inv_m;
        let cov: f64 = pts
            .iter()
            .map(|(u, th, _)| (u - u_mean) * (th.get(i).copied().unwrap_or(0.0) - th_mean))
            .sum();
        let c = cov / var_u;
        if c.is_finite() {
            slope[i] = c;
            norm_sq += c * c;
        }
    }
    (norm_sq > 1.0e-10).then_some(slope)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_subspace_lm_converges_on_coupled_nonlinear_bowl_with_zero_nullspace_drift() {
        let d = 12;
        let bounds = vec![(-4.0, 4.0); d];
        let target = [0.8_f64, -0.6, 0.45, -0.35];
        let eval_res = |th: &[f64]| -> ([f64; 4], f64, Vec<f64>, [Vec<f64>; 4]) {
            let r0 = 2.5 * (th[0] - target[0]) + 0.8 * (th[1] - target[1]);
            let r1 = 0.5 * (th[0] - target[0]) + 3.0 * (th[1] - target[1]);
            let r2 = 1.8 * (th[2] - target[2]) + 0.4 * (th[2] - target[2]).powi(2);
            let r3 = 2.2 * (th[3] - target[3]) - 0.6 * (th[2] - target[2]);
            let rs = [r0.abs(), r1.abs(), r2.abs(), r3.abs()];
            let loss = 0.5 * (r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
            let mut b = core::array::from_fn(|_| vec![0.0_f64; d]);
            let s0 = if r0 >= 0.0 { 1.0 } else { -1.0 };
            let s1 = if r1 >= 0.0 { 1.0 } else { -1.0 };
            let s2 = if r2 >= 0.0 { 1.0 } else { -1.0 };
            let s3 = if r3 >= 0.0 { 1.0 } else { -1.0 };
            b[0][0] = s0 * 2.5;
            b[0][1] = s0 * 0.8;
            b[1][0] = s1 * 0.5;
            b[1][1] = s1 * 3.0;
            b[2][2] = s2 * (1.8 + 0.8 * (th[2] - target[2]));
            b[3][3] = s3 * 2.2;
            b[3][2] = -s3 * 0.6;
            let mut g = vec![0.0_f64; d];
            for grp in 0..4 {
                for i in 0..d {
                    g[i] += rs[grp] * b[grp][i];
                }
            }
            (rs, loss, g, b)
        };

        let anchor = vec![
            0.0, 0.0, 0.0, 0.0, 0.5, -0.7, 1.1, -0.3, 0.2, 0.9, -0.4, 0.6,
        ];
        let mut theta = anchor.clone();
        let (mut rs, mut loss, mut g, b0) = eval_res(&theta);
        let basis = ObservableSubspaceBasis::build(d, 2, &[], &[], &b0, &g, &bounds);
        assert_eq!(basis.rank(), 4);

        let mut lm = SubspaceLmState::new(
            &basis,
            Vec::new(),
            &[1.0; AFARS_Z_HEAD_DIM],
            &b0,
            &[[0.0; AFARS_Z_HEAD_DIM]; 4],
        );
        let mut xi = vec![0.0_f64; basis.rank()];
        for _ in 0..10 {
            let g_sub = basis.project_vector(&g);
            if dot_f64(&g_sub, &g_sub).sqrt() < 1.0e-10 {
                break;
            }
            for _tr in 0..10 {
                let Some((step, q_pred)) = lm.solve_trust_step(&g_sub) else {
                    break;
                };
                let cand_xi: Vec<f64> = xi.iter().zip(&step).map(|(&a, &b)| a + b).collect();
                let cand_th = basis.apply_subspace_step(&anchor, &cand_xi, &bounds);
                let (new_rs, new_loss, new_g, _) = eval_res(&cand_th);
                if new_loss < loss {
                    let rho = (loss - new_loss) / q_pred;
                    lm.update_lambda(true, rho);
                    let new_g_sub = basis.project_vector(&new_g);
                    let dg: Vec<f64> = new_g_sub.iter().zip(&g_sub).map(|(&a, &b)| a - b).collect();
                    let dr = core::array::from_fn(|k| new_rs[k] - rs[k]);
                    lm.update_broyden_and_secant(&step, &rs, &dr, &dg);
                    xi = cand_xi;
                    theta = cand_th;
                    rs = new_rs;
                    loss = new_loss;
                    g = new_g;
                    break;
                }
                lm.update_lambda(false, 0.0);
            }
        }
        assert!(
            loss < 1.0e-10,
            "expected rapid Subspace-LM convergence, got loss={loss}"
        );
        for k in 0..4 {
            assert!((theta[k] - target[k]).abs() < 1.0e-5);
        }
        for k in 4..d {
            assert_eq!(
                theta[k], anchor[k],
                "0-ULP zero drift on nullspace coord {k}"
            );
        }
        let (h_diag, b_rows) = lm.export_ctlc_pullback(&basis, None);
        assert_eq!(h_diag.len(), d);
        assert!(!b_rows.is_empty() && b_rows.len() <= CTLC_MAX_RANK);
        for k in 4..d {
            assert!((h_diag[k] - 1.0e-4).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_wave1_curve_tangent_extraction_and_degenerate_guards() {
        let pts = vec![
            (-1.0, vec![-0.4, 0.8], [0.0; AFARS_Z_HEAD_DIM]),
            (0.0, vec![0.0, 0.0], [0.0; AFARS_Z_HEAD_DIM]),
            (1.0, vec![0.4, -0.8], [0.0; AFARS_Z_HEAD_DIM]),
        ];
        let tan = extract_wave1_curve_tangent(&pts, 2).expect("tangent");
        assert!((tan[0] - 0.4).abs() < 1.0e-12);
        assert!((tan[1] + 0.8).abs() < 1.0e-12);
        assert!(extract_wave1_curve_tangent(&pts[..1], 2).is_none());
        let flat = vec![
            (0.0, vec![0.2], [0.0; AFARS_Z_HEAD_DIM]),
            (0.0, vec![0.2], [0.0; AFARS_Z_HEAD_DIM]),
        ];
        assert!(extract_wave1_curve_tangent(&flat, 1).is_none());

        // Degenerate SubspaceLmState guards: mismatched dimensions, NaN gradients, GN fallback.
        let basis = ObservableSubspaceBasis::build(
            2,
            1,
            &[],
            &[1.0, 0.0],
            &[],
            &[1.0, 0.0],
            &[(-2.0, 2.0); 2],
        );
        let short_rows: [Vec<f64>; SUBSPACE_LM_GROUP_COUNT] =
            core::array::from_fn(|_| vec![0.0_f64; 0]);
        let mut lm = SubspaceLmState::new(
            &basis,
            vec![],
            &[1.0; AFARS_Z_HEAD_DIM],
            &short_rows,
            &[[0.0; AFARS_Z_HEAD_DIM]; SUBSPACE_LM_GROUP_COUNT],
        );
        lm.refresh_group_rows(
            &basis,
            &short_rows,
            &[[0.0; AFARS_Z_HEAD_DIM]; SUBSPACE_LM_GROUP_COUNT],
        );
        lm.update_broyden_and_secant(&[], &[1.0; 4], &[0.0; 4], &[]);
        assert!(lm.solve_trust_step(&[f64::NAN]).is_none());
        assert_eq!(lm.predicted_reduction(&[], &[]), 1.0e-12);
        // Corrupt h_uplo with NaN to trigger GN fallback path cleanly.
        lm.h_uplo.fill(f64::NAN);
        assert!(lm.solve_trust_step(&[0.5]).is_some());
        let (hd, br) =
            lm.export_ctlc_pullback(&basis, Some(&core::array::from_fn(|_| vec![f64::NAN, 0.0])));
        assert_eq!(hd.len(), 2);
        assert!(br.is_empty());
    }
}
