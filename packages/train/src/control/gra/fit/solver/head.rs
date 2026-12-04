//! Active-row selection, analytical BIBO hull penalty gradients, and weighted-L1 FISTA
//! linear-head solver for single-tier `GRA` fitting (`ref[dsp.ctrl.gra.bibo-convex-hull]`).

use crate::control::stability::StageTargetBounds;

use super::super::super::adjoint::GraParamGrads;
use super::super::super::bibo::audit_gra_bibo_hull_12ch;
use super::super::super::forward::eval_gra_forward;
use super::super::super::model::{
    GRA_MAX_M, GRA_MAX_XI, GRA_OUT_DELTA_DIM, GraParams, PADE_DEN_MIN, canonicalize_zero_f64,
};
use super::super::seed::row_bibo_interval;
use super::{PROTO_RIDGE_WEIGHT, RAT_RIDGE_WEIGHT};

pub(super) fn collect_active_target_rows(y_rows: &[[f64; GRA_OUT_DELTA_DIM]]) -> Vec<usize> {
    let mut rows = Vec::new();
    for r in 0..GRA_OUT_DELTA_DIM {
        if r == 31 || r == 32 || (41..45).contains(&r) {
            continue;
        }
        let max_abs = y_rows.iter().fold(0.0_f64, |acc, y| acc.max(y[r].abs()));
        if max_abs > 1.0e-12 {
            rows.push(r);
        }
    }
    rows
}

fn head_y_rat_bounds(
    params: &GraParams,
    report: &super::super::super::bibo::GraBiboReport,
) -> [f64; GRA_MAX_M] {
    let (d, _, m, _) = params.profile.dims();
    if params.xi_dim <= d {
        return report.y_rat_bound;
    }
    let max_rho = 1.0 / (1.0 + PADE_DEN_MIN);
    let (r_trust, _) = params.sanitized_scalars();
    let mut out = report.y_rat_bound;
    for (k, dst) in out.iter_mut().enumerate().take(m) {
        let bnorm = super::super::super::bibo::blockwise_cauchy_schwarz_norm(&params.w_num[k], d);
        *dst = (*dst).max(max_rho * bnorm * r_trust);
    }
    out
}

pub(super) fn add_bibo_hull_penalty_grads(
    params: &GraParams,
    stage_bounds: &StageTargetBounds,
    active_rows: &[usize],
    grad_acc: &mut GraParamGrads,
) {
    const BIBO_PENALTY_W: f64 = 0.05;
    let (d, _, m, r_pade) = params.profile.dims();
    let (r_trust, _) = params.sanitized_scalars();
    let max_rho = 1.0 / (1.0 + PADE_DEN_MIN);
    let report = audit_gra_bibo_hull_12ch(params, stage_bounds, [0.0; 4], [0.0; 4], [1.0; 4]);
    let eff_ybnd = head_y_rat_bounds(params, &report);
    for &r in active_rows {
        let (lo_lim, hi_lim) = row_bibo_interval(r, stage_bounds);
        let mut eff_rat_bnd = 0.0_f64;
        for k in 0..m {
            eff_rat_bnd += params.w_rat_direct[r][k].abs() * eff_ybnd[k];
        }
        let extra = (eff_rat_bnd - {
            let mut base_rat = 0.0_f64;
            for k in 0..m {
                base_rat += params.w_rat_direct[r][k].abs() * report.y_rat_bound[k];
            }
            base_rat
        })
        .max(0.0);
        let lo_exc = (lo_lim - (report.total_min[r] - extra)).max(0.0);
        let hi_exc = ((report.total_max[r] + extra) - hi_lim).max(0.0);
        if lo_exc == 0.0 && hi_exc == 0.0 {
            continue;
        }
        let pen_sum = BIBO_PENALTY_W * (lo_exc + hi_exc);
        for k in 0..m {
            let wr = params.w_rat_direct[r][k];
            if wr != 0.0 {
                grad_acc.d_w_rat_direct[r][k] += pen_sum * wr.signum() * eff_ybnd[k];
                let grp = params.profile.pade_group(k);
                let den_bnd: f64 = if grp < r_pade {
                    super::super::super::bibo::blockwise_cauchy_schwarz_norm(&params.w_den[grp], d)
                        * r_trust
                } else {
                    0.0
                };
                let mut rho_grp_max = 1.0 / (1.0 - den_bnd).max(1.0 + PADE_DEN_MIN);
                if params.xi_dim > d {
                    rho_grp_max = rho_grp_max.max(max_rho);
                }
                let d_ybnd = pen_sum * wr.abs() * rho_grp_max * r_trust;
                for b in 0..(d / 4) {
                    let base = b * 4;
                    let blk_sq: f64 = (0..4).map(|i| params.w_num[k][base + i].powi(2)).sum();
                    if blk_sq > 1.0e-18 {
                        let inv_n = 1.0 / blk_sq.sqrt();
                        for i in 0..4 {
                            grad_acc.d_w_num[k][base + i] +=
                                d_ybnd * params.w_num[k][base + i] * inv_n;
                        }
                    }
                }
            }
            if k > 0 {
                if lo_exc > 0.0 && (params.v_proto[k][r] - report.attn_min[r]).abs() < 1.0e-9 {
                    grad_acc.d_v_proto[k][r] -= BIBO_PENALTY_W * lo_exc;
                }
                if hi_exc > 0.0 && (params.v_proto[k][r] - report.attn_max[r]).abs() < 1.0e-9 {
                    grad_acc.d_v_proto[k][r] += BIBO_PENALTY_W * hi_exc;
                }
            }
        }
    }
}

pub(super) fn solve_linear_head_bibo_fista(
    params: &mut GraParams,
    xi_dim: usize,
    xi_rows: &[[f64; GRA_MAX_XI]],
    y_rows: &[[f64; GRA_OUT_DELTA_DIM]],
    active_rows: &[usize],
    stage_bounds: &StageTargetBounds,
    ridge_lambda: f64,
) {
    let (_, _, m, _) = params.profile.dims();
    let num_proto = m.saturating_sub(1);
    let num_feat = num_proto + m;
    if num_feat == 0 {
        return;
    }

    let bibo_probe = audit_gra_bibo_hull_12ch(params, stage_bounds, [0.0; 4], [0.0; 4], [1.0; 4]);
    let eff_ybnd = head_y_rat_bounds(params, &bibo_probe);
    let y_bnd = &eff_ybnd[..m];

    let mut feats = vec![vec![0.0_f64; num_feat]; xi_rows.len()];
    for (s, xi) in xi_rows.iter().enumerate() {
        let (_, cache) = eval_gra_forward(params, &xi[..xi_dim], [0.0; 4], [0.0; 4], 0.0);
        feats[s][..num_proto].copy_from_slice(&cache.entmax.probs[1..1 + num_proto]);
        feats[s][num_proto..num_proto + m].copy_from_slice(&cache.y_rat[..m]);
    }

    let mut a_base = vec![vec![0.0_f64; num_feat]; num_feat];
    for row in &feats {
        for i in 0..num_feat {
            let fi = row[i];
            if fi == 0.0 {
                continue;
            }
            for j in i..num_feat {
                a_base[i][j] += fi * row[j];
            }
        }
    }
    for i in 0..num_feat {
        for j in 0..i {
            a_base[i][j] = a_base[j][i];
        }
        a_base[i][i] += if i < num_proto {
            PROTO_RIDGE_WEIGHT.max(ridge_lambda)
        } else {
            ridge_lambda.max(RAT_RIDGE_WEIGHT)
        };
    }

    // Step 1: Compute tight spectral step sizes for global `y_rat` block and residual `probs` block.
    let spec_lip = |lo_c: usize, hi_c: usize| -> f64 {
        let len = hi_c - lo_c;
        if len == 0 {
            return 1.0;
        }
        let mut v = vec![1.0_f64 / (len as f64).sqrt(); len];
        let mut lip = 1.0_f64;
        for _ in 0..12 {
            let mut next = vec![0.0_f64; len];
            for i in 0..len {
                next[i] = (0..len).map(|j| a_base[lo_c + i][lo_c + j] * v[j]).sum();
            }
            let norm = next.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm <= 1.0e-15 {
                break;
            }
            lip = norm;
            for x in &mut next {
                *x /= norm;
            }
            v = next;
        }
        1.0 / (lip * 1.02).max(1.0e-9)
    };
    let step_rat = spec_lip(num_proto, num_feat);
    let step_proto = spec_lip(0, num_proto);

    for r in 0..GRA_OUT_DELTA_DIM {
        if !active_rows.contains(&r) {
            params.w_rat_direct[r] = [0.0; GRA_MAX_M];
            for k in 1..m {
                params.v_proto[k][r] = 0.0;
            }
        }
    }

    for &r in active_rows {
        let mut rhs = vec![0.0_f64; num_feat];
        for (s, row) in feats.iter().enumerate() {
            let yr = y_rows[s][r];
            if yr != 0.0 {
                for i in 0..num_feat {
                    rhs[i] += row[i] * yr;
                }
            }
        }
        let (lo_lim, hi_lim) = row_bibo_interval(r, stage_bounds);
        let lo_safe = lo_lim * 0.999;
        let hi_safe = hi_lim * 0.999;
        let rat_cap = (-lo_safe).min(hi_safe).max(0.0);

        // Phase A: Fit global `w_rat_direct` within `[−rat_cap, +rat_cap]` weighted L1 BIBO ball.
        let mut x_rat = vec![0.0_f64; m];
        let mut y_r = x_rat.clone();
        let mut t_r = 1.0_f64;
        for _ in 0..240 {
            let mut x_next = vec![0.0_f64; m];
            for i in 0..m {
                let ax: f64 = (0..m)
                    .map(|j| a_base[num_proto + i][num_proto + j] * y_r[j])
                    .sum();
                x_next[i] = y_r[i] - step_rat * (ax - rhs[num_proto + i]);
            }
            project_weighted_l1_ball(&mut x_next, y_bnd, rat_cap);
            let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t_r * t_r).sqrt());
            let beta = (t_r - 1.0) / t_next;
            for i in 0..m {
                y_r[i] = x_next[i] + beta * (x_next[i] - x_rat[i]);
            }
            x_rat = x_next;
            t_r = t_next;
        }
        let rat_bnd: f64 = x_rat.iter().zip(y_bnd).map(|(&w, &b)| w.abs() * b).sum();
        let p_lo = (lo_safe + rat_bnd).min(0.0);
        let p_hi = (hi_safe - rat_bnd).max(0.0);

        // Phase B: Fit `v_proto[1..m]` to exact residual `y - Phi_rat * x_rat` inside `[p_lo, p_hi]`.
        let mut rhs_p = vec![0.0_f64; num_proto];
        for i in 0..num_proto {
            let cross: f64 = (0..m).map(|j| a_base[i][num_proto + j] * x_rat[j]).sum();
            rhs_p[i] = rhs[i] - cross;
        }
        let mut x_pro = vec![0.0_f64; num_proto];
        let mut y_p = x_pro.clone();
        let mut t_p = 1.0_f64;
        for _ in 0..240 {
            let mut x_next = vec![0.0_f64; num_proto];
            for i in 0..num_proto {
                let ax: f64 = (0..num_proto).map(|j| a_base[i][j] * y_p[j]).sum();
                x_next[i] = (y_p[i] - step_proto * (ax - rhs_p[i])).clamp(p_lo, p_hi);
            }
            let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t_p * t_p).sqrt());
            let beta = (t_p - 1.0) / t_next;
            for i in 0..num_proto {
                y_p[i] = x_next[i] + beta * (x_next[i] - x_pro[i]);
            }
            x_pro = x_next;
            t_p = t_next;
        }

        for k in 0..num_proto {
            params.v_proto[1 + k][r] = canonicalize_zero_f64(x_pro[k]);
        }
        for k in 0..m {
            params.w_rat_direct[r][k] = canonicalize_zero_f64(x_rat[k]);
        }
    }
}

fn project_weighted_l1_ball(w: &mut [f64], weights: &[f64], cap: f64) {
    if cap <= 0.0 {
        w.fill(0.0);
        return;
    }
    let cur: f64 = w.iter().zip(weights).map(|(&x, &b)| x.abs() * b).sum();
    if cur <= cap {
        return;
    }
    // Exact dual bisection on soft-thresholding `sign(w_i) * max(0, |w_i| - lambda * weights[i])`.
    let mut lo = 0.0_f64;
    let mut hi = 0.0_f64;
    for (&x, &b) in w.iter().zip(weights) {
        if b > 1.0e-12 {
            hi = hi.max(x.abs() / b);
        }
    }
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        let sum: f64 = w
            .iter()
            .zip(weights)
            .map(|(&x, &b)| (x.abs() - mid * b).max(0.0) * b)
            .sum();
        if sum > cap {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    for (x, &b) in w.iter_mut().zip(weights) {
        let mag = (x.abs() - hi * b).max(0.0);
        *x = if mag == 0.0 { 0.0 } else { x.signum() * mag };
    }
}

pub(in crate::control::gra::fit) fn solve_dense_linear(
    a_in: &[Vec<f64>],
    b_in: &[f64],
) -> Option<Vec<f64>> {
    let n = b_in.len();
    let mut a: Vec<Vec<f64>> = a_in.to_vec();
    let mut b: Vec<f64> = b_in.to_vec();
    for col in 0..n {
        let mut piv_row = col;
        let mut piv_val = a[col][col].abs();
        for (row, r_vals) in a.iter().enumerate().skip(col + 1) {
            let cand = r_vals[col].abs();
            if cand > piv_val {
                piv_val = cand;
                piv_row = row;
            }
        }
        if !piv_val.is_finite() || piv_val <= 1.0e-15 {
            return None;
        }
        if piv_row != col {
            a.swap(col, piv_row);
            b.swap(col, piv_row);
        }
        let inv_diag = 1.0 / a[col][col];
        let pivot_tail = a[col][col + 1..].to_vec();
        for row in (col + 1)..n {
            let factor = a[row][col] * inv_diag;
            if factor == 0.0 {
                continue;
            }
            a[row][col] = 0.0;
            for (offset, &p) in pivot_tail.iter().enumerate() {
                a[row][col + 1 + offset] -= factor * p;
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0_f64; n];
    for row in (0..n).rev() {
        let mut sum = b[row];
        for k in (row + 1)..n {
            sum -= a[row][k] * x[k];
        }
        x[row] = sum / a[row][row];
        if !x[row].is_finite() {
            return None;
        }
    }
    Some(x)
}
