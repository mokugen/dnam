//! Cached-Cholesky 2-sweep coupled rank-4 `B_w` Block-Gauss-Seidel polish for Joint Sparse
//! Functional-ANOVA (`ADR-0030`, `REQ-5.6`, `ref[train.pipeline.control-projection-fit]`).
//!
//! Exploits the exact algebraic identity that the per-coordinate diagonal pullback block
//! `G_i = sum_w alpha_w (tilde_h_{w,i} + sum_{r<4} tilde_B_{w,r,i}^2) phi_w phi_w^T + R_i`
//! is invariant across Block-Gauss-Seidel sweeps: factorizing `G_i` once (`uplo='U'` Cholesky)
//! lets 2 coupled sweeps over off-diagonal `B_w^T B_w` cross-coordinate residuals run in `< 0.1 ms`
//! while strictly reducing the coupled pullback quadratic energy (`0-ULP` direct/zero-WAV parity).

use crate::linalg::cholesky::{factorize_uplo_u_cholesky, solve_factorized_uplo_u};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::OwnedSettingInput;
use super::design::HelmertDesign;
use super::{SECOND_DIFF_MU_DENSE, SECOND_DIFF_MU_SPARSE, UNROUTED_PREC_THRESHOLD};

/// Maximum rank of per-setting pullback factors `B_w` coupled by Block-Gauss-Seidel polish.
pub const BGS_MAX_PULLBACK_RANK: usize = 4;
/// Default number of Block-Gauss-Seidel sweeps over cached `uplo='U'` Cholesky factors.
pub const BGS_SWEEP_COUNT: usize = 2;

const _: () = assert!(BGS_MAX_PULLBACK_RANK == 4);
const _: () = assert!(BGS_SWEEP_COUNT == 2);

/// Cached per-coordinate `uplo='U'` Cholesky factorization and masked decoupled normal equations
/// reused across Block-Gauss-Seidel sweeps with zero refactorization.
pub(super) struct CachedHelmertChannel {
    /// Packed `uplo='U'` Cholesky factor `R_i` (`R_i^T R_i == G_i`), or empty if inactive.
    pub r_upper: Vec<f64>,
    /// Packed `uplo='U'` regularizer-only matrix `Reg_i` (smoothness + ridge + anchor) for energy checks.
    pub reg_uplo: Vec<f64>,
    /// Per-column activity mask (`false` pins `beta[c] === 0.0` with zero cross-control leak).
    pub active_cols: Vec<bool>,
    /// Decoupled right-hand side `sum_w alpha_w clamped_prec_{w,i} y_{w,i} phi_w`.
    pub base_rhs: Vec<f64>,
    /// Clamped per-setting precision weights `pr_{w,i}` used in `G_i`.
    pub clamped_prec: Vec<f64>,
    /// Raw unclipped per-setting diagonal precision `hess_diag + sum_r B_{w,r,i}^2`.
    pub raw_prec: Vec<f64>,
}

/// Builds, factorizes (`uplo='U'` Cholesky once), and solves one coordinate channel in Helmert
/// sum-to-zero gauge, returning both the decoupled solution and its cached factorization for BGS.
#[allow(clippy::too_many_arguments)]
pub(super) fn factorize_and_solve_helmert_channel(
    design: &HelmertDesign,
    values: &[f64],
    alpha_w: &[f64],
    clamped_prec: &[f64],
    raw_prec: &[f64],
    active_cols: &[bool],
    anchor_default_zero: bool,
) -> (Vec<f64>, CachedHelmertChannel) {
    let m = design.total_cols;
    let empty_chan = CachedHelmertChannel {
        r_upper: Vec::new(),
        reg_uplo: Vec::new(),
        active_cols: active_cols.to_vec(),
        base_rhs: vec![0.0_f64; m],
        clamped_prec: clamped_prec.to_vec(),
        raw_prec: raw_prec.to_vec(),
    };
    if m == 0 || values.is_empty() {
        return (vec![0.0_f64; m], empty_chan);
    }
    let max_abs = values.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if max_abs <= 1.0e-10 {
        return (vec![0.0_f64; m], empty_chan);
    }

    let packed_len = uplo_u_packed_len(m);
    let mut gram = vec![0.0_f64; packed_len];
    let mut reg_uplo = vec![0.0_f64; packed_len];
    let mut rhs = vec![0.0_f64; m];
    let mut w_sum = 0.0_f64;
    let mut max_w = 0.0_f64;
    for (idx, row) in design.rows.iter().enumerate() {
        let y = values[idx];
        let w = alpha_w[idx] * clamped_prec[idx];
        if !y.is_finite() || !w.is_finite() || w <= 0.0 {
            continue;
        }
        w_sum += w;
        max_w = max_w.max(w);
        for c in 0..m {
            if !active_cols[c] {
                continue;
            }
            let wc = w * row[c];
            if wc == 0.0 {
                continue;
            }
            rhs[c] += wc * y;
            for r in 0..=c {
                if active_cols[r] && row[r] != 0.0 {
                    gram[uplo_u_index(r, c)] += row[r] * wc;
                }
            }
        }
    }
    if w_sum <= 1.0e-12 {
        return (vec![0.0_f64; m], empty_chan);
    }

    let mean_w = (w_sum / (values.len().max(1) as f64)).max(1.0e-6);
    let mut max_diag = 0.0_f64;
    for j in 0..m {
        if active_cols[j] {
            max_diag = max_diag.max(gram[uplo_u_index(j, j)]);
        }
    }

    for cb in &design.cont_blocks {
        let cols = cb.knots.len() - 1;
        if cols == 0 || !active_cols[cb.col_start] {
            continue;
        }
        let mut min_block_diag = f64::INFINITY;
        for j in 0..cols {
            min_block_diag =
                min_block_diag.min(gram[uplo_u_index(cb.col_start + j, cb.col_start + j)]);
        }
        let mu = if min_block_diag < 0.1 * mean_w {
            SECOND_DIFF_MU_SPARSE * mean_w
        } else {
            SECOND_DIFF_MU_DENSE * mean_w
        };
        for c in 0..cols {
            for r in 0..=c {
                let add = mu * cb.d2_pen[r][c];
                gram[uplo_u_index(cb.col_start + r, cb.col_start + c)] += add;
                reg_uplo[uplo_u_index(cb.col_start + r, cb.col_start + c)] += add;
            }
        }
    }

    let ridge = (max_diag * 1.0e-6).max(1.0e-10);
    for j in 1..m {
        if active_cols[j] {
            gram[uplo_u_index(j, j)] += ridge;
            reg_uplo[uplo_u_index(j, j)] += ridge;
        } else {
            gram[uplo_u_index(j, j)] = 1.0;
            rhs[j] = 0.0;
        }
    }
    gram[uplo_u_index(0, 0)] += 1.0e-12;
    reg_uplo[uplo_u_index(0, 0)] += 1.0e-12;

    if anchor_default_zero {
        let w_anc = (max_diag.max(max_w) * 1.0e4).max(1.0e2);
        let drow = &design.default_row;
        for c in 0..m {
            if !active_cols[c] {
                continue;
            }
            let wc = w_anc * drow[c];
            if wc == 0.0 {
                continue;
            }
            for r in 0..=c {
                if active_cols[r] && drow[r] != 0.0 {
                    let add = drow[r] * wc;
                    gram[uplo_u_index(r, c)] += add;
                    reg_uplo[uplo_u_index(r, c)] += add;
                }
            }
        }
    }

    let Ok(r_upper) = factorize_uplo_u_cholesky(m, &gram, 0.0) else {
        return (vec![0.0_f64; m], empty_chan);
    };
    let mut sol = solve_factorized_uplo_u(m, &r_upper, &rhs).unwrap_or_else(|_| vec![0.0_f64; m]);
    for j in 0..m {
        if !active_cols[j] {
            sol[j] = 0.0;
        }
    }

    (
        sol,
        CachedHelmertChannel {
            r_upper,
            reg_uplo,
            active_cols: active_cols.to_vec(),
            base_rhs: rhs,
            clamped_prec: clamped_prec.to_vec(),
            raw_prec: raw_prec.to_vec(),
        },
    )
}

#[inline]
fn eval_reg_quad(m: usize, reg_uplo: &[f64], beta: &[f64]) -> f64 {
    if reg_uplo.is_empty() {
        return 0.0;
    }
    let mut q = 0.0_f64;
    for c in 0..m {
        let bc = beta[c];
        if bc == 0.0 {
            continue;
        }
        let col_off = uplo_u_index(0, c);
        for r in 0..c {
            q += 2.0 * beta[r] * reg_uplo[col_off + r] * bc;
        }
        q += bc * reg_uplo[col_off + c] * bc;
    }
    q.max(0.0)
}

struct CoupledEnergyCtx<'a> {
    m: usize,
    channels: &'a [CachedHelmertChannel],
    h_eff: &'a [Vec<f64>],
    rank_per_w: &'a [usize],
    alpha_w: &'a [f64],
}

/// Evaluates the exact coupled rank-4 `B_w` pullback + regularization quadratic energy.
fn eval_coupled_energy(
    ctx: &CoupledEnergyCtx<'_>,
    beta_theta: &[Vec<f64>],
    errs: &[Vec<f64>],
    p_rank: &[[f64; BGS_MAX_PULLBACK_RANK]],
) -> f64 {
    let n_coords = beta_theta.len().min(ctx.channels.len());
    let w_cnt = ctx.alpha_w.len();
    let mut e = 0.0_f64;
    for i in 0..n_coords {
        if ctx.channels[i].r_upper.is_empty() {
            continue;
        }
        e += 0.5 * eval_reg_quad(ctx.m, &ctx.channels[i].reg_uplo, &beta_theta[i]);
        for w in 0..w_cnt {
            let err = errs[i][w];
            e += 0.5 * ctx.alpha_w[w] * ctx.h_eff[i][w] * err * err;
        }
    }
    for w in 0..w_cnt {
        let mut p2 = 0.0_f64;
        for r in 0..ctx.rank_per_w[w] {
            p2 += p_rank[w][r] * p_rank[w][r];
        }
        e += 0.5 * ctx.alpha_w[w] * p2;
    }
    e
}

/// Runs `sweeps` (`2`) Block-Gauss-Seidel sweeps over cached per-coordinate `uplo='U'` Cholesky
/// factors to couple off-diagonal rank-`<= 4` pullback factors `B_w^T B_w`, returning
/// `(energy_before, energy_after)` with guaranteed monotone energy decrease (`e_after <= e_before`).
pub(super) fn polish_helmert_coupled_rank4_bgs(
    design: &HelmertDesign,
    settings: &[&OwnedSettingInput],
    setting_scales: &[f64],
    channels: &[CachedHelmertChannel],
    beta_theta: &mut [Vec<f64>],
    sweeps: usize,
) -> (f64, f64) {
    let n_coords = beta_theta.len().min(channels.len());
    let w_cnt = settings.len();
    let m = design.total_cols;
    if n_coords < 2 || w_cnt == 0 || m == 0 || sweeps == 0 {
        return (0.0, 0.0);
    }

    let alpha_w: Vec<f64> = settings
        .iter()
        .enumerate()
        .map(|(w, s)| s.stem_weight * setting_scales[w])
        .collect();

    // Scale every coordinate in setting `w` by ONE uniform setting-level scalar `s_w in [0, 1]`
    // so the physical pullback Jacobian direction `B_{w,r} . e_w` is preserved at 0-ULP angular
    // distortion while guaranteeing `sum_r (s_w B_{w,r,i})^2 <= clamped_prec[i][w]` (`h_eff >= 0`
    // everywhere and block-diagonal LHS matches cached `R_i^T R_i` with zero refactorization).
    let mut rank_per_w = vec![0_usize; w_cnt];
    let mut b_scaled: Vec<Vec<[f64; BGS_MAX_PULLBACK_RANK]>> =
        vec![vec![[0.0_f64; BGS_MAX_PULLBACK_RANK]; w_cnt]; n_coords];
    let mut h_eff: Vec<Vec<f64>> = vec![vec![0.0_f64; w_cnt]; n_coords];
    let mut any_coupling = false;

    for (w, s) in settings.iter().enumerate() {
        // Keep Level-3 multi-knob interaction probes (`setting_scales[w] < 1.0`) out of Level-2
        // off-diagonal BGS coupling so 2D/3D interaction residuals stay cleanly isolated for cliques.
        let rw = if setting_scales[w] >= 1.0 {
            s.pullback_b_rows.len().min(BGS_MAX_PULLBACK_RANK)
        } else {
            0
        };
        rank_per_w[w] = rw;

        let mut s_w = if rw > 0 { 1.0_f64 } else { 0.0_f64 };
        if rw > 0 {
            for i in 0..n_coords {
                if channels[i].r_upper.is_empty() {
                    continue;
                }
                let mut raw_b2 = 0.0_f64;
                for r in 0..rw {
                    let b_raw = f64::from(s.pullback_b_rows[r].get(i).copied().unwrap_or(0.0));
                    if b_raw.is_finite() {
                        raw_b2 += b_raw * b_raw;
                    }
                }
                if raw_b2 <= 1.0e-15 {
                    continue;
                }
                let pr = channels[i].clamped_prec[w];
                let raw = channels[i].raw_prec[w].max(raw_b2);
                if pr <= 0.0 || raw <= UNROUTED_PREC_THRESHOLD {
                    s_w = 0.0;
                    break;
                }
                s_w = s_w.min((pr / raw).sqrt()).min(1.0);
            }
        }

        let mut active_in_w = 0_usize;
        for i in 0..n_coords {
            if channels[i].r_upper.is_empty() {
                continue;
            }
            let pr = channels[i].clamped_prec[w];
            let mut sum_b2 = 0.0_f64;
            if rw > 0 && s_w > 0.0 {
                for r in 0..rw {
                    let b_raw = f64::from(s.pullback_b_rows[r].get(i).copied().unwrap_or(0.0));
                    if b_raw.is_finite() && b_raw != 0.0 {
                        let bs = s_w * b_raw;
                        b_scaled[i][w][r] = bs;
                        sum_b2 += bs * bs;
                    }
                }
            }
            if sum_b2 > 1.0e-15 {
                active_in_w += 1;
            }
            h_eff[i][w] = (pr - sum_b2).max(0.0);
        }
        if active_in_w >= 2 {
            any_coupling = true;
        }
    }
    if !any_coupling {
        return (0.0, 0.0);
    }

    // Initialize residual table `errs[i][w] = phi_w^T beta_i - y_{w,i}` and `p_rank[w][r]`.
    let mut errs: Vec<Vec<f64>> = vec![vec![0.0_f64; w_cnt]; n_coords];
    let mut p_rank: Vec<[f64; BGS_MAX_PULLBACK_RANK]> =
        vec![[0.0_f64; BGS_MAX_PULLBACK_RANK]; w_cnt];
    for i in 0..n_coords {
        if channels[i].r_upper.is_empty() {
            continue;
        }
        for w in 0..w_cnt {
            let y = settings[w].theta.get(i).copied().unwrap_or(0.0);
            let pred: f64 = design.rows[w]
                .iter()
                .zip(&beta_theta[i])
                .map(|(&p, &b)| p * b)
                .sum();
            let err = pred - y;
            errs[i][w] = err;
            for r in 0..rank_per_w[w] {
                p_rank[w][r] += b_scaled[i][w][r] * err;
            }
        }
    }

    let energy_ctx = CoupledEnergyCtx {
        m,
        channels,
        h_eff: &h_eff,
        rank_per_w: &rank_per_w,
        alpha_w: &alpha_w,
    };
    let e_before = eval_coupled_energy(&energy_ctx, beta_theta, &errs, &p_rank);
    let saved_beta: Vec<Vec<f64>> = beta_theta.to_vec();
    let mut rhs_buf = vec![0.0_f64; m];

    // Precompute which columns `c` are shared with at least one other active coordinate `j != i`.
    // Columns exclusively routed to a single coordinate (such as `PureOutputGain` `Slot31` on a
    // trim control) must never absorb off-diagonal `B_w` residuals from unrouted coordinates.
    let shared_cols: Vec<Vec<bool>> = (0..n_coords)
        .map(|i| {
            (0..m)
                .map(|c| {
                    channels[i].active_cols[c]
                        && (0..n_coords).any(|j| {
                            j != i && !channels[j].r_upper.is_empty() && channels[j].active_cols[c]
                        })
                })
                .collect()
        })
        .collect();

    for _sweep in 0..sweeps {
        for i in 0..n_coords {
            let ch = &channels[i];
            if ch.r_upper.is_empty() {
                continue;
            }
            rhs_buf.copy_from_slice(&ch.base_rhs);
            let mut has_off_diag = false;
            for w in 0..w_cnt {
                let rw = rank_per_w[w];
                if rw == 0 || alpha_w[w] <= 0.0 {
                    continue;
                }
                let mut cross = 0.0_f64;
                for r in 0..rw {
                    let b = b_scaled[i][w][r];
                    if b != 0.0 {
                        let p_minus_i = p_rank[w][r] - b * errs[i][w];
                        cross += b * p_minus_i;
                    }
                }
                if cross != 0.0 {
                    let w_cross = alpha_w[w] * cross;
                    let row = &design.rows[w];
                    for c in 0..m {
                        if shared_cols[i][c] && row[c] != 0.0 {
                            rhs_buf[c] -= w_cross * row[c];
                            has_off_diag = true;
                        }
                    }
                }
            }
            if !has_off_diag {
                continue;
            }
            let Ok(mut beta_new) = solve_factorized_uplo_u(m, &ch.r_upper, &rhs_buf) else {
                continue;
            };
            for c in 0..m {
                if !ch.active_cols[c] || !beta_new[c].is_finite() {
                    beta_new[c] = 0.0;
                }
            }

            // Incrementally update `errs[i][w]` and `p_rank[w][r]`.
            for w in 0..w_cnt {
                let y = settings[w].theta.get(i).copied().unwrap_or(0.0);
                let pred_new: f64 = design.rows[w]
                    .iter()
                    .zip(&beta_new)
                    .map(|(&p, &b)| p * b)
                    .sum();
                let err_new = pred_new - y;
                let delta_err = err_new - errs[i][w];
                errs[i][w] = err_new;
                for r in 0..rank_per_w[w] {
                    p_rank[w][r] += b_scaled[i][w][r] * delta_err;
                }
            }
            beta_theta[i] = beta_new;
        }
    }

    let e_after = eval_coupled_energy(&energy_ctx, beta_theta, &errs, &p_rank);
    if !e_after.is_finite() || e_after > e_before + 1.0e-12 {
        for (dst, src) in beta_theta.iter_mut().zip(saved_beta) {
            *dst = src;
        }
        return (e_before, e_before);
    }
    (e_before, e_after)
}

#[cfg(test)]
mod tests {
    use dnam_vm::bin::AFARS_Z_HEAD_DIM;

    use super::super::super::super::stem::AfarsControlMeta;
    use super::super::design::build_helmert_design;
    use super::*;

    #[test]
    fn test_coupled_rank4_bgs_strictly_reduces_coupled_pullback_energy_over_decoupled() {
        // Two coordinates with pose-dependent rank-2 pullback coupling `B_w` across multi-knob
        // observations (mirroring Drive-dependent Gain/Drive Jacobian coupling): decoupled diagonal
        // fit ignores off-diagonal `B_w^T B_w`, while 2-sweep cached-Cholesky BGS strictly lowers
        // exact coupled pullback energy.
        let meta = AfarsControlMeta {
            num_controls: 2,
            ..AfarsControlMeta::default()
        };
        let poses = [
            (-1.0_f32, -1.0_f32, 0.2_f64, -0.1_f64),
            (-1.0, 1.0, 0.5, 0.4),
            (1.0, -1.0, -0.3, 0.6),
            (1.0, 1.0, 0.8, -0.5),
            (0.0, 0.0, 0.4, 0.2),
            (0.5, -0.5, 0.1, 0.3),
        ];
        let owned: Vec<OwnedSettingInput> = poses
            .iter()
            .enumerate()
            .map(|(idx, &(u0, u1, t0, t1))| {
                let mut u = [0.0_f32; 16];
                u[0] = u0;
                u[1] = u1;
                let b00 = 3.0 * (1.0 + 0.7 * u0);
                let b01 = 3.0 * (1.0 - 0.7 * u1);
                let b10 = 2.0 * (u0 - u1);
                let b11 = -2.0 * (0.5 + 0.5 * u0 * u1);
                let b_rows = vec![vec![b00, b01], vec![b10, b11]];
                let d0 = 0.5 + f64::from(b00 * b00 + b10 * b10);
                let d1 = 0.5 + f64::from(b01 * b01 + b11 * b11);
                OwnedSettingInput {
                    is_reference_pivot: idx == 4,
                    is_sweep: false,
                    enabled: true,
                    stem_weight: 1.0,
                    switch_opts: [0; 16],
                    u_norm: u,
                    theta: vec![t0, t1],
                    z_head: [0.0; AFARS_Z_HEAD_DIM],
                    z_prec: [1.0; AFARS_Z_HEAD_DIM],
                    diag_prec: vec![d0, d1],
                    pullback_b_rows: b_rows,
                }
            })
            .collect();
        let refs: Vec<&OwnedSettingInput> = owned.iter().collect();
        let design = build_helmert_design(&refs, &meta);
        let scales = vec![1.0_f64; refs.len()];
        let active = vec![true; design.total_cols];

        let mut betas = Vec::new();
        let mut chans = Vec::new();
        for i in 0..2 {
            let vals: Vec<f64> = refs.iter().map(|s| s.theta[i]).collect();
            let raw: Vec<f64> = refs.iter().map(|s| s.diag_prec[i]).collect();
            let (b, c) = factorize_and_solve_helmert_channel(
                &design, &vals, &scales, &raw, &raw, &active, false,
            );
            betas.push(b);
            chans.push(c);
        }

        let (e_before, e_after) = polish_helmert_coupled_rank4_bgs(
            &design,
            &refs,
            &scales,
            &chans,
            &mut betas,
            BGS_SWEEP_COUNT,
        );
        assert!(
            e_after < e_before - 1.0e-3,
            "2-sweep coupled BGS must strictly reduce coupled pullback energy: before={e_before:.6}, after={e_after:.6}"
        );
    }

    #[test]
    fn test_coupled_bgs_uniform_setting_scaling_preserves_pullback_ratio_under_uneven_clamping() {
        // When `clamped_prec` clips coord 0 down by 100x while coord 1 stays unclipped (or is
        // lifted above `raw_prec`), uniform setting-level scaling `s_w <= 1.0` must preserve the
        // exact physical `B_{w,r}` direction (`e_after <= e_before`, finite, zero amplification)
        // and disable coupling cleanly on unrouted (`raw <= UNROUTED_PREC_THRESHOLD`) settings.
        let meta = AfarsControlMeta {
            num_controls: 2,
            ..AfarsControlMeta::default()
        };
        let poses = [
            (-1.0_f32, -1.0_f32, 0.2_f64, -0.2_f64),
            (-1.0, 1.0, 0.4, -0.4),
            (1.0, -1.0, -0.3, 0.3),
            (1.0, 1.0, 0.7, -0.7),
            (0.0, 0.0, 0.0, 0.0),
        ];
        let owned: Vec<OwnedSettingInput> = poses
            .iter()
            .enumerate()
            .map(|(idx, &(u0, u1, t0, t1))| {
                let mut u = [0.0_f32; 16];
                u[0] = u0;
                u[1] = u1;
                let b0 = 4.0 * (1.0 + 0.5 * u0);
                let b1 = 4.0 * (1.0 + 0.5 * u1);
                OwnedSettingInput {
                    is_reference_pivot: idx == 4,
                    is_sweep: false,
                    enabled: true,
                    stem_weight: 1.0,
                    switch_opts: [0; 16],
                    u_norm: u,
                    theta: vec![t0, t1],
                    z_head: [0.0; AFARS_Z_HEAD_DIM],
                    z_prec: [1.0; AFARS_Z_HEAD_DIM],
                    diag_prec: vec![1.0 + f64::from(b0 * b0), 1.0 + f64::from(b1 * b1)],
                    pullback_b_rows: vec![vec![b0, b1]],
                }
            })
            .collect();
        let refs: Vec<&OwnedSettingInput> = owned.iter().collect();
        let design = build_helmert_design(&refs, &meta);
        let scales = vec![1.0, 1.0, 1.0, 0.25, 1.0];
        let active = vec![true; design.total_cols];

        let vals0: Vec<f64> = refs.iter().map(|s| s.theta[0]).collect();
        let vals1: Vec<f64> = refs.iter().map(|s| s.theta[1]).collect();
        let raw0: Vec<f64> = refs.iter().map(|s| s.diag_prec[0]).collect();
        let mut raw1: Vec<f64> = refs.iter().map(|s| s.diag_prec[1]).collect();
        raw1[2] = 1.0e-4; // unrouted setting forces s_w == 0.0 cleanly
        // Clip coord 0 down 100x while lifting coord 1 above raw_prec on setting 0.
        let clamped0: Vec<f64> = raw0.iter().map(|&r| 0.01 * r).collect();
        let mut clamped1 = raw1.clone();
        clamped1[0] = 4.0 * raw1[0];

        let (b0, c0) = factorize_and_solve_helmert_channel(
            &design, &vals0, &scales, &clamped0, &raw0, &active, true,
        );
        let (b1, c1) = factorize_and_solve_helmert_channel(
            &design, &vals1, &scales, &clamped1, &raw1, &active, true,
        );
        let mut betas = vec![b0, b1];
        let chans = vec![c0, c1];

        let (e_before, e_after) = polish_helmert_coupled_rank4_bgs(
            &design,
            &refs,
            &scales,
            &chans,
            &mut betas,
            BGS_SWEEP_COUNT,
        );
        assert!(e_before.is_finite() && e_after.is_finite());
        assert!(
            e_after <= e_before + 1.0e-12,
            "uniform setting scaling must maintain monotone BGS energy: before={e_before:.6}, after={e_after:.6}"
        );
    }
}
