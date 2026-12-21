//! Core `6x6` asymmetric `uplo='U'` Cholesky log-knee VCA solver for series `Dynamic-VarPro`
//! (`ADR-0030`, `ref[train.pipeline.backbone-trajectory-opt]`,
//! `ref[dsp.op-n.core.matryoshka-blocks]`).

use dnam_kernels::{LOG_VCA_MAX_ENV, LOG_VCA_MIN_C_KNEE};

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::gate::{RmsWindowFrames, quantile_sorted, trace_series_asym_envelopes_at_centers};
use super::{
    DYNAMIC_VARPRO_ACTIVE_QUANTILE_MARGIN_OCT, DYNAMIC_VARPRO_GATE_MAX_PEAK_OCT,
    DYNAMIC_VARPRO_SERIES_TAU_ATK_S, DYNAMIC_VARPRO_SERIES_TAU_REL_S, DYNAMIC_VARPRO_SERIES_TAU_S,
    DYNAMIC_VARPRO_THETA_QUANTILES,
};
use crate::solver::booster::seeding::stagger_d::STAGGERED_D_DEFAULT_KNEE;

#[derive(Clone, Copy, Debug)]
pub(super) struct SeriesCellVcaFit {
    pub(super) tau_atk_s: [f64; 4],
    pub(super) tau_rel_s: [f64; 4],
    pub(super) theta: [f64; 4],
    pub(super) c_knee: [f64; 4],
    pub(super) l_scale: [f64; 4],
    pub(super) slope: [f64; 4],
    pub(super) b_makeup: [f64; 4],
    pub(super) psi_95: [f64; 4],
    pub(super) asymmetry_coeff: f64,
    pub(super) sse: f64,
}

type PsiColumnsOut = ([f64; 4], [f64; 4], [f64; 4], [Vec<f64>; 4], [f64; 4]);

fn build_psi_columns(envs: &[Vec<f64>; 4], m: usize) -> PsiColumnsOut {
    let mut theta = [0.0_f64; 4];
    let mut c_knee = [STAGGERED_D_DEFAULT_KNEE; 4];
    let mut l_scale = [0.0_f64; 4];
    let mut psi = [
        vec![0.0_f64; m],
        vec![0.0_f64; m],
        vec![0.0_f64; m],
        vec![0.0_f64; m],
    ];
    let mut psi_95 = [0.0_f64; 4];
    let min_ck = f64::from(LOG_VCA_MIN_C_KNEE);
    let max_env = f64::from(LOG_VCA_MAX_ENV);

    for c in 0..4 {
        let mut sorted = envs[c].clone();
        sorted.sort_by(f64::total_cmp);
        let th = quantile_sorted(&sorted, DYNAMIC_VARPRO_THETA_QUANTILES[c]).clamp(0.0, max_env);
        let e_p90 = quantile_sorted(&sorted, 0.90).clamp(0.0, max_env);
        let ck = (0.15 * e_p90).clamp(min_ck, STAGGERED_D_DEFAULT_KNEE);
        let max_ls =
            ((e_p90 - th).max(0.0) + ck).log2() - DYNAMIC_VARPRO_ACTIVE_QUANTILE_MARGIN_OCT;
        let ls = ck.log2().min(max_ls).clamp(-16.0, 16.0);
        theta[c] = th;
        c_knee[c] = ck;
        l_scale[c] = ls;

        for i in 0..m {
            let ex = (envs[c][i] - th).max(0.0) + ck;
            psi[c][i] = (ex.log2() - ls).max(0.0);
        }
        let mut p_sort = psi[c].clone();
        p_sort.sort_by(f64::total_cmp);
        psi_95[c] = quantile_sorted(&p_sort, 0.95);
    }
    (theta, c_knee, l_scale, psi, psi_95)
}

fn solve_5x5_given_envs(
    envs: &[Vec<f64>; 4],
    frames: &RmsWindowFrames,
    tau_atk_s: [f64; 4],
    tau_rel_s: [f64; 4],
    asymmetry_coeff: f64,
) -> Option<SeriesCellVcaFit> {
    let m = frames.centers.len();
    let (theta, c_knee, l_scale, psi, psi_95) = build_psi_columns(envs, m);
    let mut gram_full = [[0.0_f64; 5]; 5];
    let mut rhs_full = [0.0_f64; 5];
    for i in 0..m {
        let row = [1.0, -psi[0][i], -psi[1][i], -psi[2][i], -psi[3][i]];
        let y = frames.dg_oct[i];
        for c in 0..5 {
            rhs_full[c] += row[c] * y;
            for r in 0..=c {
                gram_full[r][c] += row[r] * row[c];
            }
        }
    }
    for r in 0..5 {
        for c in 0..r {
            gram_full[r][c] = gram_full[c][r];
        }
    }
    let mut dmax = 0.0_f64;
    for c in 0..5 {
        dmax = dmax.max(gram_full[c][c]);
    }
    let slope_ridge = (dmax * 1.0e-3).max(1.0e-6);

    // Sign-consistent active-set solve (`s_c >= 0` compression vs `s_c <= 0` downward gating)
    // eliminates opposing collinear VCA cancellation across staggered asymmetric timescales.
    let mut best_fit: Option<SeriesCellVcaFit> = None;
    for &sign in &[1.0_f64, -1.0_f64] {
        for mask in 1_usize..16 {
            let mut active = [0_usize; 5];
            active[0] = 0;
            let mut dim = 1_usize;
            for c in 0..4 {
                if (mask & (1 << c)) != 0 {
                    active[dim] = c + 1;
                    dim += 1;
                }
            }
            let mut g_sub = vec![0.0_f64; uplo_u_packed_len(dim)];
            let mut b_sub = vec![0.0_f64; dim];
            for ci in 0..dim {
                let col_i = active[ci];
                b_sub[ci] = rhs_full[col_i];
                let off = uplo_u_index(0, ci);
                for ri in 0..=ci {
                    let mut v = gram_full[active[ri]][col_i];
                    if ri == ci && col_i > 0 {
                        v += slope_ridge;
                    }
                    g_sub[off + ri] = v;
                }
            }
            let Ok(sol) = solve_uplo_u_cholesky(&g_sub, &b_sub, 1.0e-10) else {
                continue;
            };
            let mut feasible = true;
            let mut slope = [0.0_f64; 4];
            for k in 1..dim {
                let sc = sol[k];
                if sign * sc < -1.0e-12 {
                    feasible = false;
                    break;
                }
                slope[active[k] - 1] = (sign * sc.abs()).clamp(-3.0, 3.0);
            }
            if !feasible {
                continue;
            }
            let b_tot = sol[0].clamp(-16.0, 12.0);
            let mut b_makeup = [0.0_f64; 4];
            if sign < 0.0 {
                // Distribute downward-gate makeup proportionally to each active cell's
                // `|slope[c]| * psi_95[c]` so dormant cells stay at 0 dB and active gate cells
                // honor the per-cell `+1.5 dB` (`0.25 oct`) peak clamp without distorting `b_tot`.
                let mut w_sum = 0.0_f64;
                let mut w = [0.0_f64; 4];
                for c in 0..4 {
                    w[c] = slope[c].abs() * psi_95[c].max(1.0e-3);
                    w_sum += w[c];
                }
                for c in 0..4 {
                    let frac = if w_sum > 1.0e-12 { w[c] / w_sum } else { 0.25 };
                    let mut bc = b_tot * frac;
                    if slope[c] < 0.0 {
                        let max_gate_b = DYNAMIC_VARPRO_GATE_MAX_PEAK_OCT + slope[c] * psi_95[c];
                        bc = bc.min(max_gate_b);
                    }
                    b_makeup[c] = bc.clamp(-5.0, 4.0);
                }
            } else {
                for c in 0..4 {
                    b_makeup[c] = (b_tot * 0.25).clamp(-5.0, 4.0);
                }
            }
            let mut sse = 0.0_f64;
            for i in 0..m {
                let mut pred = 0.0_f64;
                for c in 0..4 {
                    pred += (b_makeup[c] - slope[c] * psi[c][i]).clamp(-5.0, 4.0);
                }
                let err = pred - frames.dg_oct[i];
                sse += err * err;
            }
            if best_fit.as_ref().is_none_or(|prev| sse < prev.sse) {
                best_fit = Some(SeriesCellVcaFit {
                    tau_atk_s,
                    tau_rel_s,
                    theta,
                    c_knee,
                    l_scale,
                    slope,
                    b_makeup,
                    psi_95,
                    asymmetry_coeff,
                    sse,
                });
            }
        }
    }
    best_fit
}

/// Solves the `6x6` `uplo='U'` asymmetric log2-envelope Cholesky system across staggered
/// `[1.5/40, 5/150, 12/400, 30/1500] ms` attack/release cells `D_0 -> D_1 -> D_2 -> D_3` plus
/// the `6th` attack/release asymmetry contrast column (`psi_asym_0 - psi_sym_fast`), refining the
/// release-to-attack ratio while enforcing `tau_rel >= max(tau_sym, tau_atk)`, the active-quantile
/// `l_scale` guard, and the downward-gate peak-boost clamp (`b_c <= 0.25 + s_c * psi_95`).
pub(super) fn solve_series_6x6_log_vca(
    env_sig: &[f64],
    frames: &RmsWindowFrames,
    sr: f64,
) -> Option<SeriesCellVcaFit> {
    let m = frames.centers.len();
    if m < 6 {
        return None;
    }
    let tau_atk = DYNAMIC_VARPRO_SERIES_TAU_ATK_S;
    let tau_rel_nom = DYNAMIC_VARPRO_SERIES_TAU_REL_S;
    let (envs_nom, env_fast) =
        trace_series_asym_envelopes_at_centers(env_sig, sr, tau_atk, tau_rel_nom, &frames.centers);
    let (theta, c_knee, l_scale, psi, _) = build_psi_columns(&envs_nom, m);

    let mut psi_asym_diff = vec![0.0_f64; m];
    for i in 0..m {
        let ex_f = (env_fast[i] - theta[0]).max(0.0) + c_knee[0];
        let psi_f = (ex_f.log2() - l_scale[0]).max(0.0);
        psi_asym_diff[i] = psi[0][i] - psi_f;
    }

    let mut gram6 = vec![0.0_f64; uplo_u_packed_len(6)];
    let mut rhs6 = [0.0_f64; 6];
    for i in 0..m {
        let row = [
            1.0,
            -psi[0][i],
            -psi[1][i],
            -psi[2][i],
            -psi[3][i],
            -psi_asym_diff[i],
        ];
        let y = frames.dg_oct[i];
        for c in 0..6 {
            rhs6[c] += row[c] * y;
            let off = uplo_u_index(0, c);
            for r in 0..=c {
                gram6[off + r] += row[r] * row[c];
            }
        }
    }
    let mut dmax = 0.0_f64;
    for c in 0..6 {
        dmax = dmax.max(gram6[uplo_u_index(c, c)]);
    }
    let ridge = (dmax * 1.0e-3).max(1.0e-6);
    for c in 1..6 {
        gram6[uplo_u_index(c, c)] += ridge;
    }
    let sol6 = solve_uplo_u_cholesky(&gram6, &rhs6, 1.0e-10).ok()?;
    let asym_coeff = sol6[5].clamp(-3.0, 3.0);
    let slope_norm = (1..5).map(|k| sol6[k].abs()).sum::<f64>().max(0.10);
    let asym_delta = (asym_coeff / slope_norm).clamp(-1.0, 1.0);

    let nom_fit = solve_5x5_given_envs(&envs_nom, frames, tau_atk, tau_rel_nom, asym_coeff)?;
    if asym_delta.abs() < 0.08 {
        return Some(nom_fit);
    }

    let rel_scale = 2.0_f64.powf(1.5 * asym_delta).clamp(0.25, 2.5);
    let mut tau_rel_ref = tau_rel_nom;
    for c in 0..4 {
        let floor_s = DYNAMIC_VARPRO_SERIES_TAU_S[c].max(tau_atk[c] * 1.5);
        tau_rel_ref[c] = (tau_rel_nom[c] * rel_scale).clamp(floor_s, tau_rel_nom[c] * 2.5);
    }
    let (envs_ref, _) =
        trace_series_asym_envelopes_at_centers(env_sig, sr, tau_atk, tau_rel_ref, &frames.centers);
    if let Some(ref_fit) = solve_5x5_given_envs(&envs_ref, frames, tau_atk, tau_rel_ref, asym_coeff)
        && ref_fit.sse < nom_fit.sse
    {
        return Some(ref_fit);
    }
    Some(nom_fit)
}
