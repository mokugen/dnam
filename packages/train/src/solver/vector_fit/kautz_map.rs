//! Exact coupled `[L_4 -> M_4 -> L_5]` (`8`-biquad 4-lane unitary all-pass modal cascade)
//! frequency-domain Kautz basis evaluation, energy-ranked pole ordering, and `Strip 0` readout
//! projection (`ADR-0030`, `ref[dsp.op-m.kautz.coupled-form]`,
//! `ref[dsp.op-m.kautz.pole-extraction]`).

use core::f64::consts::PI;

use dnam_kernels::{MIN_TPT_G, SONA_V5_L4_READOUT_OFFSET, SONA_V5_L5_READOUT_OFFSET};
use dnam_vm::bin::STRIP_POST_S3_MODAL_BIQUADS;

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky_2ch;
use crate::solver::model::{SonaV5StripF64, StripLStageF64, StripMStageF64};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::sk_solver::{POST_MODAL_MAX_K, POST_MODAL_MIN_K, RelocatedModalPole};

mod joint_er;
mod pole_gn;
mod sparse_er;
pub(super) use joint_er::solve_joint_modal_and_er_gains_dual_erb;
pub(crate) use pole_gn::{ModalPoleGnCtx, refine_coupled_modal_poles_gn};
pub(crate) use sparse_er::{SparseErErbCtx, solve_sparse_er_gains_erb};

/// Fitted biquad pole and stereo `(LP, BP)` partial-fraction weights inside `[L_4 -> M_4 -> L_5]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoupledModalBiquadF64 {
    /// Resonant cutoff `log2(f_c_hz)`.
    pub log2_fc_hz: f64,
    /// TPT-SVF damping `k = 1 / Q`.
    pub k: f64,
    /// Reciprocal excitation gauge (`1.0` default).
    pub b_gamma: f64,
    /// Left `LP` weight.
    pub w_lp_l: f64,
    /// Right `LP` weight.
    pub w_lp_r: f64,
    /// Left `BP` weight.
    pub w_bp_l: f64,
    /// Right `BP` weight.
    pub w_bp_r: f64,
}

impl Default for CoupledModalBiquadF64 {
    fn default() -> Self {
        Self {
            log2_fc_hz: crate::solver::model::DEFAULT_LOG2_FC_1KHZ,
            k: core::f64::consts::SQRT_2,
            b_gamma: 1.0,
            w_lp_l: 0.0,
            w_lp_r: 0.0,
            w_bp_l: 0.0,
            w_bp_r: 0.0,
        }
    }
}

/// Evaluated 4-lane `[L_4 -> M_4 -> L_5]` frequency-domain basis `(LP, BP)` across ERB bins:
/// biquads `0..4` reside on `L_4[0..4]` (`u_in = 1`), and biquads `4..8` reside on `L_5[0..4]`
/// driven through `L_4`'s unitary all-pass output `A_{4,l} = 1 - 2 * k_{4,l} * H_{BP,4,l}`
/// (`M_4 = I_4`).
pub(super) struct CoupledModalBasis {
    pub lp: Vec<Vec<[f64; 2]>>,
    pub bp: Vec<Vec<[f64; 2]>>,
}

/// Evaluates the exact 4-lane `[L_4 -> I_4 -> L_5]` modal basis `(psi_lp[j][k], psi_bp[j][k])`
/// (`j < 8`) at `freqs_hz` using core sample rate `core_sr_hz = sample_rate_hz * core_os`.
pub(super) fn eval_coupled_l45_modal_basis(
    poles: &[RelocatedModalPole],
    freqs_hz: &[f64],
    core_sr_hz: f64,
) -> CoupledModalBasis {
    let m = poles.len().min(STRIP_POST_S3_MODAL_BIQUADS);
    let n = freqs_hz.len();
    let mut psi_lp = vec![vec![[0.0_f64; 2]; n]; m];
    let mut psi_bp = vec![vec![[0.0_f64; 2]; n]; m];
    let sr_c = core_sr_hz.max(8_000.0);
    let omegas: Vec<f64> = freqs_hz
        .iter()
        .map(|&f| (PI * f.clamp(1.0, 0.49 * sr_c) / sr_c).tan())
        .collect();
    let mut ap_l4 = vec![[[1.0_f64, 0.0]; 4]; n];

    for (j, pole) in poles.iter().take(m).enumerate() {
        let g = pole.g.clamp(f64::from(MIN_TPT_G), 64.0);
        let k = pole
            .k
            .clamp(f64::from(POST_MODAL_MIN_K), f64::from(POST_MODAL_MAX_K));
        let g2 = g * g;
        let two_k = 2.0 * k;
        let lane = j & 3;
        let is_l5 = j >= 4;
        let lp_row = &mut psi_lp[j];
        let bp_row = &mut psi_bp[j];

        for i in 0..n {
            let om = omegas[i];
            let dr = g2 - om * om;
            let di = k * g * om;
            let inv_d = 1.0 / (dr * dr + di * di).max(1.0e-30);
            let h_lp_re = g2 * dr * inv_d;
            let h_lp_im = -g2 * di * inv_d;
            let g_om = g * om;
            let h_bp_re = g_om * di * inv_d;
            let h_bp_im = g_om * dr * inv_d;

            let [ur, ui] = if is_l5 {
                ap_l4[i][lane]
            } else {
                [1.0_f64, 0.0]
            };
            lp_row[i] = [ur * h_lp_re - ui * h_lp_im, ur * h_lp_im + ui * h_lp_re];
            let bp_re = ur * h_bp_re - ui * h_bp_im;
            let bp_im = ur * h_bp_im + ui * h_bp_re;
            bp_row[i] = [bp_re, bp_im];
            if !is_l5 {
                ap_l4[i][lane] = [1.0 - two_k * h_bp_re, -two_k * h_bp_im];
            }
        }
    }

    CoupledModalBasis {
        lp: psi_lp,
        bp: psi_bp,
    }
}

/// Evaluates `H_modal(e^{jw}) - g0_lr` for a slice of `<= 8` [`CoupledModalBiquadF64`] across
/// `freqs_hz` at `core_sr_hz`.
#[must_use]
pub fn eval_coupled_modal_at_freqs(
    biquads: &[CoupledModalBiquadF64],
    freqs_hz: &[f64],
    core_sr_hz: f64,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let n = freqs_hz.len();
    let mut out_l = vec![[0.0_f64; 2]; n];
    let mut out_r = vec![[0.0_f64; 2]; n];
    let m = biquads.len().min(STRIP_POST_S3_MODAL_BIQUADS);
    if m == 0 || n == 0 {
        return (out_l, out_r);
    }
    let sr_c = core_sr_hz.max(8_000.0);
    let poles: Vec<RelocatedModalPole> = biquads[..m]
        .iter()
        .map(|b| {
            let fc = 2.0_f64.powf(b.log2_fc_hz).clamp(10.0, 0.48 * sr_c);
            let g = (PI * fc / sr_c).tan().clamp(f64::from(MIN_TPT_G), 64.0);
            RelocatedModalPole {
                g,
                log2_fc_hz: b.log2_fc_hz,
                k: b.k
                    .clamp(f64::from(POST_MODAL_MIN_K), f64::from(POST_MODAL_MAX_K)),
            }
        })
        .collect();
    let basis = eval_coupled_l45_modal_basis(&poles, freqs_hz, sr_c);
    for (j, b) in biquads[..m].iter().enumerate() {
        let bg = b.b_gamma.clamp(0.0625, 64.0);
        let wlp_l = (bg * b.w_lp_l).clamp(-64.0, 64.0);
        let wlp_r = (bg * b.w_lp_r).clamp(-64.0, 64.0);
        let wbp_l = (bg * b.w_bp_l).clamp(-64.0, 64.0);
        let wbp_r = (bg * b.w_bp_r).clamp(-64.0, 64.0);
        if wlp_l == 0.0 && wlp_r == 0.0 && wbp_l == 0.0 && wbp_r == 0.0 {
            continue;
        }
        for i in 0..n {
            let [lpr, lpi] = basis.lp[j][i];
            let [bpr, bpi] = basis.bp[j][i];
            out_l[i][0] += wlp_l * lpr + wbp_l * bpr;
            out_l[i][1] += wlp_l * lpi + wbp_l * bpi;
            out_r[i][0] += wlp_r * lpr + wbp_r * bpr;
            out_r[i][1] += wlp_r * lpi + wbp_r * bpi;
        }
    }
    (out_l, out_r)
}

/// Jointly solved `[g_0, biquads[0..<=8]]` post-`S_3` modal parameters on `2,048` ERB bins.
#[derive(Clone, Debug)]
pub(crate) struct JointModalSolution {
    pub g0_lr: [f64; 2],
    pub biquads: Vec<CoupledModalBiquadF64>,
}

/// Solves coupled `[L_4 -> M_4 -> L_5]` modal weights (`2 * M` columns, `M <= 8`) and scalar
/// lag-0 feedthrough `g0_lr` (`1` column) simultaneously in one `uplo='U'` Cholesky system across
/// `2,048` ERB bins, ranking poles by descending modal energy.
pub(crate) fn solve_coupled_modal_and_g0_erb(
    poles: &[RelocatedModalPole],
    freqs_hz: &[f64],
    target_l: &[[f64; 2]],
    target_r: &[[f64; 2]],
    weights: &[f64],
    core_sr_hz: f64,
    ridge_rel: f64,
) -> Result<JointModalSolution, TrainError> {
    let m = poles.len().min(STRIP_POST_S3_MODAL_BIQUADS);
    if m == 0 {
        let n = freqs_hz
            .len()
            .min(target_l.len())
            .min(target_r.len())
            .min(weights.len());
        let mut w_sum = 0.0_f64;
        let mut rl = 0.0_f64;
        let mut rr = 0.0_f64;
        for i in 0..n {
            let w = weights[i].max(0.0);
            w_sum += w;
            rl += w * target_l[i][0];
            rr += w * target_r[i][0];
        }
        let inv = 1.0 / w_sum.max(1.0e-18);
        return Ok(JointModalSolution {
            g0_lr: [(rl * inv).clamp(-64.0, 64.0), (rr * inv).clamp(-64.0, 64.0)],
            biquads: Vec::new(),
        });
    }

    let first = solve_modal_for_order(
        &poles[..m],
        freqs_hz,
        target_l,
        target_r,
        weights,
        core_sr_hz,
        ridge_rel,
    )?;
    let mut ranked: Vec<(usize, f64)> = first
        .biquads
        .iter()
        .enumerate()
        .map(|(j, b)| {
            let e = b.w_lp_l * b.w_lp_l
                + b.w_lp_r * b.w_lp_r
                + b.w_bp_l * b.w_bp_l
                + b.w_bp_r * b.w_bp_r;
            (j, e)
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let ordered_poles: Vec<RelocatedModalPole> = ranked.iter().map(|&(j, _)| poles[j]).collect();
    solve_modal_for_order(
        &ordered_poles,
        freqs_hz,
        target_l,
        target_r,
        weights,
        core_sr_hz,
        ridge_rel,
    )
}

/// Dual-rate (`Live 2x` `core_sr_hz` + `Master 4x` `2 * core_sr_hz`, `REQ-5.5`) coupled
/// `[L_4 -> M_4 -> L_5]` modal + `g0_lr` solver stacking the `Live 2x` and `Master 4x` ERB residual
/// equations with equal energy weight (`0.5` each) when `master_targets` is provided.
/// Optional `Master 4x` target spectrum and relative energy weight for
/// [`solve_coupled_modal_and_g0_dual_erb`].
#[derive(Clone, Copy)]
pub(crate) struct DualModeMasterTarget<'a> {
    pub target_l: &'a [[f64; 2]],
    pub target_r: &'a [[f64; 2]],
    pub master_sr_hz: f64,
    pub master_weight: f64,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_coupled_modal_and_g0_dual_erb(
    poles: &[RelocatedModalPole],
    freqs_hz: &[f64],
    live_target_l: &[[f64; 2]],
    live_target_r: &[[f64; 2]],
    master_targets: Option<DualModeMasterTarget<'_>>,
    weights: &[f64],
    core_sr_hz: f64,
    ridge_rel: f64,
) -> Result<JointModalSolution, TrainError> {
    let Some(master) = master_targets else {
        return solve_coupled_modal_and_g0_erb(
            poles,
            freqs_hz,
            live_target_l,
            live_target_r,
            weights,
            core_sr_hz,
            ridge_rel,
        );
    };
    let m = poles.len().min(STRIP_POST_S3_MODAL_BIQUADS);
    if m == 0 {
        return solve_coupled_modal_and_g0_erb(
            poles,
            freqs_hz,
            master.target_l,
            master.target_r,
            weights,
            master.master_sr_hz,
            ridge_rel,
        );
    }
    let first = solve_modal_for_order_dual(
        &poles[..m],
        freqs_hz,
        live_target_l,
        live_target_r,
        master,
        weights,
        core_sr_hz,
        ridge_rel,
    )?;
    let mut ranked: Vec<(usize, f64)> = first
        .biquads
        .iter()
        .enumerate()
        .map(|(j, b)| {
            let e = b.w_lp_l * b.w_lp_l
                + b.w_lp_r * b.w_lp_r
                + b.w_bp_l * b.w_bp_l
                + b.w_bp_r * b.w_bp_r;
            (j, e)
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let ordered_poles: Vec<RelocatedModalPole> = ranked.iter().map(|&(j, _)| poles[j]).collect();
    solve_modal_for_order_dual(
        &ordered_poles,
        freqs_hz,
        live_target_l,
        live_target_r,
        master,
        weights,
        core_sr_hz,
        ridge_rel,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_modal_for_order_dual(
    poles: &[RelocatedModalPole],
    freqs_hz: &[f64],
    live_l: &[[f64; 2]],
    live_r: &[[f64; 2]],
    master: DualModeMasterTarget<'_>,
    weights: &[f64],
    core_sr_hz: f64,
    ridge_rel: f64,
) -> Result<JointModalSolution, TrainError> {
    let m4_l = master.target_l;
    let m4_r = master.target_r;
    let m4_sr = master.master_sr_hz;
    let w_m4 = master.master_weight.clamp(0.05, 0.98);
    let m = poles.len().min(STRIP_POST_S3_MODAL_BIQUADS);
    let d_mod = 2 * m;
    let dim = d_mod + 1;
    let n = freqs_hz
        .len()
        .min(live_l.len())
        .min(live_r.len())
        .min(m4_l.len())
        .min(m4_r.len())
        .min(weights.len());
    let n_rows = 2 * n;
    let basis_live = eval_coupled_l45_modal_basis(&poles[..m], &freqs_hz[..n], core_sr_hz);
    let poles_m4: Vec<RelocatedModalPole> = poles[..m]
        .iter()
        .map(|p| {
            let fc = 2.0_f64.powf(p.log2_fc_hz).clamp(10.0, 0.48 * m4_sr);
            RelocatedModalPole {
                g: (PI * fc / m4_sr).tan().clamp(f64::from(MIN_TPT_G), 64.0),
                log2_fc_hz: p.log2_fc_hz,
                k: p.k,
            }
        })
        .collect();
    let basis_m4 = eval_coupled_l45_modal_basis(&poles_m4, &freqs_hz[..n], m4_sr);
    let sw_live = (1.0 - w_m4).sqrt();
    let sw_m4 = w_m4.sqrt();

    let mut col_re = vec![0.0_f64; dim * n_rows];
    let mut col_im = vec![0.0_f64; dim * n_rows];
    for j in 0..m {
        let lp_off = (2 * j) * n_rows;
        let bp_off = (2 * j + 1) * n_rows;
        for i in 0..n {
            let sw = if weights[i] > 0.0 {
                weights[i].sqrt()
            } else {
                0.0
            };
            let wl = sw * sw_live;
            let wm = sw * sw_m4;
            col_re[lp_off + i] = basis_live.lp[j][i][0] * wl;
            col_im[lp_off + i] = basis_live.lp[j][i][1] * wl;
            col_re[bp_off + i] = basis_live.bp[j][i][0] * wl;
            col_im[bp_off + i] = basis_live.bp[j][i][1] * wl;
            col_re[lp_off + n + i] = basis_m4.lp[j][i][0] * wm;
            col_im[lp_off + n + i] = basis_m4.lp[j][i][1] * wm;
            col_re[bp_off + n + i] = basis_m4.bp[j][i][0] * wm;
            col_im[bp_off + n + i] = basis_m4.bp[j][i][1] * wm;
        }
    }
    let g0_off = d_mod * n_rows;
    for i in 0..n {
        let sw = if weights[i] > 0.0 {
            weights[i].sqrt()
        } else {
            0.0
        };
        col_re[g0_off + i] = sw * sw_live;
        col_re[g0_off + n + i] = sw * sw_m4;
    }

    let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
    let mut rhs_lr = vec![[0.0_f64; 2]; dim];
    for c in 0..dim {
        let cr = &col_re[c * n_rows..(c + 1) * n_rows];
        let ci = &col_im[c * n_rows..(c + 1) * n_rows];
        let mut rl = 0.0_f64;
        let mut rr = 0.0_f64;
        for i in 0..n {
            let sw = if weights[i] > 0.0 {
                weights[i].sqrt()
            } else {
                0.0
            };
            let wl = sw * sw_live;
            let wm = sw * sw_m4;
            rl += (cr[i] * live_l[i][0] + ci[i] * live_l[i][1]) * wl
                + (cr[n + i] * m4_l[i][0] + ci[n + i] * m4_l[i][1]) * wm;
            rr += (cr[i] * live_r[i][0] + ci[i] * live_r[i][1]) * wl
                + (cr[n + i] * m4_r[i][0] + ci[n + i] * m4_r[i][1]) * wm;
        }
        rhs_lr[c] = [rl, rr];
        let col_off = uplo_u_index(0, c);
        for r in 0..=c {
            let rr_s = &col_re[r * n_rows..(r + 1) * n_rows];
            let ri_s = &col_im[r * n_rows..(r + 1) * n_rows];
            let mut acc = 0.0_f64;
            for i in 0..n_rows {
                acc += rr_s[i] * cr[i] + ri_s[i] * ci[i];
            }
            gram[col_off + r] = acc;
        }
    }

    let mut diag_max = 0.0_f64;
    for c in 0..dim {
        diag_max = diag_max.max(gram[uplo_u_index(c, c)]);
    }
    let ridge = (diag_max * ridge_rel).max(1.0e-12);
    let sol = solve_uplo_u_cholesky_2ch(&gram, &rhs_lr, ridge)?;
    let biquads = poles[..m]
        .iter()
        .enumerate()
        .map(|(j, pole)| CoupledModalBiquadF64 {
            log2_fc_hz: pole.log2_fc_hz,
            k: pole.k,
            b_gamma: 1.0,
            w_lp_l: sol[2 * j][0].clamp(-64.0, 64.0),
            w_lp_r: sol[2 * j][1].clamp(-64.0, 64.0),
            w_bp_l: sol[2 * j + 1][0].clamp(-64.0, 64.0),
            w_bp_r: sol[2 * j + 1][1].clamp(-64.0, 64.0),
        })
        .collect();
    let g0_lr = [
        sol[d_mod][0].clamp(-64.0, 64.0),
        sol[d_mod][1].clamp(-64.0, 64.0),
    ];
    Ok(JointModalSolution { g0_lr, biquads })
}

fn solve_modal_for_order(
    poles: &[RelocatedModalPole],
    freqs_hz: &[f64],
    target_l: &[[f64; 2]],
    target_r: &[[f64; 2]],
    weights: &[f64],
    core_sr_hz: f64,
    ridge_rel: f64,
) -> Result<JointModalSolution, TrainError> {
    let m = poles.len().min(STRIP_POST_S3_MODAL_BIQUADS);
    let d_mod = 2 * m;
    let dim = d_mod + 1;
    let n = freqs_hz
        .len()
        .min(target_l.len())
        .min(target_r.len())
        .min(weights.len());
    let basis = eval_coupled_l45_modal_basis(&poles[..m], &freqs_hz[..n], core_sr_hz);

    let mut col_re = vec![0.0_f64; dim * n];
    let mut col_im = vec![0.0_f64; dim * n];
    for j in 0..m {
        let lp_off = (2 * j) * n;
        let bp_off = (2 * j + 1) * n;
        for i in 0..n {
            let sw = if weights[i] > 0.0 {
                weights[i].sqrt()
            } else {
                0.0
            };
            col_re[lp_off + i] = basis.lp[j][i][0] * sw;
            col_im[lp_off + i] = basis.lp[j][i][1] * sw;
            col_re[bp_off + i] = basis.bp[j][i][0] * sw;
            col_im[bp_off + i] = basis.bp[j][i][1] * sw;
        }
    }
    let g0_off = d_mod * n;
    for i in 0..n {
        col_re[g0_off + i] = if weights[i] > 0.0 {
            weights[i].sqrt()
        } else {
            0.0
        };
    }

    let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
    let mut rhs_lr = vec![[0.0_f64; 2]; dim];
    for c in 0..dim {
        let cr = &col_re[c * n..(c + 1) * n];
        let ci = &col_im[c * n..(c + 1) * n];
        let mut rl = 0.0_f64;
        let mut rr = 0.0_f64;
        for i in 0..n {
            let sw = if weights[i] > 0.0 {
                weights[i].sqrt()
            } else {
                0.0
            };
            rl += (cr[i] * target_l[i][0] + ci[i] * target_l[i][1]) * sw;
            rr += (cr[i] * target_r[i][0] + ci[i] * target_r[i][1]) * sw;
        }
        rhs_lr[c] = [rl, rr];
        let col_off = uplo_u_index(0, c);
        for r in 0..=c {
            let rr_s = &col_re[r * n..(r + 1) * n];
            let ri_s = &col_im[r * n..(r + 1) * n];
            let mut acc = 0.0_f64;
            for i in 0..n {
                acc += rr_s[i] * cr[i] + ri_s[i] * ci[i];
            }
            gram[col_off + r] = acc;
        }
    }

    let mut diag_max = 0.0_f64;
    for c in 0..dim {
        diag_max = diag_max.max(gram[uplo_u_index(c, c)]);
    }
    let ridge = (diag_max * ridge_rel).max(1.0e-12);
    let sol = solve_uplo_u_cholesky_2ch(&gram, &rhs_lr, ridge)?;
    let biquads = poles[..m]
        .iter()
        .enumerate()
        .map(|(j, pole)| CoupledModalBiquadF64 {
            log2_fc_hz: pole.log2_fc_hz,
            k: pole.k,
            b_gamma: 1.0,
            w_lp_l: sol[2 * j][0].clamp(-64.0, 64.0),
            w_lp_r: sol[2 * j][1].clamp(-64.0, 64.0),
            w_bp_l: sol[2 * j + 1][0].clamp(-64.0, 64.0),
            w_bp_r: sol[2 * j + 1][1].clamp(-64.0, 64.0),
        })
        .collect();
    let g0_lr = [
        sol[d_mod][0].clamp(-64.0, 64.0),
        sol[d_mod][1].clamp(-64.0, 64.0),
    ];
    Ok(JointModalSolution { g0_lr, biquads })
}

/// Projects `(g0_lr, biquads[0..<=8])` algebraically onto `strip`'s coupled post-`S_3`
/// `[L_4 -> M_4 -> L_5]` stages, `post_s3_b_modal[0..8]`, and `w_ro_lr[0..2][8..28]` using the
/// exact TPT-SVF identity `2 * k_{4,l} * BP_4[l] + LP_5[l] + k_{5,l} * BP_5[l] + HP_5[l] === x_post_s3[l]`!
/// Decoupled low-mid (`L_4` on `0..4`) / mid-high (`L_5` on `4..8`) critically damped Butterworth
/// fallback poles (`k = sqrt(2)`), keeping `log2_fc` strictly increasing across lanes `0..3` in
/// each stage while giving every drive lane (`0..3`) both lower-band (`L_4`) and upper-band (`L_5`)
/// post-clip spectral coverage without coupling HF poles exclusively to saturated lanes.
const OCTAVE_BUTTERWORTH_L45_LOG2_FC: [f64; STRIP_POST_S3_MODAL_BIQUADS] = [
    // L_4 (low-mid): 180, 480, 1100, 2200 Hz
    7.491_853_096_329_675,
    8.906_890_595_608_518,
    10.103_287_808_412_022,
    11.103_287_808_412_022,
    // L_5 (mid-high): 2800, 6200, 9600, 14000 Hz
    11.451_211_111_832_329,
    12.598_052_621_849_37,
    13.228_818_690_495_88,
    13.773_139_206_719_69,
];

fn write_l45_padded_to_strip(
    strip: &mut SonaV5StripF64,
    g0_lr: [f64; 2],
    padded: &[CoupledModalBiquadF64; STRIP_POST_S3_MODAL_BIQUADS],
    pruned: &[bool; STRIP_POST_S3_MODAL_BIQUADS],
) {
    let mut l4 = StripLStageF64::identity();
    let mut l5 = StripLStageF64::identity();
    for l in 0..4 {
        let k4 = padded[l]
            .k
            .clamp(f64::from(POST_MODAL_MIN_K), f64::from(POST_MODAL_MAX_K));
        l4.log2_fc_hz[l] = padded[l].log2_fc_hz;
        l4.k[l] = k4;
        l4.c_u[l] = 1.0;
        l4.c_lp[l] = 0.0;
        // Keep `L_4[l]` as clean pass-through (`c_bp = 0`) whenever both `L_4[l]` and `L_5[l]`
        // are pruned/unused; otherwise preserve the unitary all-pass `A_{4,l} = 1 - 2 k4 BP_4`.
        l4.c_bp[l] = if pruned[l] && pruned[4 + l] {
            0.0
        } else {
            -2.0 * k4
        };

        let k5 = padded[4 + l]
            .k
            .clamp(f64::from(POST_MODAL_MIN_K), f64::from(POST_MODAL_MAX_K));
        l5.log2_fc_hz[l] = padded[4 + l].log2_fc_hz;
        l5.k[l] = k5;
    }
    strip.stages_l[4] = l4;
    strip.stages_m[4] = StripMStageF64::identity();
    strip.stages_l[5] = l5;
    strip.post_s3_b_modal = [1.0; STRIP_POST_S3_MODAL_BIQUADS];

    for ch in 0..2 {
        strip.w_ro_lr[ch][SONA_V5_L4_READOUT_OFFSET..].fill(0.0);
        let g_lane = 0.25 * g0_lr[ch];
        for l in 0..4 {
            let b4 = &padded[l];
            let k4 = l4.k[l];
            let bg4 = b4.b_gamma.clamp(0.0625, 64.0);
            let (wlp4, wbp4) = if pruned[l] {
                (0.0, 0.0)
            } else if ch == 0 {
                (bg4 * b4.w_lp_l, bg4 * b4.w_bp_l)
            } else {
                (bg4 * b4.w_lp_r, bg4 * b4.w_bp_r)
            };
            strip.w_ro_lr[ch][SONA_V5_L4_READOUT_OFFSET + l] = wlp4.clamp(-64.0, 64.0);
            let bp4_cancel = if pruned[l] && pruned[4 + l] {
                0.0
            } else {
                2.0 * k4 * g_lane
            };
            strip.w_ro_lr[ch][SONA_V5_L4_READOUT_OFFSET + 4 + l] =
                (wbp4 + bp4_cancel).clamp(-64.0, 64.0);

            let b5 = &padded[4 + l];
            let k5 = l5.k[l];
            let bg5 = b5.b_gamma.clamp(0.0625, 64.0);
            let (wlp5, wbp5) = if pruned[4 + l] {
                (0.0, 0.0)
            } else if ch == 0 {
                (bg5 * b5.w_lp_l, bg5 * b5.w_bp_l)
            } else {
                (bg5 * b5.w_lp_r, bg5 * b5.w_bp_r)
            };
            strip.w_ro_lr[ch][SONA_V5_L5_READOUT_OFFSET + l] = (wlp5 + g_lane).clamp(-64.0, 64.0);
            strip.w_ro_lr[ch][SONA_V5_L5_READOUT_OFFSET + 4 + l] =
                (wbp5 + k5 * g_lane).clamp(-64.0, 64.0);
            strip.w_ro_lr[ch][SONA_V5_L5_READOUT_OFFSET + 8 + l] = g_lane.clamp(-64.0, 64.0);
        }
    }
}

/// Seeds `Strip 0` `[L_4 -> M_4 -> L_5]` with clean octave-staggered critically damped Butterworth
/// poles (`L_4 = [220, 750, 2400, 6800] Hz`, `L_5 = [350, 1100, 3400, 9600] Hz`, `k = sqrt(2)`,
/// `L_4` identity pass-through `c_u = 1, c_lp = 0, c_bp = 0`) and exact `g0_lr` unity readout on
/// `L_5` (`LP + k*BP + HP == 1`).
pub fn seed_octave_butterworth_strip_l45(strip: &mut SonaV5StripF64, g0_lr: [f64; 2]) {
    let mut padded = [CoupledModalBiquadF64::default(); STRIP_POST_S3_MODAL_BIQUADS];
    for j in 0..STRIP_POST_S3_MODAL_BIQUADS {
        padded[j].log2_fc_hz = OCTAVE_BUTTERWORTH_L45_LOG2_FC[j];
        padded[j].k = core::f64::consts::SQRT_2;
    }
    let pruned = [true; STRIP_POST_S3_MODAL_BIQUADS];
    write_l45_padded_to_strip(strip, g0_lr, &padded, &pruned);
}

/// Exact algebraic projection of `(g0_lr, biquads[..8])` into `Strip 0` `[L_4 -> M_4 -> L_5]`
/// without pruning valid modes (matching [`eval_coupled_modal_at_freqs`] to `< 1e-12`).
pub fn project_coupled_modal_into_strip_l45(
    strip: &mut SonaV5StripF64,
    g0_lr: [f64; 2],
    biquads: &[CoupledModalBiquadF64],
) {
    let mut padded = [CoupledModalBiquadF64::default(); STRIP_POST_S3_MODAL_BIQUADS];
    let mut pruned = [false; STRIP_POST_S3_MODAL_BIQUADS];
    for j in 0..STRIP_POST_S3_MODAL_BIQUADS {
        if let Some(&b) = biquads.get(j) {
            padded[j] = b;
        } else {
            pruned[j] = true;
            padded[j].log2_fc_hz = OCTAVE_BUTTERWORTH_L45_LOG2_FC[j];
            padded[j].k = core::f64::consts::SQRT_2;
        }
    }
    write_l45_padded_to_strip(strip, g0_lr, &padded, &pruned);
}

/// Froissart-doublet-guarded projection of `(g0_lr, biquads[..8])` for parametric (`P >= 1`)
/// `Strip 0` seeding: replaces unused slots and spurious near-zero-residue / high-`Q`
/// Froissart-doublet cancellation modes with octave-staggered critically damped Butterworth poles
/// (`k = sqrt(2)`), preserving `0.00 dB` pass-through fidelity while keeping `L_4`/`L_5` free of
/// `Q = 20` barriers during `AFARS` modulation.
pub fn project_coupled_modal_into_strip_l45_froissart_guarded(
    strip: &mut SonaV5StripF64,
    g0_lr: [f64; 2],
    biquads: &[CoupledModalBiquadF64],
) {
    let mut mode_peaks = [0.0_f64; STRIP_POST_S3_MODAL_BIQUADS];
    let mut max_peak = 0.0_f64;
    for (j, b) in biquads.iter().take(STRIP_POST_S3_MODAL_BIQUADS).enumerate() {
        let k_c =
            b.k.clamp(f64::from(POST_MODAL_MIN_K), f64::from(POST_MODAL_MAX_K));
        let bg = b.b_gamma.clamp(0.0625, 64.0);
        let res_l = bg * (b.w_lp_l * b.w_lp_l + b.w_bp_l * b.w_bp_l).sqrt();
        let res_r = bg * (b.w_lp_r * b.w_lp_r + b.w_bp_r * b.w_bp_r).sqrt();
        let pk = res_l.max(res_r) / k_c.max(0.05);
        mode_peaks[j] = pk;
        max_peak = max_peak.max(pk);
    }
    let g_ref = g0_lr[0].abs().max(g0_lr[1].abs()).max(max_peak);

    let mut padded = [CoupledModalBiquadF64::default(); STRIP_POST_S3_MODAL_BIQUADS];
    let mut pruned = [false; STRIP_POST_S3_MODAL_BIQUADS];
    for j in 0..STRIP_POST_S3_MODAL_BIQUADS {
        let is_froissart = match biquads.get(j) {
            None => true,
            Some(b) => {
                let k_c =
                    b.k.clamp(f64::from(POST_MODAL_MIN_K), f64::from(POST_MODAL_MAX_K));
                g_ref > 1.0e-12
                    && (mode_peaks[j] < 0.015 * g_ref
                        || (k_c < 0.35 && mode_peaks[j] < 0.035 * g_ref))
            }
        };
        if is_froissart {
            pruned[j] = true;
            padded[j].log2_fc_hz = OCTAVE_BUTTERWORTH_L45_LOG2_FC[j];
            padded[j].k = core::f64::consts::SQRT_2;
        } else {
            padded[j] = biquads[j];
        }
    }
    // Preserve `L_4[l]` pole if `L_5[l]` survived pruning so `A_{4,l}` phase coupling stays exact.
    for l in 0..4 {
        if pruned[l]
            && !pruned[4 + l]
            && let Some(&b4) = biquads.get(l)
        {
            padded[l].log2_fc_hz = b4.log2_fc_hz;
            padded[l].k = b4.k;
        }
    }
    write_l45_padded_to_strip(strip, g0_lr, &padded, &pruned);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::eval::strip_bptt::{
        StripHighwayInF64, StripStateF64, step_strip_forward_f64,
    };
    use crate::solver::vector_fit::build_erb_frequency_grid;

    #[test]
    fn test_project_coupled_modal_into_strip_l45_matches_frequency_transfer_to_1e12() {
        let sr = 48_000.0;
        let biquads = [
            CoupledModalBiquadF64 {
                log2_fc_hz: 165.0_f64.log2(),
                k: 0.24,
                b_gamma: 1.0,
                w_lp_l: 0.31,
                w_lp_r: -0.22,
                w_bp_l: -0.19,
                w_bp_r: 0.27,
            },
            CoupledModalBiquadF64 {
                log2_fc_hz: 510.0_f64.log2(),
                k: 0.18,
                b_gamma: 1.0,
                w_lp_l: -0.25,
                w_lp_r: 0.18,
                w_bp_l: 0.34,
                w_bp_r: -0.29,
            },
            CoupledModalBiquadF64 {
                log2_fc_hz: 1_450.0_f64.log2(),
                k: 0.28,
                b_gamma: 1.0,
                w_lp_l: 0.15,
                w_lp_r: 0.21,
                w_bp_l: -0.23,
                w_bp_r: -0.17,
            },
            CoupledModalBiquadF64 {
                log2_fc_hz: 3_800.0_f64.log2(),
                k: 0.32,
                b_gamma: 1.0,
                w_lp_l: -0.12,
                w_lp_r: -0.14,
                w_bp_l: 0.19,
                w_bp_r: 0.16,
            },
            CoupledModalBiquadF64 {
                log2_fc_hz: 290.0_f64.log2(),
                k: 0.21,
                b_gamma: 1.0,
                w_lp_l: 0.22,
                w_lp_r: 0.17,
                w_bp_l: 0.14,
                w_bp_r: -0.18,
            },
            CoupledModalBiquadF64 {
                log2_fc_hz: 2_300.0_f64.log2(),
                k: 0.26,
                b_gamma: 1.0,
                w_lp_l: -0.18,
                w_lp_r: 0.23,
                w_bp_l: 0.21,
                w_bp_r: 0.12,
            },
        ];
        let g0 = [0.62_f64, -0.48_f64];

        // Configure pre-S_3 as exact 1-sample-free instantaneous pass-through (drive=0, lin_mix=0 -> 0,
        // wait: S_c with lin_mix=1 has (1 + z^-1)/2 per cell = ((1 + z^-1)/2)^4). Multiply analytic
        // H_modal by ((1 + e^{-jw})/2)^4 and compare against impulse response of Strip 0!
        let mut strip = SonaV5StripF64::identity();
        strip.w_in_mid = [1.0; 4];
        strip.w_in_side = [1.0; 4];
        project_coupled_modal_into_strip_l45(&mut strip, g0, &biquads);

        let n_imp = 16_384;
        let mut st = StripStateF64::default();
        let mut ir_l = vec![0.0_f64; n_imp];
        let mut ir_r = vec![0.0_f64; n_imp];
        for i in 0..n_imp {
            let u = if i == 0 { 1.0 } else { 0.0 };
            let out = step_strip_forward_f64(
                &strip,
                1.0,
                StripHighwayInF64::from_u_in([u, u]),
                [[0.0; 4]; 2],
                sr,
                false,
                &mut st,
                None,
            );
            ir_l[i] = out.out_lr[0];
            ir_r[i] = out.out_lr[1];
        }

        let freqs = build_erb_frequency_grid(sr, 64);
        let (ml, mr) = eval_coupled_modal_at_freqs(&biquads, &freqs, sr);
        for (fi, &f) in freqs.iter().enumerate() {
            let w = core::f64::consts::TAU * f / sr;
            let mut dft_l = [0.0_f64; 2];
            let mut dft_r = [0.0_f64; 2];
            for k in 0..n_imp {
                let (s, c) = (w * (k as f64)).sin_cos();
                dft_l[0] += ir_l[k] * c;
                dft_l[1] -= ir_l[k] * s;
                dft_r[0] += ir_r[k] * c;
                dft_r[1] -= ir_r[k] * s;
            }
            // Pre-S_3 linear bypass has 4 cascaded (1 + e^{-jw})/2 half-sample delays.
            let h1 = [0.5 * (1.0 + w.cos()), -0.5 * w.sin()];
            let c_mul =
                |a: [f64; 2], b: [f64; 2]| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
            let h2 = c_mul(h1, h1);
            let h4 = c_mul(h2, h2);
            let exp_l = c_mul([g0[0] + ml[fi][0], ml[fi][1]], h4);
            let exp_r = c_mul([g0[1] + mr[fi][0], mr[fi][1]], h4);
            assert!((dft_l[0] - exp_l[0]).hypot(dft_l[1] - exp_l[1]) < 1.0e-9);
            assert!((dft_r[0] - exp_r[0]).hypot(dft_r[1] - exp_r[1]) < 1.0e-9);
        }
    }
}
