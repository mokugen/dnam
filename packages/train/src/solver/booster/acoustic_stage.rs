//! Constructive residual acoustic boosting (`Lite -> Full -> Pro -> Ultra`) fitting each tier's
//! additive `Node 2` delta (`T_dense`, AP-chained `L_modal`, `T_sparse_ER`) strictly on the
//! undeconvolved residual $H_{\text{BLA}}(\omega) - H_{t-1,\text{wire}}(\omega)$ while freezing
//! `Arena 0..t-1` bit-identically (`ADR-0030`, `REQ-5.6`,
//! `ref[train.pipeline.joint-qat-monotone-and-stat]`).

mod residual_solve;

use core::f64::consts::{PI, TAU};

use dnam_kernels::{L_MODAL_MAX_K, L_MODAL_MIN_K, MIN_TPT_G};
use dnam_vm::Tier;

use crate::error::TrainError;
use crate::solver::model::{LModalBiquadF64, SonaV5ModelF64, SparseErTapF64};
use crate::solver::vector_fit::kautz_map::{
    ModalPoleGnCtx, SparseErErbCtx, refine_l_modal_poles_gn,
};
use crate::solver::vector_fit::{
    ErbSpectrum2048, eval_acoustic_transfer_with_g0_at_bins, eval_l_modal_at_freqs,
    eval_sparse_er_at_freqs, eval_t_dense_at_freqs, prune_and_sort_er_taps,
    refine_sparse_er_damping_and_gains, relocate_poles_vector_fitting,
};

use super::wire_snap::{
    enforce_lower_tier_lock, tier_new_er_range, tier_new_l_modal_range, tier_new_t_dense_range,
};
pub(super) use residual_solve::fit_incremental_t_dense_only_delta;
use residual_solve::{cdiv, cmul, solve_new_er_gains_wls, solve_residual_cholesky_1ch};

/// Computes the weighted complex transfer error (dB) of `model`'s active `Node 2` acoustic slice
/// at `tier` (scaled by `Strip 0` scalar lag-0 gain `g0_lr`) against `spec` (`H_BLA`),
/// independent of `Live 2x` `ADAA1` linear-bypass droop.
pub(super) fn eval_acoustic_complex_err_db(
    model: &SonaV5ModelF64,
    tier: Tier,
    spec: &ErbSpectrum2048,
    g0_lr: [f64; 2],
) -> f64 {
    let td = SonaV5ModelF64::tier_t_dense_taps(tier);
    let lm = SonaV5ModelF64::tier_l_modal_count(tier);
    let er = SonaV5ModelF64::tier_t_sparse_er_count(tier);
    let (fl, fr) = eval_acoustic_transfer_with_g0_at_bins(
        g0_lr,
        &model.t_dense_l[..td],
        &model.t_dense_r[..td],
        &model.l_modal[..lm],
        &model.t_sparse_er[..er],
        &spec.freqs_hz,
        spec.sample_rate_hz,
    );
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..spec.freqs_hz.len() {
        let w = spec.weights[i];
        let dl0 = fl[i][0] - spec.h_l[i][0];
        let dl1 = fl[i][1] - spec.h_l[i][1];
        let dr0 = fr[i][0] - spec.h_r[i][0];
        let dr1 = fr[i][1] - spec.h_r[i][1];
        num += w * (dl0 * dl0 + dl1 * dl1 + dr0 * dr0 + dr1 * dr1);
        den += w
            * (spec.h_l[i][0] * spec.h_l[i][0]
                + spec.h_l[i][1] * spec.h_l[i][1]
                + spec.h_r[i][0] * spec.h_r[i][0]
                + spec.h_r[i][1] * spec.h_r[i][1]);
    }
    10.0 * (num / den.max(1.0e-18)).max(1.0e-15).log10()
}

/// Evaluates the exact unit-magnitude allpass chain prefix $A_{0..m}(e^{j\omega})$ of the locked
/// `L_modal[0..count]` biquads at every ERB frequency bin (`|A(e^{jw})| == 1.0`).
fn eval_allpass_prefix(l_modal: &[LModalBiquadF64], freqs_hz: &[f64], sr: f64) -> Vec<[f64; 2]> {
    let n = freqs_hz.len();
    let mut ap = vec![[1.0_f64, 0.0]; n];
    let min_g = f64::from(MIN_TPT_G);
    let min_k = f64::from(L_MODAL_MIN_K);
    let max_k = f64::from(L_MODAL_MAX_K);

    for b in l_modal {
        let fc = 2.0_f64.powf(b.log2_fc_hz).clamp(10.0, 0.48 * sr);
        let g = (PI * fc / sr).tan().max(min_g);
        let k = b.k.clamp(min_k, max_k);
        let g2 = g * g;
        let two_k = 2.0 * k;
        for i in 0..n {
            let s_im = (PI * freqs_hz[i] / sr).tan();
            let den_re = g2 - s_im * s_im;
            let den_im = k * g * s_im;
            let h_bp = cdiv([0.0, g * s_im], [den_re, den_im]);
            let a_sec = [1.0 - two_k * h_bp[0], -two_k * h_bp[1]];
            ap[i] = cmul(ap[i], a_sec);
        }
    }
    ap
}

/// Fits ONLY the newly unlocked additive acoustic delta for `tier` (`Full`, `Pro`, or `Ultra`)
/// directly against `spec / g0_lr` (`H_BLA` normalized by `Strip 0` scalar lag-0 gain `g0_lr`),
/// keeping locked `Arena 0..t-1` untouched:
///
/// $$H_t(\omega) = g_0 \bigl(H_{\text{cab},t-1}(\omega) + \Delta T_{\text{dense}}(\omega) + A_{t-1}(\omega)\,\Delta L_{\text{modal}}(\omega)\bigr)\bigl(E_{t-1}(\omega) + \Delta E_t(\omega)\bigr)$$
#[allow(clippy::too_many_arguments)]
pub(super) fn fit_incremental_acoustic_tier_delta(
    model: &mut SonaV5ModelF64,
    locked_base: &SonaV5ModelF64,
    tier: Tier,
    spec: &ErbSpectrum2048,
    g0_lr: [f64; 2],
    er_pool: &[SparseErTapF64],
    ridge_rel: f64,
) -> Result<(), TrainError> {
    if tier == Tier::Lite {
        return Ok(());
    }
    enforce_lower_tier_lock(model, locked_base, tier);

    let inv_g0_l = if g0_lr[0].is_finite() && g0_lr[0].abs() > 1.0e-9 {
        1.0 / g0_lr[0]
    } else {
        0.0
    };
    let inv_g0_r = if g0_lr[1].is_finite() && g0_lr[1].abs() > 1.0e-9 {
        1.0 / g0_lr[1]
    } else {
        0.0
    };
    let norm_spec_owned;
    let spec_eff: &ErbSpectrum2048 =
        if (g0_lr[0] - 1.0).abs() < 1.0e-12 && (g0_lr[1] - 1.0).abs() < 1.0e-12 {
            spec
        } else {
            norm_spec_owned = ErbSpectrum2048 {
                sample_rate_hz: spec.sample_rate_hz,
                freqs_hz: spec.freqs_hz.clone(),
                h_l: spec
                    .h_l
                    .iter()
                    .map(|&[r, im]| [r * inv_g0_l, im * inv_g0_l])
                    .collect(),
                h_r: spec
                    .h_r
                    .iter()
                    .map(|&[r, im]| [r * inv_g0_r, im * inv_g0_r])
                    .collect(),
                weights: spec.weights.clone(),
                ir_l: Vec::new(),
                ir_r: Vec::new(),
            };
            &norm_spec_owned
        };
    let spec = spec_eff;

    let prev_tier = match tier {
        Tier::Lite => return Ok(()),
        Tier::Full => Tier::Lite,
        Tier::Pro => Tier::Full,
        Tier::Ultra => Tier::Pro,
    };
    let sr = spec.sample_rate_hz;
    let freqs = &spec.freqs_hz;
    let n_bins = freqs.len();
    let weights = &spec.weights;

    let prev_td = SonaV5ModelF64::tier_t_dense_taps(prev_tier);
    let prev_lm = SonaV5ModelF64::tier_l_modal_count(prev_tier);
    let prev_er = SonaV5ModelF64::tier_t_sparse_er_count(prev_tier);
    let td_range = tier_new_t_dense_range(tier);
    let lm_range = tier_new_l_modal_range(tier);
    let er_range = tier_new_er_range(tier);

    // 1. Evaluate locked Arena 0..t-1 acoustic response and locked AP chain prefix.
    let (td_prev_l, td_prev_r) = eval_t_dense_at_freqs(
        &locked_base.t_dense_l[..prev_td],
        &locked_base.t_dense_r[..prev_td],
        freqs,
        sr,
    );
    let (lm_prev_l, lm_prev_r) = eval_l_modal_at_freqs(&locked_base.l_modal[..prev_lm], freqs, sr);
    let (er_prev_l, er_prev_r) =
        eval_sparse_er_at_freqs(&locked_base.t_sparse_er[..prev_er], freqs, sr);
    let ap_prev = eval_allpass_prefix(&locked_base.l_modal[..prev_lm], freqs, sr);

    let mut h_cab_prev_l = vec![[0.0_f64; 2]; n_bins];
    let mut h_cab_prev_r = vec![[0.0_f64; 2]; n_bins];
    let mut e_prev_l = vec![[0.0_f64; 2]; n_bins];
    let mut e_prev_r = vec![[0.0_f64; 2]; n_bins];
    for i in 0..n_bins {
        h_cab_prev_l[i] = [
            1.0 + td_prev_l[i][0] + lm_prev_l[i][0],
            td_prev_l[i][1] + lm_prev_l[i][1],
        ];
        h_cab_prev_r[i] = [
            1.0 + td_prev_r[i][0] + lm_prev_r[i][0],
            td_prev_r[i][1] + lm_prev_r[i][1],
        ];
        e_prev_l[i] = [1.0 + er_prev_l[i][0], er_prev_l[i][1]];
        e_prev_r[i] = [1.0 + er_prev_r[i][0], er_prev_r[i][1]];
    }

    // 2. Unlock any remaining ER taps from `er_pool` into this tier's ER slots, refining both
    //    1-pole HF damping and stereo gains against `H_BLA - H_cab_prev * T_er_prev`.
    let mut new_er: Vec<SparseErTapF64> = Vec::new();
    for slot in er_range.clone() {
        if let Some(tap) = er_pool.get(slot)
            && tap.delay_samples_48k > 0.0
            && (tap.gain_l != 0.0 || tap.gain_r != 0.0)
        {
            new_er.push(*tap);
        }
    }
    if !new_er.is_empty() {
        let mut h_er_tgt_l = vec![[0.0_f64; 2]; n_bins];
        let mut h_er_tgt_r = vec![[0.0_f64; 2]; n_bins];
        for i in 0..n_bins {
            let p_l = cmul(h_cab_prev_l[i], er_prev_l[i]);
            let p_r = cmul(h_cab_prev_r[i], er_prev_r[i]);
            h_er_tgt_l[i] = [spec.h_l[i][0] - p_l[0], spec.h_l[i][1] - p_l[1]];
            h_er_tgt_r[i] = [spec.h_r[i][0] - p_r[0], spec.h_r[i][1] - p_r[1]];
        }
        refine_sparse_er_damping_and_gains(
            &mut new_er,
            &SparseErErbCtx {
                freqs_hz: freqs,
                h_cab_l: &h_cab_prev_l,
                h_cab_r: &h_cab_prev_r,
                h_bla_l: &h_er_tgt_l,
                h_bla_r: &h_er_tgt_r,
                weights,
                sample_rate_hz: sr,
                ridge_rel,
            },
        )?;
        prune_and_sort_er_taps(&mut new_er);
        for (idx, tap) in new_er.iter().enumerate() {
            model.t_sparse_er[er_range.start + idx] = *tap;
        }
    }
    let (er_new_l, er_new_r) = eval_sparse_er_at_freqs(&new_er, freqs, sr);
    let mut e_tot_l = vec![[0.0_f64; 2]; n_bins];
    let mut e_tot_r = vec![[0.0_f64; 2]; n_bins];
    for i in 0..n_bins {
        e_tot_l[i] = [
            e_prev_l[i][0] + er_new_l[i][0],
            e_prev_l[i][1] + er_new_l[i][1],
        ];
        e_tot_r[i] = [
            e_prev_r[i][0] + er_new_r[i][0],
            e_prev_r[i][1] + er_new_r[i][1],
        ];
    }

    // 3. Relocate `n_new_lm` new passive `L_modal` poles via causal Vector Fitting directly on
    //    `R_cab(w) = (H_BLA - H_cab_prev * E_tot) / E_tot` (WITHOUT dividing by `A_prev`!):
    //    because `A_prev` is unit-magnitude allpass whose poles are already locked in `Arena 0..t-1`,
    //    `R_cab(z)` is strictly causal/stable with zero phase wrapping and shares the exact missing
    //    resonant poles (and any compromised lower-tier poles needing cancellation).
    let mut r_l_vec = vec![[0.0_f64; 2]; n_bins];
    let mut r_r_vec = vec![[0.0_f64; 2]; n_bins];
    let mut w_res = vec![0.0_f64; n_bins];
    let mut energy_l = 0.0_f64;
    let mut energy_r = 0.0_f64;
    for i in 0..n_bins {
        let cur_l = cmul(h_cab_prev_l[i], e_tot_l[i]);
        let cur_r = cmul(h_cab_prev_r[i], e_tot_r[i]);
        let r_l = cdiv(
            [spec.h_l[i][0] - cur_l[0], spec.h_l[i][1] - cur_l[1]],
            e_tot_l[i],
        );
        let r_r = cdiv(
            [spec.h_r[i][0] - cur_r[0], spec.h_r[i][1] - cur_r[1]],
            e_tot_r[i],
        );
        r_l_vec[i] = r_l;
        r_r_vec[i] = r_r;
        let el2 = e_tot_l[i][0] * e_tot_l[i][0] + e_tot_l[i][1] * e_tot_l[i][1];
        let er2 = e_tot_r[i][0] * e_tot_r[i][0] + e_tot_r[i][1] * e_tot_r[i][1];
        let w_eff = weights[i].max(1.0e-12) * (0.5 * (el2 + er2)).min(4.0);
        w_res[i] = w_eff;
        energy_l += w_eff * (r_l[0] * r_l[0] + r_l[1] * r_l[1]);
        energy_r += w_eff * (r_r[0] * r_r[0] + r_r[1] * r_r[1]);
    }
    let r_dom = if energy_r > energy_l * 1.1 {
        &r_r_vec
    } else {
        &r_l_vec
    };
    let n_new_lm = lm_range.len();
    let poles = relocate_poles_vector_fitting(freqs, r_dom, &w_res, sr, n_new_lm, 6);
    let m_act = poles.len().min(n_new_lm);

    // 4. Solve exact linear WLS for delta_L_modal (2*m_act cols) + delta_T_dense (td_range cols)
    //    directly on undeconvolved residual `H_BLA - H_cab_prev * E_tot` for both L and R.
    let n_new_td = td_range.len();
    let dim = 2 * m_act + n_new_td;
    if dim == 0 {
        return Ok(());
    }
    let mut basis_base = vec![vec![[0.0_f64; 2]; n_bins]; dim];
    let ap_prev_saved = ap_prev.clone();
    let mut ap_cur = ap_prev;
    let min_g = f64::from(MIN_TPT_G);
    let min_k = f64::from(L_MODAL_MIN_K);
    let max_k = f64::from(L_MODAL_MAX_K);

    for (j, pole) in poles.iter().take(m_act).enumerate() {
        let fc = 2.0_f64.powf(pole.log2_fc_hz).clamp(20.0, 0.45 * sr);
        let k = pole.k.clamp(min_k, max_k);
        let g = (PI * fc / sr).tan().max(min_g);
        let g2 = g * g;
        let two_k = 2.0 * k;
        for i in 0..n_bins {
            let s_im = (PI * freqs[i] / sr).tan();
            let den = [g2 - s_im * s_im, k * g * s_im];
            let h_lp = cdiv([g2, 0.0], den);
            let h_bp = cdiv([0.0, g * s_im], den);
            basis_base[2 * j][i] = cmul(ap_cur[i], h_lp);
            basis_base[2 * j + 1][i] = cmul(ap_cur[i], h_bp);
            let a_sec = [1.0 - two_k * h_bp[0], -two_k * h_bp[1]];
            ap_cur[i] = cmul(ap_cur[i], a_sec);
        }
    }
    for (idx, tap_k) in td_range.clone().enumerate() {
        let lag = (tap_k + 1) as f64;
        for i in 0..n_bins {
            let ang = -TAU * freqs[i] * lag / sr;
            let (si, co) = ang.sin_cos();
            basis_base[2 * m_act + idx][i] = [co, si];
        }
    }

    let td_lag_start = td_range.start + 1;
    let wl = solve_residual_cholesky_1ch(
        &basis_base,
        2 * m_act,
        td_lag_start,
        &e_tot_l,
        &h_cab_prev_l,
        &spec.h_l,
        weights,
        sr,
        ridge_rel,
    )?;
    let wr = solve_residual_cholesky_1ch(
        &basis_base,
        2 * m_act,
        td_lag_start,
        &e_tot_r,
        &h_cab_prev_r,
        &spec.h_r,
        weights,
        sr,
        ridge_rel,
    )?;

    for (j, pole) in poles.iter().take(m_act).enumerate() {
        let fc = 2.0_f64.powf(pole.log2_fc_hz).clamp(20.0, 0.45 * sr);
        model.l_modal[lm_range.start + j] = LModalBiquadF64 {
            log2_fc_hz: fc.log2(),
            k: pole.k.clamp(min_k, max_k),
            b_gamma: 1.0,
            w_lp_l: wl[2 * j],
            w_lp_r: wr[2 * j],
            w_bp_l: wl[2 * j + 1],
            w_bp_r: wr[2 * j + 1],
            ..LModalBiquadF64::default()
        };
    }
    for (idx, tap_k) in td_range.clone().enumerate() {
        model.t_dense_l[tap_k] = wl[2 * m_act + idx];
        model.t_dense_r[tap_k] = wr[2 * m_act + idx];
    }

    // 4b. Analytic LM Gauss–Newton refinement of the newly unlocked 8 L_modal poles `(ln g, k, w_lp, w_bp)`
    //     under the exact undeconvolved cascade residual `(H_cab_prev + delta_T_dense + A_prev * delta_L_modal) * E_tot - H_BLA`.
    if m_act > 0 {
        let mut dtd_l = vec![[0.0_f64; 2]; n_bins];
        let mut dtd_r = vec![[0.0_f64; 2]; n_bins];
        for (idx, _) in td_range.clone().enumerate() {
            let gl = wl[2 * m_act + idx];
            let gr = wr[2 * m_act + idx];
            let col = &basis_base[2 * m_act + idx];
            for i in 0..n_bins {
                dtd_l[i][0] += gl * col[i][0];
                dtd_l[i][1] += gl * col[i][1];
                dtd_r[i][0] += gr * col[i][0];
                dtd_r[i][1] += gr * col[i][1];
            }
        }
        let mut er_eff_l = vec![[0.0_f64; 2]; n_bins];
        let mut er_eff_r = vec![[0.0_f64; 2]; n_bins];
        let mut tgt_res_l = vec![[0.0_f64; 2]; n_bins];
        let mut tgt_res_r = vec![[0.0_f64; 2]; n_bins];
        for i in 0..n_bins {
            let p_l = cmul(ap_prev_saved[i], e_tot_l[i]);
            let p_r = cmul(ap_prev_saved[i], e_tot_r[i]);
            // `pole_gn` evaluates `(1 + t_dense + L_modal) * (1 + er)`, so subtract 1.0 here.
            er_eff_l[i] = [p_l[0] - 1.0, p_l[1]];
            er_eff_r[i] = [p_r[0] - 1.0, p_r[1]];
            let base_l = cmul(
                [
                    h_cab_prev_l[i][0] + dtd_l[i][0],
                    h_cab_prev_l[i][1] + dtd_l[i][1],
                ],
                e_tot_l[i],
            );
            let base_r = cmul(
                [
                    h_cab_prev_r[i][0] + dtd_r[i][0],
                    h_cab_prev_r[i][1] + dtd_r[i][1],
                ],
                e_tot_r[i],
            );
            tgt_res_l[i] = [spec.h_l[i][0] - base_l[0], spec.h_l[i][1] - base_l[1]];
            tgt_res_r[i] = [spec.h_r[i][0] - base_r[0], spec.h_r[i][1] - base_r[1]];
        }
        let neg_one = vec![[-1.0_f64, 0.0]; n_bins];
        let gn_ctx = ModalPoleGnCtx {
            freqs_hz: freqs,
            t_dense_l: &neg_one,
            t_dense_r: &neg_one,
            er_l: &er_eff_l,
            er_r: &er_eff_r,
            h_bla_l: &tgt_res_l,
            h_bla_r: &tgt_res_r,
            weights,
            sample_rate_hz: sr,
            num_iters: 10,
        };
        refine_l_modal_poles_gn(
            &mut model.l_modal[lm_range.start..lm_range.start + m_act],
            &gn_ctx,
        )?;
        // Joint linear re-lock of refined L_modal + delta_T_dense weights.
        let mut ap_re = ap_prev_saved;
        for j in 0..m_act {
            let b = &model.l_modal[lm_range.start + j];
            let fc = 2.0_f64.powf(b.log2_fc_hz).clamp(20.0, 0.45 * sr);
            let k = b.k.clamp(min_k, max_k);
            let g = (PI * fc / sr).tan().max(min_g);
            let g2 = g * g;
            let two_k = 2.0 * k;
            for i in 0..n_bins {
                let s_im = (PI * freqs[i] / sr).tan();
                let den = [g2 - s_im * s_im, k * g * s_im];
                let h_lp = cdiv([g2, 0.0], den);
                let h_bp = cdiv([0.0, g * s_im], den);
                basis_base[2 * j][i] = cmul(ap_re[i], h_lp);
                basis_base[2 * j + 1][i] = cmul(ap_re[i], h_bp);
                let a_sec = [1.0 - two_k * h_bp[0], -two_k * h_bp[1]];
                ap_re[i] = cmul(ap_re[i], a_sec);
            }
        }
        let wl2 = solve_residual_cholesky_1ch(
            &basis_base,
            2 * m_act,
            td_lag_start,
            &e_tot_l,
            &h_cab_prev_l,
            &spec.h_l,
            weights,
            sr,
            ridge_rel,
        )?;
        let wr2 = solve_residual_cholesky_1ch(
            &basis_base,
            2 * m_act,
            td_lag_start,
            &e_tot_r,
            &h_cab_prev_r,
            &spec.h_r,
            weights,
            sr,
            ridge_rel,
        )?;
        for j in 0..m_act {
            let b = &mut model.l_modal[lm_range.start + j];
            b.w_lp_l = wl2[2 * j];
            b.w_lp_r = wr2[2 * j];
            b.w_bp_l = wl2[2 * j + 1];
            b.w_bp_r = wr2[2 * j + 1];
        }
        for (idx, tap_k) in td_range.clone().enumerate() {
            model.t_dense_l[tap_k] = wl2[2 * m_act + idx];
            model.t_dense_r[tap_k] = wr2[2 * m_act + idx];
        }
    }

    // 5. Refine newly unlocked ER taps against the updated cumulative `H_cab_cur` and fill any
    //    unused slots in `er_range` with additive residual gain deltas at the highest-energy
    //    locked ER delays (`Arena 0..t-1` untouched, 0-ULP invariance).
    let has_any_er = !new_er.is_empty()
        || locked_base.t_sparse_er[..prev_er]
            .iter()
            .any(|t| t.delay_samples_48k > 0.0 && (t.gain_l != 0.0 || t.gain_r != 0.0));
    if has_any_er {
        let cur_td = SonaV5ModelF64::tier_t_dense_taps(tier);
        let cur_lm = SonaV5ModelF64::tier_l_modal_count(tier);
        let (td_cur_l, td_cur_r) = eval_t_dense_at_freqs(
            &model.t_dense_l[..cur_td],
            &model.t_dense_r[..cur_td],
            freqs,
            sr,
        );
        let (lm_cur_l, lm_cur_r) = eval_l_modal_at_freqs(&model.l_modal[..cur_lm], freqs, sr);
        let mut h_cab_cur_l = vec![[0.0_f64; 2]; n_bins];
        let mut h_cab_cur_r = vec![[0.0_f64; 2]; n_bins];
        for i in 0..n_bins {
            h_cab_cur_l[i] = [
                1.0 + td_cur_l[i][0] + lm_cur_l[i][0],
                td_cur_l[i][1] + lm_cur_l[i][1],
            ];
            h_cab_cur_r[i] = [
                1.0 + td_cur_r[i][0] + lm_cur_r[i][0],
                td_cur_r[i][1] + lm_cur_r[i][1],
            ];
        }
        // Re-refine damping + gains on newly unlocked taps against the updated `H_cab_cur`.
        if !new_er.is_empty() {
            let mut h_er_tgt_l = vec![[0.0_f64; 2]; n_bins];
            let mut h_er_tgt_r = vec![[0.0_f64; 2]; n_bins];
            for i in 0..n_bins {
                let p_l = cmul(h_cab_cur_l[i], er_prev_l[i]);
                let p_r = cmul(h_cab_cur_r[i], er_prev_r[i]);
                h_er_tgt_l[i] = [spec.h_l[i][0] - p_l[0], spec.h_l[i][1] - p_l[1]];
                h_er_tgt_r[i] = [spec.h_r[i][0] - p_r[0], spec.h_r[i][1] - p_r[1]];
            }
            refine_sparse_er_damping_and_gains(
                &mut new_er,
                &SparseErErbCtx {
                    freqs_hz: freqs,
                    h_cab_l: &h_cab_cur_l,
                    h_cab_r: &h_cab_cur_r,
                    h_bla_l: &h_er_tgt_l,
                    h_bla_r: &h_er_tgt_r,
                    weights,
                    sample_rate_hz: sr,
                    ridge_rel,
                },
            )?;
        }
        // Fill remaining unused `er_range` slots with additive residual gain deltas at locked delays.
        let mut residual_er = new_er;
        let rem_slots = er_range.len().saturating_sub(residual_er.len());
        if rem_slots > 0 && prev_er > 0 {
            let mut locked_unique: Vec<(f64, SparseErTapF64)> = Vec::new();
            for tap in &locked_base.t_sparse_er[..prev_er] {
                if tap.delay_samples_48k <= 0.0 || (tap.gain_l == 0.0 && tap.gain_r == 0.0) {
                    continue;
                }
                let e = tap.gain_l * tap.gain_l + tap.gain_r * tap.gain_r;
                if !locked_unique
                    .iter()
                    .any(|(_, u)| (u.delay_samples_48k - tap.delay_samples_48k).abs() < 2.0)
                    && !residual_er
                        .iter()
                        .any(|u| (u.delay_samples_48k - tap.delay_samples_48k).abs() < 2.0)
                {
                    locked_unique.push((e, *tap));
                }
            }
            locked_unique.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (_, tap) in locked_unique.into_iter().take(rem_slots) {
                residual_er.push(SparseErTapF64 {
                    delay_samples_48k: tap.delay_samples_48k,
                    gain_l: 0.0,
                    gain_r: 0.0,
                    damp_log2_fc_hz: tap.damp_log2_fc_hz,
                });
            }
        }
        if !residual_er.is_empty() {
            solve_new_er_gains_wls(
                &mut residual_er,
                &h_cab_cur_l,
                &h_cab_cur_r,
                &e_prev_l,
                &e_prev_r,
                spec,
                ridge_rel,
            )?;
            for slot in er_range.clone() {
                model.t_sparse_er[slot] = SparseErTapF64::default();
            }
            let mut out_idx = er_range.start;
            for tap in residual_er {
                if tap.gain_l.abs().max(tap.gain_r.abs()) >= 1.0e-4 && out_idx < er_range.end {
                    model.t_sparse_er[out_idx] = tap;
                    out_idx += 1;
                }
            }
        }
    }

    enforce_lower_tier_lock(model, locked_base, tier);
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::solver::vector_fit::{
        ErbVectorFitConfig, NUM_ERB_VF_BINS, build_erb_frequency_grid, fit_acoustic_erb_vector_fit,
    };

    use super::*;

    #[test]
    fn test_constructive_residual_acoustic_tiers_clear_50db_monotonically() {
        let sr = 48_000.0;
        let freqs = build_erb_frequency_grid(sr, NUM_ERB_VF_BINS);

        // Build a 16-mode stereo cabinet + 10-tap stereo room ER target directly in frequency domain.
        let mut target = SonaV5ModelF64::new(sr);
        let t_dense_l = [0.22, -0.14, 0.08, -0.04, 0.025, -0.015];
        let t_dense_r = [0.19, -0.11, 0.07, -0.035, 0.02, -0.012];
        for (i, (&vl, &vr)) in t_dense_l.iter().zip(&t_dense_r).enumerate() {
            target.t_dense_l[i] = vl;
            target.t_dense_r[i] = vr;
        }
        let mode_specs: [(f64, f64, f64, f64, f64, f64); 16] = [
            (92.0, 0.32, 0.25, 0.21, 0.14, 0.12),
            (148.0, 0.36, -0.20, -0.17, 0.18, 0.15),
            (225.0, 0.42, 0.22, 0.19, -0.12, -0.10),
            (340.0, 0.45, -0.16, -0.18, 0.15, 0.13),
            (490.0, 0.48, 0.19, 0.16, -0.14, -0.12),
            (680.0, 0.50, -0.15, -0.13, 0.11, 0.10),
            (920.0, 0.44, 0.17, 0.14, -0.13, -0.11),
            (1_240.0, 0.40, -0.13, -0.15, 0.12, 0.11),
            (1_620.0, 0.38, 0.14, 0.12, -0.09, -0.08),
            (2_100.0, 0.42, -0.11, -0.12, 0.08, 0.07),
            (2_680.0, 0.46, 0.10, 0.09, -0.07, -0.06),
            (3_350.0, 0.48, -0.08, -0.09, 0.06, 0.05),
            (4_150.0, 0.52, 0.07, 0.06, -0.05, -0.04),
            (5_100.0, 0.55, -0.06, -0.05, 0.04, 0.04),
            (6_400.0, 0.58, 0.05, 0.04, -0.03, -0.03),
            (8_200.0, 0.62, -0.04, -0.03, 0.025, 0.02),
        ];
        for (i, &(fc, k, wll, wlr, wbl, wbr)) in mode_specs.iter().enumerate() {
            target.l_modal[i] = LModalBiquadF64 {
                log2_fc_hz: fc.log2(),
                k,
                b_gamma: 1.0,
                w_lp_l: wll,
                w_lp_r: wlr,
                w_bp_l: wbl,
                w_bp_r: wbr,
                ..LModalBiquadF64::default()
            };
        }
        let er_specs: [(f64, f64, f64, f64); 10] = [
            (144.0, 0.16, 0.11, 5_500.0),
            (218.0, -0.12, 0.14, 4_800.0),
            (305.0, 0.10, -0.09, 4_200.0),
            (392.0, -0.08, -0.10, 3_800.0),
            (488.0, 0.07, 0.08, 3_400.0),
            (590.0, -0.06, 0.07, 3_100.0),
            (694.0, 0.05, -0.06, 2_800.0),
            (788.0, -0.045, 0.05, 2_500.0),
            (890.0, 0.04, -0.04, 2_300.0),
            (980.0, -0.035, 0.035, 2_100.0),
        ];
        let mut er_pool = Vec::new();
        for (i, &(d, gl, gr, dfc)) in er_specs.iter().enumerate() {
            let tap = SparseErTapF64 {
                delay_samples_48k: d,
                gain_l: gl,
                gain_r: gr,
                damp_log2_fc_hz: dfc.log2(),
            };
            target.t_sparse_er[i] = tap;
            er_pool.push(tap);
        }

        // True sequential constructive [8 -> +8 -> +8 -> +8] residual fit (zero joint-16 truncation!):
        // Fit Arena 0 (Lite: 8 L_modal, 32 T_dense, 8 ER) FIRST, lock it, then fit Full, Pro, Ultra
        // sequentially on the locked lower-tier residual — testing both unity and sub-unity g_0 = 0.20!
        for g0_test in [[1.0_f64, 1.0_f64], [0.20_f64, 0.20_f64]] {
            let (hl_g, hr_g) = eval_acoustic_transfer_with_g0_at_bins(
                g0_test,
                &target.t_dense_l[..32],
                &target.t_dense_r[..32],
                &target.l_modal[..16],
                &target.t_sparse_er[..10],
                &freqs,
                sr,
            );
            let spec_g = ErbSpectrum2048 {
                sample_rate_hz: sr,
                freqs_hz: freqs.clone(),
                h_l: hl_g.clone(),
                h_r: hr_g.clone(),
                weights: vec![1.0; freqs.len()],
                ir_l: Vec::new(),
                ir_r: Vec::new(),
            };
            let (er_all_l, er_all_r) = eval_sparse_er_at_freqs(&er_pool, &freqs, sr);
            let mut h_cab_clean_l = vec![[0.0_f64; 2]; freqs.len()];
            let mut h_cab_clean_r = vec![[0.0_f64; 2]; freqs.len()];
            for i in 0..freqs.len() {
                h_cab_clean_l[i] = cdiv(hl_g[i], [1.0 + er_all_l[i][0], er_all_l[i][1]]);
                h_cab_clean_r[i] = cdiv(hr_g[i], [1.0 + er_all_r[i][0], er_all_r[i][1]]);
            }
            let spec_clean_cab = ErbSpectrum2048 {
                sample_rate_hz: sr,
                freqs_hz: freqs.clone(),
                h_l: h_cab_clean_l,
                h_r: h_cab_clean_r,
                weights: vec![1.0; freqs.len()],
                ir_l: Vec::new(),
                ir_r: Vec::new(),
            };
            let mut model = SonaV5ModelF64::new(sr);
            let fit_lite = fit_acoustic_erb_vector_fit(
                &spec_clean_cab,
                &ErbVectorFitConfig {
                    num_l_modal: 8,
                    num_t_dense: 32,
                    max_sparse_er: 0,
                    ..ErbVectorFitConfig::default()
                },
            )
            .unwrap();
            assert!(fit_lite.g0_factorizable);
            for i in 0..32 {
                model.t_dense_l[i] = fit_lite.t_dense_l[i];
                model.t_dense_r[i] = fit_lite.t_dense_r[i];
            }
            for i in 0..8 {
                model.l_modal[i] = fit_lite.l_modal[i];
                model.t_sparse_er[i] = er_pool[i];
            }
            let g0_fit = fit_lite.g0_lr;
            let e_lite = eval_acoustic_complex_err_db(&model, Tier::Lite, &spec_g, g0_fit);
            let base_lite = model.clone();
            fit_incremental_acoustic_tier_delta(
                &mut model,
                &base_lite,
                Tier::Full,
                &spec_g,
                g0_fit,
                &er_pool,
                1e-7,
            )
            .unwrap();
            let e_full = eval_acoustic_complex_err_db(&model, Tier::Full, &spec_g, g0_fit);
            let base_full = model.clone();
            fit_incremental_acoustic_tier_delta(
                &mut model,
                &base_full,
                Tier::Pro,
                &spec_g,
                g0_fit,
                &er_pool,
                1e-7,
            )
            .unwrap();
            let e_pro = eval_acoustic_complex_err_db(&model, Tier::Pro, &spec_g, g0_fit);
            let base_pro = model.clone();
            fit_incremental_acoustic_tier_delta(
                &mut model,
                &base_pro,
                Tier::Ultra,
                &spec_g,
                g0_fit,
                &er_pool,
                1e-7,
            )
            .unwrap();
            let e_ultra = eval_acoustic_complex_err_db(&model, Tier::Ultra, &spec_g, g0_fit);

            assert!(
                e_ultra <= -50.0 && e_ultra <= e_pro && e_pro <= e_full && e_full < e_lite,
                "Sequential [8,+8,+8,+8] g0={g0_test:?} fit_g0={g0_fit:?} did not converge monotonically <= -50 dB: Lite={e_lite:.2} Full={e_full:.2} Pro={e_pro:.2} Ultra={e_ultra:.2}"
            );
        }
    }
}
