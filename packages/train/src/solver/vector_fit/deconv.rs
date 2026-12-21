//! Post-strip modal-to-reflection frequency-domain deconvolution and analytic Gauss–Newton
//! refinement for `[16..64]` `1x` `T` reflection delays and 1-pole HF damping (`ADR-0030`,
//! `ref[dsp.op-m.kautz.pole-extraction]`, `ref[dsp.op-t.ring.declaration]`).

use core::f64::consts::PI;

use crate::error::TrainError;
use crate::solver::model::SparseErTapF64;

use super::erb_grid::eval_sparse_er_at_freqs;
use super::kautz_map::{
    CoupledModalBiquadF64, ModalPoleGnCtx, eval_coupled_modal_at_freqs,
    refine_coupled_modal_poles_gn, solve_coupled_modal_and_g0_erb,
};
use super::metrics::complex_fit_metrics;
use super::sk_solver::{
    RelocatedModalPole, local_grid_min_k, relocate_poles_vector_fitting_stereo,
};

mod aux_er;
mod erb_gn;
mod sfw;
mod short_lag;
pub(super) use aux_er::identify_unbiased_er_with_aux_cabinet;
pub(crate) use erb_gn::{
    pole_to_log2_fc, refine_sparse_er_damping_and_gains, refine_sparse_er_damping_gains_and_lags,
};
pub use sfw::{
    SFW_MIN_TAP_SEPARATION_HOST, SFW_NUM_DAMP_TEMPLATES, SfwDeconvConfig,
    extract_er_via_sliding_frank_wolfe, lock_sfw_taps_to_tier_range,
};
pub(super) use short_lag::{dual_rate_fit_metrics, inject_short_lag_er_candidates};

/// Intermediate fitted `Strip 0` post-`S_3` modal parameters `[g_0, biquads[0..<=8]]`.
#[derive(Clone, Debug)]
pub(super) struct PostModalFit {
    pub g0_lr: [f64; 2],
    pub biquads: Vec<CoupledModalBiquadF64>,
}

pub(super) fn eval_post_modal_only(
    g0_lr: [f64; 2],
    biquads: &[CoupledModalBiquadF64],
    freqs_hz: &[f64],
    core_sr_hz: f64,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let n = freqs_hz.len();
    let (m_l, m_r) = eval_coupled_modal_at_freqs(biquads, freqs_hz, core_sr_hz);
    let mut out_l = vec![[0.0_f64; 2]; n];
    let mut out_r = vec![[0.0_f64; 2]; n];
    for i in 0..n {
        out_l[i] = [g0_lr[0] + m_l[i][0], m_l[i][1]];
        out_r[i] = [g0_lr[1] + m_r[i][0], m_r[i][1]];
    }
    (out_l, out_r)
}

/// Evaluates the Strip-Highway post-`S_3` modal + `1x` `T` reflection cascade
/// $H_{\text{ac},c}(e^{j\omega}) = (g_{0,c} + H_{\text{modal},c}(e^{j\omega_{\text{core}}}))(1 + T_{\text{refl},c}(e^{j\omega}))$
/// across `freqs_hz`.
#[must_use]
pub fn eval_post_modal_and_refl_at_bins(
    g0_lr: [f64; 2],
    modal_biquads: &[CoupledModalBiquadF64],
    t_reflections: &[SparseErTapF64],
    freqs_hz: &[f64],
    sample_rate_hz: f64,
    core_sr_hz: f64,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let n = freqs_hz.len();
    let (lm_l, lm_r) = eval_coupled_modal_at_freqs(modal_biquads, freqs_hz, core_sr_hz);
    let (er_l, er_r) = eval_sparse_er_at_freqs(t_reflections, freqs_hz, sample_rate_hz);
    let mut out_l = vec![[0.0_f64; 2]; n];
    let mut out_r = vec![[0.0_f64; 2]; n];
    for i in 0..n {
        let cab_lr = g0_lr[0] + lm_l[i][0];
        let cab_li = lm_l[i][1];
        let p_lr = 1.0 + er_l[i][0];
        let p_li = er_l[i][1];
        out_l[i] = [cab_lr * p_lr - cab_li * p_li, cab_lr * p_li + cab_li * p_lr];

        let cab_rr = g0_lr[1] + lm_r[i][0];
        let cab_ri = lm_r[i][1];
        let p_rr = 1.0 + er_r[i][0];
        let p_ri = er_r[i][1];
        out_r[i] = [cab_rr * p_rr - cab_ri * p_ri, cab_rr * p_ri + cab_ri * p_rr];
    }
    (out_l, out_r)
}

/// Independent per-channel reflection-deconvolved spectra and cascade weights `w_c = w * |1 + T_refl,c|^2`.
pub(super) struct StereoDeconvSpectrum {
    pub h_l: Vec<[f64; 2]>,
    pub w_l: Vec<f64>,
    pub h_r: Vec<[f64; 2]>,
    pub w_r: Vec<f64>,
}

/// Deconvolves `(1 + T_refl)` independently per stereo channel, preserving the exact cascade
/// objective without mixing `H_post_L != H_post_R` across stereo comb notches.
pub(super) fn deconvolve_er_per_channel(
    h_l: &[[f64; 2]],
    h_r: &[[f64; 2]],
    er_taps: &[SparseErTapF64],
    freqs_hz: &[f64],
    weights: &[f64],
    sr: f64,
) -> StereoDeconvSpectrum {
    let n = freqs_hz
        .len()
        .min(h_l.len())
        .min(h_r.len())
        .min(weights.len());
    if er_taps.is_empty() {
        return StereoDeconvSpectrum {
            h_l: h_l[..n].to_vec(),
            w_l: weights[..n].to_vec(),
            h_r: h_r[..n].to_vec(),
            w_r: weights[..n].to_vec(),
        };
    }
    let (er_l, er_r) = eval_sparse_er_at_freqs(er_taps, &freqs_hz[..n], sr);
    let mut out_l = vec![[0.0_f64; 2]; n];
    let mut out_r = vec![[0.0_f64; 2]; n];
    let mut w_l = vec![0.0_f64; n];
    let mut w_r = vec![0.0_f64; n];
    for i in 0..n {
        let el_r = 1.0 + er_l[i][0];
        let el_i = er_l[i][1];
        let nl = el_r * el_r + el_i * el_i;
        let dl = nl.max(1.0e-3);
        out_l[i] = [
            (h_l[i][0] * el_r + h_l[i][1] * el_i) / dl,
            (h_l[i][1] * el_r - h_l[i][0] * el_i) / dl,
        ];
        w_l[i] = weights[i].max(0.0) * nl;

        let er_re = 1.0 + er_r[i][0];
        let er_im = er_r[i][1];
        let nr = er_re * er_re + er_im * er_im;
        let dr = nr.max(1.0e-3);
        out_r[i] = [
            (h_r[i][0] * er_re + h_r[i][1] * er_im) / dr,
            (h_r[i][1] * er_re - h_r[i][0] * er_im) / dr,
        ];
        w_r[i] = weights[i].max(0.0) * nr;
    }
    StereoDeconvSpectrum {
        h_l: out_l,
        w_l,
        h_r: out_r,
        w_r,
    }
}

pub(crate) fn prune_and_sort_er_taps(er_taps: &mut Vec<SparseErTapF64>) {
    let max_g2 = er_taps
        .iter()
        .map(|t| t.gain_l * t.gain_l + t.gain_r * t.gain_r)
        .fold(0.0_f64, f64::max);
    if max_g2 > 1.0e-10 {
        er_taps.retain(|t| t.gain_l * t.gain_l + t.gain_r * t.gain_r >= max_g2 * 1.0e-3);
    }
    er_taps.sort_by(|a, b| {
        let ea = a.gain_l * a.gain_l + a.gain_r * a.gain_r;
        let eb = b.gain_l * b.gain_l + b.gain_r * b.gain_r;
        eb.total_cmp(&ea)
    });
}

/// Builds the full `[0..<=64]` `er_pool` from converged `base_er` by appending power-ranked
/// closed-form speaker-cone $\times$ room bilinear cross-product taps
/// $(1 + C_{\text{short}}(z))(1 + T_{\text{room}}(z)) - 1 - C_{\text{short}}(z) - T_{\text{room}}(z)$
/// (`delay = d_k + tau_m`, `gain = c_m * r_k`, `damp = damp_k`) so upper tiers (`Full`, `Pro`,
/// `Ultra`) cancel cascade cross-echoes algebraically at `1x` without cluster Vandermonde inversion.
pub(super) fn expand_factored_er_pool_with_cross_terms(
    base_er: &[SparseErTapF64],
    sr: f64,
    max_pool_taps: usize,
) -> Vec<SparseErTapF64> {
    let scale_48k = 48_000.0 / sr.max(8_000.0);
    let mut pool = base_er.to_vec();
    pool.truncate(max_pool_taps);

    let short_cone: Vec<SparseErTapF64> = base_er
        .iter()
        .copied()
        .filter(|t| {
            let lag = t.delay_samples_48k / scale_48k;
            (0.75..12.0).contains(&lag) && (t.gain_l * t.gain_l + t.gain_r * t.gain_r) > 1.0e-8
        })
        .collect();
    let room_taps: Vec<SparseErTapF64> = base_er
        .iter()
        .copied()
        .filter(|t| {
            let lag = t.delay_samples_48k / scale_48k;
            lag >= 12.0 && (t.gain_l * t.gain_l + t.gain_r * t.gain_r) > 1.0e-8
        })
        .collect();
    if short_cone.is_empty() || room_taps.is_empty() || pool.len() >= max_pool_taps {
        return pool;
    }

    let mut cross: Vec<(f64, SparseErTapF64)> =
        Vec::with_capacity(short_cone.len() * room_taps.len());
    for c_tap in &short_cone {
        for r_tap in &room_taps {
            let gl = c_tap.gain_l * r_tap.gain_l;
            let gr = c_tap.gain_r * r_tap.gain_r;
            let p = gl * gl + gr * gr;
            if p <= 1.0e-10 {
                continue;
            }
            let d_48k = r_tap.delay_samples_48k + c_tap.delay_samples_48k;
            if d_48k <= 0.0 || d_48k > 4_096.0 {
                continue;
            }
            cross.push((
                p,
                SparseErTapF64 {
                    delay_samples_48k: d_48k,
                    gain_l: gl,
                    gain_r: gr,
                    damp_log2_fc_hz: r_tap.damp_log2_fc_hz,
                },
            ));
        }
    }
    cross.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_p, tap) in cross {
        if pool.len() >= max_pool_taps {
            break;
        }
        let lag_host = tap.delay_samples_48k / scale_48k;
        let dup = pool.iter().any(|t| {
            t.delay_samples_48k > 0.0
                && ((t.delay_samples_48k / scale_48k) - lag_host).abs() < 0.25
                && (t.damp_log2_fc_hz - tap.damp_log2_fc_hz).abs() < 0.1
        });
        if !dup {
            pool.push(tap);
        }
    }
    pool
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fit_post_modal_and_g0(
    poles: &[RelocatedModalPole],
    freqs_hz: &[f64],
    h_l: &[[f64; 2]],
    h_r: &[[f64; 2]],
    weights: &[f64],
    core_sr_hz: f64,
    ridge_rel: f64,
) -> Result<PostModalFit, TrainError> {
    let sol =
        solve_coupled_modal_and_g0_erb(poles, freqs_hz, h_l, h_r, weights, core_sr_hz, ridge_rel)?;
    Ok(PostModalFit {
        g0_lr: sol.g0_lr,
        biquads: sol.biquads,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fit_refined_post_modal(
    freqs_hz: &[f64],
    h_l: &[[f64; 2]],
    h_r: &[[f64; 2]],
    weights: &[f64],
    core_sr_hz: f64,
    n_modal: usize,
    vf_iters: usize,
    ridge_rel: f64,
) -> Result<PostModalFit, TrainError> {
    let poles = if n_modal > 0 {
        relocate_poles_vector_fitting_stereo(
            freqs_hz, h_l, h_r, weights, weights, core_sr_hz, n_modal, vf_iters,
        )
    } else {
        Vec::new()
    };
    let mut fit =
        fit_post_modal_and_g0(&poles, freqs_hz, h_l, h_r, weights, core_sr_hz, ridge_rel)?;
    if !fit.biquads.is_empty() {
        let n = freqs_hz.len();
        let zero_er = vec![[0.0_f64; 2]; n];
        refine_coupled_modal_poles_gn(
            &mut fit.biquads,
            &ModalPoleGnCtx {
                freqs_hz,
                g0_lr: fit.g0_lr,
                er_l: &zero_er,
                er_r: &zero_er,
                h_bla_l: h_l,
                h_bla_r: h_r,
                weights,
                core_sr_hz,
                num_iters: 6,
            },
        )?;
        let active_freqs = collect_active_freqs(freqs_hz, weights);
        let refined_poles: Vec<RelocatedModalPole> = fit
            .biquads
            .iter()
            .map(|b| {
                let fc = 2.0_f64.powf(b.log2_fc_hz).clamp(15.0, 0.47 * core_sr_hz);
                let min_k = local_grid_min_k(fc, &active_freqs);
                RelocatedModalPole {
                    g: (PI * fc / core_sr_hz).tan(),
                    log2_fc_hz: b.log2_fc_hz,
                    k: b.k.max(min_k),
                }
            })
            .collect();
        fit = fit_post_modal_and_g0(
            &refined_poles,
            freqs_hz,
            h_l,
            h_r,
            weights,
            core_sr_hz,
            ridge_rel,
        )?;
    }
    Ok(fit)
}

/// Isolates cascaded `1x` `T` reflections via off-the-grid Sliding Frank-Wolfe (`SFW`)
/// continuous-lag deconvolution over `3` damping templates (`0` rahmonic ghosts), optionally
/// augmenting beyond-IR long lags from `524,288`-pt GCC-PHAT when raw audio is provided.
#[allow(clippy::too_many_arguments)]
pub(super) fn extract_er_via_sfw_with_audio_fallback(
    ir_l: &[f64],
    ir_r: &[f64],
    dry_l: Option<&[f64]>,
    target_l: Option<&[f64]>,
    sr: f64,
    min_lag: usize,
    max_taps: usize,
) -> Vec<SparseErTapF64> {
    let cfg = SfwDeconvConfig {
        min_lag_samples: min_lag.max(1),
        max_taps,
        ..SfwDeconvConfig::default()
    };
    let mut taps = extract_er_via_sliding_frank_wolfe(ir_l, ir_r, sr, &cfg);
    let n = ir_l.len().min(ir_r.len());
    let scale_to_48k = 48_000.0 / sr.max(8_000.0);
    if taps.len() < max_taps
        && n > min_lag + 3
        && let (Some(dl), Some(tl)) = (dry_l, target_l)
        && dl.len() >= 128
        && tl.len() >= 128
    {
        let (innov_l, innov_r, ar_whitened) =
            sfw::compute_whitened_er_innovation(ir_l, ir_r, min_lag);
        let gcc_taps =
            crate::solver::seeders::seed_sparse_er_from_gcc_phat(dl, dl, tl, tl, sr, max_taps);
        let max_host_48k = ((super::erb_grid::T_REFL_VF_MAX_DELAY_48K / scale_to_48k).floor()
            as usize)
            .max(min_lag)
            .min(n.saturating_sub(3));
        for mut t in gcc_taps {
            if taps.len() >= max_taps {
                break;
            }
            let lag_host_f = t.delay_samples_48k / scale_to_48k;
            let lag_host = lag_host_f.round() as usize;
            if lag_host < min_lag
                || lag_host > max_host_48k
                || taps.iter().any(|existing| {
                    ((existing.delay_samples_48k / scale_to_48k) - lag_host_f).abs() < 6.0
                })
            {
                continue;
            }
            let gl = innov_l[lag_host];
            let gr = innov_r[lag_host];
            let e_lag = gl * gl + gr * gr;
            if gl.abs().max(gr.abs()) < 1.0e-2 {
                continue;
            }
            if ar_whitened {
                let lo = lag_host.saturating_sub(20).max(min_lag);
                let hi = (lag_host + 20).min(max_host_48k);
                let mut bg_sum = 0.0_f64;
                let mut bg_cnt = 0_usize;
                for k in lo..=hi {
                    if k.abs_diff(lag_host) >= 4 {
                        bg_sum += innov_l[k] * innov_l[k] + innov_r[k] * innov_r[k];
                        bg_cnt += 1;
                    }
                }
                let bg_mean = if bg_cnt > 0 {
                    bg_sum / (bg_cnt as f64)
                } else {
                    0.0
                };
                if e_lag < bg_mean * 12.0 {
                    continue;
                }
            }
            t.delay_samples_48k = t
                .delay_samples_48k
                .clamp(1.0, super::erb_grid::T_REFL_VF_MAX_DELAY_48K);
            t.gain_l = gl.clamp(-4.0, 4.0);
            t.gain_r = gr.clamp(-4.0, 4.0);
            taps.push(t);
        }
    }
    taps
}

/// Extracts sorted active/excited frequencies (`weights > 1e-9`) for grid-observability checks.
fn collect_active_freqs(freqs_hz: &[f64], weights: &[f64]) -> Vec<f64> {
    let n = freqs_hz.len().min(weights.len());
    (0..n)
        .filter(|&i| weights[i].is_finite() && weights[i] > 1.0e-9 && freqs_hz[i].is_finite())
        .map(|i| freqs_hz[i])
        .collect()
}

/// Clamps refined coupled modal poles against the active-grid observability floor
/// [`local_grid_min_k`] and, whenever any `k` is raised, immediately re-solves linear `(g0, w_lp,
/// w_bp)` weights on the reflection-deconvolved spectrum so `hc_after` remains consistent.
#[allow(clippy::too_many_arguments)]
pub(super) fn clamp_modal_poles_to_grid_floor_and_refit(
    cur_cab: &mut PostModalFit,
    cur_er: &[SparseErTapF64],
    freqs: &[f64],
    h_l: &[[f64; 2]],
    h_r: &[[f64; 2]],
    weights: &[f64],
    sr: f64,
    core_sr: f64,
    ridge_rel: f64,
) -> Result<Vec<RelocatedModalPole>, TrainError> {
    let active_freqs = collect_active_freqs(freqs, weights);
    let mut k_clamped = false;
    let poles_cur: Vec<RelocatedModalPole> = cur_cab
        .biquads
        .iter_mut()
        .map(|b| {
            let fc = 2.0_f64.powf(b.log2_fc_hz).clamp(15.0, 0.47 * core_sr);
            let min_k = local_grid_min_k(fc, &active_freqs);
            if b.k < min_k {
                b.k = min_k;
                k_clamped = true;
            }
            RelocatedModalPole {
                g: (PI * fc / core_sr).tan(),
                log2_fc_hz: b.log2_fc_hz,
                k: b.k,
            }
        })
        .collect();
    if k_clamped {
        let dec = deconvolve_er_per_channel(h_l, h_r, cur_er, freqs, weights, sr);
        let w_dec: Vec<f64> = dec
            .w_l
            .iter()
            .zip(&dec.w_r)
            .map(|(&wl, &wr)| 0.5 * (wl + wr))
            .collect();
        *cur_cab = fit_post_modal_and_g0(
            &poles_cur, freqs, &dec.h_l, &dec.h_r, &w_dec, core_sr, ridge_rel,
        )?;
    }
    Ok(poles_cur)
}

/// Prunes converged `er_taps`, expands bilinear speaker-cone $\times$ room cross-product taps up
/// to `max_pool_taps`, and refits `cab_fit` whenever auxiliary ER identification ran or cross-term
/// expansion improves complex fit error (reverting cross-terms if they degrade fit accuracy).
#[allow(clippy::too_many_arguments)]
pub(super) fn finalize_expanded_er_and_modal_fit(
    cab_fit: &mut PostModalFit,
    er_taps: &mut Vec<SparseErTapF64>,
    used_aux_er: bool,
    freqs: &[f64],
    h_l: &[[f64; 2]],
    h_r: &[[f64; 2]],
    weights: &[f64],
    sr: f64,
    core_sr: f64,
    n_modal: usize,
    max_er: usize,
    max_pool_taps: usize,
    vf_iters: usize,
    ridge_rel: f64,
) -> Result<Vec<SparseErTapF64>, TrainError> {
    prune_and_sort_er_taps(er_taps);
    let base_er_len = er_taps.len();
    let base_er_taps = er_taps.clone();
    let base_fit_err = complex_fit_metrics(
        cab_fit.g0_lr,
        &cab_fit.biquads,
        &base_er_taps,
        freqs,
        h_l,
        h_r,
        weights,
        sr,
        core_sr,
    )
    .0;
    let mut er_pool = expand_factored_er_pool_with_cross_terms(er_taps, sr, max_pool_taps);
    *er_taps = er_pool[..er_pool.len().min(max_er)].to_vec();
    if n_modal > 0 && (used_aux_er || er_taps.len() > base_er_len) {
        let dec_f = deconvolve_er_per_channel(h_l, h_r, er_taps, freqs, weights, sr);
        let w_f: Vec<f64> = dec_f
            .w_l
            .iter()
            .zip(&dec_f.w_r)
            .map(|(&wl, &wr)| 0.5 * (wl + wr))
            .collect();
        let cand_cab = fit_refined_post_modal(
            freqs,
            &dec_f.h_l,
            &dec_f.h_r,
            &w_f,
            core_sr,
            n_modal,
            vf_iters.max(4),
            ridge_rel,
        )?;
        let cand_err = complex_fit_metrics(
            cand_cab.g0_lr,
            &cand_cab.biquads,
            er_taps,
            freqs,
            h_l,
            h_r,
            weights,
            sr,
            core_sr,
        )
        .0;
        if used_aux_er || cand_err <= base_fit_err + 0.1 {
            *cab_fit = cand_cab;
        } else {
            *er_taps = base_er_taps.clone();
            er_pool = base_er_taps;
        }
    }
    Ok(er_pool)
}
