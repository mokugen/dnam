//! Post-strip modal-to-reflection frequency-domain deconvolution and analytic Gauss–Newton
//! refinement for `[16..64]` `1x` `T` reflection delays and 1-pole HF damping (`ADR-0030`,
//! `ref[dsp.op-m.kautz.pole-extraction]`, `ref[dsp.op-t.ring.declaration]`).

use core::f64::consts::{PI, TAU};

use dnam_kernels::MAX_PARALRU_R_F32;

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::losses::fft::Radix2FftPlan;
use crate::solver::model::SparseErTapF64;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::erb_grid::{
    eval_single_t_refl_tap_phasor, eval_sparse_er_at_freqs, extract_sparse_er_candidates,
    hydrate_t_refl_tap_freq_params,
};
use super::kautz_map::{
    CoupledModalBiquadF64, ModalPoleGnCtx, SparseErErbCtx, eval_coupled_modal_at_freqs,
    refine_coupled_modal_poles_gn, solve_coupled_modal_and_g0_erb,
    solve_joint_modal_and_er_gains_dual_erb, solve_sparse_er_gains_erb,
};
use super::metrics::complex_fit_metrics;
use super::sk_solver::{RelocatedModalPole, relocate_poles_vector_fitting_stereo};

mod aux_er;
pub(super) use aux_er::identify_unbiased_er_with_aux_cabinet;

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

/// Minimum dual-rate (`Live 2x` + `Master 4x`) complex ERB residual reduction (`6.0 dB` = `4x`
/// power reduction) required to unlock short `1..=6`-sample `1x` reflections when `cur_er` is
/// already saturated (`cur_er.len() >= max_er`), recovering genuine `1x` short FIR/ITD taps
/// despite crowded multisine notch-comb ripples without inducing `(H_modal, C_short)` pole-zero
/// gauge drift on pure modal+room cabinets (`REQ-5.5`, `ref[dsp.op-t.ring.declaration]`).
const CROWDED_SHORT_LAG_MIN_DUAL_GAIN_DB: f64 = 6.0;
const _: () = assert!(
    CROWDED_SHORT_LAG_MIN_DUAL_GAIN_DB >= 3.0 && CROWDED_SHORT_LAG_MIN_DUAL_GAIN_DB <= 12.0
);

#[allow(clippy::too_many_arguments)]
fn dual_rate_complex_fit_err_db(
    cab: &PostModalFit,
    er_taps: &[SparseErTapF64],
    ctx: &SparseErErbCtx<'_>,
    sr: f64,
    core_sr: f64,
) -> f64 {
    let live_db = complex_fit_metrics(
        cab.g0_lr,
        &cab.biquads,
        er_taps,
        ctx.freqs_hz,
        ctx.h_bla_l,
        ctx.h_bla_r,
        ctx.weights,
        sr,
        core_sr,
    )
    .0;
    if sr <= 100_000.0 && (core_sr - 2.0 * sr).abs() < 1.0 {
        let m4_db = complex_fit_metrics(
            cab.g0_lr,
            &cab.biquads,
            er_taps,
            ctx.freqs_hz,
            ctx.h_bla_l,
            ctx.h_bla_r,
            ctx.weights,
            sr,
            2.0 * core_sr,
        )
        .0;
        live_db.max(m4_db)
    } else {
        live_db
    }
}

/// Injects `max_er.saturating_sub(cur_er.len()).min(6)` short-lag (`1..=6` host samples) `1x`
/// reflection candidates by default, and when `cur_er` is crowded (`cur_er.len() >= max_er`),
/// probes whether adding short lags `1..=max_er.min(6)` reduces the dual-rate ERB complex residual
/// by at least [`CROWDED_SHORT_LAG_MIN_DUAL_GAIN_DB`].
#[allow(clippy::too_many_arguments)]
pub(super) fn inject_short_lag_er_candidates(
    cur_er: &mut Vec<SparseErTapF64>,
    poles0: &[RelocatedModalPole],
    cur_cab: &PostModalFit,
    hc_0_l: &[[f64; 2]],
    hc_0_r: &[[f64; 2]],
    ctx: &SparseErErbCtx<'_>,
    core_sr: f64,
    max_er: usize,
) {
    let sr = ctx.sample_rate_hz.max(8_000.0);
    let scale_48k = 48_000.0 / sr;
    let base_short = max_er.saturating_sub(cur_er.len()).min(6);
    let n_short_slots = if base_short > 0 || max_er == 0 {
        base_short
    } else {
        let cand_short = max_er.min(6);
        let mut base_er = cur_er.clone();
        let mut aug_er = cur_er.clone();
        for short_lag in 1..=cand_short {
            let lag_host = short_lag as f64;
            let collides = cur_er.iter().any(|t| {
                t.delay_samples_48k > 0.0
                    && ((t.delay_samples_48k / scale_48k) - lag_host).abs() < 0.5
            });
            if !collides {
                aug_er.push(SparseErTapF64 {
                    delay_samples_48k: lag_host * scale_48k,
                    gain_l: 0.0,
                    gain_r: 0.0,
                    damp_log2_fc_hz: 0.0,
                });
            }
        }
        let base_sol = solve_joint_modal_and_er_gains_dual_erb(
            poles0,
            cur_cab.g0_lr,
            &cur_cab.biquads,
            ctx.freqs_hz,
            hc_0_l,
            hc_0_r,
            ctx.h_bla_l,
            ctx.h_bla_r,
            &mut base_er,
            ctx.weights,
            sr,
            core_sr,
            ctx.ridge_rel,
        );
        let aug_sol = solve_joint_modal_and_er_gains_dual_erb(
            poles0,
            cur_cab.g0_lr,
            &cur_cab.biquads,
            ctx.freqs_hz,
            hc_0_l,
            hc_0_r,
            ctx.h_bla_l,
            ctx.h_bla_r,
            &mut aug_er,
            ctx.weights,
            sr,
            core_sr,
            ctx.ridge_rel,
        );
        if let (Ok(bs), Ok(as_sol)) = (base_sol, aug_sol) {
            let err_base = dual_rate_complex_fit_err_db(
                &PostModalFit {
                    g0_lr: bs.g0_lr,
                    biquads: bs.biquads,
                },
                &base_er,
                ctx,
                sr,
                core_sr,
            );
            let err_aug = dual_rate_complex_fit_err_db(
                &PostModalFit {
                    g0_lr: as_sol.g0_lr,
                    biquads: as_sol.biquads,
                },
                &aug_er,
                ctx,
                sr,
                core_sr,
            );
            if err_aug + CROWDED_SHORT_LAG_MIN_DUAL_GAIN_DB <= err_base {
                cand_short
            } else {
                0
            }
        } else {
            0
        }
    };
    for short_lag in 1..=n_short_slots {
        let lag_host = short_lag as f64;
        let collides = cur_er.iter().any(|t| {
            t.delay_samples_48k > 0.0 && ((t.delay_samples_48k / scale_48k) - lag_host).abs() < 0.5
        });
        if !collides {
            cur_er.push(SparseErTapF64 {
                delay_samples_48k: lag_host * scale_48k,
                gain_l: 0.0,
                gain_r: 0.0,
                damp_log2_fc_hz: 0.0,
            });
        }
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
        let refined_poles: Vec<RelocatedModalPole> = fit
            .biquads
            .iter()
            .map(|b| {
                let fc = 2.0_f64.powf(b.log2_fc_hz).clamp(15.0, 0.47 * core_sr_hz);
                RelocatedModalPole {
                    g: (PI * fc / core_sr_hz).tan(),
                    log2_fc_hz: b.log2_fc_hz,
                    k: b.k,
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

/// Isolates cascaded `1x` `T` reflections using Oppenheim–Schafer homomorphic causal cepstral liftering.
#[allow(clippy::too_many_arguments)]
pub(super) fn extract_er_via_homomorphic_cepstrum(
    ir_l: &[f64],
    ir_r: &[f64],
    dry_l: Option<&[f64]>,
    target_l: Option<&[f64]>,
    sr: f64,
    min_lag: usize,
    max_taps: usize,
) -> Vec<SparseErTapF64> {
    let n = ir_l.len().min(ir_r.len());
    if n <= min_lag + 8 {
        return Vec::new();
    }
    let n_fft = (2 * n).next_power_of_two().clamp(512, 8_192);
    let Ok(plan) = Radix2FftPlan::new(n_fft) else {
        return Vec::new();
    };
    let half = n_fft / 2;

    let lifter_ch = |ir: &[f64]| -> Vec<f64> {
        let mut re = vec![0.0_f64; n_fft];
        let mut im = vec![0.0_f64; n_fft];
        re[..n].copy_from_slice(&ir[..n]);
        plan.fft_in_place(&mut re, &mut im);
        let mut max_p = 0.0_f64;
        for k in 0..=half {
            max_p = max_p.max(re[k] * re[k] + im[k] * im[k]);
        }
        let eps = (max_p * 1.0e-10).max(1.0e-20);
        for k in 0..=half {
            let p = re[k] * re[k] + im[k] * im[k];
            let lp = 0.5 * (p + eps).ln();
            re[k] = lp;
            im[k] = 0.0;
            if k > 0 && k < half {
                re[n_fft - k] = lp;
                im[n_fft - k] = 0.0;
            }
        }
        plan.ifft_in_place(&mut re, &mut im);

        let mut c_re = vec![0.0_f64; n_fft];
        let mut c_im = vec![0.0_f64; n_fft];
        let hi_lag = half.min(n);
        for k in min_lag..hi_lag {
            c_re[k] = 2.0 * re[k];
        }
        plan.fft_in_place(&mut c_re, &mut c_im);

        for k in 0..n_fft {
            let mag = c_re[k].clamp(-12.0, 12.0).exp();
            let (s, c) = c_im[k].sin_cos();
            c_re[k] = mag * c - 1.0;
            c_im[k] = mag * s;
        }
        plan.ifft_in_place(&mut c_re, &mut c_im);
        c_re[..n].to_vec()
    };

    let er_l = lifter_ch(ir_l);
    let er_r = lifter_ch(ir_r);
    extract_sparse_er_candidates(&er_l, &er_r, dry_l, target_l, sr, min_lag, max_taps)
}

/// Refines `1x` `T` reflection 1-pole damping `p_r = exp(-2*pi*fc_r/fs)` and stereo gains
/// `(gain_l, gain_r)` simultaneously via exact analytic coupled Gauss–Newton iterations over all ERB bins.
pub(crate) fn refine_sparse_er_damping_and_gains(
    taps: &mut [SparseErTapF64],
    ctx: &SparseErErbCtx<'_>,
) -> Result<(), TrainError> {
    let m = taps.len();
    if m == 0 {
        return Ok(());
    }
    let sr = ctx.sample_rate_hz.max(8_000.0);
    let n = ctx
        .freqs_hz
        .len()
        .min(ctx.h_cab_l.len())
        .min(ctx.h_cab_r.len())
        .min(ctx.h_bla_l.len())
        .min(ctx.h_bla_r.len())
        .min(ctx.weights.len());
    let max_p = f64::from(MAX_PARALRU_R_F32).min(0.985);
    let log2_10 = 10.0_f64.log2();

    let mut p_vec: Vec<f64> = taps
        .iter()
        .map(|t| {
            if t.damp_log2_fc_hz.is_finite() && t.damp_log2_fc_hz > 0.0 {
                let fc = 2.0_f64.powf(t.damp_log2_fc_hz.clamp(log2_10, 18.0));
                (-TAU * fc / sr).exp().clamp(0.0, max_p)
            } else {
                0.0
            }
        })
        .collect();
    for (t, &p) in taps.iter_mut().zip(&p_vec) {
        t.damp_log2_fc_hz = pole_to_log2_fc(p, sr);
    }
    solve_sparse_er_gains_erb(taps, ctx)?;

    let mut cos_w = vec![0.0_f64; n];
    let mut sin_w = vec![0.0_f64; n];
    let mut sw_wt = vec![0.0_f64; n];
    for i in 0..n {
        let (sw, cw) = (TAU * ctx.freqs_hz[i] / sr).sin_cos();
        cos_w[i] = cw;
        sin_w[i] = sw;
        sw_wt[i] = if ctx.weights[i] > 0.0 {
            ctx.weights[i].sqrt()
        } else {
            0.0
        };
    }
    let mut z_re = vec![0.0_f64; m * n];
    let mut z_im = vec![0.0_f64; m * n];
    for (r, tap) in taps.iter().enumerate() {
        let mut undamped = *tap;
        undamped.damp_log2_fc_hz = 0.0;
        let Some((d_int, cat_w, _)) = hydrate_t_refl_tap_freq_params(&undamped, sr) else {
            continue;
        };
        let base = r * n;
        for i in 0..n {
            let w = TAU * ctx.freqs_hz[i] / sr;
            let [zr, zi] = eval_single_t_refl_tap_phasor(d_int, cat_w, 0.0, w, sin_w[i], cos_w[i]);
            z_re[base + i] = zr;
            z_im[base + i] = zi;
        }
    }

    let dim = 3 * m;
    let mut gl_re = vec![0.0_f64; m * n];
    let mut gl_im = vec![0.0_f64; m * n];
    let mut gr_re = vec![0.0_f64; m * n];
    let mut gr_im = vec![0.0_f64; m * n];
    let mut pl_re = vec![0.0_f64; m * n];
    let mut pl_im = vec![0.0_f64; m * n];
    let mut pr_re = vec![0.0_f64; m * n];
    let mut pr_im = vec![0.0_f64; m * n];
    let mut err_l = vec![[0.0_f64; 2]; n];
    let mut err_r = vec![[0.0_f64; 2]; n];

    for _iter in 0..4 {
        for i in 0..n {
            let wt = sw_wt[i];
            err_l[i] = [
                (ctx.h_bla_l[i][0] - ctx.h_cab_l[i][0]) * wt,
                (ctx.h_bla_l[i][1] - ctx.h_cab_l[i][1]) * wt,
            ];
            err_r[i] = [
                (ctx.h_bla_r[i][0] - ctx.h_cab_r[i][0]) * wt,
                (ctx.h_bla_r[i][1] - ctx.h_cab_r[i][1]) * wt,
            ];
        }
        for (r, tap) in taps.iter().enumerate() {
            let p = p_vec[r];
            let one_m_p = 1.0 - p;
            let base = r * n;
            for i in 0..n {
                let cw = cos_w[i];
                let sw = sin_w[i];
                let wt = sw_wt[i];
                let zr = z_re[base + i];
                let zi = z_im[base + i];

                let dr = 1.0 - p * cw;
                let di = p * sw;
                let inv_d2 = 1.0 / (dr * dr + di * di).max(1.0e-24);
                let id_r = dr * inv_d2;
                let id_i = -di * inv_d2;
                let hd_r = one_m_p * id_r;
                let hd_i = one_m_p * id_i;
                let tr = zr * hd_r - zi * hd_i;
                let ti = zr * hd_i + zi * hd_r;

                let [cl_r, cl_i] = ctx.h_cab_l[i];
                let [cr_r, cr_i] = ctx.h_cab_r[i];
                let tcl_r = (tr * cl_r - ti * cl_i) * wt;
                let tcl_i = (tr * cl_i + ti * cl_r) * wt;
                let tcr_r = (tr * cr_r - ti * cr_i) * wt;
                let tcr_i = (tr * cr_i + ti * cr_r) * wt;
                gl_re[base + i] = tcl_r;
                gl_im[base + i] = tcl_i;
                gr_re[base + i] = tcr_r;
                gr_im[base + i] = tcr_i;
                err_l[i][0] -= tap.gain_l * tcl_r;
                err_l[i][1] -= tap.gain_l * tcl_i;
                err_r[i][0] -= tap.gain_r * tcr_r;
                err_r[i][1] -= tap.gain_r * tcr_i;

                let id2_r = id_r * id_r - id_i * id_i;
                let id2_i = 2.0 * id_r * id_i;
                let num_r = cw - 1.0;
                let num_i = -sw;
                let dhd_r = num_r * id2_r - num_i * id2_i;
                let dhd_i = num_r * id2_i + num_i * id2_r;
                let dtr = zr * dhd_r - zi * dhd_i;
                let dti = zr * dhd_i + zi * dhd_r;
                pl_re[base + i] = tap.gain_l * (dtr * cl_r - dti * cl_i) * wt;
                pl_im[base + i] = tap.gain_l * (dtr * cl_i + dti * cl_r) * wt;
                pr_re[base + i] = tap.gain_r * (dtr * cr_r - dti * cr_i) * wt;
                pr_im[base + i] = tap.gain_r * (dtr * cr_i + dti * cr_r) * wt;
            }
        }

        let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
        let mut rhs = vec![0.0_f64; dim];
        for c in 0..m {
            let bc = c * n;
            let mut acc_r = 0.0_f64;
            for i in 0..n {
                acc_r += gl_re[bc + i] * err_l[i][0] + gl_im[bc + i] * err_l[i][1];
            }
            rhs[c] = acc_r;
            let col_off = uplo_u_index(0, c);
            for r in 0..=c {
                let br = r * n;
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += gl_re[br + i] * gl_re[bc + i] + gl_im[br + i] * gl_im[bc + i];
                }
                gram[col_off + r] = acc;
            }
        }
        for c in 0..m {
            let bc = c * n;
            let col = m + c;
            let mut acc_r = 0.0_f64;
            for i in 0..n {
                acc_r += gr_re[bc + i] * err_r[i][0] + gr_im[bc + i] * err_r[i][1];
            }
            rhs[col] = acc_r;
            let col_off = uplo_u_index(0, col);
            for r in 0..=c {
                let br = r * n;
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += gr_re[br + i] * gr_re[bc + i] + gr_im[br + i] * gr_im[bc + i];
                }
                gram[col_off + m + r] = acc;
            }
        }
        for c in 0..m {
            let bc = c * n;
            let col = 2 * m + c;
            let mut acc_r = 0.0_f64;
            for i in 0..n {
                acc_r += pl_re[bc + i] * err_l[i][0]
                    + pl_im[bc + i] * err_l[i][1]
                    + pr_re[bc + i] * err_r[i][0]
                    + pr_im[bc + i] * err_r[i][1];
            }
            rhs[col] = acc_r;
            let col_off = uplo_u_index(0, col);
            for r in 0..m {
                let br = r * n;
                let mut acc_l = 0.0_f64;
                let mut acc_rr = 0.0_f64;
                for i in 0..n {
                    acc_l += gl_re[br + i] * pl_re[bc + i] + gl_im[br + i] * pl_im[bc + i];
                    acc_rr += gr_re[br + i] * pr_re[bc + i] + gr_im[br + i] * pr_im[bc + i];
                }
                gram[col_off + r] = acc_l;
                gram[col_off + m + r] = acc_rr;
            }
            for r in 0..=c {
                let br = r * n;
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += pl_re[br + i] * pl_re[bc + i]
                        + pl_im[br + i] * pl_im[bc + i]
                        + pr_re[br + i] * pr_re[bc + i]
                        + pr_im[br + i] * pr_im[bc + i];
                }
                gram[col_off + 2 * m + r] = acc;
            }
        }
        for c in 0..dim {
            let idx = uplo_u_index(c, c);
            gram[idx] += (gram[idx] * 1.0e-5).max(1.0e-10);
        }
        let is_short_cone: Vec<bool> = taps
            .iter()
            .map(|t| (t.delay_samples_48k * sr / 48_000.0) < 12.0)
            .collect();
        if let Ok(delta) = solve_uplo_u_cholesky(&gram, &rhs, 1.0e-12) {
            let mut max_dp = 0.0_f64;
            for r in 0..m {
                if is_short_cone[r] {
                    p_vec[r] = 0.0;
                    taps[r].damp_log2_fc_hz = 0.0;
                } else {
                    let dp = delta[2 * m + r].clamp(-0.30, 0.30);
                    max_dp = max_dp.max(dp.abs());
                    p_vec[r] = (p_vec[r] + dp).clamp(0.0, max_p);
                    taps[r].damp_log2_fc_hz = pole_to_log2_fc(p_vec[r], sr);
                }
                taps[r].gain_l = (taps[r].gain_l + delta[r].clamp(-0.5, 0.5)).clamp(-4.0, 4.0);
                taps[r].gain_r = (taps[r].gain_r + delta[m + r].clamp(-0.5, 0.5)).clamp(-4.0, 4.0);
            }
            if max_dp < 1.0e-5 {
                break;
            }
        } else {
            break;
        }
    }
    Ok(())
}

fn pole_to_log2_fc(p: f64, sr: f64) -> f64 {
    if p <= 1.0e-4 {
        0.0
    } else {
        let max_fc = 262_144.0_f64.min(4.0 * sr);
        let fc = (-sr * p.ln() / TAU).clamp(10.0, max_fc);
        fc.log2().min(18.0)
    }
}
