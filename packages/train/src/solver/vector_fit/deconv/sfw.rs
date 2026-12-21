//! Off-the-grid Sliding Frank-Wolfe (`SFW`) continuous-lag reflection deconvolution over `3`
//! causal damping templates (`bright`, `4 kHz warm`, `1.5 kHz dark`) with joint `(g, tau, p)`
//! Catmull-Rom Gauss–Newton sliding and `uplo='U'` Cholesky gain projection (`ADR-0030`,
//! `ref[train.pipeline.physics-probe]`, `ref[dsp.op-t.ring.declaration]`).
//!
//! Replaces homomorphic cepstral liftering to eliminate rahmonic ghosts (`2*tau_1`, `tau_1+tau_2`,
//! `2*tau_2`) while enforcing host-frame `[1.0, max_lag_host]` lag bounds, `|tau_i - tau_j| >= 0.75`
//! anti-coalescence, and tier-locked placement via `tier_new_t_refl_range`.

mod slide;

use dnam_vm::Tier;

use crate::solver::booster::tier_new_t_refl_range;
use crate::solver::model::{NUM_SPARSE_ER_TAPS_ULTRA, SparseErTapF64};
use crate::solver::vector_fit::erb_grid::T_REFL_VF_MAX_DELAY_48K;

pub(crate) use slide::catmull_rom_weights_and_derivs;

use slide::{
    DampTemplate, SfwAtom, build_damp_templates, select_best_template_and_lag,
    slide_atoms_joint_tau_pole_gauss_newton, solve_joint_sfw_gains,
};

/// Minimum continuous host-sample separation enforced between active SFW reflections
/// (`|tau_i - tau_j| >= 0.75` anti-coalescence guard).
pub const SFW_MIN_TAP_SEPARATION_HOST: f64 = 0.75;

/// Number of causal 1-pole HF damping templates scanned per SFW dual-certificate sweep
/// (`0 = bright p=0`, `1 = warm 4 kHz`, `2 = dark 1.5 kHz`).
pub const SFW_NUM_DAMP_TEMPLATES: usize = 3;

/// Warm template 1-pole cutoff frequency in Hz (`4,000 Hz`).
pub(super) const SFW_WARM_TEMPLATE_FC_HZ: f64 = 4_000.0;

/// Dark template 1-pole cutoff frequency in Hz (`1,500 Hz`).
pub(super) const SFW_DARK_TEMPLATE_FC_HZ: f64 = 1_500.0;

/// Maximum causal impulse support length of a damped 1-pole template atom (`48` host samples).
pub(super) const SFW_MAX_TEMPLATE_LEN: usize = 48;

/// Relative tap gain pruning floor (`max(|g_l|, |g_r|) < 1e-4 * peak_gain`).
const SFW_MIN_REL_GAIN: f64 = 1.0e-4;

const _: () = {
    assert!(SFW_MIN_TAP_SEPARATION_HOST >= 0.5 && SFW_MIN_TAP_SEPARATION_HOST <= 1.0);
    assert!(SFW_NUM_DAMP_TEMPLATES == 3);
    assert!(SFW_DARK_TEMPLATE_FC_HZ < SFW_WARM_TEMPLATE_FC_HZ);
    assert!(SFW_MAX_TEMPLATE_LEN <= 64);
};

/// Configuration for off-the-grid Sliding Frank-Wolfe (`SFW`) reflection deconvolution.
#[derive(Clone, Copy, Debug)]
pub struct SfwDeconvConfig {
    /// Minimum reflection lag in host samples (clamped to `>= 1.0` host-frame contract).
    pub min_lag_samples: usize,
    /// Maximum number of active sparse reflection taps returned (`<= 64`).
    pub max_taps: usize,
    /// Minimum dual-certificate power threshold relative to peak residual energy (`2e-3` default).
    pub rel_energy_thresh: f64,
    /// Gauss–Newton sliding iterations per newly added atom (`3` default).
    pub slide_iters_per_atom: usize,
    /// Final joint Gauss–Newton polish sweeps across all active taps (`3` default).
    pub final_polish_iters: usize,
    /// Enable causal linear AR whitening of early modal cabinet ring before SFW (`true` default).
    pub enable_ar_whitening: bool,
}

impl Default for SfwDeconvConfig {
    fn default() -> Self {
        Self {
            min_lag_samples: 8,
            max_taps: NUM_SPARSE_ER_TAPS_ULTRA,
            rel_energy_thresh: 2.0e-3,
            slide_iters_per_atom: 3,
            final_polish_iters: 3,
            enable_ar_whitening: true,
        }
    }
}

/// Computes causal linear AR(`order`) whitening filter `A(z) = 1 + sum_{k=1..=order} a_k z^-k`
/// via Levinson–Durbin on the early direct impulse window `0..512`, returning
/// `(whitened_l, whitened_r, was_whitened)` and bypassing when the early samples have negligible
/// modal ring (`<= 1e-3 * ir[0]^2`, zero rahmonic distortion).
fn whiten_early_modal_ir(ir_l: &[f64], ir_r: &[f64], min_lag: usize) -> (Vec<f64>, Vec<f64>, bool) {
    let n = ir_l.len().min(ir_r.len());
    let mut out_l = ir_l[..n].to_vec();
    let mut out_r = ir_r[..n].to_vec();
    if n < 24 {
        return (out_l, out_r, false);
    }

    let dir_end = min_lag.min(n).max(1);
    let p0 = (0..dir_end)
        .map(|t| ir_l[t] * ir_l[t] + ir_r[t] * ir_r[t])
        .fold(0.0_f64, f64::max);
    if p0 <= 1.0e-20 {
        return (out_l, out_r, false);
    }
    let norm0 = (0.5 * p0).sqrt().max(1.0e-12);
    for i in 0..n {
        out_l[i] /= norm0;
        out_r[i] /= norm0;
    }

    // Match the physical 8-biquad (16-pole) `[L_4 -> M_4 -> L_5]` modal order so Levinson-Durbin
    // whitens cabinet resonances without finite-order truncation echoes, while bypassing AR
    // whitening whenever `>= 95%` of the early impulse energy sits cleanly at lag `0`
    // (`early_ring <= 0.05 * ir[0]^2`), preventing `AR(16)` from cancelling short-lag echoes
    // (e.g. `tau = 12`) on broadband direct-tap systems.
    let order = if min_lag >= 8 { 16.min(n / 4) } else { 0 };
    if order == 0 {
        return (out_l, out_r, false);
    }

    let check_end = 16.min(min_lag.max(12)).min(n);
    let early_ring: f64 = (1..check_end)
        .map(|k| out_l[k] * out_l[k] + out_r[k] * out_r[k])
        .sum();
    if early_ring <= 5.0e-2 * (out_l[0] * out_l[0] + out_r[0] * out_r[0]) {
        return (out_l, out_r, false);
    }

    let win = n.min(512);
    let mut r_ac = vec![0.0_f64; order + 1];
    for lag in 0..=order {
        let mut acc = 0.0_f64;
        for t in lag..win {
            acc += out_l[t] * out_l[t - lag] + out_r[t] * out_r[t - lag];
        }
        r_ac[lag] = acc;
    }
    if r_ac[0] <= 1.0e-18 {
        return (out_l, out_r, false);
    }
    // `-23 dB` white-floor regularization prevents AR(16) from inverting deep LPF cabinet
    // stopbands (`> 10 kHz`) where piecewise-linear ERB interpolation ripples sit.
    r_ac[0] *= 1.0 + 5.0e-3;

    let mut a = vec![0.0_f64; order + 1];
    let mut a_prev = vec![0.0_f64; order + 1];
    a[0] = 1.0;
    let mut err = r_ac[0];
    for m in 1..=order {
        let mut num = r_ac[m];
        for j in 1..m {
            num += a[j] * r_ac[m - j];
        }
        let k_ref = (-num / err.max(1.0e-18)).clamp(-0.98, 0.98);
        a_prev[..=m].copy_from_slice(&a[..=m]);
        a[m] = k_ref;
        for j in 1..m {
            a[j] = a_prev[j] + k_ref * a_prev[m - j];
        }
        err *= (1.0 - k_ref * k_ref).max(1.0e-6);
    }

    let mut wl = vec![0.0_f64; n];
    let mut wr = vec![0.0_f64; n];
    for t in 0..n {
        let mut sl = out_l[t];
        let mut sr_v = out_r[t];
        let lim = t.min(order);
        for k in 1..=lim {
            sl += a[k] * out_l[t - k];
            sr_v += a[k] * out_r[t - k];
        }
        wl[t] = sl;
        wr[t] = sr_v;
    }
    let w0 = (0.5 * (wl[0] * wl[0] + wr[0] * wr[0])).sqrt();
    if w0 > 1.0e-6 {
        for t in 0..n {
            wl[t] /= w0;
            wr[t] /= w0;
        }
    }
    (wl, wr, true)
}

/// Computes the AR-whitened, `D(z) = 1 - 0.85 z^-1` pre-emphasized, direct-arrival-normalized
/// innovation pair `(innov_l, innov_r)` used to validate long-lag `GCC-PHAT` fallback taps
/// without false positives on unwhitened cabinet modal ring (`ADR-0030`).
pub(super) fn compute_whitened_er_innovation(
    ir_l: &[f64],
    ir_r: &[f64],
    min_lag: usize,
) -> (Vec<f64>, Vec<f64>, bool) {
    let n = ir_l.len().min(ir_r.len());
    if n == 0 {
        return (Vec::new(), Vec::new(), false);
    }
    let (wl, wr, ar_whitened) = whiten_early_modal_ir(ir_l, ir_r, min_lag);
    if !ar_whitened {
        return (wl, wr, false);
    }
    let mut dl = vec![0.0_f64; n];
    let mut dr = vec![0.0_f64; n];
    dl[0] = wl[0];
    dr[0] = wr[0];
    for i in 1..n {
        dl[i] = wl[i] - 0.85 * wl[i - 1];
        dr[i] = wr[i] - 0.85 * wr[i - 1];
    }
    let dir_end = min_lag.min(n).max(1);
    let d0 = (0..dir_end)
        .map(|t| (0.5 * (dl[t] * dl[t] + dr[t] * dr[t])).sqrt())
        .fold(0.0_f64, f64::max);
    if d0 > 1.0e-6 {
        for i in 0..n {
            dl[i] /= d0;
            dr[i] /= d0;
        }
    }
    (dl, dr, true)
}

/// Scans `3` causal damping templates in `O(n)` via exact reverse 1-pole recursion, returning
/// `(best_lag_int, best_dual_energy)` while enforcing anti-coalescence and optional local
/// background contrast on AR-whitened modal impulse responses.
#[allow(clippy::too_many_arguments)]
fn scan_dual_certificate(
    res_l: &[f64],
    res_r: &[f64],
    templates: &[DampTemplate; SFW_NUM_DAMP_TEMPLATES],
    active: &[SfwAtom],
    min_lag: usize,
    max_lag: usize,
    ar_whitened: bool,
    cl_buf: &mut [f64],
    cr_buf: &mut [f64],
) -> Option<(usize, f64)> {
    let n = res_l.len().min(res_r.len());
    if max_lag < min_lag || max_lag >= n {
        return None;
    }

    if ar_whitened {
        let mut e_onset = vec![0.0_f64; n];
        for i in min_lag..=max_lag {
            e_onset[i] = res_l[i] * res_l[i] + res_r[i] * res_r[i];
        }
        let min_sep = SFW_MIN_TAP_SEPARATION_HOST.max(8.0);
        let mut best_e = 0.0_f64;
        let mut best_lag = 0_usize;
        for lag in (min_lag + 1)..max_lag {
            let lf = lag as f64;
            if active.iter().any(|a| (a.tau - lf).abs() < min_sep) {
                continue;
            }
            let e = e_onset[lag];
            if e <= best_e || e < e_onset[lag - 1] || e < e_onset[lag + 1] {
                continue;
            }
            let lo = lag.saturating_sub(20).max(min_lag);
            let hi = (lag + 20).min(max_lag);
            let mut bg_sum = 0.0_f64;
            let mut bg_cnt = 0_usize;
            for (k, &ek) in e_onset.iter().enumerate().take(hi + 1).skip(lo) {
                if k.abs_diff(lag) >= 4 {
                    bg_sum += ek;
                    bg_cnt += 1;
                }
            }
            let bg_mean = if bg_cnt > 0 {
                bg_sum / (bg_cnt as f64)
            } else {
                0.0
            };
            if e < bg_mean * 12.0 {
                continue;
            }
            best_e = e;
            best_lag = lag;
        }
        return (best_e > 1.0e-12).then_some((best_lag, best_e));
    }

    let mut best_e = 0.0_f64;
    let mut best_lag = 0_usize;

    for tmpl in templates {
        if tmpl.pole <= 1.0e-12 {
            cl_buf[..n].copy_from_slice(&res_l[..n]);
            cr_buf[..n].copy_from_slice(&res_r[..n]);
        } else {
            let p = tmpl.pole;
            let one_m_p = 1.0 - p;
            let mut acc_l = 0.0_f64;
            let mut acc_r = 0.0_f64;
            for i in (0..n).rev() {
                acc_l = one_m_p * res_l[i] + p * acc_l;
                acc_r = one_m_p * res_r[i] + p * acc_r;
                cl_buf[i] = acc_l;
                cr_buf[i] = acc_r;
            }
        }

        let inv_n2 = tmpl.inv_norm_sq;
        for lag in min_lag..=max_lag {
            let lf = lag as f64;
            if active
                .iter()
                .any(|a| (a.tau - lf).abs() < SFW_MIN_TAP_SEPARATION_HOST)
            {
                continue;
            }
            let e = (cl_buf[lag] * cl_buf[lag] + cr_buf[lag] * cr_buf[lag]) * inv_n2;
            if e <= best_e {
                continue;
            }
            // Reject broad finite-window FFT leakage sidelobe clusters while leaving isolated
            // clean IR echoes (`bg_mean ~ 0`) and damped room arrivals untouched.
            let lo = lag.saturating_sub(24).max(min_lag);
            let hi = (lag + 24).min(max_lag);
            let mut bg_sum = 0.0_f64;
            let mut bg_cnt = 0_usize;
            for k in lo..=hi {
                if k.abs_diff(lag) >= 6 {
                    bg_sum += (cl_buf[k] * cl_buf[k] + cr_buf[k] * cr_buf[k]) * inv_n2;
                    bg_cnt += 1;
                }
            }
            let bg_mean = if bg_cnt > 0 {
                bg_sum / (bg_cnt as f64)
            } else {
                0.0
            };
            if bg_mean > 1.0e-6 && e < bg_mean * 6.0 {
                continue;
            }
            best_e = e;
            best_lag = lag;
        }
    }

    (best_e > 1.0e-14).then_some((best_lag, best_e))
}

/// Extracts continuous-lag `1x` `T` early reflections via off-the-grid Sliding Frank-Wolfe
/// (`SFW`) over `3` causal damping templates (`bright`, `4 kHz`, `1.5 kHz`) with joint `(g, tau, p)`
/// Gauss–Newton sliding, returning taps sorted by descending stereo energy with
/// `delay_samples_48k in [1.0, T_REFL_VF_MAX_DELAY_48K]` and `|tau_i - tau_j| >= 0.75` host
/// samples (`0` cepstral rahmonic ghosts, `< 0.8 ms`).
#[must_use]
pub fn extract_er_via_sliding_frank_wolfe(
    ir_l: &[f64],
    ir_r: &[f64],
    sample_rate_hz: f64,
    cfg: &SfwDeconvConfig,
) -> Vec<SparseErTapF64> {
    let n = ir_l.len().min(ir_r.len());
    let sr = sample_rate_hz.clamp(8_000.0, 384_000.0);
    let max_taps = cfg.max_taps.min(NUM_SPARSE_ER_TAPS_ULTRA);
    let min_lag = cfg.min_lag_samples.max(1);
    if max_taps == 0 || n <= min_lag + 3 {
        return Vec::new();
    }

    let scale_to_48k = 48_000.0 / sr;
    let max_host_48k = ((T_REFL_VF_MAX_DELAY_48K / scale_to_48k).floor() as usize).max(min_lag);
    let max_lag = max_host_48k.min(n.saturating_sub(3));
    if max_lag < min_lag {
        return Vec::new();
    }
    let min_lag_host = min_lag as f64;
    let max_lag_host = max_lag as f64;

    let (mut sig_l, mut sig_r, ar_whitened) = if cfg.enable_ar_whitening {
        compute_whitened_er_innovation(ir_l, ir_r, min_lag)
    } else {
        let p0 = (0.5 * (ir_l[0] * ir_l[0] + ir_r[0] * ir_r[0])).sqrt();
        let inv = if p0 > 1.0e-12 { 1.0 / p0 } else { 1.0 };
        (
            ir_l[..n].iter().map(|&v| v * inv).collect(),
            ir_r[..n].iter().map(|&v| v * inv).collect(),
            false,
        )
    };

    let (h_dir_l_buf, h_dir_r_buf) = if ar_whitened {
        let dir_len = min_lag.min(16).min(n);
        (sig_l[..dir_len].to_vec(), sig_r[..dir_len].to_vec())
    } else {
        (Vec::new(), Vec::new())
    };
    let h_dir = if ar_whitened && !h_dir_l_buf.is_empty() {
        Some((h_dir_l_buf.as_slice(), h_dir_r_buf.as_slice()))
    } else {
        None
    };

    for i in 0..min_lag {
        sig_l[i] = 0.0;
        sig_r[i] = 0.0;
    }

    let templates = build_damp_templates(sr);
    let mut res_l = sig_l.clone();
    let mut res_r = sig_r.clone();
    let mut cl_buf = vec![0.0_f64; n];
    let mut cr_buf = vec![0.0_f64; n];
    let mut atoms: Vec<SfwAtom> = Vec::with_capacity(max_taps);

    let mut ref_peak_e = 0.0_f64;
    let rel_thresh = cfg.rel_energy_thresh.clamp(1.0e-6, 0.25);
    // Physical energy floor relative to the unit-RMS direct arrival (`sig[0]` energy = 2.0) so
    // pure LTI / memoryless impulse responses never populate reflection taps from Welch noise.
    let min_abs_peak_e = if ar_whitened { 8.0e-5 } else { 2.5e-4 };

    for _step in 0..max_taps {
        let Some((lag_int, peak_e)) = scan_dual_certificate(
            &res_l,
            &res_r,
            &templates,
            &atoms,
            min_lag,
            max_lag,
            ar_whitened,
            &mut cl_buf,
            &mut cr_buf,
        ) else {
            break;
        };
        if peak_e < min_abs_peak_e {
            break;
        }
        if ref_peak_e == 0.0 {
            ref_peak_e = peak_e;
        }
        if peak_e < ref_peak_e * rel_thresh {
            break;
        }

        let (pole_init, tau_init) = select_best_template_and_lag(
            &res_l,
            &res_r,
            &templates,
            &atoms,
            lag_int,
            min_lag_host,
            max_lag_host,
            h_dir,
        );
        if atoms
            .iter()
            .any(|a| (a.tau - tau_init).abs() < SFW_MIN_TAP_SEPARATION_HOST)
        {
            break;
        }
        atoms.push(SfwAtom {
            tau: tau_init,
            pole: pole_init,
            gain_l: 0.0,
            gain_r: 0.0,
        });

        solve_joint_sfw_gains(&sig_l, &sig_r, &mut atoms, &mut res_l, &mut res_r, h_dir);
        slide_atoms_joint_tau_pole_gauss_newton(
            &mut atoms,
            &mut res_l,
            &mut res_r,
            min_lag_host,
            max_lag_host,
            cfg.slide_iters_per_atom,
            h_dir,
        );
        solve_joint_sfw_gains(&sig_l, &sig_r, &mut atoms, &mut res_l, &mut res_r, h_dir);
    }

    if !atoms.is_empty() && cfg.final_polish_iters > 0 {
        slide_atoms_joint_tau_pole_gauss_newton(
            &mut atoms,
            &mut res_l,
            &mut res_r,
            min_lag_host,
            max_lag_host,
            cfg.final_polish_iters,
            h_dir,
        );
        solve_joint_sfw_gains(&sig_l, &sig_r, &mut atoms, &mut res_l, &mut res_r, h_dir);
    }

    let peak_gain = atoms
        .iter()
        .map(|a| a.gain_l.abs().max(a.gain_r.abs()))
        .fold(0.0_f64, f64::max);
    let min_gain = (peak_gain * SFW_MIN_REL_GAIN).max(1.0e-6);

    let mut out: Vec<SparseErTapF64> = atoms
        .into_iter()
        .filter(|a| a.gain_l.abs().max(a.gain_r.abs()) >= min_gain)
        .map(|a| SparseErTapF64 {
            delay_samples_48k: (a.tau * scale_to_48k).clamp(1.0, T_REFL_VF_MAX_DELAY_48K),
            gain_l: a.gain_l.clamp(-4.0, 4.0),
            gain_r: a.gain_r.clamp(-4.0, 4.0),
            damp_log2_fc_hz: super::pole_to_log2_fc(a.pole, sr),
        })
        .collect();

    out.sort_by(|a, b| {
        let ea = a.gain_l * a.gain_l + a.gain_r * a.gain_r;
        let eb = b.gain_l * b.gain_l + b.gain_r * b.gain_r;
        eb.total_cmp(&ea)
    });
    out
}

/// Writes SFW-extracted reflection taps strictly into the active tier's unlocked bank slice
/// `tier_new_t_refl_range(tier)`, leaving all lower-tier locked taps bit-exact untouched.
pub fn lock_sfw_taps_to_tier_range(
    sfw_taps: &[SparseErTapF64],
    dst_bank: &mut [SparseErTapF64; NUM_SPARSE_ER_TAPS_ULTRA],
    tier: Tier,
) -> usize {
    let range = tier_new_t_refl_range(tier);
    let mut written = 0_usize;
    for (slot, dst) in dst_bank[range.clone()].iter_mut().enumerate() {
        if let Some(&tap) = sfw_taps.get(slot) {
            *dst = tap;
            written += 1;
        } else {
            *dst = SparseErTapF64::default();
        }
    }
    written
}

#[cfg(test)]
mod tests {
    use super::*;
    use slide::{SFW_ATOM_BUF_LEN, eval_atom_and_derivs};

    #[test]
    fn test_sfw_recovers_subsample_two_echoes_with_zero_rahmonic_ghosts_and_tier_lock() {
        let sr = 48_000.0;
        let n = 512_usize;
        let mut ir_l = vec![0.0_f64; n];
        let mut ir_r = vec![0.0_f64; n];
        ir_l[0] = 1.0;
        ir_r[0] = 1.0;

        // Synthesize 2 sub-sample echoes: bright @ 42.35 and continuous 2.6 kHz damped @ 97.70.
        let p2 = (-core::f64::consts::TAU * 2_600.0 / sr).exp();
        let mut a1 = [0.0_f64; SFW_ATOM_BUF_LEN];
        let mut a2 = [0.0_f64; SFW_ATOM_BUF_LEN];
        let mut dt = [0.0_f64; SFW_ATOM_BUF_LEN];
        let mut dp = [0.0_f64; SFW_ATOM_BUF_LEN];
        let (st1, ln1) = eval_atom_and_derivs(42.35, 0.0, n, &mut a1, &mut dt, &mut dp);
        let (st2, ln2) = eval_atom_and_derivs(97.70, p2, n, &mut a2, &mut dt, &mut dp);
        for k in 0..ln1 {
            ir_l[st1 + k] += 0.45 * a1[k];
            ir_r[st1 + k] += -0.35 * a1[k];
        }
        for k in 0..ln2 {
            ir_l[st2 + k] += -0.30 * a2[k];
            ir_r[st2 + k] += 0.28 * a2[k];
        }

        let cfg = SfwDeconvConfig {
            min_lag_samples: 4,
            max_taps: 16,
            ..SfwDeconvConfig::default()
        };
        let taps = extract_er_via_sliding_frank_wolfe(&ir_l, &ir_r, sr, &cfg);
        assert_eq!(
            taps.len(),
            2,
            "SFW must recover exact 2 echoes with 0 rahmonic ghosts, got {taps:?}"
        );
        let t1 = taps
            .iter()
            .find(|t| (t.delay_samples_48k - 42.35).abs() < 0.03)
            .expect("echo 1 at 42.35");
        let t2 = taps
            .iter()
            .find(|t| (t.delay_samples_48k - 97.70).abs() < 0.03)
            .expect("echo 2 at 97.70");
        assert!((t1.gain_l - 0.45).abs() < 0.02 && (t1.gain_r + 0.35).abs() < 0.02);
        assert!((t2.gain_l + 0.30).abs() < 0.02 && (t2.gain_r - 0.28).abs() < 0.02);
        let fc2_est = 2.0_f64.powf(t2.damp_log2_fc_hz);
        assert!(
            (fc2_est - 2_600.0).abs() < 120.0,
            "continuous joint (tau,p) sliding should recover ~2600 Hz, got {fc2_est:.1} Hz"
        );

        // Verify zero rahmonic ghosts at 2*tau1 (84.7), tau1+tau2 (140.05), 2*tau2 (195.4).
        for ghost in [84.7_f64, 140.05, 195.4] {
            assert!(
                taps.iter()
                    .all(|t| (t.delay_samples_48k - ghost).abs() > 2.0),
                "unexpected rahmonic ghost near {ghost}: {taps:?}"
            );
        }

        // Verify tier-range locking leaves Lite [0..16] untouched when locking into Full [16..32].
        let mut bank = [SparseErTapF64::default(); NUM_SPARSE_ER_TAPS_ULTRA];
        bank[0].delay_samples_48k = 11.5;
        bank[0].gain_l = 0.25;
        let written = lock_sfw_taps_to_tier_range(&taps, &mut bank, Tier::Full);
        assert_eq!(written, 2);
        assert_eq!(bank[0].delay_samples_48k, 11.5);
        assert_eq!(bank[16], taps[0]);
        assert_eq!(bank[17], taps[1]);
    }
}
