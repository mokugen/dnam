//! `O(N log N)` FFT Cubic-Intermodulation Allpass Phase Tomography (`ADR-0030`, `REQ-1.6`,
//! `REQ-1.9`, `ref[train.pipeline.physics-probe]`).
//!
//! Recovers up to `M_ap <= 4` causal stable 1st-order bilinear allpass poles
//! $A(e^{j\omega}; \boldsymbol{\eta}) = \prod_{m=1}^{M_{\text{ap}}} \frac{e^{-j\omega} - a_m}{1 - a_m e^{-j\omega}}$
//! with $a_m = \tanh(\eta_m) \in (-0.98, 0.98)$ from unexcited odd-order intermodulation bins
//! using `<= 5` FFT pairs per Gauss–Newton step (`4` steps, `< 0.8 ms`, zero $O(M^3)$ bin-triplet
//! sums) and maps recovered 2nd-order sections onto `Strip 0` `L_0..L_1` ZDF `TPT-SVF` stages
//! (`c_u = 1.0, c_lp = 0.0, c_bp = -2.0 * k`).

mod fft_gn;

use core::f64::consts::{PI, TAU};

use dnam_kernels::{MAX_LTV_TPT_K_BASE, MIN_TPT_G};

use crate::error::TrainError;
use crate::losses::fft::Radix2FftPlan;
use crate::solver::model::{MAX_LOG2_FC_HZ, MIN_LOG2_FC_HZ, SonaV5StripF64, StripLStageF64};

use super::super::{cdiv_reg, interp_complex_by_freq};
use super::UnexcitedChannelDft;
use fft_gn::{AllpassFftWorkspace, eval_allpass_residual_only, run_single_gn_step_4poles};

/// Maximum number of 1st-order bilinear allpass poles recovered by Cubic-IM tomography (`<= 4`).
pub const MAX_ALLPASS_TOMO_POLES: usize = 4;

/// Minimum odd unexcited-bin SNR (`10.0 dB`) required to activate Cubic-IM allpass tomography.
pub const ALLPASS_TOMO_MIN_ODD_SNR_DB: f64 = 10.0;

/// Tikhonov ridge regularization (`1e-3`) on unconstrained allpass coordinates `eta`.
pub const ALLPASS_TOMO_ETA_RIDGE: f64 = 1.0e-3;

/// Number of Gauss–Newton iterations executed per tomography solve (`4` steps, `< 0.8 ms`).
pub const ALLPASS_TOMO_GN_STEPS: usize = 4;

/// Stability bound on 1st-order allpass pole radius `|a_m| <= 0.98` (`a_m = tanh(eta_m)`).
pub const ALLPASS_TOMO_MAX_ABS_A: f64 = 0.98;

/// Minimum normalized complex odd-IM residual reduction (`1.5 dB`) over `A === 1` required to
/// commit recovered non-minimum-phase allpass dispersion.
const ALLPASS_MIN_IMPROVEMENT_DB: f64 = 1.5;

/// Gauge-triviality threshold below which a pole `|a_m|` acts as pure 1-sample delay (`z^-1`).
const ALLPASS_TRIVIAL_DELAY_ABS_A: f64 = 0.08;

/// Upper bound on unconstrained coordinate `eta` matching `tanh(eta) <= 0.98`.
const MAX_ETA_BOUND: f64 = 2.297_559_925_067_295; // atanh(0.98)

const _: () = {
    assert!(MAX_ALLPASS_TOMO_POLES == 4);
    assert!(ALLPASS_TOMO_MIN_ODD_SNR_DB == 10.0);
    assert!(ALLPASS_TOMO_ETA_RIDGE > 0.0 && ALLPASS_TOMO_ETA_RIDGE <= 1.0e-2);
    assert!(ALLPASS_TOMO_GN_STEPS == 4);
    assert!(ALLPASS_TOMO_MAX_ABS_A > 0.95 && ALLPASS_TOMO_MAX_ABS_A < 1.0);
};

/// Recovered 2nd-order causal allpass section ready for `Strip 0` `L_0..L_1` (`c_u = 1, c_lp = 0, c_bp = -2 * k`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreAllpassBiquadSection {
    /// Bilinear center frequency $f_c$ in Hz at the capture sample rate.
    pub fc_hz: f64,
    /// Damping ratio $k = (g_1 + g_2) / \sqrt{g_1 g_2} \in [2.0, \text{MAX\_LTV\_TPT\_K\_BASE}]$.
    pub k: f64,
    /// Underlying pair of real 1st-order allpass poles `[a_0, a_1]` in `(-0.98, 0.98)`.
    pub a_poles: [f64; 2],
}

/// Output of `O(N log N)` Cubic-Intermodulation Allpass Phase Tomography.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CubicImAllpassTomography {
    /// `true` when odd unexcited SNR cleared `> 10.0 dB` and recovered non-minimum-phase dispersion.
    pub active: bool,
    /// Measured unexcited odd-bin SNR in dB used to gate tomography.
    pub unexcited_odd_snr_db: f64,
    /// Active 1st-order allpass pole radii `a_m = tanh(eta_m) in (-0.98, 0.98)`.
    pub a_poles: Vec<f64>,
    /// Paired 2nd-order allpass sections (`<= 2`) for `L_0..L_1` seeding.
    pub sections: Vec<PreAllpassBiquadSection>,
    /// Closed-form optimal real cubic intermodulation gain `c_3`.
    pub c3_gain: f64,
    /// Unexcited odd-bin complex residual reduction over minimum-phase `A === 1` in dB.
    pub residual_improvement_db: f64,
}

/// Evaluates the causal stable allpass cascade
/// $A(e^{j\omega}) = \prod_m \frac{e^{-j\omega} - a_m}{1 - a_m e^{-j\omega}}$ across `freqs_hz`.
#[must_use]
pub fn eval_allpass_cascade_at_freqs(
    a_poles: &[f64],
    freqs_hz: &[f64],
    sample_rate_hz: f64,
) -> Vec<[f64; 2]> {
    let sr = sample_rate_hz.max(8_000.0);
    freqs_hz
        .iter()
        .map(|&f| eval_allpass_cascade_at_w(a_poles, TAU * f / sr))
        .collect()
}

#[inline]
fn eval_allpass_cascade_at_w(a_poles: &[f64], w: f64) -> [f64; 2] {
    let (sw, cw) = w.sin_cos();
    let mut acc = [1.0_f64, 0.0];
    for &a_raw in a_poles {
        let a = a_raw.clamp(-ALLPASS_TOMO_MAX_ABS_A, ALLPASS_TOMO_MAX_ABS_A);
        // (e^{-jw} - a) / (1 - a e^{-jw}) = ((cw - a) - j sw) / ((1 - a cw) + j a sw)
        let nr = cw - a;
        let ni = -sw;
        let dr = 1.0 - a * cw;
        let di = a * sw;
        let inv_d = 1.0 / (dr * dr + di * di).max(1.0e-24);
        let ar = (nr * dr + ni * di) * inv_d;
        let ai = (ni * dr - nr * di) * inv_d;
        acc = [acc[0] * ar - acc[1] * ai, acc[0] * ai + acc[1] * ar];
    }
    acc
}

/// Maps up to `2` recovered 2nd-order allpass sections onto `Strip 0` `L_0..L_1` via exact
/// ZDF `TPT-SVF` allpass taps (`c_u = 1.0, c_lp = 0.0, c_bp = -2.0 * k`), preserving unity
/// magnitude `|H(e^{jw})| === 1.0` across `0..Nyquist` (`ADR-0030`, `ref[train.pipeline.physics-probe]`).
///
/// When `sections.len() >= 2`, `L_0` receives section 0, `L_1` receives section 1, and `S_0` is set
/// to linear bypass (`lin_mix = 1.0`) while moving its nonlinear settings onto `S_1`.
pub fn seed_strip_l0_l1_allpass_sections(
    strip: &mut SonaV5StripF64,
    sections: &[PreAllpassBiquadSection],
    sample_rate_hz: f64,
    oversample_factor: u16,
) {
    if sections.is_empty() {
        return;
    }
    let f_s_core = sample_rate_hz.max(8_000.0) * f64::from(oversample_factor.max(1));
    let max_k = f64::from(MAX_LTV_TPT_K_BASE);
    let build_stage = |sec: &PreAllpassBiquadSection| -> StripLStageF64 {
        let sr_h = sample_rate_hz.max(8_000.0);
        let pole_to_fc = |a: f64| -> f64 {
            let ac = a.clamp(-ALLPASS_TOMO_MAX_ABS_A, ALLPASS_TOMO_MAX_ABS_A);
            let g_host = ((1.0 - ac) / (1.0 + ac)).max(1.0e-5);
            (g_host.atan() * sr_h / PI).clamp(20.0, 0.45 * f_s_core)
        };
        let g_a = (PI * pole_to_fc(sec.a_poles[0]) / f_s_core)
            .tan()
            .max(f64::from(MIN_TPT_G));
        let g_b = (PI * pole_to_fc(sec.a_poles[1]) / f_s_core)
            .tan()
            .max(f64::from(MIN_TPT_G));
        let g = (g_a * g_b).sqrt().max(f64::from(MIN_TPT_G));
        let fc = (g.atan() * f_s_core / PI).clamp(20.0, 0.45 * f_s_core);
        let k = ((g_a + g_b) / g).clamp(0.25, max_k);
        let log2_fc = fc.log2().clamp(MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
        StripLStageF64 {
            log2_fc_hz: [log2_fc; 4],
            k: [k; 4],
            env_w_g: [0.0; 4],
            p_w_g: [0.0; 4],
            env_w_k: [0.0; 4],
            c_u: [1.0; 4],
            c_lp: [0.0; 4],
            c_bp: [-2.0 * k; 4],
        }
    };

    strip.stages_l[0] = build_stage(&sections[0]);
    if sections.len() >= 2 {
        strip.stages_l[1] = build_stage(&sections[1]);
        strip.stages_s[1] = strip.stages_s[0];
        strip.stages_s[0].drive = [1.0; 4];
        strip.stages_s[0].lin_mix = [1.0; 4];
        strip.stages_s[0].g_even = [0.0; 4];
        strip.stages_s[0].wf_mix = [0.0; 4];
    }
}

/// Runs `O(N log N)` FFT Cubic-Intermodulation Allpass Phase Tomography over a single channel's
/// periodic Schoukens multisine DFT `u`, dividing out minimum-phase post-clip transfer
/// `H_post_0 = raw_h_erb / h_pre_mp` and solving `4` Gauss–Newton steps (`<= 5` FFT pairs/step).
pub(super) fn estimate_cubic_im_allpass_tomography(
    u: &UnexcitedChannelDft,
    freqs_hz: &[f64],
    h_pre_mp: &[[f64; 2]],
    raw_h_erb: &[[f64; 2]],
    sr: f64,
) -> Result<CubicImAllpassTomography, TrainError> {
    let snr_db = u.unexcited_odd_snr_db;
    if snr_db <= ALLPASS_TOMO_MIN_ODD_SNR_DB || u.odd_unexc_bins.len() < 16 || u.exc_bins.len() < 16
    {
        return Ok(CubicImAllpassTomography {
            unexcited_odd_snr_db: snr_db,
            ..CubicImAllpassTomography::default()
        });
    }

    let n_fft = u.n_fft;
    let half = n_fft / 2;
    let df = sr / (n_fft as f64);
    let plan = Radix2FftPlan::new(n_fft)?;

    // Build minimum-phase pre-filtered excitation X_0(k) = U(k) * H_pre_mp(k) on excited bins,
    // and normalized unexcited odd-bin target Y_tilde(k) = Y(k) / (H_BLA(k) / H_pre_mp(k)).
    let mut x0_spec = vec![[0.0_f64; 2]; half + 1];
    for &k in &u.exc_bins {
        let f_k = (k as f64) * df;
        let hp = interp_complex_by_freq(freqs_hz, h_pre_mp, f_k);
        let uk = u.u_mean[k];
        x0_spec[k] = [uk[0] * hp[0] - uk[1] * hp[1], uk[0] * hp[1] + uk[1] * hp[0]];
    }

    let mut post0_sq_max = 0.0_f64;
    let mut post0_at_odd = Vec::with_capacity(u.odd_unexc_bins.len());
    for &k in &u.odd_unexc_bins {
        let f_k = (k as f64) * df;
        let h_bla = interp_complex_by_freq(freqs_hz, raw_h_erb, f_k);
        let h_pre = interp_complex_by_freq(freqs_hz, h_pre_mp, f_k);
        let h_post0 = cdiv_reg(h_bla, h_pre);
        let p2 = h_post0[0] * h_post0[0] + h_post0[1] * h_post0[1];
        post0_sq_max = post0_sq_max.max(p2);
        post0_at_odd.push((k, h_post0, p2));
    }
    if post0_sq_max <= 1.0e-24 {
        return Ok(CubicImAllpassTomography {
            unexcited_odd_snr_db: snr_db,
            ..CubicImAllpassTomography::default()
        });
    }
    let post0_floor = post0_sq_max * 1.0e-4;
    let mut active_odd: Vec<(usize, [f64; 2], f64)> = Vec::with_capacity(post0_at_odd.len());
    let mut y_norm_sq = 0.0_f64;
    for (k, h_post0, p2) in post0_at_odd {
        if p2 < post0_floor {
            continue;
        }
        let yt = cdiv_reg(u.y_mean[k], h_post0);
        let w = (p2 / (p2 + post0_floor)).min(1.0);
        y_norm_sq += w * (yt[0] * yt[0] + yt[1] * yt[1]);
        active_odd.push((k, yt, w));
    }
    if active_odd.len() < 16 || y_norm_sq <= 1.0e-24 {
        return Ok(CubicImAllpassTomography {
            unexcited_odd_snr_db: snr_db,
            ..CubicImAllpassTomography::default()
        });
    }

    // Precompute sin/cos at DFT bins `0..=half`.
    let mut cos_bin = vec![0.0_f64; half + 1];
    let mut sin_bin = vec![0.0_f64; half + 1];
    for k in 0..=half {
        let (s, c) = (TAU * (k as f64) / (n_fft as f64)).sin_cos();
        cos_bin[k] = c;
        sin_bin[k] = s;
    }

    let mut ws = AllpassFftWorkspace::new(n_fft);
    // Baseline evaluation at A === 1 (`a_poles = []`).
    let (base_err_norm, base_c3) = eval_allpass_residual_only(
        &plan,
        &mut ws,
        &x0_spec,
        &u.exc_bins,
        &active_odd,
        y_norm_sq,
        &cos_bin,
        &sin_bin,
        &[],
    );
    if !base_err_norm.is_finite() || base_err_norm <= 1.0e-6 {
        return Ok(CubicImAllpassTomography {
            active: false,
            unexcited_odd_snr_db: snr_db,
            a_poles: Vec::new(),
            sections: Vec::new(),
            c3_gain: base_c3,
            residual_improvement_db: 0.0,
        });
    }

    // Run 4 Gauss-Newton steps for M_ap = 4 staggered audio-band 1st-order allpass poles
    // (`<= 3` packed complex FFT pairs per GN step, strictly `<= 5` FFT pairs/step).
    let init_fcs_hz = [320.0_f64, 950.0, 2_400.0, 6_000.0];
    let mut eta = [0.0_f64; MAX_ALLPASS_TOMO_POLES];
    for m in 0..MAX_ALLPASS_TOMO_POLES {
        let g_init = (PI * init_fcs_hz[m].min(0.42 * sr) / sr).tan();
        let a_init = ((1.0 - g_init) / (1.0 + g_init))
            .clamp(-ALLPASS_TOMO_MAX_ABS_A, ALLPASS_TOMO_MAX_ABS_A);
        eta[m] = a_init.atanh().clamp(-MAX_ETA_BOUND, MAX_ETA_BOUND);
    }

    let mut best_eta = eta;
    let mut best_obj = f64::INFINITY;
    let mut best_c3 = base_c3;
    let mut a_buf = [0.0_f64; MAX_ALLPASS_TOMO_POLES];

    for _step in 0..ALLPASS_TOMO_GN_STEPS {
        for m in 0..MAX_ALLPASS_TOMO_POLES {
            a_buf[m] = eta[m]
                .tanh()
                .clamp(-ALLPASS_TOMO_MAX_ABS_A, ALLPASS_TOMO_MAX_ABS_A);
        }
        let step_out = run_single_gn_step_4poles(
            &plan,
            &mut ws,
            &x0_spec,
            &u.exc_bins,
            &active_odd,
            y_norm_sq,
            &cos_bin,
            &sin_bin,
            &eta,
            &a_buf,
        );
        let obj_cur =
            step_out.err_norm + ALLPASS_TOMO_ETA_RIDGE * eta.iter().map(|&e| e * e).sum::<f64>();
        if obj_cur < best_obj {
            best_obj = obj_cur;
            best_eta = eta;
            best_c3 = step_out.c3;
        }
        let max_d = step_out
            .delta_eta
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        if !max_d.is_finite() || max_d <= 1.0e-5 {
            break;
        }
        let scale = if max_d > 0.75 { 0.75 / max_d } else { 1.0 };
        for m in 0..MAX_ALLPASS_TOMO_POLES {
            eta[m] = (eta[m] + scale * step_out.delta_eta[m]).clamp(-MAX_ETA_BOUND, MAX_ETA_BOUND);
        }
    }

    // Score final iterate after the 4th step so we keep the strictly best iterate.
    let final_a: Vec<f64> = eta
        .iter()
        .map(|&e| {
            e.tanh()
                .clamp(-ALLPASS_TOMO_MAX_ABS_A, ALLPASS_TOMO_MAX_ABS_A)
        })
        .collect();
    let (final_err, final_c3) = eval_allpass_residual_only(
        &plan,
        &mut ws,
        &x0_spec,
        &u.exc_bins,
        &active_odd,
        y_norm_sq,
        &cos_bin,
        &sin_bin,
        &final_a,
    );
    let final_obj = final_err + ALLPASS_TOMO_ETA_RIDGE * eta.iter().map(|&e| e * e).sum::<f64>();
    if final_obj < best_obj {
        best_eta = eta;
        best_c3 = final_c3;
    }

    // Prune gauge-trivial pure-delay (`|a_m| < 0.08`) or near-Nyquist-identity (`a_m < -0.90`) poles
    // and select the cleanest 2nd-order pair configuration (`0`, `1`, or `2` sections).
    let mut raw_a: Vec<f64> = best_eta
        .iter()
        .map(|&e| {
            e.tanh()
                .clamp(-ALLPASS_TOMO_MAX_ABS_A, ALLPASS_TOMO_MAX_ABS_A)
        })
        .filter(|&a| a.abs() >= ALLPASS_TRIVIAL_DELAY_ABS_A && a > -0.90)
        .collect();
    raw_a.sort_by(|a, b| b.total_cmp(a)); // ascending corner frequency (larger a -> lower fc)

    if raw_a.len() < 2 {
        return Ok(CubicImAllpassTomography {
            active: false,
            unexcited_odd_snr_db: snr_db,
            a_poles: Vec::new(),
            sections: Vec::new(),
            c3_gain: base_c3,
            residual_improvement_db: 0.0,
        });
    }

    // Compare best 1-section (2 poles) vs full 2-section (4 poles, if 4 active) to prevent
    // overfitting extra sections onto a single 2nd-order LR4 crossover.
    let mut best_poles = Vec::new();
    let mut best_pruned_err = base_err_norm;
    let mut best_pruned_c3 = best_c3;

    if raw_a.len() >= 4 {
        let p4 = vec![raw_a[0], raw_a[1], raw_a[2], raw_a[3]];
        let (e4, c4) = eval_allpass_residual_only(
            &plan,
            &mut ws,
            &x0_spec,
            &u.exc_bins,
            &active_odd,
            y_norm_sq,
            &cos_bin,
            &sin_bin,
            &p4,
        );
        if e4 < best_pruned_err {
            best_pruned_err = e4;
            best_pruned_c3 = c4;
            best_poles = p4;
        }
    }

    // Check every adjacent 2-pole pair (and top-2 poles) to see if a single 2nd-order section
    // explains the dispersion within 0.25 dB of the 4-pole fit.
    let mut best_pair: Option<(Vec<f64>, f64, f64)> = None;
    for i in 0..raw_a.len() {
        for j in (i + 1)..raw_a.len() {
            let p2 = vec![raw_a[i], raw_a[j]];
            let (e2, c2) = eval_allpass_residual_only(
                &plan,
                &mut ws,
                &x0_spec,
                &u.exc_bins,
                &active_odd,
                y_norm_sq,
                &cos_bin,
                &sin_bin,
                &p2,
            );
            if best_pair.as_ref().is_none_or(|bp| e2 < bp.1) {
                best_pair = Some((p2, e2, c2));
            }
        }
    }
    if let Some((p2, e2, c2)) = best_pair
        && (best_poles.is_empty() || e2 <= best_pruned_err * 1.06)
    {
        best_pruned_err = e2;
        best_pruned_c3 = c2;
        best_poles = p2;
    }

    let improvement_db = 10.0 * (base_err_norm.max(1.0e-18) / best_pruned_err.max(1.0e-18)).log10();
    if best_poles.len() < 2 || improvement_db < ALLPASS_MIN_IMPROVEMENT_DB {
        return Ok(CubicImAllpassTomography {
            active: false,
            unexcited_odd_snr_db: snr_db,
            a_poles: Vec::new(),
            sections: Vec::new(),
            c3_gain: base_c3,
            residual_improvement_db: improvement_db.max(0.0),
        });
    }

    let sections = pair_poles_into_biquad_sections(&best_poles, sr);
    Ok(CubicImAllpassTomography {
        active: !sections.is_empty(),
        unexcited_odd_snr_db: snr_db,
        a_poles: best_poles,
        sections,
        c3_gain: best_pruned_c3,
        residual_improvement_db: improvement_db,
    })
}

fn pair_poles_into_biquad_sections(a_poles: &[f64], sr: f64) -> Vec<PreAllpassBiquadSection> {
    let mut sorted = a_poles.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let mut out = Vec::with_capacity(sorted.len() / 2);
    for &[a0_raw, a1_raw] in sorted.as_chunks::<2>().0 {
        let a0 = a0_raw.clamp(-ALLPASS_TOMO_MAX_ABS_A, ALLPASS_TOMO_MAX_ABS_A);
        let a1 = a1_raw.clamp(-ALLPASS_TOMO_MAX_ABS_A, ALLPASS_TOMO_MAX_ABS_A);
        let g0 = ((1.0 - a0) / (1.0 + a0)).max(1.0e-5);
        let g1 = ((1.0 - a1) / (1.0 + a1)).max(1.0e-5);
        let g = (g0 * g1).sqrt();
        let fc_hz = (g.atan() * sr / PI).clamp(20.0, 0.45 * sr);
        let k = ((g0 + g1) / g).clamp(2.0, f64::from(MAX_LTV_TPT_K_BASE));
        out.push(PreAllpassBiquadSection {
            fc_hz,
            k,
            a_poles: [a0, a1],
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::vector_fit::wh_split::pre_svf::eval_svf_lane_at_freq;

    #[test]
    fn test_allpass_tomography_recovers_lr4_pre_clip_dispersion_and_gates_low_snr() {
        use crate::solver::model::StereoTrainingPairs;
        use crate::solver::vector_fit::erb_grid::{
            BlaStimulusFraming, NUM_ERB_VF_BINS, estimate_erb_bla_spectrum_with_framing,
        };
        use crate::solver::vector_fit::wh_split::{
            WienerHammersteinSplitInput, factorize_wiener_hammerstein_spectra,
        };

        let sr = 48_000.0;
        let n_per = 4_096_usize;
        let plan = Radix2FftPlan::new(n_per).unwrap();
        let mut excited_bins = Vec::new();
        let mut rng = 0x5EED_A119_4800_1234_u64;
        let max_k = ((16_000.0 * (n_per as f64) / sr) as usize).min(n_per / 2 - 2);
        let mut odds: Vec<usize> = (3..=max_k).step_by(2).collect();
        for grp in odds.chunks_mut(4) {
            if grp.len() == 4 && grp[0] >= 9 {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let omit = ((rng >> 33) as usize) % 4;
                for (j, &k) in grp.iter().enumerate() {
                    if j != omit {
                        excited_bins.push(k);
                    }
                }
            } else {
                excited_bins.extend_from_slice(&*grp);
            }
        }
        let mut u_re = vec![0.0_f64; n_per];
        let mut u_im = vec![0.0_f64; n_per];
        let scale = 0.32 * (n_per as f64) / (excited_bins.len() as f64).sqrt();
        for &k in &excited_bins {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let ph = ((rng >> 11) as f64) / ((1_u64 << 53) as f64) * TAU;
            let (si, co) = ph.sin_cos();
            u_re[k] = scale * co;
            u_im[k] = scale * si;
            u_re[n_per - k] = scale * co;
            u_im[n_per - k] = -scale * si;
        }
        plan.ifft_in_place(&mut u_re, &mut u_im);
        let mut dry = Vec::with_capacity(2 * n_per);
        dry.extend_from_slice(&u_re);
        dry.extend_from_slice(&u_re);
        let framing = BlaStimulusFraming {
            period_fft_len: Some(n_per),
            sample_range: Some((n_per, 2 * n_per)),
            excited_bins: Some(excited_bins),
        };

        // True flat-magnitude LR4 crossover allpass (fc = 1,200 Hz, k = sqrt(2)) -> cubic clipper -> LPF cab.
        let apply_svf = |inp: &[f64], fc: f64, k: f64, cu: f64, cbp: f64, clp: f64| -> Vec<f64> {
            let g = (PI * fc / sr).tan();
            let a1 = 1.0 / (1.0 + g * (g + k));
            let a2 = g * a1;
            let a3 = g * a2;
            let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
            inp.iter()
                .map(|&u| {
                    let v3 = u - s2;
                    let v1 = a1 * s1 + a2 * v3;
                    let v2 = s2 + a2 * s1 + a3 * v3;
                    s1 = 2.0 * v1 - s1;
                    s2 = 2.0 * v2 - s2;
                    cu * u + cbp * v1 + clp * v2
                })
                .collect()
        };
        let k_lr4 = core::f64::consts::SQRT_2;
        let x_ap = apply_svf(&dry, 1_200.0, k_lr4, 1.0, -2.0 * k_lr4, 0.0);
        let x_nl: Vec<f64> = x_ap.iter().map(|&x| (2.8 * x).tanh()).collect();
        let wet = apply_svf(&x_nl, 3_600.0, 1.1, 0.0, 0.0, 1.0);

        let bla = estimate_erb_bla_spectrum_with_framing(
            &dry,
            &dry,
            &wet,
            &wet,
            sr,
            NUM_ERB_VF_BINS,
            Some(&framing),
        )
        .unwrap();
        let wh = factorize_wiener_hammerstein_spectra(&WienerHammersteinSplitInput {
            star_bla_spec: &bla,
            aligned_audio: Some(StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &wet,
                target_r: &wet,
            }),
            bla_framing: Some(&framing),
            anchor_bla_spectra: &[],
        })
        .unwrap();
        assert!(wh.unexcited_odd_snr_db > ALLPASS_TOMO_MIN_ODD_SNR_DB);
        assert!(
            wh.split_active && !wh.pre_allpass_sections.is_empty(),
            "LR4 pre-clip allpass must activate WH split: snr={:.2} dB sections={:?}",
            wh.unexcited_odd_snr_db,
            wh.pre_allpass_sections
        );
        let rec_fc = wh.pre_allpass_sections[0].fc_hz;
        assert!(
            (rec_fc - 1_200.0).abs() / 1_200.0 < 0.25,
            "expected recovered LR4 allpass fc ~ 1200 Hz, got {rec_fc:.1} Hz (sections={:?})",
            wh.pre_allpass_sections
        );

        // Low-SNR / pure-LTI signal must remain strictly gated off (`unexcited_odd_snr_db <= 10 dB`).
        let wet_lti = apply_svf(&x_ap, 3_600.0, 1.1, 0.0, 0.0, 1.0);
        let bla_lti = estimate_erb_bla_spectrum_with_framing(
            &dry,
            &dry,
            &wet_lti,
            &wet_lti,
            sr,
            NUM_ERB_VF_BINS,
            Some(&framing),
        )
        .unwrap();
        let wh_lti = factorize_wiener_hammerstein_spectra(&WienerHammersteinSplitInput {
            star_bla_spec: &bla_lti,
            aligned_audio: Some(StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &wet_lti,
                target_r: &wet_lti,
            }),
            bla_framing: Some(&framing),
            anchor_bla_spectra: &[],
        })
        .unwrap();
        assert!(!wh_lti.split_active && wh_lti.pre_allpass_sections.is_empty());
    }

    #[test]
    fn test_allpass_svf_mapping_has_unit_magnitude_and_exact_phase() {
        let sr = 48_000.0;
        let g0 = (PI * 1_000.0 / sr).tan();
        let a = (1.0 - g0) / (1.0 + g0);
        let secs = pair_poles_into_biquad_sections(&[a, a], sr);
        assert_eq!(secs.len(), 1);
        assert!((secs[0].fc_hz - 1_000.0).abs() < 1.0);
        assert!((secs[0].k - 2.0).abs() < 1.0e-6);

        let mut strip = SonaV5StripF64::identity();
        seed_strip_l0_l1_allpass_sections(&mut strip, &secs, sr, 2);
        assert_eq!(strip.stages_l[0].c_u, [1.0; 4]);
        assert_eq!(strip.stages_l[0].c_lp, [0.0; 4]);
        assert!((strip.stages_l[0].c_bp[0] + 2.0 * strip.stages_l[0].k[0]).abs() < 1.0e-12);

        for f in [60.0_f64, 300.0, 1_000.0, 3_200.0, 11_000.0] {
            let h = eval_svf_lane_at_freq(&strip.stages_l[0], 0, f, sr * 2.0);
            let mag = (h[0] * h[0] + h[1] * h[1]).sqrt();
            assert!(
                (mag - 1.0).abs() < 1.0e-12,
                "SVF allpass must have exact unit magnitude at {f} Hz, got {mag}"
            );
        }
        // At f = fc = 1000 Hz, 2nd-order allpass phase is exactly -180 deg (-1 + 0j).
        let h_fc = eval_svf_lane_at_freq(&strip.stages_l[0], 0, 1_000.0, sr * 2.0);
        assert!((h_fc[0] + 1.0).abs() < 1.0e-3 && h_fc[1].abs() < 1.0e-3);

        // Empty sections no-op + 2-section cascade maps L_0 -> L_1 and shifts S_0 -> S_1.
        let mut strip2 = SonaV5StripF64::identity();
        strip2.stages_s[0].drive = [2.2; 4];
        strip2.stages_s[0].lin_mix = [0.0; 4];
        seed_strip_l0_l1_allpass_sections(&mut strip2, &[], sr, 2);
        assert_eq!(strip2.stages_s[0].lin_mix, [0.0; 4]);
        let g1 = (PI * 2_400.0 / sr).tan();
        let a1 = (1.0 - g1) / (1.0 + g1);
        let secs2 = pair_poles_into_biquad_sections(&[a, a, a1, a1], sr);
        assert_eq!(secs2.len(), 2);
        seed_strip_l0_l1_allpass_sections(&mut strip2, &secs2, sr, 2);
        assert_eq!(strip2.stages_s[0].lin_mix, [1.0; 4]);
        assert_eq!(strip2.stages_s[1].drive, [2.2; 4]);
        assert!((strip2.stages_l[1].c_bp[0] + 2.0 * strip2.stages_l[1].k[0]).abs() < 1.0e-12);

        // Low-SNR / zero-post / zero-y tomography guards return inactive cleanly.
        let dummy_u = UnexcitedChannelDft {
            n_fft: 256,
            u_mean: vec![[0.0; 2]; 129],
            y_mean: vec![[0.0; 2]; 129],
            suu: vec![0.0; 129],
            syy: vec![0.0; 129],
            exc_bins: (1..64).step_by(2).collect(),
            odd_unexc_bins: (3..64).step_by(4).collect(),
            even_unexc_bins: Vec::new(),
            alpha_conf: 1.0,
            odd_weight: 1.0,
            even_weight: 0.0,
            unexcited_odd_snr_db: 5.0,
        };
        let freqs = [100.0, 1_000.0, 10_000.0];
        let ones = [[1.0, 0.0]; 3];
        let zeros = [[0.0, 0.0]; 3];
        assert!(
            !estimate_cubic_im_allpass_tomography(&dummy_u, &freqs, &ones, &ones, sr)
                .unwrap()
                .active
        );
        let mut hi_snr = dummy_u;
        hi_snr.unexcited_odd_snr_db = 25.0;
        assert!(
            !estimate_cubic_im_allpass_tomography(&hi_snr, &freqs, &ones, &zeros, sr)
                .unwrap()
                .active
        );
        assert!(
            !estimate_cubic_im_allpass_tomography(&hi_snr, &freqs, &ones, &ones, sr)
                .unwrap()
                .active
        );
    }
}
