//! Unfrozen Wiener–Hammerstein pre- vs. post-clip spectral factorization combining Schoukens
//! odd-random multisine unexcited distortion bins (`|Y(w_unexc)|`) with cross-stem common LTI
//! transfer invariance (`{ReferencePivot} U K_anchor`), causal cepstral/Hilbert minimum-phase
//! recovery, and ZDF `TPT-SVF` `Strip 0` `L_0` / `L_0 -> L_1` warm-start fitting while feeding
//! `H_post` into `Strip 0` post-clip `[L_4 -> M_4 -> L_5]` + `[16..64]` `1x` `T` reflections
//! (`ADR-0030`, `REQ-1.6`, `REQ-1.9`, `ref[train.pipeline.physics-probe]`,
//! `ref[train.capture.attention-and-qualification]`).

mod cross_stem;
pub mod parafac;
mod pre_svf;
mod unexcited;

use core::f64::consts::{LN_2, PI};

pub use parafac::{
    FARADAY_DIFF_CORNER_HZ, FARADAY_LP_CORNER_HZ, FARADAY_SEED_HYST_ETA, FARADAY_SEED_HYST_RHO,
    FaradayIronDetection, PARAFAC_ERB_BANDS, PARAFAC_ERB_MAX_HZ, PARAFAC_ERB_MIN_HZ,
    PARAFAC_MAX_RANK, ParafacBranchSpectrum, ParafacCoreSolution, ParafacGfrfResult,
    RegressedGfrfTensor24, build_parafac_erb_grid, detect_faraday_iron_flux,
    factorize_gfrf_parafac_from_multisine, factorize_gfrf_tensor_24,
    regress_gfrf_tensor_24_from_multisine, seed_strip_faraday_iron, seed_strip_parafac_multibranch,
    solve_jennrich_parafac_24x24x24,
};
pub use pre_svf::{seed_strip_l0_from_pre_spectrum, seed_strip_two_stage_pre_cascade};
pub use unexcited::{
    ALLPASS_TOMO_ETA_RIDGE, ALLPASS_TOMO_GN_STEPS, ALLPASS_TOMO_MAX_ABS_A,
    ALLPASS_TOMO_MIN_ODD_SNR_DB, CubicImAllpassTomography, MAX_ALLPASS_TOMO_POLES,
    PreAllpassBiquadSection, eval_allpass_cascade_at_freqs, seed_strip_l0_l1_allpass_sections,
};

use crate::error::TrainError;
use crate::losses::fft::Radix2FftPlan;
use crate::solver::model::StereoTrainingPairs;

use super::erb_grid::{BlaStimulusFraming, ErbSpectrum2048, hz_to_erb};
use cross_stem::{extract_cross_stem_common_ln_mag, fuse_and_normalize_pre_ln_mag};
use unexcited::{estimate_unexcited_wh_channel, extract_stereo_unexcited_dfts};

/// Minimum per-bin unexcited-to-excited output power ratio (`-40 dB`) required to begin activating
/// nonlinear Wiener–Hammerstein post-clip factorization (`0.0` weight on pure-LTI targets).
pub(super) const UNEXC_DIST_MIN_POWER_RATIO: f64 = 1.0e-4;

/// Per-bin unexcited-to-excited output power ratio (`-26 dB`) at which unexcited distortion bins
/// carry full unit confidence in the post-clip envelope estimate.
pub(super) const UNEXC_DIST_FULL_POWER_RATIO: f64 = 2.5e-3;

/// Cepstral FFT size (`4,096`) for causal Hilbert minimum-phase pre-filter phase reconstruction.
const MIN_PHASE_CEPSTRUM_FFT_LEN: usize = 4_096;

/// Maximum pre-clip attenuation (`-24.08 dB`, `1/16`) permitted in regularized quotient `H_BLA / H_post`.
pub(super) const MIN_LN_PRE_GAIN: f64 = -4.0 * LN_2;

/// Maximum pre-clip boost (`+12.04 dB`, `4x`) permitted in regularized quotient `H_BLA / H_post`.
pub(super) const MAX_LN_PRE_GAIN: f64 = 2.0 * LN_2;

/// Minimum peak-to-trough log-magnitude excursion (`0.75 dB`) for marking `split_active = true`.
const MIN_ACTIVE_PRE_EXCURSION_LN: f64 = 0.75 * core::f64::consts::LN_10 / 20.0;

/// ERB Gaussian smoothing bandwidth (`0.75` ERB) for unexcited distortion envelope regression.
pub(super) const UNEXC_SMOOTH_SIGMA_ERB: f64 = 0.75;

const _: () = {
    assert!(UNEXC_DIST_MIN_POWER_RATIO > 0.0);
    assert!(UNEXC_DIST_FULL_POWER_RATIO > UNEXC_DIST_MIN_POWER_RATIO);
    assert!(MIN_PHASE_CEPSTRUM_FFT_LEN.is_power_of_two() && MIN_PHASE_CEPSTRUM_FFT_LEN >= 1_024);
    assert!(MIN_LN_PRE_GAIN < 0.0 && MAX_LN_PRE_GAIN > 0.0);
    assert!(MIN_ACTIVE_PRE_EXCURSION_LN > 0.05 && MIN_ACTIVE_PRE_EXCURSION_LN < 0.20);
};

/// Input bundle for [`factorize_wiener_hammerstein_spectra`].
#[derive(Clone, Copy, Debug)]
pub struct WienerHammersteinSplitInput<'a> {
    /// `ReferencePivot` excited-bin (or Welch) `2,048`-bin ERB `H_BLA` spectrum.
    pub star_bla_spec: &'a ErbSpectrum2048,
    /// Optional PDC-aligned `ReferencePivot` dry/wet audio for unexcited multisine bin extraction.
    pub aligned_audio: Option<StereoTrainingPairs<'a>>,
    /// Optional explicit Schoukens periodic multisine framing (`period_fft_len`, `excited_bins`).
    pub bla_framing: Option<&'a BlaStimulusFraming>,
    /// Off-center stationary anchor-stem `H_BLA` spectra (`K_anchor` when `P >= 1`; `&[]` when `P == 0`).
    pub anchor_bla_spectra: &'a [ErbSpectrum2048],
}

/// Factorized Wiener–Hammerstein pre-clip (`Strip 0` `L_0..L_1`) and post-clip (`Strip 0`
/// `[L_4 -> M_4 -> L_5]` + `[16..64]` `1x` `T` reflections) ERB spectra.
#[derive(Clone, Debug)]
pub struct WienerHammersteinSplitResult {
    /// Post-clip target spectrum $\hat{H}_{\text{post}}(\omega)$ for `Strip 0` `[L_4 -> M_4 -> L_5]`
    /// and `1x` `T` reflections.
    pub post_spec: ErbSpectrum2048,
    /// Causal minimum-phase pre-clip `Strip 0` `L_0..L_1` target spectrum $\hat{H}_{\text{pre,mp}}(\omega)$.
    pub pre_spec: ErbSpectrum2048,
    /// Smooth confidence `[0.0, 1.0]` of unexcited-bin nonlinear intermodulation (`0.0` on pure LTI).
    pub unexcited_distortion_confidence: f64,
    /// Maximum inter-stem spectral spread in dB across `{ReferencePivot} U K_anchor` (`0.0` when `P == 0`).
    pub cross_stem_spread_db: f64,
    /// `true` when `pre_spec` carries `>= 0.75 dB` spectral shaping or recovered pre-clip allpass dispersion.
    pub split_active: bool,
    /// Measured unexcited odd-bin SNR in dB across stereo channels (`-120.0` when unframed / LTI).
    pub unexcited_odd_snr_db: f64,
    /// Recovered 2nd-order non-minimum-phase pre-clip allpass sections (`<= 2`) for `L_0..L_1`.
    pub pre_allpass_sections: Vec<PreAllpassBiquadSection>,
    /// Optional Jennrich `24 x 24 x 24` 3rd-order GFRF `CP/PARAFAC` multi-branch, clean parallel
    /// bypass (`H_BLA - sum F_r`), and `1/f` Faraday iron factorization result.
    pub parafac: Option<ParafacGfrfResult>,
}

/// Separates `star_bla_spec` into causal minimum-phase pre-clip `pre_spec` (`Strip 0` `L_0..L_1`)
/// and post-clip `post_spec` (`Strip 0` `[L_4 -> M_4 -> L_5]` + `[16..64]` `1x` `T` reflections),
/// degenerating identically to `post_spec == star_bla_spec` and `pre_spec == 1` on single-stem
/// pure-LTI targets.
pub fn factorize_wiener_hammerstein_spectra(
    inp: &WienerHammersteinSplitInput<'_>,
) -> Result<WienerHammersteinSplitResult, TrainError> {
    let spec = inp.star_bla_spec;
    let m = spec
        .freqs_hz
        .len()
        .min(spec.h_l.len())
        .min(spec.h_r.len())
        .min(spec.weights.len());
    if m < 16 {
        return Err(TrainError::InvalidDimensions {
            context: "factorize_wiener_hammerstein_spectra",
            expected: 16,
            actual: m,
        });
    }
    let freqs = &spec.freqs_hz[..m];
    let erbs: Vec<f64> = freqs.iter().map(|&f| hz_to_erb(f)).collect();
    let ell_bla_l: Vec<f64> = spec.h_l[..m].iter().map(|&c| complex_ln_mag(c)).collect();
    let ell_bla_r: Vec<f64> = spec.h_r[..m].iter().map(|&c| complex_ln_mag(c)).collect();

    // 1. Cross-stem common LTI transfer invariance across `{ReferencePivot} U K_anchor` (`P >= 1`).
    let (ell_common_l, spread_l_db) =
        extract_cross_stem_common_ln_mag(freqs, &erbs, &ell_bla_l, inp.anchor_bla_spectra, false);
    let (ell_common_r, spread_r_db) =
        extract_cross_stem_common_ln_mag(freqs, &erbs, &ell_bla_r, inp.anchor_bla_spectra, true);
    let cross_stem_spread_db = spread_l_db.max(spread_r_db);

    // 2. Phase-coherent realized-waveform unexcited Schoukens distortion-bin factorization.
    let (unexc_l, unexc_r) = match (inp.aligned_audio, inp.bla_framing) {
        (Some(audio), Some(framing)) => extract_stereo_unexcited_dfts(audio, framing)?,
        _ => (None, None),
    };
    let alpha_l = unexc_l.as_ref().map_or(0.0, |u| u.alpha_conf);
    let alpha_r = unexc_r.as_ref().map_or(0.0, |u| u.alpha_conf);
    let unexcited_distortion_confidence = alpha_l.max(alpha_r);

    let est_l = match unexc_l.as_ref() {
        Some(u) if u.alpha_conf > 0.0 => Some(estimate_unexcited_wh_channel(
            u,
            freqs,
            &erbs,
            &spec.h_l[..m],
            spec.sample_rate_hz,
        )?),
        _ => None,
    };
    let est_r = match unexc_r.as_ref() {
        Some(u) if u.alpha_conf > 0.0 => Some(estimate_unexcited_wh_channel(
            u,
            freqs,
            &erbs,
            &spec.h_r[..m],
            spec.sample_rate_hz,
        )?),
        _ => None,
    };

    // 3. Telescoping non-double-counting fusion of sharp cross-stem knob invariance + fixed pre-filter.
    let zero_vec = vec![0.0_f64; m];
    let ln_pre_l = fuse_and_normalize_pre_ln_mag(
        freqs,
        &erbs,
        &ell_bla_l,
        &ell_common_l,
        est_l.as_ref().map_or(zero_vec.as_slice(), |e| &e.ln_pre),
        alpha_l,
        !inp.anchor_bla_spectra.is_empty(),
    );
    let ln_pre_r = fuse_and_normalize_pre_ln_mag(
        freqs,
        &erbs,
        &ell_bla_r,
        &ell_common_r,
        est_r.as_ref().map_or(zero_vec.as_slice(), |e| &e.ln_pre),
        alpha_r,
        !inp.anchor_bla_spectra.is_empty(),
    );

    let unexcited_odd_snr_db = unexc_l
        .as_ref()
        .map_or(-120.0, |u| u.unexcited_odd_snr_db)
        .max(unexc_r.as_ref().map_or(-120.0, |u| u.unexcited_odd_snr_db));
    let ap_l = est_l.as_ref().filter(|e| e.allpass.active);
    let ap_r = est_r.as_ref().filter(|e| e.allpass.active);
    let pre_allpass_sections = ap_l
        .map(|e| e.allpass.sections.clone())
        .or_else(|| ap_r.map(|e| e.allpass.sections.clone()))
        .unwrap_or_default();
    let has_allpass_split = !pre_allpass_sections.is_empty();

    if !has_allpass_split
        && max_span(&ln_pre_l) < MIN_ACTIVE_PRE_EXCURSION_LN
        && max_span(&ln_pre_r) < MIN_ACTIVE_PRE_EXCURSION_LN
    {
        return Ok(WienerHammersteinSplitResult {
            post_spec: spec.clone(),
            pre_spec: ErbSpectrum2048 {
                sample_rate_hz: spec.sample_rate_hz,
                freqs_hz: freqs.to_vec(),
                h_l: vec![[1.0, 0.0]; m],
                h_r: vec![[1.0, 0.0]; m],
                weights: spec.weights[..m].to_vec(),
                ir_l: Vec::new(),
                ir_r: Vec::new(),
            },
            unexcited_distortion_confidence,
            cross_stem_spread_db,
            split_active: false,
            unexcited_odd_snr_db,
            pre_allpass_sections: Vec::new(),
            parafac: None,
        });
    }

    // 4. Reconstruct causal minimum-phase `H_pre,mp(w)`, fold in any recovered Cubic-IM allpass
    //    phase `A(e^{jw})`, and blend high-SNR excited-bin quotient `H_BLA,clean / H_pre` with
    //    direct unexcited `H_post_cal` inside pre-filter stopbands.
    let mut pre_hl = reconstruct_min_phase_transfer(freqs, &ln_pre_l, spec.sample_rate_hz)?;
    let mut pre_hr = reconstruct_min_phase_transfer(freqs, &ln_pre_r, spec.sample_rate_hz)?;
    if let Some(el) = ap_l {
        let ap = eval_allpass_cascade_at_freqs(&el.allpass.a_poles, freqs, spec.sample_rate_hz);
        for i in 0..m {
            let p = pre_hl[i];
            pre_hl[i] = [
                p[0] * ap[i][0] - p[1] * ap[i][1],
                p[0] * ap[i][1] + p[1] * ap[i][0],
            ];
        }
    }
    if let Some(er) = ap_r {
        let ap = eval_allpass_cascade_at_freqs(&er.allpass.a_poles, freqs, spec.sample_rate_hz);
        for i in 0..m {
            let p = pre_hr[i];
            pre_hr[i] = [
                p[0] * ap[i][0] - p[1] * ap[i][1],
                p[0] * ap[i][1] + p[1] * ap[i][0],
            ];
        }
    }
    let post_hl =
        build_fused_post_spectrum(&spec.h_l[..m], &pre_hl, &ln_pre_l, est_l.as_ref(), alpha_l);
    let post_hr =
        build_fused_post_spectrum(&spec.h_r[..m], &pre_hr, &ln_pre_r, est_r.as_ref(), alpha_r);

    let (ir_l, ir_r) = if !spec.ir_l.is_empty() && !spec.ir_r.is_empty() {
        let len_ir = spec.ir_l.len().min(spec.ir_r.len());
        (
            synthesize_causal_ir_from_erb(freqs, &post_hl, spec.sample_rate_hz, len_ir)?,
            synthesize_causal_ir_from_erb(freqs, &post_hr, spec.sample_rate_hz, len_ir)?,
        )
    } else {
        (Vec::new(), Vec::new())
    };

    let post_spec = ErbSpectrum2048 {
        sample_rate_hz: spec.sample_rate_hz,
        freqs_hz: freqs.to_vec(),
        h_l: post_hl,
        h_r: post_hr,
        weights: spec.weights[..m].to_vec(),
        ir_l,
        ir_r,
    };
    let parafac = unexc_l.as_ref().or(unexc_r.as_ref()).and_then(|u| {
        parafac::factorize_gfrf_parafac_from_dft(u, spec, &post_spec)
            .ok()
            .flatten()
    });

    Ok(WienerHammersteinSplitResult {
        post_spec,
        pre_spec: ErbSpectrum2048 {
            sample_rate_hz: spec.sample_rate_hz,
            freqs_hz: freqs.to_vec(),
            h_l: pre_hl,
            h_r: pre_hr,
            weights: spec.weights[..m].to_vec(),
            ir_l: Vec::new(),
            ir_r: Vec::new(),
        },
        unexcited_distortion_confidence,
        cross_stem_spread_db,
        split_active: true,
        unexcited_odd_snr_db,
        pre_allpass_sections,
        parafac,
    })
}

fn build_fused_post_spectrum(
    raw_bla: &[[f64; 2]],
    pre_mp: &[[f64; 2]],
    ln_pre: &[f64],
    unexc_est: Option<&unexcited::UnexcitedSplitEstimate>,
    alpha: f64,
) -> Vec<[f64; 2]> {
    let m = raw_bla.len().min(pre_mp.len()).min(ln_pre.len());
    let Some(est) = unexc_est.filter(|_| alpha > 0.0) else {
        return (0..m).map(|i| cdiv_reg(raw_bla[i], pre_mp[i])).collect();
    };
    let mut out = Vec::with_capacity(m);
    for i in 0..m {
        let q = cdiv_reg(est.clean_bla[i], pre_mp[i]);
        let pre_pow = (2.0 * ln_pre[i]).exp();
        let w_stop = (alpha * (0.28 / (pre_pow + 0.28))).clamp(0.0, 0.92);
        let ln_mag =
            (1.0 - w_stop) * complex_ln_mag(q) + w_stop * complex_ln_mag(est.h_post_cal[i]);
        let mag = ln_mag.exp();
        let uq = unit_phasor(q);
        let up = unit_phasor(est.h_post_cal[i]);
        let ph = if uq[0] * up[0] + uq[1] * up[1] > 0.0 {
            unit_phasor([
                (1.0 - w_stop) * uq[0] + w_stop * up[0],
                (1.0 - w_stop) * uq[1] + w_stop * up[1],
            ])
        } else {
            uq
        };
        out.push([mag * ph[0], mag * ph[1]]);
    }
    out
}

pub(super) fn normalize_passband_upper_quantile_with_offset(
    freqs_hz: &[f64],
    ln_mag: &mut [f64],
) -> f64 {
    let mut vals: Vec<f64> = freqs_hz
        .iter()
        .zip(ln_mag.iter())
        .filter(|&(&f, _)| (100.0..=12_000.0).contains(&f))
        .map(|(_, &v)| v)
        .collect();
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f64::total_cmp);
    let q85_idx = ((vals.len() - 1) * 85) / 100;
    let ref_lvl = vals[q85_idx];
    for v in ln_mag.iter_mut() {
        *v -= ref_lvl;
    }
    ref_lvl
}

pub(super) fn reconstruct_min_phase_transfer(
    freqs_hz: &[f64],
    ln_mag_erb: &[f64],
    sr: f64,
) -> Result<Vec<[f64; 2]>, TrainError> {
    let n_cep = MIN_PHASE_CEPSTRUM_FFT_LEN;
    let half = n_cep / 2;
    let df = sr / (n_cep as f64);
    let plan = Radix2FftPlan::new(n_cep)?;
    let mut c_re = vec![0.0_f64; n_cep];
    let mut c_im = vec![0.0_f64; n_cep];

    for k in 0..=half {
        let f_k = (k as f64) * df;
        let lm = interp_scalar_by_freq(freqs_hz, ln_mag_erb, f_k)
            .clamp(MIN_LN_PRE_GAIN, MAX_LN_PRE_GAIN);
        c_re[k] = lm;
        if k > 0 && k < half {
            c_re[n_cep - k] = lm;
        }
    }
    plan.ifft_in_place(&mut c_re, &mut c_im);
    for v in &mut c_re[1..half] {
        *v *= 2.0;
    }
    c_re[half + 1..].fill(0.0);
    c_im.fill(0.0);
    plan.fft_in_place(&mut c_re, &mut c_im);

    let mut out = Vec::with_capacity(freqs_hz.len());
    for (i, &f_hz) in freqs_hz.iter().enumerate() {
        let pos = (f_hz / df).clamp(0.0, half as f64);
        let k0 = (pos.floor() as usize).min(half);
        let k1 = (k0 + 1).min(half);
        let frac = pos - (k0 as f64);
        let phase = c_im[k0] + frac * (c_im[k1] - c_im[k0]);
        let mag = ln_mag_erb[i].clamp(MIN_LN_PRE_GAIN, MAX_LN_PRE_GAIN).exp();
        let (si, co) = phase.sin_cos();
        out.push([mag * co, mag * si]);
    }
    Ok(out)
}

fn synthesize_causal_ir_from_erb(
    freqs_hz: &[f64],
    h_erb: &[[f64; 2]],
    sr: f64,
    ir_len: usize,
) -> Result<Vec<f64>, TrainError> {
    let n_fft = (ir_len.saturating_mul(2))
        .next_power_of_two()
        .clamp(1_024, 16_384);
    let half = n_fft / 2;
    let df = sr / (n_fft as f64);
    let plan = Radix2FftPlan::new(n_fft)?;
    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    for k in 1..half {
        let c = interp_complex_by_freq(freqs_hz, h_erb, (k as f64) * df);
        re[k] = c[0];
        im[k] = c[1];
        re[n_fft - k] = c[0];
        im[n_fft - k] = -c[1];
    }
    re[0] = h_erb[0][0];
    plan.ifft_in_place(&mut re, &mut im);
    Ok(re[..ir_len.min(half)].to_vec())
}

pub(super) fn smooth_erb_curve(erbs: &[f64], vals: &[f64], sigma_erb: f64) -> Vec<f64> {
    let m = erbs.len().min(vals.len());
    let inv_2s2 = 0.5 / (sigma_erb * sigma_erb).max(1.0e-6);
    let radius = 3.25 * sigma_erb;
    let mut out = Vec::with_capacity(m);
    for i in 0..m {
        let e_t = erbs[i];
        let lo = erbs[..m].partition_point(|&e| e < e_t - radius);
        let hi = erbs[..m].partition_point(|&e| e <= e_t + radius);
        let (mut num, mut den) = (0.0_f64, 0.0_f64);
        for j in lo..hi {
            let de = erbs[j] - e_t;
            let w = (-de * de * inv_2s2).exp();
            num += w * vals[j];
            den += w;
        }
        out.push(if den > 0.0 { num / den } else { vals[i] });
    }
    out
}

#[inline]
pub(super) fn complex_ln_mag(c: [f64; 2]) -> f64 {
    0.5 * (c[0] * c[0] + c[1] * c[1]).max(1.0e-24).ln()
}

#[inline]
pub(super) fn cdiv_reg(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let den = (b[0] * b[0] + b[1] * b[1]).max(1.0e-24);
    [
        (a[0] * b[0] + a[1] * b[1]) / den,
        (a[1] * b[0] - a[0] * b[1]) / den,
    ]
}

#[inline]
fn unit_phasor(c: [f64; 2]) -> [f64; 2] {
    let n = (c[0] * c[0] + c[1] * c[1]).sqrt();
    if n > 1.0e-18 {
        [c[0] / n, c[1] / n]
    } else {
        [1.0, 0.0]
    }
}

pub(super) fn interp_scalar_by_freq(freqs: &[f64], vals: &[f64], f_hz: f64) -> f64 {
    let n = freqs.len().min(vals.len());
    if n == 0 {
        return 0.0;
    }
    if f_hz <= freqs[0] {
        return vals[0];
    }
    if f_hz >= freqs[n - 1] {
        return vals[n - 1];
    }
    let idx = freqs[..n].partition_point(|&f| f < f_hz);
    let i1 = idx.min(n - 1);
    let i0 = i1.saturating_sub(1);
    let df = (freqs[i1] - freqs[i0]).max(1.0e-12);
    let t = ((f_hz - freqs[i0]) / df).clamp(0.0, 1.0);
    vals[i0] + t * (vals[i1] - vals[i0])
}

pub(super) fn interp_complex_by_freq(freqs: &[f64], vals: &[[f64; 2]], f_hz: f64) -> [f64; 2] {
    let n = freqs.len().min(vals.len());
    if n == 0 {
        return [0.0, 0.0];
    }
    if f_hz <= freqs[0] {
        return vals[0];
    }
    if f_hz >= freqs[n - 1] {
        return vals[n - 1];
    }
    let idx = freqs[..n].partition_point(|&f| f < f_hz);
    let i1 = idx.min(n - 1);
    let i0 = i1.saturating_sub(1);
    let df = (freqs[i1] - freqs[i0]).max(1.0e-12);
    let t = ((f_hz - freqs[i0]) / df).clamp(0.0, 1.0);
    [
        vals[i0][0] + t * (vals[i1][0] - vals[i0][0]),
        vals[i0][1] + t * (vals[i1][1] - vals[i0][1]),
    ]
}

pub(super) fn median_in_place(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f64::total_cmp);
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

pub(super) fn smooth_log_ramp(ratio: f64, r_lo: f64, r_hi: f64) -> f64 {
    if !ratio.is_finite() || ratio <= r_lo {
        return 0.0;
    }
    if ratio >= r_hi {
        return 1.0;
    }
    let t = ((ratio.ln() - r_lo.ln()) / (r_hi.ln() - r_lo.ln())).clamp(0.0, 1.0);
    0.5 * (1.0 - (PI * t).cos())
}

fn max_span(vals: &[f64]) -> f64 {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in vals {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if lo.is_finite() && hi.is_finite() {
        hi - lo
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::solver::model::SonaV5StripF64;
    use crate::solver::vector_fit::erb_grid::{
        NUM_ERB_VF_BINS, estimate_erb_bla_spectrum_with_framing,
    };

    use super::pre_svf::eval_svf_lane_at_freq;
    use super::*;

    fn synth_pink_odd_random_multisine(sr: f64, n_per: usize) -> (Vec<f64>, BlaStimulusFraming) {
        let plan = Radix2FftPlan::new(n_per).unwrap();
        let mut excited_bins = Vec::new();
        let mut rng = 0x5EED_7200_4120_ABCD_u64;
        let mut candidate_odds: Vec<usize> = (7..=6_825).step_by(2).collect();
        for grp in candidate_odds.chunks_mut(4) {
            if grp.len() == 4 && grp[0] >= 17 {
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
        let mut sq_sum = 0.0_f64;
        for &k in &excited_bins {
            let f_hz = (k as f64) * sr / (n_per as f64);
            let a = (1.0 + (f_hz / 2_400.0).powi(2)).powf(-0.25);
            sq_sum += a * a;
        }
        let scale = 0.35 * (n_per as f64) / sq_sum.sqrt();
        for &k in &excited_bins {
            let f_hz = (k as f64) * sr / (n_per as f64);
            let a = scale * (1.0 + (f_hz / 2_400.0).powi(2)).powf(-0.25);
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let ph = ((rng >> 11) as f64) / ((1_u64 << 53) as f64) * TAU;
            let (si, co) = ph.sin_cos();
            u_re[k] = a * co;
            u_im[k] = a * si;
            u_re[n_per - k] = a * co;
            u_im[n_per - k] = -a * si;
        }
        plan.ifft_in_place(&mut u_re, &mut u_im);
        let mut two_periods = Vec::with_capacity(2 * n_per);
        two_periods.extend_from_slice(&u_re);
        two_periods.extend_from_slice(&u_re);
        let framing = BlaStimulusFraming {
            period_fft_len: Some(n_per),
            sample_range: Some((n_per, 2 * n_per)),
            excited_bins: Some(excited_bins),
        };
        (two_periods, framing)
    }

    fn apply_one_pole_hpf(sig: &[f64], fc_hz: f64, sr: f64) -> Vec<f64> {
        let g = (PI * fc_hz / sr).tan();
        let a1 = 1.0 / (1.0 + g);
        let mut s = 0.0_f64;
        sig.iter()
            .map(|&u| {
                let v = (u - s) * a1;
                let lp = g * v + s;
                s = g * v + lp;
                u - lp
            })
            .collect()
    }

    pub(super) fn eval_4x12_cab_complex(f_hz: f64, sr: f64) -> [f64; 2] {
        let biquad = |fc: f64, k: f64, cu: f64, cbp: f64, clp: f64| -> [f64; 2] {
            let g = (PI * fc / sr).tan();
            let g2 = g * g;
            let s_im = (PI * f_hz / sr).tan();
            let den = [g2 - s_im * s_im, k * g * s_im];
            let bp = cdiv_reg([0.0, g * s_im], den);
            let lp = cdiv_reg([g2, 0.0], den);
            [cu + cbp * bp[0] + clp * lp[0], cbp * bp[1] + clp * lp[1]]
        };
        let cmul =
            |a: [f64; 2], b: [f64; 2]| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
        let h_spk_hp = biquad(95.0, 0.85, 1.0, -0.85, -1.0);
        let h_cone = biquad(2_400.0, 0.65, 1.0, 0.55, 0.0);
        let h_roll = biquad(4_600.0, 1.15, 0.0, 0.0, 1.0);
        cmul(cmul(h_spk_hp, h_cone), h_roll)
    }

    fn apply_4x12_cab_time(sig: &[f64], sr: f64) -> Vec<f64> {
        let step_svf = |inp: &[f64], fc: f64, k: f64, cu: f64, cbp: f64, clp: f64| -> Vec<f64> {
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
        let s1 = step_svf(sig, 95.0, 0.85, 1.0, -0.85, -1.0);
        let s2 = step_svf(&s1, 2_400.0, 0.65, 1.0, 0.55, 0.0);
        step_svf(&s2, 4_600.0, 1.15, 0.0, 0.0, 1.0)
    }

    #[test]
    fn test_unexcited_bin_wh_split_separates_720hz_pre_hpf_from_4x12_cab_and_degenerates_on_lti() {
        let sr = 48_000.0;
        let n_per = 16_384;
        let (dry, framing) = synth_pink_odd_random_multisine(sr, n_per);

        // 1. Pure LTI 4x12 cab (zero nonlinearity): degenerates identically to H_BLA.
        let wet_lti = apply_4x12_cab_time(&dry, sr);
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
        let res_lti = factorize_wiener_hammerstein_spectra(&WienerHammersteinSplitInput {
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
        assert!(!res_lti.split_active);
        assert_eq!(res_lti.unexcited_distortion_confidence, 0.0);
        assert_eq!(res_lti.post_spec.h_l, bla_lti.h_l);

        // 2. Fixed 720 Hz Pre-Clip HPF -> Asymmetric Clipper -> 4x12 Cab.
        let x_pre = apply_one_pole_hpf(&dry, 720.0, sr);
        let x_clip: Vec<f64> = x_pre
            .iter()
            .map(|&x| (4.5 * x + 0.12).tanh() - 0.12_f64.tanh())
            .collect();
        let wet_wh = apply_4x12_cab_time(&x_clip, sr);
        let bla_wh = estimate_erb_bla_spectrum_with_framing(
            &dry,
            &dry,
            &wet_wh,
            &wet_wh,
            sr,
            NUM_ERB_VF_BINS,
            Some(&framing),
        )
        .unwrap();
        let res_wh = factorize_wiener_hammerstein_spectra(&WienerHammersteinSplitInput {
            star_bla_spec: &bla_wh,
            aligned_audio: Some(StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &wet_wh,
                target_r: &wet_wh,
            }),
            bla_framing: Some(&framing),
            anchor_bla_spectra: &[],
        })
        .unwrap();
        assert!(res_wh.split_active);
        assert!(res_wh.unexcited_distortion_confidence > 0.85);

        let i_140 = res_wh.pre_spec.freqs_hz.partition_point(|&f| f < 140.0);
        let i_2k = res_wh.pre_spec.freqs_hz.partition_point(|&f| f < 2_000.0);
        let pre_140_db =
            20.0 * complex_ln_mag(res_wh.pre_spec.h_l[i_140]) / core::f64::consts::LN_10;
        let pre_2k_db = 20.0 * complex_ln_mag(res_wh.pre_spec.h_l[i_2k]) / core::f64::consts::LN_10;
        assert!(
            pre_2k_db - pre_140_db > 10.0,
            "expected pre_spec to capture 720 Hz HPF (>10 dB bass cut at 140 Hz), got 140Hz={pre_140_db:.2} dB vs 2kHz={pre_2k_db:.2} dB"
        );

        let cab_140_db =
            20.0 * complex_ln_mag(eval_4x12_cab_complex(140.0, sr)) / core::f64::consts::LN_10;
        let cab_2k_db =
            20.0 * complex_ln_mag(eval_4x12_cab_complex(2_000.0, sr)) / core::f64::consts::LN_10;
        let true_cab_diff_db = cab_140_db - cab_2k_db;
        let post_diff_db = 20.0
            * (complex_ln_mag(res_wh.post_spec.h_l[i_140])
                - complex_ln_mag(res_wh.post_spec.h_l[i_2k]))
            / core::f64::consts::LN_10;
        let bla_diff_db = 20.0
            * (complex_ln_mag(bla_wh.h_l[i_140]) - complex_ln_mag(bla_wh.h_l[i_2k]))
            / core::f64::consts::LN_10;
        assert!(
            (post_diff_db - true_cab_diff_db).abs() < 3.0
                && (post_diff_db - true_cab_diff_db).abs()
                    < (bla_diff_db - true_cab_diff_db).abs() - 8.0,
            "post_spec bass-to-mid ratio ({post_diff_db:.2} dB) must match true 4x12 cab ({true_cab_diff_db:.2} dB) >>8 dB closer than raw BLA ({bla_diff_db:.2} dB)"
        );

        let mut strip = SonaV5StripF64::identity();
        seed_strip_l0_from_pre_spectrum(&mut strip, &res_wh.pre_spec, sr, 2);
        let h_l0_140 = eval_svf_lane_at_freq(&strip.stages_l[0], 0, 140.0, sr * 2.0);
        let h_l0_3k = eval_svf_lane_at_freq(&strip.stages_l[0], 0, 3_000.0, sr * 2.0);
        let l0_drop_db =
            20.0 * (complex_ln_mag(h_l0_3k) - complex_ln_mag(h_l0_140)) / core::f64::consts::LN_10;
        assert!(
            l0_drop_db > 9.0,
            "seeded Strip 0 L_0 expected >9 dB HPF cut at 140 Hz, got {l0_drop_db:.2} dB"
        );
    }
}
