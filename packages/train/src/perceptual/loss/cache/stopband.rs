//! Domain 8 audible stopband Zwicker masking threshold builder for [`super`].

use crate::perceptual::erblet::layouts::hz_to_erb;
use crate::perceptual::erblet::{MinPhaseErbletBank, N_ERB_BANDS};

pub(super) struct StopbandBuildInput<'a> {
    pub bank: &'a MinPhaseErbletBank,
    pub half: usize,
    pub df: f64,
    pub f_hi: f64,
    pub glob_pow_tgt: &'a [f64],
    pub glob_coh: &'a [f64],
    pub erb_pow_tgt: &'a [f64; N_ERB_BANDS],
    pub aud_tot_sig: f64,
    pub glob_bin_noise: f64,
    pub ext_noise_bin: f64,
}

pub(super) fn build_stopband_bins(input: &StopbandBuildInput<'_>) -> Vec<(usize, f64, f64)> {
    let nb = input.bank.bands.len().min(N_ERB_BANDS);
    let mut erb_p_fft = [0.0_f64; N_ERB_BANDS];
    for (b_idx, dst) in erb_p_fft.iter_mut().enumerate().take(nb) {
        *dst = input.erb_pow_tgt[b_idx] * (input.bank.n_fft as f64) * 0.5;
    }
    let mut aud_peak = 0.0_f64;
    let mut stop_candidates = Vec::new();
    for k in 1..(input.half - 1) {
        let f = (k as f64) * input.df;
        if f >= 20.0 && f <= input.f_hi {
            let pt = input.glob_pow_tgt[k];
            if pt > aud_peak {
                aud_peak = pt;
            }
            if input.glob_coh[k] <= 0.15 {
                stop_candidates.push((k, f, pt));
            }
        }
    }
    let abs_mask_floor = (aud_peak * 3.162_277_660_168_379_e-8).max(input.glob_bin_noise);
    let stop_cnt = stop_candidates.len().max(1) as f64;
    let stop_scale = (1.0e-4 * input.aud_tot_sig / stop_cnt)
        .max(input.glob_bin_noise)
        .max(1.0e-18);
    let mut glob_stopband_bins = Vec::with_capacity(stop_candidates.len());
    for (k, f, pt) in stop_candidates {
        let eg = hz_to_erb(f);
        let mut mask_p = abs_mask_floor;
        let bw_erb = 24.7 * (0.00437 * f + 1.0);
        let bin_frac = (input.df / bw_erb).min(1.0);
        for b_idx in 0..nb {
            let dz = eg - input.bank.bands[b_idx].erb_center;
            let spread_db = if dz >= 0.0 { -10.0 * dz } else { 27.0 * dz };
            if spread_db > -65.0 {
                mask_p += erb_p_fft[b_idx] * bin_frac * 10.0_f64.powf((spread_db - 18.0) / 10.0);
            }
        }
        let thr = (pt + mask_p + input.ext_noise_bin)
            .max(input.glob_bin_noise)
            .max(1.0e-18);
        let norm = (thr + stop_scale).max(1.0e-18);
        glob_stopband_bins.push((k, thr, norm));
    }
    glob_stopband_bins
}

pub(super) fn build_subsonic_ref(
    glob_subsonic_bins: &[usize],
    glob_pow_tgt: &[f64],
    aud_tot_sig: f64,
    glob_bin_noise: f64,
    ext_noise_bin: f64,
) -> f64 {
    let sub_t: f64 = glob_subsonic_bins.iter().map(|&k| glob_pow_tgt[k]).sum();
    let n_sub_f = glob_subsonic_bins.len().max(1) as f64;
    let ext_sub_noise = ext_noise_bin * n_sub_f;
    (sub_t + 1.0e-6 * aud_tot_sig + ext_sub_noise)
        .max(glob_bin_noise * n_sub_f)
        .max(1.0e-18)
}
