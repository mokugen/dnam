//! Jennrich closed-form `24 x 24 x 24` 3rd-order GFRF `CP/PARAFAC` multi-branch pre-filter,
//! clean parallel bypass (`H_BLA - sum F_r`), and `1/f` Faraday transformer-iron flux seeder
//! (`ADR-0030`, `REQ-1.6`, `REQ-1.9`, `ref[train.pipeline.physics-probe]`).

mod dense_reg;
mod faraday;
mod jennrich;

pub use faraday::{
    FARADAY_DIFF_CORNER_HZ, FARADAY_LP_CORNER_HZ, FARADAY_SEED_HYST_ETA, FARADAY_SEED_HYST_RHO,
    FaradayIronDetection, detect_faraday_iron_flux, seed_strip_faraday_iron,
    seed_strip_parafac_multibranch,
};
pub use jennrich::{PARAFAC_MAX_RANK, ParafacCoreSolution, solve_jennrich_parafac_24x24x24};

use crate::error::TrainError;
use crate::perceptual::erblet::erb_to_hz;
use crate::solver::model::StereoTrainingPairs;
use crate::solver::vector_fit::erb_grid::{BlaStimulusFraming, ErbSpectrum2048, hz_to_erb};

use super::unexcited::UnexcitedChannelDft;
use super::{cdiv_reg, interp_complex_by_freq};
use dense_reg::regress_dense_multisine_gfrf_24;
use faraday::isolate_parallel_bypass_spectrum;
use jennrich::{branch_centroid_hz, cadd, cconj, cdiv, cmul, cnorm2};

/// Number of ERB frequency bands (`24`) forming the `24 x 24 x 24` 3rd-order GFRF tensor.
pub const PARAFAC_ERB_BANDS: usize = 24;

/// Lower frequency bound (`40 Hz`) of the `24`-band PARAFAC ERB grid.
pub const PARAFAC_ERB_MIN_HZ: f64 = 40.0;

/// Upper frequency ceiling (`16,000 Hz`, clamped to `0.42 * sr`) of the `24`-band PARAFAC ERB grid.
pub const PARAFAC_ERB_MAX_HZ: f64 = 16_000.0;

/// Maximum number of excited bins below which exact sparse triplet division is executed directly
/// in frequency domain (otherwise exact coarse-to-fine dense multisine regression is used).
const SPARSE_TRIPLET_BIN_LIMIT: usize = 96;

const _: () = {
    assert!(PARAFAC_ERB_BANDS == 24);
    assert!(PARAFAC_ERB_MIN_HZ < PARAFAC_ERB_MAX_HZ);
};

/// Single recovered nonlinear pre-filter branch `F_r(w)` on the `24`-band ERB grid.
#[derive(Clone, Copy, Debug)]
pub struct ParafacBranchSpectrum {
    /// Unit-norm complex branch response `F_r` on the `24`-band ERB grid.
    pub spectrum_24: [[f64; 2]; PARAFAC_ERB_BANDS],
    /// Complex cubic tensor weight `c_r` recovered by Khatri-Rao projection.
    pub cubic_weight: [f64; 2],
    /// Complex 1st-order BLA projection scale `alpha_r` matching `H_BLA ≈ H_bypass + sum alpha_r H_post F_r`.
    pub bla_scale: [f64; 2],
    /// Spectral power centroid frequency (Hz) used for ascending lane assignment.
    pub centroid_hz: f64,
}

/// Complete Jennrich `24 x 24 x 24` 3rd-order GFRF `CP/PARAFAC` factorization output.
#[derive(Clone, Debug)]
pub struct ParafacGfrfResult {
    /// Center frequencies (Hz) of the `24`-band ERB grid.
    pub freqs_hz: [f64; PARAFAC_ERB_BANDS],
    /// Detected number of distinct pre-filter branches (`0..=4`).
    pub rank: usize,
    /// Recovered pre-filter branches (`len == rank`), sorted ascending by centroid frequency.
    pub branches: Vec<ParafacBranchSpectrum>,
    /// Leading `4` mode-1 singular values of the regressed `24 x 24 x 24` tensor.
    pub mode1_singular_values: [f64; PARAFAC_MAX_RANK],
    /// Relative Frobenius tensor reconstruction error on observed entries.
    pub rel_fit_err: f64,
    /// `true` when an unclipped parallel clean bypass `H_bypass = H_BLA - sum F_r` was isolated.
    pub bypass_active: bool,
    /// Estimated scalar parallel clean bypass gain (suitable for seeding `G_di`).
    pub bypass_gain_est: f64,
    /// Isolated clean parallel bypass complex response on the `24`-band ERB grid.
    pub bypass_spec_24: [[f64; 2]; PARAFAC_ERB_BANDS],
    /// Optional full-resolution isolated bypass spectrum `H_BLA - sum alpha_r H_post F_r`.
    pub bypass_spec_erb: Option<ErbSpectrum2048>,
    /// `1/f` Faraday transformer-iron flux-integration detection diagnostics.
    pub faraday: FaradayIronDetection,
}

/// Regressed `24 x 24 x 24` 3rd-order GFRF tensor and observation validity mask.
#[derive(Clone, Debug)]
pub struct RegressedGfrfTensor24 {
    /// Center frequencies (Hz) of the `24`-band ERB grid.
    pub freqs_hz: [f64; PARAFAC_ERB_BANDS],
    /// Flat `24 x 24 x 24` complex tensor `T[i * 576 + j * 24 + k]`.
    pub tensor: Vec<[f64; 2]>,
    /// Observation validity mask aligned with `tensor` (`true` where at least one unexcited
    /// odd-IM triplet contributed).
    pub obs_mask: Vec<bool>,
    /// Number of observed tensor entries out of `13,824`.
    pub observed_count: usize,
}

/// Builds the canonical `24`-band ERB frequency grid spanning `[40 Hz, min(16 kHz, 0.42 * sr)]`.
#[must_use]
pub fn build_parafac_erb_grid(sample_rate_hz: f64) -> [f64; PARAFAC_ERB_BANDS] {
    let sr = sample_rate_hz.max(8_000.0);
    let f_hi = PARAFAC_ERB_MAX_HZ
        .min(0.42 * sr)
        .max(PARAFAC_ERB_MIN_HZ * 2.0);
    let erb_lo = hz_to_erb(PARAFAC_ERB_MIN_HZ);
    let erb_hi = hz_to_erb(f_hi);
    let step = (erb_hi - erb_lo) / ((PARAFAC_ERB_BANDS - 1) as f64);
    let mut freqs = [0.0_f64; PARAFAC_ERB_BANDS];
    for (i, slot) in freqs.iter_mut().enumerate() {
        *slot = erb_to_hz(erb_lo + (i as f64) * step);
    }
    freqs
}

#[inline]
pub(super) fn freq_to_band24(f_hz: f64, erb_lo: f64, inv_step: f64) -> Option<usize> {
    if f_hz < PARAFAC_ERB_MIN_HZ * 0.70 {
        return None;
    }
    let idx = ((hz_to_erb(f_hz) - erb_lo) * inv_step).round() as isize;
    if (0..(PARAFAC_ERB_BANDS as isize)).contains(&idx) {
        Some(idx as usize)
    } else {
        None
    }
}

/// Regresses the `24 x 24 x 24` 3rd-order GFRF tensor
/// `T_{ijk} = H_3(w_i, w_j, -w_k) / H_post(w_i + w_j - w_k)` directly from a pre-extracted
/// [`UnexcitedChannelDft`] and post-clip ERB spectrum `h_post_erb`.
pub(super) fn regress_gfrf_tensor_24_from_dft(
    u: &UnexcitedChannelDft,
    bla_spec: Option<&ErbSpectrum2048>,
    post_freqs_hz: &[f64],
    h_post_erb: &[[f64; 2]],
    sample_rate_hz: f64,
) -> Result<RegressedGfrfTensor24, TrainError> {
    const N: usize = PARAFAC_ERB_BANDS;
    let sr = sample_rate_hz.max(8_000.0);
    let freqs_hz = build_parafac_erb_grid(sr);
    let erb_lo = hz_to_erb(freqs_hz[0]);
    let erb_hi = hz_to_erb(freqs_hz[N - 1]);
    let inv_step = ((N - 1) as f64) / (erb_hi - erb_lo).max(1.0e-6);
    let n_fft = u.n_fft;
    let half = n_fft / 2;
    let df = sr / (n_fft as f64);

    if u.exc_bins.len() > SPARSE_TRIPLET_BIN_LIMIT {
        return regress_dense_multisine_gfrf_24(
            u,
            bla_spec.map(|b| b.freqs_hz.as_slice()),
            bla_spec.map(|b| b.h_l.as_slice()),
            post_freqs_hz,
            h_post_erb,
            freqs_hz,
            erb_lo,
            inv_step,
            df,
            half,
        );
    }

    let mut is_unexc_odd = vec![false; half + 1];
    let mut z_unexc = vec![[0.0_f64; 2]; half + 1];
    for &k in &u.odd_unexc_bins {
        if k > 0 && k < half {
            is_unexc_odd[k] = true;
            let hp = interp_complex_by_freq(post_freqs_hz, h_post_erb, (k as f64) * df);
            if cnorm2(hp) > 1.0e-12 {
                z_unexc[k] = cdiv_reg(u.y_mean[k], hp);
            }
        }
    }
    Ok(regress_sparse_triplets_24(
        u,
        &z_unexc,
        &is_unexc_odd,
        freqs_hz,
        erb_lo,
        inv_step,
        df,
        half,
    ))
}

#[allow(clippy::too_many_arguments)]
fn regress_sparse_triplets_24(
    u: &UnexcitedChannelDft,
    z_unexc: &[[f64; 2]],
    is_unexc_odd: &[bool],
    freqs_hz: [f64; PARAFAC_ERB_BANDS],
    erb_lo: f64,
    inv_step: f64,
    df: f64,
    half: usize,
) -> RegressedGfrfTensor24 {
    const N: usize = PARAFAC_ERB_BANDS;
    const TOTAL: usize = N * N * N;

    let mut mapped: Vec<(usize, usize)> = Vec::with_capacity(u.exc_bins.len());
    for &k in &u.exc_bins {
        if let Some(b) = freq_to_band24((k as f64) * df, erb_lo, inv_step) {
            mapped.push((k, b));
        }
    }
    let m = mapped.len();
    let n_fft = u.n_fft;
    let fold_bin = |s: isize| -> usize {
        let r = s.rem_euclid(n_fft as isize) as usize;
        if r > half { n_fft - r } else { r }
    };
    // Count ALL three real-signal cubic IM families (including Nyquist-aliased products mod N)
    // landing on each positive bin `ku`, so collided bins are strictly excluded (`0` outliers).
    let mut hits = vec![0_u16; half + 1];
    for a in 0..m {
        let ka = mapped[a].0 as isize;
        for b in a..m {
            let kb = mapped[b].0 as isize;
            for (c, &(kc_u, _)) in mapped.iter().enumerate() {
                let kc = kc_u as isize;
                let ku_diff = fold_bin(ka + kb - kc);
                if ku_diff > 0 && ku_diff < half && is_unexc_odd[ku_diff] {
                    hits[ku_diff] = hits[ku_diff].saturating_add(1);
                }
                if c >= b {
                    let ku_sum = fold_bin(ka + kb + kc);
                    if ku_sum > 0 && ku_sum < half && is_unexc_odd[ku_sum] {
                        hits[ku_sum] = hits[ku_sum].saturating_add(1);
                    }
                }
            }
        }
    }

    let mut accum = vec![[0.0_f64; 2]; TOTAL];
    let mut w_sum = vec![0.0_f64; TOTAL];
    let n2_scale = (u.n_fft as f64) * (u.n_fft as f64);

    for a in 0..m {
        let (ka, ba) = mapped[a];
        let ua = u.u_mean[ka];
        for b in a..m {
            let (kb, bb) = mapped[b];
            let ub = u.u_mean[kb];
            let mult = if a == b { 3.0 } else { 6.0 };
            let uab = cmul(ua, ub);
            for &(kc, bc) in &mapped {
                let s_diff = (ka as isize) + (kb as isize) - (kc as isize);
                let ku = s_diff.unsigned_abs();
                if ku == 0 || ku >= half || !is_unexc_odd[ku] || hits[ku] != 1 {
                    continue;
                }
                let denom = cmul(uab, cconj(u.u_mean[kc]));
                let d_pow = cnorm2(denom);
                if d_pow <= 1.0e-24 {
                    continue;
                }
                // For negative frequency `s_diff < 0`, Hermitian symmetry gives Z[-ku] = conj(Z[ku]).
                let z_bin = if s_diff > 0 {
                    z_unexc[ku]
                } else {
                    cconj(z_unexc[ku])
                };
                let est = cdiv(
                    [z_bin[0] * n2_scale / mult, z_bin[1] * n2_scale / mult],
                    denom,
                );
                let idx1 = (ba * N + bb) * N + bc;
                accum[idx1] = cadd(accum[idx1], [d_pow * est[0], d_pow * est[1]]);
                w_sum[idx1] += d_pow;
                if ba != bb {
                    let idx2 = (bb * N + ba) * N + bc;
                    accum[idx2] = cadd(accum[idx2], [d_pow * est[0], d_pow * est[1]]);
                    w_sum[idx2] += d_pow;
                }
            }
        }
    }

    let mut tensor = vec![[0.0_f64; 2]; TOTAL];
    let mut obs_mask = vec![false; TOTAL];
    let mut observed_count = 0_usize;
    for idx in 0..TOTAL {
        if w_sum[idx] > 0.0 {
            tensor[idx] = [accum[idx][0] / w_sum[idx], accum[idx][1] / w_sum[idx]];
            obs_mask[idx] = true;
            observed_count += 1;
        }
    }
    RegressedGfrfTensor24 {
        freqs_hz,
        tensor,
        obs_mask,
        observed_count,
    }
}

fn has_active_odd_intermodulation(u: &UnexcitedChannelDft) -> bool {
    if u.odd_unexc_bins.len() < 16 {
        return false;
    }
    if u.alpha_conf > 0.0 {
        return true;
    }
    let e_exc: f64 = u.exc_bins.iter().map(|&k| u.syy[k]).sum();
    let e_odd: f64 = u.odd_unexc_bins.iter().map(|&k| u.syy[k]).sum();
    e_exc > 1.0e-24 && (e_odd / e_exc) > 1.0e-7
}

/// Regresses the `24 x 24 x 24` 3rd-order GFRF tensor directly from aligned periodic odd-random
/// multisine audio (`dry`, `wet`), framing, and post-clip ERB spectrum.
pub fn regress_gfrf_tensor_24_from_multisine(
    audio: StereoTrainingPairs<'_>,
    framing: &BlaStimulusFraming,
    post_spec: &ErbSpectrum2048,
) -> Result<Option<RegressedGfrfTensor24>, TrainError> {
    let (ch_l, ch_r) = super::unexcited::extract_stereo_unexcited_dfts(audio, framing)?;
    let Some(u) = ch_l.or(ch_r) else {
        return Ok(None);
    };
    if !has_active_odd_intermodulation(&u) {
        return Ok(None);
    }
    Ok(Some(regress_gfrf_tensor_24_from_dft(
        &u,
        None,
        &post_spec.freqs_hz,
        &post_spec.h_l,
        post_spec.sample_rate_hz,
    )?))
}

/// Runs the complete Jennrich `24 x 24 x 24` 3rd-order GFRF `CP/PARAFAC` factorization, parallel
/// clean bypass isolation (`H_BLA - sum F_r`), and `1/f` Faraday iron detection from a pre-regressed
/// tensor and `H_BLA`/`H_post` ERB spectra.
#[must_use]
pub fn factorize_gfrf_tensor_24(
    reg: &RegressedGfrfTensor24,
    bla_spec: &ErbSpectrum2048,
    post_spec: &ErbSpectrum2048,
    max_rank: usize,
) -> ParafacGfrfResult {
    const N: usize = PARAFAC_ERB_BANDS;
    let freqs_hz = reg.freqs_hz;
    let core = solve_jennrich_parafac_24x24x24(
        &reg.tensor,
        &freqs_hz,
        Some(&reg.obs_mask),
        max_rank.min(PARAFAC_MAX_RANK),
    );
    let mut h_bla_24 = [[0.0_f64; 2]; N];
    let mut h_post_24 = [[0.0_f64; 2]; N];
    for i in 0..N {
        h_bla_24[i] = interp_complex_by_freq(&bla_spec.freqs_hz, &bla_spec.h_l, freqs_hz[i]);
        h_post_24[i] = interp_complex_by_freq(&post_spec.freqs_hz, &post_spec.h_l, freqs_hz[i]);
    }

    let iso = isolate_parallel_bypass_spectrum(
        &freqs_hz,
        &core.branches,
        &h_bla_24,
        &h_post_24,
        Some(bla_spec),
        Some(post_spec),
    );

    let mut branches = Vec::with_capacity(core.rank);
    for r in 0..core.rank {
        let centroid_hz = branch_centroid_hz(&core.branches[r], &freqs_hz);
        branches.push(ParafacBranchSpectrum {
            spectrum_24: core.branches[r],
            cubic_weight: core.weights[r],
            bla_scale: iso.branch_bla_scales.get(r).copied().unwrap_or([0.0, 0.0]),
            centroid_hz,
        });
    }
    let faraday = detect_faraday_iron_flux(&freqs_hz, &branches, &h_bla_24, &h_post_24);

    ParafacGfrfResult {
        freqs_hz,
        rank: core.rank,
        branches,
        mode1_singular_values: core.mode1_singular_values,
        rel_fit_err: core.rel_fit_err,
        bypass_active: iso.bypass_active,
        bypass_gain_est: iso.bypass_gain_est,
        bypass_spec_24: iso.bypass_spec_24,
        bypass_spec_erb: iso.bypass_spec_erb,
        faraday,
    }
}

/// End-to-end `< 1.5 ms` Jennrich `24 x 24 x 24` 3rd-order GFRF `CP/PARAFAC` + clean parallel
/// bypass + `1/f` Faraday iron factorization directly from periodic odd-random multisine audio.
pub fn factorize_gfrf_parafac_from_multisine(
    audio: StereoTrainingPairs<'_>,
    framing: &BlaStimulusFraming,
    bla_spec: &ErbSpectrum2048,
    post_spec: &ErbSpectrum2048,
    max_rank: usize,
) -> Result<Option<ParafacGfrfResult>, TrainError> {
    let (ch_l, ch_r) = super::unexcited::extract_stereo_unexcited_dfts(audio, framing)?;
    let Some(u) = ch_l.or(ch_r) else {
        return Ok(None);
    };
    if !has_active_odd_intermodulation(&u) {
        return Ok(None);
    }
    let reg = regress_gfrf_tensor_24_from_dft(
        &u,
        Some(bla_spec),
        &post_spec.freqs_hz,
        &post_spec.h_l,
        post_spec.sample_rate_hz,
    )?;
    if reg.observed_count < PARAFAC_ERB_BANDS * PARAFAC_ERB_BANDS {
        return Ok(None);
    }
    Ok(Some(factorize_gfrf_tensor_24(
        &reg, bla_spec, post_spec, max_rank,
    )))
}

/// Internal fast path reusing pre-extracted [`UnexcitedChannelDft`] inside `wh_split`.
pub(super) fn factorize_gfrf_parafac_from_dft(
    u: &UnexcitedChannelDft,
    bla_spec: &ErbSpectrum2048,
    post_spec: &ErbSpectrum2048,
) -> Result<Option<ParafacGfrfResult>, TrainError> {
    if !has_active_odd_intermodulation(u) {
        return Ok(None);
    }
    let reg = regress_gfrf_tensor_24_from_dft(
        u,
        Some(bla_spec),
        &post_spec.freqs_hz,
        &post_spec.h_l,
        post_spec.sample_rate_hz,
    )?;
    if reg.observed_count < PARAFAC_ERB_BANDS * PARAFAC_ERB_BANDS {
        return Ok(None);
    }
    Ok(Some(factorize_gfrf_tensor_24(
        &reg,
        bla_spec,
        post_spec,
        PARAFAC_MAX_RANK,
    )))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::{PI, TAU};
    use std::time::Instant;

    use crate::losses::fft::Radix2FftPlan;
    use crate::solver::model::SonaV5StripF64;
    use crate::solver::vector_fit::erb_grid::build_erb_frequency_grid;

    use super::super::pre_svf::eval_svf_lane_at_freq;
    use super::*;

    /// Synthesizes a Schoukens odd-random multisine (1-of-4 odd bins omitted across `40 Hz..16 kHz`)
    /// matching DNAM's canonical Regime-1 periodic capture excitation.
    fn synth_schoukens_odd_multisine(sr: f64, n_per: usize) -> (Vec<f64>, BlaStimulusFraming) {
        let df = sr / (n_per as f64);
        let k_min = ((PARAFAC_ERB_MIN_HZ / df).floor() as usize).max(3) | 1;
        let k_max = ((PARAFAC_ERB_MAX_HZ / df).ceil() as usize).min(n_per / 2 - 3);
        let mut excited_bins = Vec::new();
        let mut rng = 0x5EED_2424_CAFE_BABE_u64;
        let odds: Vec<usize> = (k_min..=k_max).step_by(2).collect();
        for grp in odds.chunks(4) {
            if grp.len() == 4 {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let omit = ((rng >> 33) as usize) % 4;
                for (j, &k) in grp.iter().enumerate() {
                    if j != omit {
                        excited_bins.push(k);
                    }
                }
            } else {
                excited_bins.extend_from_slice(grp);
            }
        }
        let plan = Radix2FftPlan::new(n_per).unwrap();
        let mut re = vec![0.0_f64; n_per];
        let mut im = vec![0.0_f64; n_per];
        // Equal-per-ERB-band power shaping so all 24 ERB bands carry balanced excitation.
        let freqs24 = build_parafac_erb_grid(sr);
        let erb_lo = hz_to_erb(freqs24[0]);
        let erb_hi = hz_to_erb(freqs24[PARAFAC_ERB_BANDS - 1]);
        let inv_step = ((PARAFAC_ERB_BANDS - 1) as f64) / (erb_hi - erb_lo).max(1.0e-6);
        let mut band_counts = [0_usize; PARAFAC_ERB_BANDS];
        for &k in &excited_bins {
            if let Some(b) = freq_to_band24((k as f64) * df, erb_lo, inv_step) {
                band_counts[b] += 1;
            }
        }
        let mut sq = 0.0_f64;
        for &k in &excited_bins {
            let b = freq_to_band24((k as f64) * df, erb_lo, inv_step).unwrap_or(0);
            let a = 1.0 / (band_counts[b].max(1) as f64).sqrt();
            sq += a * a;
        }
        let scale = 0.30 * (n_per as f64) / sq.sqrt();
        for &k in &excited_bins {
            let b = freq_to_band24((k as f64) * df, erb_lo, inv_step).unwrap_or(0);
            let a = scale / (band_counts[b].max(1) as f64).sqrt();
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let ph = ((rng >> 11) as f64) / ((1_u64 << 53) as f64) * TAU;
            let (s, c) = ph.sin_cos();
            re[k] = a * c;
            im[k] = a * s;
            re[n_per - k] = a * c;
            im[n_per - k] = -a * s;
        }
        plan.ifft_in_place(&mut re, &mut im);
        let mut two = Vec::with_capacity(2 * n_per);
        two.extend_from_slice(&re);
        two.extend_from_slice(&re);
        let framing = BlaStimulusFraming {
            period_fft_len: Some(n_per),
            sample_range: Some((n_per, 2 * n_per)),
            excited_bins: Some(excited_bins),
        };
        (two, framing)
    }

    fn apply_svf(sig: &[f64], sr: f64, fc: f64, k: f64, cu: f64, cbp: f64, clp: f64) -> Vec<f64> {
        let g = (PI * fc / sr).tan();
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
        sig.iter()
            .map(|&u| {
                let v3 = u - s2;
                let v1 = a1 * s1 + a2 * v3;
                let v2 = s2 + a2 * s1 + a3 * v3;
                s1 = 2.0 * v1 - s1;
                s2 = 2.0 * v2 - s2;
                cu * u + cbp * v1 + clp * v2
            })
            .collect()
    }

    fn eval_svf_c(f: f64, sr: f64, fc: f64, k: f64, cu: f64, cbp: f64, clp: f64) -> [f64; 2] {
        let g = (PI * fc / sr).tan();
        let g2 = g * g;
        let s_im = (PI * f / sr).tan();
        let den = [g2 - s_im * s_im, k * g * s_im];
        let bp = cdiv_reg([0.0, g * s_im], den);
        let lp = cdiv_reg([g2, 0.0], den);
        [cu + cbp * bp[0] + clp * lp[0], cbp * bp[1] + clp * lp[1]]
    }

    fn unity_erb_spec(sr: f64) -> ErbSpectrum2048 {
        let freqs = build_erb_frequency_grid(sr, 256);
        ErbSpectrum2048 {
            sample_rate_hz: sr,
            h_l: vec![[1.0, 0.0]; freqs.len()],
            h_r: vec![[1.0, 0.0]; freqs.len()],
            weights: vec![1.0; freqs.len()],
            freqs_hz: freqs,
            ir_l: Vec::new(),
            ir_r: Vec::new(),
        }
    }

    #[test]
    fn test_parafac_recovers_lr4_crossover_parallel_bypass_and_faraday_under_1_5ms() {
        let sr = 48_000.0;
        let n_per = 16_384;
        let (dry, framing) = synth_schoukens_odd_multisine(sr, n_per);
        let unity = unity_erb_spec(sr);

        // 1. Two-branch LR4 crossover at 900 Hz feeding independent cubic clippers (no clean bypass).
        let x_lp1 = apply_svf(&dry, sr, 900.0, core::f64::consts::SQRT_2, 0.0, 0.0, 1.0);
        let x_lp = apply_svf(&x_lp1, sr, 900.0, core::f64::consts::SQRT_2, 0.0, 0.0, 1.0);
        let x_hp1 = apply_svf(
            &dry,
            sr,
            900.0,
            core::f64::consts::SQRT_2,
            1.0,
            -core::f64::consts::SQRT_2,
            -1.0,
        );
        let x_hp = apply_svf(
            &x_hp1,
            sr,
            900.0,
            core::f64::consts::SQRT_2,
            1.0,
            -core::f64::consts::SQRT_2,
            -1.0,
        );
        let wet_lr4: Vec<f64> = (0..dry.len())
            .map(|i| {
                let lo = x_lp[i] - 0.35 * x_lp[i].powi(3);
                let hi = x_hp[i] - 0.25 * x_hp[i].powi(3);
                lo + hi
            })
            .collect();
        let bla_lr4 = ErbSpectrum2048 {
            sample_rate_hz: sr,
            h_l: unity
                .freqs_hz
                .iter()
                .map(|&f| {
                    let lp1 = eval_svf_c(f, sr, 900.0, core::f64::consts::SQRT_2, 0.0, 0.0, 1.0);
                    let lp2 = cmul(lp1, lp1);
                    let hp1 = eval_svf_c(
                        f,
                        sr,
                        900.0,
                        core::f64::consts::SQRT_2,
                        1.0,
                        -core::f64::consts::SQRT_2,
                        -1.0,
                    );
                    let hp2 = cmul(hp1, hp1);
                    cadd(lp2, hp2)
                })
                .collect(),
            h_r: vec![[1.0, 0.0]; unity.freqs_hz.len()],
            weights: vec![1.0; unity.freqs_hz.len()],
            freqs_hz: unity.freqs_hz.clone(),
            ir_l: Vec::new(),
            ir_r: Vec::new(),
        };

        let pairs_lr4 = StereoTrainingPairs {
            in_l: &dry,
            in_r: &dry,
            target_l: &wet_lr4,
            target_r: &wet_lr4,
        };
        let reg_lr4 = regress_gfrf_tensor_24_from_multisine(pairs_lr4, &framing, &unity)
            .unwrap()
            .unwrap();
        let t0 = Instant::now();
        let res_lr4 = factorize_gfrf_tensor_24(&reg_lr4, &bla_lr4, &unity, 4);
        let solve_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        assert!(
            solve_ms < 1.5,
            "Jennrich 24^3 PARAFAC solve exceeded 1.5 ms budget: {solve_ms:.3} ms"
        );
        assert_eq!(
            res_lr4.rank, 2,
            "expected rank 2 for LR4 crossover: {res_lr4:?}"
        );
        assert!(
            res_lr4.branches[0].centroid_hz < 700.0 && res_lr4.branches[1].centroid_hz > 1_600.0,
            "expected separated low/high LR4 branch centroids, got {:.1} / {:.1} Hz",
            res_lr4.branches[0].centroid_hz,
            res_lr4.branches[1].centroid_hz
        );
        assert!(!res_lr4.bypass_active);

        let mut strip = SonaV5StripF64::identity();
        seed_strip_parafac_multibranch(&mut strip, &res_lr4, sr, 2);
        let l0_low_at_150 = eval_svf_lane_at_freq(&strip.stages_l[0], 0, 150.0, sr * 2.0);
        let l0_low_at_4k = eval_svf_lane_at_freq(&strip.stages_l[0], 0, 4_000.0, sr * 2.0);
        let l0_hi_at_150 = eval_svf_lane_at_freq(&strip.stages_l[0], 1, 150.0, sr * 2.0);
        let l0_hi_at_4k = eval_svf_lane_at_freq(&strip.stages_l[0], 1, 4_000.0, sr * 2.0);
        assert!(cnorm2(l0_low_at_150) > cnorm2(l0_low_at_4k) * 4.0);
        assert!(cnorm2(l0_hi_at_4k) > cnorm2(l0_hi_at_150) * 4.0);
        assert!(
            (strip.stages_m[0].cols[0][0] - 0.5 * crate::solver::booster::SEEDED_M_INTERIOR_DIAG)
                .abs()
                < 1.0e-12
        );

        // 2. High-passed clipper in parallel with clean dry bypass (`g_dry = 0.45`).
        let wet_bp: Vec<f64> = (0..dry.len())
            .map(|i| 0.45 * dry[i] + (x_hp1[i] - 0.40 * x_hp1[i].powi(3)))
            .collect();
        let bla_bp = ErbSpectrum2048 {
            sample_rate_hz: sr,
            h_l: unity
                .freqs_hz
                .iter()
                .map(|&f| {
                    let hp1 = eval_svf_c(
                        f,
                        sr,
                        900.0,
                        core::f64::consts::SQRT_2,
                        1.0,
                        -core::f64::consts::SQRT_2,
                        -1.0,
                    );
                    [0.45 + hp1[0], hp1[1]]
                })
                .collect(),
            h_r: vec![[1.0, 0.0]; unity.freqs_hz.len()],
            weights: vec![1.0; unity.freqs_hz.len()],
            freqs_hz: unity.freqs_hz.clone(),
            ir_l: Vec::new(),
            ir_r: Vec::new(),
        };
        let res_bp = factorize_gfrf_parafac_from_multisine(
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &wet_bp,
                target_r: &wet_bp,
            },
            &framing,
            &bla_bp,
            &unity,
            4,
        )
        .unwrap()
        .unwrap();
        assert_eq!(res_bp.rank, 1);
        assert!(res_bp.bypass_active);
        assert!(
            (res_bp.bypass_gain_est - 0.45).abs() < 0.05,
            "expected bypass_gain_est ~ 0.45, got {:.4}",
            res_bp.bypass_gain_est
        );
    }
}
