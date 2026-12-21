//! Phase-coherent realized-waveform unexcited Schoukens multisine distortion cross-spectrum
//! estimator for Wiener–Hammerstein pre- vs. post-clip separation (`ADR-0030`, `REQ-1.6`,
//! `REQ-1.9`, `ref[train.pipeline.physics-probe]`).

mod allpass_tomo;

pub use allpass_tomo::{
    ALLPASS_TOMO_ETA_RIDGE, ALLPASS_TOMO_GN_STEPS, ALLPASS_TOMO_MAX_ABS_A,
    ALLPASS_TOMO_MIN_ODD_SNR_DB, CubicImAllpassTomography, MAX_ALLPASS_TOMO_POLES,
    PreAllpassBiquadSection, eval_allpass_cascade_at_freqs, seed_strip_l0_l1_allpass_sections,
};

use crate::error::TrainError;
use crate::losses::fft::Radix2FftPlan;
use crate::solver::model::StereoTrainingPairs;
use crate::solver::vector_fit::erb_grid::{BlaStimulusFraming, hz_to_erb};

use allpass_tomo::estimate_cubic_im_allpass_tomography;

use super::{
    MAX_LN_PRE_GAIN, MIN_LN_PRE_GAIN, UNEXC_DIST_FULL_POWER_RATIO, UNEXC_DIST_MIN_POWER_RATIO,
    UNEXC_SMOOTH_SIGMA_ERB, complex_ln_mag, interp_complex_by_freq, median_in_place,
    normalize_passband_upper_quantile_with_offset, reconstruct_min_phase_transfer,
    smooth_erb_curve, smooth_log_ramp,
};

#[derive(Clone, Debug)]
pub(super) struct UnexcitedChannelDft {
    pub(super) n_fft: usize,
    pub(super) u_mean: Vec<[f64; 2]>,
    pub(super) y_mean: Vec<[f64; 2]>,
    pub(super) suu: Vec<f64>,
    pub(super) syy: Vec<f64>,
    pub(super) exc_bins: Vec<usize>,
    pub(super) odd_unexc_bins: Vec<usize>,
    pub(super) even_unexc_bins: Vec<usize>,
    pub(super) alpha_conf: f64,
    pub(super) odd_weight: f64,
    pub(super) even_weight: f64,
    pub(super) unexcited_odd_snr_db: f64,
}

#[derive(Clone, Debug)]
pub(super) struct UnexcitedSplitEstimate {
    /// Passband-normalized (`q85 = 0 dB`) pre-clip log-magnitude ratio $\ln |\hat{H}_{\text{pre}}(\omega)|$.
    pub(super) ln_pre: Vec<f64>,
    /// Passband-calibrated complex post-clip spectrum $\hat{H}_{\text{post,unexc}}(\omega)$
    /// reconstructed directly from unexcited distortion bins (noise-free inside pre-clip stopbands).
    pub(super) h_post_cal: Vec<[f64; 2]>,
    /// Excited-bin complex `H_BLA` after subtracting coherent realized single-period odd distortion
    /// $\tilde{H}_{\text{post,coh}}(f_k)\, Z_{\text{odd},\perp}(k_{\text{exc}})$.
    pub(super) clean_bla: Vec<[f64; 2]>,
    /// `O(N log N)` Cubic-IM Allpass Phase Tomography result (`active == false` on minimum-phase / low-SNR).
    pub(super) allpass: CubicImAllpassTomography,
}

pub(super) fn extract_stereo_unexcited_dfts(
    audio: StereoTrainingPairs<'_>,
    framing: &BlaStimulusFraming,
) -> Result<(Option<UnexcitedChannelDft>, Option<UnexcitedChannelDft>), TrainError> {
    let n_total = audio.aligned_len();
    let Some(n_fft) = framing
        .period_fft_len
        .filter(|&p| p.is_power_of_two() && (256..=32_768).contains(&p) && n_total >= p)
    else {
        return Ok((None, None));
    };
    let Some(raw_exc) = framing.excited_bins.as_ref().filter(|b| b.len() >= 16) else {
        return Ok((None, None));
    };
    let (s0, s1) = if let Some((rs, re)) = framing.sample_range {
        let e = re.min(n_total);
        let mut s = rs.min(e);
        if e.saturating_sub(s) < n_fft && e >= n_fft {
            s = e - n_fft;
        }
        if e.saturating_sub(s) >= n_fft {
            (s, e)
        } else {
            (0, n_total)
        }
    } else {
        (0, n_total)
    };
    if s1 - s0 < n_fft {
        return Ok((None, None));
    }

    let plan = Radix2FftPlan::new(n_fft)?;
    let half = n_fft / 2;
    let mut u_mean_l = vec![[0.0_f64; 2]; half + 1];
    let mut u_mean_r = vec![[0.0_f64; 2]; half + 1];
    let mut y_mean_l = vec![[0.0_f64; 2]; half + 1];
    let mut y_mean_r = vec![[0.0_f64; 2]; half + 1];
    let mut suu_l = vec![0.0_f64; half + 1];
    let mut suu_r = vec![0.0_f64; half + 1];
    let mut syy_l = vec![0.0_f64; half + 1];
    let mut syy_r = vec![0.0_f64; half + 1];
    let mut u_re = vec![0.0_f64; n_fft];
    let mut u_im = vec![0.0_f64; n_fft];
    let mut y_re = vec![0.0_f64; n_fft];
    let mut y_im = vec![0.0_f64; n_fft];
    let mut st = s0;
    let mut n_periods = 0_usize;
    while st + n_fft <= s1 {
        u_re[..n_fft].copy_from_slice(&audio.in_l[st..st + n_fft]);
        u_im[..n_fft].copy_from_slice(&audio.in_r[st..st + n_fft]);
        y_re[..n_fft].copy_from_slice(&audio.target_l[st..st + n_fft]);
        y_im[..n_fft].copy_from_slice(&audio.target_r[st..st + n_fft]);
        plan.fft_in_place(&mut u_re, &mut u_im);
        plan.fft_in_place(&mut y_re, &mut y_im);
        for k in 0..=half {
            let km = if k == 0 || k == half { k } else { n_fft - k };
            let ul = [0.5 * (u_re[k] + u_re[km]), 0.5 * (u_im[k] - u_im[km])];
            let ur = [0.5 * (u_im[k] + u_im[km]), 0.5 * (u_re[km] - u_re[k])];
            let yl = [0.5 * (y_re[k] + y_re[km]), 0.5 * (y_im[k] - y_im[km])];
            let yr = [0.5 * (y_im[k] + y_im[km]), 0.5 * (y_re[km] - y_re[k])];
            u_mean_l[k][0] += ul[0];
            u_mean_l[k][1] += ul[1];
            u_mean_r[k][0] += ur[0];
            u_mean_r[k][1] += ur[1];
            y_mean_l[k][0] += yl[0];
            y_mean_l[k][1] += yl[1];
            y_mean_r[k][0] += yr[0];
            y_mean_r[k][1] += yr[1];
            suu_l[k] += ul[0] * ul[0] + ul[1] * ul[1];
            suu_r[k] += ur[0] * ur[0] + ur[1] * ur[1];
            syy_l[k] += yl[0] * yl[0] + yl[1] * yl[1];
            syy_r[k] += yr[0] * yr[0] + yr[1] * yr[1];
        }
        st += n_fft;
        n_periods += 1;
    }
    if n_periods == 0 {
        return Ok((None, None));
    }
    let inv_p = 1.0 / (n_periods as f64);
    for k in 0..=half {
        u_mean_l[k][0] *= inv_p;
        u_mean_l[k][1] *= inv_p;
        u_mean_r[k][0] *= inv_p;
        u_mean_r[k][1] *= inv_p;
        y_mean_l[k][0] *= inv_p;
        y_mean_l[k][1] *= inv_p;
        y_mean_r[k][0] *= inv_p;
        y_mean_r[k][1] *= inv_p;
        suu_l[k] *= inv_p;
        suu_r[k] *= inv_p;
        syy_l[k] *= inv_p;
        syy_r[k] *= inv_p;
    }
    let ch_l = classify_channel_unexcited_bins(
        n_fft, n_periods, u_mean_l, y_mean_l, suu_l, syy_l, raw_exc,
    );
    let ch_r = classify_channel_unexcited_bins(
        n_fft, n_periods, u_mean_r, y_mean_r, suu_r, syy_r, raw_exc,
    );
    Ok((ch_l, ch_r))
}

/// Iteratively estimates `ln |H_pre|`, calibrated post-clip complex spectrum `H_post_cal`, and
/// realized-distortion-subtracted `clean_bla` using the exact realized input waveform `U(k)`.
pub(super) fn estimate_unexcited_wh_channel(
    u: &UnexcitedChannelDft,
    freqs_hz: &[f64],
    erbs: &[f64],
    raw_h_erb: &[[f64; 2]],
    sr: f64,
) -> Result<UnexcitedSplitEstimate, TrainError> {
    let m = freqs_hz.len();
    let n_fft = u.n_fft;
    let half = n_fft / 2;
    let df = sr / (n_fft as f64);
    let plan = Radix2FftPlan::new(n_fft)?;

    let c_clip = solve_price_arcsin_hardness(u, df);
    let gamma_odd = (0.90 + 1.55 * c_clip).clamp(0.85, 2.50);
    let f_odd_min = u.odd_unexc_bins.first().map_or(20.0, |&k| (k as f64) * df);

    let mut ln_pre = vec![0.0_f64; m];
    let mut h_post_cal = raw_h_erb.to_vec();
    let mut clean_bla = raw_h_erb.to_vec();

    let mut x_re = vec![0.0_f64; n_fft];
    let mut x_im = vec![0.0_f64; n_fft];
    let mut z_re = vec![0.0_f64; n_fft];
    let mut z_im = vec![0.0_f64; n_fft];
    let mut z_odd_dft = vec![[0.0_f64; 2]; half + 1];
    let mut z_even_dft = vec![[0.0_f64; 2]; half + 1];

    for _iter in 0..3 {
        let h_pre_mp = reconstruct_min_phase_transfer(freqs_hz, &ln_pre, sr)?;
        x_re.fill(0.0);
        x_im.fill(0.0);
        for &k in &u.exc_bins {
            let f_k = (k as f64) * df;
            let hp = interp_complex_by_freq(freqs_hz, &h_pre_mp, f_k);
            let uk = u.u_mean[k];
            let xk = [uk[0] * hp[0] - uk[1] * hp[1], uk[0] * hp[1] + uk[1] * hp[0]];
            x_re[k] = xk[0];
            x_im[k] = xk[1];
            x_re[n_fft - k] = xk[0];
            x_im[n_fft - k] = -xk[1];
        }
        plan.ifft_in_place(&mut x_re, &mut x_im);

        let x_sq_sum: f64 = x_re.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / (x_sq_sum / (n_fft as f64)).sqrt().max(1.0e-18);
        let mut dot_zx = 0.0_f64;
        for i in 0..n_fft {
            let zr = (gamma_odd * x_re[i] * inv_rms).tanh();
            z_re[i] = zr;
            dot_zx += zr * x_re[i];
            z_im[i] = if u.even_weight > 0.0 {
                let xn = x_re[i] * inv_rms;
                xn * xn - 1.0
            } else {
                0.0
            };
        }
        let g_lin = dot_zx / x_sq_sum.max(1.0e-24);
        for i in 0..n_fft {
            z_re[i] -= g_lin * x_re[i];
        }
        plan.fft_in_place(&mut z_re, &mut z_im);
        for k in 0..=half {
            let km = if k == 0 || k == half { k } else { n_fft - k };
            z_odd_dft[k] = [0.5 * (z_re[k] + z_re[km]), 0.5 * (z_im[k] - z_im[km])];
            z_even_dft[k] = [0.5 * (z_im[k] + z_im[km]), 0.5 * (z_re[km] - z_re[k])];
        }

        // Estimate complex + realized-power-normalized `H_post_unexc` on ERB grid from odd/even bins.
        let (odd_ln_mag, odd_coh_erb) = if u.odd_weight > 0.0 {
            regress_unexcited_transfer(&u.odd_unexc_bins, &u.y_mean, &z_odd_dft, freqs_hz, erbs, df)
        } else {
            (vec![0.0_f64; m], vec![[0.0_f64; 2]; m])
        };
        let (mut even_ln_mag, even_coh_erb) = if u.even_weight > 0.0 {
            regress_unexcited_transfer(
                &u.even_unexc_bins,
                &u.y_mean,
                &z_even_dft,
                freqs_hz,
                erbs,
                df,
            )
        } else {
            (vec![0.0_f64; m], vec![[0.0_f64; 2]; m])
        };

        let mut even_scale = 1.0_f64;
        if u.odd_weight > 0.0 && u.even_weight > 0.0 {
            let mut diffs = Vec::new();
            for i in 0..m {
                if (80.0..=12_000.0).contains(&freqs_hz[i]) {
                    diffs.push(odd_ln_mag[i] - even_ln_mag[i]);
                }
            }
            let off = median_in_place(&mut diffs);
            even_scale = off.exp();
            for v in &mut even_ln_mag {
                *v += off;
            }
        }

        // Subtract coherent realized odd distortion `H_post_odd_coh(f_k) * Z_odd_perp(k)` on
        // excited bins and compute distortion-denoised complex `H_BLA` across `freqs_hz`.
        clean_bla =
            compute_distortion_subtracted_bla(u, &z_odd_dft, freqs_hz, &odd_coh_erb, raw_h_erb, df);

        let mut raw_pre_ln = vec![0.0_f64; m];
        let mut uncal_post = vec![[0.0_f64; 2]; m];
        for i in 0..m {
            let post_ln = if u.odd_weight > 0.0 && u.even_weight > 0.0 {
                u.odd_weight * odd_ln_mag[i] + u.even_weight * even_ln_mag[i]
            } else if u.odd_weight > 0.0 {
                odd_ln_mag[i]
            } else {
                even_ln_mag[i]
            };
            let coh_c = if u.odd_weight > 0.0 && u.even_weight > 0.0 {
                [
                    u.odd_weight * odd_coh_erb[i][0]
                        + u.even_weight * even_scale * even_coh_erb[i][0],
                    u.odd_weight * odd_coh_erb[i][1]
                        + u.even_weight * even_scale * even_coh_erb[i][1],
                ]
            } else if u.odd_weight > 0.0 {
                odd_coh_erb[i]
            } else {
                even_coh_erb[i]
            };
            let mag = post_ln.exp();
            let coh_norm = (coh_c[0] * coh_c[0] + coh_c[1] * coh_c[1]).sqrt();
            uncal_post[i] = if coh_norm > 1.0e-15 {
                [mag * coh_c[0] / coh_norm, mag * coh_c[1] / coh_norm]
            } else {
                [mag, 0.0]
            };
            raw_pre_ln[i] = complex_ln_mag(clean_bla[i]) - post_ln;
        }

        let mut sm_pre = smooth_erb_curve(erbs, &raw_pre_ln, 0.45);
        if u.even_weight == 0.0 && f_odd_min > freqs_hz[0] + 2.0 {
            extrapolate_sub_odd_band_log_slope(freqs_hz, &mut sm_pre, f_odd_min);
        }
        let ref_offset = normalize_passband_upper_quantile_with_offset(freqs_hz, &mut sm_pre);
        let post_gain = ref_offset.exp();
        for i in 0..m {
            ln_pre[i] = (u.alpha_conf * sm_pre[i]).clamp(MIN_LN_PRE_GAIN, MAX_LN_PRE_GAIN);
            h_post_cal[i] = [uncal_post[i][0] * post_gain, uncal_post[i][1] * post_gain];
        }
    }

    let h_pre_mp_final = reconstruct_min_phase_transfer(freqs_hz, &ln_pre, sr)?;
    let allpass =
        estimate_cubic_im_allpass_tomography(u, freqs_hz, &h_pre_mp_final, raw_h_erb, sr)?;
    if allpass.active && !allpass.a_poles.is_empty() {
        // Re-align unexcited distortion post-clip estimate with recovered pre-clip allpass phase.
        let ap_erb = eval_allpass_cascade_at_freqs(&allpass.a_poles, freqs_hz, sr);
        for i in 0..m {
            let hp = h_post_cal[i];
            let ap = ap_erb[i];
            h_post_cal[i] = [hp[0] * ap[0] + hp[1] * ap[1], hp[1] * ap[0] - hp[0] * ap[1]];
        }
        clean_bla = raw_h_erb.to_vec();
    }

    Ok(UnexcitedSplitEstimate {
        ln_pre,
        h_post_cal,
        clean_bla,
        allpass,
    })
}

fn regress_unexcited_transfer(
    bins: &[usize],
    y_mean: &[[f64; 2]],
    z_dft: &[[f64; 2]],
    freqs_hz: &[f64],
    dst_erbs: &[f64],
    df: f64,
) -> (Vec<f64>, Vec<[f64; 2]>) {
    let m = freqs_hz.len();
    if bins.is_empty() {
        return (vec![0.0_f64; m], vec![[0.0_f64; 2]; m]);
    }
    let b_freqs: Vec<f64> = bins.iter().map(|&k| (k as f64) * df).collect();
    let b_erbs: Vec<f64> = b_freqs.iter().map(|&f| hz_to_erb(f)).collect();
    let y_pow: Vec<f64> = bins
        .iter()
        .map(|&k| y_mean[k][0] * y_mean[k][0] + y_mean[k][1] * y_mean[k][1])
        .collect();
    let z_pow: Vec<f64> = bins
        .iter()
        .map(|&k| z_dft[k][0] * z_dft[k][0] + z_dft[k][1] * z_dft[k][1])
        .collect();
    let yz_cross: Vec<[f64; 2]> = bins
        .iter()
        .map(|&k| {
            let y = y_mean[k];
            let z = z_dft[k];
            [y[0] * z[0] + y[1] * z[1], y[1] * z[0] - y[0] * z[1]]
        })
        .collect();

    let inv_2s_erb = 0.5 / (UNEXC_SMOOTH_SIGMA_ERB * UNEXC_SMOOTH_SIGMA_ERB);
    let rad_erb = 3.5 * UNEXC_SMOOTH_SIGMA_ERB;
    let max_z = z_pow.iter().copied().fold(0.0_f64, f64::max).max(1.0e-24);
    let z_ridge = max_z * 1.0e-5;

    let mut ln_mag = Vec::with_capacity(m);
    let mut coh_out = Vec::with_capacity(m);
    for (i, &f_t) in freqs_hz.iter().enumerate() {
        let e_t = dst_erbs[i];
        let lo = b_erbs.partition_point(|&e| e < e_t - rad_erb);
        let hi = b_erbs.partition_point(|&e| e <= e_t + rad_erb);
        let (mut sum_y, mut sum_z) = (0.0_f64, 0.0_f64);
        if lo < hi {
            for j in lo..hi {
                let de = b_erbs[j] - e_t;
                let w = (-de * de * inv_2s_erb).exp();
                sum_y += w * y_pow[j];
                sum_z += w * z_pow[j];
            }
        } else {
            let near = lo.min(bins.len() - 1);
            sum_y = y_pow[near];
            sum_z = z_pow[near];
        }
        ln_mag.push(0.5 * (sum_y.max(1.0e-30) / (sum_z + z_ridge)).ln());

        // Narrow Hz-bounded window (`<= 80 Hz`) for coherent complex cross-spectrum so cabinet/room
        // modal group delay up to ~2 ms never wraps phase inside the regression window.
        let erb_bw_hz = 24.7 * (0.004_37 * f_t + 1.0);
        let sigma_hz = (0.38 * erb_bw_hz).clamp(28.0, 85.0);
        let rad_hz = 3.0 * sigma_hz;
        let inv_2s_hz = 0.5 / (sigma_hz * sigma_hz);
        let clo = b_freqs.partition_point(|&f| f < f_t - rad_hz);
        let chi = b_freqs.partition_point(|&f| f <= f_t + rad_hz);
        let (mut cr, mut ci, mut cz) = (0.0_f64, 0.0_f64, 0.0_f64);
        for j in clo..chi {
            let df_j = b_freqs[j] - f_t;
            let w = (-df_j * df_j * inv_2s_hz).exp();
            cr += w * yz_cross[j][0];
            ci += w * yz_cross[j][1];
            cz += w * z_pow[j];
        }
        let den = cz + z_ridge;
        coh_out.push([cr / den, ci / den]);
    }
    (ln_mag, coh_out)
}

fn compute_distortion_subtracted_bla(
    u: &UnexcitedChannelDft,
    z_odd_dft: &[[f64; 2]],
    freqs_hz: &[f64],
    odd_coh_erb: &[[f64; 2]],
    raw_h_erb: &[[f64; 2]],
    df: f64,
) -> Vec<[f64; 2]> {
    let exc_freqs: Vec<f64> = u.exc_bins.iter().map(|&k| (k as f64) * df).collect();
    let mut exc_h_clean = Vec::with_capacity(u.exc_bins.len());
    let mut exc_dist_pow = Vec::with_capacity(u.exc_bins.len());
    for (j, &k) in u.exc_bins.iter().enumerate() {
        let f_k = exc_freqs[j];
        let h_odd = if u.odd_weight > 0.0 {
            interp_complex_by_freq(freqs_hz, odd_coh_erb, f_k)
        } else {
            [0.0, 0.0]
        };
        let zk = z_odd_dft[k];
        let d_est = [
            h_odd[0] * zk[0] - h_odd[1] * zk[1],
            h_odd[0] * zk[1] + h_odd[1] * zk[0],
        ];
        let y_lin = [u.y_mean[k][0] - d_est[0], u.y_mean[k][1] - d_est[1]];
        let uk = u.u_mean[k];
        let den = (uk[0] * uk[0] + uk[1] * uk[1]).max(1.0e-24);
        exc_h_clean.push([
            (y_lin[0] * uk[0] + y_lin[1] * uk[1]) / den,
            (y_lin[1] * uk[0] - y_lin[0] * uk[1]) / den,
        ]);
        exc_dist_pow.push(d_est[0] * d_est[0] + d_est[1] * d_est[1]);
    }

    let mut out = Vec::with_capacity(freqs_hz.len());
    for (i, &f_t) in freqs_hz.iter().enumerate() {
        let erb_bw_hz = 24.7 * (0.004_37 * f_t + 1.0);
        let sigma_hz = (0.35 * erb_bw_hz).clamp(24.0, 64.0);
        let rad_hz = 3.0 * sigma_hz;
        let inv_2s2 = 0.5 / (sigma_hz * sigma_hz);
        let lo = exc_freqs.partition_point(|&f| f < f_t - rad_hz);
        let hi = exc_freqs.partition_point(|&f| f <= f_t + rad_hz);
        if lo >= hi {
            out.push(raw_h_erb[i]);
            continue;
        }
        let (mut re_acc, mut im_acc, mut suu_acc, mut dist_acc, mut w_sum) =
            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let mut best_j = lo;
        let mut best_df = f64::INFINITY;
        for j in lo..hi {
            let df_j = exc_freqs[j] - f_t;
            if df_j.abs() < best_df {
                best_df = df_j.abs();
                best_j = j;
            }
            let w = (-df_j * df_j * inv_2s2).exp();
            re_acc += w * exc_h_clean[j][0];
            im_acc += w * exc_h_clean[j][1];
            suu_acc += w * u.suu[u.exc_bins[j]];
            dist_acc += w * exc_dist_pow[j];
            w_sum += w;
        }
        let inv_w = 1.0 / w_sum.max(1.0e-24);
        let avg_h = [re_acc * inv_w, im_acc * inv_w];
        let sig_pow = (avg_h[0] * avg_h[0] + avg_h[1] * avg_h[1]) * (suu_acc * inv_w);
        let snr = sig_pow / ((dist_acc * inv_w) + 1.0e-30);
        let blend = (u.alpha_conf * (6.0 / (snr + 6.0))).clamp(0.0, 1.0);
        let near_clean = if best_df <= df * 1.5 {
            [
                (1.0 - u.alpha_conf) * raw_h_erb[i][0] + u.alpha_conf * exc_h_clean[best_j][0],
                (1.0 - u.alpha_conf) * raw_h_erb[i][1] + u.alpha_conf * exc_h_clean[best_j][1],
            ]
        } else {
            raw_h_erb[i]
        };
        out.push([
            (1.0 - blend) * near_clean[0] + blend * avg_h[0],
            (1.0 - blend) * near_clean[1] + blend * avg_h[1],
        ]);
    }
    out
}

fn classify_channel_unexcited_bins(
    n_fft: usize,
    n_periods: usize,
    u_mean: Vec<[f64; 2]>,
    y_mean: Vec<[f64; 2]>,
    suu: Vec<f64>,
    syy: Vec<f64>,
    raw_exc: &[usize],
) -> Option<UnexcitedChannelDft> {
    let half = n_fft / 2;
    let max_suu = suu.iter().copied().fold(0.0_f64, f64::max);
    if max_suu <= 1.0e-18 {
        return None;
    }
    let exc_floor = max_suu * 1.0e-7;
    let quiet_ceil = max_suu * 1.0e-10;
    let mut is_exc = vec![false; half + 1];
    let mut exc_bins = Vec::with_capacity(raw_exc.len());
    for &k in raw_exc {
        if k > 0 && k < half && suu[k] > exc_floor && !is_exc[k] {
            is_exc[k] = true;
            exc_bins.push(k);
        }
    }
    exc_bins.sort_unstable();
    if exc_bins.len() < 16 {
        return None;
    }
    let k_min = exc_bins[0];
    let k_max = exc_bins[exc_bins.len() - 1];
    let mut odd_unexc_bins = Vec::new();
    let mut even_unexc_bins = Vec::new();
    for k in k_min..=k_max {
        if !is_exc[k] && suu[k] <= quiet_ceil {
            if k % 2 == 1 {
                odd_unexc_bins.push(k);
            } else {
                even_unexc_bins.push(k);
            }
        }
    }
    if odd_unexc_bins.len() < 16 && even_unexc_bins.len() < 16 {
        return None;
    }

    let mid_lo = (k_min + (k_max - k_min) / 80).max(k_min);
    let mid_hi = (k_min + (k_max - k_min) / 5).max(mid_lo + 16).min(k_max);
    let exc_mid: Vec<usize> = exc_bins
        .iter()
        .copied()
        .filter(|&k| (mid_lo..=mid_hi).contains(&k))
        .collect();
    let odd_mid: Vec<usize> = odd_unexc_bins
        .iter()
        .copied()
        .filter(|&k| (mid_lo..=mid_hi).contains(&k))
        .collect();
    let even_mid: Vec<usize> = even_unexc_bins
        .iter()
        .copied()
        .filter(|&k| (mid_lo..=mid_hi).contains(&k))
        .collect();

    let p_exc = if exc_mid.len() >= 8 {
        trimmed_mean_at_bins(&syy, &exc_mid)
    } else {
        trimmed_mean_at_bins(&syy, &exc_bins)
    };
    if p_exc <= 1.0e-24 {
        return None;
    }
    let p_odd = if odd_mid.len() >= 8 {
        trimmed_mean_at_bins(&syy, &odd_mid)
    } else if odd_unexc_bins.len() >= 16 {
        trimmed_mean_at_bins(&syy, &odd_unexc_bins)
    } else {
        0.0
    };
    let p_even = if even_mid.len() >= 8 {
        trimmed_mean_at_bins(&syy, &even_mid)
    } else if even_unexc_bins.len() >= 16 {
        trimmed_mean_at_bins(&syy, &even_unexc_bins)
    } else {
        0.0
    };
    let alpha_conf = smooth_log_ramp(
        p_odd.max(p_even) / p_exc,
        UNEXC_DIST_MIN_POWER_RATIO,
        UNEXC_DIST_FULL_POWER_RATIO,
    );
    let w_odd = if p_odd >= UNEXC_DIST_MIN_POWER_RATIO * 0.5 * p_exc {
        p_odd
    } else {
        0.0
    };
    let w_even = if p_even >= UNEXC_DIST_MIN_POWER_RATIO * 0.5 * p_exc {
        p_even
    } else {
        0.0
    };
    let w_sum = w_odd + w_even;
    let (odd_weight, even_weight) = if w_sum > 0.0 {
        (w_odd / w_sum, w_even / w_sum)
    } else {
        (0.0, 0.0)
    };

    let unexcited_odd_snr_db = compute_unexcited_odd_snr_db(
        n_periods,
        &y_mean,
        &suu,
        &syy,
        &odd_unexc_bins,
        k_max,
        half,
        quiet_ceil,
        p_exc,
        p_odd,
    );

    Some(UnexcitedChannelDft {
        n_fft,
        u_mean,
        y_mean,
        suu,
        syy,
        exc_bins,
        odd_unexc_bins,
        even_unexc_bins,
        alpha_conf,
        odd_weight,
        even_weight,
        unexcited_odd_snr_db,
    })
}

#[allow(clippy::too_many_arguments)]
fn compute_unexcited_odd_snr_db(
    n_periods: usize,
    y_mean: &[[f64; 2]],
    suu: &[f64],
    syy: &[f64],
    odd_unexc_bins: &[usize],
    k_max: usize,
    half: usize,
    quiet_ceil: f64,
    p_exc: f64,
    p_odd: f64,
) -> f64 {
    if odd_unexc_bins.len() < 16 || p_odd <= 1.0e-30 {
        return -120.0;
    }
    let mut p_noise = p_exc * UNEXC_DIST_MIN_POWER_RATIO;
    if n_periods >= 2 {
        let mut coh_sum = 0.0_f64;
        let mut var_sum = 0.0_f64;
        for &k in odd_unexc_bins {
            let coh = y_mean[k][0] * y_mean[k][0] + y_mean[k][1] * y_mean[k][1];
            coh_sum += coh;
            var_sum += (syy[k] - coh).max(0.0);
        }
        let inv_n = 1.0 / (odd_unexc_bins.len() as f64);
        let p_incoh = var_sum * inv_n;
        let p_coh = coh_sum * inv_n;
        let denom = p_incoh.max(p_noise).max(1.0e-30);
        return 10.0 * (p_coh.max(1.0e-30) / denom).log10();
    }
    // Single-period capture: combine relative distortion floor with quiet out-of-band noise floor.
    let mut oob_bins = Vec::new();
    for k in (k_max + 8)..half.saturating_sub(2) {
        if suu[k] <= quiet_ceil {
            oob_bins.push(k);
        }
    }
    if oob_bins.len() >= 16 {
        let mut vals: Vec<f64> = oob_bins.iter().map(|&k| syy[k]).collect();
        vals.sort_by(f64::total_cmp);
        let p_oob_med = vals[vals.len() / 2];
        p_noise = p_noise.max(p_oob_med);
    }
    10.0 * (p_odd.max(1.0e-30) / p_noise.max(1.0e-30)).log10()
}

fn solve_price_arcsin_hardness(u: &UnexcitedChannelDft, df: f64) -> f64 {
    if u.odd_weight <= 0.0 {
        return 0.0;
    }
    let exc_mid: Vec<usize> = u
        .exc_bins
        .iter()
        .copied()
        .filter(|&k| (600.0..=3_200.0).contains(&((k as f64) * df)))
        .collect();
    let odd_mid: Vec<usize> = u
        .odd_unexc_bins
        .iter()
        .copied()
        .filter(|&k| (600.0..=3_200.0).contains(&((k as f64) * df)))
        .collect();
    if exc_mid.len() < 8 || odd_mid.len() < 8 {
        return 0.0;
    }
    let e_lin = trimmed_mean_at_bins(&u.syy, &exc_mid).max(1.0e-24);
    let e_odd = trimmed_mean_at_bins(&u.syy, &odd_mid);
    let n_odd_band = (exc_mid.len() + odd_mid.len()) as f64;
    let band_fill = (((u.n_fft / 4).max(1) as f64)
        / ((u.exc_bins.len() + u.odd_unexc_bins.len()).max(1) as f64))
        .clamp(1.0, 2.0);
    let target = ((n_odd_band * e_odd * band_fill) / ((exc_mid.len() as f64) * e_lin))
        .clamp(0.0, core::f64::consts::FRAC_PI_2 - 1.0);
    if target <= 1.0e-4 {
        return 0.0;
    }
    let (mut lo, mut hi) = (0.0_f64, 0.9995_f64);
    for _ in 0..20 {
        let mid = 0.5 * (lo + hi);
        if (mid.asin() - mid) / mid.max(1.0e-12) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn extrapolate_sub_odd_band_log_slope(freqs_hz: &[f64], ln_ratio: &mut [f64], f_odd_min: f64) {
    let i_lo = freqs_hz.partition_point(|&f| f < f_odd_min * 1.05);
    let i_hi = freqs_hz.partition_point(|&f| f < f_odd_min * 2.25);
    if i_lo >= freqs_hz.len() || i_hi >= freqs_hz.len() || i_hi <= i_lo {
        return;
    }
    let denom = (freqs_hz[i_hi] / freqs_hz[i_lo]).ln().max(1.0e-6);
    let slope = ((ln_ratio[i_hi] - ln_ratio[i_lo]) / denom).clamp(-1.0, 2.2);
    let (anchor_f, anchor_v) = (freqs_hz[i_lo], ln_ratio[i_lo]);
    for v_idx in 0..i_lo {
        ln_ratio[v_idx] = anchor_v + slope * (freqs_hz[v_idx].max(10.0) / anchor_f).ln();
    }
}

fn trimmed_mean_at_bins(arr: &[f64], bins: &[usize]) -> f64 {
    if bins.is_empty() {
        return 0.0;
    }
    let mut vals: Vec<f64> = bins.iter().map(|&k| arr[k]).collect();
    vals.sort_by(f64::total_cmp);
    let keep = ((vals.len() * 9) / 10).max(1);
    vals[..keep].iter().sum::<f64>() / (keep as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_stereo_unexcited_dfts_rejects_short_or_unframed_audio() {
        let sig = vec![0.1_f64; 128];
        let pairs = StereoTrainingPairs {
            in_l: &sig,
            in_r: &sig,
            target_l: &sig,
            target_r: &sig,
        };
        let framing = BlaStimulusFraming {
            period_fft_len: Some(1_024),
            sample_range: None,
            excited_bins: Some((1..100).step_by(2).collect()),
        };
        let (l, r) = extract_stereo_unexcited_dfts(pairs, &framing).unwrap();
        assert!(l.is_none() && r.is_none());

        // Exercise missing excited_bins, multi-period SNR estimator (`n_periods >= 2`), and edge helpers.
        let no_exc = BlaStimulusFraming {
            period_fft_len: Some(256),
            sample_range: Some((0, 64)),
            excited_bins: None,
        };
        let sig512 = vec![0.0_f64; 512];
        let p512 = StereoTrainingPairs {
            in_l: &sig512,
            in_r: &sig512,
            target_l: &sig512,
            target_r: &sig512,
        };
        assert!(
            extract_stereo_unexcited_dfts(p512, &no_exc)
                .unwrap()
                .0
                .is_none()
        );

        let n_per = 512_usize;
        let plan = Radix2FftPlan::new(n_per).unwrap();
        let exc: Vec<usize> = (3..200).step_by(2).filter(|k| (k / 2) % 4 != 2).collect();
        let (mut re, mut im) = (vec![0.0_f64; n_per], vec![0.0_f64; n_per]);
        for (i, &k) in exc.iter().enumerate() {
            let ph = (i as f64) * 1.37;
            re[k] = 20.0 * ph.cos();
            im[k] = 20.0 * ph.sin();
            re[n_per - k] = re[k];
            im[n_per - k] = -im[k];
        }
        plan.ifft_in_place(&mut re, &mut im);
        let mut two = Vec::with_capacity(2 * n_per);
        two.extend_from_slice(&re);
        two.extend_from_slice(&re);
        let wet: Vec<f64> = two.iter().map(|&x| (2.4 * x).tanh()).collect();
        let framing2 = BlaStimulusFraming {
            period_fft_len: Some(n_per),
            sample_range: None,
            excited_bins: Some(exc),
        };
        let (ml, _) = extract_stereo_unexcited_dfts(
            StereoTrainingPairs {
                in_l: &two,
                in_r: &two,
                target_l: &wet,
                target_r: &wet,
            },
            &framing2,
        )
        .unwrap();
        let u2 = ml.unwrap();
        assert!(u2.unexcited_odd_snr_db > 10.0);
        assert_eq!(trimmed_mean_at_bins(&[1.0], &[]), 0.0);
        assert_eq!(
            regress_unexcited_transfer(&[], &[], &[], &[100.0], &[3.0], 10.0)
                .0
                .len(),
            1
        );
    }
}
