//! Pass-1 dry `Op-P` quadrature probe, data-driven [`Pass1PhysicsHint`], signed dry-vs-wet
//! `HilbertH1StereoKernel` SSB demodulation (`[-0.49*fs, +0.49*fs]`), `Op-N[Pre]` quantization /
//! ZOH plateau estimation, `SensoryQuad` envelope sensitivity, and even-order `rect_sign` seeding
//! (`ref[train.pipeline.physics-probe]`).

use core::f64::consts::TAU;

use dnam_kernels::{HilbertH1StereoKernel, PhasorQ32Bank4, T1DcBlockerStereo, T1SubHarmonicKernel};

use crate::losses::Radix2FftPlan;

use super::super::model::SonaModelF64;

/// Summary returned by the `< 0.5 ms` CPU `Op-P` quadrature & pitch probe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpPProbeSummary {
    /// Detected narrowband dominant carrier frequency in Hz (`0.0` if broadband).
    pub dominant_freq_hz: f64,
    /// Normalized pitch periodicity confidence `[0.0, 1.0]`.
    pub pitch_confidence: f64,
    /// Mean stereo quadrature analytic energy `mean(I^2 + Q^2)`.
    pub analytic_energy: f64,
    /// Detected sub-harmonic octaver activity ratio `[0.0, 1.0]`.
    pub subharmonic_activity: f64,
}

/// Optional 100% data-driven scalar physics hints passed from Stage A or manifest metadata.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pass1PhysicsHint {
    /// Estimated reverb / tail RT60 decay time in seconds.
    pub rt60_s: Option<f64>,
    /// Dominant echo / delay time in milliseconds.
    pub delay_ms: Option<f64>,
    /// Estimated total harmonic distortion ratio.
    pub thd_ratio: Option<f64>,
    /// Signed even-vs-odd harmonic asymmetry (`+` positive half-wave bias, `-` negative).
    pub even_odd_asymmetry: Option<f64>,
    /// Detected LFO / chorus modulation rate in Hz.
    pub modulation_rate_hz: Option<f64>,
    /// Multi-oscillator LFO modulation frequencies in Hz (`[0.0; 4]` when unused).
    pub lfo_freqs_hz: [f64; 4],
    /// Estimated repeatability noise floor in dBFS.
    pub noise_floor_db: Option<f64>,
    /// Whether significant true-stereo decorrelation was measured.
    pub has_stereo_width: Option<bool>,
    /// Whether Stage A `Law 0.A` verified strict time-invariance across repeated excitation.
    pub confirmed_time_invariant: bool,
}

/// Executes the `< 0.5 ms` CPU `Op-P` probe across up to `4,096` dry stereo samples using
/// `dnam-kernels` `T1DcBlockerStereo`, `HilbertH1StereoKernel`, `T1SubHarmonicKernel`, and
/// `PhasorQ32Bank4` (`ref[train.pipeline.physics-probe]`).
#[must_use]
pub fn run_cpu_op_p_probe(
    input_l: &[f64],
    input_r: &[f64],
    sample_rate_hz: f64,
) -> OpPProbeSummary {
    let n = input_l.len().min(input_r.len()).min(4_096);
    if n < 32 {
        return OpPProbeSummary {
            dominant_freq_hz: 0.0,
            pitch_confidence: 0.0,
            analytic_energy: 0.0,
            subharmonic_activity: 0.0,
        };
    }
    let mut dc = T1DcBlockerStereo::new();
    let mut hilb = HilbertH1StereoKernel::new();
    let mut t1 = T1SubHarmonicKernel::new();
    let mut phasor = PhasorQ32Bank4::from_freqs_hz(
        [110.0, 220.0, 440.0, 880.0],
        1.0 / (sample_rate_hz.max(8_000.0) as f32),
    );

    let mut e_analytic = 0.0_f64;
    let mut e_sub = 0.0_f64;
    let mut dphase_cos_acc = 0.0_f64;
    let mut dphase_sin_acc = 0.0_f64;
    let mut prev_re = 1.0_f64;
    let mut prev_im = 0.0_f64;

    for i in 0..n {
        let (cl, cr) = dc.step_stereo(input_l[i] as f32, input_r[i] as f32);
        let ((il, ql), (ir, qr)) = hilb.step_stereo(cl, cr);
        let im = 0.5 * (il + ir);
        let qm = 0.5 * (ql + qr);
        let feat = t1.step(im, qm);
        let (p_cos, _p_sin) = phasor.step_quadrature();
        let _carrier_probe = f64::from(p_cos[0]);

        let il64 = f64::from(il);
        let ql64 = f64::from(ql);
        let ir64 = f64::from(ir);
        let qr64 = f64::from(qr);
        e_analytic += 0.5 * (il64 * il64 + ql64 * ql64 + ir64 * ir64 + qr64 * qr64);
        e_sub += f64::from(feat[0] * feat[0] + feat[1] * feat[1]);

        let im64 = f64::from(im);
        let qm64 = f64::from(qm);
        let mid_norm = (im64 * im64 + qm64 * qm64).sqrt().max(1.0e-12);
        let cur_re = im64 / mid_norm;
        let cur_im = qm64 / mid_norm;
        if i > 0 {
            dphase_cos_acc += cur_re * prev_re + cur_im * prev_im;
            dphase_sin_acc += cur_im * prev_re - cur_re * prev_im;
        }
        prev_re = cur_re;
        prev_im = cur_im;
    }
    let mean_an = e_analytic / (n as f64);
    let mean_sub = e_sub / (n as f64);
    let r_vec = (dphase_cos_acc * dphase_cos_acc + dphase_sin_acc * dphase_sin_acc).sqrt()
        / ((n - 1) as f64);
    let pitch_confidence = r_vec.clamp(0.0, 1.0);
    let omega = dphase_sin_acc.atan2(dphase_cos_acc).abs();
    let dominant_freq_hz = if pitch_confidence > 0.35 {
        omega * sample_rate_hz / TAU
    } else {
        0.0
    };
    OpPProbeSummary {
        dominant_freq_hz,
        pitch_confidence,
        analytic_energy: mean_an,
        subharmonic_activity: (mean_sub / mean_an.max(1.0e-12)).clamp(0.0, 1.0),
    }
}

/// Estimates signed SSB frequency translation (`[-0.49 * fs, +0.49 * fs]`) between dry and wet
/// stereo waveforms using `HilbertH1StereoKernel` analytic cross-product `z_wet * conj(z_dry)`.
#[must_use]
pub(super) fn estimate_signed_ssb_shift_hz(
    input_l: &[f64],
    input_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    sample_rate_hz: f64,
) -> Option<f64> {
    let n = input_l
        .len()
        .min(input_r.len())
        .min(target_l.len())
        .min(target_r.len())
        .min(16_384);
    if n < 64 {
        return None;
    }
    let mut dc_x = T1DcBlockerStereo::new();
    let mut dc_y = T1DcBlockerStereo::new();
    let mut hilb_x = HilbertH1StereoKernel::new();
    let mut hilb_y = HilbertH1StereoKernel::new();

    let (mut prev_ur, mut prev_ui, mut has_prev) = (1.0_f64, 0.0_f64, false);
    let (mut acc_re, mut acc_im, mut weight_sum, mut unwrapped_rad) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut dot_xy, mut ex, mut ey) = (0.0_f64, 0.0_f64, 0.0_f64);
    let warmup = 32_usize.min(n / 4);

    for t in 0..n {
        let xl = input_l[t];
        let xr = input_r[t];
        let yl = target_l[t];
        let yr = target_r[t];
        if t > warmup {
            let xm = 0.5 * (xl + xr);
            let ym = 0.5 * (yl + yr);
            dot_xy += xm * ym;
            ex += xm * xm;
            ey += ym * ym;
        }
        let (cxl, cxr) = dc_x.step_stereo(xl as f32, xr as f32);
        let (cyl, cyr) = dc_y.step_stereo(yl as f32, yr as f32);
        let ((ixl, qxl), (ixr, qxr)) = hilb_x.step_stereo(cxl, cxr);
        let ((iyl, qyl), (iyr, qyr)) = hilb_y.step_stereo(cyl, cyr);

        let zx_r = 0.5 * f64::from(ixl + ixr);
        let zx_i = 0.5 * f64::from(qxl + qxr);
        let zy_r = 0.5 * f64::from(iyl + iyr);
        let zy_i = 0.5 * f64::from(qyl + qyr);

        // z_wet * conj(z_dry) = (zy_r + j zy_i)(zx_r - j zx_i)
        let cr = zy_r * zx_r + zy_i * zx_i;
        let ci = zy_i * zx_r - zy_r * zx_i;
        let mag = cr.hypot(ci);
        if t > warmup && mag > 1.0e-12 {
            let ur = cr / mag;
            let ui = ci / mag;
            if has_prev {
                // Unit phasor delta avoids |z|^4 centroid weighting bias on broadband multisines.
                let dre = ur * prev_ur + ui * prev_ui;
                let dim = ui * prev_ur - ur * prev_ui;
                unwrapped_rad += dim.atan2(dre);
                acc_re += mag * dre;
                acc_im += mag * dim;
                weight_sum += mag;
            }
            prev_ur = ur;
            prev_ui = ui;
            has_prev = true;
        } else {
            has_prev = false;
        }
    }

    let corr = dot_xy.abs() / (ex * ey).sqrt().max(1.0e-18);
    if weight_sum <= 1.0e-12 || corr > 0.70 || unwrapped_rad.abs() < TAU {
        return None;
    }
    let coh = acc_re.hypot(acc_im) / weight_sum;
    let delta_hz = acc_im.atan2(acc_re) * sample_rate_hz / TAU;
    let max_hz = 0.49 * sample_rate_hz;
    // Hilbert H1 has +-90 deg quadrature only across audio passband; ignore near-zero static shifts.
    if coh > 0.75 && delta_hz.abs() >= 1.5 && delta_hz.abs() <= max_hz {
        Some(delta_hz.clamp(-max_hz, max_hz))
    } else {
        None
    }
}

/// Borrowed dry/wet/residual stereo slices and post-warmup start index for front-end seeding.
pub(super) struct TelemetrySeedSlices<'a> {
    pub input_l: &'a [f64],
    pub input_r: &'a [f64],
    pub target_l: &'a [f64],
    pub target_r: &'a [f64],
    pub res_l: &'a [f64],
    pub res_r: &'a [f64],
    pub start: usize,
}

/// Seeds `Op-N[Pre]`, `SensoryQuad`, `phasor_freq_hz`, and even-order `rect_sign` polarity from
/// aligned dry/wet telemetry without inventing spurious quantization on clean signals.
pub(super) fn seed_telemetry_and_front_end(
    model: &mut SonaModelF64,
    _op_p: &OpPProbeSummary,
    slices: &TelemetrySeedSlices<'_>,
    hint: Option<&Pass1PhysicsHint>,
) {
    let TelemetrySeedSlices {
        input_l,
        input_r,
        target_l,
        target_r,
        res_l,
        res_r,
        start,
    } = *slices;
    let n = input_l
        .len()
        .min(input_r.len())
        .min(target_l.len())
        .min(target_r.len());
    let sr = model.sample_rate_hz.max(8_000.0);

    // 1. Signed phasor frequency strictly from verified dry->wet SSB demodulation (never raw dry pitch).
    if let Some(ssb_hz) = estimate_signed_ssb_shift_hz(
        &input_l[..n],
        &input_r[..n],
        &target_l[..n],
        &target_r[..n],
        sr,
    ) {
        model.phasor_freq_hz[0] = ssb_hz;
    } else {
        let res_e: f64 = res_l[start..n].iter().map(|v| v * v).sum::<f64>()
            + res_r[start..n].iter().map(|v| v * v).sum::<f64>();
        let tgt_e: f64 = target_l[start..n].iter().map(|v| v * v).sum::<f64>()
            + target_r[start..n].iter().map(|v| v * v).sum::<f64>();
        if res_e > 0.04 * tgt_e
            && let Some(ssb_hz) = estimate_signed_ssb_shift_hz(
                &input_l[..n],
                &input_r[..n],
                &res_l[..n],
                &res_r[..n],
                sr,
            )
        {
            model.phasor_freq_hz[0] = ssb_hz;
        }
    }

    // 2. Even-order polarity -> discrete CoreQuad rect_sign seeding.
    let asym = if let Some(h) = hint.and_then(|v| v.even_odd_asymmetry) {
        h
    } else if n > start + 8 {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for t in start..n {
            let xm = 0.5 * (input_l[t] + input_r[t]);
            let ym_res = 0.5 * (res_l[t] + res_r[t]);
            let x2 = xm * xm;
            num += ym_res * x2;
            den += x2 * x2;
        }
        if den > 1.0e-14 { num / den } else { 0.0 }
    } else {
        0.0
    };
    if asym.abs() > 1.0e-3 {
        let sgn = if asym < 0.0 { -1.0 } else { 1.0 };
        model.core_quads[0].rect_sign = [sgn, sgn, 1.0, -1.0];
    }

    // 3. Zero-bias data-driven Op-N[Pre] ZOH hold & bit-depth telemetry (0.0 on clean audio).
    model.op_n_pre_gamma_bc = 0.0;
    model.op_n_pre_zoh_hold_depth = 0.0;
    model.op_n_pre_kappa_h = 0.0;
    model.op_n_pre_beta_q = 0.0;
    if n > start + 64 {
        let m = (n - start).min(8_192);
        let y_slice = &target_l[start..start + m];
        let x_slice = &input_l[start..start + m];
        let r_slice = &res_l[start..start + m];
        let y_rms = (y_slice.iter().map(|&v| v * v).sum::<f64>() / (m as f64)).sqrt();
        let x_rms = (x_slice.iter().map(|&v| v * v).sum::<f64>() / (m as f64)).sqrt();
        if y_rms > 1.0e-6 && x_rms > 1.0e-6 {
            let eps_flat = 1.0e-6 * y_rms;
            let y_flat_runs = y_slice
                .windows(2)
                .filter(|w| (w[1] - w[0]).abs() <= eps_flat)
                .count() as f64
                / ((m - 1) as f64);
            let x_flat_runs = x_slice
                .windows(2)
                .filter(|w| (w[1] - w[0]).abs() <= 1.0e-6 * x_rms)
                .count() as f64
                / ((m - 1) as f64);
            let plateau_excess = y_flat_runs - x_flat_runs;
            if plateau_excess > 0.35 && y_flat_runs > 0.40 {
                // Only seed ZOH hold depth when crisp sample-and-hold plateaus occur in wet vs dry.
                let hold_ratio =
                    (1.0 - (1.0 - plateau_excess).clamp(1.0e-4, 1.0)).clamp(0.1, 0.999);
                model.op_n_pre_zoh_hold_depth = hold_ratio;
                model.op_n_pre_kappa_h = 0.85;
                model.op_n_pre_gamma_bc = 0.5;
            }
            // Detect coarse staircase quantization only when zero-diff plateaus ALSO accompany discrete step clusters.
            if plateau_excess > 0.25 && y_flat_runs > 0.30 {
                let mut active_diffs = Vec::with_capacity(m);
                for w in y_slice.windows(2) {
                    let d = (w[1] - w[0]).abs();
                    if d > eps_flat {
                        active_diffs.push(d);
                    }
                }
                if active_diffs.len() > 16 {
                    active_diffs.sort_by(f64::total_cmp);
                    let step_est = active_diffs[active_diffs.len() / 8];
                    if step_est > 0.02 * y_rms {
                        let bits_est = (1.0 / step_est.max(1.0e-6)).log2().clamp(1.0, 12.0);
                        model.op_n_pre_beta_q = bits_est;
                        model.op_n_pre_gamma_bc = model.op_n_pre_gamma_bc.max(0.5);
                    }
                }
            }
            // Detect smoothed/partial-dry ZOH clock comb in linear-FIR residual |d2(res)| vs |d2(dry)|.
            let max_xy_diff = y_slice
                .iter()
                .zip(x_slice)
                .map(|(yv, xv)| (yv - xv).abs())
                .fold(0.0_f64, f64::max);
            let res_e: f64 = r_slice.iter().map(|v| v * v).sum();
            let tgt_e: f64 = y_slice.iter().map(|v| v * v).sum();
            if model.op_n_pre_zoh_hold_depth <= 0.0
                && max_xy_diff > 1.0e-6 * y_rms
                && res_e > 0.001 * tgt_e
                && m >= 256
            {
                let n_fft = if m >= 2_048 {
                    2_048
                } else if m >= 1_024 {
                    1_024
                } else if m >= 512 {
                    512
                } else {
                    256
                };
                if let Ok(plan) = Radix2FftPlan::new(n_fft) {
                    let off = m - n_fft;
                    let norm_d2_spec = |sig: &[f64]| -> Vec<f64> {
                        let mut env = vec![0.0_f64; n_fft];
                        for t in 1..(n_fft - 1) {
                            env[t] = (sig[t + 1] - 2.0 * sig[t] + sig[t - 1]).abs();
                        }
                        let mean = env.iter().sum::<f64>() / (n_fft as f64);
                        let mut re = Vec::with_capacity(n_fft);
                        let denom = ((n_fft - 1) as f64).max(1.0);
                        for (t, &v) in env.iter().enumerate() {
                            let win = 0.5 * (1.0 - (TAU * (t as f64) / denom).cos());
                            re.push((v - mean) * win);
                        }
                        let mut im = vec![0.0_f64; n_fft];
                        plan.fft_in_place(&mut re, &mut im);
                        let half = n_fft / 2;
                        let mut pwr = vec![0.0_f64; half];
                        let mut tot = 0.0_f64;
                        for k in 1..half {
                            let p = re[k] * re[k] + im[k] * im[k];
                            pwr[k] = p;
                            tot += p;
                        }
                        let inv = 1.0 / tot.max(1.0e-18);
                        for p in &mut pwr[1..half] {
                            *p *= inv;
                        }
                        pwr
                    };
                    let p_res = norm_d2_spec(&r_slice[off..off + n_fft]);
                    let p_dry = norm_d2_spec(&x_slice[off..off + n_fft]);
                    let k_lo = (n_fft / 48).max(4);
                    let k_hi = ((n_fft * 48) / 100).min(n_fft / 2 - 1);
                    if k_hi > k_lo + 4 {
                        let mut band: Vec<f64> = p_res[k_lo..=k_hi].to_vec();
                        band.sort_by(f64::total_cmp);
                        let med = band[band.len() / 2].max(1.0e-12);
                        let k_dom = if _op_p.pitch_confidence > 0.85 && _op_p.dominant_freq_hz > 0.0
                        {
                            (_op_p.dominant_freq_hz * (n_fft as f64) / sr).round() as isize
                        } else {
                            0
                        };
                        let mut best_k = 0_usize;
                        let mut best_exc = 0.0_f64;
                        for k in k_lo..=k_hi {
                            let is_harm = k_dom > 0
                                && (1..=8_isize).any(|h| ((k as isize) - h * k_dom).abs() <= 2);
                            if is_harm {
                                continue;
                            }
                            let exc = (p_res[k] - 2.0 * p_dry[k]).max(0.0);
                            if exc > best_exc {
                                best_exc = exc;
                                best_k = k;
                            }
                        }
                        if best_k > 0
                            && p_res[best_k] > 0.03
                            && best_exc > 0.02
                            && (p_res[best_k] / med) > 12.0
                        {
                            let mut k_fund = best_k;
                            for div in [4_usize, 3, 2] {
                                let k_c = (best_k + div / 2) / div;
                                if k_c >= k_lo {
                                    let lo_b = k_c.saturating_sub(2).max(k_lo);
                                    let hi_b = (k_c + 2).min(k_hi);
                                    if let Some((kb, _)) = (lo_b..=hi_b)
                                        .filter(|&b| {
                                            let exc = (p_res[b] - 2.0 * p_dry[b]).max(0.0);
                                            p_res[b] > 0.25 * p_res[best_k]
                                                && exc > 0.01
                                                && (p_res[b] / med) > 8.0
                                        })
                                        .map(|b| (b, p_res[b]))
                                        .max_by(|a, b| a.1.total_cmp(&b.1))
                                    {
                                        k_fund = kb;
                                        break;
                                    }
                                }
                            }
                            model.op_n_pre_zoh_hold_depth =
                                (1.0 - (k_fund as f64) / (n_fft as f64)).clamp(0.1, 0.98);
                            model.op_n_pre_kappa_h = 0.75;
                            model.op_n_pre_gamma_bc = 0.5;
                        }
                    }
                }
            }
        }
    }

    // 4. Data-driven full-capture SensoryQuad envelope/filter init (only on genuine slow
    // dynamic range modulation so static waveshapers never throttle input gain before Pass 2).
    if n > start + 256 {
        let alpha = (1.0 - (-1.0 / (0.002 * sr)).exp()).clamp(1.0e-4, 0.2);
        let one_m_alpha = 1.0 - alpha;
        let block_len = (0.012 * sr).round().clamp(128.0, 2_048.0) as usize;
        let settle_frames = (0.002 * sr).round().clamp(32.0, 256.0) as usize;

        let mut dry_peak_env = 0.0_f64;
        let mut scan_env = 0.0_f64;
        let mut block_stats: Vec<(f64, f64)> = Vec::with_capacity((n - start) / block_len + 1);
        let (mut xx, mut xy, mut yy, mut x_pk, mut y_pk, mut blk_cnt) =
            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0_usize);
        for t in start..n {
            let xl = input_l[t];
            let xr = input_r[t];
            let yl = target_l[t];
            let yr = target_r[t];
            let ax = 0.5 * (xl.abs() + xr.abs());
            scan_env = one_m_alpha * scan_env + alpha * ax;
            if t >= start + settle_frames && scan_env > dry_peak_env {
                dry_peak_env = scan_env;
            }
            xx += xl * xl + xr * xr;
            xy += xl * yl + xr * yr;
            yy += yl * yl + yr * yr;
            x_pk = x_pk.max(xl.abs()).max(xr.abs());
            y_pk = y_pk.max(yl.abs()).max(yr.abs());
            blk_cnt += 1;
            if blk_cnt == block_len {
                let min_e = 1.0e-8 * (block_len as f64);
                if xx > min_e && yy > min_e {
                    let nl_res = (1.0 - (xy * xy) / (xx * yy)).clamp(0.0, 1.0);
                    let x_rms = (xx / (2.0 * block_len as f64)).sqrt();
                    let y_rms = (yy / (2.0 * block_len as f64)).sqrt();
                    let cf_x = (x_pk / x_rms.max(1.0e-12)).max(1.0);
                    let cf_y = (y_pk / y_rms.max(1.0e-12)).max(1.0);
                    let cf_ratio = (cf_y / cf_x).clamp(0.25, 2.0);
                    block_stats.push((xx, nl_res / cf_ratio));
                }
                xx = 0.0;
                xy = 0.0;
                yy = 0.0;
                x_pk = 0.0;
                y_pk = 0.0;
                blk_cnt = 0;
            }
        }

        let active_floor = (0.01 * dry_peak_env).max(1.0e-4);
        let sample_stride = ((n - start) / 1_024).max(64);
        let mut dry_env = 0.0_f64;
        let mut wet_env = 0.0_f64;
        let mut dry_samples = Vec::with_capacity(((n - start) / sample_stride) + 2);
        let (mut sum_x, mut sum_x2, mut sum_xy, mut sum_y, mut cnt) =
            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for t in start..n {
            let ax = 0.5 * (input_l[t].abs() + input_r[t].abs());
            let ay = 0.5 * (target_l[t].abs() + target_r[t].abs());
            dry_env = one_m_alpha * dry_env + alpha * ax;
            wet_env = one_m_alpha * wet_env + alpha * ay;
            if t >= start + settle_frames && dry_env > active_floor {
                if (t - start).is_multiple_of(sample_stride) {
                    dry_samples.push(dry_env);
                }
                let log_g = (wet_env / dry_env).clamp(0.05, 4.0) - 1.0;
                sum_x += dry_env;
                sum_x2 += dry_env * dry_env;
                sum_xy += dry_env * log_g;
                sum_y += log_g;
                cnt += 1.0;
            }
        }
        dry_samples.sort_by(f64::total_cmp);
        let dynamic_ratio = if dry_samples.len() >= 10 {
            let p10 = dry_samples[dry_samples.len() / 10].max(1.0e-6);
            let p90 = dry_samples[(dry_samples.len() * 9) / 10];
            p90 / p10
        } else {
            1.0
        };
        if cnt > 64.0 && dynamic_ratio > 1.6 {
            let mx = sum_x / cnt;
            let my = sum_y / cnt;
            let var_x = (sum_x2 / cnt - mx * mx).max(1.0e-12);
            let std_x = var_x.sqrt();
            let cov = sum_xy / cnt - mx * my;
            let slope = cov / var_x;
            let frac_swing = (slope * std_x).abs();
            let compressor_or_expander_ok = if slope > 0.0 {
                true
            } else if slope < 0.0 && !block_stats.is_empty() {
                let max_blk_xx = block_stats.iter().map(|&(e, _)| e).fold(0.0_f64, f64::max);
                let mut loud_nl: Vec<f64> = block_stats
                    .iter()
                    .filter(|&&(e, _)| e >= 0.25 * max_blk_xx)
                    .map(|&(_, r)| r)
                    .collect();
                if loud_nl.is_empty() {
                    false
                } else {
                    loud_nl.sort_by(f64::total_cmp);
                    let p75_idx = (loud_nl.len() * 3 / 4).min(loud_nl.len() - 1);
                    loud_nl[p75_idx] < 0.12
                }
            } else {
                false
            };
            if frac_swing > 0.12 && slope.is_finite() && compressor_or_expander_ok {
                let freqs = [120.0, 500.0, 2_000.0, 7_500.0];
                for (i, &f_hz) in freqs.iter().enumerate() {
                    model.sense_svf_g[i] =
                        (core::f64::consts::PI * f_hz / sr).tan().clamp(1.0e-4, 8.0);
                    model.sense_tone_lp[i] = 1.0;
                    model.sense_tone_bp[i] = 0.25;
                }
                model.sense_lru_kappa = [0.95; 4];
                model.sense_vca_w = [0.5, 0.25, 0.0, 0.0];
                model.sense_vca_theta_lin = 0.005;
                model.sense_vca_c_knee = 0.02;
                model.sense_vca_l_scale = -4.0;
                model.sense_vca_s_slope = (-0.5 * slope).clamp(-2.0, 2.0);
                model.sense_peak_rms_mix = 0.25;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ssb_signed_demodulation_and_op_n_pre_and_rect_sign_telemetry() {
        let n = 4_096_usize;
        let sr = 48_000.0_f64;
        let dry_l: Vec<f64> = (0..n)
            .map(|t| 0.4 * (TAU * 1_000.0 * (t as f64) / sr).cos())
            .collect();
        let dry_r: Vec<f64> = dry_l.clone();

        // Positive +150 Hz and negative -220 Hz single-sideband frequency shift.
        for shift_hz in [150.0_f64, -220.0_f64] {
            let wet_l: Vec<f64> = (0..n)
                .map(|t| 0.4 * (TAU * (1_000.0 + shift_hz) * (t as f64) / sr).cos())
                .collect();
            let est = estimate_signed_ssb_shift_hz(&dry_l, &dry_r, &wet_l, &wet_l, sr)
                .expect("expected signed SSB shift estimate");
            assert!(
                (est - shift_hz).abs() < 8.0,
                "SSB shift mismatch: est={est} expected={shift_hz}"
            );
        }

        // Static non-shifted signal yields None (leaves phasor_freq_hz untouched or 0).
        assert!(estimate_signed_ssb_shift_hz(&dry_l, &dry_r, &dry_l, &dry_r, sr).is_none());

        // ZOH staircase signal triggers op_n_pre_zoh_hold_depth > 0, clean audio leaves it 0.0.
        let mut zoh_y = vec![0.0_f64; n];
        for t in 0..n {
            zoh_y[t] = (4.0 * dry_l[(t / 8) * 8]).round() / 4.0;
        }
        let mut mdl_zoh = SonaModelF64::new(sr);
        let op_p = run_cpu_op_p_probe(&dry_l, &dry_r, sr);
        seed_telemetry_and_front_end(
            &mut mdl_zoh,
            &op_p,
            &TelemetrySeedSlices {
                input_l: &dry_l,
                input_r: &dry_r,
                target_l: &zoh_y,
                target_r: &zoh_y,
                res_l: &zoh_y,
                res_r: &zoh_y,
                start: 32,
            },
            None,
        );
        assert!(mdl_zoh.op_n_pre_zoh_hold_depth > 0.2);
        assert!(mdl_zoh.op_n_pre_gamma_bc > 0.0);

        let mut mdl_clean = SonaModelF64::new(sr);
        let zero_res = vec![0.0_f64; n];
        seed_telemetry_and_front_end(
            &mut mdl_clean,
            &op_p,
            &TelemetrySeedSlices {
                input_l: &dry_l,
                input_r: &dry_r,
                target_l: &dry_l,
                target_r: &dry_r,
                res_l: &zero_res,
                res_r: &zero_res,
                start: 32,
            },
            None,
        );
        assert_eq!(mdl_clean.op_n_pre_gamma_bc, 0.0);
        assert_eq!(mdl_clean.op_n_pre_zoh_hold_depth, 0.0);
        assert_eq!(mdl_clean.op_n_pre_kappa_h, 0.0);
        assert_eq!(mdl_clean.op_n_pre_beta_q, 0.0);
        assert_eq!(mdl_clean.phasor_freq_hz, [0.0; 4]);

        // Even-order negative polarity detection sets rect_sign[0] = -1.0.
        let mut even_res = vec![0.0_f64; n];
        for t in 0..n {
            even_res[t] = -0.35 * dry_l[t] * dry_l[t];
        }
        let mut mdl_neg = SonaModelF64::new(sr);
        seed_telemetry_and_front_end(
            &mut mdl_neg,
            &op_p,
            &TelemetrySeedSlices {
                input_l: &dry_l,
                input_r: &dry_r,
                target_l: &dry_l,
                target_r: &dry_r,
                res_l: &even_res,
                res_r: &even_res,
                start: 32,
            },
            None,
        );
        assert_eq!(mdl_neg.core_quads[0].rect_sign[0], -1.0);
    }

    #[test]
    fn test_full_capture_sensory_scan_distinguishes_dynamics_from_static_clipper_and_lti() {
        let sr = 48_000.0_f64;
        let n = 65_536_usize;
        let split = 32_768_usize;
        // [0..32_768] constant-RMS multisine followed by [32_768..65_536] stepped amplitude staircase.
        let dry_l: Vec<f64> = (0..n)
            .map(|t| {
                let p = (t as f64) / sr * TAU;
                let base = 0.34 * (190.0 * p).sin()
                    + 0.28 * (530.0 * p).cos()
                    + 0.22 * (1_170.0 * p).sin()
                    + 0.16 * (2_640.0 * p).cos();
                let amp = if t < split {
                    0.32
                } else {
                    match (t - split) / 8_192 {
                        0 => 0.04,
                        1 => 0.22,
                        2 => 0.55,
                        _ => 0.90,
                    }
                };
                amp * base
            })
            .collect();
        let dry_r = dry_l.clone();
        let op_p = run_cpu_op_p_probe(&dry_l, &dry_r, sr);
        let run_init = |tgt: &[f64]| -> SonaModelF64 {
            let mut m = SonaModelF64::new(sr);
            let zeros = vec![0.0_f64; n];
            seed_telemetry_and_front_end(
                &mut m,
                &op_p,
                &TelemetrySeedSlices {
                    input_l: &dry_l,
                    input_r: &dry_r,
                    target_l: tgt,
                    target_r: tgt,
                    res_l: &zeros,
                    res_r: &zeros,
                    start: 512,
                },
                None,
            );
            m
        };

        // 1. Optical/VCA compressor (slow envelope gain reduction): must seed SensoryQuad VCA (>0 slope).
        let mut comp_env = 0.0_f64;
        let comp_y: Vec<f64> = dry_l
            .iter()
            .map(|&x| {
                let over = (x.abs() - 0.05).max(0.0);
                let a = if over > comp_env {
                    1.0 / (0.010 * sr)
                } else {
                    1.0 / (0.080 * sr)
                };
                comp_env += a * (over - comp_env);
                x / (1.0 + 4.5 * comp_env)
            })
            .collect();
        let m_comp = run_init(&comp_y);
        assert!(
            m_comp.sense_vca_s_slope > 0.1,
            "comp s_slope={}",
            m_comp.sense_vca_s_slope
        );
        assert!(m_comp.sense_vca_w[0] > 0.1);

        // 2. Gated expander (quiet steps gated down): must seed SensoryQuad VCA (<0 slope).
        let mut gate_env = 0.0_f64;
        let gate_y: Vec<f64> = dry_l
            .iter()
            .map(|&x| {
                gate_env = 0.995 * gate_env + 0.005 * x.abs();
                let g = (gate_env / 0.08).clamp(0.05, 1.0);
                x * g
            })
            .collect();
        let m_gate = run_init(&gate_y);
        assert!(
            m_gate.sense_vca_s_slope < -0.1,
            "gate s_slope={}",
            m_gate.sense_vca_s_slope
        );
        assert!(m_gate.sense_vca_w[0] > 0.1);

        // 3. Static memoryless clipper y = tanh(8 * x): must NOT falsely seed SensoryQuad VCA.
        let clip_y: Vec<f64> = dry_l.iter().map(|&x| (8.0 * x).tanh()).collect();
        let m_clip = run_init(&clip_y);
        assert_eq!(m_clip.sense_vca_s_slope, 0.0);
        assert_eq!(m_clip.sense_vca_w, [0.0; 4]);

        // 4. Pure LTI filter: must NOT falsely seed SensoryQuad VCA.
        let mut lp_s = 0.0_f64;
        let lti_y: Vec<f64> = dry_l
            .iter()
            .map(|&x| {
                lp_s = 0.75 * lp_s + 0.25 * x;
                lp_s
            })
            .collect();
        let m_lti = run_init(&lti_y);
        assert_eq!(m_lti.sense_vca_s_slope, 0.0);
        assert_eq!(m_lti.sense_vca_w, [0.0; 4]);
    }
}
