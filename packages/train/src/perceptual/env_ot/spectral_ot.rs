//! 1-D `Spectral-OT` Wasserstein-1 distance over noise-floored log-frequency power spectra,
//! delegating exact suffix-sum quotient-rule VJP to [`super::env_ot_band_loss_and_vjp`] with
//! exact Hann-windowed FFT adjoint pullback (`ADR-0030`, `ref[train.pipeline.offline-attention]`).

use core::f64::consts::TAU;

use crate::error::TrainError;
use crate::losses::fft::Radix2FftPlan;

use super::env_ot_band_loss_and_vjp;

/// Default log-frequency bin count (`128`) for 1-D `Spectral-OT` frequency alignment.
pub const SPECTRAL_OT_NUM_BINS: usize = 128;

/// Relative noise-floor threshold (`1e-5` = `-50 dB` below target peak power) for smooth rational
/// spectral energy gating $f(E) = E^2 / (E + \tau_{\text{noise}})$ inside [`SpectralOtPlan`].
pub const SPECTRAL_OT_NOISE_FLOOR_REL: f64 = 1.0e-5;

const _: () = {
    assert!(SPECTRAL_OT_NUM_BINS >= 64 && SPECTRAL_OT_NUM_BINS <= 256);
    assert!(SPECTRAL_OT_NOISE_FLOOR_REL > 0.0 && SPECTRAL_OT_NOISE_FLOOR_REL <= 1.0e-3);
};

/// 1-D `Spectral-OT` plan computing noise-floored log-frequency Wasserstein-1 distance via
/// [`env_ot_band_loss_and_vjp`] with exact Hann-windowed FFT adjoint pullback (`ADR-0030`,
/// `ref[train.pipeline.offline-attention]`).
#[derive(Clone, Debug)]
pub struct SpectralOtPlan {
    n_fft: usize,
    plan: Radix2FftPlan,
    hann: Vec<f64>,
    num_bins: usize,
    /// Per FFT bin `k in 0..half`: `(b_lo, w_lo, b_hi, w_hi)` linear splatting onto log-frequency grid.
    splat: Vec<(usize, f64, usize, f64)>,
    huber_delta: f64,
}

impl SpectralOtPlan {
    /// Builds a 1-D `Spectral-OT` plan for radix-2 `n_fft` (`>= 64`) and `num_bins` (`>= 16`).
    pub fn new(
        n_fft: usize,
        sample_rate_hz: f64,
        num_bins: usize,
        huber_delta: f64,
    ) -> Result<Self, TrainError> {
        let nf = n_fft.next_power_of_two().clamp(64, 8_192);
        let nb = num_bins.clamp(16, 512);
        let sr = sample_rate_hz.clamp(8_000.0, 384_000.0);
        let plan = Radix2FftPlan::new(nf)?;
        let hann: Vec<f64> = (0..nf)
            .map(|i| 0.5 - 0.5 * (TAU * (i as f64) / (nf as f64)).cos())
            .collect();
        let half = nf / 2;
        let f_min = 20.0_f64;
        let f_max = (0.48 * sr).max(200.0);
        let log_span = (f_max / f_min).ln();
        let df = sr / (nf as f64);
        let mut splat = vec![(0_usize, 0.0_f64, 0_usize, 0.0_f64); half];
        for (k, dst) in splat.iter_mut().enumerate().skip(1) {
            let f = (k as f64) * df;
            if f < f_min || f > f_max {
                continue;
            }
            let pos = ((f / f_min).ln() / log_span) * ((nb - 1) as f64);
            let b0 = (pos.floor() as usize).min(nb - 1);
            let b1 = (b0 + 1).min(nb - 1);
            let frac = (pos - (b0 as f64)).clamp(0.0, 1.0);
            *dst = (b0, 1.0 - frac, b1, frac);
        }
        Ok(Self {
            n_fft: nf,
            plan,
            hann,
            num_bins: nb,
            splat,
            huber_delta: huber_delta.max(1.0e-7),
        })
    }

    /// Evaluates 1-D `Spectral-OT` Wasserstein-1 loss between time-domain `y_hat` and `y_tgt`
    /// along noise-floored log-frequency spectra and optionally accumulates exact time-domain
    /// VJP gradients into `grad_y_hat`.
    pub fn loss_and_vjp(
        &self,
        y_hat: &[f64],
        y_tgt: &[f64],
        grad_y_hat: Option<&mut [f64]>,
    ) -> Result<f64, TrainError> {
        let n = y_hat.len().min(y_tgt.len());
        if n == 0 {
            return Err(TrainError::InvalidDimensions {
                context: "SpectralOtPlan::loss_and_vjp",
                expected: 1,
                actual: 0,
            });
        }
        let nf = self.n_fft;
        let half = nf / 2;
        let hop = (nf / 2).max(1);
        let mut starts = vec![0_usize];
        if n > nf {
            let mut st = hop;
            while st + nf <= n {
                starts.push(st);
                st += hop;
            }
            if *starts.last().unwrap_or(&0) + nf < n {
                starts.push(n - nf);
            }
        }
        let inv_seg = 1.0 / (starts.len() as f64);
        let need_grad = grad_y_hat.is_some();

        let mut e_hat = vec![0.0_f64; self.num_bins];
        let mut e_tgt = vec![0.0_f64; self.num_bins];
        let mut cached_hat: Vec<(Vec<f64>, Vec<f64>)> = if need_grad {
            Vec::with_capacity(starts.len())
        } else {
            Vec::new()
        };
        let mut re = vec![0.0_f64; nf];
        let mut im = vec![0.0_f64; nf];

        for &st in &starts {
            let seg_len = nf.min(n - st);
            re.fill(0.0);
            im.fill(0.0);
            for i in 0..seg_len {
                let w = self.hann[i];
                re[i] = y_hat[st + i] * w;
                im[i] = y_tgt[st + i] * w;
            }
            self.plan.fft_in_place(&mut re, &mut im);
            let mut h_re_seg = if need_grad {
                vec![0.0_f64; half]
            } else {
                Vec::new()
            };
            let mut h_im_seg = if need_grad {
                vec![0.0_f64; half]
            } else {
                Vec::new()
            };
            for k in 1..half {
                let (b0, w0, b1, w1) = self.splat[k];
                if w0 == 0.0 && w1 == 0.0 {
                    continue;
                }
                let km = nf - k;
                let hr = 0.5 * (re[k] + re[km]);
                let hi = 0.5 * (im[k] - im[km]);
                let tr = 0.5 * (im[k] + im[km]);
                let ti = 0.5 * (re[km] - re[k]);
                let ph = (hr * hr + hi * hi) * inv_seg;
                let pt = (tr * tr + ti * ti) * inv_seg;
                e_hat[b0] += w0 * ph;
                e_hat[b1] += w1 * ph;
                e_tgt[b0] += w0 * pt;
                e_tgt[b1] += w1 * pt;
                if need_grad {
                    h_re_seg[k] = hr;
                    h_im_seg[k] = hi;
                }
            }
            if need_grad {
                cached_hat.push((h_re_seg, h_im_seg));
            }
        }

        // Smooth rational noise-floor gate `f(E) = E^2 / (E + tau)` suppressing < -50 dB bins.
        let max_tgt = e_tgt.iter().copied().fold(0.0_f64, f64::max);
        let tau = SPECTRAL_OT_NOISE_FLOOR_REL * max_tgt + 1.0e-18;
        let mut f_hat = vec![0.0_f64; self.num_bins];
        let mut f_tgt = vec![0.0_f64; self.num_bins];
        let mut df_hat = vec![0.0_f64; self.num_bins];
        for b in 0..self.num_bins {
            let eh = e_hat[b].max(0.0);
            let et = e_tgt[b].max(0.0);
            let dh = eh + tau;
            let dt = et + tau;
            f_hat[b] = (eh * eh) / dh;
            f_tgt[b] = (et * et) / dt;
            df_hat[b] = (eh * (eh + 2.0 * tau)) / (dh * dh);
        }

        let mut grad_f = if need_grad {
            vec![0.0_f64; self.num_bins]
        } else {
            Vec::new()
        };
        let loss = env_ot_band_loss_and_vjp(
            &f_hat,
            &f_tgt,
            self.huber_delta,
            need_grad.then_some(grad_f.as_mut_slice()),
        )?;

        if let Some(grad_y) = grad_y_hat {
            if grad_y.len() < n {
                return Err(TrainError::InvalidDimensions {
                    context: "SpectralOtPlan::loss_and_vjp(grad)",
                    expected: n,
                    actual: grad_y.len(),
                });
            }
            let grad_e: Vec<f64> = (0..self.num_bins).map(|b| grad_f[b] * df_hat[b]).collect();
            let scale_ifft = nf as f64;
            for (seg_idx, &st) in starts.iter().enumerate() {
                let seg_len = nf.min(n - st);
                let (ref h_re, ref h_im) = cached_hat[seg_idx];
                re.fill(0.0);
                im.fill(0.0);
                for k in 1..half {
                    let (b0, w0, b1, w1) = self.splat[k];
                    if w0 == 0.0 && w1 == 0.0 {
                        continue;
                    }
                    let gp = inv_seg * (w0 * grad_e[b0] + w1 * grad_e[b1]);
                    let ar = gp * h_re[k];
                    let ai = gp * h_im[k];
                    re[k] = ar;
                    im[k] = ai;
                    re[nf - k] = ar;
                    im[nf - k] = -ai;
                }
                self.plan.ifft_in_place(&mut re, &mut im);
                for i in 0..seg_len {
                    grad_y[st + i] += scale_ifft * re[i] * self.hann[i];
                }
            }
        }

        Ok(loss)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spectral_ot_vjp_matches_central_fd_and_is_unimodal_across_frequency_shift() {
        let sr = 48_000.0;
        let n = 1_024_usize;
        let plan = SpectralOtPlan::new(512, sr, SPECTRAL_OT_NUM_BINS, 1.0e-4).unwrap();
        let make_tone = |f_hz: f64| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    let t = (i as f64) / sr;
                    0.5 * (TAU * f_hz * t).sin() + 0.2 * (TAU * (2.0 * f_hz) * t + 0.3).sin()
                })
                .collect()
        };
        let y_tgt = make_tone(880.0);
        let y_hat = make_tone(640.0);
        let mut grad = vec![0.0_f64; n];
        let l0 = plan.loss_and_vjp(&y_hat, &y_tgt, Some(&mut grad)).unwrap();
        assert!(l0 > 0.0);

        let eps = 1.0e-4;
        let max_g = grad.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let mut max_rel = 0.0_f64;
        for idx in [17_usize, 128, 333, 511, 777, 980] {
            let (mut yp, mut ym) = (y_hat.clone(), y_hat.clone());
            yp[idx] += eps;
            ym[idx] -= eps;
            let lp = plan.loss_and_vjp(&yp, &y_tgt, None).unwrap();
            let lm = plan.loss_and_vjp(&ym, &y_tgt, None).unwrap();
            let fd = (lp - lm) / (2.0 * eps);
            let denom = fd
                .abs()
                .max(grad[idx].abs())
                .max(1.0e-3 * max_g)
                .max(1.0e-10);
            let rel = (grad[idx] - fd).abs() / denom;
            max_rel = max_rel.max(rel);
        }
        assert!(
            max_rel < 1.0e-6,
            "Spectral-OT VJP FD mismatch: {max_rel:.3e}"
        );

        let l_far = plan.loss_and_vjp(&make_tone(520.0), &y_tgt, None).unwrap();
        let l_mid = plan.loss_and_vjp(&make_tone(700.0), &y_tgt, None).unwrap();
        let l_near = plan.loss_and_vjp(&make_tone(840.0), &y_tgt, None).unwrap();
        let l_exact = plan.loss_and_vjp(&y_tgt, &y_tgt, None).unwrap();
        assert!(l_far > l_mid && l_mid > l_near && l_near > l_exact && l_exact < 1.0e-12);

        // Edge guards: empty slices, short grad buffer, and non-multiple tail frame.
        assert!(plan.loss_and_vjp(&[], &[], None).is_err());
        let mut short_g = vec![0.0_f64; 10];
        assert!(
            plan.loss_and_vjp(&y_hat, &y_tgt, Some(&mut short_g))
                .is_err()
        );
        let l_tail = plan
            .loss_and_vjp(&y_hat[..700], &y_tgt[..700], None)
            .unwrap();
        assert!(l_tail.is_finite() && l_tail > 0.0);
    }
}
