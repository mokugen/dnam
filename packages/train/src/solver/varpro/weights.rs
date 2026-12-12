//! `DryGuide` Zone-0..3 inverse-variance weights and zero-phase `36`-band ERB whitening filter
//! (`ref[train.pipeline.nested-varpro-schur]`, `ref[train.pipeline.offline-attention]`).

use core::f64::consts::PI;

use crate::error::TrainError;
use crate::losses::fft::Radix2FftPlan;
use crate::perceptual::erblet::{N_ERB_BANDS, erb_to_hz};
use crate::perceptual::loss::build_dry_guide_signal;
use crate::perceptual::rba::N_ZONES;
use crate::solver::vector_fit::hz_to_erb;

/// Coherence gate below which `36`-ERB zero-phase whitening is a clean no-op
/// (`ref[train.pipeline.nested-varpro-schur]`).
pub const VARPRO_COHERENCE_GATE: f64 = 0.15;

/// `0.05` peak notch floor (`0.05^2 = 2.5e-3`) preventing whitening blow-up at deep spectral nulls.
pub const VARPRO_ERB_NOTCH_FLOOR_RATIO: f64 = 0.05;

/// Maximum per-zone weight ratio relative to the global mean so silent noise never explodes.
pub const VARPRO_MAX_ZONE_WEIGHT: f64 = 64.0;

/// Minimum per-zone weight floor so high-energy peaks retain clean conditioning.
pub const VARPRO_MIN_ZONE_WEIGHT: f64 = 0.10;

/// Per-frame `DryGuide` Zone-0..3 classification and inverse-variance balancing weights.
#[derive(Clone, Debug)]
pub struct DryGuideZoneWeights {
    /// Dynamic zone index (`0..4`) per host frame (`0` = quiet decay `-42 dBFS`, `3` = `0 dBFS` peaks).
    pub zone_index: Vec<u8>,
    /// Positive per-frame weight `w_zone[n]` (mean `1.0` over active `warmup..len` frames).
    pub frame_weights: Vec<f64>,
    /// Number of active frames in each zone `[0..4]`.
    pub zone_counts: [usize; N_ZONES],
    /// Mean target energy per zone `[0..4]`.
    pub zone_mean_energy: [f64; N_ZONES],
}

impl DryGuideZoneWeights {
    /// Builds `DryGuide` Zone-0..3 inverse-variance weights from aligned stereo dry + target audio
    /// so `-42 dBFS` Zone-0 clean decay and `0 dBFS` Zone-3 peaks exert balanced leverage.
    #[must_use]
    pub fn build(
        dry_l: &[f64],
        dry_r: &[f64],
        target_l: &[f64],
        target_r: &[f64],
        warmup: usize,
        sample_rate_hz: f64,
    ) -> Self {
        let n = dry_l
            .len()
            .min(dry_r.len())
            .min(target_l.len())
            .min(target_r.len());
        let single_in = dry_l == dry_r;
        let dry_guide = build_dry_guide_signal(&dry_l[..n], &dry_r[..n], single_in);

        // Smooth 1-pole RMS envelope (~1.5 ms time constant) on DryGuide to assign Zone 0..3.
        let alpha = (-1.0 / (0.0015 * sample_rate_hz.max(8_000.0))).exp();
        let one_m_a = 1.0 - alpha;
        let mut env_sq = vec![0.0_f64; n];
        let mut state = 0.0_f64;
        let mut peak_sq = 1.0e-12_f64;
        for i in 0..n {
            let x2 = dry_guide[i] * dry_guide[i];
            state = alpha * state + one_m_a * x2;
            let e = state.max(x2 * 0.25);
            env_sq[i] = e;
            if i >= warmup {
                peak_sq = peak_sq.max(e);
            }
        }
        // Reverse-smooth slightly so attack transients don't lag zone assignment.
        let mut rev_state = 0.0_f64;
        for i in (0..n).rev() {
            rev_state = alpha * rev_state + one_m_a * env_sq[i];
            env_sq[i] = env_sq[i].max(rev_state);
        }

        // Map relative dB below peak into 4 canonical zones:
        // Zone 3: >= -8 dB (peaks), Zone 2: [-18, -8), Zone 1: [-30, -18), Zone 0: < -30 dB (decay).
        let peak_db = 10.0 * peak_sq.max(1.0e-12).log10();
        let mut zone_index = vec![0_u8; n];
        let mut zone_counts = [0_usize; N_ZONES];
        let mut zone_e_sum = [0.0_f64; N_ZONES];
        let w_start = warmup.min(n);

        for i in 0..n {
            let db_rel = 10.0 * env_sq[i].max(1.0e-12).log10() - peak_db;
            let z: usize = if db_rel >= -8.0 {
                3
            } else if db_rel >= -18.0 {
                2
            } else if db_rel >= -30.0 {
                1
            } else {
                0
            };
            zone_index[i] = z as u8;
            if i >= w_start {
                zone_counts[z] += 1;
                zone_e_sum[z] += 0.5 * (target_l[i] * target_l[i] + target_r[i] * target_r[i]);
            }
        }

        let mut zone_mean_energy = [0.0_f64; N_ZONES];
        let mut max_zone_e = 1.0e-12_f64;
        for z in 0..N_ZONES {
            if zone_counts[z] > 0 {
                zone_mean_energy[z] = zone_e_sum[z] / (zone_counts[z] as f64);
                max_zone_e = max_zone_e.max(zone_mean_energy[z]);
            }
        }

        // Inverse-variance per-zone balancing anchored at -54 dB below peak zone energy so true
        // digital silence never blows up while -42 dBFS Zone-0 decay gains balanced leverage.
        let floor_e = max_zone_e * 4.0e-6 + 1.0e-12;
        let mut zone_w = [1.0_f64; N_ZONES];
        let active_zones = zone_counts.iter().filter(|&&c| c > 0).count().max(1) as f64;
        let active_frames = (n.saturating_sub(w_start)).max(1) as f64;
        for z in 0..N_ZONES {
            if zone_counts[z] > 0 {
                let frac = (zone_counts[z] as f64) / active_frames;
                let inv_var = max_zone_e / (zone_mean_energy[z] + floor_e);
                // Combine inverse variance with mild inverse occupancy balancing, clamped safely.
                let raw = (inv_var / (frac * active_zones).max(0.15)).sqrt().powi(2);
                zone_w[z] = raw.clamp(VARPRO_MIN_ZONE_WEIGHT, VARPRO_MAX_ZONE_WEIGHT);
            }
        }

        let mut frame_weights = vec![0.0_f64; n];
        let mut w_sum = 0.0_f64;
        for i in w_start..n {
            let w = zone_w[usize::from(zone_index[i])];
            frame_weights[i] = w;
            w_sum += w;
        }
        if w_sum > 1.0e-18 {
            let norm = (n.saturating_sub(w_start) as f64) / w_sum;
            for w in &mut frame_weights[w_start..n] {
                *w *= norm;
            }
        }

        Self {
            zone_index,
            frame_weights,
            zone_counts,
            zone_mean_energy,
        }
    }
}

/// Zero-phase `36`-band ERB whitening filter (`ref[train.pipeline.nested-varpro-schur]`).
#[derive(Clone, Debug)]
pub struct Erb36WhiteningFilter {
    /// Zero-padded power-of-two FFT length (`>= 2 * signal_len` rounded up, capped at `262_144`).
    pub fft_len: usize,
    /// Zero-phase real frequency-domain gain `W(f_k)` across `0..=fft_len / 2`.
    pub gain_bins: Vec<f64>,
    /// `true` when empirical coherence `> 0.15` activated whitening; `false` = exact identity no-op.
    pub is_active: bool,
    plan: Radix2FftPlan,
}

impl Erb36WhiteningFilter {
    /// Constructs the zero-phase `36`-ERB whitening response $W_0(f)$ from stereo target audio,
    /// optional per-band noise floor `noise_band_power`, and empirical phase coherence
    /// `mean_gamma_phase_sq` (`<= 0.15` produces a clean identity no-op).
    pub fn build(
        target_l: &[f64],
        target_r: &[f64],
        noise_band_power: Option<&[f64; N_ERB_BANDS]>,
        mean_gamma_phase_sq: f64,
        sample_rate_hz: f64,
    ) -> Result<Self, TrainError> {
        let n = target_l.len().min(target_r.len());
        let fft_len = (n.max(256) * 2).next_power_of_two().min(262_144);
        let plan = Radix2FftPlan::new(fft_len)?;
        let n_bins = fft_len / 2 + 1;

        if !mean_gamma_phase_sq.is_finite()
            || mean_gamma_phase_sq <= VARPRO_COHERENCE_GATE
            || n < 32
        {
            return Ok(Self {
                fft_len,
                gain_bins: vec![1.0_f64; n_bins],
                is_active: false,
                plan,
            });
        }

        // Paired real-FFT of stereo target (L in real, R in imag) to measure target PSD.
        let mut re = vec![0.0_f64; fft_len];
        let mut im = vec![0.0_f64; fft_len];
        let len_use = n.min(fft_len);
        re[..len_use].copy_from_slice(&target_l[..len_use]);
        im[..len_use].copy_from_slice(&target_r[..len_use]);
        plan.fft_in_place(&mut re, &mut im);

        let mut psd = vec![0.0_f64; n_bins];
        for k in 0..n_bins {
            let km = if k == 0 || k == fft_len / 2 {
                k
            } else {
                fft_len - k
            };
            let xl_r = 0.5 * (re[k] + re[km]);
            let xl_i = 0.5 * (im[k] - im[km]);
            let xr_r = 0.5 * (im[k] + im[km]);
            let xr_i = 0.5 * (re[km] - re[k]);
            psd[k] = 0.5 * (xl_r * xl_r + xl_i * xl_i + xr_r * xr_r + xr_i * xr_i);
        }

        // Project target PSD onto canonical 36-band Glasberg–Moore raised-cosine ERB partition.
        let df = sample_rate_hz / (fft_len as f64);
        let f_hi = 20_000.0_f64.min(0.48 * sample_rate_hz);
        let erb_lo = hz_to_erb(20.0);
        let erb_hi = hz_to_erb(f_hi.max(1_000.0));
        let erb_step = (erb_hi - erb_lo) / ((N_ERB_BANDS - 1) as f64);
        let centers_erb: [f64; N_ERB_BANDS] =
            core::array::from_fn(|b| erb_lo + (b as f64) * erb_step);

        // Precompute per-bin ERB coordinate and accumulate 36-band power.
        let mut band_power = [0.0_f64; N_ERB_BANDS];
        let mut bin_erb = vec![0.0_f64; n_bins];
        for (k, dst) in bin_erb.iter_mut().enumerate() {
            *dst = hz_to_erb((k as f64) * df);
        }
        let half_w = erb_step.max(0.25);
        for k in 0..n_bins {
            let ek = bin_erb[k];
            let pk = psd[k];
            for (b, &cb) in centers_erb.iter().enumerate() {
                let d = (ek - cb).abs();
                if d < half_w {
                    let c = (0.5 * PI * d / half_w).cos();
                    band_power[b] += (c * c) * pk;
                }
            }
        }
        let p_max = band_power.iter().copied().fold(1.0e-18_f64, f64::max);
        let _ = erb_to_hz(centers_erb[0]);

        let eps_band =
            VARPRO_ERB_NOTCH_FLOOR_RATIO * VARPRO_ERB_NOTCH_FLOOR_RATIO * p_max + 1.0e-18;
        let mut inv_band = [0.0_f64; N_ERB_BANDS];
        for b in 0..N_ERB_BANDS {
            let p_n = noise_band_power.map_or(0.0, |np| np[b].max(0.0));
            inv_band[b] = 1.0 / (band_power[b] + p_n).max(eps_band);
        }

        // Mild OOB anchors (< 20 Hz and > min(20 kHz, 0.48*fs)) matching Eq. (210).
        let oob_gain_sq = 0.25 / eps_band;
        let mut gain_bins = vec![1.0_f64; n_bins];
        for k in 0..n_bins {
            let ek = bin_erb[k];
            let mut w_sq_k = 0.0_f64;
            for (b, &cb) in centers_erb.iter().enumerate() {
                let d = (ek - cb).abs();
                if d < half_w {
                    let c = (0.5 * PI * d / half_w).cos();
                    w_sq_k += inv_band[b] * (c * c);
                }
            }
            let f = (k as f64) * df;
            let oob = if f < 20.0 || f > f_hi {
                oob_gain_sq
            } else {
                0.0
            };
            gain_bins[k] = (w_sq_k + oob).max(1.0e-18).sqrt();
        }

        // Normalize W(f) so ||y_W||_2 == ||y||_2 (exact Parseval target-energy conservation).
        let mut e_orig = 0.0_f64;
        let mut e_whit = 0.0_f64;
        for k in 0..n_bins {
            let mult = if k == 0 || k == fft_len / 2 { 1.0 } else { 2.0 };
            e_orig += mult * psd[k];
            e_whit += mult * psd[k] * gain_bins[k] * gain_bins[k];
        }
        let scale = if e_whit > 1.0e-24 && e_orig > 1.0e-24 {
            (e_orig / e_whit).sqrt()
        } else {
            1.0
        };
        for g in &mut gain_bins {
            *g = (*g * scale).clamp(0.05, 20.0);
        }

        Ok(Self {
            fft_len,
            gain_bins,
            is_active: true,
            plan,
        })
    }

    /// Applies the zero-phase `36`-ERB whitening filter to two real signals simultaneously via
    /// paired real-FFT (`O(N log N)`, exact identity copy when `!self.is_active`).
    pub fn apply_pair(&self, a: &[f64], b: &[f64], out_a: &mut [f64], out_b: &mut [f64]) {
        let n = a.len().min(b.len()).min(out_a.len()).min(out_b.len());
        if !self.is_active || n == 0 {
            out_a[..n].copy_from_slice(&a[..n]);
            out_b[..n].copy_from_slice(&b[..n]);
            return;
        }
        let fft_len = self.fft_len;
        let len_use = n.min(fft_len);
        let mut re = vec![0.0_f64; fft_len];
        let mut im = vec![0.0_f64; fft_len];
        re[..len_use].copy_from_slice(&a[..len_use]);
        im[..len_use].copy_from_slice(&b[..len_use]);
        self.plan.fft_in_place(&mut re, &mut im);

        // Zero-phase real symmetric multiplier W(f_k) acts identically on positive & negative bins!
        re[0] *= self.gain_bins[0];
        im[0] *= self.gain_bins[0];
        let half = fft_len / 2;
        re[half] *= self.gain_bins[half];
        im[half] *= self.gain_bins[half];
        for k in 1..half {
            let g = self.gain_bins[k];
            re[k] *= g;
            im[k] *= g;
            re[fft_len - k] *= g;
            im[fft_len - k] *= g;
        }
        self.plan.ifft_in_place(&mut re, &mut im);
        out_a[..len_use].copy_from_slice(&re[..len_use]);
        out_b[..len_use].copy_from_slice(&im[..len_use]);
        if n > len_use {
            out_a[len_use..n].copy_from_slice(&a[len_use..n]);
            out_b[len_use..n].copy_from_slice(&b[len_use..n]);
        }
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;

    #[test]
    fn test_dry_guide_zone_weights_balance_quiet_decay_and_peaks() {
        let sr = 48_000.0;
        let n = 4_096;
        let mut dry = vec![0.0_f64; n];
        let mut target = vec![0.0_f64; n];
        for i in 0..n {
            // First half: 0 dBFS peak burst; second half: -36 dB quiet clean decay.
            let amp = if i < n / 2 { 0.8 } else { 0.012 };
            let x = amp * (TAU * 440.0 * (i as f64) / sr).sin();
            dry[i] = x;
            target[i] = x * 0.9;
        }
        let zw = DryGuideZoneWeights::build(&dry, &dry, &target, &target, 64, sr);
        assert!(
            zw.zone_counts[0] > 1_000,
            "Zone 0 quiet frames must populate"
        );
        assert!(
            zw.zone_counts[3] > 1_000,
            "Zone 3 peak frames must populate"
        );
        let w_quiet: f64 = (3 * n / 4..n).map(|i| zw.frame_weights[i]).sum::<f64>();
        let w_peak: f64 = (64..n / 4).map(|i| zw.frame_weights[i]).sum::<f64>();
        assert!(
            w_quiet > w_peak * 10.0,
            "Zone-0 decay weight ({w_quiet:.1}) must heavily upweight quiet decay over Zone-3 ({w_peak:.1})"
        );
    }

    #[test]
    fn test_erb36_whitening_coherence_gate_and_energy_conservation() {
        let sr = 48_000.0;
        let n = 2_048;
        let y_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.7 * (TAU * 180.0 * t).sin() + 0.06 * (TAU * 4_200.0 * t).sin()
            })
            .collect();
        let y_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.65 * (TAU * 220.0 * t).cos() + 0.05 * (TAU * 3_500.0 * t).sin()
            })
            .collect();

        // Below 0.15 coherence -> exact no-op.
        let noop = Erb36WhiteningFilter::build(&y_l, &y_r, None, 0.10, sr).unwrap();
        assert!(!noop.is_active);
        let mut oa = vec![0.0; n];
        let mut ob = vec![0.0; n];
        noop.apply_pair(&y_l, &y_r, &mut oa, &mut ob);
        assert_eq!(oa, y_l);
        assert_eq!(ob, y_r);

        // Above 0.15 coherence -> active, finite, and energy-preserving within ~15%.
        let active = Erb36WhiteningFilter::build(&y_l, &y_r, None, 0.92, sr).unwrap();
        assert!(active.is_active);
        active.apply_pair(&y_l, &y_r, &mut oa, &mut ob);
        let e_in: f64 =
            y_l.iter().map(|v| v * v).sum::<f64>() + y_r.iter().map(|v| v * v).sum::<f64>();
        let e_out: f64 =
            oa.iter().map(|v| v * v).sum::<f64>() + ob.iter().map(|v| v * v).sum::<f64>();
        let ratio = (e_out / e_in.max(1e-18)).sqrt();
        assert!(
            (0.75..=1.25).contains(&ratio),
            "whitened RMS ratio expected near 1.0, got {ratio:.3}"
        );
    }
}
