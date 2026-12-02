//! Fast cached certification subset of `8-Domain UATT` (`eval_fast_cert`, `< 300` LOC).
//!
//! Precomputes target `MinPhaseErbletBank`, `DryGuide`, target stereo ERBlet outputs,
//! `glob_pt`, macro region signal energies `reg_sig_e`, and reusable model buffers so
//! multi-tier and monotone repair loops evaluate `tone_ltas_db`, `dyn_env_db`,
//! `phase_lock_db`, `macro_phase_lock_db`, and `36`-band ERB powers without re-running
//! target FFTs or 5-view/bispectrum/Zwicker passes.

use crate::error::TrainError;
use crate::perceptual::erblet::{
    ErbletStereoOutputs, ErbletWorkspace, MinPhaseErbletBank, N_ERB_BANDS,
};

use super::repeatability::{DryGuide, PLUS_ONE_DB_SAFETY_LINEAR, RepeatabilityBaseline};

/// Fast certification domain metrics matching the exact definitions in
/// `aggregate_domain_metrics` (`ref[qual.uatt.eight-domains]`).
#[derive(Clone, Debug, PartialEq)]
pub struct UattFastCertMetrics {
    /// Peak LTAS spectral tone deviation across excited ERB bands (`dB`).
    pub tone_ltas_db: f64,
    /// RMS broadband temporal envelope deviation (`dB`).
    pub dyn_env_db: f64,
    /// Weighted global phase-lock residual (`bESR` in `dB`).
    pub phase_lock_db: f64,
    /// Macro band `[20..250, 250..2500, 2500..20000] Hz` phase-lock residuals (`dB`).
    pub macro_phase_lock_db: [f64; 3],
    /// Model total power per ERB band (`0..36`).
    pub model_erb_power: [f64; N_ERB_BANDS],
    /// Target total power per ERB band (`0..36`).
    pub target_erb_power: [f64; N_ERB_BANDS],
}

/// Precomputed target state and reusable workspace for fast multi-tier certification.
#[derive(Clone, Debug)]
pub struct UattCertTargetCache {
    bank: MinPhaseErbletBank,
    guide: DryGuide,
    baseline: RepeatabilityBaseline,
    target_out: ErbletStereoOutputs,
    ws: ErbletWorkspace,
    model_out: ErbletStereoOutputs,
    glob_pt: [f64; N_ERB_BANDS],
    glob_peak: f64,
    reg_sig_e: [f64; 3],
    band_floors: [f64; N_ERB_BANDS],
    excited: [bool; N_ERB_BANDS],
    target_pt_frames: Vec<Vec<f64>>,
    target_et_db: Vec<Vec<f64>>,
    k_bounds: [usize; 4],
}

impl UattCertTargetCache {
    /// Builds a reusable fast certification cache bound to `(dry_guide, target_l, target_r)`.
    pub fn new(
        dry_guide: &[f64],
        target_l: &[f64],
        target_r: &[f64],
        sample_rate_hz: f64,
        external_noise_sq: f64,
    ) -> Result<Self, TrainError> {
        let len = target_l.len();
        if len == 0 || target_r.len() != len || dry_guide.len() != len {
            return Err(TrainError::InvalidDimensions {
                context: "UattCertTargetCache::new",
                expected: len.max(1),
                actual: target_r.len().min(dry_guide.len()),
            });
        }
        let bank = MinPhaseErbletBank::new(len, sample_rate_hz)?;
        let guide = DryGuide::new(dry_guide, sample_rate_hz);
        let energy_sum = target_l.iter().map(|&v| v * v).sum::<f64>()
            + target_r.iter().map(|&v| v * v).sum::<f64>();
        let active_rms = (energy_sum / ((2 * len) as f64)).sqrt().max(1.0e-9);
        let baseline =
            RepeatabilityBaseline::deterministic(active_rms, sample_rate_hz, external_noise_sq);
        let mut ws = ErbletWorkspace::new(&bank);
        let mut target_out = ErbletStereoOutputs::new(&bank);
        let model_out = ErbletStereoOutputs::new(&bank);
        bank.forward_stereo(target_l, target_r, &mut ws, &mut target_out)?;

        let nb = bank.bands.len().min(N_ERB_BANDS);
        let floor_p = baseline.active_perceptual_floor_sq;
        let mut glob_pt = [0.0_f64; N_ERB_BANDS];
        let mut band_floors = [0.0_f64; N_ERB_BANDS];
        let mut target_pt_frames = Vec::with_capacity(nb);
        let mut target_et_db = Vec::with_capacity(nb);

        for b_idx in 0..nb {
            let b = &bank.bands[b_idx];
            let mp = b.m_phys;
            let samp_per_fr = (bank.n_fft as f64) / (b.m_time as f64);
            let band_floor = floor_p * samp_per_fr;
            band_floors[b_idx] = band_floor;

            let (tlr, tli) = (&target_out.bands_l_re[b_idx], &target_out.bands_l_im[b_idx]);
            let (trr, tri) = (&target_out.bands_r_re[b_idx], &target_out.bands_r_im[b_idx]);
            let mut pt_vec = Vec::with_capacity(mp);
            let mut et_vec = Vec::with_capacity(mp);
            let mut g_acc = 0.0_f64;
            for m in 0..mp {
                let pt =
                    0.5 * (tlr[m] * tlr[m] + tli[m] * tli[m] + trr[m] * trr[m] + tri[m] * tri[m]);
                g_acc += pt;
                pt_vec.push(pt);
                et_vec.push(10.0 * (pt + band_floor).log10());
            }
            glob_pt[b_idx] = g_acc;
            target_pt_frames.push(pt_vec);
            target_et_db.push(et_vec);
        }
        let glob_peak = glob_pt[..nb]
            .iter()
            .copied()
            .fold(0.0_f64, f64::max)
            .max(1.0e-18);
        let mut excited = [false; N_ERB_BANDS];
        for b_idx in 0..nb {
            excited[b_idx] = glob_pt[b_idx] > 1.0e-4 * glob_peak;
        }

        let half = bank.n_fft / 2 + 1;
        let df = bank.sample_rate_hz / (bank.n_fft as f64);
        let mut reg_sig_e = [0.0_f64; 3];
        let (mut k0, mut k1, mut k2, mut k3) = (half, half, half, half);
        for k in 0..half {
            let f = (k as f64) * df;
            if f < 20.0 {
                continue;
            }
            if f > 20_000.0 {
                k3 = k3.min(k);
                break;
            }
            k0 = k0.min(k);
            let pt = 0.5
                * (target_out.spec_l_re[k].powi(2)
                    + target_out.spec_l_im[k].powi(2)
                    + target_out.spec_r_re[k].powi(2)
                    + target_out.spec_r_im[k].powi(2));
            let r = if f < 250.0 {
                0
            } else if f < 2_500.0 {
                k1 = k1.min(k);
                1
            } else {
                k2 = k2.min(k);
                2
            };
            reg_sig_e[r] += pt;
        }
        k1 = k1.clamp(k0, k3);
        k2 = k2.clamp(k1, k3);

        Ok(Self {
            bank,
            guide,
            baseline,
            target_out,
            ws,
            model_out,
            glob_pt,
            glob_peak,
            reg_sig_e,
            band_floors,
            excited,
            target_pt_frames,
            target_et_db,
            k_bounds: [k0, k1, k2, k3],
        })
    }

    /// Returns the cached signal length in samples.
    #[inline]
    #[must_use]
    pub const fn sig_len(&self) -> usize {
        self.bank.sig_len
    }

    /// Returns the cached deterministic repeatability baseline.
    #[inline]
    #[must_use]
    pub const fn baseline(&self) -> &RepeatabilityBaseline {
        &self.baseline
    }

    /// Returns the cached `DryGuide` reference.
    #[inline]
    #[must_use]
    pub const fn guide(&self) -> &DryGuide {
        &self.guide
    }

    /// Returns the precomputed target 36-band ERB power vector.
    #[inline]
    #[must_use]
    pub const fn target_erb_power(&self) -> &[f64; N_ERB_BANDS] {
        &self.glob_pt
    }

    /// Evaluates fast certification metrics using the cached deterministic baseline (zero clone/alloc).
    pub fn eval_fast_cert_cached(
        &mut self,
        mdl_l: &[f64],
        mdl_r: &[f64],
    ) -> Result<UattFastCertMetrics, TrainError> {
        self.eval_fast_cert_inner(mdl_l, mdl_r, true, None)
    }

    /// Evaluates fast certification metrics for `(mdl_l, mdl_r)` with zero target recomputation.
    pub fn eval_fast_cert(
        &mut self,
        mdl_l: &[f64],
        mdl_r: &[f64],
        rep_opt: Option<&RepeatabilityBaseline>,
    ) -> Result<UattFastCertMetrics, TrainError> {
        self.eval_fast_cert_inner(mdl_l, mdl_r, false, rep_opt)
    }

    fn eval_fast_cert_inner(
        &mut self,
        mdl_l: &[f64],
        mdl_r: &[f64],
        use_cached_baseline: bool,
        rep_opt: Option<&RepeatabilityBaseline>,
    ) -> Result<UattFastCertMetrics, TrainError> {
        let eff_rep: Option<&RepeatabilityBaseline> = if use_cached_baseline {
            Some(&self.baseline)
        } else {
            rep_opt
        };
        if mdl_l.len() != self.bank.sig_len || mdl_r.len() != self.bank.sig_len {
            return Err(TrainError::InvalidDimensions {
                context: "UattCertTargetCache::eval_fast_cert",
                expected: self.bank.sig_len,
                actual: mdl_l.len().min(mdl_r.len()),
            });
        }
        self.bank
            .forward_stereo(mdl_l, mdl_r, &mut self.ws, &mut self.model_out)?;

        let nb = self.bank.bands.len().min(N_ERB_BANDS);
        let chi_sq = PLUS_ONE_DB_SAFETY_LINEAR;
        let _ = self.glob_peak;
        let mut glob_pm = [0.0_f64; N_ERB_BANDS];
        let mut tone_ltas_db = 0.0_f64;
        let mut dyn_sum_sq = 0.0_f64;

        for b_idx in 0..nb {
            let mp = self.bank.bands[b_idx].m_phys;
            let band_floor = self.band_floors[b_idx];
            let (mlr, mli) = (
                &self.model_out.bands_l_re[b_idx],
                &self.model_out.bands_l_im[b_idx],
            );
            let (mrr, mri) = (
                &self.model_out.bands_r_re[b_idx],
                &self.model_out.bands_r_im[b_idx],
            );
            let t_pt = &self.target_pt_frames[b_idx];
            let t_et_db = &self.target_et_db[b_idx];

            let mut gm = 0.0_f64;
            let mut env_sq = 0.0_f64;
            let mut env_cnt = 0.0_f64;
            let is_excited = self.excited[b_idx];
            let two_floor = 2.0 * band_floor;

            for m in 0..mp {
                let pm =
                    0.5 * (mlr[m] * mlr[m] + mli[m] * mli[m] + mrr[m] * mrr[m] + mri[m] * mri[m]);
                gm += pm;
                if is_excited && (t_pt[m] > two_floor || pm > two_floor) {
                    let d = 10.0 * (pm + band_floor).log10() - t_et_db[m];
                    env_sq += d * d;
                    env_cnt += 1.0;
                }
            }
            glob_pm[b_idx] = gm;

            if is_excited {
                let bf_tot = band_floor * (mp as f64);
                let raw_t = (10.0 * ((gm + bf_tot) / (self.glob_pt[b_idx] + bf_tot)).log10()).abs();
                let tone_b = eff_rep.map_or(raw_t, |r| {
                    (raw_t - chi_sq * r.tone_band_rep[b_idx]).max(0.0)
                });
                tone_ltas_db = tone_ltas_db.max(tone_b);

                if env_cnt > 0.0 {
                    let raw_e = (env_sq / env_cnt).sqrt();
                    let dyn_b = eff_rep
                        .map_or(raw_e, |r| (raw_e - chi_sq * r.dyn_band_rep[b_idx]).max(0.0));
                    dyn_sum_sq += dyn_b * dyn_b;
                }
            }
        }
        let dyn_env_db = (dyn_sum_sq / (nb as f64)).sqrt();

        let mut reg_err_e = [0.0_f64; 3];
        for (r, err_slot) in reg_err_e.iter_mut().enumerate() {
            let (ks, ke) = (self.k_bounds[r], self.k_bounds[r + 1]);
            let mut acc = 0.0_f64;
            for k in ks..ke {
                let dl_re = self.model_out.spec_l_re[k] - self.target_out.spec_l_re[k];
                let dl_im = self.model_out.spec_l_im[k] - self.target_out.spec_l_im[k];
                let dr_re = self.model_out.spec_r_re[k] - self.target_out.spec_r_re[k];
                let dr_im = self.model_out.spec_r_im[k] - self.target_out.spec_r_im[k];
                acc += 0.5 * (dl_re * dl_re + dl_im * dl_im + dr_re * dr_re + dr_im * dr_im);
            }
            *err_slot = acc;
        }

        let rep = eff_rep.unwrap_or(&self.baseline);
        let aud_sig_tot = self.reg_sig_e[0] + self.reg_sig_e[1] + self.reg_sig_e[2];
        let unexcited_sig_ceil = 1.0e-5 * aud_sig_tot;
        let unexcited_err_guard = 1.0e-4 * aud_sig_tot;
        let (mut esr_sum, mut w_sum) = (0.0_f64, 0.0_f64);
        let mut macro_phase_lock_db = [-120.0_f64; 3];
        for r in 0..3 {
            let sig = self.reg_sig_e[r];
            let rep_e = chi_sq * rep.reg_rep_diff_e[r];
            let ex = (reg_err_e[r] - rep_e).max(0.0);
            if aud_sig_tot <= 1.0e-18 {
                if ex > 1.0e-18 {
                    macro_phase_lock_db[r] = 0.0;
                    esr_sum += 1.0;
                    w_sum += 1.0;
                }
                continue;
            }
            if sig <= unexcited_sig_ceil {
                if ex > unexcited_err_guard {
                    let ratio = ex / unexcited_err_guard;
                    macro_phase_lock_db[r] = 10.0 * ratio.max(1.0e-12).log10();
                    esr_sum += ratio;
                    w_sum += 1.0;
                }
                continue;
            }
            let coh_r = (1.0
                - (0.5 * rep.reg_rep_diff_e[r] / rep.reg_rep_sig_e[r].max(1.0e-18)).min(1.0))
            .clamp(0.0, 1.0);
            if coh_r > 0.15 {
                let ratio = ex / (sig + rep_e);
                macro_phase_lock_db[r] = 10.0 * ratio.max(1.0e-12).log10();
                esr_sum += coh_r * ratio;
                w_sum += coh_r;
            }
        }
        let phase_lock_db = if w_sum > 0.15 {
            10.0 * (esr_sum / w_sum).max(1.0e-12).log10()
        } else {
            -120.0
        };

        Ok(UattFastCertMetrics {
            tone_ltas_db,
            dyn_env_db,
            phase_lock_db,
            macro_phase_lock_db,
            model_erb_power: glob_pm,
            target_erb_power: self.glob_pt,
        })
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use dnam_vm::Tier;

    use super::*;
    use crate::perceptual::uatt::UattEvaluator;

    #[test]
    fn test_uatt_cert_cache_matches_full_evaluator_and_erb_power() {
        let sr = 48_000.0_f64;
        let n = 16_384_usize;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.35 * ((2.0 * PI * 110.0 * t).sin() + 0.5 * (2.0 * PI * 880.0 * t).sin())
            })
            .collect();
        let tgt_l: Vec<f64> = dry.iter().map(|&v| (1.4 * v).tanh() * 0.8).collect();
        let tgt_r: Vec<f64> = dry.iter().map(|&v| (1.2 * v).tanh() * 0.75).collect();
        let mdl_l: Vec<f64> = dry.iter().map(|&v| (1.1 * v).tanh() * 0.78).collect();
        let mdl_r: Vec<f64> = dry.iter().map(|&v| (0.9 * v).tanh() * 0.72).collect();

        let eval = UattEvaluator::new(&dry, &tgt_l, &tgt_r, sr, 0.0, true).unwrap();
        let full = eval.evaluate(Tier::Pro, &mdl_l, &mdl_r, false).unwrap();

        let mut ws = eval.new_workspace();
        let ws_full = eval
            .evaluate_with_workspace(Tier::Pro, &mdl_l, &mdl_r, false, &mut ws)
            .unwrap();
        assert_eq!(full, ws_full);

        let erb_p = eval
            .evaluate_model_erb_power(&mdl_l, &mdl_r, &mut ws)
            .unwrap();
        assert_eq!(erb_p, full.domains.model_erb_power);

        let mut cache = UattCertTargetCache::new(&dry, &tgt_l, &tgt_r, sr, 0.0).unwrap();
        let fast = cache.eval_fast_cert_cached(&mdl_l, &mdl_r).unwrap();

        assert!((fast.tone_ltas_db - full.domains.tone_ltas_db).abs() < 1.0e-12);
        assert!((fast.dyn_env_db - full.domains.dyn_env_db).abs() < 1.0e-12);
        assert!((fast.phase_lock_db - full.domains.phase_lock_db).abs() < 1.0e-12);
        for r in 0..3 {
            assert!(
                (fast.macro_phase_lock_db[r] - full.domains.macro_phase_lock_db[r]).abs() < 1.0e-12
            );
        }
        for b in 0..N_ERB_BANDS {
            assert!((fast.model_erb_power[b] - full.domains.model_erb_power[b]).abs() < 1.0e-12);
            assert!((fast.target_erb_power[b] - full.domains.target_erb_power[b]).abs() < 1.0e-12);
        }
    }
}
