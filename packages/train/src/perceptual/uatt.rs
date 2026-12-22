//! Unified Auditory Target Fidelity (`8-Domain UATT`) evaluator combining `MinPhaseErbletBank`,
//! `5-View` Multi-Register asymmetry, `R = 3` repeatability baselines, and `TierFidelityProfile`
//! (`ref[qual.uatt.eight-domains]`, `ref[qual.uatt.repeatability]`).

pub mod cert_cache;
pub mod domains;
pub mod repeatability;
pub mod summary;

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::perceptual::erblet::{
    ErbletStereoOutputs, ErbletWorkspace, MinPhaseErbletBank, N_ERB_BANDS,
};
use crate::perceptual::registers::{RegisterBank, RegisterWorkspace};
use domains::{aggregate_domain_metrics, eval_raw_pair_metrics};
use repeatability::DryGuide;
use summary::UattSummary;

pub use cert_cache::{UattCertTargetCache, UattFastCertMetrics};

pub use domains::{UattDomainMetrics, narrowband_group_count};
pub use repeatability::{
    ACTIVE_FLOOR_REL_SQ, DryGuide as UattDryGuide, PLUS_ONE_DB_SAFETY_LINEAR,
    RepeatabilityBaseline, RepeatabilityBaseline as UattRepeatabilityBaseline,
};
pub use summary::{
    PHASE_COHERENCE_COHERENT_MIN, TierArtifactsFidelity, TierDynamicsFidelity, TierFidelityProfile,
    TierModulationAmFidelity, TierPitchMotionFidelity, TierRepeatabilityFidelity,
    TierStereoFidelity, TierToneFidelity, TierWaveshapeFidelity, UattSummary as UattTierSummary,
    UattThresholds, check_uatt_adjacent_monotone, is_phase_coherent, is_phase_coherent_f32,
    is_uatt_pair_monotone, project_36erb_to_dnpr_q20_i8,
};

/// Reusable 8-Domain UATT perceptual evaluator bound to a target `(dry, target_l, target_r)`
/// and optional `R = 3` repeatability baseline.
#[derive(Clone, Debug)]
pub struct UattEvaluator {
    bank: MinPhaseErbletBank,
    reg_bank: RegisterBank,
    guide: DryGuide,
    baseline: RepeatabilityBaseline,
    target_l: Vec<f64>,
    target_r: Vec<f64>,
    target_out: ErbletStereoOutputs,
    is_stereo: bool,
}

/// Reusable zero-allocation scratch workspace for [`UattEvaluator`].
#[derive(Clone, Debug)]
pub struct UattEvalWorkspace {
    /// Scratch FFT/filterbank workspace for [`MinPhaseErbletBank`].
    pub erblet: ErbletWorkspace,
    /// Scratch register workspace for 5-view skewness passes.
    pub register: RegisterWorkspace,
    /// Reusable stereo ERBlet output buffer for model predictions.
    pub model_out: ErbletStereoOutputs,
}

impl UattEvaluator {
    /// Builds a deterministic [`UattEvaluator`] from `(dry_guide, target_l, target_r)`.
    pub fn new(
        dry_guide: &[f64],
        target_l: &[f64],
        target_r: &[f64],
        sample_rate_hz: f64,
        external_noise_sq: f64,
        is_stereo: bool,
    ) -> Result<Self, TrainError> {
        let len = target_l.len();
        if len == 0 || target_r.len() != len || dry_guide.len() != len {
            return Err(TrainError::InvalidDimensions {
                context: "UattEvaluator::new",
                expected: len.max(1),
                actual: target_r.len().min(dry_guide.len()),
            });
        }
        let bank = MinPhaseErbletBank::new(len, sample_rate_hz)?;
        let reg_bank = RegisterBank::new(len, bank.n_fft, sample_rate_hz)?;
        let guide = DryGuide::new(dry_guide, sample_rate_hz);
        let energy_sum = target_l.iter().map(|&v| v * v).sum::<f64>()
            + target_r.iter().map(|&v| v * v).sum::<f64>();
        let active_rms = (energy_sum / ((2 * len) as f64)).sqrt().max(1.0e-9);
        let baseline =
            RepeatabilityBaseline::deterministic(active_rms, sample_rate_hz, external_noise_sq);
        let mut ws = ErbletWorkspace::new(&bank);
        let mut target_out = ErbletStereoOutputs::new(&bank);
        bank.forward_stereo(target_l, target_r, &mut ws, &mut target_out)?;
        Ok(Self {
            bank,
            reg_bank,
            guide,
            baseline,
            target_l: target_l.to_vec(),
            target_r: target_r.to_vec(),
            target_out,
            is_stereo,
        })
    }

    /// Returns the number of aligned host audio frames bound to this evaluator.
    #[inline]
    #[must_use]
    pub fn num_frames(&self) -> usize {
        self.target_l.len()
    }

    /// Builds a [`UattEvaluator`] from `(dry_guide, target_l, target_r)` and an existing empirical
    /// `R = 3` [`RepeatabilityBaseline`].
    pub fn with_baseline(
        dry_guide: &[f64],
        target_l: &[f64],
        target_r: &[f64],
        sample_rate_hz: f64,
        mut baseline: RepeatabilityBaseline,
        is_stereo: bool,
    ) -> Result<Self, TrainError> {
        let len = target_l.len();
        if len == 0 || target_r.len() != len || dry_guide.len() != len {
            return Err(TrainError::InvalidDimensions {
                context: "UattEvaluator::with_baseline",
                expected: len.max(1),
                actual: target_r.len().min(dry_guide.len()),
            });
        }
        let bank = MinPhaseErbletBank::new(len, sample_rate_hz)?;
        let reg_bank = RegisterBank::new(len, bank.n_fft, sample_rate_hz)?;
        let guide = DryGuide::new(dry_guide, sample_rate_hz);
        let n_grp = domains::narrowband_group_count(sample_rate_hz);
        if baseline.nb_group_rep.len() != n_grp {
            baseline.nb_group_rep.resize(n_grp, 0.0);
        }
        let mut ws = ErbletWorkspace::new(&bank);
        let mut target_out = ErbletStereoOutputs::new(&bank);
        bank.forward_stereo(target_l, target_r, &mut ws, &mut target_out)?;
        Ok(Self {
            bank,
            reg_bank,
            guide,
            baseline,
            target_l: target_l.to_vec(),
            target_r: target_r.to_vec(),
            target_out,
            is_stereo,
        })
    }

    /// Builds a repeatability-calibrated [`UattEvaluator`] from `R = 3` nominal + optional quiet runs.
    pub fn with_r3_repeatability(
        dry_guide: &[f64],
        nominal_runs: &[(&[f64], &[f64]); 3],
        quiet_runs: Option<&[(&[f64], &[f64]); 3]>,
        sample_rate_hz: f64,
        external_noise_sq: f64,
        is_stereo: bool,
    ) -> Result<Self, TrainError> {
        let len = nominal_runs[0].0.len();
        if len == 0 || dry_guide.len() != len {
            return Err(TrainError::InvalidDimensions {
                context: "UattEvaluator::with_r3_repeatability",
                expected: len.max(1),
                actual: dry_guide.len(),
            });
        }
        let bank = MinPhaseErbletBank::new(len, sample_rate_hz)?;
        let reg_bank = RegisterBank::new(len, bank.n_fft, sample_rate_hz)?;
        let guide = DryGuide::new(dry_guide, sample_rate_hz);
        let baseline = RepeatabilityBaseline::from_r3_runs(
            &bank,
            &reg_bank,
            &guide,
            nominal_runs,
            quiet_runs,
            external_noise_sq,
        )?;
        let mut ws = ErbletWorkspace::new(&bank);
        let mut target_out = ErbletStereoOutputs::new(&bank);
        bank.forward_stereo(
            nominal_runs[0].0,
            nominal_runs[0].1,
            &mut ws,
            &mut target_out,
        )?;
        Ok(Self {
            bank,
            reg_bank,
            guide,
            baseline,
            target_l: nominal_runs[0].0.to_vec(),
            target_r: nominal_runs[0].1.to_vec(),
            target_out,
            is_stereo,
        })
    }

    /// Returns the calibrated repeatability baseline.
    #[inline]
    #[must_use]
    pub const fn baseline(&self) -> &RepeatabilityBaseline {
        &self.baseline
    }

    /// Allocates a reusable [`UattEvalWorkspace`] matched to this evaluator's FFT/band geometry.
    #[must_use]
    pub fn new_workspace(&self) -> UattEvalWorkspace {
        UattEvalWorkspace {
            erblet: ErbletWorkspace::new(&self.bank),
            register: RegisterWorkspace::new(&self.reg_bank),
            model_out: ErbletStereoOutputs::new(&self.bank),
        }
    }

    /// Evaluates all 8 perceptual domains for `(model_l, model_r)` at `tier` reusing `ws`.
    pub fn evaluate_with_workspace(
        &self,
        tier: Tier,
        model_l: &[f64],
        model_r: &[f64],
        is_holdout: bool,
        ws: &mut UattEvalWorkspace,
    ) -> Result<UattSummary, TrainError> {
        if model_l.len() != self.bank.sig_len || model_r.len() != self.bank.sig_len {
            return Err(TrainError::InvalidDimensions {
                context: "UattEvaluator::evaluate",
                expected: self.bank.sig_len,
                actual: model_l.len().min(model_r.len()),
            });
        }
        self.bank
            .forward_stereo(model_l, model_r, &mut ws.erblet, &mut ws.model_out)?;
        let raw = eval_raw_pair_metrics(
            &self.bank,
            (&self.reg_bank, &mut ws.register),
            &self.guide,
            (&self.target_out, &ws.model_out),
            (&self.target_l, &self.target_r),
            (model_l, model_r),
            (
                self.baseline.active_perceptual_floor_sq,
                Some(&self.baseline),
            ),
        )?;
        let domains = aggregate_domain_metrics(&self.bank, &raw, &self.baseline);
        Ok(UattSummary::from_domains(
            tier,
            domains,
            self.baseline.mean_gamma_phase,
            self.baseline.env_repeat_db,
            self.is_stereo,
            is_holdout,
        ))
    }

    /// Evaluates total `36`-band ERB power for `(model_l, model_r)` reusing `ws` (for `DNPR` telemetry).
    pub fn evaluate_model_erb_power(
        &self,
        model_l: &[f64],
        model_r: &[f64],
        ws: &mut UattEvalWorkspace,
    ) -> Result<[f64; N_ERB_BANDS], TrainError> {
        if model_l.len() != self.bank.sig_len || model_r.len() != self.bank.sig_len {
            return Err(TrainError::InvalidDimensions {
                context: "UattEvaluator::evaluate_model_erb_power",
                expected: self.bank.sig_len,
                actual: model_l.len().min(model_r.len()),
            });
        }
        self.bank
            .forward_stereo(model_l, model_r, &mut ws.erblet, &mut ws.model_out)?;
        let nb = self.bank.bands.len().min(N_ERB_BANDS);
        let mut glob_pm = [0.0_f64; N_ERB_BANDS];
        for (b_idx, dst) in glob_pm.iter_mut().enumerate().take(nb) {
            let mp = self.bank.bands[b_idx].m_phys;
            let (mlr, mli) = (
                &ws.model_out.bands_l_re[b_idx],
                &ws.model_out.bands_l_im[b_idx],
            );
            let (mrr, mri) = (
                &ws.model_out.bands_r_re[b_idx],
                &ws.model_out.bands_r_im[b_idx],
            );
            let mut acc = 0.0_f64;
            for m in 0..mp {
                acc +=
                    0.5 * (mlr[m] * mlr[m] + mli[m] * mli[m] + mrr[m] * mrr[m] + mri[m] * mri[m]);
            }
            *dst = acc;
        }
        Ok(glob_pm)
    }

    /// Evaluates all 8 perceptual domains for `(model_l, model_r)` at `tier`.
    pub fn evaluate(
        &self,
        tier: Tier,
        model_l: &[f64],
        model_r: &[f64],
        is_holdout: bool,
    ) -> Result<UattSummary, TrainError> {
        let mut ws = self.new_workspace();
        self.evaluate_with_workspace(tier, model_l, model_r, is_holdout, &mut ws)
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use super::*;

    fn build_test_stimulus(n: usize, sr: f64) -> Vec<f64> {
        let freqs = [82.41, 164.81, 329.63, 659.25, 1318.5, 2637.0];
        let dur = (n as f64) / sr;
        (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let frac = t / dur.max(1.0e-6);
                let env = if frac < 0.45 {
                    0.9
                } else if frac < 0.78 {
                    0.25
                } else {
                    0.06
                };
                let s: f64 = freqs
                    .iter()
                    .enumerate()
                    .map(|(k, &f)| (1.0 / ((k + 1) as f64)) * (2.0 * PI * f * t).sin())
                    .sum();
                env * s * 0.35
            })
            .collect()
    }

    // verify[qual.uatt.eight-domains]
    #[test]
    fn test_uatt_eight_domains_polarity_itd_subsonic_alias_and_incoherent_rotary() {
        let sr = 48_000.0_f64;
        let n = 32_768_usize;
        let dry = build_test_stimulus(n, sr);
        let amp: Vec<f64> = dry.iter().map(|&v| (1.6 * v).tanh() * 0.75).collect();

        // 1. Deterministic clean amp: identical passes, 180-deg flip triggers +6.0 dB PhaseLock,
        //    10 Hz subsonic triggers Domain 8 Subsonic, L<->R ITD swap triggers Domain 6 IPD.
        let mut lag_r = vec![0.0_f64; n];
        lag_r[24..].copy_from_slice(&amp[..n - 24]);
        let eval_det = UattEvaluator::new(&dry, &amp, &lag_r, sr, 0.0, true).unwrap();
        let s_id = eval_det.evaluate(Tier::Ultra, &amp, &lag_r, false).unwrap();
        assert!(s_id.meets_reference_profile);
        assert!(s_id.domains.phase_lock_db <= -110.0);

        let inv_l: Vec<f64> = amp.iter().map(|&v| -v).collect();
        let inv_r: Vec<f64> = lag_r.iter().map(|&v| -v).collect();
        let s_flip = eval_det
            .evaluate(Tier::Ultra, &inv_l, &inv_r, false)
            .unwrap();
        assert!(
            s_flip.domains.phase_lock_db > 5.0,
            "polarity flip PhaseLock={}",
            s_flip.domains.phase_lock_db
        );

        let s_swap = eval_det.evaluate(Tier::Ultra, &lag_r, &amp, false).unwrap();
        assert!(
            s_swap.domains.stereo_ipd_err > 0.3,
            "L<->R ITD swap IPD={}",
            s_swap.domains.stereo_ipd_err
        );

        let amp_sub: Vec<f64> = amp
            .iter()
            .enumerate()
            .map(|(i, &v)| v + 0.08 * (2.0 * PI * 10.0 * (i as f64) / sr).sin())
            .collect();
        let eval_mono = UattEvaluator::new(&dry, &amp, &amp, sr, 0.0, false).unwrap();
        let s_sub = eval_mono
            .evaluate(Tier::Ultra, &amp_sub, &amp_sub, false)
            .unwrap();
        assert!(
            s_sub.domains.subsonic_db > 8.0,
            "10 Hz subsonic={}",
            s_sub.domains.subsonic_db
        );

        // 2. -45 dB spurious tone @ 7.31 kHz caught by Domain 8 Zwicker aliasing with exact peak Hz.
        let alias_amp: Vec<f64> = amp
            .iter()
            .enumerate()
            .map(|(i, &v)| v + 0.01 * (2.0 * PI * 7_310.0 * (i as f64) / sr).sin())
            .collect();
        let s_alias = eval_mono
            .evaluate(Tier::Ultra, &alias_amp, &alias_amp, false)
            .unwrap();
        assert!(
            s_alias.domains.alias_zwicker_db > 5.0
                && (s_alias.domains.alias_peak_hz - 7_310.0).abs() < 100.0,
            "alias={} dB @ {} Hz",
            s_alias.domains.alias_zwicker_db,
            s_alias.domains.alias_peak_hz
        );

        // 3. Free-running rotary R=3 repeatability: random phase relaxes PhaseLock to -120 dB
        //    while catching mono collapse (`L == R`) via Domain 6 stereo metrics.
        let rotary = |ph0: f64, mono: bool| -> (Vec<f64>, Vec<f64>) {
            let mut l = Vec::with_capacity(n);
            let mut r = Vec::with_capacity(n);
            for (i, &v) in dry.iter().enumerate() {
                let ph = 2.0 * PI * 6.0 * (i as f64) / sr + ph0;
                let gl = 0.62 + 0.38 * ph.cos();
                let gr = if mono { gl } else { 0.62 + 0.38 * ph.sin() };
                l.push(gl * v);
                r.push(gr * v);
            }
            (l, r)
        };
        let (r1l, r1r) = rotary(0.2, false);
        let (r2l, r2r) = rotary(2.3, false);
        let (r3l, r3r) = rotary(4.4, false);
        let (r4l, r4r) = rotary(5.7, false);
        let (rml, rmr) = rotary(1.1, true);
        let eval_rot = UattEvaluator::with_r3_repeatability(
            &dry,
            &[(&r1l, &r1r), (&r2l, &r2r), (&r3l, &r3r)],
            None,
            sr,
            0.0,
            true,
        )
        .unwrap();
        let s_rot_ok = eval_rot.evaluate(Tier::Ultra, &r4l, &r4r, false).unwrap();
        assert_eq!(s_rot_ok.domains.phase_lock_db, -120.0);
        let s_rot_mono = eval_rot.evaluate(Tier::Ultra, &rml, &rmr, false).unwrap();
        assert!(
            s_rot_mono.domains.stereo_ild_mod_db > 1.0 || s_rot_mono.domains.stereo_ipd_err > 0.1,
            "mono collapse missed: ild_mod={} ipd={}",
            s_rot_mono.domains.stereo_ild_mod_db,
            s_rot_mono.domains.stereo_ipd_err
        );

        // 4. Steep narrowband burst (`600 Hz` only): unexcited macro stopbands with
        //    sub--40 dB residual must not corrupt `phase_lock_db`, while `> -40 dB` leakage flags.
        let bp_tgt: Vec<f64> = (0..n)
            .map(|i| {
                let win = 0.5 * (1.0 - (2.0 * PI * (i as f64) / ((n - 1) as f64)).cos());
                0.5 * win * (2.0 * PI * 600.0 * (i as f64) / sr).sin()
            })
            .collect();
        let bp_good: Vec<f64> = bp_tgt
            .iter()
            .enumerate()
            .map(|(i, &v)| 0.99 * v + 1.0e-3 * (2.0 * PI * 120.0 * (i as f64) / sr).sin())
            .collect();
        let bp_leak: Vec<f64> = bp_tgt
            .iter()
            .enumerate()
            .map(|(i, &v)| v + 0.08 * (2.0 * PI * 120.0 * (i as f64) / sr).sin())
            .collect();
        let eval_bp = UattEvaluator::new(&bp_tgt, &bp_tgt, &bp_tgt, sr, 0.0, false).unwrap();
        let s_bp_good = eval_bp
            .evaluate(Tier::Ultra, &bp_good, &bp_good, false)
            .unwrap();
        assert!(
            s_bp_good.domains.phase_lock_db < -35.0
                && s_bp_good.domains.macro_phase_lock_db[0] <= -119.0,
            "bp_good phase_lock={} macro={:?}",
            s_bp_good.domains.phase_lock_db,
            s_bp_good.domains.macro_phase_lock_db
        );
        let s_bp_leak = eval_bp
            .evaluate(Tier::Ultra, &bp_leak, &bp_leak, false)
            .unwrap();
        assert!(
            s_bp_leak.domains.phase_lock_db > 10.0
                && s_bp_leak.domains.macro_phase_lock_db[0] > 10.0,
            "bp_leak missed: phase_lock={} macro={:?}",
            s_bp_leak.domains.phase_lock_db,
            s_bp_leak.domains.macro_phase_lock_db
        );
    }

    #[test]
    fn test_fm_vib_continuous_across_band_edge_branch_cut() {
        let sr = 48_000.0_f64;
        let n = 48_000_usize;
        // 334 Hz sits right on ERB band 8's lower k_start*df (~335 Hz) branch cut; under a
        // -55 dB perturbation without genuine FM vibrato, Domain 5a FM_Vib must remain tiny.
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let env = 0.20 + 0.80 * (0.5 - 0.5 * (2.0 * PI * 0.7 * t).cos());
                env * (0.28 * (2.0 * PI * 334.0 * t).sin() + 0.14 * (2.0 * PI * 451.0 * t).sin())
            })
            .collect();
        let tgt: Vec<f64> = dry.iter().map(|&x| x - 0.04 * x * x * x).collect();
        let mdl: Vec<f64> = tgt
            .iter()
            .enumerate()
            .map(|(i, &y)| {
                let t = (i as f64) / sr;
                0.999 * y + 2.5e-4 * (2.0 * PI * 330.0 * t).cos()
            })
            .collect();
        let ev = UattEvaluator::new(&dry, &tgt, &tgt, sr, 0.0, false).unwrap();
        let sum = ev.evaluate(Tier::Ultra, &mdl, &mdl, false).unwrap();
        assert!(
            sum.domains.fm_vib_cents < 1.5,
            "FM_Vib branch-cut spike across k_start*df: fm_vib={:.3} cents",
            sum.domains.fm_vib_cents
        );
    }

    #[test]
    fn test_fm_vib_log_chirp_int16_44k1_relative_phase_no_branch_cut_spike() {
        let sr = 44_100.0_f64;
        let n = 16_384_usize;
        let half_dur = 0.5 * (n as f64) / sr;
        let f0 = 20.0_f64;
        let f1 = 0.455 * sr;
        let ln_ratio = (f1 / f0).ln();
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let u = 2.0 * (i as f64) / (n as f64);
                let s = if u <= 1.0 { u } else { 2.0 - u };
                let phase = 2.0 * PI * f0 * half_dur * ((s * ln_ratio).exp() - 1.0) / ln_ratio;
                f64::from((0.55 * phase.sin()) as f32)
            })
            .collect();
        let clean: Vec<f64> = dry.iter().map(|&x| (2.5 * x).tanh() * 0.7).collect();
        let tgt_int16: Vec<f64> = clean
            .iter()
            .map(|&y| (y * 32_767.0).round().clamp(-32_768.0, 32_767.0) / 32_768.0)
            .collect();
        let ev = UattEvaluator::new(&dry, &tgt_int16, &tgt_int16, sr, 0.0, false).unwrap();
        let sum = ev.evaluate(Tier::Pro, &clean, &clean, false).unwrap();
        assert!(
            sum.domains.fm_vib_cents < 1.0,
            "Int16 44.1 kHz log_chirp FM_Vib spike: fm_vib={:.3} cents",
            sum.domains.fm_vib_cents
        );
    }
}
