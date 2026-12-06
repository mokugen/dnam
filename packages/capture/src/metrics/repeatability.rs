#![forbid(unsafe_code)]
//! Label-Free `R = 3` Nominal (`-18..-6 dBFS`) + Quiet (`-24..-36 dBFS`) Empirical Target
//! Repeatability Profiling (`TargetRepeatabilityProfile`, `R3RepeatabilityBundle`) via
//! `dnam_train::perceptual::UattEvaluator::with_r3_repeatability` (`ref[qual.uatt.repeatability]`).

use std::f64::consts::TAU;

use dnam_train::error::TrainError;
use dnam_train::perceptual::uatt::narrowband_group_count;
use dnam_train::perceptual::{
    ACTIVE_FLOOR_REL_SQ, N_ERB_BANDS, N_REGISTERS, PLUS_ONE_DB_SAFETY_LINEAR, UattEvaluator,
    UattRepeatabilityBaseline, is_phase_coherent,
};

/// Relative late-tail energy threshold (`-30 dB` after `200 ms`) identifying sustained diffuse tails.
const LATE_TAIL_TRIGGER_RATIO: f64 = 1.0e-3;
/// Relative scale (`-18.06 dB`) turning nominal `~-13.4 dBFS` bursts into `~-31.5 dBFS` quiet bursts.
const QUIET_BURST_SCALE: f64 = 0.125;

/// Complete `R = 3` nominal + `R = 3` quiet repeatability probe bundle (`2` burn-in + `3` nominal
/// `-18..-6 dBFS` + `3` quiet `-24..-36 dBFS` bursts).
#[derive(Clone, Debug, PartialEq)]
pub struct R3RepeatabilityBundle {
    /// Continuous stereo probe stream `[L, R]` (`2` burn-in + `3` nominal + `3` quiet bursts).
    pub stream: Vec<[f32; 2]>,
    /// Sample `[start, end)` ranges of the `3` nominal evaluation bursts (`-18..-6 dBFS`).
    pub nominal_windows: [[usize; 2]; 3],
    /// Sample `[start, end)` ranges of the `3` quiet evaluation bursts (`-24..-36 dBFS`).
    pub quiet_windows: [[usize; 2]; 3],
    /// Sample `[start, end)` range inside the late post-nominal gap (`0.20..2.00 s`) for diffuse tail check.
    pub late_tail_window: [usize; 2],
    /// Dry single-burst waveform (`f64`, nominal level) matching `nominal_windows[i]` length.
    pub nominal_burst_dry: Vec<f64>,
    /// Length of each burst in samples.
    pub burst_len: usize,
}

/// Compact `Copy` repeatability & incoherence summary measured strictly from `R = 3` target probes
/// via [`UattEvaluator::with_r3_repeatability`] (`ref[qual.uatt.repeatability]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TargetRepeatabilityProfile {
    /// Mean coherence `gamma_phase^2` in `[0.0, 1.0]` (`1.0` for deterministic hardware).
    pub phase_coherence: f64,
    /// Empirical ERBlet envelope self-distance RMS in dB (`0.0` for deterministic hardware).
    pub env_repeat_db: f64,
    /// Quiet-tier noise RMS measured from `R = 3` `-24..-36 dBFS` bursts (`0.0` for noiseless).
    pub quiet_noise_rms: f64,
    /// Explicit external broadband noise RMS (`0.0` for noiseless captures).
    pub noise_rms: f64,
    /// Max ERB band LTAS repeatability distance in dB.
    pub tone_ltas_rep_db: f64,
    /// Max ERB × Zone repeatability distance in dB.
    pub tone_zmax_rep_db: f64,
    /// Narrowband harmonic repeatability distance in dB.
    pub harm_fine_rep_db: f64,
    /// `5-View` amplitude skewness repeatability distance.
    pub skew_amp_rep: f64,
    /// `5-View` slope skewness repeatability distance.
    pub skew_slope_rep: f64,
    /// ERB dynamics envelope repeatability RMS in dB.
    pub dyn_env_rep_db: f64,
    /// Zone-3 peak crest repeatability distance in dB.
    pub crest_rep_db: f64,
    /// Slow AM (`0.75..16 Hz`) repeatability distance in dB.
    pub am_slow_rep_db: f64,
    /// Rough AM (`16..150 Hz`) repeatability distance in dB.
    pub am_rough_rep_db: f64,
    /// FM vibrato repeatability distance in cents.
    pub fm_vib_rep_cents: f64,
    /// Static FM detune repeatability distance in cents.
    pub fm_detune_rep_cents: f64,
    /// Antisymmetric `Spin ±` sweep repeatability distance.
    pub spin_2d_rep_db: f64,
    /// Global `25 ms` `IC` repeatability distance.
    pub ic_rep: f64,
    /// Zone-0 `Tail_IC` repeatability distance.
    pub tail_ic_rep: f64,
    /// Signed complex `IPD/ITD` repeatability distance.
    pub ipd_rep: f64,
    /// Static `ILD` repeatability distance in dB.
    pub ild_stat_rep_db: f64,
    /// Dynamic `ILD_mod` repeatability distance in dB.
    pub ild_mod_rep_db: f64,
    /// Sustained late diffuse tail detected in `late_tail_window`.
    pub has_diffuse_tail: bool,
    /// Per-macro-region `[20..250, 250..2500, 2500..20000] Hz` phase coherence flag (`coh_r > 0.15`).
    pub reg_coherent: [bool; 3],
    /// Per-macro-region max pairwise target difference energy `|Ya - Yb|^2`.
    pub reg_rep_diff_e: [f64; 3],
    /// Per-macro-region max pairwise target signal energy.
    pub reg_rep_sig_e: [f64; 3],
    /// Active nominal RMS across stereo target channels.
    pub active_rms: f64,
    /// Diagonal bispectrum repeatability distance.
    pub am_bisp_rep: f64,
}

impl Default for TargetRepeatabilityProfile {
    fn default() -> Self {
        Self::deterministic()
    }
}

impl TargetRepeatabilityProfile {
    /// Zero-incoherence profile for noiseless deterministic targets.
    #[must_use]
    pub const fn deterministic() -> Self {
        Self {
            phase_coherence: 1.0,
            env_repeat_db: 0.0,
            quiet_noise_rms: 0.0,
            noise_rms: 0.0,
            tone_ltas_rep_db: 0.0,
            tone_zmax_rep_db: 0.0,
            harm_fine_rep_db: 0.0,
            skew_amp_rep: 0.0,
            skew_slope_rep: 0.0,
            dyn_env_rep_db: 0.0,
            crest_rep_db: 0.0,
            am_slow_rep_db: 0.0,
            am_rough_rep_db: 0.0,
            fm_vib_rep_cents: 0.0,
            fm_detune_rep_cents: 0.0,
            spin_2d_rep_db: 0.0,
            ic_rep: 0.0,
            tail_ic_rep: 0.0,
            ipd_rep: 0.0,
            ild_stat_rep_db: 0.0,
            ild_mod_rep_db: 0.0,
            has_diffuse_tail: false,
            reg_coherent: [true; 3],
            reg_rep_diff_e: [0.0; 3],
            reg_rep_sig_e: [0.0; 3],
            active_rms: 1.0,
            am_bisp_rep: 0.0,
        }
    }

    /// Attaches explicit external broadband `noise_rms` to this profile.
    #[must_use]
    pub fn with_noise_rms(mut self, noise_rms: f64) -> Self {
        self.noise_rms = if noise_rms.is_finite() && noise_rms > 0.0 {
            noise_rms
        } else {
            0.0
        };
        self
    }

    /// Returns `true` when the target exhibited cycle-to-cycle modulation/chaos or diffuse tails.
    #[inline]
    #[must_use]
    pub fn is_incoherent(&self) -> bool {
        !is_phase_coherent(self.phase_coherence)
            || self.has_diffuse_tail
            || !self.reg_coherent.iter().all(|&c| c)
            || self.env_repeat_db > 0.05
    }

    /// Returns the larger squared noise variance from `noise_rms` or `R = 3` quiet bursts.
    #[inline]
    #[must_use]
    pub fn effective_noise_sq(&self) -> f64 {
        let n_sq = if self.noise_rms.is_finite() && self.noise_rms > 0.0 {
            self.noise_rms * self.noise_rms
        } else {
            0.0
        };
        let q_sq = if self.quiet_noise_rms.is_finite() && self.quiet_noise_rms > 0.0 {
            self.quiet_noise_rms * self.quiet_noise_rms
        } else {
            0.0
        };
        n_sq.max(q_sq)
    }

    /// Extracts a [`TargetRepeatabilityProfile`] from a calibrated [`UattRepeatabilityBaseline`].
    #[must_use]
    pub fn from_uatt_baseline(
        b: &UattRepeatabilityBaseline,
        has_diffuse_tail: bool,
        noise_rms: f64,
    ) -> Self {
        let tone_ltas_rep_db = b.tone_band_rep.iter().copied().fold(0.0_f64, f64::max);
        let mut tone_zmax_rep_db = 0.0_f64;
        for row in &b.tone_zone_rep {
            for &v in row {
                tone_zmax_rep_db = tone_zmax_rep_db.max(v);
            }
        }
        let dyn_sum_sq: f64 = b.dyn_band_rep.iter().map(|&v| v * v).sum();
        let dyn_env_rep_db = (dyn_sum_sq / (N_ERB_BANDS as f64)).sqrt();
        let skew_amp_rep = b.skew_amp_rep.iter().copied().fold(0.0_f64, f64::max);
        let skew_slope_rep = b.skew_slope_rep.iter().copied().fold(0.0_f64, f64::max);
        let mut reg_coherent = [true; 3];
        for (r, flag) in reg_coherent.iter_mut().enumerate() {
            let coh_r = (1.0
                - (0.5 * b.reg_rep_diff_e[r] / b.reg_rep_sig_e[r].max(1.0e-18)).min(1.0))
            .clamp(0.0, 1.0);
            *flag = is_phase_coherent(coh_r);
        }
        Self {
            phase_coherence: if b.mean_gamma_phase.is_finite() {
                b.mean_gamma_phase.clamp(0.0, 1.0)
            } else {
                0.0
            },
            env_repeat_db: b.env_repeat_db.max(0.0),
            quiet_noise_rms: b.quiet_noise_floor_sq.max(0.0).sqrt(),
            noise_rms: if noise_rms.is_finite() && noise_rms > 0.0 {
                noise_rms
            } else {
                0.0
            },
            tone_ltas_rep_db,
            tone_zmax_rep_db,
            harm_fine_rep_db: b.harm_fine_rep,
            skew_amp_rep,
            skew_slope_rep,
            dyn_env_rep_db,
            crest_rep_db: b.crest_rep,
            am_slow_rep_db: b.am_slow_rep,
            am_rough_rep_db: b.am_rough_rep,
            fm_vib_rep_cents: b.fm_vib_rep,
            fm_detune_rep_cents: b.fm_detune_rep,
            spin_2d_rep_db: b.spin_2d_rep,
            ic_rep: b.ic_rep,
            tail_ic_rep: b.tail_ic_rep,
            ipd_rep: b.ipd_rep,
            ild_stat_rep_db: b.ild_stat_rep,
            ild_mod_rep_db: b.ild_mod_rep,
            has_diffuse_tail,
            reg_coherent,
            reg_rep_diff_e: b.reg_rep_diff_e,
            reg_rep_sig_e: b.reg_rep_sig_e,
            active_rms: b.active_rms,
            am_bisp_rep: b.am_bisp_rep,
        }
    }

    /// Reconstructs a full [`UattRepeatabilityBaseline`] from this compact `Copy` profile for
    /// Pass-2 repeatability-calibrated UATT training (`ADR-0029`, `ref[qual.uatt.repeatability]`).
    #[must_use]
    pub fn to_uatt_baseline(&self, sample_rate_hz: f64) -> UattRepeatabilityBaseline {
        let rms = if self.active_rms.is_finite() && self.active_rms > 0.0 {
            self.active_rms.max(1.0e-9)
        } else {
            1.0
        };
        let q_rms = if self.quiet_noise_rms.is_finite() && self.quiet_noise_rms > 0.0 {
            self.quiet_noise_rms
        } else {
            0.0
        };
        let quiet_noise_floor_sq = q_rms * q_rms;
        let ext_noise_sq = if self.noise_rms.is_finite() && self.noise_rms > 0.0 {
            self.noise_rms * self.noise_rms
        } else {
            0.0
        };
        let active_perceptual_floor_sq = (ACTIVE_FLOOR_REL_SQ * rms * rms)
            .max(quiet_noise_floor_sq)
            .max(ext_noise_sq * PLUS_ONE_DB_SAFETY_LINEAR);
        let mut reg_rep_diff_e = [0.0_f64; 3];
        let mut reg_rep_sig_e = [0.0_f64; 3];
        for r in 0..3 {
            let sig = if self.reg_rep_sig_e[r].is_finite() && self.reg_rep_sig_e[r] > 0.0 {
                self.reg_rep_sig_e[r]
            } else {
                0.0
            };
            let diff = if self.reg_rep_diff_e[r].is_finite() && self.reg_rep_diff_e[r] >= 0.0 {
                self.reg_rep_diff_e[r]
            } else {
                0.0
            };
            if sig > 0.0 {
                reg_rep_diff_e[r] = diff;
                reg_rep_sig_e[r] = sig;
            } else if !self.reg_coherent[r] {
                reg_rep_diff_e[r] = 2.0;
                reg_rep_sig_e[r] = 1.0;
            }
        }
        let n_grp = narrowband_group_count(sample_rate_hz);
        let san = |v: f64| if v.is_finite() && v > 0.0 { v } else { 0.0 };
        UattRepeatabilityBaseline {
            active_rms: rms,
            quiet_noise_floor_sq,
            active_perceptual_floor_sq,
            reg_rep_diff_e,
            reg_rep_sig_e,
            mean_gamma_phase: if self.phase_coherence.is_finite() {
                self.phase_coherence.clamp(0.0, 1.0)
            } else {
                0.0
            },
            env_repeat_db: san(self.env_repeat_db),
            tone_band_rep: [san(self.tone_ltas_rep_db); N_ERB_BANDS],
            tone_zone_rep: [[san(self.tone_zmax_rep_db); 4]; N_ERB_BANDS],
            dyn_band_rep: [san(self.dyn_env_rep_db); N_ERB_BANDS],
            crest_rep: san(self.crest_rep_db),
            skew_amp_rep: [san(self.skew_amp_rep); N_REGISTERS],
            skew_slope_rep: [san(self.skew_slope_rep); N_REGISTERS],
            am_slow_rep: san(self.am_slow_rep_db),
            am_rough_rep: san(self.am_rough_rep_db),
            am_bisp_rep: san(self.am_bisp_rep),
            fm_vib_rep: san(self.fm_vib_rep_cents),
            fm_detune_rep: san(self.fm_detune_rep_cents),
            spin_2d_rep: san(self.spin_2d_rep_db),
            ic_rep: san(self.ic_rep),
            tail_ic_rep: san(self.tail_ic_rep),
            ipd_rep: san(self.ipd_rep),
            ild_stat_rep: san(self.ild_stat_rep_db),
            ild_mod_rep: san(self.ild_mod_rep_db),
            nb_group_rep: vec![san(self.harm_fine_rep_db); n_grp],
            harm_fine_rep: san(self.harm_fine_rep_db),
        }
    }

    /// Combines left/right repeatability profiles into one conservative [`UattRepeatabilityBaseline`].
    #[must_use]
    pub fn combine_profiles_to_uatt_baseline(
        profiles: [Self; 2],
        mono_out: bool,
        sample_rate_hz: f64,
    ) -> UattRepeatabilityBaseline {
        if mono_out {
            return profiles[0].to_uatt_baseline(sample_rate_hz);
        }
        let [p0, p1] = profiles;
        let mut reg_coherent = [true; 3];
        let mut reg_rep_diff_e = [0.0_f64; 3];
        let mut reg_rep_sig_e = [0.0_f64; 3];
        for r in 0..3 {
            reg_coherent[r] = p0.reg_coherent[r] && p1.reg_coherent[r];
            let c0 = 1.0 - (0.5 * p0.reg_rep_diff_e[r] / p0.reg_rep_sig_e[r].max(1.0e-18)).min(1.0);
            let c1 = 1.0 - (0.5 * p1.reg_rep_diff_e[r] / p1.reg_rep_sig_e[r].max(1.0e-18)).min(1.0);
            if c0 <= c1 && p0.reg_rep_sig_e[r] > 0.0 {
                reg_rep_diff_e[r] = p0.reg_rep_diff_e[r];
                reg_rep_sig_e[r] = p0.reg_rep_sig_e[r];
            } else {
                reg_rep_diff_e[r] = p1.reg_rep_diff_e[r];
                reg_rep_sig_e[r] = p1.reg_rep_sig_e[r];
            }
        }
        let merged = Self {
            phase_coherence: p0.phase_coherence.min(p1.phase_coherence),
            env_repeat_db: p0.env_repeat_db.max(p1.env_repeat_db),
            quiet_noise_rms: p0.quiet_noise_rms.max(p1.quiet_noise_rms),
            noise_rms: p0.noise_rms.max(p1.noise_rms),
            tone_ltas_rep_db: p0.tone_ltas_rep_db.max(p1.tone_ltas_rep_db),
            tone_zmax_rep_db: p0.tone_zmax_rep_db.max(p1.tone_zmax_rep_db),
            harm_fine_rep_db: p0.harm_fine_rep_db.max(p1.harm_fine_rep_db),
            skew_amp_rep: p0.skew_amp_rep.max(p1.skew_amp_rep),
            skew_slope_rep: p0.skew_slope_rep.max(p1.skew_slope_rep),
            dyn_env_rep_db: p0.dyn_env_rep_db.max(p1.dyn_env_rep_db),
            crest_rep_db: p0.crest_rep_db.max(p1.crest_rep_db),
            am_slow_rep_db: p0.am_slow_rep_db.max(p1.am_slow_rep_db),
            am_rough_rep_db: p0.am_rough_rep_db.max(p1.am_rough_rep_db),
            fm_vib_rep_cents: p0.fm_vib_rep_cents.max(p1.fm_vib_rep_cents),
            fm_detune_rep_cents: p0.fm_detune_rep_cents.max(p1.fm_detune_rep_cents),
            spin_2d_rep_db: p0.spin_2d_rep_db.max(p1.spin_2d_rep_db),
            ic_rep: p0.ic_rep.max(p1.ic_rep),
            tail_ic_rep: p0.tail_ic_rep.max(p1.tail_ic_rep),
            ipd_rep: p0.ipd_rep.max(p1.ipd_rep),
            ild_stat_rep_db: p0.ild_stat_rep_db.max(p1.ild_stat_rep_db),
            ild_mod_rep_db: p0.ild_mod_rep_db.max(p1.ild_mod_rep_db),
            has_diffuse_tail: p0.has_diffuse_tail || p1.has_diffuse_tail,
            reg_coherent,
            reg_rep_diff_e,
            reg_rep_sig_e,
            active_rms: p0.active_rms.max(p1.active_rms),
            am_bisp_rep: p0.am_bisp_rep.max(p1.am_bisp_rep),
        };
        merged.to_uatt_baseline(sample_rate_hz)
    }

    /// Measures repeatability empirically from `resp_l` (and optional `resp_r`) produced by
    /// rendering [`build_r3_repeatability_probe_stream`] through the target device.
    #[must_use]
    pub fn from_r3_probe_response(
        bundle: &R3RepeatabilityBundle,
        resp_l: &[f64],
        resp_r: Option<&[f64]>,
        sample_rate_hz: f64,
        is_stereo: bool,
    ) -> Self {
        let len = bundle.stream.len();
        let resp_r_eff = resp_r.unwrap_or(resp_l);
        if !(8_000.0..=1_536_000.0).contains(&sample_rate_hz)
            || resp_l.len() < len
            || resp_r_eff.len() < len
            || !resp_l[..len].iter().all(|v| v.is_finite())
            || !resp_r_eff[..len].iter().all(|v| v.is_finite())
        {
            return Self::deterministic();
        }
        let Ok(eval) =
            build_r3_uatt_evaluator(bundle, resp_l, resp_r, sample_rate_hz, 0.0, is_stereo)
        else {
            return Self::deterministic();
        };

        // Check sustained late diffuse tail in `bundle.late_tail_window`.
        let [ts, te] = bundle.late_tail_window;
        let [rs, re] = bundle.nominal_windows[1];
        let mut has_diffuse_tail = false;
        if ts < te && te <= len && rs < re && re <= len {
            let burst_p = 0.5
                * (resp_l[rs..re].iter().map(|&v| v * v).sum::<f64>()
                    + resp_r_eff[rs..re].iter().map(|&v| v * v).sum::<f64>())
                / ((re - rs) as f64);
            let tail_p = 0.5
                * (resp_l[ts..te].iter().map(|&v| v * v).sum::<f64>()
                    + resp_r_eff[ts..te].iter().map(|&v| v * v).sum::<f64>())
                / ((te - ts) as f64);
            if burst_p > 1.0e-18 && (tail_p / burst_p) > LATE_TAIL_TRIGGER_RATIO {
                has_diffuse_tail = true;
            }
        }

        let mut prof = Self::from_uatt_baseline(eval.baseline(), has_diffuse_tail, 0.0);
        if has_diffuse_tail && is_phase_coherent(prof.phase_coherence) && prof.env_repeat_db <= 0.05
        {
            prof.phase_coherence = 0.0;
            prof.reg_coherent = [false; 3];
        }
        prof
    }

    /// Conservative fallback repeatability profile for single incoherent continuous stems without
    /// multi-burst probes (`(x, y)` only).
    #[must_use]
    pub fn from_incoherent_stem_xy(
        _in_ch: &[f64],
        out_ch: &[f64],
        sample_rate_hz: f64,
        warmup_samples: usize,
    ) -> Self {
        if !(8_000.0..=1_536_000.0).contains(&sample_rate_hz)
            || out_ch.len() <= warmup_samples + 128
            || !out_ch.iter().all(|v| v.is_finite())
        {
            return Self::deterministic();
        }
        let energy: f64 = out_ch[warmup_samples..].iter().map(|&v| v * v).sum();
        if energy <= 0.0 {
            return Self::deterministic();
        }
        let mut prof = Self::deterministic();
        prof.phase_coherence = 0.0;
        prof.reg_coherent = [false; 3];
        prof.has_diffuse_tail = true;
        prof.env_repeat_db = 0.5;
        prof
    }
}

/// Builds a [`UattEvaluator`] calibrated directly from `R = 3` nominal + `R = 3` quiet bursts
/// extracted from `bundle` (`ref[qual.uatt.repeatability]`).
pub fn build_r3_uatt_evaluator(
    bundle: &R3RepeatabilityBundle,
    resp_l: &[f64],
    resp_r: Option<&[f64]>,
    sample_rate_hz: f64,
    external_noise_sq: f64,
    is_stereo: bool,
) -> Result<UattEvaluator, TrainError> {
    let resp_r_eff = resp_r.unwrap_or(resp_l);
    let n_w = &bundle.nominal_windows;
    let q_w = &bundle.quiet_windows;
    let nominal_runs = [
        (
            &resp_l[n_w[0][0]..n_w[0][1]],
            &resp_r_eff[n_w[0][0]..n_w[0][1]],
        ),
        (
            &resp_l[n_w[1][0]..n_w[1][1]],
            &resp_r_eff[n_w[1][0]..n_w[1][1]],
        ),
        (
            &resp_l[n_w[2][0]..n_w[2][1]],
            &resp_r_eff[n_w[2][0]..n_w[2][1]],
        ),
    ];
    let quiet_runs = [
        (
            &resp_l[q_w[0][0]..q_w[0][1]],
            &resp_r_eff[q_w[0][0]..q_w[0][1]],
        ),
        (
            &resp_l[q_w[1][0]..q_w[1][1]],
            &resp_r_eff[q_w[1][0]..q_w[1][1]],
        ),
        (
            &resp_l[q_w[2][0]..q_w[2][1]],
            &resp_r_eff[q_w[2][0]..q_w[2][1]],
        ),
    ];
    UattEvaluator::with_r3_repeatability(
        &bundle.nominal_burst_dry,
        &nominal_runs,
        Some(&quiet_runs),
        sample_rate_hz,
        external_noise_sq,
        is_stereo,
    )
}

/// Builds a continuous un-reset probe stream (`2` burn-in + `3` nominal `-18..-6 dBFS` + `3` quiet
/// `-24..-36 dBFS` bursts with golden-ratio staggered gaps) to sample free-running modulation
/// repeatability variance and converter/analog noise floors strictly from `(x, y)`.
#[must_use]
pub fn build_r3_repeatability_probe_stream(sample_rate_hz: f64) -> R3RepeatabilityBundle {
    let sr = sample_rate_hz.clamp(8_000.0, 1_536_000.0);
    let burst_len = ((0.512 * sr).round() as usize).max(1_024);
    let fade_len = ((0.016 * sr).round() as usize).min(burst_len / 6).max(16);

    let snap_quad_hz = |target_hz: f64| -> f64 {
        let raw = ((target_hz * (burst_len as f64) / sr).round() as i64).max(4);
        ((raw - (raw % 4)).max(4) as f64) * sr / (burst_len as f64)
    };
    let tones = [
        (snap_quad_hz(125.0), 0.18_f64),
        (snap_quad_hz(225.0), 0.13),
        (snap_quad_hz(375.0), 0.12),
        (snap_quad_hz(1_125.0), 0.10),
        (snap_quad_hz(2_250.0), 0.08),
        (snap_quad_hz(3_625.0), 0.07),
        (snap_quad_hz(7_250.0), 0.06),
        (snap_quad_hz(11_250.0), 0.05),
    ];

    let mut burst_nom = vec![[0.0_f32; 2]; burst_len];
    let mut burst_quiet = vec![[0.0_f32; 2]; burst_len];
    let mut nominal_burst_dry = vec![0.0_f64; burst_len];
    for i in 0..burst_len {
        let t = (i as f64) / sr;
        let win = if i < fade_len {
            let phase = (i as f64) / (fade_len as f64);
            0.5 * (1.0 - (0.5 * TAU * phase).cos())
        } else if i + fade_len >= burst_len {
            let rem = (burst_len - 1 - i) as f64;
            let phase = rem / (fade_len as f64);
            0.5 * (1.0 - (0.5 * TAU * phase).cos())
        } else {
            1.0
        };
        let (mut vl, mut vr) = (0.0_f64, 0.0_f64);
        for &(hz, amp) in &tones {
            if hz >= 0.45 * sr {
                continue;
            }
            let ph = TAU * hz * t;
            vl += amp * ph.sin();
            vr += amp * (ph + 0.08).sin();
        }
        let sl = win * vl;
        let sr_v = win * vr;
        nominal_burst_dry[i] = sl;
        burst_nom[i] = [sl as f32, sr_v as f32];
        burst_quiet[i] = [
            (sl * QUIET_BURST_SCALE) as f32,
            (sr_v * QUIET_BURST_SCALE) as f32,
        ];
    }
    if let Some(last) = burst_nom.last_mut() {
        *last = [0.0, 0.0];
    }
    if let Some(last) = burst_quiet.last_mut() {
        *last = [0.0, 0.0];
    }
    if let Some(last) = nominal_burst_dry.last_mut() {
        *last = 0.0;
    }

    const GAP_SECONDS: [f64; 7] = [
        2.137_118_9,
        2.249_270_8,
        2.414_213_6,
        2.618_033_9,
        0.618_033_9,
        0.786_151_4,
        0.918_861_2,
    ];
    let gaps: [usize; 7] = GAP_SECONDS.map(|sec| ((sec * sr).round() as usize).max(burst_len));
    let total_len = 8 * burst_len + gaps.iter().sum::<usize>();
    let mut stream = vec![[0.0_f32; 2]; total_len];
    let mut nominal_windows = [[0_usize; 2]; 3];
    let mut quiet_windows = [[0_usize; 2]; 3];
    let mut late_tail_window = [0_usize; 2];
    let mut cursor = 0_usize;

    for m in 0..8 {
        let src = if m < 5 { &burst_nom } else { &burst_quiet };
        stream[cursor..cursor + burst_len].copy_from_slice(src);
        if (2..5).contains(&m) {
            nominal_windows[m - 2] = [cursor, cursor + burst_len];
        } else if m >= 5 {
            quiet_windows[m - 5] = [cursor, cursor + burst_len];
        }
        cursor += burst_len;
        if m == 3 {
            let off_start = ((0.20 * sr).round() as usize).min(gaps[3]);
            let off_end = ((2.00 * sr).round() as usize).min(gaps[3]);
            late_tail_window = [cursor + off_start, cursor + off_end];
        }
        if m < 7 {
            cursor += gaps[m];
        }
    }

    R3RepeatabilityBundle {
        stream,
        nominal_windows,
        quiet_windows,
        late_tail_window,
        nominal_burst_dry,
        burst_len,
    }
}

/// Applies the `+1.0 dB` (`PLUS_ONE_DB_SAFETY_LINEAR`) guard to an empirical distance excess.
#[inline]
#[must_use]
pub fn apply_chi_guard_excess(raw: f64, rep_distance: f64) -> f64 {
    (raw - PLUS_ONE_DB_SAFETY_LINEAR * rep_distance.max(0.0)).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_r3_repeatability_bundle_levels_deterministic_lfo_quiet_noise_and_tail() {
        let sr = 48_000.0;
        let bundle = build_r3_repeatability_probe_stream(sr);

        let nom_w = bundle.nominal_windows[0];
        let q_w = bundle.quiet_windows[0];
        let rms_db = |w: [usize; 2]| -> f64 {
            let n = (w[1] - w[0]) as f64;
            let p: f64 = bundle.stream[w[0]..w[1]]
                .iter()
                .map(|lr| f64::from(lr[0]) * f64::from(lr[0]))
                .sum::<f64>()
                / n;
            10.0 * p.max(1.0e-18).log10()
        };
        let nom_db = rms_db(nom_w);
        let quiet_db = rms_db(q_w);
        assert!((-18.0..=-6.0).contains(&nom_db), "nom_db={nom_db}");
        assert!((-36.0..=-24.0).contains(&quiet_db), "quiet_db={quiet_db}");

        // 1. Deterministic memoryless saturation yields coherence=1.0, !is_incoherent().
        let det_resp: Vec<f64> = bundle
            .stream
            .iter()
            .map(|&[x, _]| (2.4 * f64::from(x)).tanh())
            .collect();
        let det_prof =
            TargetRepeatabilityProfile::from_r3_probe_response(&bundle, &det_resp, None, sr, false);
        assert!((det_prof.phase_coherence - 1.0).abs() < 1.0e-9);
        assert!(!det_prof.is_incoherent());

        // 2. Free-running LFO modulated delay yields low phase_coherence & is_incoherent().
        let mut lfo_resp = vec![0.0_f64; bundle.stream.len()];
        for i in 340..bundle.stream.len() {
            let phase = (0.3 + 2.1 * (i as f64) / sr) * TAU;
            let frac = 180.0 + 140.0 * phase.sin();
            let idx = (i as f64 - frac).floor() as usize;
            let a = (i as f64 - frac) - (idx as f64);
            let wet = (1.0 - a) * f64::from(bundle.stream[idx][0])
                + a * f64::from(bundle.stream[idx + 1][0]);
            lfo_resp[i] = wet;
        }
        let lfo_prof =
            TargetRepeatabilityProfile::from_r3_probe_response(&bundle, &lfo_resp, None, sr, false);
        assert!(
            lfo_prof.phase_coherence <= 0.15,
            "phase_coherence={}",
            lfo_prof.phase_coherence
        );
        assert!(lfo_prof.is_incoherent());

        // 3. Quiet-tier additive noise (-66 dBFS) is captured in quiet_noise_rms.
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let noisy_resp: Vec<f64> = det_resp
            .iter()
            .map(|&v| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((state >> 11) as f64) / ((1_u64 << 53) as f64) * 2.0 - 1.0;
                v + u * 5.0e-4 * 3.0_f64.sqrt()
            })
            .collect();
        let noisy_prof = TargetRepeatabilityProfile::from_r3_probe_response(
            &bundle,
            &noisy_resp,
            None,
            sr,
            false,
        );
        assert!(
            noisy_prof.quiet_noise_rms > 3.0e-4 && noisy_prof.quiet_noise_rms < 1.0e-3,
            "quiet_noise_rms={}",
            noisy_prof.quiet_noise_rms
        );
    }

    #[test]
    fn test_repeatability_profile_guards_diffuse_tail_stem_fallback_and_chi_excess() {
        let mut p = TargetRepeatabilityProfile::default().with_noise_rms(0.02);
        assert_eq!(p.noise_rms, 0.02);
        assert!((p.effective_noise_sq() - 4.0e-4).abs() < 1.0e-12);
        p.quiet_noise_rms = 0.05;
        assert!((p.effective_noise_sq() - 2.5e-3).abs() < 1.0e-12);
        let p_bad = p.with_noise_rms(f64::NAN);
        assert_eq!(p_bad.noise_rms, 0.0);
        let mut p_neg = p_bad;
        p_neg.quiet_noise_rms = -0.1;
        assert_eq!(p_neg.effective_noise_sq(), 0.0);

        let mut reg_inc = TargetRepeatabilityProfile::deterministic();
        assert!(!reg_inc.is_incoherent());
        reg_inc.reg_coherent[1] = false;
        assert!(reg_inc.is_incoherent());
        let mut env_inc = TargetRepeatabilityProfile::deterministic();
        env_inc.env_repeat_db = 0.2;
        assert!(env_inc.is_incoherent());

        assert_eq!(apply_chi_guard_excess(0.5, -1.0), 0.5);
        assert_eq!(apply_chi_guard_excess(0.5, 1.0), 0.0);
        assert!(apply_chi_guard_excess(2.0, 0.5) > 1.0);

        // Low sample rate exercises the `hz >= 0.45 * sr` filter in probe stream synthesis.
        let bundle_8k = build_r3_repeatability_probe_stream(8_000.0);
        assert_eq!(
            TargetRepeatabilityProfile::from_r3_probe_response(
                &bundle_8k,
                &vec![0.0; bundle_8k.stream.len()],
                None,
                1_000.0,
                false,
            ),
            TargetRepeatabilityProfile::deterministic()
        );
        assert_eq!(
            TargetRepeatabilityProfile::from_r3_probe_response(
                &bundle_8k, &[0.0; 16], None, 8_000.0, false
            ),
            TargetRepeatabilityProfile::deterministic()
        );
        let mut nan_resp = vec![0.0; bundle_8k.stream.len()];
        nan_resp[10] = f64::NAN;
        assert_eq!(
            TargetRepeatabilityProfile::from_r3_probe_response(
                &bundle_8k, &nan_resp, None, 8_000.0, false
            ),
            TargetRepeatabilityProfile::deterministic()
        );

        // Deterministic signal + late diffuse tail energy triggers `has_diffuse_tail` incoherence override.
        let mut tail_resp: Vec<f64> = bundle_8k
            .stream
            .iter()
            .map(|&[l, _]| f64::from(l))
            .collect();
        let [ts, te] = bundle_8k.late_tail_window;
        for (idx, slot) in tail_resp[ts..te].iter_mut().enumerate() {
            *slot = 0.04 * ((idx as f64) * 0.27).sin();
        }
        let tail_prof = TargetRepeatabilityProfile::from_r3_probe_response(
            &bundle_8k,
            &tail_resp,
            Some(&tail_resp),
            8_000.0,
            true,
        );
        assert!(tail_prof.has_diffuse_tail);
        assert_eq!(tail_prof.phase_coherence, 0.0);
        assert_eq!(tail_prof.reg_coherent, [false; 3]);

        // Continuous stem fallback guards & positive case.
        assert_eq!(
            TargetRepeatabilityProfile::from_incoherent_stem_xy(
                &[0.0; 64], &[0.0; 64], 48_000.0, 32
            ),
            TargetRepeatabilityProfile::deterministic()
        );
        assert_eq!(
            TargetRepeatabilityProfile::from_incoherent_stem_xy(
                &[0.0; 256],
                &[0.0; 256],
                48_000.0,
                32
            ),
            TargetRepeatabilityProfile::deterministic()
        );
        let inc_stem = TargetRepeatabilityProfile::from_incoherent_stem_xy(
            &[0.1; 256],
            &[0.2; 256],
            48_000.0,
            32,
        );
        assert!(inc_stem.is_incoherent() && inc_stem.has_diffuse_tail);

        let mut nan_prof = TargetRepeatabilityProfile::deterministic();
        nan_prof.phase_coherence = f64::NAN;
        assert!(nan_prof.is_incoherent());

        let mut bad_base = UattRepeatabilityBaseline::deterministic(0.1, 48_000.0, 0.0);
        bad_base.mean_gamma_phase = f64::NAN;
        let from_nan = TargetRepeatabilityProfile::from_uatt_baseline(&bad_base, false, 0.0);
        assert_eq!(from_nan.phase_coherence, 0.0);
        assert!(from_nan.is_incoherent());

        // Round-trip `to_uatt_baseline` and stereo combine preserve macro-region coherence & floors.
        let mut lfo_prof = TargetRepeatabilityProfile::deterministic();
        lfo_prof.phase_coherence = 0.08;
        lfo_prof.reg_coherent = [false, true, false];
        lfo_prof.reg_rep_diff_e = [1.8, 0.05, 1.9];
        lfo_prof.reg_rep_sig_e = [1.0, 1.0, 1.0];
        lfo_prof.am_bisp_rep = 0.04;
        lfo_prof.active_rms = 0.25;
        let combined = TargetRepeatabilityProfile::combine_profiles_to_uatt_baseline(
            [TargetRepeatabilityProfile::deterministic(), lfo_prof],
            false,
            48_000.0,
        );
        assert!((combined.mean_gamma_phase - 0.08).abs() < 1.0e-12);
        assert_eq!(combined.reg_rep_diff_e, [1.8, 0.05, 1.9]);
        assert!((combined.am_bisp_rep - 0.04).abs() < 1.0e-12);
        assert!((combined.active_rms - 1.0).abs() < 1.0e-12);
    }
}
