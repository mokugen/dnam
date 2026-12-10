//! Label-free `R = 3` nominal (`-18..-6 dBFS`) + quiet (`-24..-36 dBFS`) repeatability baseline
//! with `+1.0 dB` chi-squared sampling guard (`PLUS_ONE_DB_SAFETY_LINEAR = 10^0.1`) and single
//! `-80 dB` active perceptual floor (`ref[qual.uatt.repeatability]`).

use crate::error::TrainError;
use crate::losses::noise_floor::ONE_DB_POWER_FACTOR;
use crate::perceptual::erblet::{
    ErbletStereoOutputs, ErbletWorkspace, MinPhaseErbletBank, N_ERB_BANDS,
};
use crate::perceptual::registers::{N_REGISTERS, RegisterBank, RegisterWorkspace};
use crate::perceptual::uatt::domains::{eval_raw_pair_metrics, narrowband_group_count};

/// Canonical `+1.0 dB` chi-squared sampling guard factor $10^{0.1} \approx 1.2589254$ (`ADR-0027`, `ref[qual.uatt.repeatability]`).
pub const PLUS_ONE_DB_SAFETY_LINEAR: f64 = ONE_DB_POWER_FACTOR;

/// Active perceptual floor relative to active RMS power (`10^-8 = -80 dB`).
pub const ACTIVE_FLOOR_REL_SQ: f64 = 1.0e-8;

/// Simultaneous broadband masking floor ratio for Domain 3 `Dyn_env` (`10^-4.5`, `-45 dB`
/// relative to instantaneous `20 ms` stereo target broadband mean-square power,
/// `ref[qual.uatt.repeatability]`).
pub const DYN_SIMULTANEOUS_MASK_RATIO: f64 = 3.162_277_660_168_379_5e-5;

const _: () = assert!(PLUS_ONE_DB_SAFETY_LINEAR > 1.258 && PLUS_ONE_DB_SAFETY_LINEAR < 1.260);
const _: () = assert!(ACTIVE_FLOOR_REL_SQ == 1.0e-8);
const _: () =
    assert!((DYN_SIMULTANEOUS_MASK_RATIO * DYN_SIMULTANEOUS_MASK_RATIO - 1.0e-9).abs() < 1.0e-15);

/// Dry stimulus 20 ms RMS guide (`4 ms` / `250 Hz` grid) segmenting frames into 4 input-level zones:
/// Zone 0 (`< -30 dB` Gate/Tail), Zone 1 (`-30..-18 dB` Quiet), Zone 2 (`-18..-6 dB` Nominal),
/// and Zone 3 (`> -6 dB` Peaks).
#[derive(Clone, Debug, PartialEq)]
pub struct DryGuide {
    /// Grid hop size in samples (`4 ms`, min `16` for long signals or `>= 1` for tiny signals).
    pub hop: usize,
    /// Broadband dry RMS level per `4 ms` frame in dB.
    pub env_db: Vec<f64>,
    /// Zone index `0..=3` per `4 ms` frame.
    pub zone: Vec<usize>,
    /// Total frames assigned to each zone `0..4`.
    pub zone_cnt: [f64; 4],
}

impl DryGuide {
    /// Constructs a 4-zone input-level segmentation guide from `dry` at `sample_rate_hz`.
    #[must_use]
    pub fn new(dry: &[f64], sample_rate_hz: f64) -> Self {
        let len = dry.len().max(1);
        let hop = ((0.004 * sample_rate_hz).round() as usize)
            .clamp(4, len.max(4))
            .min(len);
        let win = (hop * 5).max(4);
        let nf = len.div_ceil(hop).max(1);
        let mut env_db = vec![-120.0_f64; nf];
        let mut peak_db = -120.0_f64;
        for (m, db_slot) in env_db.iter_mut().enumerate() {
            let c = m * hop;
            let s = c.saturating_sub(win / 2);
            let e = (c + win / 2).min(dry.len());
            let cnt = (e.saturating_sub(s)).max(1) as f64;
            let p = dry[s..e].iter().map(|&v| v * v).sum::<f64>() / cnt;
            let db = 10.0 * (p + 1.0e-14).log10();
            *db_slot = db;
            if db > peak_db {
                peak_db = db;
            }
        }
        let mut zone = vec![0_usize; nf];
        let mut zone_cnt = [0.0_f64; 4];
        for (m, &db) in env_db.iter().enumerate() {
            let rel = db - peak_db;
            let z = if rel < -30.0 {
                0
            } else if rel < -18.0 {
                1
            } else if rel < -6.0 {
                2
            } else {
                3
            };
            zone[m] = z;
            zone_cnt[z] += 1.0;
        }
        Self {
            hop,
            env_db,
            zone,
            zone_cnt,
        }
    }

    /// Returns `(dry_env_db, zone_idx)` for sample index `samp`.
    #[inline]
    #[must_use]
    pub fn at_sample(&self, samp: usize) -> (f64, usize) {
        let idx = (samp / self.hop).min(self.env_db.len() - 1);
        (self.env_db[idx], self.zone[idx])
    }

    /// Builds a sample-level smooth active mask (`1.0` for `Zone >= 1`, `0.0` for `Zone 0`).
    #[must_use]
    pub fn active_sample_mask(&self, len: usize) -> Vec<f64> {
        (0..len)
            .map(|i| if self.at_sample(i).1 >= 1 { 1.0 } else { 0.0 })
            .collect()
    }
}

/// Instantaneous `20 ms` stereo target broadband mean-square power sampled on the canonical
/// `4 ms` hop grid for Domain 3 `Dyn_env` simultaneous broadband masking
/// (`ref[qual.uatt.repeatability]`).
#[derive(Clone, Debug, PartialEq)]
pub struct TargetBroadbandPowerGrid {
    hop: usize,
    power: Vec<f64>,
}

impl TargetBroadbandPowerGrid {
    /// Computes `20 ms` centered mean-square stereo target power on a `4 ms` hop grid.
    #[must_use]
    pub fn new(target_l: &[f64], target_r: &[f64], sample_rate_hz: f64) -> Self {
        let len = target_l.len().min(target_r.len());
        if len == 0 {
            return Self {
                hop: 1,
                power: vec![0.0],
            };
        }
        let hop = ((0.004 * sample_rate_hz).round() as usize)
            .clamp(4, len.max(4))
            .min(len);
        let win = (hop * 5).max(4);
        let nf = len.div_ceil(hop).max(1);
        let mut power = vec![0.0_f64; nf];
        for (m, slot) in power.iter_mut().enumerate() {
            let c = m * hop;
            let s = c.saturating_sub(win / 2);
            let e = (c + win / 2).min(len);
            let cnt = e.saturating_sub(s).max(1) as f64;
            let mut acc = 0.0_f64;
            for i in s..e {
                let l = target_l[i];
                let r = target_r[i];
                acc += 0.5 * (l * l + r * r);
            }
            *slot = acc / cnt;
        }
        Self { hop, power }
    }

    /// Returns instantaneous `20 ms` target broadband mean-square power at sample `samp`.
    #[inline]
    #[must_use]
    pub fn power_at_sample(&self, samp: usize) -> f64 {
        let idx = (samp / self.hop).min(self.power.len() - 1);
        self.power[idx]
    }

    /// Returns Domain 3 simultaneous-masking-guarded ERBlet frame floor
    /// `max(band_floor, 10^-4.5 * P_bb_tgt(samp) * samp_per_fr)`.
    #[inline]
    #[must_use]
    pub fn dyn_frame_floor(&self, samp: usize, band_floor: f64, samp_per_fr: f64) -> f64 {
        band_floor.max(DYN_SIMULTANEOUS_MASK_RATIO * self.power_at_sample(samp) * samp_per_fr)
    }
}

/// Label-free empirical repeatability baseline across `R = 3` nominal + optional quiet bursts.
#[derive(Clone, Debug, PartialEq)]
pub struct RepeatabilityBaseline {
    /// Active nominal RMS across stereo target channels.
    pub active_rms: f64,
    /// Noise floor measured from quiet `-24..-36 dBFS` `R = 3` bursts (guarded by `+1.0 dB`).
    pub quiet_noise_floor_sq: f64,
    /// Combined active perceptual floor `max(1e-8 * active_rms^2, quiet_floor, ext_floor * chi_guard)`.
    pub active_perceptual_floor_sq: f64,
    /// Per-macro-region max pairwise difference energy `|Ya - Yb|^2`.
    pub reg_rep_diff_e: [f64; 3],
    /// Per-macro-region max pairwise target signal energy.
    pub reg_rep_sig_e: [f64; 3],
    /// Mean coherence `gamma_phase^2` in `[0.0, 1.0]`.
    pub mean_gamma_phase: f64,
    /// Empirical envelope repeatability RMS across excited bands in dB.
    pub env_repeat_db: f64,
    /// Per-ERB band LTAS repeatability distance in dB.
    pub tone_band_rep: [f64; N_ERB_BANDS],
    /// Per-ERB × Per-Zone repeatability distance in dB.
    pub tone_zone_rep: [[f64; 4]; N_ERB_BANDS],
    /// Per-ERB band dynamics envelope repeatability distance in dB.
    pub dyn_band_rep: [f64; N_ERB_BANDS],
    /// Zone-3 peak crest repeatability distance in dB.
    pub crest_rep: f64,
    /// `5-View` amplitude skewness repeatability distance.
    pub skew_amp_rep: [f64; N_REGISTERS],
    /// `5-View` slope skewness repeatability distance.
    pub skew_slope_rep: [f64; N_REGISTERS],
    /// Slow AM repeatability distance in dB.
    pub am_slow_rep: f64,
    /// Rough AM repeatability distance in dB.
    pub am_rough_rep: f64,
    /// Diagonal bispectrum repeatability distance.
    pub am_bisp_rep: f64,
    /// FM vibrato repeatability distance in cents.
    pub fm_vib_rep: f64,
    /// Static FM detune repeatability distance in cents.
    pub fm_detune_rep: f64,
    /// `Spin ±` sweep flux repeatability distance.
    pub spin_2d_rep: f64,
    /// Global `25 ms` `IC` repeatability distance.
    pub ic_rep: f64,
    /// Zone-0 `Tail_IC` repeatability distance.
    pub tail_ic_rep: f64,
    /// Complex `IPD/ITD` repeatability distance.
    pub ipd_rep: f64,
    /// Static `ILD` repeatability distance in dB.
    pub ild_stat_rep: f64,
    /// Dynamic `ILD_mod` repeatability distance in dB.
    pub ild_mod_rep: f64,
    /// `12 Hz` narrowband power repeatability distances.
    pub nb_group_rep: Vec<f64>,
    /// Harmonic fine-structure repeatability distance in dB.
    pub harm_fine_rep: f64,
}

impl RepeatabilityBaseline {
    /// Builds a deterministic baseline (`d_rep = 0`, `gamma_phase = 1.0`) anchored to `active_rms`
    /// and optional measured converter `external_noise_sq`.
    #[must_use]
    pub fn deterministic(active_rms: f64, sample_rate_hz: f64, external_noise_sq: f64) -> Self {
        let rms = active_rms.max(1.0e-9);
        let floor_sq = (ACTIVE_FLOOR_REL_SQ * rms * rms)
            .max(external_noise_sq.max(0.0) * PLUS_ONE_DB_SAFETY_LINEAR);
        let n_grp = narrowband_group_count(sample_rate_hz);
        Self {
            active_rms: rms,
            quiet_noise_floor_sq: 0.0,
            active_perceptual_floor_sq: floor_sq,
            reg_rep_diff_e: [0.0; 3],
            reg_rep_sig_e: [0.0; 3],
            mean_gamma_phase: 1.0,
            env_repeat_db: 0.0,
            tone_band_rep: [0.0; N_ERB_BANDS],
            tone_zone_rep: [[0.0; 4]; N_ERB_BANDS],
            dyn_band_rep: [0.0; N_ERB_BANDS],
            crest_rep: 0.0,
            skew_amp_rep: [0.0; N_REGISTERS],
            skew_slope_rep: [0.0; N_REGISTERS],
            am_slow_rep: 0.0,
            am_rough_rep: 0.0,
            am_bisp_rep: 0.0,
            fm_vib_rep: 0.0,
            fm_detune_rep: 0.0,
            spin_2d_rep: 0.0,
            ic_rep: 0.0,
            tail_ic_rep: 0.0,
            ipd_rep: 0.0,
            ild_stat_rep: 0.0,
            ild_mod_rep: 0.0,
            nb_group_rep: vec![0.0; n_grp],
            harm_fine_rep: 0.0,
        }
    }

    /// Calibrates label-free repeatability distances across `R = 3` identical nominal probe runs
    /// and optional `R = 3` quiet (`-24..-36 dBFS`) probe runs (`ref[qual.uatt.repeatability]`).
    pub fn from_r3_runs(
        bank: &MinPhaseErbletBank,
        reg_bank: &RegisterBank,
        guide: &DryGuide,
        nominal_runs: &[(&[f64], &[f64]); 3],
        quiet_runs: Option<&[(&[f64], &[f64]); 3]>,
        external_noise_sq: f64,
    ) -> Result<Self, TrainError> {
        let len = bank.sig_len;
        for &(l, r) in nominal_runs {
            if l.len() != len || r.len() != len {
                return Err(TrainError::InvalidDimensions {
                    context: "RepeatabilityBaseline::from_r3_runs(nominal)",
                    expected: len,
                    actual: l.len().min(r.len()),
                });
            }
        }
        let energy_sum = nominal_runs[0].0.iter().map(|&v| v * v).sum::<f64>()
            + nominal_runs[0].1.iter().map(|&v| v * v).sum::<f64>();
        let active_rms = (energy_sum / ((2 * len) as f64)).sqrt().max(1.0e-9);

        // Measure quiet-probe noise floor (variance of `y_i - y_j` is `2 * sigma^2`).
        let mut quiet_noise_floor_sq = 0.0_f64;
        if let Some(q_runs) = quiet_runs {
            let q_len = q_runs[0].0.len().min(q_runs[0].1.len());
            if q_len > 0 {
                let mut max_pair_var = 0.0_f64;
                for &(i, j) in &[(0_usize, 1_usize), (0, 2), (1, 2)] {
                    let (li, ri) = q_runs[i];
                    let (lj, rj) = q_runs[j];
                    let m = li.len().min(ri.len()).min(lj.len()).min(rj.len());
                    if m > 0 {
                        let diff_sq: f64 = li[..m]
                            .iter()
                            .zip(&lj[..m])
                            .chain(ri[..m].iter().zip(&rj[..m]))
                            .map(|(&a, &b)| (a - b) * (a - b))
                            .sum();
                        let sigma_sq = 0.5 * (diff_sq / ((2 * m) as f64));
                        max_pair_var = max_pair_var.max(sigma_sq);
                    }
                }
                quiet_noise_floor_sq = max_pair_var * PLUS_ONE_DB_SAFETY_LINEAR;
            }
        }

        let mut base = Self::deterministic(active_rms, bank.sample_rate_hz, external_noise_sq);
        base.quiet_noise_floor_sq = quiet_noise_floor_sq;
        base.active_perceptual_floor_sq = base.active_perceptual_floor_sq.max(quiet_noise_floor_sq);

        let mut ws = ErbletWorkspace::new(bank);
        let mut reg_ws = RegisterWorkspace::new(reg_bank);
        let mut outs = [
            ErbletStereoOutputs::new(bank),
            ErbletStereoOutputs::new(bank),
            ErbletStereoOutputs::new(bank),
        ];
        for (idx, &(l, r)) in nominal_runs.iter().enumerate() {
            bank.forward_stereo(l, r, &mut ws, &mut outs[idx])?;
        }

        for &(i, j) in &[(0_usize, 1_usize), (0, 2), (1, 2)] {
            let p = eval_raw_pair_metrics(
                bank,
                (reg_bank, &mut reg_ws),
                guide,
                (&outs[i], &outs[j]),
                nominal_runs[i],
                nominal_runs[j],
                (base.active_perceptual_floor_sq, None),
            )?;
            for r in 0..3 {
                base.reg_rep_diff_e[r] = base.reg_rep_diff_e[r].max(p.reg_err_e[r]);
                base.reg_rep_sig_e[r] = base.reg_rep_sig_e[r].max(p.reg_sig_e[r]);
            }
            for b in 0..N_ERB_BANDS {
                base.tone_band_rep[b] = base.tone_band_rep[b].max(p.tone_band_db[b]);
                base.dyn_band_rep[b] = base.dyn_band_rep[b].max(p.dyn_band_db[b]);
                for z in 0..4 {
                    base.tone_zone_rep[b][z] =
                        base.tone_zone_rep[b][z].max(p.tone_zone_band_db[b][z]);
                }
            }
            base.crest_rep = base.crest_rep.max(p.crest_err_db);
            for v in 0..N_REGISTERS {
                base.skew_amp_rep[v] = base.skew_amp_rep[v].max(p.skew_amp_view_err[v]);
                base.skew_slope_rep[v] = base.skew_slope_rep[v].max(p.skew_slope_view_err[v]);
            }
            base.am_slow_rep = base.am_slow_rep.max(p.am_slow_db);
            base.am_rough_rep = base.am_rough_rep.max(p.am_rough_db);
            base.am_bisp_rep = base.am_bisp_rep.max(p.am_skew_bisp);
            base.fm_vib_rep = base.fm_vib_rep.max(p.fm_vib_cents);
            base.fm_detune_rep = base.fm_detune_rep.max(p.fm_detune_cents);
            base.spin_2d_rep = base.spin_2d_rep.max(p.spin_2d_db);
            base.ic_rep = base.ic_rep.max(p.ic_err);
            base.tail_ic_rep = base.tail_ic_rep.max(p.tail_ic_err);
            base.ipd_rep = base.ipd_rep.max(p.ipd_err);
            base.ild_stat_rep = base.ild_stat_rep.max(p.ild_stat_db);
            base.ild_mod_rep = base.ild_mod_rep.max(p.ild_mod_db);
            base.harm_fine_rep = base.harm_fine_rep.max(p.harm_fine_db);
            for (dst, &src) in base.nb_group_rep.iter_mut().zip(&p.nb_diff_p) {
                *dst = dst.max(src);
            }
        }

        let tot_sig: f64 = base.reg_rep_sig_e.iter().sum();
        let tot_dif: f64 = base.reg_rep_diff_e.iter().sum();
        base.mean_gamma_phase =
            (1.0 - (0.5 * tot_dif / tot_sig.max(1.0e-18)).min(1.0)).clamp(0.0, 1.0);
        let dyn_sq: f64 = base.dyn_band_rep.iter().map(|v| v * v).sum();
        base.env_repeat_db = (dyn_sq / (N_ERB_BANDS as f64)).sqrt();

        Ok(base)
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use super::*;

    fn next_u64(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        2.0 * (((*state >> 11) as f64) / ((1_u64 << 53) as f64)) - 1.0
    }

    // verify[qual.uatt.repeatability]
    #[test]
    fn test_r3_nominal_and_quiet_repeatability_plus_one_db_floor() {
        let sr = 48_000.0_f64;
        let n = 4_096_usize;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.35 * (2.0 * PI * 110.0 * t).sin() + 0.25 * (2.0 * PI * 440.0 * t).sin()
            })
            .collect();
        let guide = DryGuide::new(&dry, sr);
        let bank = MinPhaseErbletBank::new(n, sr).unwrap();
        let reg_bank = RegisterBank::new(n, bank.n_fft, sr).unwrap();

        // 1. Deterministic hardware: d_rep == 0, gamma_phase == 1.0, active floor == 1e-8 * rms^2.
        let det = RepeatabilityBaseline::from_r3_runs(
            &bank,
            &reg_bank,
            &guide,
            &[(&dry, &dry), (&dry, &dry), (&dry, &dry)],
            None,
            0.0,
        )
        .unwrap();
        assert!((det.mean_gamma_phase - 1.0).abs() < 1.0e-12);
        assert!(det.env_repeat_db < 1.0e-12);
        let exp_floor = ACTIVE_FLOOR_REL_SQ * det.active_rms * det.active_rms;
        assert!((det.active_perceptual_floor_sq - exp_floor).abs() <= 1.0e-15);

        // 2. Quiet (-30 dBFS) repeatability bursts with converter hiss (`sigma = 2e-3`):
        //    must lift `quiet_noise_floor_sq` with `+1.0 dB` (`PLUS_ONE_DB_SAFETY_LINEAR`) guard
        //    above `sigma^2`, blocking quiet-probe noise hallucinations.
        let sigma = 2.0e-3_f64;
        let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
        let make_quiet = |r_state: &mut u64| -> Vec<f64> {
            dry.iter()
                .map(|&v| 0.0316 * v + sigma * 1.732_050_8 * next_u64(r_state))
                .collect()
        };
        let q1 = make_quiet(&mut rng);
        let q2 = make_quiet(&mut rng);
        let q3 = make_quiet(&mut rng);
        let with_quiet = RepeatabilityBaseline::from_r3_runs(
            &bank,
            &reg_bank,
            &guide,
            &[(&dry, &dry), (&dry, &dry), (&dry, &dry)],
            Some(&[(&q1, &q1), (&q2, &q2), (&q3, &q3)]),
            0.0,
        )
        .unwrap();
        let sigma_sq = sigma * sigma;
        assert!(
            with_quiet.quiet_noise_floor_sq > sigma_sq * 1.15
                && with_quiet.quiet_noise_floor_sq < sigma_sq * 1.45,
            "quiet floor={:.3e} vs sigma^2={:.3e}",
            with_quiet.quiet_noise_floor_sq,
            sigma_sq
        );
        assert!(with_quiet.active_perceptual_floor_sq >= with_quiet.quiet_noise_floor_sq);
    }

    #[test]
    fn test_dyn_simultaneous_masking_floor_preserves_silence_and_masks_empty_band_chirp_alias() {
        use crate::perceptual::uatt::UattEvaluator;

        let sr = 48_000.0_f64;
        let n = 8_192_usize;
        // First half: pure 1 kHz tone; second half: silent gap.
        let mut dry = vec![0.0_f64; n];
        let mut tgt = vec![0.0_f64; n];
        for i in 0..(n / 2) {
            let t = (i as f64) / sr;
            let s = 0.5 * (2.0 * PI * 1_000.0 * t).sin();
            dry[i] = s;
            tgt[i] = s;
        }
        let grid = TargetBroadbandPowerGrid::new(&tgt, &tgt, sr);
        let static_floor = 1.0e-9_f64;
        assert_eq!(
            grid.dyn_frame_floor(n - 100, static_floor, 4.0),
            static_floor
        );
        assert!(grid.dyn_frame_floor(n / 4, static_floor, 4.0) > static_floor * 100.0);

        let eval = UattEvaluator::new(&dry, &tgt, &tgt, sr, 0.0, false).unwrap();

        // -50 dB spurious alias at 8 kHz in an empty band during the loud 1 kHz tone is masked.
        let mut mdl_sub50 = tgt.clone();
        for i in 0..(n / 2) {
            let t = (i as f64) / sr;
            mdl_sub50[i] += 0.5 * 3.162_277_66e-3 * (2.0 * PI * 8_000.0 * t).sin();
        }
        let s_sub50 = eval
            .evaluate(dnam_vm::Tier::Ultra, &mdl_sub50, &mdl_sub50, false)
            .unwrap();
        assert!(
            s_sub50.domains.dyn_env_db < 0.05,
            "expected -50 dB empty-band alias masked, got {:.4} dB",
            s_sub50.domains.dyn_env_db
        );

        // Loud -30 dB spurious artifact in the silent gap MUST still be caught (> 1.0 dB).
        let mut mdl_gap_leak = tgt.clone();
        for i in (n / 2 + 512)..(n - 512) {
            let t = (i as f64) / sr;
            mdl_gap_leak[i] += 0.5 * 0.0316 * (2.0 * PI * 1_000.0 * t).sin();
        }
        let s_gap = eval
            .evaluate(dnam_vm::Tier::Ultra, &mdl_gap_leak, &mdl_gap_leak, false)
            .unwrap();
        assert!(
            s_gap.domains.dyn_env_db > 1.0,
            "expected silent-gap leak caught, got {:.4} dB",
            s_gap.domains.dyn_env_db
        );

        // Active +3 dB dynamics mismatch in the excited 1 kHz band remains accurately measured.
        let mdl_gain: Vec<f64> = tgt.iter().map(|&v| v * 1.412_537_5).collect();
        let s_gain = eval
            .evaluate(dnam_vm::Tier::Ultra, &mdl_gain, &mdl_gain, false)
            .unwrap();
        assert!(
            s_gain.domains.dyn_env_db > 0.35,
            "expected active +3 dB gain error tracked, got {:.4} dB",
            s_gain.domains.dyn_env_db
        );
    }
}
