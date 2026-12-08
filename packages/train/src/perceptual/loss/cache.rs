//! Target-side precomputed perceptual caches for [`super::UattLossEvaluator`].

use crate::error::TrainError;
use crate::losses::fft::PairedFftWorkspace;
use crate::perceptual::env_ot::{TF_SINKHORN_CELLS, downsample_erblet_to_tf64x32};
use crate::perceptual::erblet::{
    ErbletStereoOutputs, ErbletWorkspace, MinPhaseErbletBank, N_ERB_BANDS, layouts::hz_to_erb,
};
use crate::perceptual::loss::bispectrum::BispectrumBandPlan;
use crate::perceptual::rba::{N_ZONES, RBA_CELLS};
use crate::perceptual::registers::{
    N_REGISTERS, RegisterBank, RegisterWorkspace, compute_5view_skews,
};
use crate::perceptual::uatt::domains::narrowband_group_count;
use crate::perceptual::uatt::repeatability::{
    ACTIVE_FLOOR_REL_SQ, DryGuide, PLUS_ONE_DB_SAFETY_LINEAR, RepeatabilityBaseline,
};

use super::dual_weights::{N_DUAL_DOMAINS, UattDualDomain};
use super::repeatability_excess::RepeatabilityDomainFloors;

/// Lower empirical coherence threshold for $C^1$ raised-cosine phase-lock activation (`0.15`).
pub const COHERENCE_RAMP_LO: f64 = 0.15;
/// Upper empirical coherence threshold for full phase-lock activation (`0.25`).
pub const COHERENCE_RAMP_HI: f64 = 0.25;
/// Minimum un-warmed macro window duration in seconds (`16_384 / 48_000 ~= 0.3413 s`)
/// required for sub-`24 Hz` bispectrum and slow modulation observability (`ADR-0029`).
pub const MACRO_SLOW_MOD_MIN_DURATION_SEC: f64 = 16_384.0 / 48_000.0;

const _: () = assert!(COHERENCE_RAMP_LO > 0.0 && COHERENCE_RAMP_LO < COHERENCE_RAMP_HI);
const _: () = assert!(COHERENCE_RAMP_HI < 1.0);
const _: () = assert!(MACRO_SLOW_MOD_MIN_DURATION_SEC > 0.34);

/// Smooth $C^1$ raised-cosine coherence activation ramp over `[0.15, 0.25]` (`ADR-0029` §2.2).
#[inline]
#[must_use]
pub fn smooth_coherence_ramp(gamma_sq: f64) -> f64 {
    if !gamma_sq.is_finite() || gamma_sq <= COHERENCE_RAMP_LO {
        return 0.0;
    }
    if gamma_sq >= COHERENCE_RAMP_HI {
        return 1.0;
    }
    let t = (gamma_sq - COHERENCE_RAMP_LO) / (COHERENCE_RAMP_HI - COHERENCE_RAMP_LO);
    0.5 * (1.0 - (core::f64::consts::PI * t).cos())
}

/// Per-band precomputed target quantities for ERBlet perceptual losses.
#[derive(Clone, Debug)]
pub struct BandTargetCache {
    /// Target frame power `0.5 * (|L|^2 + |R|^2)` `[0..m_phys]`.
    pub pow_tgt: Vec<f64>,
    /// Target frame log-power `ln(pow_tgt + band_floor)` `[0..m_phys]`.
    pub log_pow_tgt: Vec<f64>,
    /// Per-band thermal/noise floor scaled to band bandwidth.
    pub band_floor: f64,
    /// Per-band SNR attenuation weight `W_snr in [0, 1]`.
    pub w_snr: f64,
    /// Modulation spectrum plan shared across target and model.
    pub mod_plan: BispectrumBandPlan,
    /// Modulation FFT frequency spacing in Hz (`fs_band_hz / mod_plan.n_fft`).
    pub mod_df_hz: f64,
    /// Maximum modulation FFT bin (`<= 150 Hz`).
    pub k_mod_max: usize,
    /// Target modulation spectrum magnitudes `sqrt(|M[k]|^2 + eps)` `[0..k_mod_max]`.
    pub mod_mag_tgt: Vec<f64>,
    /// Target diagonal bispectrum `[0..mod_plan.k_lim]`.
    pub bisp_tgt: Vec<f64>,
    /// Target block-averaged normalized IF phasor `(cos, sin, gate)` per `~32 ms` window.
    pub if_phasor_tgt: Vec<(f64, f64, f64)>,
    /// Target complex stereo cross-coherence `(cr_norm, ci_norm)`.
    pub stereo_coh_tgt: (f64, f64),
    /// Target per-frame ILD `ln((pl + floor) / (pr + floor))` `[0..m_phys]`.
    pub ild_tgt: Vec<f64>,
    /// Band mean energy for Spin-2D normalization.
    pub mean_pow_tgt: f64,
}

/// Complete target cache precomputed once per target `(dry_guide, target_l, target_r)` clip.
#[derive(Clone, Debug)]
pub struct UattLossCache {
    /// Physical un-warmed signal length (`sig_len`).
    pub sig_len: usize,
    /// Host sample rate in Hz (`44.1 / 48 / 88.2 / 96 / 176.4 / 192 kHz`).
    pub sample_rate_hz: f64,
    /// Slow-modulation cutoff in Hz (`0.0` when disabled, `24.0` on `Scale 1` fast windows).
    pub mask_slow_modulation_below_hz: f64,
    /// Global target FFT bin power `0.5 * (|L|^2 + |R|^2)`.
    pub glob_pow_tgt: Vec<f64>,
    /// Global target Left real spectrum.
    pub glob_spec_l_re: Vec<f64>,
    /// Global target Left imag spectrum.
    pub glob_spec_l_im: Vec<f64>,
    /// Global target Right real spectrum.
    pub glob_spec_r_re: Vec<f64>,
    /// Global target Right imag spectrum.
    pub glob_spec_r_im: Vec<f64>,
    /// Global target coherence `[0..half]` (`coh_r > 0.15` mask gate for Domain 7).
    pub glob_coh: Vec<f64>,
    /// Domain 7 coherence-active bins inside `[20 Hz .. min(20 kHz, 0.49*fs)]`.
    pub glob_inband_bins: Vec<usize>,
    /// Macro-region index (`0`: `<250 Hz`, `1`: `250..2500 Hz`, `2`: `>=2500 Hz`) parallel to `glob_inband_bins`.
    pub glob_inband_region: Vec<usize>,
    /// Precomputed target power sum across each Domain 7 macro-region `[3]`.
    pub glob_region_sig: [f64; 3],
    /// Precomputed FFT bin count in each Domain 7 macro-region `[3]`.
    pub glob_region_bins: [usize; 3],
    /// Empirical $C^1$-ramped coherence weight `gamma_r^2 * g_coh(gamma_r^2)` per macro-region `[3]`.
    pub reg_coh_weight: [f64; 3],
    /// Empirical $C^1$ raised-cosine ramp `g_coh(gamma_r^2)` per macro-region `[3]`.
    pub reg_coh_ramp: [f64; 3],
    /// Empirical `+1.0 dB` repeatability noise floor scaled to `glob_region_sig[r]` `[3]`.
    pub reg_rep_noise_e: [f64; 3],
    /// Domain 8 subsonic (`< 20 Hz`) and ultrasonic (`> 20 kHz`) bin indices.
    pub glob_oob_bins: Vec<usize>,
    /// Domain 8 audible stopband `(bin, thr, norm)` entries (`Zwicker` masking guard for unexcited `20..20 kHz` bins).
    pub glob_stopband_bins: Vec<(usize, f64, f64)>,
    /// Per-bin Domain 8 normalization scale (`-30 dB` of total audible target power / `n_oob`).
    pub glob_oob_scale: f64,
    /// Global FFT bin noise power floor.
    pub glob_bin_noise: f64,
    /// Narrowband `~12 Hz` bucket assignments `[k_start..k_end)` for Domain 2a.
    pub harm_groups: Vec<(usize, usize, f64, f64)>,
    /// Precomputed target `5-View` `(skew_amp, skew_slope)` on active Mid waveform.
    pub tgt_skew_amp: [f64; N_REGISTERS],
    /// Precomputed target `5-View` slope skewness.
    pub tgt_skew_slope: [f64; N_REGISTERS],
    /// `5-View` global coherence gate `(1 - mean_coh^2).max(0.05)`.
    pub skew_gate: f64,
    /// Active sample mask `[0..sig_len]` (`1.0` on `Zone >= 1`, all `1.0` if no active zone).
    pub active_mask: Vec<f64>,
    /// Per-sample zone index `0..=3` `[0..sig_len]`.
    pub sample_zone: Vec<usize>,
    /// Target Zone-3 `logsumexp` soft-crest scalar.
    pub zone3_crest_tgt: f64,
    /// Whether any Zone-3 samples exist for crest evaluation.
    pub has_zone3: bool,
    /// Per-band caches `[36]`.
    pub bands: Vec<BandTargetCache>,
    /// Per-band frame zone index `[36][m_phys]`.
    pub band_frame_zone: Vec<Vec<usize>>,
    /// Per-band frame active mask (`1.0` if zone >= 1 or fallback) `[36][m_phys]`.
    pub band_frame_mask: Vec<Vec<f64>>,
    /// `36 x 4` cell target mean energy `[RBA_CELLS]`.
    pub cell_target_e: [f64; RBA_CELLS],
    /// `36 x 4` cell noise floor `[RBA_CELLS]`.
    pub cell_noise_e: [f64; RBA_CELLS],
    /// `36 x 4` cell frame counts `[RBA_CELLS]`.
    pub cell_counts: [f64; RBA_CELLS],
    /// Global target ERB band total energy `[36]` for 1D `SpecOT`.
    pub erb_pow_tgt: [f64; N_ERB_BANDS],
    /// Global target normalized `64 x 32` `TF-Sinkhorn` mass grid (`len = 2048`).
    pub tf_tgt_grid: Vec<f64>,
    /// Precomputed `OT(q, q)` self-transport scalar for debiased `TF-Sinkhorn`.
    pub tf_ot_qq: Option<f64>,
    /// Whether stereo metrics are enabled (`L != R` / dual-channel capture).
    pub is_stereo: bool,
    /// Total target global power floor `sig_len * floor`.
    pub active_rms_sq: f64,
    /// Effective external + quiet-burst measured noise floor variance.
    pub eff_external_noise_sq: f64,
    /// Whether an external measured noise floor was supplied (`eff_external_noise_sq > 0.0`).
    pub has_external_noise: bool,
    /// Unit-matched squared repeatability deadband floors $\phi_{\mathrm{ex}}$ for all `12` domains.
    pub floors: RepeatabilityDomainFloors,
    /// Spin-2D cross-band lag smoothed flux target `st[b * 3 + (lag - 1)]` in `dB`.
    pub spin_flux_tgt: Vec<f64>,
    /// Max `m_phys` across bands.
    pub max_m_phys: usize,
}

impl UattLossCache {
    /// Builds [`UattLossCache`] for `(dry_guide, target_l, target_r)` matching `bank` and
    /// optional empirical `R = 3` [`RepeatabilityBaseline`] (`None` -> deterministic `R = 1`).
    pub fn build(
        bank: &MinPhaseErbletBank,
        reg_bank: &RegisterBank,
        guide: &DryGuide,
        target_lr: (&[f64], &[f64]),
        external_noise_sq: f64,
        is_stereo: bool,
        repeatability: Option<&RepeatabilityBaseline>,
    ) -> Result<Self, TrainError> {
        Self::build_with_slow_mod_cutoff(
            bank,
            reg_bank,
            guide,
            target_lr,
            external_noise_sq,
            is_stereo,
            repeatability,
            None,
        )
    }

    /// Builds [`UattLossCache`] with an explicit optional slow-modulation high-pass cutoff (`Hz`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_slow_mod_cutoff(
        bank: &MinPhaseErbletBank,
        reg_bank: &RegisterBank,
        guide: &DryGuide,
        target_lr: (&[f64], &[f64]),
        external_noise_sq: f64,
        is_stereo: bool,
        repeatability: Option<&RepeatabilityBaseline>,
        mask_slow_modulation_below_hz: Option<f64>,
    ) -> Result<Self, TrainError> {
        let (target_l, target_r) = target_lr;
        let sig_len = bank.sig_len;
        let half = bank.n_fft / 2 + 1;
        let mut ws = ErbletWorkspace::new(bank);
        let mut out = ErbletStereoOutputs::new(bank);
        bank.forward_stereo(target_l, target_r, &mut ws, &mut out)?;

        let e_sum = target_l.iter().map(|&v| v * v).sum::<f64>()
            + target_r.iter().map(|&v| v * v).sum::<f64>();
        let active_rms_sq = (e_sum / ((2 * sig_len).max(1) as f64)).max(1.0e-18);
        let det_rep;
        let rep = match repeatability {
            Some(r) => r,
            None => {
                det_rep = RepeatabilityBaseline::deterministic(
                    active_rms_sq.sqrt(),
                    bank.sample_rate_hz,
                    external_noise_sq,
                );
                &det_rep
            }
        };
        let eff_external_noise_sq = external_noise_sq
            .max(0.0)
            .max(rep.quiet_noise_floor_sq.max(0.0));
        let base_floor = (active_rms_sq * ACTIVE_FLOOR_REL_SQ)
            .max(eff_external_noise_sq)
            .max(1.0e-18);
        let glob_bin_noise = base_floor * (bank.n_fft as f64);

        let mut glob_pow_tgt = vec![0.0_f64; half];
        for k in 0..half {
            let pl = out.spec_l_re[k] * out.spec_l_re[k] + out.spec_l_im[k] * out.spec_l_im[k];
            let pr = out.spec_r_re[k] * out.spec_r_re[k] + out.spec_r_im[k] * out.spec_r_im[k];
            glob_pow_tgt[k] = 0.5 * (pl + pr);
        }

        // Empirical macro-region coherence `gamma_r^2` and smooth C1 ramp over `[0.15, 0.25]`.
        let reg_gamma_sq: [f64; 3] = core::array::from_fn(|r| {
            let sig = rep.reg_rep_sig_e[r];
            let diff = rep.reg_rep_diff_e[r];
            if !sig.is_finite() || !diff.is_finite() {
                0.0
            } else if sig > 1.0e-18 {
                (1.0 - 0.5 * diff.max(0.0) / sig).clamp(0.0, 1.0)
            } else if diff > 0.0
                || !rep.mean_gamma_phase.is_finite()
                || rep.mean_gamma_phase <= COHERENCE_RAMP_LO
            {
                0.0
            } else {
                rep.mean_gamma_phase.clamp(0.0, 1.0)
            }
        });
        let reg_coh_ramp = reg_gamma_sq.map(smooth_coherence_ramp);
        let reg_coh_weight: [f64; 3] = core::array::from_fn(|r| reg_gamma_sq[r] * reg_coh_ramp[r]);

        let mut glob_coh = vec![0.0_f64; half];
        let mut glob_inband_bins = Vec::new();
        let mut glob_inband_region = Vec::new();
        let mut glob_region_sig = [0.0_f64; 3];
        let mut glob_region_bins = [0_usize; 3];
        let mut glob_oob_bins = Vec::new();
        let mut aud_tot_sig = 0.0_f64;
        let df = bank.sample_rate_hz / (bank.n_fft as f64);
        let f_hi = 20_000.0_f64.min(0.49 * bank.sample_rate_hz);

        for k in 1..(half - 1) {
            let f = (k as f64) * df;
            if f < 20.0 || f > f_hi {
                glob_oob_bins.push(k);
            } else {
                let r = if f < 250.0 {
                    0
                } else if f < 2_500.0 {
                    1
                } else {
                    2
                };
                // Accumulate total audible target energy unconditionally across coherent and
                // incoherent regions so `glob_oob_scale` never collapses when `coh == 0`.
                aud_tot_sig += glob_pow_tgt[k];
                let coh = if glob_pow_tgt[k] > glob_bin_noise {
                    reg_coh_weight[r]
                } else {
                    0.0
                };
                glob_coh[k] = coh;
                if coh > 0.0 {
                    glob_inband_bins.push(k);
                    glob_inband_region.push(r);
                    glob_region_sig[r] += glob_pow_tgt[k];
                    glob_region_bins[r] += 1;
                }
            }
        }
        let reg_rep_noise_e: [f64; 3] = core::array::from_fn(|r| {
            let sig = rep.reg_rep_sig_e[r];
            let diff = rep.reg_rep_diff_e[r];
            if diff > 0.0 && sig > 1.0e-18 && glob_region_sig[r] > 0.0 {
                PLUS_ONE_DB_SAFETY_LINEAR * (diff / sig) * glob_region_sig[r]
            } else {
                0.0
            }
        });

        // Harmonic 12 Hz groups (`> -30 dB` relative to peak group power per Domain 2a spec).
        let n_grp = narrowband_group_count(bank.sample_rate_hz).max(1);
        let mut raw_groups = Vec::with_capacity(n_grp);
        let step_hz = (f_hi - 20.0).max(12.0) / (n_grp as f64);
        let mut peak_pt_g = 0.0_f64;
        for g in 0..n_grp {
            let f0 = 20.0 + (g as f64) * step_hz;
            let f1 = 20.0 + ((g + 1) as f64) * step_hz;
            let k0 = ((f0 / df).ceil() as usize).clamp(1, half - 1);
            let k1 = ((f1 / df).ceil() as usize).clamp(k0, half);
            if k0 < k1 {
                let pt_g: f64 = glob_pow_tgt[k0..k1].iter().sum();
                let ng = glob_bin_noise * ((k1 - k0) as f64);
                let w_s = if pt_g > ng {
                    (pt_g - ng) / (pt_g + 1.0e-18)
                } else {
                    0.0
                };
                if w_s > 0.05 {
                    peak_pt_g = peak_pt_g.max(pt_g);
                    raw_groups.push((k0, k1, pt_g, w_s));
                }
            }
        }
        let mut harm_groups: Vec<(usize, usize, f64, f64)> = raw_groups
            .iter()
            .copied()
            .filter(|&(_, _, pt_g, _)| pt_g >= 1.0e-3 * peak_pt_g)
            .collect();
        if harm_groups.is_empty() {
            harm_groups = raw_groups;
        }

        // Active mask & sample zones.
        let mut raw_mask = guide.active_sample_mask(sig_len);
        let act_sum: f64 = raw_mask.iter().sum();
        if act_sum < 4.0 {
            raw_mask.fill(1.0);
        }
        let sample_zone: Vec<usize> = (0..sig_len).map(|i| guide.at_sample(i).1).collect();
        let z3_vals: Vec<f64> = (0..sig_len)
            .filter(|&i| sample_zone[i] == 3)
            .map(|i| 0.5 * (target_l[i] * target_l[i] + target_r[i] * target_r[i]))
            .collect();
        let has_zone3 = z3_vals.len() >= 8;
        let zone3_crest_tgt = if has_zone3 {
            soft_crest_from_pows(&z3_vals)
        } else {
            0.0
        };

        // 5-View target skews on Mid waveform.
        let mut mid_tgt = vec![0.0_f64; sig_len];
        let mut mid_re = vec![0.0_f64; half];
        let mut mid_im = vec![0.0_f64; half];
        for i in 0..sig_len {
            mid_tgt[i] = 0.5 * (target_l[i] + target_r[i]);
        }
        for k in 0..half {
            mid_re[k] = 0.5 * (out.spec_l_re[k] + out.spec_r_re[k]);
            mid_im[k] = 0.5 * (out.spec_l_im[k] + out.spec_r_im[k]);
        }
        let mut reg_ws = RegisterWorkspace::new(reg_bank);
        let (tgt_skew_amp, tgt_skew_slope) = compute_5view_skews(
            reg_bank,
            &bank.plan_global,
            &mid_tgt,
            &mid_re,
            &mid_im,
            &raw_mask,
            &mut reg_ws,
        )?;
        let mean_gamma = if rep.mean_gamma_phase.is_finite() {
            rep.mean_gamma_phase.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let skew_gate = (1.0 - mean_gamma).max(0.05);

        // Per-band caches + 36x4 cells.
        let mut bands = Vec::with_capacity(bank.bands.len());
        let mut band_frame_zone = Vec::with_capacity(bank.bands.len());
        let mut band_frame_mask = Vec::with_capacity(bank.bands.len());
        let mut cell_target_e = [0.0_f64; RBA_CELLS];
        let mut cell_noise_e = [0.0_f64; RBA_CELLS];
        let mut cell_counts = [0.0_f64; RBA_CELLS];
        let mut erb_pow_tgt = [0.0_f64; N_ERB_BANDS];
        let mut max_m_phys = 0_usize;

        for (b_idx, b) in bank.bands.iter().enumerate() {
            let mp = b.m_phys;
            max_m_phys = max_m_phys.max(mp);
            let samp_per_fr = (bank.n_fft as f64) / (b.m_time as f64);
            let band_floor = base_floor * samp_per_fr;

            let (tlr, tli) = (&out.bands_l_re[b_idx], &out.bands_l_im[b_idx]);
            let (trr, tri) = (&out.bands_r_re[b_idx], &out.bands_r_im[b_idx]);

            let mut pow_tgt = vec![0.0_f64; mp];
            let mut log_pow_tgt = vec![0.0_f64; mp];
            let mut ild_tgt = vec![0.0_f64; mp];
            let mut f_zone = vec![0_usize; mp];
            let mut f_mask = vec![0.0_f64; mp];

            let mut e_band = 0.0_f64;
            let (mut cr_s, mut ci_s, mut pl_s, mut pr_s) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

            for m in 0..mp {
                let samp = (((m as f64) + 0.5) * samp_per_fr) as usize;
                let z = guide.at_sample(samp.min(sig_len - 1)).1;
                f_zone[m] = z;
                f_mask[m] = if z >= 1 { 1.0 } else { 0.0 };

                let ptl = tlr[m] * tlr[m] + tli[m] * tli[m];
                let ptr = trr[m] * trr[m] + tri[m] * tri[m];
                let pt = 0.5 * (ptl + ptr);
                pow_tgt[m] = pt;
                log_pow_tgt[m] = (pt + band_floor).ln();
                ild_tgt[m] = ((ptl + band_floor) / (ptr + band_floor)).ln();
                e_band += pt;

                let cell = b_idx * N_ZONES + z;
                cell_target_e[cell] += pt;
                cell_noise_e[cell] += band_floor;
                cell_counts[cell] += 1.0;

                cr_s += tlr[m] * trr[m] + tli[m] * tri[m];
                ci_s += tli[m] * trr[m] - tlr[m] * tri[m];
                pl_s += ptl;
                pr_s += ptr;
            }
            let blk_len =
                ((0.032 * b.fs_band_hz).round() as usize).clamp(1, mp.saturating_sub(1).max(1));
            let mut if_phasor_tgt = Vec::new();
            let mut m_start = 1_usize;
            while m_start < mp {
                let m_end = (m_start + blk_len).min(mp);
                let (mut br, mut bi, mut p_sum, mut cnt) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                for m in m_start..m_end {
                    let p_pair = 0.5 * (pow_tgt[m] + pow_tgt[m - 1]);
                    if f_zone[m] >= 1 && f_zone[m - 1] >= 1 && p_pair > 16.0 * band_floor {
                        br += tlr[m] * tlr[m - 1]
                            + tli[m] * tli[m - 1]
                            + trr[m] * trr[m - 1]
                            + tri[m] * tri[m - 1];
                        bi += tli[m] * tlr[m - 1] - tlr[m] * tli[m - 1] + tri[m] * trr[m - 1]
                            - trr[m] * tri[m - 1];
                        p_sum += p_pair;
                        cnt += 1.0;
                    }
                }
                if cnt > 0.0 {
                    let eps = cnt * band_floor;
                    let norm = (br * br + bi * bi + eps * eps).sqrt();
                    let w_blk = p_sum * (p_sum / (p_sum + eps));
                    if_phasor_tgt.push((br / norm, bi / norm, w_blk));
                } else {
                    if_phasor_tgt.push((1.0, 0.0, 0.0));
                }
                m_start = m_end;
            }
            if f_mask.iter().sum::<f64>() < 4.0 {
                f_mask.fill(1.0);
            }
            for m in 0..mp {
                f_mask[m] *= pow_tgt[m] / (pow_tgt[m] + 100.0 * band_floor);
            }
            for z in 0..N_ZONES {
                let c = b_idx * N_ZONES + z;
                if cell_counts[c] > 0.0 {
                    cell_target_e[c] /= cell_counts[c];
                    cell_noise_e[c] /= cell_counts[c];
                }
            }
            erb_pow_tgt[b_idx] = e_band;

            let band_n = band_floor * (mp as f64);
            let w_snr = if e_band > band_n {
                ((e_band - band_n) / (e_band + 1.0e-18)).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let mod_plan = BispectrumBandPlan::new(mp, b.fs_band_hz, 25.0)?;
            let mut mod_ws = PairedFftWorkspace::new(mod_plan.n_fft);
            let mod_half = mod_plan.n_fft / 2 + 1;
            let mut m_re = vec![0.0_f64; mod_half];
            let mut m_im = vec![0.0_f64; mod_half];
            let mod_env_floor =
                band_floor.max(1.0e-4 * ((e_band / (mp.max(1) as f64)) + band_floor));
            let env_db: Vec<f64> = pow_tgt
                .iter()
                .map(|&p| 10.0 * (p + mod_env_floor).log10())
                .collect();
            let mod_wsum =
                mod_plan.forward_spectrum(&env_db, &f_mask, &mut mod_ws, &mut m_re, &mut m_im);
            let mod_norm = 2.0 / mod_wsum.max(1.0e-12);

            let df_m = b.fs_band_hz.max(1.0) / (mod_plan.n_fft as f64);
            let k_mod_max = ((150.0 / df_m).floor() as usize).clamp(1, mod_half - 1);
            let mut mod_mag_tgt = Vec::with_capacity(k_mod_max);
            for k in 1..=k_mod_max {
                mod_mag_tgt
                    .push(mod_norm * (m_re[k] * m_re[k] + m_im[k] * m_im[k] + 1.0e-6).sqrt());
            }
            let mut bisp_tgt = vec![0.0_f64; mod_plan.k_lim];
            if mod_plan.k_lim > 0 {
                mod_plan.diagonal_bispectrum(&m_re, &m_im, &mut bisp_tgt);
            }

            let denom_coh = ((pl_s + band_floor) * (pr_s + band_floor)).sqrt();
            let stereo_coh_tgt = (cr_s / denom_coh, ci_s / denom_coh);

            bands.push(BandTargetCache {
                pow_tgt,
                log_pow_tgt,
                band_floor,
                w_snr,
                mod_plan,
                mod_df_hz: df_m,
                k_mod_max,
                mod_mag_tgt,
                bisp_tgt,
                if_phasor_tgt,
                stereo_coh_tgt,
                ild_tgt,
                mean_pow_tgt: (e_band / (mp.max(1) as f64)) + band_floor,
            });
            band_frame_zone.push(f_zone);
            band_frame_mask.push(f_mask);
        }

        let glob_peak_band = erb_pow_tgt
            .iter()
            .copied()
            .fold(0.0_f64, f64::max)
            .max(1.0e-18);
        for (b_idx, bc) in bands.iter_mut().enumerate() {
            let e_b = erb_pow_tgt[b_idx];
            bc.w_snr *= e_b / (e_b + 1.0e-4 * glob_peak_band);
        }

        // Precompute target Spin-2D cross-band antisymmetric lag smoothed flux in dB for b in 0..nb-1, lag in 1..=3.
        let nb = bands.len();
        let spin_floor = (1.0e-3
            * (bands.iter().map(|b| b.mean_pow_tgt).sum::<f64>() / (nb.max(1) as f64)))
            .max(1.0e-18);
        let db_scale = 10.0 / core::f64::consts::LN_10;
        let mut s_tgt: Vec<Vec<f64>> = Vec::with_capacity(nb);
        for (b_idx, bc) in bands.iter().enumerate() {
            let mp = bc.pow_tgt.len();
            let zones = &band_frame_zone[b_idx];
            let mut s_b = vec![0.0_f64; mp];
            let (mut sum_db, mut cnt_db) = (0.0_f64, 0_usize);
            for m in 0..mp {
                if zones[m] >= 1 {
                    let db = db_scale * (bc.pow_tgt[m] + spin_floor).max(1.0e-18).ln();
                    s_b[m] = db;
                    sum_db += db;
                    cnt_db += 1;
                }
            }
            if cnt_db > 0 {
                let mean_db = sum_db / (cnt_db as f64);
                for m in 0..mp {
                    if zones[m] >= 1 {
                        s_b[m] -= mean_db;
                    }
                }
            }
            s_tgt.push(s_b);
        }
        let mut spin_flux_tgt = vec![0.0_f64; nb.saturating_sub(1) * 3];
        for b_idx in 0..nb.saturating_sub(1) {
            let mp = bands[b_idx]
                .pow_tgt
                .len()
                .min(bands[b_idx + 1].pow_tgt.len());
            let za = &band_frame_zone[b_idx];
            let zb = &band_frame_zone[b_idx + 1];
            for lag in 1..=3 {
                if mp <= lag {
                    continue;
                }
                let (mut flux_sum, mut act_cnt) = (0.0_f64, 0.0_f64);
                for m in lag..mp {
                    if za[m] >= 1 && za[m - lag] >= 1 && zb[m] >= 1 && zb[m - lag] >= 1 {
                        flux_sum += s_tgt[b_idx][m] * s_tgt[b_idx + 1][m - lag]
                            - s_tgt[b_idx][m - lag] * s_tgt[b_idx + 1][m];
                        act_cnt += 1.0;
                    }
                }
                if act_cnt >= 4.0 {
                    let ft = flux_sum / act_cnt;
                    spin_flux_tgt[b_idx * 3 + (lag - 1)] = ft / (ft * ft + 1.0).powf(0.25);
                }
            }
        }

        let mut tf_tgt_grid = vec![0.0_f64; TF_SINKHORN_CELLS];
        if bands.len() == N_ERB_BANDS {
            let refs: Vec<&[f64]> = bands.iter().map(|b| b.pow_tgt.as_slice()).collect();
            let mp_vec: Vec<usize> = bank.bands.iter().map(|b| b.m_phys).collect();
            downsample_erblet_to_tf64x32(&refs, &mp_vec, &mut tf_tgt_grid)?;
        }

        let n_oob_f = glob_oob_bins.len().max(1) as f64;
        let glob_oob_scale = (1.0e-3 * aud_tot_sig / n_oob_f)
            .max(glob_bin_noise)
            .max(1.0e-18);

        // Domain 8 audible stopband Zwicker masking guard for unexcited `20 Hz..f_hi` bins.
        let mut erb_p_fft = [0.0_f64; N_ERB_BANDS];
        for (b_idx, dst) in erb_p_fft.iter_mut().enumerate().take(nb) {
            *dst = erb_pow_tgt[b_idx] * (bank.n_fft as f64) * 0.5;
        }
        let mut aud_peak = 0.0_f64;
        let mut stop_candidates = Vec::new();
        for k in 1..(half - 1) {
            let f = (k as f64) * df;
            if f >= 20.0 && f <= f_hi {
                let pt = glob_pow_tgt[k];
                if pt > aud_peak {
                    aud_peak = pt;
                }
                if glob_coh[k] <= 0.15 {
                    stop_candidates.push((k, f, pt));
                }
            }
        }
        let abs_mask_floor = (aud_peak * 3.162_277_660_168_379_e-8).max(glob_bin_noise);
        let stop_cnt = stop_candidates.len().max(1) as f64;
        let stop_scale = (1.0e-4 * aud_tot_sig / stop_cnt)
            .max(glob_bin_noise)
            .max(1.0e-18);
        let ext_noise_bin = if eff_external_noise_sq > 0.0 {
            glob_bin_noise
        } else {
            0.0
        };
        let mut glob_stopband_bins = Vec::with_capacity(stop_candidates.len());
        for (k, f, pt) in stop_candidates {
            let eg = hz_to_erb(f);
            let mut mask_p = abs_mask_floor;
            let bw_erb = 24.7 * (0.00437 * f + 1.0);
            let bin_frac = (df / bw_erb).min(1.0);
            for b_idx in 0..nb {
                let dz = eg - bank.bands[b_idx].erb_center;
                let spread_db = if dz >= 0.0 { -10.0 * dz } else { 27.0 * dz };
                if spread_db > -65.0 {
                    mask_p +=
                        erb_p_fft[b_idx] * bin_frac * 10.0_f64.powf((spread_db - 18.0) / 10.0);
                }
            }
            let thr = (pt + mask_p + ext_noise_bin)
                .max(glob_bin_noise)
                .max(1.0e-18);
            let norm = (thr + stop_scale).max(1.0e-18);
            glob_stopband_bins.push((k, thr, norm));
        }

        let cutoff_hz = mask_slow_modulation_below_hz
            .filter(|f| f.is_finite() && *f > 0.0)
            .unwrap_or(0.0);
        let mut cache = Self {
            sig_len,
            sample_rate_hz: bank.sample_rate_hz,
            mask_slow_modulation_below_hz: cutoff_hz,
            glob_pow_tgt,
            glob_spec_l_re: out.spec_l_re,
            glob_spec_l_im: out.spec_l_im,
            glob_spec_r_re: out.spec_r_re,
            glob_spec_r_im: out.spec_r_im,
            glob_coh,
            glob_inband_bins,
            glob_inband_region,
            glob_region_sig,
            glob_region_bins,
            reg_coh_weight,
            reg_coh_ramp,
            reg_rep_noise_e,
            glob_oob_bins,
            glob_stopband_bins,
            glob_oob_scale,
            glob_bin_noise,
            harm_groups,
            tgt_skew_amp,
            tgt_skew_slope,
            skew_gate,
            active_mask: raw_mask,
            sample_zone,
            zone3_crest_tgt,
            has_zone3,
            bands,
            band_frame_zone,
            band_frame_mask,
            cell_target_e,
            cell_noise_e,
            cell_counts,
            erb_pow_tgt,
            tf_tgt_grid,
            tf_ot_qq: None,
            is_stereo,
            active_rms_sq,
            eff_external_noise_sq,
            has_external_noise: eff_external_noise_sq > 0.0,
            floors: RepeatabilityDomainFloors::zero(),
            spin_flux_tgt,
            max_m_phys,
        };
        cache.floors = RepeatabilityDomainFloors::from_baseline_and_cache(rep, &cache);
        Ok(cache)
    }

    /// Returns the un-warmed signal duration in seconds (`sig_len / sample_rate_hz`).
    #[inline]
    #[must_use]
    pub fn duration_sec(&self) -> f64 {
        if self.sample_rate_hz.is_finite() && self.sample_rate_hz > 0.0 {
            (self.sig_len as f64) / self.sample_rate_hz
        } else {
            0.0
        }
    }

    /// Returns `true` when modulation FFT bin `k >= 1` of band `bc` passes any configured
    /// slow-modulation cutoff (`k * mod_df_hz >= mask_slow_modulation_below_hz`).
    #[inline]
    #[must_use]
    pub fn mod_bin_active(&self, bc: &BandTargetCache, k: usize) -> bool {
        self.mask_slow_modulation_below_hz <= 0.0
            || (k as f64) * bc.mod_df_hz >= self.mask_slow_modulation_below_hz
    }

    /// Returns the count of active modulation FFT bins `1..=bc.k_mod_max`.
    #[inline]
    #[must_use]
    pub fn active_mod_bin_count(&self, bc: &BandTargetCache) -> usize {
        if self.mask_slow_modulation_below_hz <= 0.0 {
            bc.k_mod_max
        } else {
            (1..=bc.k_mod_max)
                .filter(|&k| self.mod_bin_active(bc, k))
                .count()
        }
    }

    /// Returns the active dual-domain mask `[bool; N_DUAL_DOMAINS]` for this target cache.
    #[must_use]
    pub fn active_domain_mask(&self) -> [bool; N_DUAL_DOMAINS] {
        let has_bands_snr = self.bands.iter().any(|b| b.w_snr > 0.0);
        let has_mod_am = self.sig_len >= 2_048
            && self
                .bands
                .iter()
                .any(|b| b.w_snr > 0.0 && self.active_mod_bin_count(b) > 0);
        let has_bisp = self.mask_slow_modulation_below_hz <= 0.0
            && self.duration_sec() >= MACRO_SLOW_MOD_MIN_DURATION_SEC
            && self
                .bands
                .iter()
                .any(|b| b.w_snr > 0.0 && b.mod_plan.k_lim > 0);
        let mut mask = [false; N_DUAL_DOMAINS];
        mask[UattDualDomain::PhaseLock as usize] = !self.glob_inband_bins.is_empty();
        mask[UattDualDomain::LtasErb as usize] = true;
        mask[UattDualDomain::HarmFine as usize] = !self.harm_groups.is_empty();
        mask[UattDualDomain::Skew5View as usize] = self.sig_len >= 4;
        mask[UattDualDomain::DynEnv as usize] = true;
        mask[UattDualDomain::ModAm as usize] = has_mod_am;
        mask[UattDualDomain::Bispectrum as usize] = has_bisp;
        mask[UattDualDomain::FmSpin as usize] = has_bands_snr;
        mask[UattDualDomain::Stereo as usize] = self.is_stereo;
        mask[UattDualDomain::EnvOt as usize] = true;
        mask[UattDualDomain::Oob as usize] =
            !self.glob_oob_bins.is_empty() || !self.glob_stopband_bins.is_empty();
        mask[UattDualDomain::Rba as usize] = true;
        mask
    }

    /// Computes thermal-hiss excess threshold for a normalized noise fraction.
    #[inline]
    #[must_use]
    pub fn cell_excess_tol(&self, noise_val: f64) -> f64 {
        if !self.has_external_noise || !noise_val.is_finite() || noise_val <= 1.0e-3 {
            0.0
        } else {
            noise_val
        }
    }
}

/// Computes $C^\infty$ `logsumexp` soft peak-to-mean crest ratio in natural log power.
#[must_use]
pub fn soft_crest_from_pows(pows: &[f64]) -> f64 {
    if pows.is_empty() {
        return 0.0;
    }
    let eps = 1.0e-12_f64;
    let alpha = 4.0_f64;
    let mut mx = f64::NEG_INFINITY;
    let mut mean_p = 0.0_f64;
    for &p in pows {
        let lp = (p + eps).ln();
        if lp > mx {
            mx = lp;
        }
        mean_p += p;
    }
    mean_p = (mean_p / (pows.len() as f64)) + eps;
    let sum_exp: f64 = pows
        .iter()
        .map(|&p| (alpha * ((p + eps).ln() - mx)).exp())
        .sum();
    let soft_max_ln = mx + (sum_exp / (pows.len() as f64)).ln() / alpha;
    soft_max_ln - mean_p.ln()
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use super::*;

    #[test]
    fn test_coherence_ramp_and_incoherent_rotary_cache_invariants() {
        assert_eq!(smooth_coherence_ramp(0.0), 0.0);
        assert_eq!(smooth_coherence_ramp(0.15), 0.0);
        assert_eq!(smooth_coherence_ramp(f64::NAN), 0.0);
        assert!((smooth_coherence_ramp(0.20) - 0.5).abs() < 1.0e-12);
        assert_eq!(smooth_coherence_ramp(0.25), 1.0);
        assert_eq!(smooth_coherence_ramp(1.0), 1.0);

        let n = 2_048_usize;
        let sr = 48_000.0_f64;
        let dry: Vec<f64> = (0..n)
            .map(|i| 0.35 * (2.0 * PI * 320.0 * (i as f64) / sr).sin())
            .collect();
        let tl = dry.clone();
        let tr: Vec<f64> = (0..n)
            .map(|i| 0.35 * (2.0 * PI * 320.0 * (i as f64) / sr + 2.13).sin())
            .collect();
        let bank = MinPhaseErbletBank::new(n, sr).unwrap();
        let reg_bank = RegisterBank::new(n, bank.n_fft, sr).unwrap();
        let guide = DryGuide::new(&dry, sr);

        let det_cache =
            UattLossCache::build(&bank, &reg_bank, &guide, (&tl, &tr), 0.0, true, None).unwrap();
        assert!(!det_cache.glob_inband_bins.is_empty());
        assert!((det_cache.skew_gate - 0.05).abs() < 1.0e-12);
        assert_eq!(det_cache.floors.f_sq, [0.0; N_DUAL_DOMAINS]);

        // Incoherent free-running stereo rotary (`reg_rep_diff_e = 2 * reg_rep_sig_e`):
        // must disable `glob_inband_bins`, set `skew_gate = 1.0`, and preserve `glob_oob_scale`!
        let mut rot_rep = RepeatabilityBaseline::deterministic(0.25, sr, 0.0);
        rot_rep.reg_rep_sig_e = [1.0, 1.0, 1.0];
        rot_rep.reg_rep_diff_e = [2.0, 2.0, 2.0];
        rot_rep.mean_gamma_phase = 0.0;
        let rot_cache = UattLossCache::build(
            &bank,
            &reg_bank,
            &guide,
            (&tl, &tr),
            0.0,
            true,
            Some(&rot_rep),
        )
        .unwrap();
        assert!(rot_cache.glob_inband_bins.is_empty());
        assert!((rot_cache.skew_gate - 1.0).abs() < 1.0e-12);
        assert!(
            (rot_cache.glob_oob_scale - det_cache.glob_oob_scale).abs()
                <= 1.0e-12 * det_cache.glob_oob_scale.max(1.0),
            "glob_oob_scale collapsed on incoherent rotary: rot={} vs det={}",
            rot_cache.glob_oob_scale,
            det_cache.glob_oob_scale
        );
        let mask = rot_cache.active_domain_mask();
        assert!(!mask[UattDualDomain::PhaseLock as usize]);
        assert!(mask[UattDualDomain::Stereo as usize]);
        assert!(mask[UattDualDomain::LtasErb as usize]);
    }
}
