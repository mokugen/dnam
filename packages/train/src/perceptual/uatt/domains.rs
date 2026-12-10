//! `8-Domain UATT` orthogonal perceptual feature extraction over the shared Paired Real-FFT
//! and Minimum-Phase 36-Band ERBlet Tight Frame (`ref[qual.uatt.eight-domains]`).

mod phase_artifacts;

use core::f64::consts::PI;

use crate::error::TrainError;
use crate::losses::fft::{Radix2FftPlan, build_hann_window};
use crate::perceptual::erblet::{ErbletStereoOutputs, MinPhaseErbletBank, N_ERB_BANDS};
use crate::perceptual::registers::{
    N_REGISTERS, RegisterBank, RegisterWorkspace, compute_5view_skews,
};
use crate::perceptual::uatt::repeatability::{
    DryGuide, PLUS_ONE_DB_SAFETY_LINEAR, RepeatabilityBaseline, TargetBroadbandPowerGrid,
};
pub(crate) use phase_artifacts::aggregate_domain_metrics;
use phase_artifacts::{compute_spin_2d_db, eval_global_phase_and_oob};

const N_MOD: usize = 12;
const MOD_EDGES_HZ: [f64; N_MOD + 1] = [
    0.75, 1.5, 2.5, 4.0, 5.5, 8.0, 11.5, 16.0, 24.0, 36.0, 54.0, 85.0, 150.0,
];
const NARROWBAND_GROUP_HZ: f64 = 12.0;

/// Returns the number of ~12 Hz narrowband groups across `[20 Hz, min(20_000 Hz, 0.5 * fs)]`.
#[inline]
#[must_use]
pub fn narrowband_group_count(sample_rate_hz: f64) -> usize {
    let f_top = 20_000.0_f64.min(0.5 * sample_rate_hz);
    ((f_top - 20.0).max(12.0) / NARROWBAND_GROUP_HZ).ceil() as usize
}

/// Complete `f64` 8-Domain UATT perceptual evaluation metrics (`ref[qual.uatt.eight-domains]`).
#[derive(Clone, Debug, PartialEq)]
pub struct UattDomainMetrics {
    /// Domain 1a: Global 36-ERB max deviation in dB (`LTAS_max`).
    pub tone_ltas_db: f64,
    /// Domain 1b: Worst input-level `L_in` Zone RMS deviation in dB.
    pub tone_zmax_db: f64,
    /// Domain 1b: Per-zone (`Zone 0..3`) ERB RMS deviations in dB.
    pub tone_zones: [f64; 4],
    /// Domain 1: Center frequency in Hz of the ERB band with largest `LTAS` error.
    pub worst_erb_hz: f64,
    /// Domain 2a: Two-sided narrowband harmonic fine-structure RMS error in dB.
    pub harm_fine_db: f64,
    /// Domain 2b: Worst `5-View` repeatability-guarded signed amplitude skewness excess.
    pub skew_amp_err: f64,
    /// Domain 2b: Worst `5-View` repeatability-guarded signed slope skewness excess.
    pub skew_slope_err: f64,
    /// Domain 3a: Native ERBlet log-envelope RMS excess in dB (`Dyn_env`).
    pub dyn_env_db: f64,
    /// Domain 3b: Zone-3 `99.9%` peak crest factor error in dB (`Crest_err`).
    pub crest_err_db: f64,
    /// Domain 4a: `0.75..16 Hz` slow transfer modulation error in dB (`AM_Slow`).
    pub am_slow_db: f64,
    /// Domain 4b: `16..150 Hz` roughness / fuzz sputter modulation error in dB (`AM_Rough`).
    pub am_rough_db: f64,
    /// Domain 4c: Macro modulation Phase-Invariant Diagonal Bispectrum metric (`AM_SkewBisp`).
    pub am_skew_bisp: f64,
    /// Domain 5a: `1..16 Hz` vibrato modulation depth error in cents (`FM_Vib`).
    pub fm_vib_cents: f64,
    /// Domain 5b: Static energy-weighted pitch detune error in cents (`FM_Detune`).
    pub fm_detune_cents: f64,
    /// Domain 5c: Antisymmetric cross-band temporal sweep flux error (`Spin ±`).
    pub spin_2d_db: f64,
    /// Domain 6a: Global `25 ms` inter-channel coherence error (`IC`).
    pub stereo_ic_err: f64,
    /// Domain 6b: Zone-0 decay-tail `IC` error (`Tail_IC`).
    pub stereo_tail_ic_err: f64,
    /// Domain 6c: Signed complex cross-coherence `IPD/ITD` error.
    pub stereo_ipd_err: f64,
    /// Domain 6d: Active-frame static `ILD` error in dB.
    pub stereo_ild_stat_db: f64,
    /// Domain 6e: `0.75..32 Hz` dynamic `ILD` modulation error in dB.
    pub stereo_ild_mod_db: f64,
    /// Domain 7: Coherence-gated (`coh_r > 0.15`) waveform `PhaseLock_dB` (`-120.0` if incoherent).
    pub phase_lock_db: f64,
    /// Domain 7 per-macro-region `[20..250, 250..2500, 2500..20000] Hz` phase error in dB.
    pub macro_phase_lock_db: [f64; 3],
    /// Domain 8a: Subsonic (`< 20 Hz`) excess in dB.
    pub subsonic_db: f64,
    /// Domain 8b: Max Zwicker-masked in-band aliasing excess in dB.
    pub alias_zwicker_db: f64,
    /// Domain 8b: Peak Zwicker aliasing frequency in Hz (`0.0` when zero excess).
    pub alias_peak_hz: f64,
    /// Domain 8c: Ultrasonic (`> 20 kHz`) excess in dB.
    pub ultrasonic_db: f64,
    /// Per-ERB band model power (for `DNPR` 32-band projection).
    pub model_erb_power: [f64; N_ERB_BANDS],
    /// Per-ERB band target power (for `DNPR` 32-band projection).
    pub target_erb_power: [f64; N_ERB_BANDS],
}

impl Default for UattDomainMetrics {
    fn default() -> Self {
        Self {
            tone_ltas_db: 0.0,
            tone_zmax_db: 0.0,
            tone_zones: [0.0; 4],
            worst_erb_hz: 0.0,
            harm_fine_db: 0.0,
            skew_amp_err: 0.0,
            skew_slope_err: 0.0,
            dyn_env_db: 0.0,
            crest_err_db: 0.0,
            am_slow_db: 0.0,
            am_rough_db: 0.0,
            am_skew_bisp: 0.0,
            fm_vib_cents: 0.0,
            fm_detune_cents: 0.0,
            spin_2d_db: 0.0,
            stereo_ic_err: 0.0,
            stereo_tail_ic_err: 0.0,
            stereo_ipd_err: 0.0,
            stereo_ild_stat_db: 0.0,
            stereo_ild_mod_db: 0.0,
            phase_lock_db: -120.0,
            macro_phase_lock_db: [-120.0; 3],
            subsonic_db: 0.0,
            alias_zwicker_db: 0.0,
            alias_peak_hz: 0.0,
            ultrasonic_db: 0.0,
            model_erb_power: [0.0; N_ERB_BANDS],
            target_erb_power: [0.0; N_ERB_BANDS],
        }
    }
}

/// Raw unaggregated per-pair measurements used for both `R = 3` calibration and final scoring.
pub(crate) struct RawPairMetrics {
    pub tone_band_db: [f64; N_ERB_BANDS],
    pub tone_zone_band_db: [[f64; 4]; N_ERB_BANDS],
    pub dyn_band_db: [f64; N_ERB_BANDS],
    pub crest_err_db: f64,
    pub skew_amp_view_err: [f64; N_REGISTERS],
    pub skew_slope_view_err: [f64; N_REGISTERS],
    pub am_slow_db: f64,
    pub am_rough_db: f64,
    pub am_skew_bisp: f64,
    pub fm_vib_cents: f64,
    pub fm_detune_cents: f64,
    pub spin_2d_db: f64,
    pub ic_err: f64,
    pub tail_ic_err: f64,
    pub ipd_err: f64,
    pub ild_stat_db: f64,
    pub ild_mod_db: f64,
    pub reg_err_e: [f64; 3],
    pub reg_sig_e: [f64; 3],
    pub nb_diff_p: Vec<f64>,
    pub subsonic_db: f64,
    pub alias_zwicker_db: f64,
    pub alias_peak_hz: f64,
    pub harm_fine_db: f64,
    pub ultrasonic_db: f64,
    pub model_erb_power: [f64; N_ERB_BANDS],
    pub target_erb_power: [f64; N_ERB_BANDS],
}

#[inline]
fn wrap_pi(x: f64) -> f64 {
    x - (2.0 * PI) * (x / (2.0 * PI)).round()
}

fn mod_spec_and_bisp(
    series: &[f64],
    mask: &[f64],
    fs_env: f64,
    f_max_cap: f64,
) -> ([f64; N_MOD], Vec<(f64, f64)>, usize) {
    let nf = series.len().min(mask.len());
    if nf < 16 {
        return ([0.0; N_MOD], Vec::new(), 0);
    }
    let wsum = mask[..nf].iter().sum::<f64>().max(1.0e-12);
    let mu = series[..nf]
        .iter()
        .zip(&mask[..nf])
        .map(|(&v, &w)| v * w)
        .sum::<f64>()
        / wsum;
    let n_fft = nf.next_power_of_two();
    let Ok(plan) = Radix2FftPlan::new(n_fft) else {
        return ([0.0; N_MOD], Vec::new(), 0);
    };
    let (win, _) = build_hann_window(nf);
    let win_rms = win.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0e-12);
    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    for i in 0..nf {
        re[i] = (series[i] - mu) * mask[i] * (win[i] / win_rms);
    }
    plan.fft_in_place(&mut re, &mut im);

    let df = fs_env / (n_fft as f64);
    let mut bands = [0.0_f64; N_MOD];
    let f_top = MOD_EDGES_HZ[N_MOD].min(f_max_cap);
    for k in 1..=(n_fft / 2) {
        let f = (k as f64) * df;
        if f < MOD_EDGES_HZ[0] || f >= f_top {
            continue;
        }
        let p = re[k] * re[k] + im[k] * im[k];
        for b in 0..N_MOD {
            if f >= MOD_EDGES_HZ[b] && f < MOD_EDGES_HZ[b + 1] {
                bands[b] += p;
                break;
            }
        }
    }
    let sc = 2.0 / wsum;
    for b in &mut bands {
        *b = (*b * sc).sqrt();
    }
    let k_max = ((f_top.min(20.0) / df).floor() as usize).min(n_fft / 4);
    let spec: Vec<(f64, f64)> = (0..=(2 * k_max)).map(|k| (re[k], im[k])).collect();
    (bands, spec, n_fft)
}

#[must_use]
fn zone3_crest_db(yl: &[f64], yr: &[f64], guide: &DryGuide) -> f64 {
    let n = yl.len().min(yr.len());
    let mut p_sq = 0.0_f64;
    let mut abs_vals = Vec::new();
    for i in 0..n {
        if guide.at_sample(i).1 == 3 {
            let a = yl[i].abs().max(yr[i].abs());
            p_sq += 0.5 * (yl[i] * yl[i] + yr[i] * yr[i]);
            abs_vals.push(a);
        }
    }
    if abs_vals.len() < 16 {
        return 0.0;
    }
    abs_vals.sort_by(|a, b| a.total_cmp(b));
    let p999 = abs_vals[(abs_vals.len() * 999) / 1_000];
    let rms = (p_sq / (abs_vals.len() as f64)).sqrt().max(1.0e-12);
    20.0 * (p999 / rms).max(1.0).log10()
}

/// Evaluates raw 8-domain perceptual differences between stereo target `(tl, tr)` and model `(ml, mr)`.
#[allow(clippy::too_many_lines)]
pub(crate) fn eval_raw_pair_metrics(
    bank: &MinPhaseErbletBank,
    reg: (&RegisterBank, &mut RegisterWorkspace),
    guide: &DryGuide,
    outs: (&ErbletStereoOutputs, &ErbletStereoOutputs),
    tgt_time: (&[f64], &[f64]),
    mdl_time: (&[f64], &[f64]),
    floor_rep: (f64, Option<&RepeatabilityBaseline>),
) -> Result<RawPairMetrics, TrainError> {
    let (reg_bank, reg_ws) = reg;
    let (t_out, m_out) = outs;
    let (floor_p, rep_opt) = floor_rep;
    let nb = bank.bands.len().min(N_ERB_BANDS);
    let chi_sq = PLUS_ONE_DB_SAFETY_LINEAR;
    let df = bank.sample_rate_hz / (bank.n_fft as f64);

    let mut glob_pt = [0.0_f64; N_ERB_BANDS];
    let mut glob_pm = [0.0_f64; N_ERB_BANDS];
    for b_idx in 0..nb {
        let mp = bank.bands[b_idx].m_phys;
        let (tlr, tli) = (&t_out.bands_l_re[b_idx], &t_out.bands_l_im[b_idx]);
        let (trr, tri) = (&t_out.bands_r_re[b_idx], &t_out.bands_r_im[b_idx]);
        let (mlr, mli) = (&m_out.bands_l_re[b_idx], &m_out.bands_l_im[b_idx]);
        let (mrr, mri) = (&m_out.bands_r_re[b_idx], &m_out.bands_r_im[b_idx]);
        for m in 0..mp {
            glob_pt[b_idx] +=
                0.5 * (tlr[m] * tlr[m] + tli[m] * tli[m] + trr[m] * trr[m] + tri[m] * tri[m]);
            glob_pm[b_idx] +=
                0.5 * (mlr[m] * mlr[m] + mli[m] * mli[m] + mrr[m] * mrr[m] + mri[m] * mri[m]);
        }
    }
    let glob_peak = glob_pt[..nb]
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(1.0e-18);

    let n_t2d = guide.env_db.len();
    let bb_grid = TargetBroadbandPowerGrid::new(tgt_time.0, tgt_time.1, bank.sample_rate_hz);
    let mut plane_t = vec![0.0_f64; n_t2d * nb];
    let mut plane_m = vec![0.0_f64; n_t2d * nb];
    let mut tone_band_db = [0.0_f64; N_ERB_BANDS];
    let mut tone_zone_band_db = [[0.0_f64; 4]; N_ERB_BANDS];
    let mut dyn_band_db = [0.0_f64; N_ERB_BANDS];

    let mut slow_max = [0.0_f64; 7];
    let mut rough_max = [0.0_f64; 5];
    let (mut slow_sq, mut slow_cnt, mut rough_sq, mut rough_cnt) = (0.0, 0.0, 0.0, 0.0);
    let (mut bisp_sq, mut bisp_cnt) = (0.0_f64, 0.0_f64);
    let (mut fm_vib_sq, mut fm_det_sq, mut fm_cnt) = (0.0, 0.0, 0.0);
    let (
        mut ic_sq,
        mut tail_ic_sq,
        mut tail_cnt,
        mut ipd_sq,
        mut ild_st_sq,
        mut ild_md_sq,
        mut sp_cnt,
    ) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    for b_idx in 0..nb {
        let b = &bank.bands[b_idx];
        let mp = b.m_phys;
        let fs_b = b.fs_band_hz;
        let samp_per_fr = (bank.n_fft as f64) / (b.m_time as f64);
        let band_floor = floor_p * samp_per_fr;

        let (tlr, tli) = (&t_out.bands_l_re[b_idx], &t_out.bands_l_im[b_idx]);
        let (trr, tri) = (&t_out.bands_r_re[b_idx], &t_out.bands_r_im[b_idx]);
        let (mlr, mli) = (&m_out.bands_l_re[b_idx], &m_out.bands_l_im[b_idx]);
        let (mrr, mri) = (&m_out.bands_r_re[b_idx], &m_out.bands_r_im[b_idx]);

        let excited = glob_pt[b_idx] > 1.0e-4 * glob_peak;
        if excited {
            let raw_t = (10.0
                * ((glob_pm[b_idx] + band_floor * (mp as f64))
                    / (glob_pt[b_idx] + band_floor * (mp as f64)))
                    .log10())
            .abs();
            tone_band_db[b_idx] = rep_opt.map_or(raw_t, |r| {
                (raw_t - chi_sq * r.tone_band_rep[b_idx]).max(0.0)
            });
        }

        let mut zt_e = [0.0_f64; 4];
        let mut zm_e = [0.0_f64; 4];
        let mut z_n = [0.0_f64; 4];
        let (mut env_sq, mut env_cnt) = (0.0_f64, 0.0_f64);
        let (mut ser_gt, mut ser_gm) = (vec![0.0_f64; mp], vec![0.0_f64; mp]);
        let mut act_mask = vec![0.0_f64; mp];
        let (mut ild_t, mut ild_m) = (vec![0.0_f64; mp], vec![0.0_f64; mp]);
        let (mut if_t_cents, mut if_m_cents) = (vec![0.0_f64; mp], vec![0.0_f64; mp]);
        let (mut if_t_num, mut if_m_num, mut if_t_w, mut if_m_w) = (0.0, 0.0, 0.0, 0.0);
        let (mut ptl_v, mut ptr_v, mut tcr_v, mut tci_v) =
            (vec![0.0; mp], vec![0.0; mp], vec![0.0; mp], vec![0.0; mp]);
        let (mut pml_v, mut pmr_v, mut mcr_v, mut mci_v) =
            (vec![0.0; mp], vec![0.0; mp], vec![0.0; mp], vec![0.0; mp]);

        for m in 0..mp {
            let samp = (((m as f64) + 0.5) * samp_per_fr) as usize;
            let (dry_db, z_id) = guide.at_sample(samp.min(bank.sig_len - 1));
            let ptl = tlr[m] * tlr[m] + tli[m] * tli[m];
            let ptr = trr[m] * trr[m] + tri[m] * tri[m];
            let pml = mlr[m] * mlr[m] + mli[m] * mli[m];
            let pmr = mrr[m] * mrr[m] + mri[m] * mri[m];
            ptl_v[m] = ptl;
            ptr_v[m] = ptr;
            pml_v[m] = pml;
            pmr_v[m] = pmr;
            tcr_v[m] = tlr[m] * trr[m] + tli[m] * tri[m];
            tci_v[m] = tli[m] * trr[m] - tlr[m] * tri[m];
            mcr_v[m] = mlr[m] * mrr[m] + mli[m] * mri[m];
            mci_v[m] = mli[m] * mrr[m] - mlr[m] * mri[m];

            let pt = 0.5 * (ptl + ptr);
            let pm = 0.5 * (pml + pmr);
            zt_e[z_id] += pt;
            zm_e[z_id] += pm;
            z_n[z_id] += 1.0;

            let et_db = 10.0 * (pt + band_floor).log10();
            let em_db = 10.0 * (pm + band_floor).log10();
            ser_gt[m] = et_db - dry_db;
            ser_gm[m] = em_db - dry_db;
            if z_id >= 1 {
                act_mask[m] = 1.0;
            }
            let dyn_floor =
                bb_grid.dyn_frame_floor(samp.min(bank.sig_len - 1), band_floor, samp_per_fr);
            if pt > 2.0 * dyn_floor || pm > 2.0 * dyn_floor {
                let d = 10.0 * (pm + dyn_floor).log10() - 10.0 * (pt + dyn_floor).log10();
                env_sq += d * d;
                env_cnt += 1.0;
            }
            ild_t[m] = 10.0 * ((ptl + band_floor) / (ptr + band_floor)).log10();
            ild_m[m] = 10.0 * ((pml + band_floor) / (pmr + band_floor)).log10();

            if m > 0 {
                let dtr = tlr[m] * tlr[m - 1] + tli[m] * tli[m - 1];
                let dti = tli[m] * tlr[m - 1] - tlr[m] * tli[m - 1];
                let dmr = mlr[m] * mlr[m - 1] + mli[m] * mli[m - 1];
                let dmi = mli[m] * mlr[m - 1] - mlr[m] * mli[m - 1];
                let ph_c = (2.0 * PI * (b.fc_hz - (b.k_start as f64) * df) / fs_b).clamp(0.0, PI);
                let ph_t = ph_c + wrap_pi(dti.atan2(dtr) - ph_c);
                let d_phi = (dmi * dtr - dmr * dti).atan2(dmr * dtr + dmi * dti);
                let ph_m = ph_t + d_phi;
                let ft = (b.k_start as f64) * df + ph_t * fs_b / (2.0 * PI);
                let fm = (b.k_start as f64) * df + ph_m * fs_b / (2.0 * PI);
                let ct = 1200.0 * (ft / b.fc_hz).max(0.25).log2();
                let cm = 1200.0 * (fm / b.fc_hz).max(0.25).log2();
                if ptl > 16.0 * band_floor && z_id >= 1 {
                    if_t_cents[m] = ct;
                    if_t_num += ptl * ct;
                    if_t_w += ptl;
                }
                if pml > 16.0 * band_floor && z_id >= 1 {
                    if_m_cents[m] = cm;
                    if_m_num += pml * cm;
                    if_m_w += pml;
                }
            }
        }

        for t2 in 0..n_t2d {
            let m_c = (((t2 * guide.hop) as f64) / samp_per_fr)
                .floor()
                .min((mp - 1) as f64) as usize;
            let active = guide.zone[t2] >= 1;
            plane_t[t2 * nb + b_idx] = if active { ser_gt[m_c] } else { 0.0 };
            plane_m[t2 * nb + b_idx] = if active { ser_gm[m_c] } else { 0.0 };
        }

        for z in 0..4 {
            if z_n[z] < 2.0 {
                continue;
            }
            let zf = band_floor * z_n[z];
            if zt_e[z] > 2.0 * zf || zm_e[z] > 2.0 * zf {
                let raw_z = (10.0 * ((zm_e[z] + zf) / (zt_e[z] + zf)).log10()).abs();
                tone_zone_band_db[b_idx][z] = rep_opt.map_or(raw_z, |r| {
                    (raw_z - chi_sq * r.tone_zone_rep[b_idx][z]).max(0.0)
                });
            }
        }
        if excited && env_cnt > 0.0 {
            let raw_e = (env_sq / env_cnt).sqrt();
            dyn_band_db[b_idx] =
                rep_opt.map_or(raw_e, |r| (raw_e - chi_sq * r.dyn_band_rep[b_idx]).max(0.0));
        }

        if !excited {
            continue;
        }

        let f_mod_cap = (0.45 * fs_b).min(150.0);
        let (mt, spec_t, n_fft_m) = mod_spec_and_bisp(&ser_gt, &act_mask, fs_b, f_mod_cap);
        let (mm, spec_m, _) = mod_spec_and_bisp(&ser_gm, &act_mask, fs_b, f_mod_cap);
        for mb in 0..7 {
            let d = (mm[mb] - mt[mb]).abs();
            slow_max[mb] = slow_max[mb].max(d);
            slow_sq += d * d;
            slow_cnt += 1.0;
        }
        if f_mod_cap >= 32.0 {
            for mb in 7..N_MOD {
                let d = (mm[mb] - mt[mb]).abs();
                rough_max[mb - 7] = rough_max[mb - 7].max(d);
                rough_sq += d * d;
                rough_cnt += 1.0;
            }
        }
        if bank.sig_len >= 16_384 && spec_t.len() >= 4 && n_fft_m >= 8 {
            let k_lim = (spec_t.len() - 1) / 2;
            let inv_m3 = 1.0 / ((n_fft_m as f64).powi(3));
            for k in 1..=k_lim {
                let (tr1, ti1) = spec_t[k];
                let (tr2, ti2) = spec_t[2 * k];
                let (mr1, mi1) = spec_m[k];
                let (mr2, mi2) = spec_m[2 * k];
                let bt = ((tr1 * tr1 - ti1 * ti1) * tr2 + (2.0 * tr1 * ti1) * ti2) * inv_m3;
                let bm = ((mr1 * mr1 - mi1 * mi1) * mr2 + (2.0 * mr1 * mi1) * mi2) * inv_m3;
                let d = bm - bt;
                bisp_sq += d * d;
                bisp_cnt += 1.0;
            }
        }

        if b.fc_hz >= 120.0 && b.fc_hz <= 6_000.0 && if_t_w > 0.0 && if_m_w > 0.0 {
            let mu_t = if_t_num / if_t_w;
            let mu_m = if_m_num / if_m_w;
            fm_det_sq += (mu_m - mu_t) * (mu_m - mu_t);
            let (fmt, _, _) = mod_spec_and_bisp(&if_t_cents, &act_mask, fs_b, 16.0);
            let (fmm, _, _) = mod_spec_and_bisp(&if_m_cents, &act_mask, fs_b, 16.0);
            let mut v_sq = 0.0_f64;
            for mb in 0..7 {
                let d = fmm[mb] - fmt[mb];
                v_sq += d * d;
            }
            fm_vib_sq += v_sq;
            fm_cnt += 1.0;
        }

        let (mut ic_t_s, mut ic_m_s, mut ic_n) = (0.0, 0.0, 0.0);
        let (mut tic_t_s, mut tic_m_s, mut tic_n) = (0.0, 0.0, 0.0);
        let (mut ipd_tr, mut ipd_ti, mut ipd_mr, mut ipd_mi) = (0.0, 0.0, 0.0, 0.0);
        let (mut tll, mut trr_a, mut mll, mut mrr_a) = (0.0, 0.0, 0.0, 0.0);
        let (mut ild_t_sum, mut ild_m_sum, mut ild_n) = (0.0, 0.0, 0.0);
        for m in 0..mp {
            let e_tot = 0.5 * (ptl_v[m] + ptr_v[m]);
            let samp = (((m as f64) + 0.5) * samp_per_fr) as usize;
            let z_id = guide.at_sample(samp.min(bank.sig_len - 1)).1;
            if e_tot > 4.0 * band_floor {
                let half_win = ((0.0125 * fs_b).round() as usize).max(2);
                let m0 = m.saturating_sub(half_win);
                let m1 = (m + half_win).min(mp - 1);
                let (mut tl_a, mut tr_a, mut tcr_a, mut tci_a) = (0.0, 0.0, 0.0, 0.0);
                let (mut ml_a, mut mr_a, mut mcr_a, mut mci_a) = (0.0, 0.0, 0.0, 0.0);
                for mm_i in m0..=m1 {
                    tl_a += ptl_v[mm_i];
                    tr_a += ptr_v[mm_i];
                    tcr_a += tcr_v[mm_i];
                    tci_a += tci_v[mm_i];
                    ml_a += pml_v[mm_i];
                    mr_a += pmr_v[mm_i];
                    mcr_a += mcr_v[mm_i];
                    mci_a += mci_v[mm_i];
                }
                let ict = (tcr_a * tcr_a + tci_a * tci_a).sqrt() / ((tl_a * tr_a).sqrt() + 1.0e-18);
                let icm = (mcr_a * mcr_a + mci_a * mci_a).sqrt() / ((ml_a * mr_a).sqrt() + 1.0e-18);
                ic_t_s += ict;
                ic_m_s += icm;
                ic_n += 1.0;
                if z_id == 0 {
                    tic_t_s += ict;
                    tic_m_s += icm;
                    tic_n += 1.0;
                }
                ipd_tr += tcr_v[m];
                ipd_ti += tci_v[m];
                tll += ptl_v[m];
                trr_a += ptr_v[m];
                ipd_mr += mcr_v[m];
                ipd_mi += mci_v[m];
                mll += pml_v[m];
                mrr_a += pmr_v[m];
                if z_id >= 1 {
                    ild_t_sum += ild_t[m];
                    ild_m_sum += ild_m[m];
                    ild_n += 1.0;
                }
            }
        }
        if ic_n > 0.0 {
            ic_sq += (ic_m_s / ic_n - ic_t_s / ic_n).powi(2);
            if tic_n > 2.0 {
                tail_ic_sq += (tic_m_s / tic_n - tic_t_s / tic_n).powi(2);
                tail_cnt += 1.0;
            }
            let den_t = (tll * trr_a).sqrt() + 1.0e-18;
            let den_m = (mll * mrr_a).sqrt() + 1.0e-18;
            let d_cr = ipd_mr / den_m - ipd_tr / den_t;
            let d_ci = ipd_mi / den_m - ipd_ti / den_t;
            ipd_sq += d_cr * d_cr + d_ci * d_ci;
            if ild_n > 0.0 {
                ild_st_sq += (ild_m_sum / ild_n - ild_t_sum / ild_n).powi(2);
            }
            let (imt, _, _) = mod_spec_and_bisp(&ild_t, &act_mask, fs_b, f_mod_cap.min(32.0));
            let (imm, _, _) = mod_spec_and_bisp(&ild_m, &act_mask, fs_b, f_mod_cap.min(32.0));
            let mut id_sq = 0.0_f64;
            for mb in 0..9 {
                let d = imm[mb] - imt[mb];
                id_sq += d * d;
            }
            ild_md_sq += id_sq;
            sp_cnt += 1.0;
        }
    }

    let raw_slow = if slow_cnt > 0.0 {
        0.5 * (slow_sq / slow_cnt).sqrt() + 0.5 * slow_max.iter().copied().fold(0.0_f64, f64::max)
    } else {
        0.0
    };
    let raw_rough = if rough_cnt > 0.0 {
        0.5 * (rough_sq / rough_cnt).sqrt()
            + 0.5 * rough_max.iter().copied().fold(0.0_f64, f64::max)
    } else {
        0.0
    };
    let raw_bisp = if bisp_cnt > 0.0 {
        (bisp_sq / bisp_cnt).sqrt()
    } else {
        0.0
    };
    let raw_fm_vib = if fm_cnt > 0.0 {
        (fm_vib_sq / fm_cnt).sqrt()
    } else {
        0.0
    };
    let raw_fm_det = if fm_cnt > 0.0 {
        (fm_det_sq / fm_cnt).sqrt()
    } else {
        0.0
    };

    let active_bands: Vec<usize> = (0..nb)
        .filter(|&b| glob_pt[b] > 1.0e-4 * glob_peak)
        .collect();
    let raw_spin_db = compute_spin_2d_db(&plane_t, &plane_m, nb, n_t2d, guide, &active_bands);
    let raw_ic = if sp_cnt > 0.0 {
        (ic_sq / sp_cnt).sqrt()
    } else {
        0.0
    };
    let raw_tail_ic = if tail_cnt > 0.0 {
        (tail_ic_sq / tail_cnt).sqrt()
    } else {
        0.0
    };
    let raw_ipd = if sp_cnt > 0.0 {
        (ipd_sq / sp_cnt).sqrt()
    } else {
        0.0
    };
    let raw_ild_st = if sp_cnt > 0.0 {
        (ild_st_sq / sp_cnt).sqrt()
    } else {
        0.0
    };
    let raw_ild_md = if sp_cnt > 0.0 {
        (ild_md_sq / sp_cnt).sqrt()
    } else {
        0.0
    };
    let raw_crest = (zone3_crest_db(mdl_time.0, mdl_time.1, guide)
        - zone3_crest_db(tgt_time.0, tgt_time.1, guide))
    .abs();

    // 5-View signed Skew_amp & Skew_slope over active frames (`Zone >= 1`).
    let mask = guide.active_sample_mask(bank.sig_len);
    let (tl_sa, tl_ss) = compute_5view_skews(
        reg_bank,
        &bank.plan_global,
        tgt_time.0,
        &t_out.spec_l_re,
        &t_out.spec_l_im,
        &mask,
        reg_ws,
    )?;
    let (tr_sa, tr_ss) = compute_5view_skews(
        reg_bank,
        &bank.plan_global,
        tgt_time.1,
        &t_out.spec_r_re,
        &t_out.spec_r_im,
        &mask,
        reg_ws,
    )?;
    let (ml_sa, ml_ss) = compute_5view_skews(
        reg_bank,
        &bank.plan_global,
        mdl_time.0,
        &m_out.spec_l_re,
        &m_out.spec_l_im,
        &mask,
        reg_ws,
    )?;
    let (mr_sa, mr_ss) = compute_5view_skews(
        reg_bank,
        &bank.plan_global,
        mdl_time.1,
        &m_out.spec_r_re,
        &m_out.spec_r_im,
        &mask,
        reg_ws,
    )?;
    let mut skew_amp_view_err = [0.0_f64; N_REGISTERS];
    let mut skew_slope_view_err = [0.0_f64; N_REGISTERS];
    for v in 0..N_REGISTERS {
        let da = (ml_sa[v] - tl_sa[v]).abs().max((mr_sa[v] - tr_sa[v]).abs());
        let ds = (ml_ss[v] - tl_ss[v]).abs().max((mr_ss[v] - tr_ss[v]).abs());
        skew_amp_view_err[v] = rep_opt.map_or(da, |r| (da - chi_sq * r.skew_amp_rep[v]).max(0.0));
        skew_slope_view_err[v] =
            rep_opt.map_or(ds, |r| (ds - chi_sq * r.skew_slope_rep[v]).max(0.0));
    }

    let gpo = eval_global_phase_and_oob(bank, t_out, m_out, &glob_pt, rep_opt, chi_sq);

    Ok(RawPairMetrics {
        tone_band_db,
        tone_zone_band_db,
        dyn_band_db,
        crest_err_db: rep_opt.map_or(raw_crest, |r| (raw_crest - chi_sq * r.crest_rep).max(0.0)),
        skew_amp_view_err,
        skew_slope_view_err,
        am_slow_db: rep_opt.map_or(raw_slow, |r| (raw_slow - chi_sq * r.am_slow_rep).max(0.0)),
        am_rough_db: rep_opt.map_or(raw_rough, |r| {
            (raw_rough - chi_sq * r.am_rough_rep).max(0.0)
        }),
        am_skew_bisp: rep_opt.map_or(raw_bisp, |r| (raw_bisp - chi_sq * r.am_bisp_rep).max(0.0)),
        fm_vib_cents: rep_opt.map_or(raw_fm_vib, |r| {
            (raw_fm_vib - chi_sq * r.fm_vib_rep).max(0.0)
        }),
        fm_detune_cents: rep_opt.map_or(raw_fm_det, |r| {
            (raw_fm_det - chi_sq * r.fm_detune_rep).max(0.0)
        }),
        spin_2d_db: rep_opt.map_or(raw_spin_db, |r| {
            (raw_spin_db - chi_sq * r.spin_2d_rep).max(0.0)
        }),
        ic_err: rep_opt.map_or(raw_ic, |r| (raw_ic - chi_sq * r.ic_rep).max(0.0)),
        tail_ic_err: rep_opt.map_or(raw_tail_ic, |r| {
            (raw_tail_ic - chi_sq * r.tail_ic_rep).max(0.0)
        }),
        ipd_err: rep_opt.map_or(raw_ipd, |r| (raw_ipd - chi_sq * r.ipd_rep).max(0.0)),
        ild_stat_db: rep_opt.map_or(raw_ild_st, |r| {
            (raw_ild_st - chi_sq * r.ild_stat_rep).max(0.0)
        }),
        ild_mod_db: rep_opt.map_or(raw_ild_md, |r| {
            (raw_ild_md - chi_sq * r.ild_mod_rep).max(0.0)
        }),
        reg_err_e: gpo.reg_err_e,
        reg_sig_e: gpo.reg_sig_e,
        nb_diff_p: gpo.nb_diff_p,
        subsonic_db: gpo.subsonic_db,
        alias_zwicker_db: gpo.alias_zwicker_db,
        alias_peak_hz: gpo.alias_peak_hz,
        harm_fine_db: rep_opt.map_or(gpo.raw_harm_fine, |r| {
            (gpo.raw_harm_fine - chi_sq * r.harm_fine_rep).max(0.0)
        }),
        ultrasonic_db: gpo.ultrasonic_db,
        model_erb_power: glob_pm,
        target_erb_power: glob_pt,
    })
}
