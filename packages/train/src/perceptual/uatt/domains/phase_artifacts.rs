//! Domain 5 `Spin ±` flux, Domain 7 `PhaseLock`, Domain 8 `Subsonic / Zwicker / Ultrasonic`,
//! and 8-domain aggregation helpers for [`super`].

use crate::perceptual::erblet::{
    ErbletStereoOutputs, MinPhaseErbletBank, N_ERB_BANDS, layouts::hz_to_erb,
};
use crate::perceptual::uatt::repeatability::{
    DryGuide, PLUS_ONE_DB_SAFETY_LINEAR, RepeatabilityBaseline,
};

use super::{NARROWBAND_GROUP_HZ, RawPairMetrics, UattDomainMetrics, narrowband_group_count};

pub(super) fn compute_spin_2d_db(
    plane_t: &[f64],
    plane_m: &[f64],
    nb: usize,
    n_t2d: usize,
    guide: &DryGuide,
    excited_bands: &[usize],
) -> f64 {
    if excited_bands.len() < 2 || n_t2d < 8 {
        return 0.0;
    }
    let act_n = (0..n_t2d).filter(|&t| guide.zone[t] >= 1).count().max(1) as f64;
    let mut ct = vec![vec![0.0_f64; n_t2d]; excited_bands.len()];
    let mut cm = vec![vec![0.0_f64; n_t2d]; excited_bands.len()];
    for (ai, &b) in excited_bands.iter().enumerate() {
        let mut mt = 0.0_f64;
        let mut mm = 0.0_f64;
        for t in 0..n_t2d {
            if guide.zone[t] >= 1 {
                mt += plane_t[t * nb + b];
                mm += plane_m[t * nb + b];
            }
        }
        mt /= act_n;
        mm /= act_n;
        for t in 0..n_t2d {
            if guide.zone[t] >= 1 {
                ct[ai][t] = plane_t[t * nb + b] - mt;
                cm[ai][t] = plane_m[t * nb + b] - mm;
            }
        }
    }
    let mut spin_sq = 0.0_f64;
    let mut spin_cnt = 0.0_f64;
    for &lag in &[3_usize, 7, 15] {
        for ai in 0..(excited_bands.len() - 1) {
            let (mut ft, mut fm, mut cnt) = (0.0_f64, 0.0_f64, 0.0_f64);
            for t in 0..n_t2d.saturating_sub(lag) {
                if guide.zone[t] >= 1 && guide.zone[t + lag] >= 1 {
                    ft += ct[ai][t] * ct[ai + 1][t + lag] - ct[ai + 1][t] * ct[ai][t + lag];
                    fm += cm[ai][t] * cm[ai + 1][t + lag] - cm[ai + 1][t] * cm[ai][t + lag];
                    cnt += 1.0;
                }
            }
            if cnt > 4.0 {
                let st = (ft / cnt).signum() * (ft / cnt).abs().sqrt();
                let sm = (fm / cnt).signum() * (fm / cnt).abs().sqrt();
                spin_sq += (sm - st) * (sm - st);
                spin_cnt += 1.0;
            }
        }
    }
    if spin_cnt > 0.0 {
        (spin_sq / spin_cnt).sqrt()
    } else {
        0.0
    }
}

pub(super) struct GlobalPhaseOobMetrics {
    pub reg_err_e: [f64; 3],
    pub reg_sig_e: [f64; 3],
    pub nb_diff_p: Vec<f64>,
    pub subsonic_db: f64,
    pub alias_zwicker_db: f64,
    pub alias_peak_hz: f64,
    pub raw_harm_fine: f64,
    pub ultrasonic_db: f64,
}

pub(super) fn eval_global_phase_and_oob(
    bank: &MinPhaseErbletBank,
    t_out: &ErbletStereoOutputs,
    m_out: &ErbletStereoOutputs,
    glob_pt: &[f64; N_ERB_BANDS],
    rep_opt: Option<&RepeatabilityBaseline>,
    chi_sq: f64,
) -> GlobalPhaseOobMetrics {
    let nb = bank.bands.len().min(N_ERB_BANDS);
    let half = bank.n_fft / 2 + 1;
    let df = bank.sample_rate_hz / (bank.n_fft as f64);

    let mut reg_err_e = [0.0_f64; 3];
    let mut reg_sig_e = [0.0_f64; 3];
    let (mut sub_t, mut sub_m, mut ult_t, mut ult_m, mut aud_tot_t) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let n_grp = narrowband_group_count(bank.sample_rate_hz);
    let mut nb_pt = vec![0.0_f64; n_grp];
    let mut nb_pm = vec![0.0_f64; n_grp];
    let mut nb_diff_p = vec![0.0_f64; n_grp];

    for k in 0..half {
        let f = (k as f64) * df;
        let pt = 0.5
            * (t_out.spec_l_re[k].powi(2)
                + t_out.spec_l_im[k].powi(2)
                + t_out.spec_r_re[k].powi(2)
                + t_out.spec_r_im[k].powi(2));
        let pm = 0.5
            * (m_out.spec_l_re[k].powi(2)
                + m_out.spec_l_im[k].powi(2)
                + m_out.spec_r_re[k].powi(2)
                + m_out.spec_r_im[k].powi(2));
        let pe = 0.5
            * ((m_out.spec_l_re[k] - t_out.spec_l_re[k]).powi(2)
                + (m_out.spec_l_im[k] - t_out.spec_l_im[k]).powi(2)
                + (m_out.spec_r_re[k] - t_out.spec_r_re[k]).powi(2)
                + (m_out.spec_r_im[k] - t_out.spec_r_im[k]).powi(2));
        if f < 20.0 {
            sub_t += pt;
            sub_m += pm;
        } else if f > 20_000.0 {
            ult_t += pt;
            ult_m += pm;
        } else {
            aud_tot_t += pt;
            let r = if f < 250.0 {
                0
            } else if f < 2_500.0 {
                1
            } else {
                2
            };
            reg_err_e[r] += pe;
            reg_sig_e[r] += pt;
            let g = (((f - 20.0) / NARROWBAND_GROUP_HZ).floor() as usize).min(n_grp - 1);
            nb_pt[g] += pt;
            nb_pm[g] += pm;
            nb_diff_p[g] += pe;
        }
    }

    let sub_ref = sub_t + 1.0e-6 * aud_tot_t;
    let subsonic_db = if sub_m > sub_ref && sub_ref > 0.0 {
        10.0 * (sub_m / sub_ref).log10()
    } else {
        0.0
    };
    let ult_ref = 2.0 * ult_t + 1.0e-6 * aud_tot_t;
    let ultrasonic_db = if ult_m > ult_ref && ult_ref > 0.0 {
        10.0 * (ult_m / ult_ref).log10()
    } else {
        0.0
    };

    let mut erb_p_fft = [0.0_f64; N_ERB_BANDS];
    for b_idx in 0..nb {
        erb_p_fft[b_idx] = glob_pt[b_idx] * (bank.n_fft as f64) * 0.5;
    }
    let peak_nb = nb_pt.iter().copied().fold(0.0_f64, f64::max).max(1.0e-18);
    let abs_mask_floor = peak_nb * 3.162_277_660_168_379_e-8; // -75 dB
    let mut alias_zwicker_db = 0.0_f64;
    let mut alias_peak_hz = 0.0_f64;
    let (mut harm_sq, mut harm_cnt) = (0.0_f64, 0.0_f64);

    for g in 0..n_grp {
        let fg = 20.0 + ((g as f64) + 0.5) * NARROWBAND_GROUP_HZ;
        let eg = hz_to_erb(fg);
        let mut mask_p = abs_mask_floor;
        for b_idx in 0..nb {
            let dz = eg - bank.bands[b_idx].erb_center;
            let spread_db = if dz >= 0.0 { -10.0 * dz } else { 27.0 * dz };
            if spread_db > -65.0 {
                let bin_frac = (NARROWBAND_GROUP_HZ / (24.7 * (0.00437 * fg + 1.0))).min(1.0);
                mask_p += erb_p_fft[b_idx] * bin_frac * 10.0_f64.powf((spread_db - 18.0) / 10.0);
            }
        }
        let rep_g = rep_opt.map_or(0.0, |r| {
            chi_sq * r.nb_group_rep.get(g).copied().unwrap_or(0.0)
        });
        let ref_p = nb_pt[g] + rep_g + mask_p;
        if nb_pm[g] > ref_p {
            let ex = 10.0 * (nb_pm[g] / ref_p).log10();
            if ex > alias_zwicker_db {
                alias_zwicker_db = ex;
                alias_peak_hz = fg;
            }
        }
        if nb_pt[g] > 1.0e-3 * peak_nb {
            let d = 10.0 * ((nb_pm[g] + mask_p) / (nb_pt[g] + mask_p)).log10();
            harm_sq += d * d;
            harm_cnt += 1.0;
        }
    }
    let raw_harm_fine = if harm_cnt > 0.0 {
        (harm_sq / harm_cnt).sqrt()
    } else {
        0.0
    };

    GlobalPhaseOobMetrics {
        reg_err_e,
        reg_sig_e,
        nb_diff_p,
        subsonic_db,
        alias_zwicker_db,
        alias_peak_hz,
        raw_harm_fine,
        ultrasonic_db,
    }
}

/// Aggregates [`RawPairMetrics`] + [`RepeatabilityBaseline`] into [`UattDomainMetrics`].
#[must_use]
pub(crate) fn aggregate_domain_metrics(
    bank: &MinPhaseErbletBank,
    raw: &RawPairMetrics,
    rep: &RepeatabilityBaseline,
) -> UattDomainMetrics {
    let nb = bank.bands.len().min(N_ERB_BANDS);
    let mut tone_ltas_db = 0.0_f64;
    let mut worst_erb_hz = 0.0_f64;
    for b in 0..nb {
        if raw.tone_band_db[b] > tone_ltas_db {
            tone_ltas_db = raw.tone_band_db[b];
            worst_erb_hz = bank.bands[b].fc_hz;
        }
    }

    let mut tone_zones = [0.0_f64; 4];
    let mut tone_zmax_db = 0.0_f64;
    for z in 0..4 {
        let mut sq = 0.0_f64;
        let mut cnt = 0.0_f64;
        for b in 0..nb {
            let v = raw.tone_zone_band_db[b][z];
            if v > 0.0 {
                sq += v * v;
                cnt += 1.0;
            }
        }
        tone_zones[z] = if cnt > 0.0 {
            (sq / (nb as f64)).sqrt() * ((nb as f64) / cnt).sqrt().min(2.0)
        } else {
            0.0
        };
        tone_zmax_db = tone_zmax_db.max(tone_zones[z]);
    }

    let dyn_env_db =
        (raw.dyn_band_db[..nb].iter().map(|v| v * v).sum::<f64>() / (nb as f64)).sqrt();
    let skew_amp_err = raw
        .skew_amp_view_err
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    let skew_slope_err = raw
        .skew_slope_view_err
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);

    let aud_sig_tot = raw.reg_sig_e[0] + raw.reg_sig_e[1] + raw.reg_sig_e[2];
    // Treat macro regions below -50 dB of total audible target power as unexcited stopbands:
    // skip sub--40 dB stopband residuals so steep brickwall filters do not divide by 1e-18,
    // while flagging genuine stopband leakage above the -40 dB broadband guard.
    let unexcited_sig_ceil = 1.0e-5 * aud_sig_tot;
    let unexcited_err_guard = 1.0e-4 * aud_sig_tot;
    let (mut esr_sum, mut w_sum) = (0.0_f64, 0.0_f64);
    let mut macro_phase_lock_db = [-120.0_f64; 3];
    for r in 0..3 {
        let sig = raw.reg_sig_e[r];
        let rep_e = PLUS_ONE_DB_SAFETY_LINEAR * rep.reg_rep_diff_e[r];
        let ex = (raw.reg_err_e[r] - rep_e).max(0.0);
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

    UattDomainMetrics {
        tone_ltas_db,
        tone_zmax_db,
        tone_zones,
        worst_erb_hz,
        harm_fine_db: raw.harm_fine_db,
        skew_amp_err,
        skew_slope_err,
        dyn_env_db,
        crest_err_db: raw.crest_err_db,
        am_slow_db: raw.am_slow_db,
        am_rough_db: raw.am_rough_db,
        am_skew_bisp: raw.am_skew_bisp,
        fm_vib_cents: raw.fm_vib_cents,
        fm_detune_cents: raw.fm_detune_cents,
        spin_2d_db: raw.spin_2d_db,
        stereo_ic_err: raw.ic_err,
        stereo_tail_ic_err: raw.tail_ic_err,
        stereo_ipd_err: raw.ipd_err,
        stereo_ild_stat_db: raw.ild_stat_db,
        stereo_ild_mod_db: raw.ild_mod_db,
        phase_lock_db,
        macro_phase_lock_db,
        subsonic_db: raw.subsonic_db,
        alias_zwicker_db: raw.alias_zwicker_db,
        alias_peak_hz: raw.alias_peak_hz,
        ultrasonic_db: raw.ultrasonic_db,
        model_erb_power: raw.model_erb_power,
        target_erb_power: raw.target_erb_power,
    }
}
