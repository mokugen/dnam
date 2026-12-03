#![forbid(unsafe_code)]
//! Periodic Disjoint-Comb Spectral Analysis & Coreset Envelope Dynamics (`stimulus::physics_probe::comb_and_dyn`).

use std::collections::BTreeSet;

use super::super::fft::{
    ADAPTIVE_FRAME_SAMPLES, CYCLIC_PREFIX_SAMPLES, CYCLIC_WINDOW_SAMPLES, rfft_bins,
};

const SR_48K: f64 = 48_000.0;

fn slice_periodic(buf: &[f32], win_len: usize) -> Option<&[f32]> {
    if buf.len() >= ADAPTIVE_FRAME_SAMPLES {
        Some(&buf[CYCLIC_PREFIX_SAMPLES..ADAPTIVE_FRAME_SAMPLES])
    } else if buf.len() >= win_len {
        Some(&buf[..win_len])
    } else {
        None
    }
}

#[derive(Default)]
pub(super) struct CombSpectrumStats {
    pub(super) odd_harm_ratio: f64,
    pub(super) even_harm_ratio: f64,
    pub(super) subharm_ratio: f64,
    pub(super) sideband_ratio: f64,
    pub(super) ringmod_hz: f64,
    pub(super) pre_hpf_hz: f64,
    pub(super) pre_lpf_hz: f64,
    pub(super) sub_bass_db: f64,
    pub(super) spectral_q: f64,
    pub(super) mid_gain: f64,
    pub(super) mid_hf_ratio: f64,
}

pub(super) fn analyze_comb_spectrum(
    comb_dry: &[f32],
    comb_wet: &[f32],
    carrier_bins: &[usize],
) -> CombSpectrumStats {
    let win_len = CYCLIC_WINDOW_SAMPLES;
    let (Some(d_win), Some(w_win)) = (
        slice_periodic(comb_dry, win_len),
        slice_periodic(comb_wet, win_len),
    ) else {
        return CombSpectrumStats {
            pre_lpf_hz: 20_000.0,
            mid_gain: 1.0,
            mid_hf_ratio: 1.0,
            ..Default::default()
        };
    };

    let d_bins = rfft_bins(d_win);
    let w_bins = rfft_bins(w_win);
    let carrier_set: BTreeSet<usize> = carrier_bins.iter().copied().collect();

    let mut p_car = 0.0_f64;
    let mut p_odd = 0.0_f64;
    let mut p_even = 0.0_f64;
    let mut p_sub = 0.0_f64;
    let mut p_sb = 0.0_f64;
    let mut p_mid = 0.0_f64;
    let mut p_hf = 0.0_f64;

    let max_bin = d_bins.len().min(w_bins.len());
    let mut quad_even_set = vec![false; max_bin];
    for (idx, &ci) in carrier_bins.iter().enumerate() {
        if 2 * ci < max_bin {
            quad_even_set[2 * ci] = true;
        }
        for &cj in &carrier_bins[idx..] {
            let sum = ci + cj;
            if sum < max_bin {
                quad_even_set[sum] = true;
            }
            let diff = ci.abs_diff(cj);
            if diff >= 2 && diff < max_bin {
                quad_even_set[diff] = true;
            }
        }
    }

    let mut transfer: Vec<(f64, f64)> = Vec::new();
    for k in 2..max_bin {
        let dp = d_bins[k].re * d_bins[k].re + d_bins[k].im * d_bins[k].im;
        let wp = w_bins[k].re * w_bins[k].re + w_bins[k].im * w_bins[k].im;
        let freq = (k as f64) * SR_48K / (win_len as f64);

        if (300.0..=1_500.0).contains(&freq) {
            p_mid += wp;
        }
        if freq >= 2_500.0 {
            p_hf += wp;
        }

        let is_carrier = carrier_set.contains(&k) || k == 8 || k == 16;
        let near_carrier = carrier_bins.iter().any(|&c| c != k && k.abs_diff(c) <= 4);

        if is_carrier && dp > 1.0e-12 {
            p_car += wp;
            transfer.push((freq, (wp / dp).sqrt()));
        } else if near_carrier {
            p_sb += wp;
        } else if quad_even_set[k] {
            p_even += wp;
            if k <= 13 && dp < 1.0e-10 {
                p_sub += wp;
            }
        } else {
            p_odd += wp;
            if k <= 13 && dp < 1.0e-10 {
                p_sub += wp;
            }
        }
    }

    let p_tot = (p_car + p_odd + p_even + p_sb).max(1.0e-18);
    let band_avg_gain = |f_lo: f64, f_hi: f64| -> f64 {
        let mut s = 0.0_f64;
        let mut c = 0usize;
        for &(f, g) in &transfer {
            if f >= f_lo && f <= f_hi {
                s += g;
                c += 1;
            }
        }
        if c > 0 { s / (c as f64) } else { 0.0 }
    };

    let mid_gain = band_avg_gain(250.0, 1_200.0).max(1.0e-6);
    let sub_gain = band_avg_gain(30.0, 110.0);
    let sub_bass_db = if sub_gain > 1.0e-9 {
        20.0 * (sub_gain / mid_gain).log10()
    } else {
        -40.0
    };

    let mut pre_hpf_hz = 0.0_f64;
    for &(f, g) in &transfer {
        if f <= 500.0 && g < 0.707 * mid_gain {
            pre_hpf_hz = f;
        }
    }
    let mut pre_lpf_hz = 20_000.0_f64;
    for &(f, g) in &transfer {
        if f >= 1_200.0 && g < 0.5 * mid_gain {
            pre_lpf_hz = f;
            break;
        }
    }

    let mut mid_gains: Vec<f64> = transfer
        .iter()
        .filter(|&&(f, _)| (150.0..=6_000.0).contains(&f))
        .map(|&(_, g)| g)
        .collect();
    let spectral_q = if mid_gains.len() >= 3 {
        let max_g = mid_gains.iter().copied().fold(0.0_f64, f64::max);
        mid_gains.sort_by(f64::total_cmp);
        let med_g = mid_gains[mid_gains.len() / 2].max(1.0e-6);
        (max_g / med_g).clamp(1.0, 25.0)
    } else {
        1.0
    };

    let mut best_dk = 0usize;
    let mut best_sym_sum = 0.0_f64;
    for dk in 5..=64_usize {
        if dk % 8 == 0 || dk % 17 == 0 {
            continue;
        }
        let mut sym_sum = 0.0_f64;
        let mut hits = 0usize;
        for &c in carrier_bins {
            if c > dk + 1
                && c + dk < d_bins.len()
                && !carrier_set.contains(&(c - dk))
                && !carrier_set.contains(&(c + dk))
            {
                let p_lo =
                    w_bins[c - dk].re * w_bins[c - dk].re + w_bins[c - dk].im * w_bins[c - dk].im;
                let p_hi =
                    w_bins[c + dk].re * w_bins[c + dk].re + w_bins[c + dk].im * w_bins[c + dk].im;
                let sym = p_lo.min(p_hi);
                if sym > 1.0e-9 {
                    sym_sum += sym;
                    hits += 1;
                }
            }
        }
        if hits >= 2 && sym_sum > best_sym_sum {
            best_sym_sum = sym_sum;
            best_dk = dk;
        }
    }
    let sideband_ratio = ((2.0 * best_sym_sum) / (p_car + 1.0e-18)).sqrt();
    let ringmod_hz = if sideband_ratio > 0.12 && best_dk > 0 {
        (best_dk as f64) * SR_48K / (win_len as f64)
    } else {
        0.0
    };

    CombSpectrumStats {
        odd_harm_ratio: (p_odd / p_tot).sqrt(),
        even_harm_ratio: (p_even / p_tot).sqrt(),
        subharm_ratio: (p_sub / p_tot).sqrt(),
        sideband_ratio,
        ringmod_hz,
        pre_hpf_hz,
        pre_lpf_hz,
        sub_bass_db,
        spectral_q,
        mid_gain,
        mid_hf_ratio: (p_hf / p_mid.max(1.0e-18)).sqrt(),
    }
}

#[derive(Default)]
pub(super) struct CoresetDynStats {
    pub(super) gate_ratio: f64,
    pub(super) comp_ratio: f64,
    pub(super) env_bright_shift: f64,
}

pub(super) fn analyze_coreset_dynamics(dry: &[f32], wet: &[f32]) -> CoresetDynStats {
    let blk = 256_usize;
    let n = dry.len().min(wet.len());
    if n < blk * 4 {
        return CoresetDynStats {
            gate_ratio: 1.0,
            comp_ratio: 1.0,
            env_bright_shift: 1.0,
        };
    }
    // 1-pole midband bandpass (350 Hz HPF + 3,200 Hz LPF) decouples tone EQ from gain dynamics.
    let r_hp = (-std::f64::consts::TAU * 350.0 / 48_000.0).exp();
    let r_lp = (-std::f64::consts::TAU * 3_200.0 / 48_000.0).exp();
    let (mut hp_d, mut prev_d, mut lp_d) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut hp_w, mut prev_w_bp, mut lp_w) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut prev_d1, mut prev_d2) = (0.0_f64, 0.0_f64);
    let (mut quiet_sust, mut quiet_all, mut mid_g, mut loud_g) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut loud_hf, mut quiet_hf) = (Vec::new(), Vec::new());
    for off in (0..=n - blk).step_by(blk) {
        let (mut d_bp_e, mut w_bp_e, mut w_e, mut w_hf, mut prev_w) =
            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, f64::from(wet[off]));
        for i in 0..blk {
            let (d, w) = (f64::from(dry[off + i]), f64::from(wet[off + i]));
            hp_d = r_hp * (hp_d + d - prev_d);
            prev_d = d;
            lp_d = r_lp * lp_d + (1.0 - r_lp) * hp_d;
            hp_w = r_hp * (hp_w + w - prev_w_bp);
            prev_w_bp = w;
            lp_w = r_lp * lp_w + (1.0 - r_lp) * hp_w;
            d_bp_e += lp_d * lp_d;
            w_bp_e += lp_w * lp_w;
            w_e += w * w;
            w_hf += (w - prev_w) * (w - prev_w);
            prev_w = w;
        }
        let d_rms = (d_bp_e / (blk as f64)).sqrt();
        let w_rms = (w_bp_e / (blk as f64)).sqrt();
        let bright = (w_hf / (w_e + 1.0e-18)).sqrt();
        if d_rms >= 1.5e-3 {
            let g = w_rms / d_rms;
            if d_rms >= 0.095 {
                loud_g.push(g);
                loud_hf.push(bright);
            } else if d_rms >= 0.032 {
                mid_g.push(g);
                quiet_hf.push(bright);
            } else if (0.0025..0.022).contains(&d_rms) {
                quiet_all.push(g);
                quiet_hf.push(bright);
                if prev_d1 < 0.028 && prev_d2 < 0.035 {
                    quiet_sust.push(g);
                }
            }
        }
        prev_d2 = prev_d1;
        prev_d1 = d_rms;
    }
    let median_or = |v: &mut [f64], def: f64| -> f64 {
        if v.is_empty() {
            return def;
        }
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let loud_med = median_or(&mut loud_g, 1.0).max(1.0e-6);
    let mid_med = median_or(&mut mid_g, loud_med).max(1.0e-6);
    let quiet_med = if !quiet_sust.is_empty() {
        median_or(&mut quiet_sust, mid_med)
    } else {
        median_or(&mut quiet_all, mid_med)
    };
    let mean_or = |v: &[f64], def: f64| -> f64 {
        if v.is_empty() {
            def
        } else {
            v.iter().sum::<f64>() / (v.len() as f64)
        }
    };
    let loud_b = mean_or(&loud_hf, 1.0);
    let quiet_b = mean_or(&quiet_hf, loud_b).max(1.0e-4);
    CoresetDynStats {
        gate_ratio: (quiet_med / mid_med.max(loud_med)).clamp(0.0, 2.0),
        comp_ratio: (loud_med / mid_med).clamp(0.0, 2.0),
        env_bright_shift: (loud_b / quiet_b).clamp(0.1, 10.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_comb_spectrum_hpf_lpf_subbass_and_coreset_dynamics_short_guard() {
        let short_comb = analyze_comb_spectrum(&[0.0; 64], &[0.0; 64], &[8]);
        assert_eq!(short_comb.pre_lpf_hz, 20_000.0);
        let short_dyn = analyze_coreset_dynamics(&[0.1; 128], &[0.1; 128]);
        assert_eq!(short_dyn.gate_ratio, 1.0);

        let bins = [5_usize, 18, 52, 120, 250];
        let n = CYCLIC_WINDOW_SAMPLES;
        let mut dry = vec![0.0_f32; n];
        let mut wet = vec![0.0_f32; n];
        for i in 0..n {
            let ph = std::f64::consts::TAU * (i as f64) / (n as f64);
            let mut d = 0.0_f64;
            let mut w = 0.0_f64;
            for &b in &bins {
                let f = (b as f64) * SR_48K / (n as f64);
                let g = if f < 250.0 {
                    0.35
                } else if f > 2_000.0 {
                    0.20
                } else {
                    1.0
                };
                d += 0.15 * (b as f64 * ph).sin();
                w += g * 0.15 * (b as f64 * ph).sin();
            }
            dry[i] = d as f32;
            wet[i] = (w + 0.05 * (6.0 * ph).sin()) as f32;
        }
        let stats = analyze_comb_spectrum(&dry, &wet, &bins);
        assert!(stats.pre_hpf_hz > 0.0);
        assert!(stats.pre_lpf_hz < 20_000.0);
        assert!(stats.sub_bass_db < -3.0);
        assert!(stats.subharm_ratio > 0.0);
    }
}
