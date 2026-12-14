#![forbid(unsafe_code)]
//! 100% Audio-Driven Stage A `{T, P, Q}` Seeder (`REQ-1.6`, `REQ-1.9`, `ADR-0030`,
//! `ref[train.pipeline.physics-probe]`).
//!
//! Seeds `PooledBusP` (`-1/-2 Oct` sub-octave divider + quadrature/Hilbert LFO carrier),
//! `Op-T` `transport_quads[0]` (modulated chorus/flanger, feedback comb/echo, and 4-delay
//! Schroeder FDN), and `PooledBusQ` (`zoh_rate_hz`, `beta_q`, `pre_mix` vs. `post_mix`) strictly
//! from observed `(dry, wet)` audio with zero false positives on pure-LTI cabinets/rooms or
//! smooth static analog waveshapers.

mod lfo_and_echo;

use core::f64::consts::TAU;

use dnam_train::{ErbVectorFitResult, SonaV5ModelF64};

use crate::stimulus::fft::{Complex64, fft_radix2_in_place};

use super::Pass1PhysicsHint;
use super::pooled_q::{
    PooledBusQProbeSummary, apply_pooled_q_probe_to_quantizer, probe_pooled_bus_q_from_audio,
};
use lfo_and_echo::{
    detect_dry_orthogonal_gain_lfo, detect_periodic_delay_modulation,
    maybe_seed_post_strip_op_t_echo_or_fdn, seed_chorus_transport_quad,
    seed_quadrature_carrier_lfo,
};

const SUB_OCT_WINDOW: usize = 2_048;
const SUB_OCT_HOP: usize = 1_024;

/// Telemetry summary of audio-driven Stage A `{T, P, Q}` seeding.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StageATpqSeedReport {
    /// `PooledBusQ` ZOH + staircase detection summary.
    pub pooled_q: PooledBusQProbeSummary,
    /// `true` when monophonic/narrowband `-1/-2 Oct` sub-octave synthesis was seeded on `PooledBusP`.
    pub sub_octave_seeded: bool,
    /// `true` when dry-independent periodic LFO carrier modulation was seeded on `PooledBusP`.
    pub lfo_carrier_seeded: bool,
    /// `true` when `Op-T` `transport_quads[0]` was seeded (modulated chorus, echo, or Schroeder FDN).
    pub op_t_seeded: bool,
}

/// Probes `(in_l, in_r, tgt_l, tgt_r)` and populates `model`'s `{T, P, Q}` operators on top of
/// the Pass-1 `Strip 0` `[L_4 -> M_4 -> L_5]` + `[16..64]` `1x` `T` reflection fit `vf_fit`
/// (`0` heuristics, `REQ-1.6`, `REQ-1.9`).
pub fn seed_stage_a_tpq_from_audio(
    model: &mut SonaV5ModelF64,
    audio_lr: (&[f64], &[f64], &[f64], &[f64]),
    sample_rate_hz: f64,
    hint: &Pass1PhysicsHint,
    vf_fit: Option<&ErbVectorFitResult>,
) -> StageATpqSeedReport {
    let (in_l, in_r, tgt_l, tgt_r) = audio_lr;
    let sr = if sample_rate_hz.is_finite() && sample_rate_hz >= 8_000.0 {
        sample_rate_hz
    } else {
        48_000.0
    };
    let mut rep = StageATpqSeedReport::default();

    // 1. Audio-driven PooledBusQ (`Op-N[Pre]`: ZOH sample-rate reduction + staircase quantizer).
    let q_l = probe_pooled_bus_q_from_audio(in_l, tgt_l, sr);
    let q_r = if in_l != in_r || tgt_l != tgt_r {
        probe_pooled_bus_q_from_audio(in_r, tgt_r, sr)
    } else {
        PooledBusQProbeSummary::default()
    };
    let q_best = if q_r.detected && q_r.confidence > q_l.confidence {
        q_r
    } else {
        q_l
    };
    if q_best.detected {
        apply_pooled_q_probe_to_quantizer(&mut model.pooled_q, &q_best, sr);
        rep.pooled_q = q_best;
        return rep;
    }

    // 2. Monophonic-window dry-concentrated Sub-Octave (`-1 / -2 Oct`) probe on `PooledBusP`.
    if let Some((f0_hz, alpha_oct, beta_oc2)) = detect_clean_sub_octave(in_l, tgt_l, sr) {
        model.pooled_p.crossbar_op_gains[0] = 0.50;
        model.pooled_p.op_p_fc_trk_log2_hz = (1.35 * f0_hz).clamp(80.0, 700.0).log2();
        model.pooled_p.op_p_alpha_oct = alpha_oct.clamp(0.05, 1.45);
        model.pooled_p.op_p_beta_oc2 = beta_oc2.clamp(0.01, 0.95);
        rep.sub_octave_seeded = true;
    }

    // 3. Dry-normalized LTV LFO modulation probe (Chorus / Flanger delay LFO & Rotary / AM carrier LFO).
    if !hint.confirmed_time_invariant {
        if let Some((f_lfo, mean_lag, depth_samp)) =
            detect_periodic_delay_modulation(in_l, tgt_l, sr)
        {
            seed_chorus_transport_quad(model, f_lfo, mean_lag, depth_samp, sr);
            seed_quadrature_carrier_lfo(model, f_lfo, rep.sub_octave_seeded);
            rep.op_t_seeded = true;
            rep.lfo_carrier_seeded = true;
        } else if let Some(f_lfo) = detect_dry_orthogonal_gain_lfo(in_l, tgt_l, sr, hint) {
            seed_quadrature_carrier_lfo(model, f_lfo, rep.sub_octave_seeded);
            rep.lfo_carrier_seeded = true;
        }
    }

    // 4. Post-strip residual-gated static `Op-T` Echo / Comb / Schroeder FDN seeder (`T`).
    if !rep.op_t_seeded {
        rep.op_t_seeded = maybe_seed_post_strip_op_t_echo_or_fdn(
            model,
            (in_l, in_r, tgt_l, tgt_r),
            sr,
            hint,
            vf_fit,
        );
    }

    rep
}

fn detect_clean_sub_octave(in_l: &[f64], tgt_l: &[f64], sr: f64) -> Option<(f64, f64, f64)> {
    let n = in_l.len().min(tgt_l.len());
    if n < SUB_OCT_WINDOW {
        return None;
    }
    let bin_hz = sr / (SUB_OCT_WINDOW as f64);
    let min_k = ((75.0 / bin_hz).ceil() as usize).max(4);
    let max_k = ((1_200.0 / bin_hz).floor() as usize).min(SUB_OCT_WINDOW / 6);
    if max_k <= min_k {
        return None;
    }

    let mut f0s = Vec::new();
    let mut alphas = Vec::new();
    let mut betas = Vec::new();
    let mut st = 0_usize;
    let mut windows_checked = 0_usize;
    while st + SUB_OCT_WINDOW <= n && windows_checked < 16 {
        let mut d_buf = vec![Complex64::default(); SUB_OCT_WINDOW];
        let mut w_buf = vec![Complex64::default(); SUB_OCT_WINDOW];
        for i in 0..SUB_OCT_WINDOW {
            let w = 0.5 - 0.5 * (TAU * (i as f64) / (SUB_OCT_WINDOW as f64)).cos();
            d_buf[i] = Complex64::new(in_l[st + i] * w, 0.0);
            w_buf[i] = Complex64::new(tgt_l[st + i] * w, 0.0);
        }
        fft_radix2_in_place(&mut d_buf, false);
        fft_radix2_in_place(&mut w_buf, false);

        let half = SUB_OCT_WINDOW / 2;
        let dry_pow: Vec<f64> = d_buf[..half].iter().map(|c| c.norm_sqr()).collect();
        let wet_pow: Vec<f64> = w_buf[..half].iter().map(|c| c.norm_sqr()).collect();
        let dry_tot: f64 = dry_pow[1..].iter().sum();
        let wet_tot: f64 = wet_pow[1..].iter().sum();

        if dry_tot > 1.0e-12 && wet_tot > 1.0e-12 {
            let mut best_k = min_k;
            for k in min_k..=max_k {
                if dry_pow[k] > dry_pow[best_k] {
                    best_k = k;
                }
            }
            let band = |arr: &[f64], c: usize| -> f64 {
                let lo = c.saturating_sub(1).max(1);
                let hi = (c + 1).min(half - 1);
                arr[lo..=hi].iter().sum()
            };
            let d_fund = band(&dry_pow, best_k);
            let d_sub1 = band(&dry_pow, best_k / 2);
            let d_sub2 = band(&dry_pow, (best_k / 4).max(1));

            // Strict monophonic/narrowband dry gate: fundamental dominates dry energy and dry has
            // near-zero energy at f0/2 and f0/4 (rejecting broadband pink multisine stimuli).
            if d_fund >= 0.42 * dry_tot && (d_sub1 + d_sub2) <= 1.5e-3 * d_fund {
                let w_fund = band(&wet_pow, best_k).max(1.0e-18);
                let w_sub1 = band(&wet_pow, best_k / 2);
                let w_sub2 = if best_k >= 8 {
                    band(&wet_pow, best_k / 4)
                } else {
                    0.0
                };
                if (w_sub1 + w_sub2) >= 0.022 * w_fund && (w_sub1 + w_sub2) >= 0.015 * wet_tot {
                    f0s.push((best_k as f64) * bin_hz);
                    alphas.push((w_sub1 / w_fund).sqrt());
                    betas.push((w_sub2 / w_fund).sqrt());
                }
            }
        }
        st += SUB_OCT_HOP;
        windows_checked += 1;
    }

    if f0s.is_empty() {
        None
    } else {
        Some((
            median_vec(&mut f0s),
            median_vec(&mut alphas).max(0.05),
            median_vec(&mut betas).max(0.02),
        ))
    }
}

fn median_vec(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    let m = v.len();
    if m % 2 == 1 {
        v[m / 2]
    } else {
        0.5 * (v[m / 2 - 1] + v[m / 2])
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use dnam_train::ErbVectorFitConfig;

    use super::*;

    #[test]
    fn test_stage_a_tpq_seeder_detects_sub_octave_chorus_tremolo_echo_and_ignores_lti_and_tanh() {
        let sr = 48_000.0;
        let n = 16_384;

        // 1. Clean LTI cab + early reflection & smooth tanh waveshaper -> zero TPQ false positives.
        let mut rng = 0x1234_5678_9ABC_DEF0_u64;
        let broadband: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let wn = (((rng >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5) * 0.4;
                let burst = 0.35 + 0.65 * (0.5 * (1.0 + (TAU * 2.2 * t).sin()));
                burst * (wn + 0.25 * (TAU * 310.0 * t).sin() + 0.20 * (TAU * 1_450.0 * t).cos())
            })
            .collect();
        let g = (PI * 2_800.0 / sr).tan();
        let mut s = 0.0_f64;
        let lti_cab: Vec<f64> = broadband
            .iter()
            .map(|&u| {
                let v = (u - s) / (1.0 + g);
                let lp = g * v + s;
                s = g * v + lp;
                lp
            })
            .collect();
        let mut m_lti = SonaV5ModelF64::new(sr);
        let fit_lti = dnam_train::seed_v5_acoustic_and_temporal_from_audio(
            &mut m_lti,
            &broadband,
            &broadband,
            &lti_cab,
            &lti_cab,
            &ErbVectorFitConfig {
                core_os_delay_samples: 0.0,
                ..ErbVectorFitConfig::default()
            },
        )
        .unwrap();
        let rep_lti = seed_stage_a_tpq_from_audio(
            &mut m_lti,
            (&broadband, &broadband, &lti_cab, &lti_cab),
            sr,
            &Pass1PhysicsHint {
                confirmed_time_invariant: true,
                ..Pass1PhysicsHint::default()
            },
            Some(&fit_lti),
        );
        assert!(!rep_lti.pooled_q.detected && !rep_lti.sub_octave_seeded && !rep_lti.op_t_seeded);

        let tanh_wet: Vec<f64> = broadband.iter().map(|&x| (3.8 * x).tanh() * 0.65).collect();
        let mut m_tanh = SonaV5ModelF64::new(sr);
        let rep_tanh = seed_stage_a_tpq_from_audio(
            &mut m_tanh,
            (&broadband, &broadband, &tanh_wet, &tanh_wet),
            sr,
            &Pass1PhysicsHint::default(),
            None,
        );
        assert!(
            !rep_tanh.pooled_q.detected
                && !rep_tanh.sub_octave_seeded
                && !rep_tanh.lfo_carrier_seeded
                && !rep_tanh.op_t_seeded
        );

        // 2. Monophonic Sub-Octave (`f0 = 220 Hz` -> `-1 Oct 110 Hz` + `-2 Oct 55 Hz`).
        let dry_mono: Vec<f64> = (0..n)
            .map(|i| 0.50 * (TAU * 220.0 * (i as f64) / sr).sin())
            .collect();
        let wet_sub: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.50 * (TAU * 220.0 * t).sin()
                    + 0.30 * (TAU * 110.0 * t).sin()
                    + 0.16 * (TAU * 55.0 * t).sin()
            })
            .collect();
        let mut m_sub = SonaV5ModelF64::new(sr);
        let rep_sub = seed_stage_a_tpq_from_audio(
            &mut m_sub,
            (&dry_mono, &dry_mono, &wet_sub, &wet_sub),
            sr,
            &Pass1PhysicsHint::default(),
            None,
        );
        assert!(rep_sub.sub_octave_seeded);
        assert!(m_sub.pooled_p.crossbar_op_gains[0] > 0.20);
        assert!(m_sub.pooled_p.op_p_alpha_oct > 0.20);

        // 3. Modulated Chorus (`180`-sample delay modulated at `2.2 Hz` by `±14` samples).
        let wet_chorus: Vec<f64> = (0..n)
            .map(|i| {
                let d = 180.0 + 14.0 * (TAU * 2.2 * (i as f64) / sr).sin();
                let di = d.floor() as usize;
                let frac = d - (di as f64);
                let del = if i > di + 1 {
                    (1.0 - frac) * broadband[i - di] + frac * broadband[i - di - 1]
                } else {
                    0.0
                };
                0.65 * broadband[i] + 0.55 * del
            })
            .collect();
        let mut m_ch = SonaV5ModelF64::new(sr);
        let rep_ch = seed_stage_a_tpq_from_audio(
            &mut m_ch,
            (&broadband, &broadband, &wet_chorus, &wet_chorus),
            sr,
            &Pass1PhysicsHint::default(),
            None,
        );
        assert!(rep_ch.op_t_seeded && rep_ch.lfo_carrier_seeded);
        assert!((m_ch.transport_quads[0].lfo_rate_hz - 2.2).abs() < 0.45);

        // 4. Dry-orthogonal Tremolo / AM Carrier LFO (`4.2 Hz` gain modulation).
        let wet_trem: Vec<f64> = (0..n)
            .map(|i| {
                let g_am = 0.65 + 0.30 * (TAU * 4.2 * (i as f64) / sr).sin();
                g_am * broadband[i]
            })
            .collect();
        let mut m_tr = SonaV5ModelF64::new(sr);
        let rep_tr = seed_stage_a_tpq_from_audio(
            &mut m_tr,
            (&broadband, &broadband, &wet_trem, &wet_trem),
            sr,
            &Pass1PhysicsHint::default(),
            None,
        );
        assert!(rep_tr.lfo_carrier_seeded && !rep_tr.op_t_seeded);
        assert!((m_tr.pooled_p.phasor_freq_hz[0] - 4.2).abs() < 0.45);

        // 5. Long Feedback Echo (`3,200`-sample = `66.7 ms` beyond reflection window, `g_fb = 0.45`).
        let mut wet_echo = vec![0.0_f64; n];
        for i in 0..n {
            let fb = if i >= 3_200 {
                0.45 * wet_echo[i - 3_200]
            } else {
                0.0
            };
            wet_echo[i] = broadband[i] + fb;
        }
        let mut m_ec = SonaV5ModelF64::new(sr);
        let rep_ec = seed_stage_a_tpq_from_audio(
            &mut m_ec,
            (&broadband, &broadband, &wet_echo, &wet_echo),
            sr,
            &Pass1PhysicsHint {
                confirmed_time_invariant: true,
                ..Pass1PhysicsHint::default()
            },
            None,
        );
        assert!(rep_ec.op_t_seeded);
        assert!((m_ec.transport_quads[0].delay_samples[0] - 3_200.0).abs() < 8.0);

        // 6. Multi-tap diffuse reverb tail (`rt60_s = 0.85 s`) exercises 4-delay Schroeder FDN seeding.
        let mut wet_fdn = broadband.clone();
        for &(d_tap, g_tap) in &[(1_360_usize, 0.42), (1_930, -0.34), (2_690, 0.28)] {
            for i in d_tap..n {
                wet_fdn[i] += g_tap * broadband[i - d_tap];
            }
        }
        let mut m_fdn = SonaV5ModelF64::new(sr);
        let rep_fdn = seed_stage_a_tpq_from_audio(
            &mut m_fdn,
            (&broadband, &broadband, &wet_fdn, &wet_fdn),
            sr,
            &Pass1PhysicsHint {
                confirmed_time_invariant: true,
                rt60_s: Some(0.85),
                ..Pass1PhysicsHint::default()
            },
            None,
        );
        assert!(rep_fdn.op_t_seeded);
        assert!(m_fdn.transport_quads[0].fb_psi > 0.0);
    }
}
