//! Data-driven audio-only discovery of off-center `Op-T` echo (`Quad 0`) and long-horizon
//! autonomous sub-`16 Hz` LFO (`Pooled P`) structure across `{StarCenter} U K_anchor`
//! (`ADR-0030`, `REQ-1.6`, `REQ-1.9`, `ref[train.pipeline.backbone-trajectory-opt]`).

use core::f64::consts::TAU;

use crate::control::stability::MIN_DELAY_STANDALONE_SAMP;
use crate::solver::gra::GraControlStem;
use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::is_op_t_quad_active;
use crate::solver::seeders::{detect_gcc_phat_cepstrum_peaks, scaled_gcc_max_lag};

/// Detects an autonomous periodic LFO rate (`0.25..16.0 Hz`) from the input-normalized block gain
/// ratio `E_y[b] / E_u[b]` after projecting out physical compression and multi-timescale sag/release
/// dynamics (`80 ms`, `220 ms`, `750 ms`) via local first-difference non-positive coordinate descent,
/// preventing bursty dry stimuli from false-triggering `Pooled P` phasors on unmodulated amps.
pub(super) fn detect_autonomous_gain_ratio_lfo_hz(
    dry: &[f64],
    target: &[f64],
    sample_rate_hz: f64,
    pdc_samples: usize,
) -> Option<f64> {
    let n = dry.len().min(target.len());
    if n <= pdc_samples + 4_096 {
        return None;
    }
    let hop = ((sample_rate_hz / 250.0).round() as usize).max(16);
    let m_blocks = (n - pdc_samples) / hop;
    if m_blocks < 32 {
        return None;
    }
    let env_sr = sample_rate_hz / (hop as f64);

    // Two-stage cascaded 24 Hz anti-aliasing envelope lowpass (`> 60..105 dB` audio-harmonic
    // rejection prior to 250 Hz decimation so nonlinear `k * f0` harmonics never alias into LFO bins),
    // paired with 3 causal multi-timescale IIR envelope followers (`80 ms`, `220 ms`, `750 ms`).
    let alpha_aa = (-TAU * 24.0 / sample_rate_hz).exp();
    let one_m_a = 1.0 - alpha_aa;
    let alpha_fast = (-1.0 / (0.080 * env_sr)).exp();
    let alpha_med = (-1.0 / (0.220 * env_sr)).exp();
    let alpha_slow = (-1.0 / (0.750 * env_sr)).exp();
    let settle_blocks = ((0.035 * env_sr).ceil() as usize).min(m_blocks / 6);
    let mut u1 = dry[0].abs();
    let mut u2 = u1;
    let mut y1 = target[pdc_samples].abs();
    let mut y2 = y1;
    let mut e_fast = 0.0_f64;
    let mut e_med = 0.0_f64;
    let mut e_slow = 0.0_f64;

    let mut eu = Vec::with_capacity(m_blocks);
    let mut ey = Vec::with_capacity(m_blocks);
    let mut env_basis = Vec::with_capacity(m_blocks);
    let mut mean_u = 0.0_f64;
    for b in 0..m_blocks {
        let u_base = b * hop;
        let y_base = pdc_samples + u_base;
        for k in 0..hop {
            let au = dry[u_base + k].abs();
            let ay = target[y_base + k].abs();
            u1 = alpha_aa * u1 + one_m_a * au;
            u2 = alpha_aa * u2 + one_m_a * u1;
            y1 = alpha_aa * y1 + one_m_a * ay;
            y2 = alpha_aa * y2 + one_m_a * y1;
        }
        e_fast = alpha_fast * e_fast + (1.0 - alpha_fast) * u2;
        e_med = alpha_med * e_med + (1.0 - alpha_med) * u2;
        e_slow = alpha_slow * e_slow + (1.0 - alpha_slow) * u2;
        if b >= settle_blocks {
            mean_u += u2;
            eu.push(u2);
            ey.push(y2);
            env_basis.push([u2, e_fast, e_med, e_slow]);
        }
    }
    let m_blocks = eu.len();
    if m_blocks < 24 {
        return None;
    }
    let obs_duration_s = (m_blocks as f64) / env_sr;
    mean_u /= m_blocks as f64;
    if mean_u <= 1.0e-7 {
        return None;
    }

    // Build settled active block observations `(t_b, psi_b[0..4], ell_b = ln(E_y[b] / E_u[b]))`,
    // masking out `~28 ms` (`settle_step_blocks`) across steep input envelope jumps so the 2-pole
    // 24 Hz envelope lowpass is quasi-stationary on every retained block.
    const COMP_DIM: usize = 4;
    let u_floor = 0.15 * mean_u;
    let y_floor = 1.0e-9 * mean_u;
    let settle_step_blocks = ((0.028 * env_sr).ceil() as usize).clamp(3, 10);
    let mut act_t = Vec::with_capacity(m_blocks);
    let mut act_psi = Vec::with_capacity(m_blocks);
    let mut act_ell = Vec::with_capacity(m_blocks);
    for b in 0..m_blocks {
        let mut step_settled = eu[b] >= u_floor && ey[b] > y_floor;
        if step_settled {
            let lookback = b.saturating_sub(settle_step_blocks);
            for &eu_prev in &eu[lookback..b] {
                if eu_prev <= 1.0e-12 || (eu[b] / eu_prev).ln().abs() > 0.12 {
                    step_settled = false;
                    break;
                }
            }
        }
        if step_settled {
            act_t.push((b as f64) / env_sr);
            act_psi.push(env_basis[b]);
            act_ell.push((ey[b] / eu[b]).ln());
        }
    }
    let n_act = act_t.len();
    if n_act < 24 {
        return None;
    }
    let n_act_f = n_act as f64;

    // Center `psi[0..4]` and `ell` (eliminating the intercept `c_0` exactly) and solve the null
    // pure-compression/sag model `H_0: min_{w <= 0} ||ell_c - Psi_c w||_2^2`.
    let mean_ell = act_ell.iter().sum::<f64>() / n_act_f;
    let mut mean_psi = [0.0_f64; COMP_DIM];
    for p in &act_psi {
        for m in 0..COMP_DIM {
            mean_psi[m] += p[m];
        }
    }
    for m in &mut mean_psi {
        *m /= n_act_f;
    }
    for (p, ell) in act_psi.iter_mut().zip(act_ell.iter_mut()) {
        *ell -= mean_ell;
        for m in 0..COMP_DIM {
            p[m] -= mean_psi[m];
        }
    }

    let mut g_pp = [[0.0_f64; COMP_DIM]; COMP_DIM];
    let mut g_pl = [0.0_f64; COMP_DIM];
    let mut s_ll = 0.0_f64;
    for (p, &ell) in act_psi.iter().zip(&act_ell) {
        s_ll += ell * ell;
        for m in 0..COMP_DIM {
            g_pl[m] += p[m] * ell;
            for k in 0..COMP_DIM {
                g_pp[m][k] += p[m] * p[k];
            }
        }
    }

    let solve_nonpos_ssr =
        |gram: &[[f64; COMP_DIM]; COMP_DIM], rhs: &[f64; COMP_DIM], tot_sq: f64| -> f64 {
            let trace: f64 = (0..COMP_DIM).map(|m| gram[m][m].max(0.0)).sum();
            let ridge = 1.0e-9 * (trace / (COMP_DIM as f64)).max(1.0e-12);
            let mut w = [0.0_f64; COMP_DIM];
            for _ in 0..32 {
                for m in 0..COMP_DIM {
                    let diag = gram[m][m] + ridge;
                    if diag > 1.0e-18 {
                        let mut r_m = rhs[m];
                        for (k, &wk) in w.iter().enumerate() {
                            if k != m {
                                r_m -= gram[m][k] * wk;
                            }
                        }
                        w[m] = (r_m / diag).min(0.0);
                    }
                }
            }
            // SSR = y^T y - 2 w^T rhs + w^T G w
            let mut quad = tot_sq;
            for m in 0..COMP_DIM {
                quad -= 2.0 * w[m] * rhs[m];
                for k in 0..COMP_DIM {
                    quad += w[m] * gram[m][k] * w[k];
                }
            }
            quad.max(0.0)
        };

    let ssr_0 = solve_nonpos_ssr(&g_pp, &g_pl, s_ll);
    let null_rms = (ssr_0 / n_act_f).sqrt();
    if null_rms < 0.03 || ssr_0 <= 1.0e-15 {
        return None;
    }

    // Joint Schur-complement profile likelihood `H_1(f)`: project both `ell_c` and `Psi_c`
    // orthogonal to centered `{cos(2*pi*f*t), sin(2*pi*f*t)}` and minimize over `w <= 0`.
    // At the true LFO frequency `f_0`, `SSR_1(f_0) -> 0` (`R_partial^2 -> 1`) without bias from
    // simultaneous B+ sag, optical release, or bursty input level gates across any LFO phase.
    let eval_joint_partial_r2 = |freq_hz: f64| -> f64 {
        let w = TAU * freq_hz;
        let mut sum_c = 0.0_f64;
        let mut sum_s = 0.0_f64;
        for &t in &act_t {
            let (s, c) = (w * t).sin_cos();
            sum_c += c;
            sum_s += s;
        }
        let mean_c = sum_c / n_act_f;
        let mean_s = sum_s / n_act_f;
        let mut s_cc = 0.0_f64;
        let mut s_ss = 0.0_f64;
        let mut s_cs = 0.0_f64;
        let mut c_p = [0.0_f64; COMP_DIM];
        let mut s_p = [0.0_f64; COMP_DIM];
        let mut c_l = 0.0_f64;
        let mut s_l = 0.0_f64;
        for i in 0..n_act {
            let (s, c) = (w * act_t[i]).sin_cos();
            let dc = c - mean_c;
            let ds = s - mean_s;
            s_cc += dc * dc;
            s_ss += ds * ds;
            s_cs += dc * ds;
            let p = &act_psi[i];
            for m in 0..COMP_DIM {
                c_p[m] += dc * p[m];
                s_p[m] += ds * p[m];
            }
            let ell = act_ell[i];
            c_l += dc * ell;
            s_l += ds * ell;
        }
        let det = s_cc * s_ss - s_cs * s_cs;
        if det <= 1.0e-12 {
            return 0.0;
        }
        let inv_det = 1.0 / det;
        let inv_00 = s_ss * inv_det;
        let inv_01 = -s_cs * inv_det;
        let inv_11 = s_cc * inv_det;

        let mut g_perp = g_pp;
        let mut rhs_perp = g_pl;
        for m in 0..COMP_DIM {
            let q_c = inv_00 * c_p[m] + inv_01 * s_p[m];
            let q_s = inv_01 * c_p[m] + inv_11 * s_p[m];
            rhs_perp[m] -= q_c * c_l + q_s * s_l;
            for k in 0..COMP_DIM {
                g_perp[m][k] -= q_c * c_p[k] + q_s * s_p[k];
            }
        }
        let tot_perp =
            (s_ll - (inv_00 * c_l * c_l + 2.0 * inv_01 * c_l * s_l + inv_11 * s_l * s_l)).max(0.0);
        let ssr_1 = solve_nonpos_ssr(&g_perp, &rhs_perp, tot_perp);
        (1.0 - ssr_1 / ssr_0).clamp(0.0, 1.0)
    };

    let df = (1.0 / (8.0 * obs_duration_s)).clamp(0.02, 0.16);
    let min_hz = (1.00 / obs_duration_s).max(0.25);
    let max_hz = 16.0_f64;
    if min_hz >= max_hz {
        return None;
    }
    let f_start = (min_hz - df).max(0.12);
    let num_grid = (((max_hz - f_start) / df).ceil() as usize) + 2;
    let mut freqs = Vec::with_capacity(num_grid);
    let mut r2s = Vec::with_capacity(num_grid);
    for k in 0..num_grid {
        let f = f_start + (k as f64) * df;
        if f > max_hz + df {
            break;
        }
        freqs.push(f);
        r2s.push(eval_joint_partial_r2(f));
    }
    if r2s.len() < 3 {
        return None;
    }

    let mut best_k = 0_usize;
    let mut best_r2 = 0.0_f64;
    for k in 1..(r2s.len() - 1) {
        if freqs[k] < min_hz || freqs[k] > max_hz {
            continue;
        }
        let r2 = r2s[k];
        if r2 > r2s[k - 1] && r2 >= r2s[k + 1] && r2 > best_r2 {
            best_r2 = r2;
            best_k = k;
        }
    }
    if best_k == 0 || best_r2 < 0.70 {
        return None;
    }

    let r_m1 = r2s[best_k - 1];
    let r_0 = best_r2;
    let r_p1 = r2s[best_k + 1];
    let denom = r_m1 - 2.0 * r_0 + r_p1;
    let delta = if denom.abs() > 1.0e-12 {
        (0.5 * (r_m1 - r_p1) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let freq_hz = (freqs[best_k] + delta * df).clamp(0.25, 16.0);
    Some(freq_hz)
}

/// Data-driven audio-only discovery of off-center `Op-T` echo (`Quad 0`) and sub-`16 Hz` LFO
/// (`Pooled P`) structure across `{StarCenter} U K_anchor` when `StarCenter` alone is dry
/// (`Mix = 0`) or unmodulated (`Depth = 0`) (`REQ-1.6`, `REQ-1.9`, zero control-name heuristics).
pub(super) fn discover_off_center_echo_and_lfo_seeds(
    model: &mut SonaV5ModelF64,
    stems: &[GraControlStem<'_>],
    star_idx: usize,
    anchor_indices: &[usize],
    sample_rate_hz: f64,
    warmup_frames: usize,
    pdc_samples: usize,
) -> bool {
    let mut seeded_op_t = is_op_t_quad_active(&model.transport_quads[0]);
    let star = &stems[star_idx];
    let star_n = star
        .dry_l
        .len()
        .min(star.dry_r.len())
        .min(star.target_l.len())
        .min(star.target_r.len());

    // 1. Off-center delay / echo discovery when StarCenter has no active TransportQuad 0.
    if !seeded_op_t {
        let mut best_lag = 0_usize;
        let mut best_rho = 0.0_f64;
        let mut second_lag_opt: Option<f64> = None;
        for &idx in anchor_indices {
            if idx == star_idx {
                continue;
            }
            let s = &stems[idx];
            let n = star_n
                .min(s.dry_l.len())
                .min(s.dry_r.len())
                .min(s.target_l.len())
                .min(s.target_r.len())
                .min(65_536);
            if n < 512 {
                continue;
            }
            let diff_l: Vec<f64> = (0..n).map(|i| s.target_l[i] - star.target_l[i]).collect();
            let diff_r: Vec<f64> = (0..n).map(|i| s.target_r[i] - star.target_r[i]).collect();
            let max_lag = scaled_gcc_max_lag(n, sample_rate_hz).min(n / 2);
            let gcc = detect_gcc_phat_cepstrum_peaks(
                &s.dry_l[..n],
                &s.dry_r[..n],
                &diff_l,
                &diff_r,
                warmup_frames.min(n / 4),
                max_lag,
            );
            let min_echo_lag = ((0.002 * sample_rate_hz).round() as usize).max(48);
            if gcc.top_lag >= min_echo_lag
                && gcc.phat_z >= 5.5
                && gcc.res_xy_rho_at_top_lag.abs() > best_rho
                && gcc.res_xy_rho_at_top_lag.abs() >= 0.10
            {
                best_rho = gcc.res_xy_rho_at_top_lag.abs();
                best_lag = gcc.top_lag;
                second_lag_opt = gcc.peaks.iter().map(|&(l, _)| l).find(|&l| {
                    (l - (best_lag as f64)).abs() >= 24.0 && l >= MIN_DELAY_STANDALONE_SAMP
                });
            }
        }
        if best_lag > 0 {
            let d0 = (best_lag as f64).max(MIN_DELAY_STANDALONE_SAMP);
            let d1 = second_lag_opt.unwrap_or((1.5 * d0).min(240_000.0));
            let q0 = &mut model.transport_quads[0];
            q0.delay_samples = [d0, d1, (2.0 * d0).min(240_000.0), (d0 + d1).min(240_000.0)];
            q0.input_gains = [0.35, 0.20, 0.12, 0.08];
            q0.wet_tap_l = [0.35, 0.18, 0.10, 0.06];
            q0.wet_tap_r = [0.35, 0.18, 0.10, 0.06];
            q0.g_loop = 0.28;
            q0.damp_pole = 0.25;
            // Drive Quad 0 strictly from `y_strips` (`quad_uin_send = 0.0`) so dry `StarCenter`
            // (`Mix = 0`, `y_strips = 0, G_di = 1`) maintains 0-ULP zero echo leakage!
            model.temporal_route.quad_uin_send = 0.0;
            seeded_op_t = true;
        }
    }

    // 2. Long-window (`>= 32,768` frames) autonomous sub-16 Hz LFO discovery across StarCenter & anchors.
    let p_has_phasor = model.pooled_p.phasor_freq_hz.iter().any(|&f| f > 1.0e-4);
    if !p_has_phasor {
        let mut check_indices = Vec::with_capacity(1 + anchor_indices.len());
        check_indices.push(star_idx);
        for &idx in anchor_indices {
            if idx != star_idx {
                check_indices.push(idx);
            }
        }
        let mut detected_hz = None;
        for idx in check_indices {
            let s = &stems[idx];
            let n = s.dry_l.len().min(s.target_l.len()).min(131_072);
            if n < 8_192 {
                continue;
            }
            if let Some(f0) = detect_autonomous_gain_ratio_lfo_hz(
                &s.dry_l[..n],
                &s.target_l[..n],
                sample_rate_hz,
                pdc_samples,
            ) {
                detected_hz = Some(f0);
                break;
            }
        }
        if let Some(f0) = detected_hz {
            let f1 = (2.0 * f0).clamp(0.5, 16.0);
            model.pooled_p.crossbar_op_gains[0] = 0.50;
            model.pooled_p.phasor_freq_hz = [f0, f1, 0.0, 0.0];
            model.pooled_p.carrier_basis_w[0][0] = 0.65;
            model.pooled_p.carrier_basis_w[1][1] = 0.65;
            model.pooled_p.carrier_basis_w[2][2] = 0.45;
            model.pooled_p.carrier_basis_w[2][3] = 0.45;
            // Couple Pooled P carriers gently into Strip 0 Atom D (`w_p` AM) and Atom L (`p_w_g` FM).
            model.strips[0].stages_d[0].w_p = [0.20, 0.20, 0.0, 0.0];
            model.strips[0].stages_l[1].p_w_g = [0.15, -0.15, 0.0, 0.0];
        }
    }

    seeded_op_t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lfo_detector_recovers_sub_hz_05hz_and_15hz_across_phases_with_zero_sag_false_positives()
    {
        let sr = 48_000.0;

        // 1. 120,000-frame (2.5 s) window with 0.50 Hz LFO (2,000 ms period) + 800 ms optical release
        //    over a multi-level bursty dry envelope.
        let n_long = 120_000_usize;
        let dry_long: Vec<f64> = (0..n_long)
            .map(|i| {
                let t = (i as f64) / sr;
                let gate = if i < 45_000 {
                    0.75
                } else if i < 85_000 {
                    0.18
                } else {
                    0.55
                };
                gate * (0.55 * (TAU * 196.0 * t).sin() + 0.30 * (TAU * 588.0 * t).cos())
            })
            .collect();
        let alpha_opt = (-1.0 / (0.800 * sr)).exp();
        let synth = |dry: &[f64], alpha_env: f64, lfo_hz: Option<(f64, f64)>| -> Vec<f64> {
            let mut env = 0.0_f64;
            let mut out = vec![0.0_f64; dry.len()];
            for i in 3..dry.len() {
                let x = dry[i - 3];
                env = alpha_env * env + (1.0 - alpha_env) * x.abs();
                let t = (i as f64) / sr;
                let lfo = match lfo_hz {
                    Some((f, phase)) => 1.0 + 0.30 * (TAU * f * t + phase).sin(),
                    None => 1.0,
                };
                let sag = 1.0 / (1.0 + 1.6 * env);
                out[i] = (1.3 * x * sag).tanh() * lfo;
            }
            out
        };

        let y_05hz = synth(&dry_long, alpha_opt, Some((0.50, 0.0)));
        let f_05 = detect_autonomous_gain_ratio_lfo_hz(&dry_long, &y_05hz, sr, 0)
            .expect("2.5 s macro window must detect 0.50 Hz LFO over 800 ms optical release");
        assert!(
            (f_05 - 0.50).abs() <= 0.12,
            "expected ~0.50 Hz sub-Hz LFO, got {f_05}"
        );

        let y_opt_only = synth(&dry_long, alpha_opt, None);
        assert_eq!(
            detect_autonomous_gain_ratio_lfo_hz(&dry_long, &y_opt_only, sr, 0),
            None,
            "pure 800 ms optical compressor without LFO must not false-trigger Pooled P"
        );

        // 2. 36,864-frame (768 ms) window with a 6x bursty step gate at 350 ms (`16,800` frames) +
        //    1.50 Hz LFO + 180 ms sag across phases 0 and pi, plus pure 180 ms sag check.
        let n_36k = 36_864_usize;
        let dry_36k: Vec<f64> = (0..n_36k)
            .map(|i| {
                let t = (i as f64) / sr;
                let gate = if i < 16_800 { 0.72 } else { 0.12 };
                gate * (0.55 * (TAU * 196.0 * t).sin() + 0.30 * (TAU * 588.0 * t).cos())
            })
            .collect();
        let alpha_sag = (-1.0 / (0.180 * sr)).exp();
        for phase in [0.0, core::f64::consts::FRAC_PI_2, core::f64::consts::PI] {
            let y_15 = synth(&dry_36k, alpha_sag, Some((1.50, phase)));
            let f_15 = detect_autonomous_gain_ratio_lfo_hz(&dry_36k, &y_15, sr, 0)
                .expect("36,864-frame macro window must detect 1.50 Hz LFO across 6x bursty gate");
            assert!(
                (f_15 - 1.50).abs() <= 0.25,
                "phase {phase}: expected ~1.50 Hz, got {f_15}"
            );
        }
        let y_sag_only = synth(&dry_36k, alpha_sag, None);
        assert_eq!(
            detect_autonomous_gain_ratio_lfo_hz(&dry_36k, &y_sag_only, sr, 0),
            None,
            "pure 180 ms B+ sag without LFO must not false-trigger Pooled P"
        );
    }
}
