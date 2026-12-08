//! Exact `51`-parameter `SensoryQuad` (`Op-M/N[Sense]`) sidechain envelope follower + stereo VCA
//! forward evaluator and ZOH-coupled reverse-time BPTT adjoints matching `dnam_vm::graph::sensory`
//! (`ref[dsp.router.ballistic-envelope-bank]`, `ref[train.pipeline.backbone-trajectory-opt]`).

mod lanes;

pub(crate) use lanes::SensoryQuadGrads;
use lanes::{LaneCoeff, clamp_finite, soft_rect_zero_dc_f64};

use super::super::model::SonaModelF64;

/// Evaluates `SensoryQuad` sidechain sensing + uniform stereo VCA gain over `(in_l, in_r)` and
/// optionally executes reverse-time BPTT into [`SensoryQuadGrads`] and `(grad_in_l, grad_in_r)`.
pub(crate) fn eval_sensory_quad_and_adjoint(
    model: &SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
    d_out_opt: Option<(&[f64], &[f64])>,
    mut grad_in_opt: Option<(&mut [f64], &mut [f64])>,
) -> (Vec<f64>, Vec<f64>, SensoryQuadGrads) {
    let n = in_l.len().min(in_r.len());
    if n == 0 {
        return (Vec::new(), Vec::new(), SensoryQuadGrads::default());
    }
    let sr = if model.sample_rate_hz.is_finite() && model.sample_rate_hz > 0.0 {
        model.sample_rate_hz
    } else {
        48_000.0
    };
    let rho = (48_000.0 / sr).clamp(0.125, 8.0);
    let lanes: [LaneCoeff; 4] = core::array::from_fn(|l| LaneCoeff::from_model(model, l, rho));
    let vca_bias = clamp_finite(model.sense_vca_bias, -1.0, 1.0, 0.0);
    let vca_bias_open = model.sense_vca_bias.is_finite() && model.sense_vca_bias.abs() < 1.0;
    let peak_rms_mix = clamp_finite(model.sense_peak_rms_mix, 0.0, 1.0, 0.0);
    let peak_rms_mix_open =
        model.sense_peak_rms_mix.is_finite() && (0.0..1.0).contains(&model.sense_peak_rms_mix);
    let theta_lin = clamp_finite(model.sense_vca_theta_lin, 0.0, 1.0e9, 0.0);
    let theta_lin_open =
        model.sense_vca_theta_lin.is_finite() && (0.0..1.0e9).contains(&model.sense_vca_theta_lin);
    let c_knee = clamp_finite(model.sense_vca_c_knee, 1.0e-12, 1.0e6, 1.0);
    let c_knee_open = model.sense_vca_c_knee.is_finite()
        && model.sense_vca_c_knee > 1.0e-12
        && model.sense_vca_c_knee < 1.0e6;
    let l_scale = clamp_finite(model.sense_vca_l_scale, -40.0, 40.0, 0.0);
    let l_scale_open = model.sense_vca_l_scale.is_finite() && model.sense_vca_l_scale.abs() < 40.0;
    let s_slope = clamp_finite(model.sense_vca_s_slope, -32.0, 32.0, 0.0);
    let s_slope_open = model.sense_vca_s_slope.is_finite() && model.sense_vca_s_slope.abs() < 32.0;
    let b_makeup = clamp_finite(model.sense_vca_b_makeup, -5.0, 4.0, 0.0);
    let b_tot_raw = b_makeup + vca_bias;
    let b_tot = b_tot_raw.clamp(-5.0, 4.0);
    let b_tot_open = vca_bias_open && b_tot_raw > -5.0 && b_tot_raw < 4.0;
    let b_makeup_open = model.sense_vca_b_makeup.is_finite()
        && model.sense_vca_b_makeup > -5.0
        && model.sense_vca_b_makeup < 4.0
        && b_tot_raw > -5.0
        && b_tot_raw < 4.0;

    let is_bypass = lanes.iter().all(|c| c.vca_w == 0.0) && b_tot == 0.0 && s_slope == 0.0;
    let need_adj = d_out_opt.is_some();
    if is_bypass && !need_adj {
        return (
            in_l[..n].to_vec(),
            in_r[..n].to_vec(),
            SensoryQuadGrads::default(),
        );
    }

    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];
    let mut s1_arr = [0.0_f64; 4];
    let mut s2_arr = [0.0_f64; 4];
    let mut lru_v_arr = [0.0_f64; 4];

    // Forward state trace stored only when computing adjoints.
    let mut vca_dot_hist = if need_adj {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };
    let mut u_s_hist = if need_adj {
        vec![[0.0_f64; 4]; n]
    } else {
        Vec::new()
    };
    let mut s1_prev_hist = if need_adj {
        vec![[0.0_f64; 4]; n]
    } else {
        Vec::new()
    };
    let mut s2_prev_hist = if need_adj {
        vec![[0.0_f64; 4]; n]
    } else {
        Vec::new()
    };
    let mut s_sense_hist = if need_adj {
        vec![[0.0_f64; 4]; n]
    } else {
        Vec::new()
    };
    let mut v_prev_hist = if need_adj {
        vec![[0.0_f64; 4]; n]
    } else {
        Vec::new()
    };
    let mut e_raw_hist = if need_adj {
        vec![[0.0_f64; 4]; n]
    } else {
        Vec::new()
    };
    let mut env_hist = if need_adj {
        vec![[0.0_f64; 4]; n]
    } else {
        Vec::new()
    };

    for t in 0..n {
        let xl = in_l[t];
        let xr = in_r[t];
        let mut vca_dot = 0.0_f64;
        for (l, c) in lanes.iter().enumerate() {
            let u_s = c.in_l * xl + c.in_r * xr;
            let (s1_prev, s2_prev, v_prev) = (s1_arr[l], s2_arr[l], lru_v_arr[l]);
            let v3 = u_s - s2_prev;
            let v1 = c.a1 * s1_prev + c.a2 * v3;
            let v2 = s2_prev + c.a2 * s1_prev + c.a3 * v3;
            s1_arr[l] = 2.0 * v1 - s1_prev;
            s2_arr[l] = 2.0 * v2 - s2_prev;
            let hp = u_s - c.k * v1 - v2;
            let s_sense = c.tone_lp * v2 + c.tone_bp * v1 + c.tone_hp * hp;
            let decayed = c.rel_eff * v_prev;
            let rect_abs = s_sense.abs();
            let rect = if peak_rms_mix <= 0.0 {
                rect_abs
            } else {
                rect_abs + peak_rms_mix * (s_sense * s_sense - rect_abs)
            };
            let z_arg = rect - c.kappa * decayed;
            let (phi, _) = soft_rect_zero_dc_f64(z_arg);
            let e_raw = decayed + (1.0 - c.atk_eff) * phi;
            lru_v_arr[l] = e_raw;
            let e_det = if peak_rms_mix <= 0.0 || e_raw <= 0.0 {
                if peak_rms_mix <= 0.0 {
                    e_raw
                } else {
                    (1.0 - peak_rms_mix) * e_raw
                }
            } else {
                e_raw + peak_rms_mix * (e_raw.sqrt() - e_raw)
            };
            vca_dot += c.vca_w * e_det;

            if need_adj {
                u_s_hist[t][l] = u_s;
                s1_prev_hist[t][l] = s1_prev;
                s2_prev_hist[t][l] = s2_prev;
                s_sense_hist[t][l] = s_sense;
                v_prev_hist[t][l] = v_prev;
                e_raw_hist[t][l] = e_raw;
                env_hist[t][l] = e_det;
            }
        }
        let e_proj = clamp_finite(vca_dot, 0.0, 1.0e9, 0.0);
        let excess_lin = e_proj - theta_lin;
        let e_excess = excess_lin.max(0.0) + c_knee;
        let oct = e_excess.log2() - l_scale;
        let exp_arg = (b_tot - s_slope * oct.max(0.0)).clamp(-5.0, 4.0);
        let g_in = exp_arg.exp2();
        out_l[t] = g_in * xl;
        out_r[t] = g_in * xr;
        if need_adj {
            vca_dot_hist.push(vca_dot);
        }
    }

    let mut grads = SensoryQuadGrads::default();
    if let Some((gl, gr)) = d_out_opt {
        let mut adj_v_next = [0.0_f64; 4];
        let mut adj_s1_next = [0.0_f64; 4];
        let mut adj_s2_next = [0.0_f64; 4];
        let mut d_g_eff = [0.0_f64; 4];
        let mut d_rel_eff = [0.0_f64; 4];
        let mut d_atk_eff = [0.0_f64; 4];
        let ln_2 = core::f64::consts::LN_2;

        for t in (0..n).rev() {
            let xl = in_l[t];
            let xr = in_r[t];
            let vca_dot = vca_dot_hist[t];
            let e_proj = clamp_finite(vca_dot, 0.0, 1.0e9, 0.0);
            let excess_lin = e_proj - theta_lin;
            let e_excess = excess_lin.max(0.0) + c_knee;
            let oct = e_excess.log2() - l_scale;
            let exp_raw = b_tot - s_slope * oct.max(0.0);
            let exp_arg = exp_raw.clamp(-5.0, 4.0);
            let g_in = exp_arg.exp2();
            let d_g_in = gl[t] * xl + gr[t] * xr;
            let d_exp_raw = if exp_raw > -5.0 && exp_raw < 4.0 {
                d_g_in * g_in * ln_2
            } else {
                0.0
            };
            if b_tot_open {
                grads.d_vca_bias += d_exp_raw;
            }
            if b_makeup_open {
                grads.d_vca_b_makeup += d_exp_raw;
            }
            if s_slope_open {
                grads.d_vca_s_slope += -d_exp_raw * oct.max(0.0);
            }
            let d_e_excess = if oct > 0.0 {
                if l_scale_open {
                    grads.d_vca_l_scale += s_slope * d_exp_raw;
                }
                -s_slope * d_exp_raw / (e_excess * ln_2)
            } else {
                0.0
            };
            if c_knee_open {
                grads.d_vca_c_knee += d_e_excess;
            }
            if theta_lin_open && excess_lin > 0.0 {
                grads.d_vca_theta_lin += -d_e_excess;
            }
            let d_e_proj = if excess_lin > 0.0 || (theta_lin == 0.0 && e_proj >= 0.0) {
                d_e_excess
            } else {
                0.0
            };
            let d_vca_dot = if (0.0..1.0e9).contains(&vca_dot) {
                d_e_proj
            } else {
                0.0
            };

            let mut d_xl = g_in * gl[t];
            let mut d_xr = g_in * gr[t];

            for (l, c) in lanes.iter().enumerate() {
                if c.vca_open {
                    grads.d_vca_w[l] += d_vca_dot * env_hist[t][l];
                }
                let e_raw = e_raw_hist[t][l];
                let de_det_de_raw = if peak_rms_mix <= 0.0 {
                    1.0
                } else if e_raw <= 0.0 {
                    1.0 - peak_rms_mix
                } else {
                    (1.0 - peak_rms_mix) + peak_rms_mix * 0.5 / e_raw.max(1.0e-30).sqrt()
                };
                let lam = d_vca_dot * c.vca_w * de_det_de_raw + adj_v_next[l];
                let v_prev = v_prev_hist[t][l];
                let s_sense = s_sense_hist[t][l];
                let rect_abs = s_sense.abs();
                let rect = if peak_rms_mix <= 0.0 {
                    rect_abs
                } else {
                    rect_abs + peak_rms_mix * (s_sense * s_sense - rect_abs)
                };
                let decayed = c.rel_eff * v_prev;
                let z_arg = rect - c.kappa * decayed;
                let (phi, phi_prime) = soft_rect_zero_dc_f64(z_arg);
                let one_m_atk = 1.0 - c.atk_eff;

                let dz_drel = -c.kappa * v_prev;
                d_rel_eff[l] += lam * (v_prev + one_m_atk * phi_prime * dz_drel);
                d_atk_eff[l] += lam * (-phi);
                if c.kap_open {
                    grads.d_lru_kappa[l] += lam * one_m_atk * phi_prime * (-decayed);
                }
                adj_v_next[l] = lam * c.rel_eff * (1.0 - one_m_atk * phi_prime * c.kappa);

                let d_rect = lam * one_m_atk * phi_prime;
                if peak_rms_mix_open {
                    let de_det_dmix = if e_raw <= 0.0 {
                        -e_raw
                    } else {
                        e_raw.sqrt() - e_raw
                    };
                    grads.d_peak_rms_mix +=
                        d_vca_dot * c.vca_w * de_det_dmix + d_rect * (s_sense * s_sense - rect_abs);
                }
                let rect_sign = if s_sense > 0.0 {
                    1.0
                } else if s_sense < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let d_s_sense = d_rect
                    * if peak_rms_mix <= 0.0 {
                        rect_sign
                    } else {
                        (1.0 - peak_rms_mix) * rect_sign + 2.0 * peak_rms_mix * s_sense
                    };

                let u_s = u_s_hist[t][l];
                let s1_prev = s1_prev_hist[t][l];
                let s2_prev = s2_prev_hist[t][l];
                let v3 = u_s - s2_prev;
                let v1 = c.a1 * s1_prev + c.a2 * v3;
                let v2 = s2_prev + c.a2 * s1_prev + c.a3 * v3;
                let hp = u_s - c.k * v1 - v2;

                if c.tlp_open {
                    grads.d_tone_lp[l] += d_s_sense * v2;
                }
                if c.tbp_open {
                    grads.d_tone_bp[l] += d_s_sense * v1;
                }
                if c.thp_open {
                    grads.d_tone_hp[l] += d_s_sense * hp;
                }

                let adj_lp = d_s_sense * c.tone_lp;
                let adj_bp = d_s_sense * c.tone_bp;
                let adj_hp = d_s_sense * c.tone_hp;

                let tot_v1 = adj_bp + 2.0 * adj_s1_next[l] - c.k * adj_hp;
                let tot_v2 = adj_lp + 2.0 * adj_s2_next[l] - adj_hp;

                let d_a1 = tot_v1 * s1_prev;
                let d_a2 = tot_v1 * v3 + tot_v2 * s1_prev;
                let d_a3 = tot_v2 * v3;

                let da1_dg = -c.a1 * c.a1 * (2.0 * c.g_eff + c.k);
                let da2_dg = c.a1 + c.g_eff * da1_dg;
                let da3_dg = c.a2 + c.g_eff * da2_dg;
                d_g_eff[l] += d_a1 * da1_dg + d_a2 * da2_dg + d_a3 * da3_dg;

                if c.k_open {
                    let da1_dk = -c.a1 * c.a2;
                    let da2_dk = -c.a2 * c.a2;
                    let da3_dk = -c.a2 * c.a3;
                    grads.d_svf_k[l] +=
                        (-adj_hp * v1) + d_a1 * da1_dk + d_a2 * da2_dk + d_a3 * da3_dk;
                }

                let d_u_s = adj_hp + c.a2 * tot_v1 + c.a3 * tot_v2;
                if c.in_l_open {
                    grads.d_in_l[l] += d_u_s * xl;
                }
                if c.in_r_open {
                    grads.d_in_r[l] += d_u_s * xr;
                }
                d_xl += d_u_s * c.in_l;
                d_xr += d_u_s * c.in_r;

                let next_adj_s1 = c.a1 * tot_v1 + c.a2 * tot_v2 - adj_s1_next[l];
                let next_adj_s2 = -c.a2 * tot_v1 + (1.0 - c.a3) * tot_v2 - adj_s2_next[l];
                adj_s1_next[l] = next_adj_s1;
                adj_s2_next[l] = next_adj_s2;
            }

            if let Some((ref mut g_il, ref mut g_ir)) = grad_in_opt {
                g_il[t] += d_xl;
                g_ir[t] += d_xr;
            }
        }

        for (l, c) in lanes.iter().enumerate() {
            grads.d_svf_g[l] = d_g_eff[l] * c.dg_eff_dg_ref;
            grads.d_lru_rel[l] = d_rel_eff[l] * c.drel_eff_drel_ref;
            grads.d_lru_atk[l] = d_atk_eff[l] * c.datk_eff_datk_ref;
        }
    }

    (out_l, out_r, grads)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_kernels::f32_to_fp16;
    use dnam_vm::DefaultMathBackend;
    use dnam_vm::bin::CrossbarWire;
    use dnam_vm::graph::sensory::{SensoryQuadCold, SensoryQuadHot};
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16};

    fn test_sensory_model(sr: f64) -> SonaModelF64 {
        let mut m = SonaModelF64::new(sr);
        m.sense_in_l = [0.6, -0.3, 0.45, 0.25];
        m.sense_in_r = [-0.25, 0.55, 0.35, -0.4];
        m.sense_svf_g = [0.05, 0.18, 0.45, 1.1];
        m.sense_svf_k = [0.65, 0.85, 0.50, 1.25];
        m.sense_tone_lp = [0.8, 0.3, -0.2, 0.4];
        m.sense_tone_bp = [0.25, 0.7, 0.35, -0.3];
        m.sense_tone_hp = [-0.15, 0.2, 0.65, 0.55];
        m.sense_lru_rel = [0.97, 0.94, 0.90, 0.82];
        m.sense_lru_atk = [0.15, 0.28, 0.42, 0.58];
        m.sense_lru_kappa = [0.12, 0.24, 0.36, 0.48];
        m.sense_vca_w = [0.45, -0.35, 0.28, -0.22];
        m.sense_vca_theta_lin = 0.01;
        m.sense_vca_c_knee = 0.125;
        m.sense_vca_l_scale = -4.0;
        m.sense_vca_s_slope = 0.5;
        m.sense_vca_b_makeup = 0.2;
        m.sense_peak_rms_mix = 0.25;
        m.sense_vca_bias = 0.125;
        m
    }

    #[test]
    fn test_sensory_quad_44param_fd_zoh_and_vm_parity() {
        let n = 128_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| 0.42 * ((t as f64) * 0.11).sin() + 0.18 * ((t as f64) * 0.31).cos())
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|t| -0.36 * ((t as f64) * 0.17).cos() + 0.15 * ((t as f64) * 0.23).sin())
            .collect();
        let gl: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.19).cos()).collect();
        let gr: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.27).sin()).collect();
        let obj = |yl: &[f64], yr: &[f64]| -> f64 {
            yl.iter().zip(&gl).map(|(a, b)| a * b).sum::<f64>()
                + yr.iter().zip(&gr).map(|(a, b)| a * b).sum::<f64>()
        };

        // 1. VM forward parity check at 96 kHz (`rho = 0.5`).
        let mut m96 = test_sensory_model(96_000.0);
        // Quantize fp16-wire fields so VM wire hydration matches exactly.
        let snap16 = |v: f64| f64::from(dnam_kernels::fp16_to_f32(f32_to_fp16(v as f32)));
        for l in 0..4 {
            m96.sense_in_l[l] = snap16(m96.sense_in_l[l]);
            m96.sense_in_r[l] = snap16(m96.sense_in_r[l]);
            m96.sense_svf_k[l] = snap16(m96.sense_svf_k[l]);
            m96.sense_tone_lp[l] = snap16(m96.sense_tone_lp[l]);
            m96.sense_tone_bp[l] = snap16(m96.sense_tone_bp[l]);
            m96.sense_tone_hp[l] = snap16(m96.sense_tone_hp[l]);
            m96.sense_lru_kappa[l] = snap16(m96.sense_lru_kappa[l]);
            m96.sense_vca_w[l] = snap16(m96.sense_vca_w[l]);
        }
        m96.sense_vca_l_scale = snap16(m96.sense_vca_l_scale);
        m96.sense_vca_s_slope = snap16(m96.sense_vca_s_slope);
        m96.sense_vca_b_makeup = snap16(m96.sense_vca_b_makeup);
        m96.sense_peak_rms_mix = snap16(m96.sense_peak_rms_mix);
        let (sl, sr, _) = eval_sensory_quad_and_adjoint(&m96, &in_l, &in_r, None, None);
        let mut cb = CrossbarWire::new_zeroed();
        for l in 0..4 {
            cb.sense_svf_g[l] = F32::new(m96.sense_svf_g[l] as f32);
            cb.sense_lru_alpha_rel[l] = F32::new(m96.sense_lru_rel[l] as f32);
            cb.sense_lru_alpha_atk[l] = F32::new(m96.sense_lru_atk[l] as f32);
            cb.sense_svf_k_fp16[l] = U16::new(f32_to_fp16(m96.sense_svf_k[l] as f32));
            cb.sense_lru_kappa_fp16[l] = U16::new(f32_to_fp16(m96.sense_lru_kappa[l] as f32));
            cb.sense_in_l_fp16[l] = U16::new(f32_to_fp16(m96.sense_in_l[l] as f32));
            cb.sense_in_r_fp16[l] = U16::new(f32_to_fp16(m96.sense_in_r[l] as f32));
            cb.sense_tone_lp_fp16[l] = U16::new(f32_to_fp16(m96.sense_tone_lp[l] as f32));
            cb.sense_tone_bp_fp16[l] = U16::new(f32_to_fp16(m96.sense_tone_bp[l] as f32));
            cb.sense_tone_hp_fp16[l] = U16::new(f32_to_fp16(m96.sense_tone_hp[l] as f32));
            cb.sense_vca_w_fp16[l] = U16::new(f32_to_fp16(m96.sense_vca_w[l] as f32));
            cb.phasor_freq_hz[l] = F32::new(0.0);
        }
        cb.sense_vca_theta_lin = F32::new(m96.sense_vca_theta_lin as f32);
        cb.sense_vca_c_knee = F32::new(m96.sense_vca_c_knee as f32);
        cb.sense_vca_l_scale_fp16 = U16::new(f32_to_fp16(m96.sense_vca_l_scale as f32));
        cb.sense_vca_s_slope_fp16 = U16::new(f32_to_fp16(m96.sense_vca_s_slope as f32));
        cb.sense_vca_b_makeup_fp16 = U16::new(f32_to_fp16(m96.sense_vca_b_makeup as f32));
        cb.sense_peak_rms_mix_fp16 = U16::new(f32_to_fp16(m96.sense_peak_rms_mix as f32));
        let vm_cold = SensoryQuadCold::from_crossbar_wire(&cb, 0.5);
        let mut vm_hot = SensoryQuadHot::zero();
        for t in 0..n {
            let (vl, vr) = vm_cold.step_frame::<DefaultMathBackend>(
                &mut vm_hot,
                in_l[t] as f32,
                in_r[t] as f32,
                m96.sense_vca_bias as f32,
            );
            assert!(
                (f64::from(vl) - sl[t]).abs() < 1.0e-4,
                "t={t} L vm={vl} train={}",
                sl[t]
            );
            assert!(
                (f64::from(vr) - sr[t]).abs() < 1.0e-4,
                "t={t} R vm={vr} train={}",
                sr[t]
            );
        }

        // 2. Non-zero d_vca_w when initialized to zero.
        let mut m_zero = test_sensory_model(48_000.0);
        m_zero.sense_vca_w = [0.0; 4];
        m_zero.sense_vca_theta_lin = 0.0;
        let (_, _, g_zero) =
            eval_sensory_quad_and_adjoint(&m_zero, &in_l, &in_r, Some((&gl, &gr)), None);
        assert!(g_zero.d_vca_w.iter().all(|&v| v.abs() > 1.0e-3));

        // 3. Complete 44-parameter central-FD parity at BOTH 48 kHz and 96 kHz.
        for &rate in &[48_000.0_f64, 96_000.0_f64] {
            let m = test_sensory_model(rate);
            let mut g_in_l = vec![0.0_f64; n];
            let mut g_in_r = vec![0.0_f64; n];
            let (_, _, g) = eval_sensory_quad_and_adjoint(
                &m,
                &in_l,
                &in_r,
                Some((&gl, &gr)),
                Some((&mut g_in_l, &mut g_in_r)),
            );
            let eps = 1.0e-6_f64;
            let fd_field =
                |setter: fn(&mut SonaModelF64, usize, f64), base: f64, l: usize| -> f64 {
                    let (mut mp, mut mm) = (m.clone(), m.clone());
                    setter(&mut mp, l, base + eps);
                    setter(&mut mm, l, base - eps);
                    let (pl, pr, _) = eval_sensory_quad_and_adjoint(&mp, &in_l, &in_r, None, None);
                    let (ml, mr, _) = eval_sensory_quad_and_adjoint(&mm, &in_l, &in_r, None, None);
                    (obj(&pl, &pr) - obj(&ml, &mr)) / (2.0 * eps)
                };

            type LaneSet = fn(&mut SonaModelF64, usize, f64);
            let fd_c = |lbl: &str, ana: f64, cur: f64, l: usize, set: LaneSet| {
                let fd = fd_field(set, cur, l);
                let scale = ana.abs().max(fd.abs()).max(1.0e-3);
                assert!(
                    (ana - fd).abs() < 1.0e-4 * scale,
                    "rate={rate} lane={l} {lbl}: ana={ana} fd={fd}"
                );
            };
            for l in 0..4 {
                fd_c("in_l", g.d_in_l[l], m.sense_in_l[l], l, |x, i, v| {
                    x.sense_in_l[i] = v
                });
                fd_c("in_r", g.d_in_r[l], m.sense_in_r[l], l, |x, i, v| {
                    x.sense_in_r[i] = v
                });
                fd_c("svf_g", g.d_svf_g[l], m.sense_svf_g[l], l, |x, i, v| {
                    x.sense_svf_g[i] = v
                });
                fd_c("svf_k", g.d_svf_k[l], m.sense_svf_k[l], l, |x, i, v| {
                    x.sense_svf_k[i] = v
                });
                fd_c("tlp", g.d_tone_lp[l], m.sense_tone_lp[l], l, |x, i, v| {
                    x.sense_tone_lp[i] = v
                });
                fd_c("tbp", g.d_tone_bp[l], m.sense_tone_bp[l], l, |x, i, v| {
                    x.sense_tone_bp[i] = v
                });
                fd_c("thp", g.d_tone_hp[l], m.sense_tone_hp[l], l, |x, i, v| {
                    x.sense_tone_hp[i] = v
                });
                fd_c("rel", g.d_lru_rel[l], m.sense_lru_rel[l], l, |x, i, v| {
                    x.sense_lru_rel[i] = v
                });
                fd_c("atk", g.d_lru_atk[l], m.sense_lru_atk[l], l, |x, i, v| {
                    x.sense_lru_atk[i] = v
                });
                fd_c(
                    "kap",
                    g.d_lru_kappa[l],
                    m.sense_lru_kappa[l],
                    l,
                    |x, i, v| x.sense_lru_kappa[i] = v,
                );
                fd_c("vca_w", g.d_vca_w[l], m.sense_vca_w[l], l, |x, i, v| {
                    x.sense_vca_w[i] = v
                });
            }
            let (mut xlp, mut xlm) = (in_l.clone(), in_l.clone());
            xlp[39] += eps;
            xlm[39] -= eps;
            let (pl, pr, _) = eval_sensory_quad_and_adjoint(&m, &xlp, &in_r, None, None);
            let (ml, mr, _) = eval_sensory_quad_and_adjoint(&m, &xlm, &in_r, None, None);
            let fd_x = (obj(&pl, &pr) - obj(&ml, &mr)) / (2.0 * eps);
            let scale = g_in_l[39].abs().max(fd_x.abs()).max(1.0e-3);
            assert!(
                (g_in_l[39] - fd_x).abs() < 1.0e-4 * scale,
                "rate={rate} in_l[39]: ana={} fd={fd_x}",
                g_in_l[39]
            );
            let fd_s = |lbl: &str, ana: f64, cur: f64, set: LaneSet| fd_c(lbl, ana, cur, 0, set);
            fd_s("bias", g.d_vca_bias, m.sense_vca_bias, |x, _, v| {
                x.sense_vca_bias = v
            });
            fd_s(
                "th_lin",
                g.d_vca_theta_lin,
                m.sense_vca_theta_lin,
                |x, _, v| x.sense_vca_theta_lin = v,
            );
            fd_s("c_knee", g.d_vca_c_knee, m.sense_vca_c_knee, |x, _, v| {
                x.sense_vca_c_knee = v
            });
            fd_s(
                "b_mkup",
                g.d_vca_b_makeup,
                m.sense_vca_b_makeup,
                |x, _, v| x.sense_vca_b_makeup = v,
            );
            fd_s(
                "s_slope",
                g.d_vca_s_slope,
                m.sense_vca_s_slope,
                |x, _, v| x.sense_vca_s_slope = v,
            );
            fd_s(
                "l_scale",
                g.d_vca_l_scale,
                m.sense_vca_l_scale,
                |x, _, v| x.sense_vca_l_scale = v,
            );
            fd_s("mix", g.d_peak_rms_mix, m.sense_peak_rms_mix, |x, _, v| {
                x.sense_peak_rms_mix = v
            });
        }
    }

    #[test]
    fn test_pass2_optimizes_sensory_optical_compressor_and_gated_expander() {
        use super::super::super::pass1_probe::{Pass1ProbeConfig, run_pass1_probe_with_hint};
        use super::super::{Pass2OptConfig, run_pass2_optimize};
        use crate::runner::TrainRunner;
        use crate::solver::model::StereoTrainingPairs;

        let sr = 48_000.0;
        let n = 2_048_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let amp = if (t / 512).is_multiple_of(2) {
                    0.02
                } else {
                    0.65
                };
                let p = (t as f64) / sr * core::f64::consts::TAU;
                amp * (0.7 * (220.0 * p).sin() + 0.3 * (880.0 * p).sin())
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|t| {
                let amp = if (t / 512).is_multiple_of(2) {
                    0.02
                } else {
                    0.65
                };
                let p = (t as f64) / sr * core::f64::consts::TAU;
                amp * (0.65 * (220.0 * p).cos() + 0.35 * (880.0 * p).sin())
            })
            .collect();
        let runner = TrainRunner::cpu();

        for (label, s_slope, b_makeup, theta_lin, l_scale) in [
            ("optical_comp", 0.85, 0.25, 0.01, -4.0),
            ("gated_expander", -0.85, -0.55, 0.02, -3.5),
        ] {
            let mut gt = SonaModelF64::new(sr);
            gt.sense_svf_g = [0.08, 0.25, 0.6, 1.4];
            gt.sense_lru_rel = [0.995; 4];
            gt.sense_lru_kappa = [0.95; 4];
            gt.sense_vca_w = [0.6, 0.2, 0.0, 0.0];
            gt.sense_vca_theta_lin = theta_lin;
            gt.sense_vca_c_knee = 0.02;
            gt.sense_vca_l_scale = l_scale;
            gt.sense_vca_s_slope = s_slope;
            gt.sense_vca_b_makeup = b_makeup;
            gt.sense_peak_rms_mix = 0.2;
            let (tgt_l, tgt_r, _) = eval_sensory_quad_and_adjoint(&gt, &in_l, &in_r, None, None);

            let p1 = run_pass1_probe_with_hint(
                &in_l,
                &in_r,
                &tgt_l,
                &tgt_r,
                Pass1ProbeConfig {
                    sample_rate_hz: sr,
                    max_fir_taps: 32,
                    max_kautz_pairs: 8,
                    hint: None,
                },
            )
            .unwrap();
            let mut model = p1.model;
            let pairs = StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt_l,
                target_r: &tgt_r,
            };
            let rep = run_pass2_optimize(
                &runner,
                &mut model,
                &pairs,
                Pass2OptConfig {
                    num_prescreen_seeds: 8,
                    max_epochs: 16,
                    diminishing_patience: 4,
                    sample_rate_hz: sr,
                    warmup_frames: 64,
                    active_quads: 4,
                    qat_polish_steps: 2,
                    adamw_steps: 40,
                    ssbroyden_block_iters: 25,
                    ..Pass2OptConfig::default()
                },
                None,
            )
            .unwrap();
            assert!(
                rep.best_phase_lock_db < -24.0,
                "{label}: phase_lock_db={} (s_slope={})",
                rep.best_phase_lock_db,
                model.sense_vca_s_slope
            );
            assert!(
                model.sense_vca_s_slope * s_slope > 0.05,
                "{label}: expected same-sign s_slope, got {} vs gt {s_slope}",
                model.sense_vca_s_slope
            );
        }
    }
}
