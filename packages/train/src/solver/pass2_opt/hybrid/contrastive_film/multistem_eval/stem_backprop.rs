//! Per-stem reverse-time BPTT adjoint and FiLM delta gradient accumulation.

use core::f64::consts::LN_2;

use dnam_kernels::{
    MAX_ADAA_DRIVE, MAX_LRU_BIAS_DRIVE, MAX_OUT_GAIN, MIN_TPT_G, SOFT_RECT_EPS,
    SONA_V4_FRONT_SVF_SLOTS, TINY_CROSSING_EPS,
};

use super::stem_pass::{StemPostCache, StemPreCache};
use super::{FILM_LANE_STRIDE, G_OCT_LIMIT, PerStemFilmState, SVF_K_MAX, SVF_K_MIN};
use crate::TrainError;
use crate::gpu::abi::{
    AdjointScanUniforms, BLOCK_IDX_DIRECT_LINEAR, CORE_INPUT_VEC4_STRIDE, FEATURE_VEC4_STRIDE,
    QUAD_PARAMS_VEC4_STRIDE,
};
use crate::runner::{AdjointScanInput, TrainRunner};
use crate::solver::model::CoreQuadF64;
use crate::solver::model::SonaModelF64;
use crate::solver::model::cascade::{
    downsample_lane_2x_adjoint_f64, pack_front_svf_params, sanitize_unit_f64,
    upsample_lane_2x_adjoint_f64,
};
use crate::solver::pass2_opt::adjoints::{
    eval_kautz_bank_stereo_v4_and_adjoint, eval_ro_pole_hp_and_adjoint,
};
use crate::solver::pass2_opt::crossbar::{CrossbarGrads, assemble_crossbar_adjoint};
use crate::solver::pass2_opt::eval::core_adj::{
    Pass2CoreQuadGrads, Pass2FullGrads, add_v4_front_svf_param_grads,
    backprop_local_core_input_frame, finalize_front_svf_zoh,
};
use crate::solver::pass2_opt::op_n_pre::eval_op_n_pre_and_adjoint;
use crate::solver::pass2_opt::sensory::{SensoryQuadGrads, eval_sensory_quad_and_adjoint};

fn add_core_quad_grads(dst: &mut Pass2CoreQuadGrads, src: &Pass2CoreQuadGrads) {
    for c in 0..4 {
        dst.svf_g[c] += src.svf_g[c];
        dst.svf_k[c] += src.svf_k[c];
        dst.svf_k_nl[c] += src.svf_k_nl[c];
        dst.tone_lp[c] += src.tone_lp[c];
        dst.tone_bp[c] += src.tone_bp[c];
        dst.tone_hp[c] += src.tone_hp[c];
        dst.tone_ap[c] += src.tone_ap[c];
        dst.tone_dir[c] += src.tone_dir[c];
        dst.lru_alpha_rel[c] += src.lru_alpha_rel[c];
        dst.lru_alpha_atk[c] += src.lru_alpha_atk[c];
        dst.lru_kappa[c] += src.lru_kappa[c];
        dst.lru_duhem_gamma[c] += src.lru_duhem_gamma[c];
        dst.lru_signed_mix[c] += src.lru_signed_mix[c];
        dst.lru_stereo_link[c] += src.lru_stereo_link[c];
        dst.sag_depth[c] += src.sag_depth[c];
        dst.adaa_drive[c] += src.adaa_drive[c];
        dst.lru_bias_drive[c] += src.lru_bias_drive[c];
        dst.wavefolder_mix[c] += src.wavefolder_mix[c];
        dst.glu_mix[c] += src.glu_mix[c];
        dst.g0[c] += src.g0[c];
        dst.g_inf[c] += src.g_inf[c];
        dst.d_pre[c] += src.d_pre[c];
        dst.se_w_sq[c] += src.se_w_sq[c];
        dst.se_d_bus[c] += src.se_d_bus[c];
        dst.lin_mix[c] += src.lin_mix[c];
        dst.out_gain[c] += src.out_gain[c];
        dst.in_mid_weight[c] += src.in_mid_weight[c];
        dst.in_side_weight[c] += src.in_side_weight[c];
    }
}

pub(super) fn add_crossbar_grads(dst: &mut CrossbarGrads, src: &CrossbarGrads) {
    for l in 0..4 {
        dst.d_phasor_freq_hz[l] += src.d_phasor_freq_hz[l];
        dst.d_phasor_stereo_phase[l] += src.d_phasor_stereo_phase[l];
        for b in 0..3 {
            dst.d_carrier_basis_w[b][l] += src.d_carrier_basis_w[b][l];
        }
        for q in 0..10 {
            dst.d_op_p_to_core[q][l] += src.d_op_p_to_core[q][l];
            dst.d_phasor_to_core[q][l] += src.d_phasor_to_core[q][l];
        }
    }
    dst.d_crossbar_op_gains[0] += src.d_crossbar_op_gains[0];
    dst.d_crossbar_op_gains[1] += src.d_crossbar_op_gains[1];
    for i in 0..16 {
        dst.d_opt_to_lr[i][0] += src.d_opt_to_lr[i][0];
        dst.d_opt_to_lr[i][1] += src.d_opt_to_lr[i][1];
    }
}

fn add_sensory_grads(dst: &mut SensoryQuadGrads, src: &SensoryQuadGrads) {
    for l in 0..4 {
        dst.d_in_l[l] += src.d_in_l[l];
        dst.d_in_r[l] += src.d_in_r[l];
        dst.d_svf_g[l] += src.d_svf_g[l];
        dst.d_svf_k[l] += src.d_svf_k[l];
        dst.d_tone_lp[l] += src.d_tone_lp[l];
        dst.d_tone_bp[l] += src.d_tone_bp[l];
        dst.d_tone_hp[l] += src.d_tone_hp[l];
        dst.d_lru_rel[l] += src.d_lru_rel[l];
        dst.d_lru_atk[l] += src.d_lru_atk[l];
        dst.d_lru_kappa[l] += src.d_lru_kappa[l];
        dst.d_vca_w[l] += src.d_vca_w[l];
    }
    dst.d_vca_bias += src.d_vca_bias;
}

pub(super) fn accumulate_film_quad_grads(
    base: &[CoreQuadF64],
    film: &PerStemFilmState,
    stem_idx: usize,
    q_opt: usize,
    g_quad_s: &[Pass2CoreQuadGrads],
    g_base: &mut [Pass2CoreQuadGrads],
    g_delta_phi: &mut [f64],
) {
    if stem_idx == 0 {
        for q in 0..q_opt {
            add_core_quad_grads(&mut g_base[q], &g_quad_s[q]);
        }
        return;
    }
    let rep_idx = stem_idx - 1;
    let g_min = f64::from(MIN_TPT_G);
    let adaa_max = f64::from(MAX_ADAA_DRIVE);
    let lru_max = f64::from(MAX_LRU_BIAS_DRIVE);
    let out_max = f64::from(MAX_OUT_GAIN);
    for q in 0..q_opt {
        let mut g_b = g_quad_s[q];
        for c in 0..4 {
            let lane = q * 4 + c;
            let phi_off = (rep_idx * film.num_lanes + lane) * FILM_LANE_STRIDE;
            let d = &film.delta_phi[phi_off..phi_off + FILM_LANE_STRIDE];
            let g_oct_raw = d[0];
            let g_oct_open = g_oct_raw.abs() < G_OCT_LIMIT;
            let g_oct = g_oct_raw.clamp(-G_OCT_LIMIT, G_OCT_LIMIT);
            let scale = (g_oct * LN_2).exp();
            let g_1x_raw = base[q].svf_g[c] * scale;
            let g_1x_open = g_1x_raw > g_min && g_1x_raw < 64.0;
            g_b.svf_g[c] = if g_1x_open {
                g_quad_s[q].svf_g[c] * scale
            } else {
                0.0
            };
            if g_oct_open && g_1x_open {
                g_delta_phi[phi_off] += g_quad_s[q].svf_g[c] * g_1x_raw * LN_2;
            }

            let k_raw = base[q].svf_k[c] + d[1];
            let k_open = k_raw > SVF_K_MIN && k_raw < SVF_K_MAX;
            g_b.svf_k[c] = if k_open { g_quad_s[q].svf_k[c] } else { 0.0 };
            if k_open {
                g_delta_phi[phi_off + 1] += g_quad_s[q].svf_k[c];
            }

            let adaa_raw = base[q].adaa_drive[c] + d[2];
            let adaa_open = adaa_raw.abs() < adaa_max;
            g_b.adaa_drive[c] = if adaa_open {
                g_quad_s[q].adaa_drive[c]
            } else {
                0.0
            };
            if adaa_open {
                g_delta_phi[phi_off + 2] += g_quad_s[q].adaa_drive[c];
            }

            let lru_raw = base[q].lru_bias_drive[c] + d[3];
            let lru_open = lru_raw.abs() < lru_max;
            g_b.lru_bias_drive[c] = if lru_open {
                g_quad_s[q].lru_bias_drive[c]
            } else {
                0.0
            };
            if lru_open {
                g_delta_phi[phi_off + 3] += g_quad_s[q].lru_bias_drive[c];
            }

            let out_raw = base[q].out_gain[c] + d[4];
            let out_open = out_raw.abs() < out_max;
            g_b.out_gain[c] = if out_open {
                g_quad_s[q].out_gain[c]
            } else {
                0.0
            };
            if out_open {
                g_delta_phi[phi_off + 4] += g_quad_s[q].out_gain[c];
            }
        }
        add_core_quad_grads(&mut g_base[q], &g_b);
    }
}

pub(super) fn backprop_stem_post_core(
    model: &SonaModelF64,
    pre: &StemPreCache,
    post: &StemPostCache,
    stem_features: &[[f32; 4]],
    (gl, gr): (&[f64], &[f64]),
    (q_opt, k_opt): (usize, usize),
    grads: &mut Pass2FullGrads,
) -> (Vec<[f32; 4]>, Vec<f64>, Vec<f64>) {
    let n = pre.n;
    let n_eff = pre.n_eff;
    let os_lat = pre.os_lat;
    let frames_core = pre.frames_core;
    let sr = if model.sample_rate_hz.is_finite() && model.sample_rate_hz > 0.0 {
        model.sample_rate_hz
    } else {
        48_000.0
    };
    let dry_mix = sanitize_unit_f64(model.tank_dry_mix, -2.0, 2.0, 1.0);
    let active_fir = model.active_fir_taps.min(model.fir_l.len());
    let mut gl_pad = vec![0.0_f64; n_eff];
    let mut gr_pad = vec![0.0_f64; n_eff];
    gl_pad[os_lat..os_lat + n].copy_from_slice(&gl[..n]);
    gr_pad[os_lat..os_lat + n].copy_from_slice(&gr[..n]);

    let mut d_dry_l = vec![0.0_f64; n_eff];
    let mut d_dry_r = vec![0.0_f64; n_eff];
    let mut d_pre_conv_l = vec![0.0_f64; n_eff];
    let mut d_pre_conv_r = vec![0.0_f64; n_eff];

    for t in 0..n_eff {
        let d_xl = dry_mix * gl_pad[t];
        let d_xr = dry_mix * gr_pad[t];
        d_dry_l[t] = d_xl;
        d_dry_r[t] = d_xr;
        let taps = active_fir.min(t + 1);
        for k in 0..taps {
            d_pre_conv_l[t - k] += d_xl * model.fir_l[k];
            d_pre_conv_r[t - k] += d_xr * model.fir_r[k];
        }
    }

    let (_, _, k_grads) = eval_kautz_bank_stereo_v4_and_adjoint(
        &post.pre_conv_l,
        &post.pre_conv_r,
        &model.kautz[..k_opt],
        sr,
        Some((&d_dry_l, &d_dry_r)),
        Some((&mut d_pre_conv_l, &mut d_pre_conv_r)),
    );
    for (dst, kg) in grads.d_kautz[..k_opt].iter_mut().zip(k_grads.iter()) {
        for j in 0..7 {
            dst[j] += kg[j];
        }
    }

    let (d_pre_ro_l, d_pre_ro_r, d_dir_ro_l, d_dir_ro_r) = if pre.os2x {
        (
            downsample_lane_2x_adjoint_f64(&d_pre_conv_l),
            downsample_lane_2x_adjoint_f64(&d_pre_conv_r),
            downsample_lane_2x_adjoint_f64(&d_dry_l),
            downsample_lane_2x_adjoint_f64(&d_dry_r),
        )
    } else {
        (d_pre_conv_l, d_pre_conv_r, d_dry_l, d_dry_r)
    };

    let mut d_u_core_l = vec![0.0_f64; frames_core];
    let mut d_u_core_r = vec![0.0_f64; frames_core];
    let mut d_hp_l = vec![0.0_f64; frames_core];
    let mut d_hp_r = vec![0.0_f64; frames_core];
    for t in 0..frames_core {
        let (dp_l, dp_r) = (d_pre_ro_l[t], d_pre_ro_r[t]);
        let (dd_l, dd_r) = (d_dir_ro_l[t], d_dir_ro_r[t]);
        grads.d_pre_conv_u[0] += dp_l * pre.u_core_l[t];
        grads.d_pre_conv_u[1] += dp_r * pre.u_core_r[t];
        grads.d_direct_s2_u[0] += dd_l * pre.u_core_l[t];
        grads.d_direct_s2_u[1] += dd_r * pre.u_core_r[t];
        d_u_core_l[t] += dp_l * model.pre_conv_u_gain[0] + dd_l * model.direct_s2_u_gain[0];
        d_u_core_r[t] += dp_r * model.pre_conv_u_gain[1] + dd_r * model.direct_s2_u_gain[1];
        d_hp_l[t] = dp_l * model.pre_conv_hp_gain[0] + dd_l * model.direct_s2_hp_gain[0];
        d_hp_r[t] = dp_r * model.pre_conv_hp_gain[1] + dd_r * model.direct_s2_hp_gain[1];
    }

    let (hp_l, d_ro_l) = eval_ro_pole_hp_and_adjoint(
        &pre.u_core_l,
        model.ro_pole_48k,
        pre.rho_core,
        Some(&d_hp_l),
        Some(&mut d_u_core_l),
    );
    let (hp_r, d_ro_r) = eval_ro_pole_hp_and_adjoint(
        &pre.u_core_r,
        model.ro_pole_48k,
        pre.rho_core,
        Some(&d_hp_r),
        Some(&mut d_u_core_r),
    );
    grads.d_ro_pole_48k += d_ro_l + d_ro_r;
    for t in 0..frames_core {
        grads.d_pre_conv_hp[0] += d_pre_ro_l[t] * hp_l[t];
        grads.d_pre_conv_hp[1] += d_pre_ro_r[t] * hp_r[t];
        grads.d_direct_s2_hp[0] += d_dir_ro_l[t] * hp_l[t];
        grads.d_direct_s2_hp[1] += d_dir_ro_r[t] * hp_r[t];
    }

    let mut d_loss_d_features = vec![[0.0_f32; 4]; q_opt * frames_core * FEATURE_VEC4_STRIDE];
    for q in 0..q_opt {
        for t in 0..frames_core {
            let f_base = (q * frames_core + t) * FEATURE_VEC4_STRIDE;
            let (dp_l, dp_r) = (d_pre_ro_l[t], d_pre_ro_r[t]);
            let (dd_l, dd_r) = (d_dir_ro_l[t], d_dir_ro_r[t]);
            let lru_l = stem_features[f_base];
            let lru_r = stem_features[f_base + 1];
            let odd_l = stem_features[f_base + 2];
            let odd_r = stem_features[f_base + 3];
            let even_l = stem_features[f_base + 4];
            let even_r = stem_features[f_base + 5];
            let mut g_odd_l = [0.0_f32; 4];
            let mut g_odd_r = [0.0_f32; 4];
            let mut g_even_l = [0.0_f32; 4];
            let mut g_even_r = [0.0_f32; 4];
            let mut g_lru_l = [0.0_f32; 4];
            let mut g_lru_r = [0.0_f32; 4];
            for c in 0..4 {
                let row = q * 4 + c;
                let w = &model.w_ro[row];
                let gw = &mut grads.d_w_ro[row];
                gw[0] += dp_l * f64::from(odd_l[c]);
                gw[1] += dp_r * f64::from(odd_r[c]);
                gw[2] += dp_l * f64::from(even_l[c]);
                gw[3] += dp_r * f64::from(even_r[c]);
                gw[4] += dp_l * f64::from(lru_l[c]);
                gw[5] += dp_r * f64::from(lru_r[c]);
                gw[6] += dd_l * f64::from(odd_l[c]);
                gw[7] += dd_r * f64::from(odd_r[c]);
                gw[8] += dd_l * f64::from(even_l[c]);
                gw[9] += dd_r * f64::from(even_r[c]);
                gw[10] += dd_l * f64::from(lru_l[c]);
                gw[11] += dd_r * f64::from(lru_r[c]);

                g_odd_l[c] = (dp_l * w[0] + dd_l * w[6]) as f32;
                g_odd_r[c] = (dp_r * w[1] + dd_r * w[7]) as f32;
                g_even_l[c] = (dp_l * w[2] + dd_l * w[8]) as f32;
                g_even_r[c] = (dp_r * w[3] + dd_r * w[9]) as f32;
                g_lru_l[c] = (dp_l * w[4] + dd_l * w[10]) as f32;
                g_lru_r[c] = (dp_r * w[5] + dd_r * w[11]) as f32;
            }
            d_loss_d_features[f_base] = g_lru_l;
            d_loss_d_features[f_base + 1] = g_lru_r;
            d_loss_d_features[f_base + 2] = g_odd_l;
            d_loss_d_features[f_base + 3] = g_odd_r;
            d_loss_d_features[f_base + 4] = g_even_l;
            d_loss_d_features[f_base + 5] = g_even_r;
        }
    }
    (d_loss_d_features, d_u_core_l, d_u_core_r)
}

pub(super) fn backprop_stem_pre_core(
    runner: &TrainRunner,
    model: &SonaModelF64,
    pre: &StemPreCache,
    d_loss_d_inputs: &[[f32; 4]],
    d_u_ro_lr: (&[f64], &[f64]),
    q_opt: usize,
    grads: &mut Pass2FullGrads,
) -> Result<(), TrainError> {
    let n_eff = pre.n_eff;
    let frames_core = pre.frames_core;
    let sr = if model.sample_rate_hz.is_finite() && model.sample_rate_hz > 0.0 {
        model.sample_rate_hz
    } else {
        48_000.0
    };
    let mut d_base_in = d_loss_d_inputs.to_vec();

    if !pre.front_inputs.is_empty() {
        let num_front = pre.num_front;
        let num_tiles = frames_core.div_ceil(256);
        let front_params = pack_front_svf_params(model, num_front, pre.rho_core);
        let mut front_dl_feat = vec![[0.0_f32; 4]; num_front * frames_core * FEATURE_VEC4_STRIDE];
        for (fi, &cq) in SONA_V4_FRONT_SVF_SLOTS[..num_front].iter().enumerate() {
            for t in 0..frames_core {
                let src = (cq * frames_core + t) * CORE_INPUT_VEC4_STRIDE;
                let dst = (fi * frames_core + t) * FEATURE_VEC4_STRIDE;
                front_dl_feat[dst + 2] = d_base_in[src];
                front_dl_feat[dst + 3] = d_base_in[src + 1];
            }
        }
        let f_adj = runner.adjoint_scan_256(&AdjointScanInput {
            uniforms: AdjointScanUniforms {
                num_frames: frames_core as u32,
                num_tiles: num_tiles as u32,
                num_quads: num_front as u32,
                num_stems: 1,
                pass_mode: 2,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                block_idx: BLOCK_IDX_DIRECT_LINEAR,
            },
            core_inputs: &pre.front_inputs,
            quad_params: &front_params,
            tile_checkpoints: &pre.front_checkpoints,
            d_loss_d_features: &front_dl_feat,
            feature_outputs: &pre.front_outputs,
            exit_adj_boundary: None,
        })?;
        for (fi, &cq) in SONA_V4_FRONT_SVF_SLOTS[..num_front].iter().enumerate() {
            for tile in 0..num_tiles {
                let off = (fi * num_tiles + tile) * QUAD_PARAMS_VEC4_STRIDE;
                add_v4_front_svf_param_grads(
                    &model.front_svf[fi],
                    &f_adj.param_grads,
                    off,
                    &mut grads.front_svf[fi],
                );
            }
            finalize_front_svf_zoh(&model.front_svf[fi], pre.rho_core, &mut grads.front_svf[fi]);
            for t in 0..frames_core {
                let src = (fi * frames_core + t) * CORE_INPUT_VEC4_STRIDE;
                let dst = (cq * frames_core + t) * CORE_INPUT_VEC4_STRIDE;
                d_base_in[dst] = f_adj.d_loss_d_inputs[src];
                d_base_in[dst + 1] = f_adj.d_loss_d_inputs[src + 1];
            }
        }
    }

    let mut d_u_core_l = d_u_ro_lr.0.to_vec();
    let mut d_u_core_r = d_u_ro_lr.1.to_vec();
    let mut d_cb_l = vec![[0.0_f64; 4]; q_opt * frames_core];
    let mut d_cb_r = vec![[0.0_f64; 4]; q_opt * frames_core];
    for q in 0..q_opt {
        for t in 0..frames_core {
            let base = (q * frames_core + t) * CORE_INPUT_VEC4_STRIDE;
            let cb_opt = pre
                .crossbar
                .active
                .then_some((d_cb_l.as_mut_slice(), d_cb_r.as_mut_slice()));
            let (add_l, add_r) = backprop_local_core_input_frame(
                model,
                q,
                t,
                frames_core,
                pre.u_core_l[t],
                pre.u_core_r[t],
                d_base_in[base],
                d_base_in[base + 1],
                &mut grads.core_quads[q],
                cb_opt,
            );
            d_u_core_l[t] += add_l;
            d_u_core_r[t] += add_r;
        }
    }

    let cb_grads = assemble_crossbar_adjoint(
        model,
        &pre.crossbar,
        &d_cb_l,
        &d_cb_r,
        Some(&mut d_u_core_l),
        Some(&mut d_u_core_r),
    );
    add_crossbar_grads(&mut grads.crossbar, &cb_grads);

    let (d_pre_l, d_pre_r) = if pre.os2x {
        (
            upsample_lane_2x_adjoint_f64(&d_u_core_l),
            upsample_lane_2x_adjoint_f64(&d_u_core_r),
        )
    } else {
        (d_u_core_l, d_u_core_r)
    };
    let mut d_sense_l = vec![0.0_f64; n_eff];
    let mut d_sense_r = vec![0.0_f64; n_eff];
    let (_, g_on_l) = eval_op_n_pre_and_adjoint(
        &pre.sense_l,
        model.op_n_pre_gamma_bc,
        model.op_n_pre_zoh_hold_depth,
        model.op_n_pre_beta_q,
        sr,
        Some(&d_pre_l),
        Some(&mut d_sense_l),
    );
    let (_, g_on_r) = eval_op_n_pre_and_adjoint(
        &pre.sense_r,
        model.op_n_pre_gamma_bc,
        model.op_n_pre_zoh_hold_depth,
        model.op_n_pre_beta_q,
        sr,
        Some(&d_pre_r),
        Some(&mut d_sense_r),
    );
    grads.op_n_pre.accumulate(g_on_l);
    grads.op_n_pre.accumulate(g_on_r);

    let (_, _, g_sense) = eval_sensory_quad_and_adjoint(
        model,
        &pre.in_pad_l,
        &pre.in_pad_r,
        Some((&d_sense_l, &d_sense_r)),
        None,
    );
    add_sensory_grads(&mut grads.sensory, &g_sense);
    Ok(())
}
