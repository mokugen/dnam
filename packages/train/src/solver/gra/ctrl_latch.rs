//! Exact `3 kHz` `ctrl_latch` forward mapping, `4`-frame linear micro-ramp scheduler, and
//! reverse-mode pullback coupling all `81` unified Arena 0 `GRA(u)` outputs
//! (`stage_targets[0..32]`, `slot31_r`, `z_stage[0..16]`, `z_head[0..8]`, `g_strip[0..8]`,
//! `op_t_q[0..16]`) to [`SonaV5ModelF64`] (`ADR-0030`, `ref[dsp.ctrl.dispatch.micro-ramp]`,
//! `ref[train.pipeline.control-projection-fit]`).

use core::f64::consts::{LN_2, PI};

use dnam_kernels::{
    LOG_VCA_MAX_OCT, LOG_VCA_MIN_OCT, MAX_DYN_D_B_DYN, MAX_LTV_TPT_K_BASE, MAX_SHAPE_S_DRIVE,
    OP_N_PRE_MAX_BETA_Q, SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP, SONA_V5_STAGES_L,
    TANK_MAX_G_LIN_F32,
};
use dnam_vm::control::bus::dispatch::{
    MICRO_RAMP_FRAMES, control_stride_for_rate, is_unramped_kautz_or_psi_slot,
};
use dnam_vm::control::gra::{
    GRA_OFF_G_STRIP, GRA_OFF_OP_T_Q, GRA_OFF_SLOT31_R, GRA_OFF_Z_HEAD, GRA_OFF_Z_STAGE,
    GRA_OUT_DELTA_DIM, GRA_Z_HEAD_DIM,
};

use crate::control::stability::{MIN_DELAY_CROSSBAR_SAMP, MIN_DELAY_STANDALONE_SAMP};
use crate::solver::eval::{SonaV5EvalConfig, SonaV5EvalGrads};
use crate::solver::model::{SONA_V5_STRIPS_ULTRA, SonaV5ModelF64};
use crate::solver::pooled::op_t_quad::is_op_t_quad_active;

use super::StripCtrlGradsF64;

/// Applies one `81`-element `GRA(u)` output vector onto `(eff_model, eff_cfg)` in place from
/// `(base_model, base_cfg)` matching `dnam_vm`'s `hoist_core_quads_and_readouts_inline` and
/// `apply_strip_ctrl_latch` (`GRA(0) === 0` yields `0-ULP` base identity).
pub fn apply_gra_81_ctrl_latch_into(
    base_model: &SonaV5ModelF64,
    base_cfg: &SonaV5EvalConfig,
    gra_81: &[f64; GRA_OUT_DELTA_DIM],
    eff_model: &mut SonaV5ModelF64,
    eff_cfg: &mut SonaV5EvalConfig,
) {
    *eff_cfg = *base_cfg;
    let active_strips = SonaV5ModelF64::tier_strip_count(base_cfg.tier);
    let active_quads = SonaV5ModelF64::tier_transport_quad_count(base_cfg.tier);

    let t = &gra_81[0..32];
    let slot31_r = gra_81[GRA_OFF_SLOT31_R];
    let z_stage = &gra_81[GRA_OFF_Z_STAGE..GRA_OFF_Z_STAGE + 16];
    let z_head = &gra_81[GRA_OFF_Z_HEAD..GRA_OFF_Z_HEAD + GRA_Z_HEAD_DIM];
    let g_strip_delta = &gra_81[GRA_OFF_G_STRIP..GRA_OFF_G_STRIP + 8];
    let op_t_q = &gra_81[GRA_OFF_OP_T_Q..GRA_OFF_OP_T_Q + 16];

    // 1. Homogeneous Strip-Highway strips: g_strip, slots 10..=11 (w_hwy_*, w_vt_* octave scaling),
    //    L_0..L_5 (log2_fc, k), D_0..D_3 (b_dyn), S_0..S_3 (drive), and W_ro_eff.
    let max_k = f64::from(MAX_LTV_TPT_K_BASE);
    let max_drv = f64::from(MAX_SHAPE_S_DRIVE);
    let max_bdyn = f64::from(MAX_DYN_D_B_DYN);
    let t_svf_g = t[0];
    let t_svf_k = t[1];
    let hwy_oct = t[10].clamp(-1.5, 1.5);
    let hwy_scale = if hwy_oct == 0.0 {
        1.0
    } else {
        2.0_f64.powf(hwy_oct)
    };
    let vt_oct = t[11].clamp(-1.5, 1.5);
    let vt_scale = if vt_oct == 0.0 {
        1.0
    } else {
        2.0_f64.powf(vt_oct)
    };

    for s in 0..active_strips {
        let bs = &base_model.strips[s];
        let es = &mut eff_model.strips[s];
        eff_cfg.g_strip[s] = (base_cfg.g_strip[s] + g_strip_delta[s]).clamp(0.0, 2.0);
        for l in 0..4 {
            es.w_hwy_mid[l] = bs.w_hwy_mid[l] * hwy_scale;
            es.w_hwy_side[l] = bs.w_hwy_side[l] * hwy_scale;
            es.w_vt_mid[l] = bs.w_vt_mid[l] * vt_scale;
            es.w_vt_side[l] = bs.w_vt_side[l] * vt_scale;
        }

        for st in 0..SONA_V5_STAGES_L {
            let cell_base = if st < 4 { st * 4 } else { 12 };
            for l in 0..4 {
                let zv = z_stage[cell_base + l];
                let g_oct = (t_svf_g + bs.z_stage_l_g[st][l] * zv).clamp(-4.0, 4.0);
                es.stages_l[st].log2_fc_hz[l] = bs.stages_l[st].log2_fc_hz[l] + g_oct;
                let k_delta = (t_svf_k + bs.z_stage_l_k[st][l] * zv).clamp(-0.8, 2.0);
                es.stages_l[st].k[l] = (bs.stages_l[st].k[l] + k_delta).clamp(0.01, max_k);
            }
        }

        for c in 0..SONA_V5_CELLS_PER_STRIP {
            let t_drv = t[2 + c];
            let t_bias = t[6 + c];
            for l in 0..4 {
                let zv = z_stage[c * 4 + l];
                let drv_oct = (t_drv + bs.z_stage_s_drive[c][l] * zv).clamp(-4.0, 4.0);
                es.stages_s[c].drive[l] = if drv_oct == 0.0 {
                    bs.stages_s[c].drive[l]
                } else {
                    (bs.stages_s[c].drive[l] * 2.0_f64.powf(drv_oct)).clamp(0.0, max_drv)
                };
                es.stages_d[c].b_dyn[l] =
                    (bs.stages_d[c].b_dyn[l] + t_bias + bs.z_stage_d_bias[c][l] * zv)
                        .clamp(-max_bdyn, max_bdyn);
            }
        }

        let zh_nz = z_head.iter().any(|&v| v != 0.0);
        if !zh_nz {
            es.w_ro_lr = bs.w_ro_lr;
        } else {
            for ch in 0..2 {
                for f in 0..SONA_V5_FEATURES_PER_STRIP {
                    let mut acc = bs.w_ro_lr[ch][f];
                    for (k, &zk) in z_head.iter().enumerate() {
                        acc += zk * bs.w_ro_head[k][ch][f];
                    }
                    es.w_ro_lr[ch][f] = acc.clamp(-64.0, 64.0);
                }
            }
        }
    }

    // 2. Front-end D_0 Log-Knee VCA makeup bias (slot 30 in [-5.0, +4.0] octaves).
    let vca_min = f64::from(LOG_VCA_MIN_OCT);
    let vca_max = f64::from(LOG_VCA_MAX_OCT);
    let s30 = t[30].clamp(vca_min, vca_max);
    eff_model.temporal_route.sense_vca_params[4] =
        (base_model.temporal_route.sense_vca_params[4] + s30).clamp(vca_min, vca_max);

    // 3. Unified `1x` `T` reflection gain (slot 22), quad wet_scale (slot 15), and slot 31 L/R.
    eff_cfg.t_refl_gain = (base_cfg.t_refl_gain + t[22].clamp(-1.0, 1.0)).clamp(0.0, 2.0);
    eff_cfg.wet_scale = (base_cfg.wet_scale + t[15].clamp(-1.0, 1.0)).clamp(0.0, 2.0);
    let s31_l = t[31].clamp(-4.0, 4.0);
    let s31_r = slot31_r.clamp(-4.0, 4.0);
    eff_cfg.slot31_lr = [
        if s31_l == 0.0 {
            base_cfg.slot31_lr[0]
        } else {
            (base_cfg.slot31_lr[0] * 2.0_f64.powf(s31_l)).clamp(0.0625, 16.0)
        },
        if s31_r == 0.0 {
            base_cfg.slot31_lr[1]
        } else {
            (base_cfg.slot31_lr[1] * 2.0_f64.powf(s31_r)).clamp(0.0625, 16.0)
        },
    ];

    // 4. Pooled Q (slots 26..=28).
    eff_model.pooled_q.gamma_bc = (base_model.pooled_q.gamma_bc + t[26]).clamp(0.0, 1.0);
    eff_model.pooled_q.zoh_rate_hz =
        (base_model.pooled_q.zoh_rate_hz - 48_000.0 * t[27]).clamp(0.0, 48_000.0);
    eff_model.pooled_q.beta_q =
        (base_model.pooled_q.beta_q + t[28]).clamp(0.0, f64::from(OP_N_PRE_MAX_BETA_Q));

    // 5. Pooled P phasor octave (slot 29).
    let p_oct = t[29].clamp(-4.0, 4.0);
    let p_scale = if p_oct == 0.0 {
        1.0
    } else {
        2.0_f64.powf(p_oct)
    };
    for l in 0..4 {
        eff_model.pooled_p.phasor_freq_hz[l] =
            (base_model.pooled_p.phasor_freq_hz[l] * p_scale).clamp(0.0, 24_000.0);
    }

    // 6. TransportQuads (slots 12..=25 excluding 15, 22 + per-quad op_t_q[0..16]).
    let coupled = base_model.is_temporal_crossbar_coupled();
    let delay_floor = if coupled {
        MIN_DELAY_CROSSBAR_SAMP
    } else {
        MIN_DELAY_STANDALONE_SAMP
    };
    let max_g = f64::from(TANK_MAX_G_LIN_F32);
    let psi_delta = t[14].clamp(-PI, PI);
    let freeze_delta = t[16].clamp(-1.0, 1.0);
    let delay_oct_glob = t[17].clamp(-3.0, 3.0);
    let lfo_depth_mult = 1.0 + t[20].clamp(-1.0, 4.0);
    let in_gain_oct = t[23].clamp(-4.0, 4.0);
    let in_gain_mult = if in_gain_oct == 0.0 {
        1.0
    } else {
        2.0_f64.powf(in_gain_oct)
    };

    for q in 0..active_quads {
        let bq = &base_model.transport_quads[q];
        if !is_op_t_quad_active(bq) {
            continue;
        }
        let eq = &mut eff_model.transport_quads[q];
        let oq = &op_t_q[q * 4..q * 4 + 4];
        let delay_oct_q = oq[0].clamp(-1.5, 1.5);
        let delay_scale = if delay_oct_glob == 0.0 && delay_oct_q == 0.0 {
            1.0
        } else {
            2.0_f64.powf(delay_oct_glob + delay_oct_q)
        };
        for k in 0..4 {
            eq.delay_samples[k] =
                ((bq.delay_samples[k] + t[12]) * delay_scale).clamp(delay_floor, 240_000.0);
            eq.lfo_depths[k] = (bq.lfo_depths[k] * lfo_depth_mult).clamp(0.0, 512.0);
            eq.input_gains[k] = (bq.input_gains[k] * in_gain_mult).clamp(-16.0, 16.0);
            eq.allpass_g[k] = (bq.allpass_g[k] + t[25]).clamp(-0.75, 0.75);
        }
        eq.g_loop = (bq.g_loop + t[13] + oq[1]).clamp(-max_g, max_g);
        eq.fb_psi = (bq.fb_psi + psi_delta).clamp(-PI, PI);
        eq.freeze_mix = (bq.freeze_mix + freeze_delta).clamp(0.0, 0.999);
        eq.ramp_rate_hz = (bq.ramp_rate_hz + t[18]).clamp(-64.0, 64.0);
        eq.lfo_rate_hz = (bq.lfo_rate_hz + t[19] + oq[3]).clamp(0.0, 16.0);
        eq.damp_pole = (bq.damp_pole + t[21] + oq[2]).clamp(0.0, 0.9995);
        eq.window_depth = (bq.window_depth + t[24]).clamp(0.0, 1.0);
    }
}

/// Exact reverse-mode pullback of [`apply_gra_81_ctrl_latch_into`]: transforms `eff_grads` into
/// accumulated `(base_grads, strip_ctrl_grads, adj_gra_81)`.
pub fn pullback_gra_81_ctrl_latch(
    base_model: &SonaV5ModelF64,
    base_cfg: &SonaV5EvalConfig,
    gra_81: &[f64; GRA_OUT_DELTA_DIM],
    eff_grads: &SonaV5EvalGrads,
    base_grads: &mut SonaV5EvalGrads,
    strip_ctrl_grads: &mut [StripCtrlGradsF64; SONA_V5_STRIPS_ULTRA],
    adj_gra_81: &mut [f64; GRA_OUT_DELTA_DIM],
) {
    base_grads.add_assign(eff_grads);

    let active_strips = SonaV5ModelF64::tier_strip_count(base_cfg.tier);
    let active_quads = SonaV5ModelF64::tier_transport_quad_count(base_cfg.tier);

    let t = &gra_81[0..32];
    let slot31_r = gra_81[GRA_OFF_SLOT31_R];
    let z_stage = &gra_81[GRA_OFF_Z_STAGE..GRA_OFF_Z_STAGE + 16];
    let z_head = &gra_81[GRA_OFF_Z_HEAD..GRA_OFF_Z_HEAD + GRA_Z_HEAD_DIM];
    let g_strip_delta = &gra_81[GRA_OFF_G_STRIP..GRA_OFF_G_STRIP + 8];
    let op_t_q = &gra_81[GRA_OFF_OP_T_Q..GRA_OFF_OP_T_Q + 16];

    let max_k = f64::from(MAX_LTV_TPT_K_BASE);
    let max_drv = f64::from(MAX_SHAPE_S_DRIVE);
    let max_bdyn = f64::from(MAX_DYN_D_B_DYN);
    let hwy_oct = t[10].clamp(-1.5, 1.5);
    let hwy_scale = 2.0_f64.powf(hwy_oct);
    let hwy_open = t[10] > -1.5 && t[10] < 1.5;
    let vt_oct = t[11].clamp(-1.5, 1.5);
    let vt_scale = 2.0_f64.powf(vt_oct);
    let vt_open = t[11] > -1.5 && t[11] < 1.5;

    // 1. Strips
    for s in 0..active_strips {
        let bs = &base_model.strips[s];
        let eg = &eff_grads.strips[s];
        let bg = &mut base_grads.strips[s];
        let scg = &mut strip_ctrl_grads[s];

        let g_raw = base_cfg.g_strip[s] + g_strip_delta[s];
        if g_raw > 0.0 && g_raw < 2.0 {
            adj_gra_81[GRA_OFF_G_STRIP + s] += eg.g_strip;
        }

        for l in 0..4 {
            bg.w_hwy_mid[l] += eg.w_hwy_mid[l] * (hwy_scale - 1.0);
            bg.w_hwy_side[l] += eg.w_hwy_side[l] * (hwy_scale - 1.0);
            if hwy_open {
                adj_gra_81[10] += (eg.w_hwy_mid[l] * bs.w_hwy_mid[l]
                    + eg.w_hwy_side[l] * bs.w_hwy_side[l])
                    * hwy_scale
                    * LN_2;
            }
            bg.w_vt_mid[l] += eg.w_vt_mid[l] * (vt_scale - 1.0);
            bg.w_vt_side[l] += eg.w_vt_side[l] * (vt_scale - 1.0);
            if vt_open {
                adj_gra_81[11] += (eg.w_vt_mid[l] * bs.w_vt_mid[l]
                    + eg.w_vt_side[l] * bs.w_vt_side[l])
                    * vt_scale
                    * LN_2;
            }
        }

        for st in 0..SONA_V5_STAGES_L {
            let cell_base = if st < 4 { st * 4 } else { 12 };
            for l in 0..4 {
                let zv = z_stage[cell_base + l];
                let g_oct_raw = t[0] + bs.z_stage_l_g[st][l] * zv;
                if g_oct_raw > -4.0 && g_oct_raw < 4.0 {
                    let ag = eg.stages_l[st].log2_fc_hz[l];
                    adj_gra_81[0] += ag;
                    scg.z_stage_l_g[st][l] += ag * zv;
                    adj_gra_81[GRA_OFF_Z_STAGE + cell_base + l] += ag * bs.z_stage_l_g[st][l];
                }

                let k_delta_raw = t[1] + bs.z_stage_l_k[st][l] * zv;
                let k_delta = k_delta_raw.clamp(-0.8, 2.0);
                let k_eff_raw = bs.stages_l[st].k[l] + k_delta;
                let ak = eg.stages_l[st].k[l];
                if k_eff_raw <= 0.01 || k_eff_raw >= max_k {
                    bg.stages_l[st].k[l] -= ak;
                } else if k_delta_raw > -0.8 && k_delta_raw < 2.0 {
                    adj_gra_81[1] += ak;
                    scg.z_stage_l_k[st][l] += ak * zv;
                    adj_gra_81[GRA_OFF_Z_STAGE + cell_base + l] += ak * bs.z_stage_l_k[st][l];
                }
            }
        }

        for c in 0..SONA_V5_CELLS_PER_STRIP {
            for l in 0..4 {
                let zv = z_stage[c * 4 + l];
                let drv_oct_raw = t[2 + c] + bs.z_stage_s_drive[c][l] * zv;
                let drv_oct = drv_oct_raw.clamp(-4.0, 4.0);
                let mult = 2.0_f64.powf(drv_oct);
                let drv_raw = bs.stages_s[c].drive[l] * mult;
                let ad = eg.stages_s[c].drive[l];
                bg.stages_s[c].drive[l] -= ad;
                if drv_raw > 0.0 && drv_raw < max_drv {
                    bg.stages_s[c].drive[l] += ad * mult;
                    if drv_oct_raw > -4.0 && drv_oct_raw < 4.0 {
                        let a_oct = ad * drv_raw * LN_2;
                        adj_gra_81[2 + c] += a_oct;
                        scg.z_stage_s_drive[c][l] += a_oct * zv;
                        adj_gra_81[GRA_OFF_Z_STAGE + c * 4 + l] += a_oct * bs.z_stage_s_drive[c][l];
                    }
                }

                let bias_raw = bs.stages_d[c].b_dyn[l] + t[6 + c] + bs.z_stage_d_bias[c][l] * zv;
                let ab = eg.stages_d[c].b_dyn[l];
                if bias_raw <= -max_bdyn || bias_raw >= max_bdyn {
                    bg.stages_d[c].b_dyn[l] -= ab;
                } else {
                    adj_gra_81[6 + c] += ab;
                    scg.z_stage_d_bias[c][l] += ab * zv;
                    adj_gra_81[GRA_OFF_Z_STAGE + c * 4 + l] += ab * bs.z_stage_d_bias[c][l];
                }
            }
        }

        for ch in 0..2 {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                let aw = eg.w_ro_lr[ch][f];
                if aw == 0.0 {
                    continue;
                }
                let mut acc = bs.w_ro_lr[ch][f];
                for (k, &zk) in z_head.iter().enumerate() {
                    acc += zk * bs.w_ro_head[k][ch][f];
                }
                if acc <= -64.0 || acc >= 64.0 {
                    bg.w_ro_lr[ch][f] -= aw;
                } else {
                    for (k, &zk) in z_head.iter().enumerate() {
                        scg.w_ro_head[k][ch][f] += aw * zk;
                        adj_gra_81[GRA_OFF_Z_HEAD + k] += aw * bs.w_ro_head[k][ch][f];
                    }
                }
            }
        }
    }

    // 2. Front-end D_0 Log-Knee VCA makeup bias (slot 30)
    let vca_min = f64::from(LOG_VCA_MIN_OCT);
    let vca_max = f64::from(LOG_VCA_MAX_OCT);
    let bm_raw = base_model.temporal_route.sense_vca_params[4] + t[30].clamp(vca_min, vca_max);
    let abm = eff_grads.d0_front.d_sense_vca_params[4];
    if bm_raw <= vca_min || bm_raw >= vca_max {
        base_grads.d0_front.d_sense_vca_params[4] -= abm;
    } else if t[30] > vca_min && t[30] < vca_max {
        adj_gra_81[30] += abm;
    }

    // 3. Reflection gain (slot 22), quad wet_scale (slot 15), & slot 31 L/R (slots 31, 32)
    let refl_raw = base_cfg.t_refl_gain + t[22].clamp(-1.0, 1.0);
    if refl_raw > 0.0 && refl_raw < 2.0 && t[22] > -1.0 && t[22] < 1.0 {
        adj_gra_81[22] += eff_grads.d_t_refl_gain;
    }
    let wet_raw = base_cfg.wet_scale + t[15].clamp(-1.0, 1.0);
    if wet_raw > 0.0 && wet_raw < 2.0 && t[15] > -1.0 && t[15] < 1.0 {
        adj_gra_81[15] += eff_grads.d_wet_scale;
    }
    let s31_raw = [t[31], slot31_r];
    let s31_idx = [31_usize, GRA_OFF_SLOT31_R];
    for ch in 0..2 {
        let oct = s31_raw[ch].clamp(-4.0, 4.0);
        let mult = 2.0_f64.powf(oct);
        let eff_g = base_cfg.slot31_lr[ch] * mult;
        if eff_g > 0.0625 && eff_g < 16.0 && s31_raw[ch] > -4.0 && s31_raw[ch] < 4.0 {
            adj_gra_81[s31_idx[ch]] += eff_grads.d_slot31_lr[ch] * eff_g * LN_2;
        }
    }

    // 4. Pooled Q (slots 26..=28)
    let gq_raw = base_model.pooled_q.gamma_bc + t[26];
    if gq_raw <= 0.0 || gq_raw >= 1.0 {
        base_grads.d_pooled_q.d_gamma_bc -= eff_grads.d_pooled_q.d_gamma_bc;
    } else {
        adj_gra_81[26] += eff_grads.d_pooled_q.d_gamma_bc;
    }
    let zr_raw = base_model.pooled_q.zoh_rate_hz - 48_000.0 * t[27];
    if zr_raw <= 0.0 || zr_raw >= 48_000.0 {
        base_grads.d_q_zoh_rate_hz -= eff_grads.d_q_zoh_rate_hz;
    } else {
        adj_gra_81[27] += eff_grads.d_q_zoh_rate_hz * (-48_000.0);
    }
    let bq_raw = base_model.pooled_q.beta_q + t[28];
    if bq_raw <= 0.0 || bq_raw >= f64::from(OP_N_PRE_MAX_BETA_Q) {
        base_grads.d_pooled_q.d_beta_q -= eff_grads.d_pooled_q.d_beta_q;
    } else {
        adj_gra_81[28] += eff_grads.d_pooled_q.d_beta_q;
    }

    // 5. TransportQuads (slots 12..=25 excluding 15, 22 + per-quad op_t_q[0..16])
    let coupled = base_model.is_temporal_crossbar_coupled();
    let delay_floor = if coupled {
        MIN_DELAY_CROSSBAR_SAMP
    } else {
        MIN_DELAY_STANDALONE_SAMP
    };
    let max_g = f64::from(TANK_MAX_G_LIN_F32);
    let delay_oct_glob = t[17].clamp(-3.0, 3.0);
    let lfo_depth_mult = 1.0 + t[20].clamp(-1.0, 4.0);
    let in_gain_oct = t[23].clamp(-4.0, 4.0);
    let in_gain_mult = 2.0_f64.powf(in_gain_oct);

    for q in 0..active_quads {
        let bq = &base_model.transport_quads[q];
        if !is_op_t_quad_active(bq) {
            continue;
        }
        let eqg = &eff_grads.transport_quads[q];
        let bqg = &mut base_grads.transport_quads[q];
        let oq_base = GRA_OFF_OP_T_Q + q * 4;
        let oq = &op_t_q[q * 4..q * 4 + 4];
        let delay_oct_q = oq[0].clamp(-1.5, 1.5);
        let delay_scale = 2.0_f64.powf(delay_oct_glob + delay_oct_q);

        for k in 0..4 {
            let d_raw = (bq.delay_samples[k] + t[12]) * delay_scale;
            let ad = eqg.d_delay_samples[k];
            bqg.d_delay_samples[k] -= ad;
            if d_raw > delay_floor && d_raw < 240_000.0 {
                bqg.d_delay_samples[k] += ad * delay_scale;
                adj_gra_81[12] += ad * delay_scale;
                let a_oct = ad * d_raw * LN_2;
                if t[17] > -3.0 && t[17] < 3.0 {
                    adj_gra_81[17] += a_oct;
                }
                if oq[0] > -1.5 && oq[0] < 1.5 {
                    adj_gra_81[oq_base] += a_oct;
                }
            }

            let ld_raw = bq.lfo_depths[k] * lfo_depth_mult;
            let ald = eqg.d_lfo_depths[k];
            bqg.d_lfo_depths[k] -= ald;
            if ld_raw > 0.0 && ld_raw < 512.0 {
                bqg.d_lfo_depths[k] += ald * lfo_depth_mult;
                if t[20] > -1.0 && t[20] < 4.0 {
                    adj_gra_81[20] += ald * bq.lfo_depths[k];
                }
            }

            let ig_raw = bq.input_gains[k] * in_gain_mult;
            let aig = eqg.d_input_gains[k];
            bqg.d_input_gains[k] -= aig;
            if ig_raw > -16.0 && ig_raw < 16.0 {
                bqg.d_input_gains[k] += aig * in_gain_mult;
                if t[23] > -4.0 && t[23] < 4.0 {
                    adj_gra_81[23] += aig * ig_raw * LN_2;
                }
            }

            let ap_raw = bq.allpass_g[k] + t[25];
            if ap_raw <= -0.75 || ap_raw >= 0.75 {
                bqg.d_allpass_g[k] -= eqg.d_allpass_g[k];
            } else {
                adj_gra_81[25] += eqg.d_allpass_g[k];
            }
        }

        let gl_raw = bq.g_loop + t[13] + oq[1];
        if gl_raw <= -max_g || gl_raw >= max_g {
            bqg.d_g_loop -= eqg.d_g_loop;
        } else {
            adj_gra_81[13] += eqg.d_g_loop;
            adj_gra_81[oq_base + 1] += eqg.d_g_loop;
        }

        let psi_raw = bq.fb_psi + t[14].clamp(-PI, PI);
        if psi_raw <= -PI || psi_raw >= PI {
            bqg.d_fb_psi -= eqg.d_fb_psi;
        } else if t[14] > -PI && t[14] < PI {
            adj_gra_81[14] += eqg.d_fb_psi;
        }

        let frz_raw = bq.freeze_mix + t[16].clamp(-1.0, 1.0);
        if frz_raw <= 0.0 || frz_raw >= 0.999 {
            bqg.d_freeze_mix -= eqg.d_freeze_mix;
        } else if t[16] > -1.0 && t[16] < 1.0 {
            adj_gra_81[16] += eqg.d_freeze_mix;
        }

        let rr_raw = bq.ramp_rate_hz + t[18];
        if rr_raw <= -64.0 || rr_raw >= 64.0 {
            bqg.d_ramp_rate_hz -= eqg.d_ramp_rate_hz;
        } else {
            adj_gra_81[18] += eqg.d_ramp_rate_hz;
        }

        let lr_raw = bq.lfo_rate_hz + t[19] + oq[3];
        if lr_raw <= 0.0 || lr_raw >= 16.0 {
            bqg.d_lfo_rate_hz -= eqg.d_lfo_rate_hz;
        } else {
            adj_gra_81[19] += eqg.d_lfo_rate_hz;
            adj_gra_81[oq_base + 3] += eqg.d_lfo_rate_hz;
        }

        let dp_raw = bq.damp_pole + t[21] + oq[2];
        if dp_raw <= 0.0 || dp_raw >= 0.9995 {
            bqg.d_damp_pole -= eqg.d_damp_pole;
        } else {
            adj_gra_81[21] += eqg.d_damp_pole;
            adj_gra_81[oq_base + 2] += eqg.d_damp_pole;
        }

        let wd_raw = bq.window_depth + t[24];
        if wd_raw <= 0.0 || wd_raw >= 1.0 {
            bqg.d_window_depth -= eqg.d_window_depth;
        } else {
            adj_gra_81[24] += eqg.d_window_depth;
        }
    }
}

/// Expands per-`3 kHz`-tick `GRA` targets (`tick_targets[0..n_ticks]`) into `4`-frame linear
/// micro-ramped `81`-target states matching `dnam_vm::control::bus::state::GraRampBank`
/// (un-ramped Psi slot `{14}` snaps on microchunk `0` of each `K_ctrl` window; Strip-Highway
/// slots `{10, 11}` micro-ramp linearly).
#[must_use]
pub fn build_3khz_microchunk_schedule_81(
    tick_targets: &[[f64; GRA_OUT_DELTA_DIM]],
    n_frames: usize,
    sample_rate_hz: f64,
    snap_initial_tick: bool,
) -> Vec<[f64; GRA_OUT_DELTA_DIM]> {
    let micro = MICRO_RAMP_FRAMES as usize;
    let n_micro = n_frames.div_ceil(micro);
    if n_micro == 0 || tick_targets.is_empty() {
        return vec![[0.0; GRA_OUT_DELTA_DIM]; n_micro];
    }
    let ctrl_stride = (control_stride_for_rate(sample_rate_hz as f32) as usize).max(micro);
    let chunks_per_tick = (ctrl_stride / micro).max(1);
    let mut out = vec![[0.0_f64; GRA_OUT_DELTA_DIM]; n_micro];

    for (m, dst) in out.iter_mut().enumerate() {
        let tick = (m / chunks_per_tick).min(tick_targets.len() - 1);
        let sub_chunk = m % chunks_per_tick;
        let cur_tgt = &tick_targets[tick];
        let prev_tgt = if tick == 0 {
            if snap_initial_tick {
                cur_tgt
            } else {
                &[0.0_f64; GRA_OUT_DELTA_DIM]
            }
        } else {
            &tick_targets[tick - 1]
        };
        let frac = ((sub_chunk + 1) as f64) / (chunks_per_tick as f64);
        for r in 0..GRA_OUT_DELTA_DIM {
            if is_unramped_kautz_or_psi_slot(r) {
                dst[r] = cur_tgt[r];
            } else {
                dst[r] = prev_tgt[r] + frac * (cur_tgt[r] - prev_tgt[r]);
            }
        }
    }
    out
}

/// Exact linear reverse-mode pullback of [`build_3khz_microchunk_schedule_81`].
#[must_use]
pub(crate) fn pullback_3khz_microchunk_schedule_81(
    adj_micro: &[[f64; GRA_OUT_DELTA_DIM]],
    n_ticks: usize,
    sample_rate_hz: f64,
    snap_initial_tick: bool,
) -> Vec<[f64; GRA_OUT_DELTA_DIM]> {
    let mut adj_ticks = vec![[0.0_f64; GRA_OUT_DELTA_DIM]; n_ticks];
    if n_ticks == 0 || adj_micro.is_empty() {
        return adj_ticks;
    }
    let micro = MICRO_RAMP_FRAMES as usize;
    let ctrl_stride = (control_stride_for_rate(sample_rate_hz as f32) as usize).max(micro);
    let chunks_per_tick = (ctrl_stride / micro).max(1);

    for (m, am) in adj_micro.iter().enumerate() {
        let tick = (m / chunks_per_tick).min(n_ticks - 1);
        let sub_chunk = m % chunks_per_tick;
        let frac = ((sub_chunk + 1) as f64) / (chunks_per_tick as f64);
        for r in 0..GRA_OUT_DELTA_DIM {
            let v = am[r];
            if v == 0.0 {
                continue;
            }
            if is_unramped_kautz_or_psi_slot(r) {
                adj_ticks[tick][r] += v;
            } else if tick == 0 {
                if snap_initial_tick {
                    adj_ticks[0][r] += v;
                } else {
                    adj_ticks[0][r] += frac * v;
                }
            } else {
                adj_ticks[tick][r] += frac * v;
                adj_ticks[tick - 1][r] += (1.0 - frac) * v;
            }
        }
    }
    adj_ticks
}

#[cfg(test)]
mod tests {
    use dnam_vm::Tier;

    use super::*;

    fn dot_eff_objective(m: &SonaV5ModelF64, c: &SonaV5EvalConfig, w: &SonaV5EvalGrads) -> f64 {
        let q = &m.transport_quads[0];
        let qg = &w.transport_quads[0];
        let s = &m.strips[0];
        let sg = &w.strips[0];
        let mut acc = c.g_strip[0] * sg.g_strip
            + c.t_refl_gain * w.d_t_refl_gain
            + c.wet_scale * w.d_wet_scale
            + c.slot31_lr[0] * w.d_slot31_lr[0]
            + c.slot31_lr[1] * w.d_slot31_lr[1]
            + m.temporal_route.sense_vca_params[4] * w.d0_front.d_sense_vca_params[4]
            + m.pooled_q.gamma_bc * w.d_pooled_q.d_gamma_bc
            + m.pooled_q.zoh_rate_hz * w.d_q_zoh_rate_hz
            + m.pooled_q.beta_q * w.d_pooled_q.d_beta_q
            + q.g_loop * qg.d_g_loop
            + q.fb_psi * qg.d_fb_psi
            + q.freeze_mix * qg.d_freeze_mix
            + q.ramp_rate_hz * qg.d_ramp_rate_hz
            + q.lfo_rate_hz * qg.d_lfo_rate_hz
            + q.damp_pole * qg.d_damp_pole
            + q.window_depth * qg.d_window_depth;
        for l in 0..4 {
            acc += s.w_hwy_mid[l] * sg.w_hwy_mid[l]
                + s.w_hwy_side[l] * sg.w_hwy_side[l]
                + s.w_vt_mid[l] * sg.w_vt_mid[l]
                + s.w_vt_side[l] * sg.w_vt_side[l]
                + s.stages_l[0].log2_fc_hz[l] * sg.stages_l[0].log2_fc_hz[l]
                + s.stages_l[0].k[l] * sg.stages_l[0].k[l]
                + s.stages_s[0].drive[l] * sg.stages_s[0].drive[l]
                + s.stages_d[0].b_dyn[l] * sg.stages_d[0].b_dyn[l]
                + q.delay_samples[l] * qg.d_delay_samples[l]
                + q.lfo_depths[l] * qg.d_lfo_depths[l]
                + q.input_gains[l] * qg.d_input_gains[l]
                + q.allpass_g[l] * qg.d_allpass_g[l];
        }
        acc += s.w_ro_lr[0][0] * sg.w_ro_lr[0][0] + s.w_ro_lr[1][8] * sg.w_ro_lr[1][8];
        acc
    }

    #[test]
    fn test_ctrl_latch_81_active_transport_quad_central_fd_rails_and_schedule_adjoint() {
        let mut base = SonaV5ModelF64::new(48_000.0);
        base.strips[0].w_hwy_mid = [0.4, -0.3, 0.2, -0.1];
        base.strips[0].w_hwy_side = [0.15, -0.1, 0.08, -0.05];
        base.strips[0].w_vt_mid = [0.35, -0.25, 0.18, 0.12];
        base.strips[0].w_vt_side = [-0.12, 0.14, -0.09, 0.07];
        base.strips[0].z_stage_l_g[0] = [0.4, -0.3, 0.2, -0.1];
        base.strips[0].z_stage_l_k[0] = [0.2, -0.15, 0.1, 0.05];
        base.strips[0].z_stage_s_drive[0] = [0.3, -0.2, 0.15, -0.1];
        base.strips[0].z_stage_d_bias[0] = [0.25, -0.2, 0.15, -0.1];
        base.strips[0].stages_s[0].drive = [1.4, 1.2, 1.1, 1.3];
        base.strips[0].w_ro_lr[0][0] = 0.5;
        base.strips[0].w_ro_lr[1][8] = -0.4;
        base.strips[0].w_ro_head[0][0][0] = 0.6;
        base.strips[0].w_ro_head[1][1][8] = -0.5;
        base.pooled_p.phasor_freq_hz = [1.5, 2.5, 3.5, 4.5];
        base.pooled_q.gamma_bc = 0.45;
        base.pooled_q.zoh_rate_hz = 16_000.0;
        base.pooled_q.beta_q = 4.0;
        base.temporal_route.sense_vca_params[4] = 0.2;
        base.temporal_route.opt_to_lr[0] = [0.4, -0.3];
        base.strips[0].w_vt_mid[0] = 0.35;
        base.transport_quads[0].delay_samples = [48.0, 64.0, 82.0, 105.0];
        base.transport_quads[0].lfo_depths = [3.0, 4.0, 2.5, 3.5];
        base.transport_quads[0].input_gains = [0.5, -0.4, 0.35, -0.3];
        base.transport_quads[0].allpass_g = [0.2, -0.2, 0.15, -0.15];
        base.transport_quads[0].wet_tap_l = [0.3; 4];
        base.transport_quads[0].wet_tap_r = [0.3; 4];
        base.transport_quads[0].g_loop = 0.35;
        base.transport_quads[0].fb_psi = 0.4;
        base.transport_quads[0].freeze_mix = 0.3;
        base.transport_quads[0].ramp_rate_hz = 1.2;
        base.transport_quads[0].lfo_rate_hz = 2.4;
        base.transport_quads[0].damp_pole = 0.45;
        base.transport_quads[0].window_depth = 0.5;

        let cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            ..SonaV5EvalConfig::default()
        };
        let mut gra = [0.0_f64; GRA_OUT_DELTA_DIM];
        for (i, slot) in gra.iter_mut().enumerate() {
            *slot = 0.07 * (((i as f64) * 0.37).sin());
        }

        let mut eff_grads = SonaV5EvalGrads::zero();
        eff_grads.strips[0].g_strip = 0.7;
        eff_grads.strips[0].w_hwy_mid = [0.5, -0.4, 0.3, -0.2];
        eff_grads.strips[0].w_hwy_side = [0.2, 0.1, -0.3, 0.25];
        eff_grads.strips[0].w_vt_mid = [-0.35, 0.45, -0.25, 0.15];
        eff_grads.strips[0].w_vt_side = [0.15, -0.2, 0.3, -0.1];
        eff_grads.strips[0].stages_l[0].log2_fc_hz = [0.4, -0.3, 0.2, 0.1];
        eff_grads.strips[0].stages_l[0].k = [0.3, -0.2, 0.25, -0.15];
        eff_grads.strips[0].stages_s[0].drive = [0.5, -0.3, 0.4, -0.2];
        eff_grads.strips[0].stages_d[0].b_dyn = [0.3, 0.2, -0.4, 0.1];
        eff_grads.strips[0].w_ro_lr[0][0] = 0.8;
        eff_grads.strips[0].w_ro_lr[1][8] = -0.6;
        eff_grads.d0_front.d_sense_vca_params[4] = 0.5;
        eff_grads.d_t_refl_gain = -0.4;
        eff_grads.d_wet_scale = 0.6;
        eff_grads.d_slot31_lr = [0.45, -0.35];
        eff_grads.d_pooled_q.d_gamma_bc = 0.3;
        eff_grads.d_q_zoh_rate_hz = -1.0e-4;
        eff_grads.d_pooled_q.d_beta_q = 0.25;
        eff_grads.transport_quads[0].d_delay_samples = [0.2, -0.15, 0.1, 0.25];
        eff_grads.transport_quads[0].d_lfo_depths = [0.3, -0.2, 0.15, -0.1];
        eff_grads.transport_quads[0].d_input_gains = [0.4, -0.3, 0.2, -0.25];
        eff_grads.transport_quads[0].d_allpass_g = [0.35, -0.25, 0.15, -0.2];
        eff_grads.transport_quads[0].d_g_loop = 0.55;
        eff_grads.transport_quads[0].d_fb_psi = -0.45;
        eff_grads.transport_quads[0].d_freeze_mix = 0.35;
        eff_grads.transport_quads[0].d_ramp_rate_hz = -0.25;
        eff_grads.transport_quads[0].d_lfo_rate_hz = 0.4;
        eff_grads.transport_quads[0].d_damp_pole = -0.5;
        eff_grads.transport_quads[0].d_window_depth = 0.3;

        let mut base_grads = SonaV5EvalGrads::zero();
        let mut strip_ctrl = [StripCtrlGradsF64::zero(); SONA_V5_STRIPS_ULTRA];
        let mut adj_gra = [0.0_f64; GRA_OUT_DELTA_DIM];
        pullback_gra_81_ctrl_latch(
            &base,
            &cfg,
            &gra,
            &eff_grads,
            &mut base_grads,
            &mut strip_ctrl,
            &mut adj_gra,
        );

        let eps = 1.0e-6;
        let mut eff_p = base.clone();
        let mut eff_m = base.clone();
        let mut cfg_p = cfg;
        let mut cfg_m = cfg;
        for idx in 0..GRA_OUT_DELTA_DIM {
            if idx == 29 {
                continue;
            }
            let mut gp = gra;
            let mut gm = gra;
            gp[idx] += eps;
            gm[idx] -= eps;
            apply_gra_81_ctrl_latch_into(&base, &cfg, &gp, &mut eff_p, &mut cfg_p);
            apply_gra_81_ctrl_latch_into(&base, &cfg, &gm, &mut eff_m, &mut cfg_m);
            let fd = (dot_eff_objective(&eff_p, &cfg_p, &eff_grads)
                - dot_eff_objective(&eff_m, &cfg_m, &eff_grads))
                / (2.0 * eps);
            let denom = fd.abs().max(adj_gra[idx].abs()).max(1.0e-8);
            assert!(
                (adj_gra[idx] - fd).abs() / denom < 1.0e-6,
                "ctrl_latch slot {idx} FD mismatch: adj={} vs fd={fd}",
                adj_gra[idx]
            );
        }

        // Saturated clamp rails zero out clamped base/GRA derivatives cleanly.
        let mut rail_gra = [80.0_f64; GRA_OUT_DELTA_DIM];
        rail_gra[1] = -20.0;
        rail_gra[27] = 20.0;
        base.strips[0].w_ro_lr[0][0] = 63.5;
        base.strips[0].w_ro_head[0][0][0] = 10.0;
        let mut bg_rail = SonaV5EvalGrads::zero();
        let mut sc_rail = [StripCtrlGradsF64::zero(); SONA_V5_STRIPS_ULTRA];
        let mut ag_rail = [0.0_f64; GRA_OUT_DELTA_DIM];
        apply_gra_81_ctrl_latch_into(&base, &cfg, &rail_gra, &mut eff_p, &mut cfg_p);
        pullback_gra_81_ctrl_latch(
            &base,
            &cfg,
            &rail_gra,
            &eff_grads,
            &mut bg_rail,
            &mut sc_rail,
            &mut ag_rail,
        );
        assert_eq!(ag_rail[26], 0.0);
        assert_eq!(ag_rail[27], 0.0);
        assert_eq!(ag_rail[28], 0.0);
        assert_eq!(ag_rail[13], 0.0);
        assert_eq!(ag_rail[14], 0.0);
        assert_eq!(ag_rail[16], 0.0);
        assert_eq!(ag_rail[18], 0.0);
        assert_eq!(ag_rail[19], 0.0);
        assert_eq!(ag_rail[21], 0.0);
        assert_eq!(ag_rail[24], 0.0);
        assert_eq!(ag_rail[25], 0.0);
        assert_eq!(ag_rail[30], 0.0);

        // 3 kHz micro-ramp schedule & exact linear adjoint dot-product identity.
        assert!(build_3khz_microchunk_schedule_81(&[], 16, 48_000.0, false).len() == 4);
        assert!(pullback_3khz_microchunk_schedule_81(&[], 0, 48_000.0, false).is_empty());
        let ticks = [gra, rail_gra.map(|v| 0.01 * v), gra.map(|v| -0.5 * v)];
        for snap in [false, true] {
            let sched = build_3khz_microchunk_schedule_81(&ticks, 40, 48_000.0, snap);
            let adj_micro: Vec<[f64; GRA_OUT_DELTA_DIM]> = (0..sched.len())
                .map(|m| core::array::from_fn(|r| (((m * 7 + r) as f64) * 0.19).cos() * 0.3))
                .collect();
            let adj_ticks =
                pullback_3khz_microchunk_schedule_81(&adj_micro, ticks.len(), 48_000.0, snap);
            let lhs: f64 = sched
                .iter()
                .zip(&adj_micro)
                .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| x * y))
                .sum();
            let rhs: f64 = ticks
                .iter()
                .zip(&adj_ticks)
                .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| x * y))
                .sum();
            assert!((lhs - rhs).abs() < 1.0e-12);
        }
    }
}
