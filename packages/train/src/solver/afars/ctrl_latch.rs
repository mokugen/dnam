//! Exact host `f64` `AFARS` target latching, analytical chain-rule gradient pullback, and
//! stationary / `3 kHz` trajectory forward evaluators matching `dnam-vm`'s `ctrl_latch.rs` and
//! `strip_hot/hydrate/targets.rs` (`ADR-0030`, `ref[dsp.ctrl.dispatch.modulation-laws]`,
//! `ref[train.pipeline.control-projection-fit]`).

mod pullback;

pub use pullback::pullback_afars_targets_f64;

use core::f64::consts::{LOG2_10, PI};

use dnam_kernels::{
    MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_W_P, MAX_LTV_OCT_WEIGHT, MAX_LTV_TPT_K_BASE,
    MAX_LTV_TPT_W_K, MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_G_EVEN, OP_N_PRE_MAX_BETA_Q,
    OP_N_PRE_V4_MAX_ZOH_HOLD_DEPTH, SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP,
    SONA_V5_STAGES_L, TANK_MAX_G_LIN_F32,
};
use dnam_vm::Tier;
use dnam_vm::bin::{
    AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetKind, OpTQuadParam, PooledQParam, ReflTapParam,
    StripDParam, StripLParam, StripSParam, T_REFL_BANK_TAPS,
};

use crate::control::clamp::dynamic::{DYNAMIC_ALLPASS_G_MAX, DYNAMIC_DAMP_POLE_MAX};
use crate::error::TrainError;
use crate::solver::eval::{SonaV5EvalConfig, SonaV5ForwardOutput, eval_v5_model_forward};
use crate::solver::model::{
    MAX_LOG2_FC_HZ, MIN_LOG2_FC_HZ, NUM_TRANSPORT_QUADS_ULTRA, SONA_V5_STRIPS_ULTRA, SonaV5ModelF64,
};

const T_REFL_MAX_GAIN_F64: f64 = 8.0;

/// Applied `AFARS` model + evaluation configuration produced by [`apply_afars_targets_to_model_f64`].
#[derive(Clone, Debug)]
pub struct AppliedAfarsModelF64 {
    /// Modulated host `f64` model ready for [`eval_v5_model_forward`] / [`eval_v5_model_chunked_bptt`].
    pub model: SonaV5ModelF64,
    /// Evaluation config with latched `g_strip`, `slot31_lr`, `t_refl_gain`, and `wet_scale`.
    pub eval_cfg: SonaV5EvalConfig,
}

#[inline]
pub(super) fn clamp_f64_clean(v: f64, lo: f64, hi: f64) -> f64 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        0.0_f64.clamp(lo, hi)
    }
}

/// Applies an arbitrary slice of `(AfarsTargetKind, delta)` natural-coordinate deltas and dense
/// `SO(8)` `z_head[0..8]` onto `base`, returning an [`AppliedAfarsModelF64`] matching `dnam-vm`'s
/// `ctrl_latch.rs` + `strip_hot/hydrate/targets.rs` (`0-ULP` identity when all deltas == `0.0`).
#[must_use]
pub fn apply_afars_targets_to_model_f64(
    base: &SonaV5ModelF64,
    base_cfg: &SonaV5EvalConfig,
    target_kinds: &[AfarsTargetKind],
    deltas: &[f64],
    z_head: &[f64; AFARS_Z_HEAD_DIM],
) -> AppliedAfarsModelF64 {
    let mut model = base.clone();
    let mut cfg = *base_cfg;
    let active_strips = SonaV5ModelF64::tier_strip_count(cfg.tier);
    let active_quads = SonaV5ModelF64::tier_transport_quad_count(cfg.tier);
    let n_refl = SonaV5ModelF64::tier_t_refl_count(cfg.tier);
    let n = target_kinds.len().min(deltas.len()).min(AFARS_MAX_TARGETS);

    let mut global_hwy_oct = 0.0_f64;
    let mut global_vt_oct = 0.0_f64;
    let mut strip_hwy_oct = [0.0_f64; SONA_V5_STRIPS_ULTRA];
    let mut strip_vt_oct = [0.0_f64; SONA_V5_STRIPS_ULTRA];
    let mut refl_bank_oct = [0.0_f64; 4];
    let mut refl_gl_d = [0.0_f64; 64];
    let mut refl_gr_d = [0.0_f64; 64];
    let mut refl_damp_oct = [0.0_f64; 64];
    let mut q_gamma_d = 0.0_f64;
    let mut q_zoh_d = 0.0_f64;
    let mut q_beta_d = 0.0_f64;
    let mut slot31_oct = [0.0_f64; 2];
    let mut quad_delay_oct = [0.0_f64; NUM_TRANSPORT_QUADS_ULTRA];
    let mut quad_delay_samp = [0.0_f64; NUM_TRANSPORT_QUADS_ULTRA];
    let mut quad_wet_delta = [0.0_f64; NUM_TRANSPORT_QUADS_ULTRA];
    let mut any_quad_wet = false;
    let mut quad_freeze_d = [0.0_f64; NUM_TRANSPORT_QUADS_ULTRA];
    let mut quad_lfo_depth_oct = [0.0_f64; NUM_TRANSPORT_QUADS_ULTRA];
    let mut quad_allpass_d = [0.0_f64; NUM_TRANSPORT_QUADS_ULTRA];

    for i in 0..n {
        let d = if deltas[i].is_finite() {
            deltas[i]
        } else {
            0.0
        };
        match target_kinds[i] {
            AfarsTargetKind::StripL {
                strip,
                stage,
                lane,
                param,
            } => {
                let (s, st, l) = (usize::from(strip), usize::from(stage), usize::from(lane));
                if s >= active_strips || st >= SONA_V5_STAGES_L || l >= 4 {
                    continue;
                }
                let ls = &mut model.strips[s].stages_l[st];
                match param {
                    StripLParam::Log2Fc => {
                        let g_oct = clamp_f64_clean(d, -4.0, 4.0);
                        ls.log2_fc_hz[l] =
                            (ls.log2_fc_hz[l] + g_oct).clamp(MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
                    }
                    StripLParam::K => {
                        let max_k = f64::from(MAX_LTV_TPT_K_BASE);
                        let kd = clamp_f64_clean(d, -max_k, max_k);
                        ls.k[l] = (ls.k[l] + kd).clamp(0.01, max_k);
                    }
                    StripLParam::CLp if st < 5 => {
                        ls.c_lp[l] =
                            (ls.c_lp[l] + clamp_f64_clean(d, -16.0, 16.0)).clamp(-16.0, 16.0);
                    }
                    StripLParam::CBp if st < 5 => {
                        ls.c_bp[l] =
                            (ls.c_bp[l] + clamp_f64_clean(d, -16.0, 16.0)).clamp(-16.0, 16.0);
                    }
                    StripLParam::CU if st < 5 => {
                        ls.c_u[l] =
                            (ls.c_u[l] + clamp_f64_clean(d, -16.0, 16.0)).clamp(-16.0, 16.0);
                    }
                    StripLParam::EnvWG if st >= 1 => {
                        let lim = f64::from(MAX_LTV_OCT_WEIGHT);
                        ls.env_w_g[l] =
                            (ls.env_w_g[l] + clamp_f64_clean(d, -lim, lim)).clamp(-lim, lim);
                    }
                    StripLParam::EnvWK if st >= 1 => {
                        let lim = f64::from(MAX_LTV_TPT_W_K);
                        ls.env_w_k[l] =
                            (ls.env_w_k[l] + clamp_f64_clean(d, -lim, lim)).clamp(0.0, lim);
                    }
                    StripLParam::PWG => {
                        let lim = f64::from(MAX_LTV_OCT_WEIGHT);
                        ls.p_w_g[l] =
                            (ls.p_w_g[l] + clamp_f64_clean(d, -lim, lim)).clamp(-lim, lim);
                    }
                    _ => {}
                }
            }
            AfarsTargetKind::StripS {
                strip,
                cell,
                lane,
                param,
            } => {
                let (s, c, l) = (usize::from(strip), usize::from(cell), usize::from(lane));
                if s >= active_strips || c >= SONA_V5_CELLS_PER_STRIP || l >= 4 {
                    continue;
                }
                let ss = &mut model.strips[s].stages_s[c];
                match param {
                    StripSParam::Log2Drive => {
                        let oct = clamp_f64_clean(d, -3.0, 3.0);
                        if oct != 0.0 {
                            ss.drive[l] =
                                (ss.drive[l] * oct.exp2()).clamp(0.0, f64::from(MAX_SHAPE_S_DRIVE));
                        }
                    }
                    StripSParam::GEven => {
                        let lim = f64::from(MAX_SHAPE_S_G_EVEN);
                        ss.g_even[l] =
                            (ss.g_even[l] + clamp_f64_clean(d, -4.0, 4.0)).clamp(-lim, lim);
                    }
                    StripSParam::WfMix => {
                        ss.wf_mix[l] =
                            (ss.wf_mix[l] + clamp_f64_clean(d, -1.0, 1.0)).clamp(0.0, 1.0);
                    }
                    StripSParam::LinMix => {
                        ss.lin_mix[l] =
                            (ss.lin_mix[l] + clamp_f64_clean(d, -1.0, 1.0)).clamp(0.0, 1.0);
                    }
                }
            }
            AfarsTargetKind::StripD {
                strip,
                cell,
                lane,
                param,
            } => {
                let (s, c, l) = (usize::from(strip), usize::from(cell), usize::from(lane));
                if s >= active_strips || c >= SONA_V5_CELLS_PER_STRIP || l >= 4 {
                    continue;
                }
                let ds = &mut model.strips[s].stages_d[c];
                match param {
                    StripDParam::Log2TauAtk => {
                        let oct = clamp_f64_clean(d, -6.0, 6.0);
                        if oct != 0.0 && ds.tau_atk_inv_hz[l] > 0.0 {
                            ds.tau_atk_inv_hz[l] =
                                (ds.tau_atk_inv_hz[l] * (-oct).exp2()).clamp(0.0, 1.0e6);
                        }
                    }
                    StripDParam::Log2TauRel => {
                        let oct = clamp_f64_clean(d, -6.0, 6.0);
                        if oct != 0.0 && ds.tau_rel_inv_hz[l] > 0.0 {
                            ds.tau_rel_inv_hz[l] =
                                (ds.tau_rel_inv_hz[l] * (-oct).exp2()).clamp(0.0, 1.0e6);
                        }
                    }
                    StripDParam::BDyn => {
                        let lim = f64::from(MAX_DYN_D_B_DYN);
                        ds.b_dyn[l] =
                            (ds.b_dyn[l] + clamp_f64_clean(d, -lim, lim)).clamp(-lim, lim);
                    }
                    StripDParam::BetaSigned => {
                        let lim = f64::from(MAX_DYN_D_BETA);
                        ds.beta_signed[l] =
                            (ds.beta_signed[l] + clamp_f64_clean(d, -lim, lim)).clamp(-lim, lim);
                    }
                    StripDParam::BetaRect => {
                        let lim = f64::from(MAX_DYN_D_BETA);
                        ds.beta_rect[l] =
                            (ds.beta_rect[l] + clamp_f64_clean(d, -lim, lim)).clamp(0.0, lim);
                    }
                    StripDParam::StereoLink => {
                        ds.stereo_link[l] =
                            (ds.stereo_link[l] + clamp_f64_clean(d, -1.0, 1.0)).clamp(0.0, 1.0);
                    }
                    StripDParam::WP => {
                        let lim = f64::from(MAX_DYN_D_W_P);
                        ds.w_p[l] = (ds.w_p[l] + clamp_f64_clean(d, -lim, lim)).clamp(-lim, lim);
                    }
                    StripDParam::VcaThreshold => {
                        ds.vca_theta_lin[l] = (ds.vca_theta_lin[l]
                            + clamp_f64_clean(d, -16.0, 16.0))
                        .clamp(0.0, 16.0);
                    }
                    StripDParam::VcaSlope => {
                        ds.vca_slope[l] =
                            (ds.vca_slope[l] + clamp_f64_clean(d, -16.0, 16.0)).clamp(-16.0, 16.0);
                    }
                    StripDParam::VcaBMakeup => {
                        ds.vca_b_makeup[l] = (ds.vca_b_makeup[l] + clamp_f64_clean(d, -16.0, 16.0))
                            .clamp(-16.0, 16.0);
                    }
                }
            }
            AfarsTargetKind::StripLog2Gain { strip } => {
                let s = usize::from(strip);
                if s < active_strips {
                    let g_oct = clamp_f64_clean(d, -6.0, 4.0);
                    cfg.g_strip[s] = if g_oct == 0.0 {
                        1.0
                    } else {
                        g_oct.exp2().clamp(0.0, 16.0)
                    };
                }
            }
            AfarsTargetKind::StripHighwayIntertier { strip } => {
                let s = usize::from(strip);
                if s < active_strips {
                    strip_hwy_oct[s] += d;
                }
            }
            AfarsTargetKind::StripHighwayVtReturn { strip } => {
                let s = usize::from(strip);
                if s < active_strips {
                    strip_vt_oct[s] += d;
                }
            }
            AfarsTargetKind::GlobalHighwayIntertier => global_hwy_oct += d,
            AfarsTargetKind::GlobalHighwayVtReturn => global_vt_oct += d,
            AfarsTargetKind::ReflBankGain { bank } => {
                let b = usize::from(bank);
                if b < 4 {
                    refl_bank_oct[b] += d;
                }
            }
            AfarsTargetKind::ReflTap { bank, tap, param } => {
                let idx = usize::from(bank) * T_REFL_BANK_TAPS + usize::from(tap);
                if idx < n_refl {
                    match param {
                        ReflTapParam::GainL => refl_gl_d[idx] += d,
                        ReflTapParam::GainR => refl_gr_d[idx] += d,
                        ReflTapParam::DampLog2Fc => refl_damp_oct[idx] += d,
                    }
                }
            }
            AfarsTargetKind::GlobalReflGainMod => {
                cfg.t_refl_gain = (1.0 + clamp_f64_clean(d, -1.0, 1.0)).clamp(0.0, 2.0);
            }
            AfarsTargetKind::OpTQuad { quad, param } => {
                let q = usize::from(quad);
                if q >= active_quads {
                    continue;
                }
                let tq = &mut model.transport_quads[q];
                match param {
                    OpTQuadParam::DelayOct => quad_delay_oct[q] += d,
                    OpTQuadParam::DelaySamp => quad_delay_samp[q] += d,
                    OpTQuadParam::GLoop => {
                        let lim = f64::from(TANK_MAX_G_LIN_F32);
                        tq.g_loop = (tq.g_loop + d).clamp(-lim, lim);
                    }
                    OpTQuadParam::FbPsi => {
                        let pd = clamp_f64_clean(d, -PI, PI);
                        tq.fb_psi = (tq.fb_psi + pd).clamp(-PI, PI);
                    }
                    OpTQuadParam::WetScale => {
                        quad_wet_delta[q] += d;
                        any_quad_wet = true;
                    }
                    OpTQuadParam::FreezeMix => quad_freeze_d[q] += d,
                    OpTQuadParam::RampRateHz => {
                        tq.ramp_rate_hz = (tq.ramp_rate_hz + d).clamp(-64.0, 64.0);
                    }
                    OpTQuadParam::LfoRateHz => {
                        tq.lfo_rate_hz = (tq.lfo_rate_hz + d).clamp(0.0, 16.0);
                    }
                    OpTQuadParam::LfoDepthOct => quad_lfo_depth_oct[q] += d,
                    OpTQuadParam::DampPole => {
                        tq.damp_pole = (tq.damp_pole + d).clamp(0.0, DYNAMIC_DAMP_POLE_MAX);
                    }
                    OpTQuadParam::InputGainOct => {
                        let sc = clamp_f64_clean(d, -4.0, 4.0).exp2();
                        for g in &mut tq.input_gains {
                            *g = (*g * sc).clamp(-4.0, 4.0);
                        }
                    }
                    OpTQuadParam::WindowDepth => {
                        tq.window_depth = (tq.window_depth + d).clamp(0.0, 1.0);
                    }
                    OpTQuadParam::AllpassG => quad_allpass_d[q] += d,
                    OpTQuadParam::RampSpanOct => {
                        let sc = clamp_f64_clean(d, -4.0, 4.0).exp2();
                        for sp in &mut tq.ramp_spans_samples {
                            *sp = (*sp * sc).clamp(0.0, 48_000.0);
                        }
                    }
                    OpTQuadParam::MTap(lane) if usize::from(lane) < 4 => {
                        let k = usize::from(lane);
                        let g = &mut model.temporal_route.opt_to_lr[q * 4 + k];
                        let sc = (1.0 + clamp_f64_clean(d, -1.0, 1.0)).clamp(0.0, 2.0);
                        g[0] *= sc;
                        g[1] *= sc;
                    }
                    OpTQuadParam::MTap(_) => {}
                }
            }
            AfarsTargetKind::GDi { ch } if usize::from(ch) < 2 => {
                let c = usize::from(ch);
                model.g_di_lr[c] = (model.g_di_lr[c] + d).clamp(-16.0, 16.0);
            }
            AfarsTargetKind::Slot31 { ch } if usize::from(ch) < 2 => {
                slot31_oct[usize::from(ch)] = d;
            }
            AfarsTargetKind::D0SenseVcaLogBias => {
                let bias_oct = clamp_f64_clean(d, -5.0, 4.0);
                model.temporal_route.sense_vca_params[4] =
                    (model.temporal_route.sense_vca_params[4] + bias_oct).clamp(-5.0, 4.0);
            }
            AfarsTargetKind::PooledQ { param } => match param {
                PooledQParam::GammaBc => q_gamma_d += d,
                PooledQParam::ZohHoldDepth => q_zoh_d += d,
                PooledQParam::BetaQ => q_beta_d += d,
            },
            AfarsTargetKind::PooledPPhasorRateOct => {
                let sc = clamp_f64_clean(d, -4.0, 4.0).exp2();
                let max_f = 0.49 * cfg.sample_rate_hz.max(44_100.0);
                for f in &mut model.pooled_p.phasor_freq_hz {
                    *f = (*f * sc).clamp(-max_f, max_f);
                }
            }
            AfarsTargetKind::GDi { .. }
            | AfarsTargetKind::Slot31 { .. }
            | AfarsTargetKind::LfoRateDelta { .. }
            | AfarsTargetKind::LfoSkewDelta { .. }
            | AfarsTargetKind::DynGateCh { .. } => {}
        }
    }

    // Apply Strip-Highway ingress scales & dense SO(8) z_head readout modulation.
    for s in 0..active_strips {
        let hwy_sc = clamp_f64_clean(global_hwy_oct + strip_hwy_oct[s], -1.5, 1.5).exp2();
        let vt_sc = clamp_f64_clean(global_vt_oct + strip_vt_oct[s], -1.5, 1.5).exp2();
        let st = &mut model.strips[s];
        if hwy_sc != 1.0 {
            for l in 0..4 {
                st.w_hwy_mid[l] *= hwy_sc;
                st.w_hwy_side[l] *= hwy_sc;
            }
        }
        if vt_sc != 1.0 {
            for l in 0..4 {
                st.w_vt_mid[l] *= vt_sc;
                st.w_vt_side[l] *= vt_sc;
            }
        }
        let any_z = z_head.iter().any(|&v| v.is_finite() && v != 0.0);
        if any_z {
            for ch in 0..2 {
                for f in 0..SONA_V5_FEATURES_PER_STRIP {
                    let mut sum = st.w_ro_lr[ch][f];
                    for m in 0..AFARS_Z_HEAD_DIM {
                        let zm = clamp_f64_clean(z_head[m], -64.0, 64.0);
                        sum += st.w_ro_head[m][ch][f] * zm;
                    }
                    st.w_ro_lr[ch][f] = sum.clamp(-64.0, 64.0);
                }
            }
        }
    }

    // Apply 1x T reflection bank gains & tap damping deltas.
    for idx in 0..n_refl {
        let bank = idx / T_REFL_BANK_TAPS;
        let tap = &mut model.t_reflections[idx];
        if tap.delay_samples_48k < 1.0 {
            continue;
        }
        let bank_sc = clamp_f64_clean(refl_bank_oct[bank], -4.0, 4.0).exp2();
        if bank_sc != 1.0 || refl_gl_d[idx] != 0.0 {
            tap.gain_l = ((tap.gain_l + refl_gl_d[idx]) * bank_sc)
                .clamp(-T_REFL_MAX_GAIN_F64, T_REFL_MAX_GAIN_F64);
        }
        if bank_sc != 1.0 || refl_gr_d[idx] != 0.0 {
            tap.gain_r = ((tap.gain_r + refl_gr_d[idx]) * bank_sc)
                .clamp(-T_REFL_MAX_GAIN_F64, T_REFL_MAX_GAIN_F64);
        }
        if refl_damp_oct[idx] != 0.0 {
            let base_log2 = if tap.damp_log2_fc_hz > 0.0 {
                tap.damp_log2_fc_hz
            } else {
                20_000.0_f64.log2()
            };
            tap.damp_log2_fc_hz =
                (base_log2 + clamp_f64_clean(refl_damp_oct[idx], -4.0, 4.0)).clamp(LOG2_10, 18.55);
        }
    }

    // Apply Pooled Q deltas matching `ctrl_latch/apply.rs:375-390`.
    if q_gamma_d != 0.0 || q_zoh_d != 0.0 || q_beta_d != 0.0 {
        let pq = &mut model.pooled_q;
        pq.gamma_bc = (pq.gamma_bc + q_gamma_d).clamp(0.0, 1.0);
        let base_zoh = pq.zoh_hold_depth_48k();
        let zoh_eff = (base_zoh + q_zoh_d).clamp(0.0, f64::from(OP_N_PRE_V4_MAX_ZOH_HOLD_DEPTH));
        pq.zoh_rate_hz = if zoh_eff <= 0.0 {
            0.0
        } else {
            ((1.0 - zoh_eff) * 48_000.0).clamp(1.0, 48_000.0)
        };
        pq.beta_q = (pq.beta_q + q_beta_d).clamp(0.0, f64::from(OP_N_PRE_MAX_BETA_Q));
    }

    // Apply Slot 31 stereo AM octave gains.
    for ch in 0..2 {
        let oct = clamp_f64_clean(slot31_oct[ch], -4.0, 4.0);
        cfg.slot31_lr[ch] = if oct == 0.0 {
            1.0
        } else {
            oct.exp2().clamp(0.0625, 16.0)
        };
    }

    // Apply TransportQuad coupled delay/freeze/LFO/allpass/wet modulations.
    let delay_floor = if model.is_temporal_crossbar_coupled() {
        5.0
    } else {
        4.0
    };
    for q in 0..active_quads {
        let tq = &mut model.transport_quads[q];
        if quad_delay_oct[q] != 0.0 || quad_delay_samp[q] != 0.0 {
            let sc = clamp_f64_clean(quad_delay_oct[q], -3.0, 3.0).exp2();
            for d in &mut tq.delay_samples {
                if *d > 0.0 {
                    *d = (*d * sc + quad_delay_samp[q]).clamp(delay_floor, 240_000.0);
                }
            }
        }
        let mu_freeze = (tq.freeze_mix + quad_freeze_d[q]).clamp(0.0, 1.0);
        let freeze_taper = 1.0 - mu_freeze;
        if quad_freeze_d[q] != 0.0 {
            tq.freeze_mix = mu_freeze;
        }
        if quad_lfo_depth_oct[q] != 0.0 || quad_freeze_d[q] != 0.0 {
            let sc = clamp_f64_clean(quad_lfo_depth_oct[q], -4.0, 4.0).exp2();
            for ld in &mut tq.lfo_depths {
                *ld = (*ld * sc).clamp(0.0, 512.0) * freeze_taper;
            }
        }
        if quad_allpass_d[q] != 0.0 || quad_freeze_d[q] != 0.0 {
            for ap in &mut tq.allpass_g {
                *ap = (*ap + quad_allpass_d[q])
                    .clamp(-DYNAMIC_ALLPASS_G_MAX, DYNAMIC_ALLPASS_G_MAX)
                    * freeze_taper;
            }
        }
        if any_quad_wet && quad_wet_delta[q] != 0.0 {
            let ws = (1.0 + clamp_f64_clean(quad_wet_delta[q], -1.0, 1.0)).clamp(0.0, 2.0);
            for k in 0..4 {
                model.temporal_route.opt_to_lr[q * 4 + k][0] *= ws;
                model.temporal_route.opt_to_lr[q * 4 + k][1] *= ws;
            }
        }
    }

    AppliedAfarsModelF64 {
        model,
        eval_cfg: cfg,
    }
}

/// Evaluates `model` at a stationary control point `(switch_opts, u_norm)` by running
/// `dnam_vm::eval_afars_wire_point_f32` on `model.control_bus` and executing
/// [`eval_v5_model_forward`] (`0-ULP` resting identity at `(s_0, u_0)`).
pub fn eval_v5_afars_stationary_forward(
    model: &SonaV5ModelF64,
    switch_opts: &[u8; 16],
    u_norm: &[f32; 16],
    in_l: &[f64],
    in_r: &[f64],
    cfg: &SonaV5EvalConfig,
) -> Result<SonaV5ForwardOutput, TrainError> {
    if !model.control_bus.is_active() {
        return eval_v5_model_forward(model, in_l, in_r, cfg);
    }
    let wire = &*model.control_bus;
    let tier_idx = cfg.tier.index();
    let (targets_f32, z_head_f32) = dnam_vm::control::eval_afars_wire_point_f32(
        wire,
        tier_idx,
        switch_opts,
        u_norm,
        &[0.0; 8],
        &[0.0; 4],
    );
    let n_active = usize::from(wire.hdr.tier_target_end[tier_idx]).min(AFARS_MAX_TARGETS);
    let mut kinds = Vec::with_capacity(n_active);
    let mut deltas = Vec::with_capacity(n_active);
    for slot in 0..n_active {
        if let Some(k) = dnam_vm::bin::AfarsTargetId(wire.target_ids[slot].get()).decode() {
            kinds.push(k);
            deltas.push(f64::from(targets_f32[slot]));
        }
    }
    let z_head_f64 = z_head_f32.map(f64::from);
    let applied = apply_afars_targets_to_model_f64(model, cfg, &kinds, &deltas, &z_head_f64);
    eval_v5_model_forward(&applied.model, in_l, in_r, &applied.eval_cfg)
}

/// Evaluates a compiled `SonaV5ModelF64` through `dnam_vm::SonaVm` across a `3 kHz` physical
/// control trajectory (one control vector per `tick_stride` host frames, `16` at `48 kHz`),
/// preserving exact `AFARS` anti-zipper micro-ramps, switch crossfades, and dynamic Quad-LFO/Env
/// feedback (`ref[dsp.ctrl.dispatch.micro-ramp]`).
pub fn eval_v5_afars_3khz_trajectory_forward(
    model: &SonaV5ModelF64,
    control_ticks_phys: &[Vec<f32>],
    tick_stride_frames: usize,
    in_l: &[f64],
    in_r: &[f64],
    tier: Tier,
    sample_rate_hz: f64,
) -> Result<(Vec<f64>, Vec<f64>), TrainError> {
    let n = in_l.len().min(in_r.len());
    let stride = tick_stride_frames.max(1);
    let bytes = crate::solver::model::encode_v5_model_to_dnam_bin(model, tier)?;
    let mut vm = dnam_vm::SonaVm::<dnam_vm::math::DefaultMathBackend>::open_dnam_bin_owned(
        &bytes,
        tier,
        sample_rate_hz as f32,
    )?;

    if let Some(first) = control_ticks_phys.first() {
        let updates: Vec<(usize, f32)> = first.iter().copied().enumerate().collect();
        vm.reset_and_set_controls_immediate(&updates)?;
    }

    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];
    let mut blk_in_l = [0.0_f32; 64];
    let mut blk_in_r = [0.0_f32; 64];
    let mut blk_out_l = [0.0_f32; 64];
    let mut blk_out_r = [0.0_f32; 64];

    let mut off = 0_usize;
    let mut tick_idx = 0_usize;
    while off < n {
        if let Some(ctrl_vec) = control_ticks_phys.get(tick_idx)
            && tick_idx > 0
        {
            for (c_idx, &val) in ctrl_vec.iter().enumerate() {
                let _ = vm.set_control_physical(c_idx, val);
            }
        }
        let step_len = (n - off).min(stride);
        let mut sub = 0_usize;
        while sub < step_len {
            let chunk = (step_len - sub).min(64);
            for i in 0..chunk {
                blk_in_l[i] = in_l[off + sub + i] as f32;
                blk_in_r[i] = in_r[off + sub + i] as f32;
            }
            vm.process_block(
                &blk_in_l[..chunk],
                &blk_in_r[..chunk],
                &mut blk_out_l[..chunk],
                &mut blk_out_r[..chunk],
            )?;
            for i in 0..chunk {
                out_l[off + sub + i] = f64::from(blk_out_l[i]);
                out_r[off + sub + i] = f64::from(blk_out_r[i]);
            }
            sub += chunk;
        }
        off += step_len;
        tick_idx += 1;
    }

    Ok((out_l, out_r))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_kernels::f32_to_fp16;
    use dnam_vm::bin::{
        AfarsSpline1DTermWire, AfarsTargetId, ControlBusAfarsV5Wire, DNBN_FLAG_STEREO_OUT,
    };
    use zerocopy::byteorder::little_endian::U16;

    use super::*;
    use crate::control::clamp::{
        ControlKindSpec, ControlSpec, StageStabilityConstraint, audit_phase1_controls,
    };
    use crate::solver::booster::set_strip_unity_passthrough;
    use crate::solver::eval::eval_v5_model_chunked_bptt;
    use crate::solver::model::encode_v5_model_to_dnam_bin;

    /// verify[dsp.ctrl.dispatch.micro-ramp]
    /// verify[train.pipeline.control-projection-fit]
    #[test]
    fn test_afars_ctrl_latch_vm_parity_and_fd_pullback() {
        let sr = 48_000.0;
        let n = 256;
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.35 * (TAU * 220.0 * (i as f64) / sr).sin())
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| 0.30 * (TAU * 330.0 * (i as f64) / sr).cos())
            .collect();

        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 2;
        model.header_flags = DNBN_FLAG_STEREO_OUT;
        model.g_di_lr = [0.25, 0.25];
        set_strip_unity_passthrough(&mut model.strips[0]);
        model.strips[0].stages_l[0].log2_fc_hz = [7.5, 9.0, 10.5, 12.0];
        model.strips[0].stages_l[0].k = [0.707, 0.707, 0.707, 0.707];
        model.strips[0].stages_l[0].c_lp = [0.5; 4];
        model.strips[0].stages_l[0].c_u = [0.5; 4];
        model.strips[0].stages_s[0].drive = [1.5, 1.5, 1.5, 1.5];
        model.strips[0].stages_s[0].lin_mix = [0.25, 0.25, 0.25, 0.25];
        model.strips[0].w_ro_lr[0][16..20].copy_from_slice(&[0.5, -0.25, 0.3, -0.2]);
        model.strips[0].w_ro_lr[1][16..20].copy_from_slice(&[0.45, -0.2, 0.25, -0.15]);
        model.strips[0].w_ro_head[0][0][16] = 0.25;
        model.strips[0].w_ro_head[0][1][16] = 0.25;

        let p1 = audit_phase1_controls(
            &[ControlSpec {
                kind: ControlKindSpec::Range {
                    declared_min: 0.0,
                    declared_max: 1.0,
                    default_val: 0.5,
                    obs_min: 0.0,
                    obs_max: 1.0,
                    unique_values: 5,
                    lobatto_anchors: [0.0, 0.5, 1.0],
                },
            }],
            &StageStabilityConstraint::default(),
        )
        .unwrap();
        model.controls = p1.wire_descriptors;

        let kinds = [
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: StripLParam::Log2Fc,
            },
            AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::Log2Drive,
            },
            AfarsTargetKind::StripLog2Gain { strip: 0 },
            AfarsTargetKind::GDi { ch: 0 },
        ];
        let mut wire = ControlBusAfarsV5Wire::active_empty();
        wire.hdr.num_targets = kinds.len() as u8;
        for (i, &k) in kinds.iter().enumerate() {
            wire.target_ids[i] = U16::new(AfarsTargetId::encode(k).unwrap().0);
        }
        wire.hdr.num_curves_1d = 1;
        wire.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
            0,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.0, 1.0],
            None,
            0,
            kinds.len() as u8,
        )
        .unwrap();
        wire.hdr.num_terms_1d = kinds.len() as u8;
        let y_hi = [1.0_f32, 1.0_f32, -0.5_f32, 0.25_f32];
        for i in 0..kinds.len() {
            wire.terms_1d[i] = AfarsSpline1DTermWire {
                target_slot: i as u8,
                curve_idx: 0,
                flags: 0,
                reserved: 0,
                y_knots_fp16: [
                    U16::new(f32_to_fp16(-0.5 * y_hi[i])),
                    U16::new(0),
                    U16::new(f32_to_fp16(y_hi[i])),
                    U16::new(0),
                    U16::new(0),
                ],
                s_knots_fp16: [U16::new(0); 5],
            };
        }
        wire.curve1d_z_head_fp16[0][2][0] = U16::new(f32_to_fp16(0.5));
        wire.recompute_tier_target_ends().unwrap();
        *model.control_bus = wire;
        model.snap_to_v5_wire_precision();

        // 1. Verify stationary AFARS forward parity against SonaVm at u = +1.0 (phys = 1.0).
        let cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 2,
            ..SonaV5EvalConfig::default()
        };
        let mut u_hi = [0.0_f32; 16];
        u_hi[0] = 1.0;
        let host_fwd =
            eval_v5_afars_stationary_forward(&model, &[0; 16], &u_hi, &in_l, &in_r, &cfg).unwrap();

        let bin = encode_v5_model_to_dnam_bin(&model, Tier::Lite).unwrap();
        let mut vm = dnam_vm::SonaVm::<dnam_vm::math::DefaultMathBackend>::open_dnam_bin_owned(
            &bin,
            Tier::Lite,
            sr as f32,
        )
        .unwrap();
        vm.reset_and_set_controls_immediate(&[(0, 1.0)]).unwrap();
        let in_l_f32: Vec<f32> = in_l.iter().map(|&v| v as f32).collect();
        let in_r_f32: Vec<f32> = in_r.iter().map(|&v| v as f32).collect();
        let mut vm_l = vec![0.0_f32; n];
        let mut vm_r = vec![0.0_f32; n];
        vm.process_block(&in_l_f32, &in_r_f32, &mut vm_l, &mut vm_r)
            .unwrap();

        let mut max_diff = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        for i in 0..n {
            let dl = (host_fwd.out_l[i] - f64::from(vm_l[i])).abs();
            let dr = (host_fwd.out_r[i] - f64::from(vm_r[i])).abs();
            max_diff = max_diff.max(dl).max(dr);
            sum_sq += dl * dl + dr * dr;
        }
        let rms_diff = (sum_sq / ((2 * n) as f64)).sqrt();
        assert!(
            max_diff < 5.0e-4 && rms_diff < 2.0e-4,
            "host AFARS latch vs SonaVm parity drifted: max_diff={max_diff:.3e} rms_diff={rms_diff:.3e}"
        );

        // 2. Verify central FD parity of `pullback_afars_targets_f64` (< 1e-6).
        let deltas = [0.5_f64, 0.35, -0.4, 0.2];
        let mut z_head = [0.0_f64; AFARS_Z_HEAD_DIM];
        z_head[0] = 0.4;
        let adj_l: Vec<f64> = (0..n).map(|i| 0.3 * ((i as f64) * 0.13).sin()).collect();
        let adj_r: Vec<f64> = (0..n).map(|i| -0.25 * ((i as f64) * 0.17).cos()).collect();
        let applied = apply_afars_targets_to_model_f64(&model, &cfg, &kinds, &deltas, &z_head);
        let bptt = eval_v5_model_chunked_bptt(
            &applied.model,
            &in_l,
            &in_r,
            &adj_l,
            &adj_r,
            &applied.eval_cfg,
        )
        .unwrap();
        let (ana_d, ana_z) =
            pullback_afars_targets_f64(&model, &applied, &bptt.grads, &kinds, &deltas);

        let eval_obj = |d_vec: &[f64], z_vec: &[f64; AFARS_Z_HEAD_DIM]| -> f64 {
            let app = apply_afars_targets_to_model_f64(&model, &cfg, &kinds, d_vec, z_vec);
            let fwd = eval_v5_model_forward(&app.model, &in_l, &in_r, &app.eval_cfg).unwrap();
            (0..n)
                .map(|i| fwd.out_l[i] * adj_l[i] + fwd.out_r[i] * adj_r[i])
                .sum()
        };
        let eps = 5.0e-6;
        for i in 0..kinds.len() {
            let mut dp = deltas;
            let mut dm = deltas;
            dp[i] += eps;
            dm[i] -= eps;
            let fd = (eval_obj(&dp, &z_head) - eval_obj(&dm, &z_head)) / (2.0 * eps);
            let rel = (ana_d[i] - fd).abs() / ana_d[i].abs().max(fd.abs()).max(1.0e-3);
            assert!(
                rel < 1.0e-6,
                "AFARS target[{i}] pullback FD mismatch: ana={:.8e} fd={:.8e} rel={rel:.3e}",
                ana_d[i],
                fd
            );
        }
        let mut zp = z_head;
        let mut zm = z_head;
        zp[0] += eps;
        zm[0] -= eps;
        let fd_z = (eval_obj(&deltas, &zp) - eval_obj(&deltas, &zm)) / (2.0 * eps);
        let rel_z = (ana_z[0] - fd_z).abs() / ana_z[0].abs().max(fd_z.abs()).max(1.0e-3);
        assert!(
            rel_z < 1.0e-6,
            "AFARS z_head[0] pullback FD mismatch: ana={:.8e} fd={:.8e} rel={rel_z:.3e}",
            ana_z[0],
            fd_z
        );

        // 3. Verify 3 kHz trajectory sweep renders smoothly with finite micro-ramped transitions.
        let ticks = vec![vec![0.0_f32], vec![0.5_f32], vec![1.0_f32], vec![0.25_f32]];
        let (tl, tr) =
            eval_v5_afars_3khz_trajectory_forward(&model, &ticks, 64, &in_l, &in_r, Tier::Lite, sr)
                .unwrap();
        assert_eq!(tl.len(), n);
        assert_eq!(tr.len(), n);
        assert!(tl.iter().chain(&tr).all(|v| v.is_finite()));
    }
}
