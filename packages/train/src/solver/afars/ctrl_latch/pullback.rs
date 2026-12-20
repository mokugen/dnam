//! Exact analytical reverse-mode chain-rule pullback from [`SonaV5EvalGrads`] into active
//! `AFARS` target deltas and dense `SO(8)` `z_head[0..8]` coordinates (`ADR-0030`).

use core::f64::consts::LN_2;

use dnam_kernels::{SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP, SONA_V5_STAGES_L};
use dnam_vm::bin::{
    AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetKind, OpTQuadParam, PooledQParam, ReflTapParam,
    StripDParam, StripLParam, StripSParam, T_REFL_BANK_TAPS,
};

use crate::solver::eval::SonaV5EvalGrads;
use crate::solver::model::SonaV5ModelF64;

use super::{AppliedAfarsModelF64, clamp_f64_clean};

/// Pulls exact `SonaV5EvalGrads` evaluated at an applied `AFARS` point back into
/// `(grad_deltas, grad_z_head)` via exact chain-rule differentiation matching
/// [`super::apply_afars_targets_to_model_f64`].
#[must_use]
pub fn pullback_afars_targets_f64(
    base: &SonaV5ModelF64,
    applied: &AppliedAfarsModelF64,
    grads: &SonaV5EvalGrads,
    target_kinds: &[AfarsTargetKind],
    deltas: &[f64],
) -> (Vec<f64>, [f64; AFARS_Z_HEAD_DIM]) {
    let active_strips = SonaV5ModelF64::tier_strip_count(applied.eval_cfg.tier);
    let active_quads = SonaV5ModelF64::tier_transport_quad_count(applied.eval_cfg.tier);
    let n_refl = SonaV5ModelF64::tier_t_refl_count(applied.eval_cfg.tier);
    let n = target_kinds.len().min(deltas.len()).min(AFARS_MAX_TARGETS);
    let mut g_deltas = vec![0.0_f64; n];

    for i in 0..n {
        let d = if deltas[i].is_finite() {
            deltas[i]
        } else {
            0.0
        };
        g_deltas[i] = match target_kinds[i] {
            AfarsTargetKind::StripL {
                strip,
                stage,
                lane,
                param,
            } => {
                let (s, st, l) = (usize::from(strip), usize::from(stage), usize::from(lane));
                if s >= active_strips || st >= SONA_V5_STAGES_L || l >= 4 {
                    0.0
                } else {
                    let lg = &grads.strips[s].stages_l[st];
                    match param {
                        StripLParam::Log2Fc => lg.log2_fc_hz[l],
                        StripLParam::K => lg.k[l],
                        StripLParam::CLp if st < 5 => lg.c_lp[l],
                        StripLParam::CBp if st < 5 => lg.c_bp[l],
                        StripLParam::CU if st < 5 => lg.c_u[l],
                        StripLParam::EnvWG if st >= 1 => lg.env_w_g[l],
                        StripLParam::EnvWK if st >= 1 => lg.env_w_k[l],
                        StripLParam::PWG => lg.p_w_g[l],
                        _ => 0.0,
                    }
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
                    0.0
                } else {
                    let sg = &grads.strips[s].stages_s[c];
                    match param {
                        StripSParam::Log2Drive => {
                            let eff = applied.model.strips[s].stages_s[c].drive[l];
                            sg.drive[l] * eff * LN_2
                        }
                        StripSParam::GEven => sg.g_even[l],
                        StripSParam::WfMix => sg.wf_mix[l],
                        StripSParam::LinMix => sg.lin_mix[l],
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
                    0.0
                } else {
                    let dg = &grads.strips[s].stages_d[c];
                    let ds_app = &applied.model.strips[s].stages_d[c];
                    match param {
                        StripDParam::Log2TauAtk => {
                            -dg.tau_atk_inv_hz[l] * ds_app.tau_atk_inv_hz[l] * LN_2
                        }
                        StripDParam::Log2TauRel => {
                            -dg.tau_rel_inv_hz[l] * ds_app.tau_rel_inv_hz[l] * LN_2
                        }
                        StripDParam::BDyn => dg.b_dyn[l],
                        StripDParam::BetaSigned => dg.beta_signed[l],
                        StripDParam::BetaRect => dg.beta_rect[l],
                        StripDParam::StereoLink => dg.stereo_link[l],
                        StripDParam::WP => dg.w_p[l],
                        StripDParam::VcaThreshold => dg.vca_theta_lin[l],
                        StripDParam::VcaSlope => dg.vca_slope[l],
                        StripDParam::VcaBMakeup => dg.vca_b_makeup[l],
                    }
                }
            }
            AfarsTargetKind::StripLog2Gain { strip } => {
                let s = usize::from(strip);
                if s < active_strips {
                    grads.strips[s].g_strip * applied.eval_cfg.g_strip[s] * LN_2
                } else {
                    0.0
                }
            }
            AfarsTargetKind::StripHighwayIntertier { strip } => {
                let s = usize::from(strip);
                if s < active_strips {
                    let st = &applied.model.strips[s];
                    let sg = &grads.strips[s];
                    let mut sum = 0.0;
                    for l in 0..4 {
                        sum +=
                            sg.w_hwy_mid[l] * st.w_hwy_mid[l] + sg.w_hwy_side[l] * st.w_hwy_side[l];
                    }
                    sum * LN_2
                } else {
                    0.0
                }
            }
            AfarsTargetKind::StripHighwayVtReturn { strip } => {
                let s = usize::from(strip);
                if s < active_strips {
                    let st = &applied.model.strips[s];
                    let sg = &grads.strips[s];
                    let mut sum = 0.0;
                    for l in 0..4 {
                        sum += sg.w_vt_mid[l] * st.w_vt_mid[l] + sg.w_vt_side[l] * st.w_vt_side[l];
                    }
                    sum * LN_2
                } else {
                    0.0
                }
            }
            AfarsTargetKind::GlobalHighwayIntertier => {
                let mut sum = 0.0;
                for s in 0..active_strips {
                    let st = &applied.model.strips[s];
                    let sg = &grads.strips[s];
                    for l in 0..4 {
                        sum +=
                            sg.w_hwy_mid[l] * st.w_hwy_mid[l] + sg.w_hwy_side[l] * st.w_hwy_side[l];
                    }
                }
                sum * LN_2
            }
            AfarsTargetKind::GlobalHighwayVtReturn => {
                let mut sum = 0.0;
                for s in 0..active_strips {
                    let st = &applied.model.strips[s];
                    let sg = &grads.strips[s];
                    for l in 0..4 {
                        sum += sg.w_vt_mid[l] * st.w_vt_mid[l] + sg.w_vt_side[l] * st.w_vt_side[l];
                    }
                }
                sum * LN_2
            }
            AfarsTargetKind::ReflBankGain { bank } => {
                let start = usize::from(bank) * T_REFL_BANK_TAPS;
                let end = (start + T_REFL_BANK_TAPS).min(n_refl);
                let mut sum = 0.0;
                for idx in start..end {
                    let tap = &applied.model.t_reflections[idx];
                    let tg = &grads.t_reflections[idx];
                    sum += tg.gain_l * tap.gain_l + tg.gain_r * tap.gain_r;
                }
                sum * LN_2
            }
            AfarsTargetKind::ReflTap { bank, tap, param } => {
                let idx = usize::from(bank) * T_REFL_BANK_TAPS + usize::from(tap);
                if idx < n_refl {
                    let tg = &grads.t_reflections[idx];
                    match param {
                        ReflTapParam::GainL => tg.gain_l,
                        ReflTapParam::GainR => tg.gain_r,
                        ReflTapParam::DampLog2Fc => tg.damp_log2_fc_hz,
                    }
                } else {
                    0.0
                }
            }
            AfarsTargetKind::GlobalReflGainMod => grads.d_t_refl_gain,
            AfarsTargetKind::OpTQuad { quad, param } => {
                let q = usize::from(quad);
                if q >= active_quads {
                    0.0
                } else {
                    let tq_b = &base.transport_quads[q];
                    let tq_a = &applied.model.transport_quads[q];
                    let qg = &grads.transport_quads[q];
                    match param {
                        OpTQuadParam::DelayOct => {
                            let sc = clamp_f64_clean(d, -3.0, 3.0).exp2();
                            let mut sum = 0.0;
                            for l in 0..4 {
                                sum += qg.d_delay_samples[l] * (tq_b.delay_samples[l] * sc) * LN_2;
                            }
                            sum
                        }
                        OpTQuadParam::DelaySamp => qg.d_delay_samples.iter().sum(),
                        OpTQuadParam::GLoop => qg.d_g_loop,
                        OpTQuadParam::FbPsi => qg.d_fb_psi,
                        OpTQuadParam::WetScale => {
                            let mut sum = 0.0;
                            for k in 0..4 {
                                let bw = base.temporal_route.opt_to_lr[q * 4 + k];
                                let gw = grads.d_opt_to_lr[q * 4 + k];
                                sum += gw[0] * bw[0] + gw[1] * bw[1];
                            }
                            sum
                        }
                        OpTQuadParam::FreezeMix => qg.d_freeze_mix,
                        OpTQuadParam::RampRateHz => qg.d_ramp_rate_hz,
                        OpTQuadParam::LfoRateHz => qg.d_lfo_rate_hz,
                        OpTQuadParam::LfoDepthOct => {
                            let mut sum = 0.0;
                            for l in 0..4 {
                                sum += qg.d_lfo_depths[l] * tq_a.lfo_depths[l] * LN_2;
                            }
                            sum
                        }
                        OpTQuadParam::DampPole => qg.d_damp_pole,
                        OpTQuadParam::InputGainOct => {
                            let mut sum = 0.0;
                            for l in 0..4 {
                                sum += qg.d_input_gains[l] * tq_a.input_gains[l] * LN_2;
                            }
                            sum
                        }
                        OpTQuadParam::WindowDepth => qg.d_window_depth,
                        OpTQuadParam::AllpassG => qg.d_allpass_g.iter().sum(),
                        OpTQuadParam::RampSpanOct => {
                            let mut sum = 0.0;
                            for l in 0..4 {
                                sum +=
                                    qg.d_ramp_spans_samples[l] * tq_a.ramp_spans_samples[l] * LN_2;
                            }
                            sum
                        }
                        OpTQuadParam::MTap(lane) if usize::from(lane) < 4 => {
                            let idx = q * 4 + usize::from(lane);
                            let bw = base.temporal_route.opt_to_lr[idx];
                            let gw = grads.d_opt_to_lr[idx];
                            gw[0] * bw[0] + gw[1] * bw[1]
                        }
                        OpTQuadParam::MTap(_) => 0.0,
                    }
                }
            }
            AfarsTargetKind::GDi { ch } if usize::from(ch) < 2 => grads.g_di_lr[usize::from(ch)],
            AfarsTargetKind::Slot31 { ch } if usize::from(ch) < 2 => {
                let c = usize::from(ch);
                grads.d_slot31_lr[c] * applied.eval_cfg.slot31_lr[c] * LN_2
            }
            AfarsTargetKind::D0SenseVcaLogBias => grads.d0_front.d_sense_vca_params[4],
            AfarsTargetKind::PooledQ { param } => match param {
                PooledQParam::GammaBc => grads.d_pooled_q.d_gamma_bc,
                PooledQParam::ZohHoldDepth => -48_000.0 * grads.d_q_zoh_rate_hz,
                PooledQParam::BetaQ => grads.d_pooled_q.d_beta_q,
            },
            AfarsTargetKind::PooledPPhasorRateOct => {
                let mut sum = 0.0;
                for l in 0..4 {
                    sum += grads.pooled_p.d_phasor_freq_hz[l]
                        * applied.model.pooled_p.phasor_freq_hz[l]
                        * LN_2;
                }
                sum
            }
            _ => 0.0,
        };
    }

    let mut g_z_head = [0.0_f64; AFARS_Z_HEAD_DIM];
    for s in 0..active_strips {
        let st = &base.strips[s];
        let sg = &grads.strips[s];
        for (m, dst) in g_z_head.iter_mut().enumerate() {
            let mut dot = 0.0;
            for ch in 0..2 {
                for f in 0..SONA_V5_FEATURES_PER_STRIP {
                    dot += sg.w_ro_lr[ch][f] * st.w_ro_head[m][ch][f];
                }
            }
            *dst += dot;
        }
    }

    (g_deltas, g_z_head)
}

#[cfg(test)]
mod tests {
    use dnam_vm::Tier;

    use crate::solver::afars::ctrl_latch::apply_afars_targets_to_model_f64;
    use crate::solver::eval::SonaV5EvalConfig;

    use super::*;

    #[test]
    fn test_apply_and_pullback_cover_all_afars_target_kinds_and_out_of_bounds() {
        let mut base = SonaV5ModelF64::new(48_000.0);
        base.strips[0].w_ro_head[0][0][0] = 0.5;
        base.strips[0].w_hwy_mid = [0.25; 4];
        base.strips[0].w_hwy_side = [0.125; 4];
        base.strips[0].w_vt_mid = [0.2; 4];
        base.strips[0].w_vt_side = [0.1; 4];
        base.strips[0].stages_s[0].drive = [1.5; 4];
        base.strips[0].stages_d[0].tau_atk_inv_hz = [25.0; 4];
        base.strips[0].stages_d[0].tau_rel_inv_hz = [8.0; 4];
        base.t_reflections[0].gain_l = 0.3;
        base.t_reflections[0].gain_r = -0.2;
        base.t_reflections[0].damp_log2_fc_hz = 11.0;
        base.transport_quads[0].delay_samples = [100.0; 4];
        base.transport_quads[0].lfo_depths = [2.0; 4];
        base.transport_quads[0].input_gains = [0.5; 4];
        base.transport_quads[0].ramp_spans_samples = [64.0; 4];
        base.temporal_route.opt_to_lr[0] = [0.4, 0.3];
        base.pooled_p.phasor_freq_hz = [2.0, 3.0, 0.0, 0.0];

        let kinds = [
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 1,
                lane: 0,
                param: StripLParam::Log2Fc,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 1,
                lane: 0,
                param: StripLParam::K,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 1,
                lane: 0,
                param: StripLParam::CLp,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 1,
                lane: 0,
                param: StripLParam::CBp,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 1,
                lane: 0,
                param: StripLParam::CU,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 1,
                lane: 0,
                param: StripLParam::EnvWG,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 1,
                lane: 0,
                param: StripLParam::EnvWK,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: StripLParam::PWG,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 5,
                lane: 0,
                param: StripLParam::CLp,
            },
            AfarsTargetKind::StripL {
                strip: 7,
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
            AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::GEven,
            },
            AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::WfMix,
            },
            AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::LinMix,
            },
            AfarsTargetKind::StripS {
                strip: 7,
                cell: 0,
                lane: 0,
                param: StripSParam::LinMix,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::Log2TauAtk,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::Log2TauRel,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::BDyn,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::BetaSigned,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::BetaRect,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::StereoLink,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::WP,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::VcaThreshold,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::VcaSlope,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::VcaBMakeup,
            },
            AfarsTargetKind::StripD {
                strip: 7,
                cell: 0,
                lane: 0,
                param: StripDParam::BDyn,
            },
            AfarsTargetKind::StripLog2Gain { strip: 0 },
            AfarsTargetKind::StripLog2Gain { strip: 7 },
            AfarsTargetKind::StripHighwayIntertier { strip: 0 },
            AfarsTargetKind::StripHighwayIntertier { strip: 7 },
            AfarsTargetKind::StripHighwayVtReturn { strip: 0 },
            AfarsTargetKind::StripHighwayVtReturn { strip: 7 },
            AfarsTargetKind::GlobalHighwayIntertier,
            AfarsTargetKind::GlobalHighwayVtReturn,
            AfarsTargetKind::ReflBankGain { bank: 0 },
            AfarsTargetKind::ReflTap {
                bank: 0,
                tap: 0,
                param: ReflTapParam::GainL,
            },
            AfarsTargetKind::ReflTap {
                bank: 0,
                tap: 0,
                param: ReflTapParam::GainR,
            },
            AfarsTargetKind::ReflTap {
                bank: 0,
                tap: 0,
                param: ReflTapParam::DampLog2Fc,
            },
            AfarsTargetKind::ReflTap {
                bank: 7,
                tap: 7,
                param: ReflTapParam::GainL,
            },
            AfarsTargetKind::GlobalReflGainMod,
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DelayOct,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DelaySamp,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::GLoop,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::FbPsi,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::WetScale,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::FreezeMix,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::RampRateHz,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::LfoRateHz,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::LfoDepthOct,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DampPole,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::InputGainOct,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::WindowDepth,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::AllpassG,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::RampSpanOct,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::MTap(0),
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::MTap(9),
            },
            AfarsTargetKind::OpTQuad {
                quad: 3,
                param: OpTQuadParam::GLoop,
            },
            AfarsTargetKind::GDi { ch: 0 },
            AfarsTargetKind::Slot31 { ch: 0 },
            AfarsTargetKind::D0SenseVcaLogBias,
            AfarsTargetKind::PooledQ {
                param: PooledQParam::GammaBc,
            },
            AfarsTargetKind::PooledQ {
                param: PooledQParam::ZohHoldDepth,
            },
            AfarsTargetKind::PooledQ {
                param: PooledQParam::BetaQ,
            },
            AfarsTargetKind::PooledPPhasorRateOct,
            AfarsTargetKind::LfoRateDelta { lfo: 0 },
        ];
        let mut deltas = vec![0.15_f64; kinds.len()];
        deltas[0] = f64::NAN;
        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: 48_000.0,
            oversample_factor: 2,
            ..SonaV5EvalConfig::default()
        };
        let applied = apply_afars_targets_to_model_f64(
            &base,
            &eval_cfg,
            &kinds,
            &deltas,
            &[0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        let mut grads = SonaV5EvalGrads::default();
        grads.strips[0].stages_l[1].k[0] = 2.0;
        grads.strips[0].stages_s[0].drive[0] = 1.0;
        grads.strips[0].stages_d[0].tau_atk_inv_hz[0] = 1.0;
        grads.strips[0].w_ro_lr[0][0] = 3.0;
        grads.strips[0].g_strip = 1.0;
        grads.d_slot31_lr[0] = 1.0;
        grads.d_t_refl_gain = 1.25;
        grads.d_q_zoh_rate_hz = -1.0;
        grads.pooled_p.d_phasor_freq_hz[0] = 1.0;

        let (gd, gz) = pullback_afars_targets_f64(&base, &applied, &grads, &kinds, &deltas);
        assert_eq!(gd.len(), kinds.len());
        assert!((gd[1] - 2.0).abs() < 1.0e-12);
        assert!((gd[10] - applied.model.strips[0].stages_s[0].drive[0] * LN_2).abs() < 1.0e-12);
        assert!(
            (gd[15] + applied.model.strips[0].stages_d[0].tau_atk_inv_hz[0] * LN_2).abs() < 1.0e-12
        );
        assert!((gd[39] - 1.25).abs() < 1.0e-12);
        assert!((gd[61] - 48_000.0).abs() < 1.0e-9);
        assert!((gz[0] - 1.5).abs() < 1.0e-12);
        assert_eq!(gd[9], 0.0);
        assert_eq!(gd[14], 0.0);
        assert_eq!(gd[25], 0.0);
        assert_eq!(gd[56], 0.0);
    }
}
