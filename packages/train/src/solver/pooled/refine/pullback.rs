//! Exact reverse-mode chain-rule gradient pullback across active `{T_mod, P, Q}` smooth interior
//! coordinates (`ADR-0030`, `ref[train.pipeline.backbone-trajectory-opt]`).

use core::f64::consts::PI;

use crate::control::stability::MIN_DELAY_CROSSBAR_V4_SAMP;
use crate::solver::eval::SonaV5EvalGrads;
use crate::solver::model::SonaV5ModelF64;

use super::coords::{
    OP_P_FC_TRK_LOG2_MAX, OP_P_FC_TRK_LOG2_MIN, OP_P_OCT_GAIN_MAX, OP_P_OCT_GAIN_MIN,
    PHASOR_ASINH_SCALE_HZ, PooledTpqMask, RAMP_ASINH_SCALE_HZ, pull_asinh_sym, pull_log, pull_tanh,
};

/// Pulls physical BPTT gradients `grads` back into exact smooth `{T_mod, P, Q}` coordinate
/// gradients matching [`super::coords::pack_pooled_tpq_params`].
#[must_use]
pub fn pack_pooled_tpq_grads(
    model: &SonaV5ModelF64,
    grads: &SonaV5EvalGrads,
    mask: PooledTpqMask,
) -> Vec<f64> {
    let mut g = Vec::with_capacity(64);
    let max_f = 0.48 * model.sample_rate_hz.max(44_100.0);

    if mask.opt_p {
        let pp = &model.pooled_p;
        let pg = &grads.pooled_p;
        if mask.has_op_p_gain {
            g.push(pull_tanh(
                pp.crossbar_op_gains[0],
                pg.d_op_p_gain,
                1.0e-4,
                3.999,
            ));
        }
        g.push(pull_tanh(
            pp.op_p_fc_trk_log2_hz,
            pg.d_op_p_fc_trk_log2_hz,
            OP_P_FC_TRK_LOG2_MIN,
            OP_P_FC_TRK_LOG2_MAX,
        ));
        g.push(pull_tanh(
            pp.op_p_alpha_oct,
            pg.d_op_p_alpha_oct,
            OP_P_OCT_GAIN_MIN,
            OP_P_OCT_GAIN_MAX,
        ));
        g.push(pull_tanh(
            pp.op_p_beta_oc2,
            pg.d_op_p_beta_oc2,
            OP_P_OCT_GAIN_MIN,
            OP_P_OCT_GAIN_MAX,
        ));
        for j in 0..4 {
            if (mask.active_phasors_mask & (1 << j)) != 0 {
                g.push(pull_asinh_sym(
                    pp.phasor_freq_hz[j],
                    pg.d_phasor_freq_hz[j],
                    PHASOR_ASINH_SCALE_HZ,
                    max_f,
                ));
                if mask.is_stereo {
                    g.push(pull_tanh(
                        pp.phasor_stereo_phase[j],
                        pg.d_phasor_stereo_phase[j],
                        -PI + 1.0e-3,
                        PI - 1.0e-3,
                    ));
                }
                for r in 0..3 {
                    g.push(pull_tanh(
                        pp.carrier_basis_w[r][j],
                        pg.d_carrier_basis_w[r][j],
                        -8.0,
                        8.0,
                    ));
                }
            }
        }
    }

    let min_d = MIN_DELAY_CROSSBAR_V4_SAMP + 0.5;
    let max_d = mask.max_delay_samples_48k.max(min_d + 8.0);
    for q in 0..4 {
        if (mask.active_quads_mask & (1 << q)) == 0 {
            continue;
        }
        let tq = &model.transport_quads[q];
        let tg = &grads.transport_quads[q];
        for k in 0..4 {
            g.push(pull_log(
                tq.delay_samples[k],
                tg.d_delay_samples[k],
                min_d,
                max_d,
            ));
        }
        if (mask.quad_lfo_mask & (1 << q)) != 0 {
            g.push(pull_log(tq.lfo_rate_hz, tg.d_lfo_rate_hz, 1.0e-2, 15.95));
            for k in 0..4 {
                g.push(pull_log(
                    tq.lfo_depths[k],
                    tg.d_lfo_depths[k],
                    1.0e-2,
                    250.0,
                ));
            }
        }
        g.push(pull_tanh(tq.g_loop, tg.d_g_loop, -0.985, 0.985));
        if (mask.quad_damp_mask & (1 << q)) != 0 {
            g.push(pull_tanh(tq.damp_pole, tg.d_damp_pole, 1.0e-3, 0.995));
        }
        for k in 0..4 {
            g.push(pull_tanh(
                tq.input_gains[k],
                tg.d_input_gains[k],
                -3.95,
                3.95,
            ));
            let gw_l = if mask.is_stereo {
                tg.d_wet_tap_l[k]
            } else {
                tg.d_wet_tap_l[k] + tg.d_wet_tap_r[k]
            };
            g.push(pull_tanh(tq.wet_tap_l[k], gw_l, -3.95, 3.95));
            if mask.is_stereo {
                g.push(pull_tanh(tq.wet_tap_r[k], tg.d_wet_tap_r[k], -3.95, 3.95));
            }
        }
        g.push(pull_tanh(tq.fb_psi, tg.d_fb_psi, -PI + 1.0e-3, PI - 1.0e-3));
        g.push(pull_tanh(
            tq.scat_psi,
            tg.d_scat_psi,
            -PI + 1.0e-3,
            PI - 1.0e-3,
        ));
        if (mask.quad_ramp_mask & (1 << q)) != 0 {
            g.push(pull_asinh_sym(
                tq.ramp_rate_hz,
                tg.d_ramp_rate_hz,
                RAMP_ASINH_SCALE_HZ,
                63.0,
            ));
            for k in 0..4 {
                g.push(pull_tanh(
                    tq.ramp_spans_samples[k],
                    tg.d_ramp_spans_samples[k],
                    1.0e-2,
                    (max_d - min_d).max(1.0),
                ));
            }
        }
    }

    if mask.opt_g_di_with_t {
        let gdi0 = if mask.is_stereo {
            grads.g_di_lr[0]
        } else {
            grads.g_di_lr[0] + grads.g_di_lr[1]
        };
        g.push(pull_tanh(model.g_di_lr[0], gdi0, -3.95, 3.95));
        if mask.is_stereo {
            g.push(pull_tanh(model.g_di_lr[1], grads.g_di_lr[1], -3.95, 3.95));
        }
    }
    if mask.has_op_t_gain {
        g.push(pull_tanh(
            model.pooled_p.crossbar_op_gains[1],
            grads.d_op_t_gain,
            1.0e-4,
            3.999,
        ));
    }
    if mask.has_node0_ret {
        let g0 = if mask.is_stereo {
            grads.d_node0_ret_lr[0]
        } else {
            grads.d_node0_ret_lr[0] + grads.d_node0_ret_lr[1]
        };
        g.push(pull_tanh(
            model.temporal_route.node0_ret_lr[0],
            g0,
            -3.95,
            3.95,
        ));
        if mask.is_stereo {
            g.push(pull_tanh(
                model.temporal_route.node0_ret_lr[1],
                grads.d_node0_ret_lr[1],
                -3.95,
                3.95,
            ));
        }
        for idx in 0..16 {
            if (mask.active_opt_to_lr_mask & (1 << idx)) != 0 {
                let gl = if mask.is_stereo {
                    grads.d_opt_to_lr[idx][0]
                } else {
                    grads.d_opt_to_lr[idx][0] + grads.d_opt_to_lr[idx][1]
                };
                g.push(pull_tanh(
                    model.temporal_route.opt_to_lr[idx][0],
                    gl,
                    -3.95,
                    3.95,
                ));
                if mask.is_stereo {
                    g.push(pull_tanh(
                        model.temporal_route.opt_to_lr[idx][1],
                        grads.d_opt_to_lr[idx][1],
                        -3.95,
                        3.95,
                    ));
                }
            }
        }
    }
    if mask.has_node1_fb {
        let tr = &model.temporal_route;
        g.push(pull_log(
            tr.node1_tau_fb_48k,
            grads.d_node1_tau_fb_48k,
            64.5,
            max_d.max(128.0),
        ));
        g.push(pull_tanh(
            tr.node1_fb_gain,
            grads.d_node1_fb_gain,
            -0.985,
            0.985,
        ));
        let gs = if mask.is_stereo {
            grads.d_node1_send_lr[0]
        } else {
            grads.d_node1_send_lr[0] + grads.d_node1_send_lr[1]
        };
        g.push(pull_tanh(tr.node1_send_lr[0], gs, -3.95, 3.95));
        if mask.is_stereo {
            g.push(pull_tanh(
                tr.node1_send_lr[1],
                grads.d_node1_send_lr[1],
                -3.95,
                3.95,
            ));
        }
        let gr = if mask.is_stereo {
            grads.d_node1_ret_lr[0]
        } else {
            grads.d_node1_ret_lr[0] + grads.d_node1_ret_lr[1]
        };
        g.push(pull_tanh(tr.node1_ret_lr[0], gr, -3.95, 3.95));
        if mask.is_stereo {
            g.push(pull_tanh(
                tr.node1_ret_lr[1],
                grads.d_node1_ret_lr[1],
                -3.95,
                3.95,
            ));
        }
    }

    let pq = &model.pooled_q;
    if mask.q_has_node0_mix {
        g.push(pull_tanh(pq.node0_mix, grads.d_q_node0_mix, 1.0e-3, 0.999));
    }
    if mask.q_has_node2_mix {
        g.push(pull_tanh(pq.node2_mix, grads.d_q_node2_mix, 1.0e-3, 0.999));
    }
    if mask.q_has_zoh_rate {
        g.push(pull_log(
            pq.zoh_rate_hz,
            grads.d_q_zoh_rate_hz,
            20.0,
            47_500.0,
        ));
    }
    if mask.q_has_beta_q {
        g.push(pull_tanh(pq.beta_q, grads.d_pooled_q.d_beta_q, 0.05, 15.95));
    }
    if mask.q_has_gamma_bc {
        g.push(pull_tanh(
            pq.gamma_bc,
            grads.d_pooled_q.d_gamma_bc,
            1.0e-3,
            0.999,
        ));
    }
    if mask.q_has_kappa_h {
        g.push(pull_tanh(
            pq.kappa_h,
            grads.d_pooled_q.d_kappa_h,
            1.0e-3,
            0.999,
        ));
    }

    g
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;
    use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT};

    use crate::solver::eval::{
        SonaV5EvalConfig, eval_v5_model_chunked_bptt, eval_v5_model_forward,
    };
    use crate::solver::pooled::refine::coords::{
        TpqCoordKind, pack_pooled_tpq_params, unpack_pooled_tpq_params,
    };

    use super::*;

    fn verify_tpq_fd_on_model(
        model: &SonaV5ModelF64,
        is_stereo: bool,
        in_l: &[f64],
        in_r: &[f64],
        tgt_l: &[f64],
        tgt_r: &[f64],
        min_scale: f64,
    ) {
        let n = in_l.len();
        let mask = PooledTpqMask::from_model(model, Tier::Lite, is_stereo, n);
        let (x, lo, hi, kinds) = pack_pooled_tpq_params(model, mask);
        assert!(!x.is_empty() && x.len() == kinds.len());

        let mut rt = model.clone();
        unpack_pooled_tpq_params(&mut rt, mask, &x);
        let (x2, _, _, _) = pack_pooled_tpq_params(&rt, mask);
        for (k, (&a, &b)) in x.iter().zip(&x2).enumerate() {
            assert!(a >= lo[k] && a <= hi[k]);
            assert!((a - b).abs() < 1.0e-11, "roundtrip mismatch at k={k}");
        }

        let cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: model.sample_rate_hz,
            oversample_factor: model.oversample_factor,
            ..SonaV5EvalConfig::default()
        };
        let adj_l: Vec<f64> = (0..n)
            .map(|i| {
                if i < 16 {
                    0.0
                } else {
                    0.62 * ((i as f64) * 0.13).sin() - 0.27 * ((i as f64) * 0.29).cos()
                }
            })
            .collect();
        let adj_r: Vec<f64> = (0..n)
            .map(|i| {
                if i < 16 {
                    0.0
                } else {
                    -0.54 * ((i as f64) * 0.17).cos() + 0.31 * ((i as f64) * 0.23).sin()
                }
            })
            .collect();
        let _ = (tgt_l, tgt_r);
        let eval_obj = |m: &SonaV5ModelF64| -> f64 {
            let fwd = eval_v5_model_forward(m, in_l, in_r, &cfg).unwrap();
            (16..n)
                .map(|i| fwd.out_l[i] * adj_l[i] + fwd.out_r[i] * adj_r[i])
                .sum()
        };

        let bptt = eval_v5_model_chunked_bptt(&rt, in_l, in_r, &adj_l, &adj_r, &cfg).unwrap();
        let ana = pack_pooled_tpq_grads(&rt, &bptt.grads, mask);
        assert_eq!(ana.len(), x.len());
        if mask.opt_p {
            assert!(
                bptt.grads.pooled_p.d_op_p_beta_oc2.abs() > 1.0e-6,
                "expected active non-zero d_op_p_beta_oc2 sensitivity, got {}",
                bptt.grads.pooled_p.d_op_p_beta_oc2
            );
            let beta_idx = 2 + usize::from(mask.has_op_p_gain);
            assert!(
                ana[beta_idx].abs() > 1.0e-6,
                "expected non-zero pulled-back op_p_beta_oc2 gradient, got {}",
                ana[beta_idx]
            );
        }

        for k in 0..x.len() {
            let eps = if mask.q_has_beta_q && kinds[k] != TpqCoordKind::OscillatoryRateOrLag {
                1.0e-7
            } else if mask.q_has_beta_q {
                1.0e-6
            } else {
                1.0e-5
            };
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[k] += eps;
            xm[k] -= eps;
            let mut mp = rt.clone();
            let mut mm = rt.clone();
            unpack_pooled_tpq_params(&mut mp, mask, &xp);
            unpack_pooled_tpq_params(&mut mm, mask, &xm);
            let lp = eval_obj(&mp);
            let lm = eval_obj(&mm);
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (ana[k] - fd).abs() / ana[k].abs().max(fd.abs()).max(min_scale.max(1.0e-3));
            assert!(
                rel < 1.0e-6,
                "TPQ central-FD mismatch at k={k} ({:?}): ana={:.10e} fd={:.10e} rel={rel:.3e}",
                kinds[k],
                ana[k],
                fd
            );
        }
    }

    #[test]
    fn test_pooled_tpq_pack_unpack_and_central_fd_all_coordinates_below_1e6() {
        let sr = 48_000.0;
        let n = 384;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.47 * (TAU * 235.0 * t).sin() + 0.29 * (TAU * 710.0 * t).cos()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.41 * (TAU * 290.0 * t).cos() - 0.27 * (TAU * 980.0 * t).sin()
            })
            .collect();
        let tgt_l: Vec<f64> = in_l.iter().map(|&v| 0.55 * (1.8 * v).tanh()).collect();
        let tgt_r: Vec<f64> = in_r.iter().map(|&v| 0.50 * (1.6 * v).tanh()).collect();

        // Part A: Stereo & mono {P + Op-T (LFO, damp, ramp) + Node 0/1} smooth manifold.
        let mut pt_model = SonaV5ModelF64::new(sr);
        pt_model.oversample_factor = 1;
        pt_model.header_flags = DNBN_FLAG_STEREO_OUT;
        pt_model.strips[0].w_in_mid = [0.8, 0.6, 0.4, 0.3];
        pt_model.strips[0].w_in_side = [0.2, -0.2, 0.15, -0.1];
        pt_model.strips[0].stages_l[1].p_w_g = [0.35, -0.25, 0.20, -0.15];
        pt_model.strips[0].stages_d[0].w_p = [0.40, -0.30, 0.25, -0.20];
        pt_model.strips[0].stages_s[0].drive = [1.8, 1.4, 1.2, 1.6];
        pt_model.strips[0].stages_s[0].lin_mix = [0.15; 4];
        pt_model.strips[0].w_ro_lr[0][12] = 0.55;
        pt_model.strips[0].w_ro_lr[1][12] = 0.48;
        pt_model.g_di_lr = [0.25, 0.22];

        pt_model.pooled_p.crossbar_op_gains = [0.65, 0.45];
        pt_model.pooled_p.op_p_fc_trk_log2_hz = 190.0_f64.log2();
        pt_model.pooled_p.op_p_alpha_oct = 0.28;
        pt_model.pooled_p.op_p_beta_oc2 = 0.24;
        pt_model.pooled_p.phasor_freq_hz[0] = 4.2;
        pt_model.pooled_p.phasor_stereo_phase[0] = 0.65;
        pt_model.pooled_p.carrier_basis_w = [
            [0.5, 0.0, 0.0, 0.0],
            [-0.3, 0.0, 0.0, 0.0],
            [0.25, 0.0, 0.0, 0.0],
        ];

        pt_model.transport_quads[0].delay_samples = [72.4, 96.3, 128.7, 164.2];
        pt_model.transport_quads[0].lfo_rate_hz = 2.4;
        pt_model.transport_quads[0].lfo_depths = [4.5, 6.2, 5.1, 7.3];
        pt_model.transport_quads[0].g_loop = 0.35;
        pt_model.transport_quads[0].damp_pole = 0.42;
        pt_model.transport_quads[0].input_gains = [0.5, -0.4, 0.35, 0.3];
        pt_model.transport_quads[0].wet_tap_l = [0.45, -0.3, 0.25, 0.2];
        pt_model.transport_quads[0].wet_tap_r = [0.3, 0.4, -0.25, 0.22];
        pt_model.transport_quads[0].fb_psi = 0.48;
        pt_model.transport_quads[0].scat_psi = -0.37;
        pt_model.transport_quads[0].ramp_rate_hz = 1.6;
        pt_model.transport_quads[0].ramp_spans_samples = [6.0, 8.0, 5.0, 7.0];

        pt_model.temporal_route.node0_ret_lr = [0.22, -0.18];
        pt_model.temporal_route.opt_to_lr[0] = [0.35, -0.28];
        pt_model.temporal_route.node1_tau_fb_48k = 88.5;
        pt_model.temporal_route.node1_fb_gain = 0.28;
        pt_model.temporal_route.node1_send_lr = [0.42, 0.38];
        pt_model.temporal_route.node1_ret_lr = [0.26, -0.24];

        verify_tpq_fd_on_model(&pt_model, true, &in_l, &in_r, &tgt_l, &tgt_r, 1.0e-7);

        let mut mono_pt = pt_model.clone();
        mono_pt.header_flags = DNBN_FLAG_SINGLE_INPUT;
        mono_pt.strips[0].w_in_side = [0.0; 4];
        verify_tpq_fd_on_model(&mono_pt, false, &in_l, &in_l, &tgt_l, &tgt_l, 1.0e-7);

        // Part B: PooledBusQ (Node 0 & Node 2 staircase quantizer + ZOH).
        let mut q_model = SonaV5ModelF64::new(sr);
        q_model.oversample_factor = 1;
        q_model.header_flags = DNBN_FLAG_STEREO_OUT;
        q_model.strips[0].w_in_mid = [0.75, 0.55, 0.40, 0.30];
        q_model.strips[0].stages_s[0].drive = [1.5, 1.2, 1.1, 1.3];
        q_model.strips[0].w_ro_lr[0][12] = 0.60;
        q_model.strips[0].w_ro_lr[1][12] = 0.52;
        q_model.pooled_q.node0_mix = 0.30;
        q_model.pooled_q.node2_mix = 0.25;
        q_model.pooled_q.zoh_rate_hz = 18_000.0;
        q_model.pooled_q.beta_q = 3.25;
        q_model.pooled_q.gamma_bc = 0.45;
        q_model.pooled_q.kappa_h = 0.40;

        verify_tpq_fd_on_model(&q_model, true, &in_l, &in_r, &tgt_l, &tgt_r, 1.0e-3);
    }
}
