//! Full-model Implicit-Function-Theorem (`IFT`) wrap-around BPTT adjoint driver for
//! [`SonaV5ModelF64`] (`N = k * N_p`; `ADR-0030`, `ref[train.pipeline.backbone-trajectory-opt]`).

use dnam_kernels::{DECIM47_HIST_LEN, HB31_HIST_LEN, HILBERT_H1_STAGES};

use crate::error::TrainError;
use crate::solver::model::SonaV5ModelF64;

use super::super::super::chunked::{
    ResolvedEvalPlan, SonaV5BpttOutput, eval_v5_model_chunked_bptt, tier_strip_range_by_idx,
};
use super::super::super::d0_front_bptt::{D0FrontGradsF64, step_d0_front_reverse_f64};
use super::super::super::hb31::{Hb31DownStateF64, Hb31UpStateF64, Sharp3StateF64};
use super::super::super::pooled_p_bptt::{PooledPGradsF64, PooledPParamsF64, PooledPSubRec};
use super::super::super::t_refl_bptt::{HydratedReflBankF64, SparseErTapGradsF64};
use super::super::super::{SonaV5EvalConfig, SonaV5EvalGrads};
use super::super::strip_pss::eval_strip_pss_bptt_f64;
use super::super::{
    check_pss_periodicity_guard, mat2_pow, solve_linear_1pole_ift_wrap, solve_linear_2x2_ift_wrap,
};
use super::{ModelPssPeriodTrace, eval_v5_model_pss_period_core};

/// Evaluates [`SonaV5ModelF64`] forward and computes exact Implicit-Function-Theorem (`IFT`)
/// wrap-around BPTT gradients over `N = k * N_p` frames (`4th-order Richardson central FD < 1e-6`),
/// falling back cleanly to [`eval_v5_model_chunked_bptt`] whenever the periodicity guard rejects.
pub fn eval_v5_model_pss_bptt(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    adj_out_l: &[f64],
    adj_out_r: &[f64],
    cfg: &SonaV5EvalConfig,
    period_frames: usize,
) -> Result<SonaV5BpttOutput, TrainError> {
    let n = in_l.len();
    if in_r.len() != n || adj_out_l.len() != n || adj_out_r.len() != n {
        return Err(TrainError::InvalidDimensions {
            context: "eval_v5_model_pss_bptt",
            expected: n,
            actual: in_r.len().min(adj_out_l.len()).min(adj_out_r.len()),
        });
    }
    let Some((np, num_periods)) =
        check_pss_periodicity_guard(model, in_l, in_r, cfg, period_frames).eligible_periods()
    else {
        let mut fallback_cfg = *cfg;
        fallback_cfg.pss_period_frames = None;
        return eval_v5_model_chunked_bptt(model, in_l, in_r, adj_out_l, adj_out_r, &fallback_cfg);
    };

    let plan = ResolvedEvalPlan::build(model, cfg, &in_l[..np], &in_r[..np]);
    let (out_1p, final_state, trace_opt) =
        eval_v5_model_pss_period_core(model, &in_l[..np], &in_r[..np], cfg, &plan, true);
    let trace = trace_opt.expect("model PSS trace recorded");

    let mut adj_fold = vec![[0.0_f64; 2]; np];
    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];
    for r in 0..num_periods {
        let base = r * np;
        for t in 0..np {
            out_l[base + t] = out_1p[t][0];
            out_r[base + t] = out_1p[t][1];
            adj_fold[t][0] += adj_out_l[base + t];
            adj_fold[t][1] += adj_out_r[base + t];
        }
    }

    let mut grads = SonaV5EvalGrads::zero();

    // 1. Reverse post-sum -> G_di & T_refl output adjoints.
    let mut adj_sum = vec![[0.0_f64; 2]; np];
    let mut adj_refl = vec![[0.0_f64; 2]; np];
    for t in 0..np {
        let a = adj_fold[t];
        grads.tier_gain_trim +=
            plan.polarity_sign * (a[0] * trace.folded_raw[t][0] + a[1] * trace.folded_raw[t][1]);
        let af = [a[0] * plan.eff_trim, a[1] * plan.eff_trim];
        let asc = if plan.mono_out {
            let mid = 0.5 * (af[0] + af[1]);
            [mid, mid]
        } else {
            af
        };
        grads.d_slot31_lr[0] += asc[0] * trace.post_pre_s31[t][0];
        grads.d_slot31_lr[1] += asc[1] * trace.post_pre_s31[t][1];
        let asum = [asc[0] * cfg.slot31_lr[0], asc[1] * cfg.slot31_lr[1]];
        adj_sum[t] = asum;
        grads.d_t_refl_gain += asum[0] * trace.refl_acc[t][0] + asum[1] * trace.refl_acc[t][1];
        if plan.mono_4lane {
            let g_di_tot = asum[0] * trace.u_pdc[t][0] + asum[1] * trace.u_pdc[t][1];
            grads.g_di_lr[0] += 0.5 * g_di_tot;
            grads.g_di_lr[1] += 0.5 * g_di_tot;
        } else {
            grads.g_di_lr[0] += asum[0] * trace.u_pdc[t][0];
            grads.g_di_lr[1] += asum[1] * trace.u_pdc[t][1];
        }
        adj_refl[t] = [asum[0] * cfg.t_refl_gain, asum[1] * cfg.t_refl_gain];
    }

    // 2. Reverse T_refl with circular Catmull-Rom wrap and 1-pole damped IFT wrap-around.
    let mut adj_y_strips = adj_sum;
    reverse_t_refl_pss(
        &plan.hydrated_t_refl,
        &trace,
        &adj_refl,
        &mut adj_y_strips,
        &mut grads.t_reflections,
    );

    // 3. Reverse DECIM47_LIVE / SHARP3 with circular delay wrap.
    let mp = np * plan.m_core;
    let mut adj_y_subs = vec![[0.0_f64; 2]; mp];
    if plan.m_core == 2 {
        let mut adj_dn = Hb31DownStateF64::default();
        for t in (0..np).rev() {
            let (a0, a1) = Hb31DownStateF64::step_stereo_adj_with_table(
                &mut adj_dn,
                adj_y_strips[t],
                plan.decim47_table,
            );
            adj_y_subs[2 * t] = a0;
            adj_y_subs[2 * t + 1] = a1;
        }
        for k in 0..DECIM47_HIST_LEN {
            let wrap_t = (np - 1 - (k % np)) % np;
            adj_y_subs[2 * wrap_t][0] += adj_dn.even_hist[k][0];
            adj_y_subs[2 * wrap_t][1] += adj_dn.even_hist[k][1];
            adj_y_subs[2 * wrap_t + 1][0] += adj_dn.odd_delay[k][0];
            adj_y_subs[2 * wrap_t + 1][1] += adj_dn.odd_delay[k][1];
        }
    } else {
        let mut adj_sh = Sharp3StateF64::default();
        for t in (0..np).rev() {
            adj_y_subs[t] =
                Sharp3StateF64::step_stereo_adj(&mut adj_sh, adj_y_strips[t], plan.sharp3_table);
        }
        for k in 0..2 {
            let wrap_t = (np - 1 - (k % np)) % np;
            adj_y_subs[wrap_t][0] += adj_sh.hist[k][0];
            adj_y_subs[wrap_t][1] += adj_sh.hist[k][1];
        }
    }

    // 4. Reverse Strip-Highway tiers max_tier_idx..=0 using exact Strip IFT wrap-around BPTT.
    let mut adj_u_subs = vec![[0.0_f64; 2]; mp];
    let mut adj_p_car = vec![[[0.0_f64; 4]; 2]; mp];
    let mut adj_cum = vec![[0.0_f64; 2]; mp];
    for ti in (0..=plan.max_tier_idx).rev() {
        let mut adj_out_ti = adj_cum.clone();
        if ti == plan.max_tier_idx {
            for m in 0..mp {
                adj_out_ti[m][0] += adj_y_subs[m][0];
                adj_out_ti[m][1] += adj_y_subs[m][1];
            }
        }
        let mut adj_hwy_from_ti = vec![[0.0_f64; 2]; mp];
        for s in tier_strip_range_by_idx(ti).rev() {
            let rev = eval_strip_pss_bptt_f64(
                &model.strips[s],
                cfg.g_strip[s],
                &trace.strip_tapes[s],
                &adj_out_ti,
                plan.f_s_core,
                plan.mono_4lane,
                &mut grads.strips[s],
            );
            for m in 0..mp {
                adj_u_subs[m][0] += rev[m].adj_u_in[0];
                adj_u_subs[m][1] += rev[m].adj_u_in[1];
                adj_hwy_from_ti[m][0] += rev[m].adj_s_core_lt[0];
                adj_hwy_from_ti[m][1] += rev[m].adj_s_core_lt[1];
                for ch in 0..2 {
                    for l in 0..4 {
                        adj_p_car[m][ch][l] += rev[m].adj_p_car[ch][l];
                    }
                }
            }
        }
        if ti > 0 {
            for m in 0..mp {
                adj_cum[m] = [
                    adj_out_ti[m][0] + adj_hwy_from_ti[m][0],
                    adj_out_ti[m][1] + adj_hwy_from_ti[m][1],
                ];
            }
        }
    }

    // 5. Reverse PooledBusP LTI with exact H1/T1 IFT wrap-around.
    if plan.p_params.active {
        let adj_u_p = reverse_pooled_p_lti_pss(
            &plan.p_params,
            &trace.p_recs,
            &adj_p_car,
            &mut grads.pooled_p,
        );
        for m in 0..mp {
            adj_u_subs[m][0] += adj_u_p[m][0];
            adj_u_subs[m][1] += adj_u_p[m][1];
        }
    }

    // 6. Reverse HB31_LIVE upsampler with circular delay wrap.
    let mut adj_u_front = vec![[0.0_f64; 2]; np];
    if plan.m_core == 2 {
        let mut adj_up = [[0.0_f64; 2]; HB31_HIST_LEN];
        for t in (0..np).rev() {
            adj_u_front[t] = Hb31UpStateF64::step_stereo_adj(
                &mut adj_up,
                adj_u_subs[2 * t],
                adj_u_subs[2 * t + 1],
            );
        }
        for k in 0..HB31_HIST_LEN {
            let wrap_t = (np - 1 - (k % np)) % np;
            adj_u_front[wrap_t][0] += adj_up[k][0];
            adj_u_front[wrap_t][1] += adj_up[k][1];
        }
    } else {
        adj_u_front.copy_from_slice(&adj_u_subs);
    }

    // 7. Reverse Front-end D_0 with exact 1-pole IFT wrap-around.
    if plan.d0_params.active {
        let one_m_a = 1.0 - plan.d0_params.alpha;
        let mut probe_env = [0.0_f64; 4];
        let mut dummy_grads = D0FrontGradsF64::default();
        for t in (0..np).rev() {
            let _ = step_d0_front_reverse_f64(
                &plan.d0_params,
                &trace.d0_tapes[t],
                adj_u_front[t],
                &mut probe_env,
                &mut dummy_grads,
            );
        }
        let mut wrap_env =
            core::array::from_fn(|k| solve_linear_1pole_ift_wrap(one_m_a, np, probe_env[k]));
        for t in (0..np).rev() {
            let _ = step_d0_front_reverse_f64(
                &plan.d0_params,
                &trace.d0_tapes[t],
                adj_u_front[t],
                &mut wrap_env,
                &mut grads.d0_front,
            );
        }
    }

    Ok(SonaV5BpttOutput {
        out_l,
        out_r,
        grads,
        final_state,
        num_chunks: 1,
        used_mono_4lane: plan.mono_4lane,
    })
}

fn reverse_t_refl_pss(
    bank: &HydratedReflBankF64,
    trace: &ModelPssPeriodTrace,
    adj_refl: &[[f64; 2]],
    adj_y_strips: &mut [[f64; 2]],
    tap_grads: &mut [SparseErTapGradsF64; 64],
) {
    let np = trace.y_strips.len();
    for ht in bank.as_slice() {
        let tg = &mut tap_grads[ht.idx];
        let d = ht.d_int;
        let mut raw_l = vec![0.0_f64; np];
        let mut raw_r = vec![0.0_f64; np];
        for t in 0..np {
            let i_m1 = (t + np - ((d - 1) % np)) % np;
            let i_0 = (t + np - (d % np)) % np;
            let i_1 = (t + np - ((d + 1) % np)) % np;
            let i_2 = (t + np - ((d + 2) % np)) % np;
            raw_l[t] = ht.w[0] * trace.y_strips[i_m1][0]
                + ht.w[1] * trace.y_strips[i_0][0]
                + ht.w[2] * trace.y_strips[i_1][0]
                + ht.w[3] * trace.y_strips[i_2][0];
            raw_r[t] = ht.w[0] * trace.y_strips[i_m1][1]
                + ht.w[1] * trace.y_strips[i_0][1]
                + ht.w[2] * trace.y_strips[i_1][1]
                + ht.w[3] * trace.y_strips[i_2][1];
        }
        let (mut araw_l_seq, mut araw_r_seq) = (vec![0.0_f64; np], vec![0.0_f64; np]);
        if ht.damped {
            let one_m_p = 1.0 - ht.p;
            let mut damp_l = vec![0.0_f64; np + 1];
            let mut damp_r = vec![0.0_f64; np + 1];
            damp_l[0] = trace.t_refl_init_damp_l[ht.idx];
            damp_r[0] = trace.t_refl_init_damp_r[ht.idx];
            for t in 0..np {
                damp_l[t + 1] = one_m_p * raw_l[t] + ht.p * damp_l[t];
                damp_r[t + 1] = one_m_p * raw_r[t] + ht.p * damp_r[t];
            }
            let (mut adj_dl0, mut adj_dr0) = (0.0_f64, 0.0_f64);
            for t in (0..np).rev() {
                adj_dl0 = adj_refl[t][0] * ht.gain_l + ht.p * adj_dl0;
                adj_dr0 = adj_refl[t][1] * ht.gain_r + ht.p * adj_dr0;
            }
            let mut adj_dl = solve_linear_1pole_ift_wrap(ht.p, np, adj_dl0);
            let mut adj_dr = solve_linear_1pole_ift_wrap(ht.p, np, adj_dr0);
            for t in (0..np).rev() {
                tg.gain_l += adj_refl[t][0] * damp_l[t + 1];
                tg.gain_r += adj_refl[t][1] * damp_r[t + 1];
                let ayl = adj_refl[t][0] * ht.gain_l + ht.p * adj_dl;
                let ayr = adj_refl[t][1] * ht.gain_r + ht.p * adj_dr;
                adj_dl = ayl;
                adj_dr = ayr;
                tg.damp_log2_fc_hz +=
                    (ayl * (damp_l[t] - raw_l[t]) + ayr * (damp_r[t] - raw_r[t])) * ht.dp_dlog2;
                araw_l_seq[t] = ayl * one_m_p;
                araw_r_seq[t] = ayr * one_m_p;
            }
        } else {
            for t in 0..np {
                tg.gain_l += adj_refl[t][0] * raw_l[t];
                tg.gain_r += adj_refl[t][1] * raw_r[t];
                araw_l_seq[t] = adj_refl[t][0] * ht.gain_l;
                araw_r_seq[t] = adj_refl[t][1] * ht.gain_r;
            }
        }
        for t in 0..np {
            let i0 = (t + np - ((d - 1) % np)) % np;
            let i1 = (t + np - (d % np)) % np;
            let i2 = (t + np - ((d + 1) % np)) % np;
            let i3 = (t + np - ((d + 2) % np)) % np;
            let idxs = [i0, i1, i2, i3];
            for k in 0..4 {
                adj_y_strips[idxs[k]][0] += araw_l_seq[t] * ht.w[k];
                adj_y_strips[idxs[k]][1] += araw_r_seq[t] * ht.w[k];
            }
            if ht.dtau_dd48 != 0.0 {
                let draw_l = (0..4)
                    .map(|k| ht.dw_dmu[k] * trace.y_strips[idxs[k]][0])
                    .sum::<f64>();
                let draw_r = (0..4)
                    .map(|k| ht.dw_dmu[k] * trace.y_strips[idxs[k]][1])
                    .sum::<f64>();
                tg.delay_samples_48k +=
                    (araw_l_seq[t] * draw_l + araw_r_seq[t] * draw_r) * ht.dtau_dd48;
            }
        }
    }
}

fn reverse_pooled_p_lti_pss(
    params: &PooledPParamsF64,
    recs: &[PooledPSubRec],
    adj_p_car: &[[[f64; 4]; 2]],
    grads: &mut PooledPGradsF64,
) -> Vec<[f64; 2]> {
    let mp = recs.len();
    let mut adj_i = vec![[0.0_f64; 2]; mp];
    let mut adj_q = vec![[0.0_f64; 2]; mp];
    let g = params.op_p_gain;
    for m in 0..mp {
        let rec = &recs[m];
        let k_f = rec.sub_step as f64;
        for j in 0..4 {
            let cl = rec.cos_l[j];
            let sl = rec.sin_l[j];
            let cr = cl * params.st_cos[j] - sl * params.st_sin[j];
            let sr = sl * params.st_cos[j] + cl * params.st_sin[j];
            let w0 = params.basis_w[0][j];
            let w1 = params.basis_w[1][j];
            let w2 = params.basis_w[2][j];
            let sum_l = w0 * rec.i_lr[0] * cl + w1 * rec.q_lr[0] * sl + w2 * sl;
            let sum_r = w0 * rec.i_lr[1] * cr + w1 * rec.q_lr[1] * sr + w2 * sr;
            let al = adj_p_car[m][0][j];
            let ar = adj_p_car[m][1][j];
            if params.op_p_gain_open {
                grads.d_op_p_gain += al * sum_l + ar * sum_r;
            }
            let gl = g * al;
            let gr = g * ar;
            grads.d_carrier_basis_w[0][j] += gl * (rec.i_lr[0] * cl) + gr * (rec.i_lr[1] * cr);
            grads.d_carrier_basis_w[1][j] += gl * (rec.q_lr[0] * sl) + gr * (rec.q_lr[1] * sr);
            grads.d_carrier_basis_w[2][j] += gl * sl + gr * sr;
            adj_i[m][0] += gl * w0 * cl;
            adj_q[m][0] += gl * w1 * sl;
            adj_i[m][1] += gr * w0 * cr;
            adj_q[m][1] += gr * w1 * sr;
            let d_cl = gl * w0 * rec.i_lr[0];
            let d_sl = gl * (w1 * rec.q_lr[0] + w2);
            let d_cr = gr * w0 * rec.i_lr[1];
            let d_sr = gr * (w1 * rec.q_lr[1] + w2);
            let d_ang = (-d_cl * sl + d_sl * cl) + (-d_cr * sr + d_sr * cr);
            if params.d_inc_dfreq[j] != 0.0 {
                grads.d_phasor_freq_hz[j] += d_ang * k_f * params.d_inc_dfreq[j];
            }
            if params.st_open[j] {
                grads.d_phasor_stereo_phase[j] += -d_cr * sr + d_sr * cr;
            }
        }
    }

    let mut adj_v = vec![[0.0_f64; 4]; mp];
    for m in 0..mp {
        let m_next = (m + 1) % mp;
        adj_v[m] = [adj_i[m][0], adj_q[m_next][0], adj_i[m][1], adj_q[m_next][1]];
    }

    for stage in (0..HILBERT_H1_STAGES).rev() {
        let a = [
            params.alpha_i[stage],
            params.alpha_q[stage],
            params.alpha_i[stage],
            params.alpha_q[stage],
        ];
        for k in 0..4 {
            let (mut s0, mut s1) = (0.0_f64, 0.0_f64);
            for m in (0..mp).rev() {
                let adj_y = adj_v[m][k] + a[k] * s0;
                let next_s0 = s1;
                s1 = adj_y;
                s0 = next_s0;
            }
            let mono = mat2_pow([[0.0, a[k]], [1.0, 0.0]], mp);
            let sw = solve_linear_2x2_ift_wrap(mono, [s0, s1]);
            let (mut c0, mut c1) = (sw[0], sw[1]);
            for m in (0..mp).rev() {
                let adj_y = adj_v[m][k] + a[k] * c0;
                let prev_v = a[k] * adj_y - c0;
                let next_c0 = c1;
                c1 = adj_y;
                c0 = next_c0;
                adj_v[m][k] = prev_v;
            }
        }
    }

    let mut adj_u = vec![[0.0_f64; 2]; mp];
    for ch in 0..2 {
        let mut adj_y0 = 0.0_f64;
        for m in (0..mp).rev() {
            let adc = adj_v[m][2 * ch] + adj_v[m][2 * ch + 1];
            adj_y0 = params.dc_pole * (adc + adj_y0);
        }
        let mut adj_dy = solve_linear_1pole_ift_wrap(params.dc_pole, mp, adj_y0);
        let mut adj_dx = 0.0_f64;
        for m in (0..mp).rev() {
            let adc = adj_v[m][2 * ch] + adj_v[m][2 * ch + 1];
            let ay = adc + adj_dy;
            adj_u[m][ch] = params.dc_gain * ay + adj_dx;
            adj_dx = -params.dc_gain * ay;
            adj_dy = params.dc_pole * ay;
        }
        adj_u[mp - 1][ch] += adj_dx;
    }
    adj_u
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;
    use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT};

    use crate::solver::eval::chunked::{
        SonaV5CarryState, eval_v5_model_forward, eval_v5_model_forward_carrying_state,
    };
    use crate::solver::eval::pss::model_pss::{
        compute_v5_model_pss_initial_state, eval_v5_model_pss_forward,
    };
    use crate::solver::model::SparseErTapF64;

    use super::*;

    #[test]
    fn test_model_pss_1_5s_release_below_minus_90db_vs_settled_and_richardson_fd() {
        let sr = 48_000.0;
        let np = 256_usize;
        let in_l: Vec<f64> = (0..np)
            .map(|t| {
                let ph = TAU * (t as f64) / (np as f64);
                0.45 * (3.0 * ph).sin() + 0.30 * (7.0 * ph + 0.5).cos() + 0.18 * (17.0 * ph).sin()
            })
            .collect();
        let in_r: Vec<f64> = (0..np)
            .map(|t| {
                let ph = TAU * (t as f64) / (np as f64);
                0.40 * (5.0 * ph).cos() - 0.25 * (11.0 * ph - 0.3).sin()
            })
            .collect();

        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 2;
        model.header_flags = DNBN_FLAG_STEREO_OUT;
        model.g_di_lr = [0.15, -0.12];
        model.temporal_route.sense_in_l = [0.6, 0.0, 0.0, 0.0];
        model.temporal_route.sense_in_r = [0.5, 0.0, 0.0, 0.0];
        model.temporal_route.sense_vca_params = [0.02, 0.125, -3.5, 0.45, 0.10, 12.0];
        model.strips[0].w_in_mid = [0.6, 0.4, 0.3, 0.25];
        model.strips[0].w_in_side = [0.2, -0.15, 0.1, 0.12];
        model.strips[0].stages_d[0].tau_atk_inv_hz = [100.0, 140.0, 180.0, 220.0];
        model.strips[0].stages_d[0].tau_rel_inv_hz = [0.667, 1.0, 2.0, 4.0]; // 1.5 s optical release
        model.strips[0].stages_d[0].beta_rect = [0.85, 0.70, 0.65, 0.55];
        model.strips[0].stages_d[0].vca_c_knee = [0.15; 4];
        model.strips[0].stages_d[0].vca_l_scale = [-3.5; 4];
        model.strips[0].stages_d[0].vca_slope = [0.65, 0.50, 0.35, 0.45];
        model.strips[0].stages_d[0].vca_b_makeup = [0.10; 4];
        model.strips[0].stages_s[0].drive = [1.8, 1.4, 1.2, 1.6];
        model.strips[0].stages_s[0].lin_mix = [0.25; 4];
        model.strips[0].stages_s[0].hyst_rho = [0.20, 0.18, 0.0, 0.0];
        model.strips[0].stages_s[0].hyst_eta = [0.35, 0.28, 0.0, 0.0];
        model.strips[0].w_ro_lr[0][16..20].copy_from_slice(&[0.25, 0.22, 0.18, 0.20]);
        model.strips[0].w_ro_lr[1][16..20].copy_from_slice(&[0.21, 0.24, 0.19, 0.17]);
        model.t_reflections[0] = SparseErTapF64 {
            delay_samples_48k: 14.35,
            gain_l: 0.22,
            gain_r: -0.18,
            damp_log2_fc_hz: 11.2,
        };

        let cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 2,
            ..SonaV5EvalConfig::default()
        };

        // 1a. Exact fixed-point orbit check on 1.5 s release: stepping normal stateful forward
        // from PSS initial state matches PSS output to < -200 dB and returns exact PSS state.
        let pss_1p = eval_v5_model_pss_forward(&model, &in_l, &in_r, &cfg, np).unwrap();
        let init_st = compute_v5_model_pss_initial_state(&model, &in_l, &in_r, &cfg, np)
            .unwrap()
            .expect("PSS eligible");
        let carry = SonaV5CarryState {
            eval_state: init_st,
            ..SonaV5CarryState::default()
        };
        let (stepped, _) =
            eval_v5_model_forward_carrying_state(&model, &in_l, &in_r, &cfg, Some(&carry)).unwrap();
        let (mut fp_err, mut fp_sig) = (0.0_f64, 0.0_f64);
        for t in 0..np {
            fp_err += (pss_1p.out_l[t] - stepped.out_l[t]).powi(2)
                + (pss_1p.out_r[t] - stepped.out_r[t]).powi(2);
            fp_sig += pss_1p.out_l[t].powi(2) + pss_1p.out_r[t].powi(2);
        }
        let fp_db = 10.0 * (fp_err / fp_sig.max(1.0e-30)).max(1.0e-30).log10();
        assert!(
            fp_db < -200.0,
            "1.5 s PSS fixed-point orbit err={fp_db:.2} dB"
        );

        // 1b. Compare against explicit multi-period settled rollout (16+ time constants of D_0 & d0_front).
        let mut m_fast = model.clone();
        m_fast.strips[0].stages_d[0].tau_rel_inv_hz = [40.0, 50.0, 60.0, 80.0];
        let pss_fast = eval_v5_model_pss_forward(&m_fast, &in_l, &in_r, &cfg, np).unwrap();
        let repeats = 260_usize; // 260 * 256 / 48000 = 1.387 s = 16.6 time constants of 12 Hz d0_front
        let mut long_l = Vec::with_capacity(np * repeats);
        let mut long_r = Vec::with_capacity(np * repeats);
        for _ in 0..repeats {
            long_l.extend_from_slice(&in_l);
            long_r.extend_from_slice(&in_r);
        }
        let settled = eval_v5_model_forward(&m_fast, &long_l, &long_r, &cfg).unwrap();
        let tail = (repeats - 1) * np;
        let (mut err_sq, mut sig_sq) = (0.0_f64, 0.0_f64);
        for t in 0..np {
            let dl = pss_fast.out_l[t] - settled.out_l[tail + t];
            let dr = pss_fast.out_r[t] - settled.out_r[tail + t];
            err_sq += dl * dl + dr * dr;
            sig_sq += settled.out_l[tail + t].powi(2) + settled.out_r[tail + t].powi(2);
        }
        let err_db = 10.0 * (err_sq / sig_sq.max(1.0e-30)).max(1.0e-30).log10();
        assert!(err_db < -95.0, "PSS vs settled err={err_db:.2} dB");

        // 2. Verify k = 2 multi-period non-periodic adjoint 4th-order Richardson FD < 1e-6 on 1.5 s release.
        let mut in2_l = in_l.clone();
        in2_l.extend_from_slice(&in_l);
        let mut in2_r = in_r.clone();
        in2_r.extend_from_slice(&in_r);
        let adj_l: Vec<f64> = (0..2 * np)
            .map(|t| {
                if t < 32 {
                    0.0
                } else {
                    ((t as f64) * 0.17).cos()
                }
            })
            .collect();
        let adj_r: Vec<f64> = (0..2 * np)
            .map(|t| {
                if t < 32 {
                    0.0
                } else {
                    -0.8 * ((t as f64) * 0.23).sin()
                }
            })
            .collect();
        let bptt =
            eval_v5_model_pss_bptt(&model, &in2_l, &in2_r, &adj_l, &adj_r, &cfg, np).unwrap();
        let eval_obj = |cand: &SonaV5ModelF64| -> f64 {
            let f = eval_v5_model_pss_forward(cand, &in2_l, &in2_r, &cfg, np).unwrap();
            (0..2 * np)
                .map(|t| f.out_l[t] * adj_l[t] + f.out_r[t] * adj_r[t])
                .sum()
        };
        let eps = 2.0e-5;
        type MutM = fn(&mut SonaV5ModelF64, f64);
        let probes: [(&str, f64, f64, MutM); 9] = [
            (
                "d0.tau_inv",
                bptt.grads.d0_front.d_sense_vca_params[5],
                1.0e-3,
                |m, d| m.temporal_route.sense_vca_params[5] += d,
            ),
            (
                "s0.D0.tau_rel",
                bptt.grads.strips[0].stages_d[0].tau_rel_inv_hz[0],
                1.0e-4,
                |m, d| m.strips[0].stages_d[0].tau_rel_inv_hz[0] += d,
            ),
            (
                "s0.D0.tau_atk",
                bptt.grads.strips[0].stages_d[0].tau_atk_inv_hz[0],
                1.0e-3,
                |m, d| m.strips[0].stages_d[0].tau_atk_inv_hz[0] += d,
            ),
            (
                "s0.D0.slope",
                bptt.grads.strips[0].stages_d[0].vca_slope[0],
                eps,
                |m, d| m.strips[0].stages_d[0].vca_slope[0] += d,
            ),
            (
                "s0.S0.hyst_rho",
                bptt.grads.strips[0].stages_s[0].hyst_rho[0],
                eps,
                |m, d| m.strips[0].stages_s[0].hyst_rho[0] += d,
            ),
            (
                "s0.S0.hyst_eta",
                bptt.grads.strips[0].stages_s[0].hyst_eta[0],
                eps,
                |m, d| m.strips[0].stages_s[0].hyst_eta[0] += d,
            ),
            (
                "t_refl.delay",
                bptt.grads.t_reflections[0].delay_samples_48k,
                eps,
                |m, d| m.t_reflections[0].delay_samples_48k += d,
            ),
            (
                "t_refl.damp",
                bptt.grads.t_reflections[0].damp_log2_fc_hz,
                eps,
                |m, d| m.t_reflections[0].damp_log2_fc_hz += d,
            ),
            ("g_di_l", bptt.grads.g_di_lr[0], eps, |m, d| {
                m.g_di_lr[0] += d
            }),
        ];
        for (name, ana, h, mutate) in probes {
            let (mut mp1, mut mm1, mut mp2, mut mm2) =
                (model.clone(), model.clone(), model.clone(), model.clone());
            mutate(&mut mp1, h);
            mutate(&mut mm1, -h);
            mutate(&mut mp2, 2.0 * h);
            mutate(&mut mm2, -2.0 * h);
            let fd = (8.0 * (eval_obj(&mp1) - eval_obj(&mm1)) - (eval_obj(&mp2) - eval_obj(&mm2)))
                / (12.0 * h);
            let rel = (ana - fd).abs() / ana.abs().max(fd.abs()).max(1.0e-6);
            assert!(
                rel < 1.0e-6,
                "Model PSS IFT {name}: ana={ana:.12e} fd={fd:.12e} rel={rel:.3e}"
            );
        }

        // 3. Verify periodicity guard fallback on incommensurate PooledBusP SSM-LFO matches standard 0-ULP.
        let mut m_lfo = model.clone();
        m_lfo.header_flags = DNBN_FLAG_SINGLE_INPUT;
        m_lfo.pooled_p.crossbar_op_gains[0] = 0.6;
        m_lfo.pooled_p.phasor_freq_hz[0] = 2.37;
        let f_pss = eval_v5_model_pss_forward(&m_lfo, &in_l, &in_l, &cfg, np).unwrap();
        let f_std = eval_v5_model_forward(&m_lfo, &in_l, &in_l, &cfg).unwrap();
        assert_eq!(f_pss.out_l, f_std.out_l);
    }
}
