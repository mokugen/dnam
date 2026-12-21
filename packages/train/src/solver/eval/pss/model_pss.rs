//! Full-model Periodic Steady-State (`PSS`) forward evaluator and exact Implicit-Function-Theorem
//! (`IFT`) wrap-around BPTT driver for [`SonaV5ModelF64`] (`N = k * N_p`; `ADR-0030`,
//! `ref[train.pipeline.backbone-trajectory-opt]`).

mod adjoint;

pub use adjoint::eval_v5_model_pss_bptt;

use dnam_kernels::{DECIM47_HIST_LEN, HB31_HIST_LEN, HILBERT_H1_STAGES};

use crate::error::TrainError;
use crate::solver::model::SonaV5ModelF64;

use super::super::chunked::{
    ResolvedEvalPlan, SonaV5ForwardOutput, eval_v5_model_forward, tier_strip_range_by_idx,
};
use super::super::d0_front_bptt::{
    D0FrontFrameTapeF64, D0FrontParamsF64, D0FrontStateF64, step_d0_front_forward_f64,
};
use super::super::hb31::{Hb31DownStateF64, Hb31UpStateF64, Sharp3StateF64};
use super::super::pooled_p_bptt::{PooledPParamsF64, PooledPStateF64, PooledPSubRec};
use super::super::strip_bptt::StripHighwayInF64;
use super::super::t_refl_bptt::{
    HydratedReflBankF64, TReflStateF64, U1X_RING_CAP, Y_STRIPS_RING_CAP,
};
use super::super::{SonaV5EvalConfig, SonaV5EvalState};
use super::strip_pss::{StripPssTape, eval_strip_pss_forward_f64};
use super::{check_pss_periodicity_guard, mat2_pow, solve_linear_1pole_pss, solve_linear_2x2_pss};

pub(super) struct ModelPssPeriodTrace {
    pub(super) d0_tapes: Vec<D0FrontFrameTapeF64>,
    pub(super) p_recs: Vec<PooledPSubRec>,
    pub(super) strip_tapes: Vec<StripPssTape>,
    pub(super) y_strips: Vec<[f64; 2]>,
    pub(super) u_pdc: Vec<[f64; 2]>,
    pub(super) refl_acc: Vec<[f64; 2]>,
    pub(super) post_pre_s31: Vec<[f64; 2]>,
    pub(super) folded_raw: Vec<[f64; 2]>,
    pub(super) t_refl_init_damp_l: [f64; 64],
    pub(super) t_refl_init_damp_r: [f64; 64],
}

fn forward_d0_pss(
    params: &D0FrontParamsF64,
    u_in_1x: &[[f64; 2]],
    record: bool,
) -> (Vec<[f64; 2]>, D0FrontStateF64, Vec<D0FrontFrameTapeF64>) {
    let np = u_in_1x.len();
    if !params.active {
        let tapes = if record {
            u_in_1x
                .iter()
                .map(|&x_lr| D0FrontFrameTapeF64 {
                    x_lr,
                    ..D0FrontFrameTapeF64::default()
                })
                .collect()
        } else {
            Vec::new()
        };
        return (u_in_1x.to_vec(), D0FrontStateF64::default(), tapes);
    }
    let one_m_a = 1.0 - params.alpha;
    let mut env_0 = [0.0_f64; 4];
    for &x in u_in_1x {
        for k in 0..4 {
            let u = params.sense_in_l[k] * x[0] + params.sense_in_r[k] * x[1];
            env_0[k] = one_m_a * env_0[k] + params.alpha * u.abs();
        }
    }
    let mut st = D0FrontStateF64 {
        env_state: core::array::from_fn(|k| solve_linear_1pole_pss(one_m_a, np, env_0[k])),
    };
    let mut out = Vec::with_capacity(np);
    let mut tapes = if record {
        vec![D0FrontFrameTapeF64::default(); np]
    } else {
        Vec::new()
    };
    for t in 0..np {
        let tape_opt = if record { Some(&mut tapes[t]) } else { None };
        out.push(step_d0_front_forward_f64(
            params, u_in_1x[t], &mut st, tape_opt,
        ));
    }
    (out, st, tapes)
}

fn forward_pooled_p_lti_pss(
    params: &PooledPParamsF64,
    u_subs: &[[f64; 2]],
    record: bool,
) -> (Vec<[[f64; 4]; 2]>, PooledPStateF64, Vec<PooledPSubRec>) {
    let mp = u_subs.len();
    if !params.active {
        return (
            vec![[[0.0; 4]; 2]; mp],
            params.initial_state(),
            if record {
                vec![PooledPSubRec::default(); mp]
            } else {
                Vec::new()
            },
        );
    }
    let mut st = params.initial_state();
    // 1. T1 5 Hz DC blocker exact PSS.
    let mut dc_y0 = [0.0_f64; 2];
    let mut prev_x = u_subs[mp - 1];
    for &u in u_subs {
        for ch in 0..2 {
            dc_y0[ch] = params.dc_gain * (u[ch] - prev_x[ch]) + params.dc_pole * dc_y0[ch];
        }
        prev_x = u;
    }
    st.dc_prev_x = u_subs[mp - 1];
    st.dc_prev_y = [
        solve_linear_1pole_pss(params.dc_pole, mp, dc_y0[0]),
        solve_linear_1pole_pss(params.dc_pole, mp, dc_y0[1]),
    ];

    // 2. 6-stage H1 Hilbert allpass lattice exact PSS stage-by-stage.
    let mut v_seq = vec![[0.0_f64; 4]; mp];
    let mut dc_st = st.dc_prev_y;
    let mut px = st.dc_prev_x;
    for (m, &u) in u_subs.iter().enumerate() {
        let mut dc_lr = [0.0_f64; 2];
        for ch in 0..2 {
            let y = params.dc_gain * (u[ch] - px[ch]) + params.dc_pole * dc_st[ch];
            px[ch] = u[ch];
            dc_st[ch] = y;
            dc_lr[ch] = y;
        }
        v_seq[m] = [dc_lr[0], dc_lr[0], dc_lr[1], dc_lr[1]];
    }
    for stage in 0..HILBERT_H1_STAGES {
        let a = [
            params.alpha_i[stage],
            params.alpha_q[stage],
            params.alpha_i[stage],
            params.alpha_q[stage],
        ];
        for k in 0..4 {
            let (mut s0, mut s1) = (0.0_f64, 0.0_f64);
            for v in &v_seq {
                let y = a[k] * v[k] + s1;
                s1 = s0;
                s0 = a[k] * y - v[k];
            }
            let mono = mat2_pow([[0.0, a[k]], [1.0, 0.0]], mp);
            let s_pss = solve_linear_2x2_pss(mono, [s0, s1]);
            st.h1_s0[stage][k] = s_pss[0];
            st.h1_s1[stage][k] = s_pss[1];
            let (mut c0, mut c1) = (s_pss[0], s_pss[1]);
            for v in &mut v_seq {
                let y = a[k] * v[k] + c1;
                c1 = c0;
                c0 = a[k] * y - v[k];
                v[k] = y;
            }
        }
    }
    st.h1_q_prev = [v_seq[mp - 1][1], v_seq[mp - 1][3]];

    // Step once with PooledPStateF64::step_forward_sub from exact PSS initial state to produce
    // 0-ULP identical carriers and PooledPSubRec tapes.
    let mut run_st = st;
    let mut p_car = Vec::with_capacity(mp);
    let mut recs = if record {
        Vec::with_capacity(mp)
    } else {
        Vec::new()
    };
    for &u in u_subs {
        let (car, _, rec) = run_st.step_forward_sub(params, u);
        p_car.push(car);
        if record {
            recs.push(rec);
        }
    }
    (p_car, run_st, recs)
}

struct TReflPssForwardOut {
    u_pdc: Vec<[f64; 2]>,
    refl_acc: Vec<[f64; 2]>,
    t_state: TReflStateF64,
    init_damp_l: [f64; 64],
    init_damp_r: [f64; 64],
}

fn forward_t_refl_pss(
    bank: &HydratedReflBankF64,
    u_in_1x: &[[f64; 2]],
    pdc_samples: usize,
    y_strips: &[[f64; 2]],
) -> TReflPssForwardOut {
    let np = u_in_1x.len();
    let pdc_c = pdc_samples.min(U1X_RING_CAP - 1);
    let mut u_pdc = vec![[0.0_f64; 2]; np];
    for t in 0..np {
        u_pdc[t] = u_in_1x[(t + np - (pdc_c % np)) % np];
    }

    let mut t_state = TReflStateF64::default();
    let mut init_damp_l = [0.0_f64; 64];
    let mut init_damp_r = [0.0_f64; 64];
    let active = bank.as_slice();
    for ht in active {
        if !ht.damped {
            continue;
        }
        let d = ht.d_int;
        let one_m_p = 1.0 - ht.p;
        let (mut dl, mut dr) = (0.0_f64, 0.0_f64);
        for t in 0..np {
            let i_m1 = (t + np - ((d - 1) % np)) % np;
            let i_0 = (t + np - (d % np)) % np;
            let i_1 = (t + np - ((d + 1) % np)) % np;
            let i_2 = (t + np - ((d + 2) % np)) % np;
            let raw_l = ht.w[0] * y_strips[i_m1][0]
                + ht.w[1] * y_strips[i_0][0]
                + ht.w[2] * y_strips[i_1][0]
                + ht.w[3] * y_strips[i_2][0];
            let raw_r = ht.w[0] * y_strips[i_m1][1]
                + ht.w[1] * y_strips[i_0][1]
                + ht.w[2] * y_strips[i_1][1]
                + ht.w[3] * y_strips[i_2][1];
            dl = one_m_p * raw_l + ht.p * dl;
            dr = one_m_p * raw_r + ht.p * dr;
        }
        init_damp_l[ht.idx] = solve_linear_1pole_pss(ht.p, np, dl);
        init_damp_r[ht.idx] = solve_linear_1pole_pss(ht.p, np, dr);
    }

    t_state.damp_state_l = init_damp_l;
    t_state.damp_state_r = init_damp_r;
    let mut refl_acc = vec![[0.0_f64; 2]; np];
    for t in 0..np {
        let mut acc = [0.0_f64; 2];
        for ht in active {
            let d = ht.d_int;
            let i_m1 = (t + np - ((d - 1) % np)) % np;
            let i_0 = (t + np - (d % np)) % np;
            let i_1 = (t + np - ((d + 1) % np)) % np;
            let i_2 = (t + np - ((d + 2) % np)) % np;
            let raw_l = ht.w[0] * y_strips[i_m1][0]
                + ht.w[1] * y_strips[i_0][0]
                + ht.w[2] * y_strips[i_1][0]
                + ht.w[3] * y_strips[i_2][0];
            let raw_r = ht.w[0] * y_strips[i_m1][1]
                + ht.w[1] * y_strips[i_0][1]
                + ht.w[2] * y_strips[i_1][1]
                + ht.w[3] * y_strips[i_2][1];
            let (yl, yr) = if ht.damped {
                let one_m_p = 1.0 - ht.p;
                let nl = one_m_p * raw_l + ht.p * t_state.damp_state_l[ht.idx];
                let nr = one_m_p * raw_r + ht.p * t_state.damp_state_r[ht.idx];
                t_state.damp_state_l[ht.idx] = nl;
                t_state.damp_state_r[ht.idx] = nr;
                (nl, nr)
            } else {
                (raw_l, raw_r)
            };
            acc[0] += ht.gain_l * yl;
            acc[1] += ht.gain_r * yr;
        }
        refl_acc[t] = acc;
    }

    // Populate circular rings so stepping from `t_state` matches the PSS orbit at 0-ULP.
    for h in 0..U1X_RING_CAP {
        let src_t = (np - 1 - (h % np)) % np;
        let idx = (U1X_RING_CAP - 1 - h) & (U1X_RING_CAP - 1);
        t_state.u_1x_ring_l[idx] = u_in_1x[src_t][0];
        t_state.u_1x_ring_r[idx] = u_in_1x[src_t][1];
    }
    t_state.u_1x_pos = 0;
    for h in 0..Y_STRIPS_RING_CAP {
        let src_t = (np - 1 - (h % np)) % np;
        let idx = (Y_STRIPS_RING_CAP - 1 - h) & (Y_STRIPS_RING_CAP - 1);
        t_state.y_strips_ring_l[idx] = y_strips[src_t][0];
        t_state.y_strips_ring_r[idx] = y_strips[src_t][1];
    }
    t_state.y_strips_pos = 0;

    TReflPssForwardOut {
        u_pdc,
        refl_acc,
        t_state,
        init_damp_l,
        init_damp_r,
    }
}

pub(super) fn eval_v5_model_pss_period_core(
    model: &SonaV5ModelF64,
    in_l_p: &[f64],
    in_r_p: &[f64],
    cfg: &SonaV5EvalConfig,
    plan: &ResolvedEvalPlan,
    record: bool,
) -> (Vec<[f64; 2]>, SonaV5EvalState, Option<ModelPssPeriodTrace>) {
    let np = in_l_p.len();
    let mp = np * plan.m_core;
    let u_in_1x: Vec<[f64; 2]> = (0..np)
        .map(|t| {
            [
                in_l_p[t],
                if plan.single_input {
                    in_l_p[t]
                } else {
                    in_r_p[t]
                },
            ]
        })
        .collect();

    // 1. Front-end D_0 exact PSS.
    let (u_front, d0_state, d0_tapes) = forward_d0_pss(&plan.d0_params, &u_in_1x, record);

    // 2. Circular HB31_LIVE upsampler (when m_core == 2).
    let mut hb31_up = Hb31UpStateF64::default();
    let mut u_subs = vec![[0.0_f64; 2]; mp];
    if plan.m_core == 2 {
        for k in 0..HB31_HIST_LEN {
            hb31_up.hist[k] = u_front[(np - 1 - (k % np)) % np];
        }
        for (t, &uf) in u_front.iter().enumerate() {
            let subs = hb31_up.step_stereo(uf);
            u_subs[2 * t] = subs[0];
            u_subs[2 * t + 1] = subs[1];
        }
    } else {
        u_subs.copy_from_slice(&u_front);
    }

    // 3. PooledBusP LTI exact PSS.
    let (p_car, pooled_p_state, p_recs) = forward_pooled_p_lti_pss(&plan.p_params, &u_subs, record);

    // 4. Strip-Highway tiers 0..=max_tier_idx exact PSS.
    let mut eval_state = SonaV5EvalState {
        d0_front: d0_state,
        hb31_up,
        pooled_p: pooled_p_state,
        ..SonaV5EvalState::default()
    };
    let mut cum_subs = vec![[0.0_f64; 2]; mp];
    let mut strip_tapes = if record {
        Vec::with_capacity(plan.active_strips)
    } else {
        Vec::new()
    };

    for ti in 0..=plan.max_tier_idx {
        let hwy: Vec<StripHighwayInF64> = (0..mp)
            .map(|m| StripHighwayInF64 {
                u_in: u_subs[m],
                s_core_lt: if ti == 0 { [0.0; 2] } else { cum_subs[m] },
                v_t: [0.0; 2],
            })
            .collect();
        let rng = tier_strip_range_by_idx(ti);
        let mut tier_outs: Vec<Vec<[f64; 2]>> = Vec::with_capacity(rng.len());
        for s in rng.clone() {
            let out = eval_strip_pss_forward_f64(
                &model.strips[s],
                cfg.g_strip[s],
                &hwy,
                &p_car,
                plan.f_s_core,
                plan.mono_4lane,
                record,
            );
            eval_state.strips[s] = out.pss_state;
            tier_outs.push(out.out_lr);
            if record {
                strip_tapes.push(out.tape.expect("strip PSS tape recorded"));
            }
        }
        for m in 0..mp {
            let delta = match tier_outs.len() {
                1 => tier_outs[0][m],
                2 => [
                    tier_outs[0][m][0] + tier_outs[1][m][0],
                    tier_outs[0][m][1] + tier_outs[1][m][1],
                ],
                _ => [
                    (tier_outs[0][m][0] + tier_outs[1][m][0])
                        + (tier_outs[2][m][0] + tier_outs[3][m][0]),
                    (tier_outs[0][m][1] + tier_outs[1][m][1])
                        + (tier_outs[2][m][1] + tier_outs[3][m][1]),
                ],
            };
            cum_subs[m] = if ti == 0 {
                delta
            } else {
                [cum_subs[m][0] + delta[0], cum_subs[m][1] + delta[1]]
            };
        }
    }

    // 5. Circular DECIM47_LIVE / SHARP3 downsampler.
    let mut y_strips = vec![[0.0_f64; 2]; np];
    if plan.m_core == 2 {
        let mut dn = Hb31DownStateF64::default();
        for k in 0..DECIM47_HIST_LEN {
            let src_t = (np - 1 - (k % np)) % np;
            dn.even_hist[k] = cum_subs[2 * src_t];
            dn.odd_delay[k] = cum_subs[2 * src_t + 1];
        }
        for t in 0..np {
            y_strips[t] =
                dn.step_stereo_with_table(cum_subs[2 * t], cum_subs[2 * t + 1], plan.decim47_table);
        }
        eval_state.hb31_dn = dn;
    } else {
        let mut sh = Sharp3StateF64::default();
        sh.hist[0] = cum_subs[np - 1];
        sh.hist[1] = cum_subs[(np + np - 2) % np];
        for t in 0..np {
            y_strips[t] = sh.step_stereo(cum_subs[t], plan.sharp3_table);
        }
        eval_state.sharp3 = sh;
    }

    // 6. Circular u_pdc & T_refl exact PSS + post-sum.
    let TReflPssForwardOut {
        u_pdc,
        refl_acc,
        t_state: t_refl_state,
        init_damp_l: init_dl,
        init_damp_r: init_dr,
    } = forward_t_refl_pss(&plan.hydrated_t_refl, &u_in_1x, plan.pdc_samples, &y_strips);
    eval_state.t_refl = t_refl_state;

    let mut out_1p = vec![[0.0_f64; 2]; np];
    let mut post_pre_s31 = if record {
        vec![[0.0; 2]; np]
    } else {
        Vec::new()
    };
    let mut folded_raw = if record {
        vec![[0.0; 2]; np]
    } else {
        Vec::new()
    };
    for t in 0..np {
        let sum = [
            y_strips[t][0] + cfg.t_refl_gain * refl_acc[t][0] + model.g_di_lr[0] * u_pdc[t][0],
            y_strips[t][1] + cfg.t_refl_gain * refl_acc[t][1] + model.g_di_lr[1] * u_pdc[t][1],
        ];
        let sl = cfg.slot31_lr[0] * sum[0];
        let sr = cfg.slot31_lr[1] * sum[1];
        let fold = if plan.mono_out {
            let mid = 0.5 * (sl + sr);
            [mid, mid]
        } else {
            [sl, sr]
        };
        if record {
            post_pre_s31[t] = sum;
            folded_raw[t] = fold;
        }
        out_1p[t] = [fold[0] * plan.eff_trim, fold[1] * plan.eff_trim];
    }

    let trace = record.then_some(ModelPssPeriodTrace {
        d0_tapes,
        p_recs,
        strip_tapes,
        y_strips,
        u_pdc,
        refl_acc,
        post_pre_s31,
        folded_raw,
        t_refl_init_damp_l: init_dl,
        t_refl_init_damp_r: init_dr,
    });
    (out_1p, eval_state, trace)
}

/// Computes the exact analytical `PSS` initial [`SonaV5EvalState`] for `model` on an eligible
/// periodic slice (`Returns Ok(None)` if the periodicity guard rejects PSS).
pub fn compute_v5_model_pss_initial_state(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    cfg: &SonaV5EvalConfig,
    period_frames: usize,
) -> Result<Option<SonaV5EvalState>, TrainError> {
    if in_l.len() != in_r.len() {
        return Err(TrainError::InvalidDimensions {
            context: "compute_v5_model_pss_initial_state",
            expected: in_l.len(),
            actual: in_r.len(),
        });
    }
    let Some((np, _)) =
        check_pss_periodicity_guard(model, in_l, in_r, cfg, period_frames).eligible_periods()
    else {
        return Ok(None);
    };
    let plan = ResolvedEvalPlan::build(model, cfg, &in_l[..np], &in_r[..np]);
    let (_, st, _) =
        eval_v5_model_pss_period_core(model, &in_l[..np], &in_r[..np], cfg, &plan, false);
    Ok(Some(st))
}

/// Evaluates [`SonaV5ModelF64`] forward over `N = k * N_p` frames at exact analytical Periodic
/// Steady-State (`PSS`), falling back cleanly to [`eval_v5_model_forward`] whenever the
/// periodicity guard rejects `PSS`.
pub fn eval_v5_model_pss_forward(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    cfg: &SonaV5EvalConfig,
    period_frames: usize,
) -> Result<SonaV5ForwardOutput, TrainError> {
    if in_l.len() != in_r.len() {
        return Err(TrainError::InvalidDimensions {
            context: "eval_v5_model_pss_forward",
            expected: in_l.len(),
            actual: in_r.len(),
        });
    }
    let Some((np, num_periods)) =
        check_pss_periodicity_guard(model, in_l, in_r, cfg, period_frames).eligible_periods()
    else {
        let mut fallback_cfg = *cfg;
        fallback_cfg.pss_period_frames = None;
        return eval_v5_model_forward(model, in_l, in_r, &fallback_cfg);
    };
    let plan = ResolvedEvalPlan::build(model, cfg, &in_l[..np], &in_r[..np]);
    let (out_1p, final_state, _) =
        eval_v5_model_pss_period_core(model, &in_l[..np], &in_r[..np], cfg, &plan, false);
    let n = np * num_periods;
    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];
    for r in 0..num_periods {
        let base = r * np;
        for t in 0..np {
            out_l[base + t] = out_1p[t][0];
            out_r[base + t] = out_1p[t][1];
        }
    }
    Ok(SonaV5ForwardOutput {
        out_l,
        out_r,
        final_state,
        used_mono_4lane: plan.mono_4lane,
    })
}
