//! Cached lower-tier (`< t`) Strip-Highway replay for time-varying `3 kHz` `MODE_A_SWEEP`
//! control trajectories under row-partitioned upper-tier `ControlBusV5Wire` training
//! (`t in {Full, Pro, Ultra}`, `freeze_shared_trunk == true`; `ADR-0030`,
//! `ref[train.pipeline.isomorphism-parity]`, `ref[train.pipeline.control-projection-fit]`).

mod bptt;

pub use bptt::eval_v5_gra_3khz_trajectory_uatt_and_grads_cached;

use dnam_vm::Tier;
use dnam_vm::control::bus::dispatch::MICRO_RAMP_FRAMES;
use dnam_vm::control::gra::{GRA_MAX_XI, GRA_OUT_DELTA_DIM};

use crate::error::TrainError;
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::eval::chunked::tier_strip_range_by_idx;
use crate::solver::eval::d0_front_bptt::{D0FrontStateF64, step_d0_front_forward_f64};
use crate::solver::eval::hb31::{Hb31DownStateF64, Hb31UpStateF64, Sharp3StateF64};
use crate::solver::eval::lower_cache::LowerTierStripCache;
use crate::solver::eval::lower_cache::replay_bptt::{
    CachedChunkCheckpoint, step_cached_frame_forward,
};
use crate::solver::eval::strip_bptt::{StripHighwayInF64, StripStateF64, step_strip_forward_f64};
use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::op_t_quad::bank::step_op_t_bank_highway_frame_fwd;
use crate::solver::pooled::op_t_quad::forward::{OpTQuadStepState, OpTTopRead};

use super::super::GraParamsF64;
use super::super::ctrl_latch::{apply_gra_81_ctrl_latch_into, build_3khz_microchunk_schedule_81};
use super::super::forward_bwd::eval_gra_static_forward_f64;
use super::eval_v5_gra_3khz_trajectory_forward;
use super::plan_cache::TrajectoryPlanCache;

#[inline]
const fn predecessor_tier(tier: Tier) -> Option<Tier> {
    match tier {
        Tier::Lite => None,
        Tier::Full => Some(Tier::Lite),
        Tier::Pro => Some(Tier::Full),
        Tier::Ultra => Some(Tier::Pro),
    }
}

/// Precomputed frozen lower-tier (`< t`) Strip-Highway trajectory along a `3 kHz` `MODE_A_SWEEP`
/// stem when the shared `GRA` trunk and lower-tier output rows are frozen (`t >= 1`).
#[derive(Clone, Debug)]
pub struct LowerTierTrajectoryCache {
    pub(super) inner: LowerTierStripCache,
    inputs_equal: bool,
    snap_initial_tick: bool,
    tick_count: usize,
}

impl LowerTierTrajectoryCache {
    /// Precomputes the frozen lower-tier (`< base_cfg.tier`) trajectory across all `4`-frame
    /// micro-ramped ticks of `xi_ticks` under `(locked_base, frozen_gra)`.
    ///
    /// Returns `Ok(None)` when `base_cfg.tier == Tier::Lite` or when cross-tier sum-bus feedback
    /// (`alpha_sum_fb != 0` into a `v_T`-reading lower strip) precludes exact stop-gradient caching.
    pub fn build(
        locked_base: &SonaV5ModelF64,
        frozen_gra: &GraParamsF64,
        xi_ticks: &[[f64; GRA_MAX_XI]],
        in_l: &[f64],
        in_r: &[f64],
        base_cfg: &SonaV5EvalConfig,
        snap_initial_tick: bool,
    ) -> Result<Option<Self>, TrainError> {
        let Some(prev_tier) = predecessor_tier(base_cfg.tier) else {
            return Ok(None);
        };
        let n = in_l.len();
        if in_r.len() != n {
            return Err(TrainError::InvalidDimensions {
                context: "LowerTierTrajectoryCache::build",
                expected: n,
                actual: in_r.len(),
            });
        }
        if n == 0 {
            return Ok(None);
        }

        let inputs_equal = in_l == in_r;
        let tier_mono_ok =
            base_cfg.allow_mono_4lane && locked_base.is_mono_4lane_eligible(base_cfg.tier);
        let prev_cfg = SonaV5EvalConfig {
            tier: prev_tier,
            allow_mono_4lane: tier_mono_ok,
            ..*base_cfg
        };
        let sr = prev_cfg.sample_rate_hz.max(44_100.0);
        let lower_strips = SonaV5ModelF64::tier_strip_count(prev_tier);
        let max_lt_idx = prev_tier.index();
        let active_quads_target = SonaV5ModelF64::tier_transport_quad_count(base_cfg.tier);
        let any_alpha_fb = locked_base.transport_quads[..active_quads_target]
            .iter()
            .any(|q| q.alpha_sum_fb != 0.0);
        if any_alpha_fb && (0..lower_strips).any(|s| locked_base.strips[s].has_vt_return()) {
            return Ok(None);
        }

        let tick_targets: Vec<[f64; GRA_OUT_DELTA_DIM]> = xi_ticks
            .iter()
            .map(|xi| eval_gra_static_forward_f64(frozen_gra, xi).1)
            .collect();
        let micro_sched = build_3khz_microchunk_schedule_81(
            &tick_targets,
            n,
            prev_cfg.sample_rate_hz,
            snap_initial_tick,
        );
        let micro = MICRO_RAMP_FRAMES as usize;

        let mut plan_cache = TrajectoryPlanCache::new(inputs_equal);
        let mut eff_model = locked_base.clone();
        let mut eff_cfg = prev_cfg;
        let init_gra = micro_sched
            .first()
            .copied()
            .unwrap_or([0.0; GRA_OUT_DELTA_DIM]);
        if !micro_sched.is_empty() {
            apply_gra_81_ctrl_latch_into(
                locked_base,
                &prev_cfg,
                &init_gra,
                &mut eff_model,
                &mut eff_cfg,
            );
        }
        let first_idx = plan_cache.resolve_index(locked_base, &eff_model, &eff_cfg, &init_gra);
        let first_m_core = plan_cache.get(first_idx).m_core;
        let first_single_input = plan_cache.get(first_idx).single_input;

        let mut d0_front = D0FrontStateF64::default();
        let mut q_pre_held = [0.0_f64; 2];
        let mut hb31_up = Hb31UpStateF64::default();
        let mut vt_up = [Hb31UpStateF64::default(); 4];
        let mut pooled_p = plan_cache.get(first_idx).p_params.initial_state();
        let mut strip_states = vec![StripStateF64::default(); lower_strips];
        let mut hb31_dn = Hb31DownStateF64::default();
        let mut sharp3 = Sharp3StateF64::default();
        let mut prefix_dn = [Hb31DownStateF64::default(); 3];
        let mut prefix_sharp3 = [Sharp3StateF64::default(); 3];
        let mut op_t_fwd = plan_cache
            .get(first_idx)
            .init_op_t_bank(&eff_model, n, sr, false);

        let mut u_in_1x = vec![[0.0_f64; 2]; n];
        let mut u_front_1x = vec![[0.0_f64; 2]; n];
        let mut p_car_subs = vec![[[[0.0_f64; 4]; 2]; 2]; n];
        let mut u_strip_subs = vec![[[0.0_f64; 2]; 2]; n];
        let mut s_core_lt_subs = vec![[[0.0_f64; 2]; 2]; n];
        let mut y_strips_lt_1x = vec![[0.0_f64; 2]; n];
        let mut prefix_subs_lt = vec![[[[0.0_f64; 2]; 2]; 3]; n];
        let mut causal_prefixes_lt_1x = vec![[[0.0_f64; 2]; 3]; n];

        for (m, gra_m) in micro_sched.iter().enumerate() {
            let start = m * micro;
            let end = (start + micro).min(n);
            if m > 0 {
                apply_gra_81_ctrl_latch_into(
                    locked_base,
                    &prev_cfg,
                    gra_m,
                    &mut eff_model,
                    &mut eff_cfg,
                );
            }
            let p_idx = plan_cache.resolve_index(locked_base, &eff_model, &eff_cfg, gra_m);
            let plan = plan_cache.get(p_idx);
            for t in start..end {
                let u_in = [in_l[t], if plan.single_input { in_l[t] } else { in_r[t] }];
                u_in_1x[t] = u_in;

                let tops: [Option<OpTTopRead>; 4] = core::array::from_fn(|q| {
                    op_t_fwd[q]
                        .as_ref()
                        .map(OpTQuadStepState::step_top_of_frame_read)
                });
                let mut vt_1x = [[0.0_f64; 2]; 4];
                if plan.max_vt_q > 0 && plan.op_t_gain != 0.0 {
                    let mut cum_vt = [0.0_f64; 2];
                    for q in 0..plan.max_vt_q {
                        if plan.cb_masks[q] != 0
                            && let Some(top) = tops[q].as_ref()
                        {
                            for k in 0..4 {
                                let v = top.cb_v_read[k];
                                let w = eff_model.temporal_route.opt_to_lr[q * 4 + k];
                                cum_vt[0] += v * w[0];
                                cum_vt[1] += v * w[1];
                            }
                        }
                        vt_1x[q] = [plan.op_t_gain * cum_vt[0], plan.op_t_gain * cum_vt[1]];
                    }
                }

                let u_d0 = step_d0_front_forward_f64(&plan.d0_params, u_in, &mut d0_front, None);
                let u_front = if plan.q_pre_mix > 0.0 {
                    let mut q_out = u_d0;
                    for ch in 0..2 {
                        q_out[ch] = plan
                            .q_resolved
                            .step_forward_frame(t, u_d0[ch], &mut q_pre_held[ch])
                            .0;
                    }
                    [
                        u_d0[0] + plan.q_pre_mix * (q_out[0] - u_d0[0]),
                        u_d0[1] + plan.q_pre_mix * (q_out[1] - u_d0[1]),
                    ]
                } else {
                    u_d0
                };
                u_front_1x[t] = u_front;

                let u_subs = if plan.m_core == 2 {
                    hb31_up.step_stereo(u_front)
                } else {
                    [u_front, [0.0; 2]]
                };
                let mut vt_subs = [[[0.0_f64; 2]; 2]; 4];
                for ti in 0..=max_lt_idx {
                    if (plan.vt_tier_active_mask & (1_u8 << ti)) != 0 {
                        vt_subs[ti] = if plan.m_core == 2 {
                            vt_up[ti].step_stereo(vt_1x[ti])
                        } else {
                            [vt_1x[ti], [0.0; 2]]
                        };
                    }
                }

                let mut y_lt_subs = [[0.0_f64; 2]; 2];
                let mut pref_subs = [[[0.0_f64; 2]; 2]; 3];
                for sub in 0..plan.m_core {
                    let (p_car, sub_inj, _) =
                        pooled_p.step_forward_sub(&plan.p_params, u_subs[sub]);
                    let u_strip = [u_subs[sub][0] + sub_inj[0], u_subs[sub][1] + sub_inj[1]];
                    p_car_subs[t][sub] = p_car;
                    u_strip_subs[t][sub] = u_strip;

                    let mut cum = [0.0_f64; 2];
                    for ti in 0..=max_lt_idx {
                        let s_core_lt = if ti == 0 { [0.0; 2] } else { cum };
                        let hwy_in = StripHighwayInF64 {
                            u_in: u_strip,
                            s_core_lt,
                            v_t: vt_subs[ti][sub],
                        };
                        let rng = tier_strip_range_by_idx(ti);
                        let mut st_outs = [[0.0_f64; 2]; 4];
                        for (local_k, s) in rng.clone().enumerate() {
                            st_outs[local_k] = step_strip_forward_f64(
                                &eff_model.strips[s],
                                eff_cfg.g_strip[s],
                                hwy_in,
                                p_car,
                                plan.f_s_core,
                                plan.mono_4lane,
                                &mut strip_states[s],
                                None,
                            )
                            .out_lr;
                        }
                        let delta = match rng.len() {
                            1 => st_outs[0],
                            2 => [st_outs[0][0] + st_outs[1][0], st_outs[0][1] + st_outs[1][1]],
                            _ => [
                                (st_outs[0][0] + st_outs[1][0]) + (st_outs[2][0] + st_outs[3][0]),
                                (st_outs[0][1] + st_outs[1][1]) + (st_outs[2][1] + st_outs[3][1]),
                            ],
                        };
                        cum = if ti == 0 {
                            delta
                        } else {
                            [cum[0] + delta[0], cum[1] + delta[1]]
                        };
                        if ti < 3 {
                            pref_subs[ti][sub] = cum;
                        }
                    }
                    y_lt_subs[sub] = cum;
                }
                s_core_lt_subs[t] = y_lt_subs;
                prefix_subs_lt[t] = pref_subs;

                let y_strips_lt = if plan.m_core == 2 {
                    hb31_dn.step_stereo_with_table(y_lt_subs[0], y_lt_subs[1], plan.decim47_table)
                } else {
                    sharp3.step_stereo(y_lt_subs[0], plan.sharp3_table)
                };
                y_strips_lt_1x[t] = y_strips_lt;

                let mut c_pref = [[0.0_f64; 2]; 3];
                for q in 0..=max_lt_idx.min(2) {
                    c_pref[q] = if plan.m_core == 2 {
                        prefix_dn[q].step_stereo_with_table(
                            pref_subs[q][0],
                            pref_subs[q][1],
                            plan.decim47_table,
                        )
                    } else {
                        prefix_sharp3[q].step_stereo(pref_subs[q][0], plan.sharp3_table)
                    };
                }
                causal_prefixes_lt_1x[t] = c_pref;

                let mut masked_pref = [[0.0_f64; 2]; 3];
                for q in 0..3 {
                    if (plan.prefix_decim_mask & (1_u8 << q)) != 0 {
                        masked_pref[q] = c_pref[q];
                    }
                }
                let _ = step_op_t_bank_highway_frame_fwd(
                    &mut op_t_fwd,
                    &tops,
                    plan.active_quads,
                    plan.quad_vt_causal_mask,
                    y_strips_lt,
                    &masked_pref,
                    u_front,
                    plan.quad_uin_send,
                );
            }
        }

        Ok(Some(Self {
            inner: LowerTierStripCache {
                tier: base_cfg.tier,
                prev_tier,
                num_frames: n,
                m_core: first_m_core,
                sample_rate_hz: sr,
                locked_g_strip: base_cfg.g_strip,
                single_input: first_single_input,
                lower_basis_dim: 0,
                u_in_1x,
                u_pdc_1x: Vec::new(),
                u_front_1x,
                p_car_subs,
                u_strip_subs,
                s_core_lt_subs,
                y_strips_lt_1x,
                prefix_subs_lt,
                causal_prefixes_lt_1x,
                phi_lt_cols_l: Vec::new(),
                phi_lt_cols_r: Vec::new(),
            },
            inputs_equal,
            snap_initial_tick,
            tick_count: xi_ticks.len(),
        }))
    }

    #[inline]
    pub(super) fn is_compatible(
        &self,
        base_model: &SonaV5ModelF64,
        base_cfg: &SonaV5EvalConfig,
        xi_ticks_len: usize,
        n: usize,
        inputs_equal: bool,
        snap_initial_tick: bool,
    ) -> bool {
        let lower_strips = SonaV5ModelF64::tier_strip_count(self.inner.prev_tier);
        let active_quads = SonaV5ModelF64::tier_transport_quad_count(base_cfg.tier);
        let any_alpha_fb = base_model.transport_quads[..active_quads]
            .iter()
            .any(|q| q.alpha_sum_fb != 0.0);
        let no_cross_fb =
            !any_alpha_fb || !(0..lower_strips).any(|s| base_model.strips[s].has_vt_return());
        no_cross_fb
            && base_cfg.tier == self.inner.tier
            && n == self.inner.num_frames
            && xi_ticks_len == self.tick_count
            && inputs_equal == self.inputs_equal
            && snap_initial_tick == self.snap_initial_tick
            && (base_cfg.sample_rate_hz.max(44_100.0) - self.inner.sample_rate_hz).abs() == 0.0
    }
}

/// Forward-only evaluation of a `3 kHz` `MODE_A_SWEEP` trajectory using an optional
/// [`LowerTierTrajectoryCache`] (`0-ULP` bit-identical to [`eval_v5_gra_3khz_trajectory_forward`]).
#[allow(clippy::too_many_arguments)]
pub fn eval_v5_gra_3khz_trajectory_forward_cached(
    base_model: &SonaV5ModelF64,
    gra: &GraParamsF64,
    xi_ticks: &[[f64; GRA_MAX_XI]],
    in_l: &[f64],
    in_r: &[f64],
    base_cfg: &SonaV5EvalConfig,
    snap_initial_tick: bool,
    lower_cache: Option<&LowerTierTrajectoryCache>,
) -> Result<(Vec<f64>, Vec<f64>), TrainError> {
    let n = in_l.len();
    if in_r.len() != n {
        return Err(TrainError::InvalidDimensions {
            context: "eval_v5_gra_3khz_trajectory_forward_cached",
            expected: n,
            actual: in_r.len(),
        });
    }
    let inputs_equal = in_l == in_r;
    let Some(cache) = lower_cache.filter(|c| {
        c.is_compatible(
            base_model,
            base_cfg,
            xi_ticks.len(),
            n,
            inputs_equal,
            snap_initial_tick,
        )
    }) else {
        return eval_v5_gra_3khz_trajectory_forward(
            base_model,
            gra,
            xi_ticks,
            in_l,
            in_r,
            base_cfg,
            snap_initial_tick,
        );
    };
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut plan_cache = TrajectoryPlanCache::new(inputs_equal);
    let tick_targets: Vec<[f64; GRA_OUT_DELTA_DIM]> = xi_ticks
        .iter()
        .map(|xi| eval_gra_static_forward_f64(gra, xi).1)
        .collect();
    let micro_sched = build_3khz_microchunk_schedule_81(
        &tick_targets,
        n,
        base_cfg.sample_rate_hz,
        snap_initial_tick,
    );
    let micro = MICRO_RAMP_FRAMES as usize;
    let mut eff_model = base_model.clone();
    let mut eff_cfg = *base_cfg;
    apply_gra_81_ctrl_latch_into(
        base_model,
        base_cfg,
        &micro_sched[0],
        &mut eff_model,
        &mut eff_cfg,
    );
    let mut plan_idx = plan_cache.resolve_index(base_model, &eff_model, &eff_cfg, &micro_sched[0]);
    let mut ckpt_state = CachedChunkCheckpoint::default();
    let mut op_t_fwd =
        plan_cache
            .get(plan_idx)
            .init_op_t_bank(&eff_model, n, cache.inner.sample_rate_hz, false);
    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];

    for (m, gra_m) in micro_sched.iter().enumerate() {
        let start = m * micro;
        let end = (start + micro).min(n);
        if m > 0 {
            apply_gra_81_ctrl_latch_into(base_model, base_cfg, gra_m, &mut eff_model, &mut eff_cfg);
            plan_idx = plan_cache.resolve_index(base_model, &eff_model, &eff_cfg, gra_m);
        }
        let plan = plan_cache.get(plan_idx);
        for t in start..end {
            let (y, _, _) = step_cached_frame_forward(
                t,
                &eff_model,
                &eff_cfg,
                plan,
                &cache.inner,
                &mut ckpt_state,
                &mut op_t_fwd,
                false,
            );
            out_l[t] = y[0];
            out_r[t] = y[1];
        }
    }
    Ok((out_l, out_r))
}
