//! Cached lower-tier Strip-Highway trajectory replay `(y_strips_<t, s_core_<t)` for incremental
//! tier optimization `VM_t(u, c; sg(Theta_<t^wire), STE(Theta_t))` (`t >= 1`, `Full..Ultra`),
//! exploiting tier-causal `v_T -> Strip s` (`Quad q <= t(s)`) and backward transitive
//! `quad_vt_causal_mask` so cached replay matches full uncached `VM_t` to **`0-ULP`** while
//! cumulative `y_strips_<=t = y_strips_<t^cached + Delta y_strips,t` drives post-strip `[16..64]`
//! `1x` `T` reflections and zero-reader post-strip `TransportQuad`s (`ADR-0030`,
//! `ref[train.pipeline.isomorphism-parity]`, `ref[train.pipeline.nested-varpro-schur]`).

mod basis_cached;
pub(crate) mod multi_rhs_bptt;
pub(crate) mod replay_bptt;

pub use basis_cached::extract_v5_basis_matrix_1x_cached;
pub(crate) use multi_rhs_bptt::{MultiRhsBpttStem, eval_v5_model_chunked_bptt_multi_rhs_cached};
pub use replay_bptt::{eval_v5_model_chunked_bptt_cached, eval_v5_model_forward_cached};

use dnam_kernels::SONA_V5_FEATURES_PER_STRIP;
use dnam_vm::Tier;

use crate::error::TrainError;
use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::op_t_quad::bank::step_op_t_bank_highway_frame_fwd;
use crate::solver::pooled::op_t_quad::forward::{OpTQuadStepState, OpTTopRead};
use crate::solver::varpro::{SONA_V5_G_DI_COL, strip_basis_col_offset, tier_basis_dim};

use super::SonaV5EvalConfig;
use super::chunked::{ResolvedEvalPlan, tier_strip_range_by_idx};
use super::d0_front_bptt::{D0FrontStateF64, step_d0_front_forward_f64};
use super::hb31::{Hb31DownStateF64, Hb31UpStateF64, Sharp3StateF64};
use super::strip_bptt::{
    StripFwdTapSink, StripHighwayInF64, StripReadoutTapsF64, StripStateF64,
    step_strip_forward_prepared_f64,
};
use super::t_refl_bptt::U1X_RING_CAP;

/// Frozen lower-tier (`< t`) Strip-Highway trajectory and `1x` basis column cache for incremental
/// tier `t in {Full, Pro, Ultra}` (`ADR-0030`, `ref[train.pipeline.isomorphism-parity]`).
#[derive(Clone, Debug)]
pub struct LowerTierStripCache {
    /// Target incremental tier `t` (`Full`, `Pro`, or `Ultra`).
    pub tier: Tier,
    /// Immediate predecessor tier `t - 1` (`Lite`, `Full`, or `Pro`).
    pub prev_tier: Tier,
    /// Host `1x` frame count `N`.
    pub num_frames: usize,
    /// Core oversampling factor (`1` or `2`) used when building the cache.
    pub m_core: usize,
    /// Host `1x` sample rate in Hz.
    pub sample_rate_hz: f64,
    /// Effective per-strip gains `g_strip[0..lower_strips]` locked in the cache.
    pub locked_g_strip: [f64; 8],
    /// Single-input flag of `locked_base`.
    pub single_input: bool,
    /// Frozen lower-tier basis column count (`[30, 58, 114]`).
    pub lower_basis_dim: usize,
    /// Per-frame effective `1x` input `[L, R]`.
    pub u_in_1x: Vec<[f64; 2]>,
    /// Per-frame PDC-delayed `1x` dry input `[L, R]` (`col = 28`).
    pub u_pdc_1x: Vec<[f64; 2]>,
    /// Per-frame post-`D_0` / post-`Q_pre` `1x` core feed `u_front[frame]`.
    pub u_front_1x: Vec<[f64; 2]>,
    /// Per-frame, per-subsample `Pooled P` 4-lane stereo carriers `[sub][ch][lane]`.
    pub p_car_subs: Vec<[[[f64; 4]; 2]; 2]>,
    /// Per-frame, per-subsample primary strip input `u_strip = u_subs + sub_inj` `[sub][ch]`.
    pub u_strip_subs: Vec<[[f64; 2]; 2]>,
    /// Per-frame, per-subsample cumulative lower-tier core highway sum `s_core_<t` `[sub][ch]`.
    pub s_core_lt_subs: Vec<[[f64; 2]; 2]>,
    /// Per-frame decimated `1x` lower-tier strip sum `y_strips_<t` `[L, R]`.
    pub y_strips_lt_1x: Vec<[f64; 2]>,
    /// Per-frame core-rate causal prefix sums `[ti][sub][ch]` for `ti in 0..3` (`ti < t`).
    pub prefix_subs_lt: Vec<[[[f64; 2]; 2]; 3]>,
    /// Per-frame decimated `1x` causal prefix sums `[ti][ch]` for `ti in 0..3` (`ti < t`).
    pub causal_prefixes_lt_1x: Vec<[[f64; 2]; 3]>,
    /// Cached lower-tier (`0..lower_basis_dim`, including `G_di`) `1x` Left basis columns.
    pub phi_lt_cols_l: Vec<f64>,
    /// Cached lower-tier (`0..lower_basis_dim`, including `G_di`) `1x` Right basis columns.
    pub phi_lt_cols_r: Vec<f64>,
}

#[inline]
const fn predecessor_tier(tier: Tier) -> Option<Tier> {
    match tier {
        Tier::Lite => None,
        Tier::Full => Some(Tier::Lite),
        Tier::Pro => Some(Tier::Full),
        Tier::Ultra => Some(Tier::Pro),
    }
}

impl LowerTierStripCache {
    /// Precomputes the frozen lower-tier (`< eval_cfg.tier`) Strip-Highway trajectory `(y_strips_<t,
    /// s_core_<t)` and locked `1x` basis columns `Phi_<t` (`0..tier_basis_dim(prev_tier)`).
    ///
    /// Returns `Ok(None)` when `eval_cfg.tier == Tier::Lite` (`t == 0` has no lower tier).
    pub fn build(
        locked_base: &SonaV5ModelF64,
        in_l: &[f64],
        in_r: &[f64],
        eval_cfg: &SonaV5EvalConfig,
    ) -> Result<Option<Self>, TrainError> {
        let Some(prev_tier) = predecessor_tier(eval_cfg.tier) else {
            return Ok(None);
        };
        if in_l.len() != in_r.len() {
            return Err(TrainError::InvalidDimensions {
                context: "LowerTierStripCache::build",
                expected: in_l.len(),
                actual: in_r.len(),
            });
        }
        let n = in_l.len();
        if n == 0 {
            return Err(TrainError::InvalidDimensions {
                context: "LowerTierStripCache::build: empty audio",
                expected: 1,
                actual: 0,
            });
        }
        if let Some(np) = eval_cfg.pss_period_frames
            && super::pss::check_pss_periodicity_guard(locked_base, in_l, in_r, eval_cfg, np)
                .is_eligible()
        {
            return Ok(None);
        }

        let prev_cfg = SonaV5EvalConfig {
            tier: prev_tier,
            ..*eval_cfg
        };
        let sr = prev_cfg.sample_rate_hz.max(44_100.0);
        let plan = ResolvedEvalPlan::build(locked_base, &prev_cfg, in_l, in_r);
        let lower_strips = plan.active_strips;
        let lower_basis_dim = tier_basis_dim(prev_tier);
        let max_lt_idx = prev_tier.index();

        let mut d0_front = D0FrontStateF64::default();
        let mut q_pre_held = [0.0_f64; 2];
        let mut hb31_up = Hb31UpStateF64::default();
        let mut vt_up = [Hb31UpStateF64::default(); 4];
        let mut pooled_p = plan.p_params.initial_state();
        let mut strip_states = vec![StripStateF64::default(); lower_strips];
        let mut hb31_dn = Hb31DownStateF64::default();
        let mut sharp3 = Sharp3StateF64::default();
        let mut prefix_dn = [Hb31DownStateF64::default(); 3];
        let mut prefix_sharp3 = [Sharp3StateF64::default(); 3];
        let mut op_t_fwd = plan.init_op_t_bank(locked_base, n, sr, false);

        let mut l2_delay = vec![[[[0.0_f64; 8]; 2]; 2]; lower_strips];
        let n_feat_lt = lower_strips * SONA_V5_FEATURES_PER_STRIP;
        let mut feat_dn = if plan.m_core == 2 {
            vec![Hb31DownStateF64::default(); n_feat_lt]
        } else {
            Vec::new()
        };
        let mut feat_sharp3 = if plan.m_core == 1 {
            vec![Sharp3StateF64::default(); n_feat_lt]
        } else {
            Vec::new()
        };
        let mut u_ring = [[0.0_f64; 2]; U1X_RING_CAP];
        let mut u_pos = 0_usize;

        let mut u_in_1x = vec![[0.0_f64; 2]; n];
        let mut u_pdc_1x = vec![[0.0_f64; 2]; n];
        let mut u_front_1x = vec![[0.0_f64; 2]; n];
        let mut p_car_subs = vec![[[[0.0_f64; 4]; 2]; 2]; n];
        let mut u_strip_subs = vec![[[0.0_f64; 2]; 2]; n];
        let mut s_core_lt_subs = vec![[[0.0_f64; 2]; 2]; n];
        let mut y_strips_lt_1x = vec![[0.0_f64; 2]; n];
        let mut prefix_subs_lt = vec![[[[0.0_f64; 2]; 2]; 3]; n];
        let mut causal_prefixes_lt_1x = vec![[[0.0_f64; 2]; 3]; n];
        let mut phi_lt_cols_l = vec![0.0_f64; lower_basis_dim * n];
        let mut phi_lt_cols_r = vec![0.0_f64; lower_basis_dim * n];

        let mut taps = StripReadoutTapsF64::default();
        let mut sub_feats = vec![[[[0.0_f64; 2]; SONA_V5_FEATURES_PER_STRIP]; 2]; lower_strips];

        for t in 0..n {
            let u_in = [in_l[t], if plan.single_input { in_l[t] } else { in_r[t] }];
            u_in_1x[t] = u_in;
            u_ring[u_pos] = u_in;
            let pdc_c = plan.pdc_samples.min(U1X_RING_CAP - 1);
            let u_pdc = u_ring[(u_pos + U1X_RING_CAP - pdc_c) & (U1X_RING_CAP - 1)];
            u_pos = (u_pos + 1) & (U1X_RING_CAP - 1);
            u_pdc_1x[t] = u_pdc;
            phi_lt_cols_l[SONA_V5_G_DI_COL * n + t] = u_pdc[0];
            phi_lt_cols_r[SONA_V5_G_DI_COL * n + t] =
                if plan.mono_4lane { u_pdc[0] } else { u_pdc[1] };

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
                            let w = locked_base.temporal_route.opt_to_lr[q * 4 + k];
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
                let (p_car, sub_inj, _) = pooled_p.step_forward_sub(&plan.p_params, u_subs[sub]);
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
                        let g_s = prev_cfg.g_strip[s].clamp(0.0, 4.0);
                        st_outs[local_k] = step_strip_forward_prepared_f64(
                            &locked_base.strips[s],
                            &plan.prepared_strips[s],
                            g_s,
                            hwy_in,
                            p_car,
                            plan.mono_4lane,
                            &mut strip_states[s],
                            None,
                            StripFwdTapSink::ReadoutTaps(&mut taps),
                        )
                        .out_lr;

                        let (l2_cur, post_cur) = taps.readout_28_taps_with_modal_gauge(
                            &locked_base.strips[s].post_s3_b_modal,
                        );
                        let d0 = l2_delay[s][0];
                        let d1 = l2_delay[s][1];
                        l2_delay[s][1] = d0;
                        l2_delay[s][0] = l2_cur;
                        for f in 0..8 {
                            let l2_al_l = 0.25 * ((l2_cur[0][f] + d1[0][f]) + 2.0 * d0[0][f]);
                            let l2_al_r = if plan.mono_4lane {
                                l2_al_l
                            } else {
                                0.25 * ((l2_cur[1][f] + d1[1][f]) + 2.0 * d0[1][f])
                            };
                            sub_feats[s][sub][f] = [g_s * l2_al_l, g_s * l2_al_r];
                        }
                        for f in 0..20 {
                            let pl = post_cur[0][f];
                            let pr = if plan.mono_4lane { pl } else { post_cur[1][f] };
                            sub_feats[s][sub][8 + f] = [g_s * pl, g_s * pr];
                        }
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

            for s in 0..lower_strips {
                let col_base = strip_basis_col_offset(s);
                let dn_base = s * SONA_V5_FEATURES_PER_STRIP;
                for f in 0..SONA_V5_FEATURES_PER_STRIP {
                    let val = if plan.m_core == 2 {
                        feat_dn[dn_base + f].step_stereo_with_table(
                            sub_feats[s][0][f],
                            sub_feats[s][1][f],
                            plan.decim47_table,
                        )
                    } else {
                        feat_sharp3[dn_base + f].step_stereo(sub_feats[s][0][f], plan.sharp3_table)
                    };
                    let col = col_base + f;
                    phi_lt_cols_l[col * n + t] = val[0];
                    phi_lt_cols_r[col * n + t] = val[1];
                }
            }
        }

        Ok(Some(Self {
            tier: eval_cfg.tier,
            prev_tier,
            num_frames: n,
            m_core: plan.m_core,
            sample_rate_hz: sr,
            locked_g_strip: eval_cfg.g_strip,
            single_input: plan.single_input,
            lower_basis_dim,
            u_in_1x,
            u_pdc_1x,
            u_front_1x,
            p_car_subs,
            u_strip_subs,
            s_core_lt_subs,
            y_strips_lt_1x,
            prefix_subs_lt,
            causal_prefixes_lt_1x,
            phi_lt_cols_l,
            phi_lt_cols_r,
        }))
    }

    #[inline]
    pub(super) fn is_compatible(
        &self,
        model: &SonaV5ModelF64,
        plan: &ResolvedEvalPlan,
        cfg: &SonaV5EvalConfig,
        n: usize,
    ) -> bool {
        let lower_strips = SonaV5ModelF64::tier_strip_count(self.prev_tier);
        let lower_vt_mask = (1_u8 << (self.prev_tier.index() + 1)) - 1;
        let no_cross_tier_fb = (plan.vt_tier_active_mask & lower_vt_mask) == 0
            || model.transport_quads[..plan.active_quads]
                .iter()
                .all(|q| q.alpha_sum_fb == 0.0);
        no_cross_tier_fb
            && cfg.tier == self.tier
            && n <= self.num_frames
            && plan.m_core == self.m_core
            && (cfg.sample_rate_hz.max(44_100.0) - self.sample_rate_hz).abs() == 0.0
            && plan.single_input == self.single_input
            && (0..lower_strips)
                .all(|s| cfg.g_strip[s].to_bits() == self.locked_g_strip[s].to_bits())
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::solver::booster::zero_init_additive_tier;
    use crate::solver::eval::{eval_v5_model_chunked_bptt, eval_v5_model_forward};
    use crate::solver::model::SparseErTapF64;
    use crate::solver::varpro::extract_v5_basis_matrix_1x;

    use super::*;

    #[test]
    fn test_cached_lower_tier_replay_0ulp_exact_across_full_pro_ultra_and_quad0_refinement() {
        let sr = 48_000.0;
        let n = 384;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.42 * (TAU * 195.0 * t).sin() + 0.27 * (TAU * 830.0 * t).cos()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.38 * (TAU * 245.0 * t).cos() - 0.24 * (TAU * 1_120.0 * t).sin()
            })
            .collect();
        let adj_l: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).cos() * 0.5).collect();
        let adj_r: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).sin() * -0.4).collect();

        let mut model = SonaV5ModelF64::new(sr);
        model.pooled_p.crossbar_op_gains = [0.25, 0.65];
        model.pooled_p.phasor_freq_hz = [1.5, 2.7, 0.0, 0.0];
        model.pooled_p.carrier_basis_w[0] = [0.4, 0.2, -0.15, 0.1];
        model.pooled_q.pre_mix = 0.2;
        model.pooled_q.gamma_bc = 0.5;
        model.pooled_q.zoh_rate_hz = 12_000.0;
        model.pooled_q.beta_q = 6.0;
        model.g_di_lr = [0.12, -0.09];

        // Quad 0 is a zero-reader post-strip echo quad (receiving cumulative y_strips_<=t), while
        // Quad 1 exports tier-causal v_T into Pro/Ultra strips (`q <= t(s)`).
        model.transport_quads[0].delay_samples = [18.5, 29.25, 41.75, 55.5];
        model.transport_quads[0].input_gains = [0.45, 0.35, 0.25, 0.20];
        model.transport_quads[0].wet_tap_l = [0.35, 0.25, 0.15, 0.10];
        model.transport_quads[0].wet_tap_r = [0.20, 0.30, 0.20, 0.15];
        model.transport_quads[0].g_loop = 0.42;

        model.transport_quads[1].delay_samples = [28.0, 34.5, 47.25, 61.0];
        model.transport_quads[1].input_gains = [0.40; 4];
        model.transport_quads[1].wet_tap_l = [0.15; 4];
        model.transport_quads[1].wet_tap_r = [0.15; 4];
        model.transport_quads[1].g_loop = 0.35;
        model.temporal_route.opt_to_lr[4] = [0.55, -0.35];
        model.temporal_route.opt_to_lr[5] = [-0.25, 0.45];

        for s in 0..8 {
            let sc = 1.0 + 0.14 * (s as f64);
            model.strips[s].w_in_mid = [0.50 / sc, -0.30, 0.25, 0.18];
            model.strips[s].w_in_side = [0.15, -0.12, 0.09, -0.06];
            if s >= 1 {
                model.strips[s].w_hwy_mid = [0.32, -0.22, 0.18, -0.14];
                model.strips[s].w_hwy_side = [-0.10, 0.13, -0.08, 0.07];
            }
            if s >= 2 {
                model.strips[s].w_vt_mid = [0.28, -0.19, 0.14, 0.11];
                model.strips[s].w_vt_side = [0.09, -0.11, 0.07, -0.05];
            }
            model.strips[s].stages_s[0].drive = [1.6 + 0.15 * (s as f64); 4];
            model.strips[s].stages_s[0].lin_mix = [0.25; 4];
            model.strips[s].w_ro_lr[0][0] = 0.24;
            model.strips[s].w_ro_lr[0][8] = 0.19;
            model.strips[s].w_ro_lr[0][16] = 0.31;
            model.strips[s].w_ro_lr[1][4] = -0.21;
            model.strips[s].w_ro_lr[1][17] = 0.27;
        }
        for r in 0..64 {
            model.t_reflections[r] = SparseErTapF64 {
                delay_samples_48k: 10.25 + 2.5 * (r as f64),
                gain_l: 0.04 * ((r as f64) * 0.7).sin(),
                gain_r: 0.04 * ((r as f64) * 0.9).cos(),
                damp_log2_fc_hz: if (r & 1) == 0 { 11.8 } else { 0.0 },
            };
        }

        for os in [1_u16, 2_u16] {
            for (prev_tier, tier) in [
                (Tier::Lite, Tier::Full),
                (Tier::Full, Tier::Pro),
                (Tier::Pro, Tier::Ultra),
            ] {
                let cfg = SonaV5EvalConfig {
                    tier,
                    sample_rate_hz: sr,
                    oversample_factor: os,
                    chunk_frames: 96,
                    ..SonaV5EvalConfig::default()
                };
                let cache = LowerTierStripCache::build(&model, &in_l, &in_r, &cfg)
                    .unwrap()
                    .expect("incremental tier cache");

                let mut zero_t = model.clone();
                zero_init_additive_tier(&mut zero_t, tier);
                let prev_fwd = eval_v5_model_forward(
                    &zero_t,
                    &in_l,
                    &in_r,
                    &SonaV5EvalConfig {
                        tier: prev_tier,
                        ..cfg
                    },
                )
                .unwrap();
                let step0_cached =
                    eval_v5_model_forward_cached(&zero_t, &in_l, &in_r, &cfg, Some(&cache))
                        .unwrap();
                for i in 0..n {
                    assert_eq!(step0_cached.out_l[i].to_bits(), prev_fwd.out_l[i].to_bits());
                    assert_eq!(step0_cached.out_r[i].to_bits(), prev_fwd.out_r[i].to_bits());
                }

                let fwd_full = eval_v5_model_forward(&model, &in_l, &in_r, &cfg).unwrap();
                let fwd_cached =
                    eval_v5_model_forward_cached(&model, &in_l, &in_r, &cfg, Some(&cache)).unwrap();
                for i in 0..n {
                    assert_eq!(fwd_cached.out_l[i].to_bits(), fwd_full.out_l[i].to_bits());
                    assert_eq!(fwd_cached.out_r[i].to_bits(), fwd_full.out_r[i].to_bits());
                }

                let bptt_full =
                    eval_v5_model_chunked_bptt(&model, &in_l, &in_r, &adj_l, &adj_r, &cfg).unwrap();
                let bptt_cached = eval_v5_model_chunked_bptt_cached(
                    &model,
                    &in_l,
                    &in_r,
                    &adj_l,
                    &adj_r,
                    &cfg,
                    Some(&cache),
                )
                .unwrap();
                assert_eq!(bptt_cached.num_chunks, bptt_full.num_chunks);
                for s in 0..SonaV5ModelF64::tier_strip_count(prev_tier) {
                    assert_eq!(
                        bptt_cached.grads.strips[s],
                        crate::solver::eval::SonaV5StripGradsF64::zero(),
                    );
                }
                for s in tier_strip_range_by_idx(tier.index()) {
                    assert_eq!(bptt_cached.grads.strips[s], bptt_full.grads.strips[s]);
                }
                assert_eq!(
                    bptt_cached.grads.t_reflections,
                    bptt_full.grads.t_reflections
                );
                assert_eq!(bptt_cached.grads.g_di_lr, bptt_full.grads.g_di_lr);

                let phi_full = extract_v5_basis_matrix_1x(&model, &in_l, &in_r, &cfg).unwrap();
                let phi_cached =
                    extract_v5_basis_matrix_1x_cached(&model, &in_l, &in_r, &cfg, Some(&cache))
                        .unwrap();
                assert_eq!(phi_cached.dim, phi_full.dim);
                for idx in 0..phi_full.cols_l.len() {
                    assert_eq!(
                        phi_cached.cols_l[idx].to_bits(),
                        phi_full.cols_l[idx].to_bits()
                    );
                    assert_eq!(
                        phi_cached.cols_r[idx].to_bits(),
                        phi_full.cols_r[idx].to_bits()
                    );
                }
            }
        }
    }
}
