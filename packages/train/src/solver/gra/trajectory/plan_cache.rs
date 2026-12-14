//! Bit-exact `0-ULP` [`ResolvedEvalPlan`] microchunk deduplication and streamed BPTT chunk
//! checkpoint scratch helpers (`solver::gra::trajectory::plan_cache`).

use std::collections::BTreeMap;

use dnam_vm::control::gra::GRA_OUT_DELTA_DIM;

use crate::solver::eval::chunked::ResolvedEvalPlan;
use crate::solver::eval::{
    D0FrontGradsF64, PooledPGradsF64, SonaV5EvalConfig, SonaV5EvalGrads, SonaV5EvalState,
    SonaV5StripGradsF64, SparseErTapGradsF64,
};
use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::op_n_pre::OpNPreGrads;
use crate::solver::pooled::op_t_quad::OpTQuadAdjointGrads;
use crate::solver::pooled::op_t_quad::forward::OpTQuadChunkCheckpoint;

#[derive(Clone)]
pub(super) struct TrajectoryChunkCheckpoint {
    pub(super) eval_state: SonaV5EvalState,
    pub(super) op_t_ckpts: [Option<OpTQuadChunkCheckpoint>; 4],
}

#[inline]
pub(super) fn sentinel_pair_for_equality(inputs_equal: bool) -> (&'static [f64], &'static [f64]) {
    const ZERO_SENTINEL: [f64; 1] = [0.0];
    const ONE_SENTINEL: [f64; 1] = [1.0];
    if inputs_equal {
        (&ZERO_SENTINEL, &ZERO_SENTINEL)
    } else {
        (&ZERO_SENTINEL, &ONE_SENTINEL)
    }
}

pub(super) fn reset_eval_grads_for_tier(g: &mut SonaV5EvalGrads, tier: dnam_vm::Tier) {
    let n_strips = SonaV5ModelF64::tier_strip_count(tier);
    let n_refl = SonaV5ModelF64::tier_t_refl_count(tier);
    let n_quads = SonaV5ModelF64::tier_transport_quad_count(tier);
    g.strips[..n_strips].fill(SonaV5StripGradsF64::zero());
    g.t_reflections[..n_refl].fill(SparseErTapGradsF64::default());
    g.transport_quads[..n_quads].fill(OpTQuadAdjointGrads::default());
    g.g_di_lr = [0.0; 2];
    g.tier_gain_trim = 0.0;
    g.pooled_p = PooledPGradsF64::default();
    g.d0_front = D0FrontGradsF64::default();
    g.d_op_t_gain = 0.0;
    g.d_opt_to_lr = [[0.0; 2]; 16];
    g.d_quad_uin_send = 0.0;
    g.d_pooled_q = OpNPreGrads::default();
    g.d_q_zoh_rate_hz = 0.0;
    g.d_q_pre_mix = 0.0;
    g.d_q_post_mix = 0.0;
    g.d_t_refl_gain = 0.0;
    g.d_wet_scale = 0.0;
    g.d_slot31_lr = [0.0; 2];
}

/// Complete bit-exact key covering every `ctrl_latch`-mutable input read by [`ResolvedEvalPlan::build`]
/// within a fixed `(base_model, base_cfg, inputs_equal)` trajectory evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ResolvedPlanKey {
    phasor_freq_bits: [u64; 4],
    pooled_q_bits: [u64; 3],
    d0_makeup_bits: u64,
    mono_flags: u8,
}

impl ResolvedPlanKey {
    #[inline]
    fn from_latched(
        base_model: &SonaV5ModelF64,
        eff_model: &SonaV5ModelF64,
        eff_cfg: &SonaV5EvalConfig,
        _gra_81: &[f64; GRA_OUT_DELTA_DIM],
    ) -> Self {
        let d0_makeup_bits = eff_model.temporal_route.sense_vca_params[4].to_bits();
        let has_active_q = eff_model.pooled_q.pre_mix > 0.0 || eff_model.pooled_q.post_mix > 0.0;
        let pooled_q_bits = if has_active_q {
            [
                eff_model.pooled_q.gamma_bc.to_bits(),
                eff_model.pooled_q.zoh_rate_hz.to_bits(),
                eff_model.pooled_q.beta_q.to_bits(),
            ]
        } else {
            [0, 0, 0]
        };
        let has_active_p = eff_model.pooled_p.crossbar_op_gains[0] > 0.0
            || base_model.pooled_p.phasor_freq_hz != [0.0; 4];
        let phasor_freq_bits = if has_active_p {
            eff_model.pooled_p.phasor_freq_hz.map(f64::to_bits)
        } else {
            [0; 4]
        };
        let slot31_sym = u8::from((eff_cfg.slot31_lr[0] - eff_cfg.slot31_lr[1]).abs() == 0.0);
        let mono_eligible = if eff_cfg.allow_mono_4lane && slot31_sym != 0 {
            u8::from(eff_model.is_mono_4lane_eligible(eff_cfg.tier))
        } else {
            0
        };
        Self {
            phasor_freq_bits,
            pooled_q_bits,
            d0_makeup_bits,
            mono_flags: slot31_sym | (mono_eligible << 1),
        }
    }
}

/// Deduplicates [`ResolvedEvalPlan::build`] across `4`-frame microchunks and Pass-2 chunked BPTT
/// replays without changing a single floating-point operation (`0-ULP` invariant).
pub(super) struct TrajectoryPlanCache {
    sentinel_l: &'static [f64],
    sentinel_r: &'static [f64],
    plans: Vec<ResolvedEvalPlan>,
    by_key: BTreeMap<ResolvedPlanKey, usize>,
    last_key: Option<(ResolvedPlanKey, usize)>,
}

impl TrajectoryPlanCache {
    pub(super) fn new(inputs_equal: bool) -> Self {
        let (sentinel_l, sentinel_r) = sentinel_pair_for_equality(inputs_equal);
        Self {
            sentinel_l,
            sentinel_r,
            plans: Vec::new(),
            by_key: BTreeMap::new(),
            last_key: None,
        }
    }

    #[inline]
    pub(super) fn resolve_index(
        &mut self,
        base_model: &SonaV5ModelF64,
        eff_model: &SonaV5ModelF64,
        eff_cfg: &SonaV5EvalConfig,
        gra_81: &[f64; GRA_OUT_DELTA_DIM],
    ) -> usize {
        let key = ResolvedPlanKey::from_latched(base_model, eff_model, eff_cfg, gra_81);
        if let Some((prev_key, idx)) = self.last_key
            && prev_key == key
        {
            return idx;
        }
        if let Some(&idx) = self.by_key.get(&key) {
            self.last_key = Some((key, idx));
            return idx;
        }
        let idx = self.plans.len();
        self.plans.push(ResolvedEvalPlan::build(
            eff_model,
            eff_cfg,
            self.sentinel_l,
            self.sentinel_r,
        ));
        self.by_key.insert(key, idx);
        self.last_key = Some((key, idx));
        idx
    }

    #[inline]
    pub(super) fn get(&self, idx: usize) -> &ResolvedEvalPlan {
        &self.plans[idx]
    }
}
