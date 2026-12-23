//! Incremental tier-sliced `AFARS` target routing (`Full`, `Pro`, `Ultra`) preserving exact
//! `0-ULP` slot indices for all previously locked lower tiers (`ADR-0030`, `REQ-1.6`, `REQ-5.6`).

use dnam_vm::Tier;
use dnam_vm::bin::{
    AFARS_MAX_TARGETS, AfarsTargetId, AfarsTargetKind, OpTQuadParam, StripDParam, StripLParam,
    StripSParam,
};

use crate::solver::booster::{tier_new_strip_range, tier_new_t_refl_range};
use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::op_t_quad::is_op_t_quad_active;

use super::{AfarsRoutingPlan, ControlEffectMask, push_kind, target_priority_bucket};

/// Maximum newly unlocked physical targets added per intermediate upper tier (`Full`, `Pro`) so
/// `Ultra` retains headroom inside `AFARS_MAX_TARGETS` (`128`).
const MAX_NEW_TARGETS_INTERMEDIATE_TIER: usize = 24;

const _: () = assert!(
    MAX_NEW_TARGETS_INTERMEDIATE_TIER > 0
        && 2 * MAX_NEW_TARGETS_INTERMEDIATE_TIER < AFARS_MAX_TARGETS
);

fn collect_tier_slice_targets_for_effect(
    eff: ControlEffectMask,
    model: &SonaV5ModelF64,
    tier: Tier,
    enable_freeze_mix: bool,
    out: &mut Vec<AfarsTargetKind>,
) {
    if eff.pure_output_gain {
        return;
    }
    let t_idx = tier.index();
    let new_strips = tier_new_strip_range(tier);
    for s in new_strips.clone() {
        let strip = s as u8;
        push_kind(out, AfarsTargetKind::StripLog2Gain { strip });
        if eff.pre_nonlinear {
            for c in 0..2_u8 {
                for l in 0..4_u8 {
                    push_kind(
                        out,
                        AfarsTargetKind::StripS {
                            strip,
                            cell: c,
                            lane: l,
                            param: StripSParam::Log2Drive,
                        },
                    );
                }
            }
            for l in 0..2_u8 {
                push_kind(
                    out,
                    AfarsTargetKind::StripS {
                        strip,
                        cell: 0,
                        lane: l,
                        param: StripSParam::LinMix,
                    },
                );
                push_kind(
                    out,
                    AfarsTargetKind::StripS {
                        strip,
                        cell: 0,
                        lane: l,
                        param: StripSParam::GEven,
                    },
                );
            }
        }
        if eff.pole_translation || eff.post_nonlinear {
            for st in [0_u8, 2, 4] {
                for l in 0..4_u8 {
                    push_kind(
                        out,
                        AfarsTargetKind::StripL {
                            strip,
                            stage: st,
                            lane: l,
                            param: StripLParam::Log2Fc,
                        },
                    );
                    push_kind(
                        out,
                        AfarsTargetKind::StripL {
                            strip,
                            stage: st,
                            lane: l,
                            param: StripLParam::K,
                        },
                    );
                }
            }
        }
        if eff.dynamic {
            for l in 0..2_u8 {
                push_kind(
                    out,
                    AfarsTargetKind::StripD {
                        strip,
                        cell: 0,
                        lane: l,
                        param: StripDParam::VcaThreshold,
                    },
                );
                push_kind(
                    out,
                    AfarsTargetKind::StripD {
                        strip,
                        cell: 0,
                        lane: l,
                        param: StripDParam::VcaSlope,
                    },
                );
            }
            for st in [2_u8, 4] {
                for l in 0..2_u8 {
                    push_kind(
                        out,
                        AfarsTargetKind::StripL {
                            strip,
                            stage: st,
                            lane: l,
                            param: StripLParam::EnvWG,
                        },
                    );
                    push_kind(
                        out,
                        AfarsTargetKind::StripL {
                            strip,
                            stage: st,
                            lane: l,
                            param: StripLParam::EnvWK,
                        },
                    );
                }
            }
        }
    }

    if eff.temporal {
        if t_idx < model.transport_quads.len() && is_op_t_quad_active(&model.transport_quads[t_idx])
        {
            let quad = t_idx as u8;
            for param in [
                OpTQuadParam::DelayOct,
                OpTQuadParam::DelaySamp,
                OpTQuadParam::GLoop,
                OpTQuadParam::FbPsi,
                OpTQuadParam::WetScale,
                OpTQuadParam::DampPole,
                OpTQuadParam::InputGainOct,
                OpTQuadParam::AllpassG,
                OpTQuadParam::LfoRateHz,
                OpTQuadParam::LfoDepthOct,
            ] {
                push_kind(out, AfarsTargetKind::OpTQuad { quad, param });
            }
            if enable_freeze_mix {
                push_kind(
                    out,
                    AfarsTargetKind::OpTQuad {
                        quad,
                        param: OpTQuadParam::FreezeMix,
                    },
                );
            }
        }
        let refl_rng = tier_new_t_refl_range(tier);
        let refl_active = model.t_reflections[refl_rng]
            .iter()
            .any(|r| r.gain_l.abs() + r.gain_r.abs() > 1.0e-7);
        if refl_active {
            push_kind(out, AfarsTargetKind::ReflBankGain { bank: t_idx as u8 });
        }
    }
}

/// Extends a locked lower-tier [`AfarsRoutingPlan`] with exclusive targets owned strictly by
/// `tier` (`owner_tier() == tier.index()`), keeping all existing lower-tier slots `0..prev_len`
/// in their exact `0-ULP` positions (`REQ-1.6`, `REQ-5.6`).
#[must_use]
pub fn extend_routing_plan_for_tier(
    prev: &AfarsRoutingPlan,
    model: &SonaV5ModelF64,
    tier: Tier,
) -> AfarsRoutingPlan {
    let t_u8 = tier.index() as u8;
    let prev_len = prev.target_ids.len();
    if t_u8 == 0 || prev_len >= AFARS_MAX_TARGETS {
        return prev.clone();
    }

    let p = prev.per_ctrl_effects.len();
    let mut per_ctrl_new_kinds: Vec<Vec<AfarsTargetKind>> = Vec::with_capacity(p);
    let mut all_new_kinds: Vec<AfarsTargetKind> = Vec::new();
    for &eff in &prev.per_ctrl_effects {
        let mut ck = Vec::new();
        collect_tier_slice_targets_for_effect(eff, model, tier, prev.enable_freeze_mix, &mut ck);
        for &k in &ck {
            push_kind(&mut all_new_kinds, k);
        }
        per_ctrl_new_kinds.push(ck);
    }

    let remaining = AFARS_MAX_TARGETS - prev_len;
    let tier_cap = match tier {
        Tier::Lite => 0,
        Tier::Full | Tier::Pro => remaining.min(MAX_NEW_TARGETS_INTERMEDIATE_TIER),
        Tier::Ultra => remaining,
    };

    let mut encoded: Vec<(u16, AfarsTargetId, AfarsTargetKind)> = all_new_kinds
        .into_iter()
        .filter_map(|k| {
            let tid = AfarsTargetId::encode(k)?;
            if tid.owner_tier() != t_u8 {
                return None;
            }
            if prev.target_ids.contains(&tid) {
                return None;
            }
            Some((tid.0, tid, k))
        })
        .collect();
    encoded.sort_by_key(|&(raw, _, _)| raw);
    encoded.dedup_by_key(|item| item.0);
    if encoded.len() > tier_cap {
        encoded.sort_by_key(|&(raw, _, k)| (target_priority_bucket(k), raw));
        encoded.truncate(tier_cap);
        encoded.sort_by_key(|&(raw, _, _)| raw);
    }

    let mut out = prev.clone();
    for &(_, tid, kind) in &encoded {
        out.target_ids.push(tid);
        out.target_kinds.push(kind);
    }
    for (c, ck) in per_ctrl_new_kinds.iter().enumerate() {
        if let Some(slots) = out.per_ctrl_slots.get_mut(c) {
            for k in ck {
                if let Some(pos) = out.target_kinds[prev_len..].iter().position(|tk| tk == k) {
                    let slot = prev_len + pos;
                    if !slots.contains(&slot) {
                        slots.push(slot);
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extend_routing_plan_for_tier_preserves_prefix_and_monotonic_tiers() {
        let mut model = SonaV5ModelF64::new(48_000.0);
        model.transport_quads[1].g_loop = 0.25;
        model.transport_quads[1].input_gains = [0.3; 4];
        model.transport_quads[1].delay_samples = [64.0; 4];
        model.t_reflections[20].delay_samples_48k = 48.0;
        model.t_reflections[20].gain_l = 0.12;

        let base_kinds = vec![
            AfarsTargetKind::StripLog2Gain { strip: 0 },
            AfarsTargetKind::Slot31 { ch: 0 },
            AfarsTargetKind::Slot31 { ch: 1 },
        ];
        let base_ids: Vec<AfarsTargetId> = base_kinds
            .iter()
            .map(|&k| AfarsTargetId::encode(k).unwrap())
            .collect();
        let lite_plan = AfarsRoutingPlan {
            target_ids: base_ids.clone(),
            target_kinds: base_kinds,
            per_ctrl_slots: vec![vec![0, 1, 2], vec![1, 2]],
            per_ctrl_effects: vec![
                ControlEffectMask {
                    pre_nonlinear: true,
                    post_nonlinear: true,
                    temporal: true,
                    ..ControlEffectMask::default()
                },
                ControlEffectMask {
                    pure_output_gain: true,
                    ..ControlEffectMask::default()
                },
            ],
            enable_gdi: false,
            enable_lfo_dyn: false,
            enable_freeze_mix: false,
        };

        let full_plan = extend_routing_plan_for_tier(&lite_plan, &model, Tier::Full);
        assert_eq!(&full_plan.target_ids[..base_ids.len()], base_ids.as_slice());
        assert!(full_plan.target_ids.len() > lite_plan.target_ids.len());
        assert!(
            full_plan.target_ids[base_ids.len()..]
                .iter()
                .all(|t| t.owner_tier() == 1)
        );
        // Pure scalar output gain control stays strictly on Slot31 (no upper-tier pollution).
        assert_eq!(full_plan.per_ctrl_slots[1], vec![1, 2]);
        assert!(
            full_plan
                .target_kinds
                .iter()
                .any(|k| matches!(k, AfarsTargetKind::OpTQuad { quad: 1, .. }))
        );
        assert!(
            full_plan
                .target_kinds
                .iter()
                .any(|k| matches!(k, AfarsTargetKind::ReflBankGain { bank: 1 }))
        );

        let pro_plan = extend_routing_plan_for_tier(&full_plan, &model, Tier::Pro);
        let ultra_plan = extend_routing_plan_for_tier(&pro_plan, &model, Tier::Ultra);
        assert_eq!(
            &ultra_plan.target_ids[..full_plan.target_ids.len()],
            full_plan.target_ids.as_slice()
        );
        assert!(ultra_plan.target_ids.len() <= AFARS_MAX_TARGETS);
        for w in ultra_plan.target_ids.windows(2) {
            assert!(w[0].owner_tier() <= w[1].owner_tier());
            assert_ne!(w[0], w[1]);
        }
    }

    #[test]
    fn test_extend_routing_plan_lite_noop_dynamic_freeze_and_intermediate_cap() {
        let mut model = SonaV5ModelF64::new(48_000.0);
        model.transport_quads[1].g_loop = 0.3;
        model.transport_quads[1].input_gains = [0.25; 4];
        model.transport_quads[1].delay_samples = [48.0; 4];

        let base_id = AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 0 }).unwrap();
        let lite_plan = AfarsRoutingPlan {
            target_ids: vec![base_id],
            target_kinds: vec![AfarsTargetKind::StripLog2Gain { strip: 0 }],
            per_ctrl_slots: vec![vec![0]],
            per_ctrl_effects: vec![ControlEffectMask {
                pre_nonlinear: true,
                pole_translation: true,
                post_nonlinear: true,
                dynamic: true,
                temporal: true,
                ..ControlEffectMask::default()
            }],
            enable_gdi: false,
            enable_lfo_dyn: true,
            enable_freeze_mix: true,
        };

        let same_lite = extend_routing_plan_for_tier(&lite_plan, &model, Tier::Lite);
        assert_eq!(same_lite.target_ids, lite_plan.target_ids);

        let full_plan = extend_routing_plan_for_tier(&lite_plan, &model, Tier::Full);
        assert_eq!(
            full_plan.target_ids.len(),
            1 + MAX_NEW_TARGETS_INTERMEDIATE_TIER
        );
        assert!(full_plan.per_ctrl_slots[0].len() > 1);

        // Verify dynamic + freeze_mix collection directly when uncapped at Ultra.
        model.transport_quads[3].g_loop = 0.3;
        model.transport_quads[3].input_gains = [0.25; 4];
        model.transport_quads[3].delay_samples = [48.0; 4];
        let dyn_only = AfarsRoutingPlan {
            per_ctrl_effects: vec![ControlEffectMask {
                dynamic: true,
                temporal: true,
                ..ControlEffectMask::default()
            }],
            ..lite_plan
        };
        let ultra_dyn = extend_routing_plan_for_tier(&dyn_only, &model, Tier::Ultra);
        assert!(
            ultra_dyn
                .target_kinds
                .iter()
                .any(|k| matches!(k, AfarsTargetKind::StripD { .. }))
        );
        assert!(ultra_dyn.target_kinds.iter().any(|k| matches!(
            k,
            AfarsTargetKind::OpTQuad {
                quad: 3,
                param: OpTQuadParam::FreezeMix
            }
        )));
    }
}
