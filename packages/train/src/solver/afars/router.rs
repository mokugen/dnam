//! Stage 2A purely data-driven harmonic-scaling control router (`ADR-0030`, `REQ-1.6`, `REQ-1.9`,
//! `ref[train.pipeline.control-projection-fit]`).
//!
//! Classifies each varying control (`0` control-name heuristics) from audio observables across
//! captured stems into `{PreNonlinear, PostNonlinear, Dynamic, Temporal, CarrierLfo, Quantizer}`
//! effect classes and synthesizes a strictly tier-sorted, deduplicated unaliased
//! `AfarsTargetId` registry (`<= 128` targets) plus per-control active slot maps.

mod scalar_probe;

use dnam_kernels::{SONA_V5_CELLS_PER_STRIP, SONA_V5_STAGES_L};
use dnam_vm::Tier;
use dnam_vm::bin::{
    AFARS_MAX_TARGETS, AfarsTargetId, AfarsTargetKind, OpTQuadParam, PooledQParam, StripDParam,
    StripLParam, StripSParam,
};

use crate::solver::model::SonaV5ModelF64;

use super::board::{CircuitUnionBoardResult, StemPhysicsProfile};
use super::stem::{AfarsControlMeta, AfarsControlStem};
use scalar_probe::{
    SWEEP_POST_EQ_MIN_SHAPE_DB, detect_pure_scalar_output_gain,
    measure_sweep_spectral_shape_diff_db,
};

/// Bitmask of audio-detected physical effect classes induced by moving one control (`REQ-1.6`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ControlEffectMask {
    /// Pre-nonlinear drive / gain / pre-clip EQ / waveshaping variation.
    pub pre_nonlinear: bool,
    /// Post-nonlinear spectral tilt / resonant EQ / voicing variation.
    pub post_nonlinear: bool,
    /// Dynamic envelope / crest-factor / compressor / gate / resonant-SVF variation.
    pub dynamic: bool,
    /// Temporal delay / echo / comb / feedback / reverb / freeze variation.
    pub temporal: bool,
    /// Carrier / LFO rate, depth, tremolo, rotary, or phaser variation.
    pub carrier_lfo: bool,
    /// Sample-rate ZOH / bit-depth quantization variation.
    pub quantizer: bool,
    /// Parallel unclipped dry blend bus (`G_di`) variation.
    pub parallel_dry: bool,
    /// Pure post-circuit multiplicative output scalar gain / trim (`Slot31` only, `z_head == 0`).
    pub pure_output_gain: bool,
}

impl ControlEffectMask {
    /// Returns `true` when at least one physical effect class was detected.
    #[inline]
    #[must_use]
    pub const fn any(self) -> bool {
        self.pre_nonlinear
            || self.post_nonlinear
            || self.dynamic
            || self.temporal
            || self.carrier_lfo
            || self.quantizer
            || self.parallel_dry
            || self.pure_output_gain
    }
}

/// Complete tier-sorted `AFARS` target registry and per-control routing table (`<= 128` targets).
#[derive(Clone, Debug)]
pub struct AfarsRoutingPlan {
    /// Deduplicated, monotonically tier-sorted `AfarsTargetId`s (`len <= 128`).
    pub target_ids: Vec<AfarsTargetId>,
    /// Decoded [`AfarsTargetKind`] aligned 1-to-1 with `target_ids`.
    pub target_kinds: Vec<AfarsTargetKind>,
    /// Per-control (`0..P`) active indices into `target_ids` (all controls also share dense `z_head[0..8]`).
    pub per_ctrl_slots: Vec<Vec<usize>>,
    /// Per-control (`0..P`) detected physical effect classes.
    pub per_ctrl_effects: Vec<ControlEffectMask>,
    /// Whether `GDi` parallel dry modulation is active in the target registry.
    pub enable_gdi: bool,
    /// Whether dynamic `12`-channel Quad-LFO / envelope routing is active.
    pub enable_lfo_dyn: bool,
    /// Whether continuous passive `OpTQuad::FreezeMix` is routed.
    pub enable_freeze_mix: bool,
}

fn erb36_rms_diff_db(a: &[f64; 36], b: &[f64; 36]) -> f64 {
    let mut sum_sq = 0.0_f64;
    for i in 0..36 {
        let d = a[i] - b[i];
        sum_sq += d * d;
    }
    (sum_sq / 36.0).sqrt()
}

fn classify_single_control(
    ctrl_idx: usize,
    board: &CircuitUnionBoardResult,
    stems: &[AfarsControlStem<'_>],
    meta: &AfarsControlMeta,
    is_stereo: bool,
) -> ControlEffectMask {
    let mut eff = ControlEffectMask::default();
    let star_prof = &board.stem_profiles[board.star_idx];
    let star_stem = &stems[board.star_idx];

    if detect_pure_scalar_output_gain(ctrl_idx, star_stem, stems, meta, is_stereo) {
        eff.pure_output_gain = true;
        return eff;
    }

    // Collect stems where `ctrl_idx` moved (preferring pure 1-control ray/switch moves, falling
    // back to all stems where `ctrl_idx` differs from default).
    let mut pure_idxs = Vec::new();
    let mut any_idxs = Vec::new();
    for (i, s) in stems.iter().enumerate() {
        if !s.enabled || s.is_sweep {
            continue;
        }
        let moved = meta.moved_controls_from_default(&s.switch_opts, &s.u_norm);
        if moved.contains(&ctrl_idx) {
            any_idxs.push(i);
            if moved.len() == 1 {
                pure_idxs.push(i);
            }
        }
    }
    let chosen = if !pure_idxs.is_empty() {
        &pure_idxs
    } else {
        &any_idxs
    };
    if chosen.is_empty() {
        // Sweep-only control: infer post-EQ authority from broadband sweep windows rather than
        // unlocking all post-clip filters blindly on flat-EQ drive sweeps.
        let sr = board.board_model.sample_rate_hz;
        let sweep_eq_active =
            measure_sweep_spectral_shape_diff_db(ctrl_idx, star_stem, stems, meta, sr)
                .is_none_or(|d| d >= SWEEP_POST_EQ_MIN_SHAPE_DB);
        eff.pre_nonlinear = board.has_active_nonlinear
            || (!sweep_eq_active
                && !board.has_active_dynamics
                && !board.has_active_transport
                && !board.has_active_pooled_p
                && !board.has_active_quantizer);
        eff.post_nonlinear = sweep_eq_active;
        eff.dynamic = board.has_active_dynamics;
        eff.temporal = board.has_active_transport;
        eff.carrier_lfo = board.has_active_pooled_p;
        eff.quantizer = board.has_active_quantizer;
        eff.parallel_dry = board.needs_parallel_gdi;
        if !eff.any() {
            eff.post_nonlinear = true;
        }
        return eff;
    }

    let mut max_d_nl = 0.0_f64;
    let mut max_d_bla = 0.0_f64;
    let mut max_d_crest = 0.0_f64;
    let mut max_d_gain = 0.0_f64;
    let mut max_d_delay = 0.0_f64;
    let mut max_d_lfo_hz = 0.0_f64;
    let mut max_d_lfo_depth = 0.0_f64;
    let mut max_d_zoh = 0.0_f64;
    let mut max_d_dry = 0.0_f64;

    let compare_pair = |a: &StemPhysicsProfile,
                        b: &StemPhysicsProfile,
                        d_nl: &mut f64,
                        d_bla: &mut f64,
                        d_crest: &mut f64,
                        d_gain: &mut f64,
                        d_delay: &mut f64,
                        d_lfo_hz: &mut f64,
                        d_lfo_d: &mut f64,
                        d_zoh: &mut f64,
                        d_dry: &mut f64| {
        *d_nl = d_nl.max((a.nonlinear_ratio - b.nonlinear_ratio).abs());
        *d_bla = d_bla.max(erb36_rms_diff_db(&a.erb36_mag_db, &b.erb36_mag_db));
        *d_crest = d_crest.max((a.crest_ratio - b.crest_ratio).abs());
        *d_gain = d_gain.max((a.rms_gain_db - b.rms_gain_db).abs());
        if a.delay_strength > 6.5 || b.delay_strength > 6.5 {
            *d_delay = d_delay
                .max((a.peak_delay_48k - b.peak_delay_48k).abs())
                .max((a.delay_strength - b.delay_strength).abs() * 4.0);
        }
        *d_lfo_hz = d_lfo_hz.max((a.lfo_rate_hz - b.lfo_rate_hz).abs());
        *d_lfo_d = d_lfo_d.max((a.lfo_depth_score - b.lfo_depth_score).abs());
        *d_zoh = d_zoh.max((a.zoh_staircase_score - b.zoh_staircase_score).abs());
        *d_dry = d_dry.max((a.dry_corr_r2 - b.dry_corr_r2).abs());
    };

    for &idx in chosen {
        compare_pair(
            &board.stem_profiles[idx],
            star_prof,
            &mut max_d_nl,
            &mut max_d_bla,
            &mut max_d_crest,
            &mut max_d_gain,
            &mut max_d_delay,
            &mut max_d_lfo_hz,
            &mut max_d_lfo_depth,
            &mut max_d_zoh,
            &mut max_d_dry,
        );
    }
    for (ai, &i) in chosen.iter().enumerate() {
        for &j in chosen.iter().skip(ai + 1) {
            compare_pair(
                &board.stem_profiles[i],
                &board.stem_profiles[j],
                &mut max_d_nl,
                &mut max_d_bla,
                &mut max_d_crest,
                &mut max_d_gain,
                &mut max_d_delay,
                &mut max_d_lfo_hz,
                &mut max_d_lfo_depth,
                &mut max_d_zoh,
                &mut max_d_dry,
            );
        }
    }

    eff.pre_nonlinear = max_d_nl > 0.04 || (board.has_active_nonlinear && max_d_gain > 3.0);
    eff.post_nonlinear = max_d_bla > 0.35 || max_d_gain > 0.5;
    eff.dynamic = board.has_active_dynamics && (max_d_crest > 0.06 || max_d_nl > 0.03);
    eff.temporal = board.has_active_transport && (max_d_delay > 1.5 || max_d_bla > 1.0);
    eff.carrier_lfo = board.has_active_pooled_p && (max_d_lfo_hz > 0.15 || max_d_lfo_depth > 0.08);
    eff.quantizer = max_d_zoh > 0.04 || (board.has_active_quantizer && max_d_nl > 0.04);
    eff.parallel_dry = board.needs_parallel_gdi && max_d_dry > 0.10;

    if !eff.any() {
        eff.post_nonlinear = true;
    }
    eff
}

fn push_kind(dst: &mut Vec<AfarsTargetKind>, kind: AfarsTargetKind) {
    if !dst.contains(&kind) {
        dst.push(kind);
    }
}

fn collect_targets_for_effect_mask(
    eff: ControlEffectMask,
    is_stereo: bool,
    has_freeze: bool,
    tier: Tier,
    out: &mut Vec<AfarsTargetKind>,
) {
    if eff.pure_output_gain {
        push_kind(out, AfarsTargetKind::Slot31 { ch: 0 });
        push_kind(out, AfarsTargetKind::Slot31 { ch: 1 });
        return;
    }

    // Strip 0 output gain and master Slot31 L/R trim are compact, tier-invariant (`0-ULP` across
    // `Lite..Ultra`), and compose multiplicatively on unseen multi-knob corners (`L6`).
    push_kind(out, AfarsTargetKind::StripLog2Gain { strip: 0 });
    push_kind(out, AfarsTargetKind::Slot31 { ch: 0 });
    push_kind(out, AfarsTargetKind::Slot31 { ch: 1 });

    if eff.pre_nonlinear {
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            for l in 0..4 {
                push_kind(
                    out,
                    AfarsTargetKind::StripS {
                        strip: 0,
                        cell: c as u8,
                        lane: l as u8,
                        param: StripSParam::Log2Drive,
                    },
                );
            }
            for l in 0..2 {
                push_kind(
                    out,
                    AfarsTargetKind::StripS {
                        strip: 0,
                        cell: c as u8,
                        lane: l as u8,
                        param: StripSParam::LinMix,
                    },
                );
                push_kind(
                    out,
                    AfarsTargetKind::StripS {
                        strip: 0,
                        cell: c as u8,
                        lane: l as u8,
                        param: StripSParam::GEven,
                    },
                );
            }
        }
        if eff.post_nonlinear || eff.dynamic {
            for l in 0..4 {
                push_kind(
                    out,
                    AfarsTargetKind::StripL {
                        strip: 0,
                        stage: 0,
                        lane: l as u8,
                        param: StripLParam::Log2Fc,
                    },
                );
                push_kind(
                    out,
                    AfarsTargetKind::StripL {
                        strip: 0,
                        stage: 0,
                        lane: l as u8,
                        param: StripLParam::CLp,
                    },
                );
                push_kind(
                    out,
                    AfarsTargetKind::StripL {
                        strip: 0,
                        stage: 0,
                        lane: l as u8,
                        param: StripLParam::CBp,
                    },
                );
                push_kind(
                    out,
                    AfarsTargetKind::StripL {
                        strip: 0,
                        stage: 0,
                        lane: l as u8,
                        param: StripLParam::CU,
                    },
                );
            }
        }
    }

    if eff.post_nonlinear {
        for l in 0..4 {
            push_kind(
                out,
                AfarsTargetKind::StripL {
                    strip: 0,
                    stage: 2,
                    lane: l as u8,
                    param: StripLParam::Log2Fc,
                },
            );
            push_kind(
                out,
                AfarsTargetKind::StripL {
                    strip: 0,
                    stage: 2,
                    lane: l as u8,
                    param: StripLParam::K,
                },
            );
            push_kind(
                out,
                AfarsTargetKind::StripL {
                    strip: 0,
                    stage: 4,
                    lane: l as u8,
                    param: StripLParam::Log2Fc,
                },
            );
            push_kind(
                out,
                AfarsTargetKind::StripL {
                    strip: 0,
                    stage: 4,
                    lane: l as u8,
                    param: StripLParam::K,
                },
            );
            push_kind(
                out,
                AfarsTargetKind::StripL {
                    strip: 0,
                    stage: 4,
                    lane: l as u8,
                    param: StripLParam::CLp,
                },
            );
            push_kind(
                out,
                AfarsTargetKind::StripL {
                    strip: 0,
                    stage: 4,
                    lane: l as u8,
                    param: StripLParam::CBp,
                },
            );
            push_kind(
                out,
                AfarsTargetKind::StripL {
                    strip: 0,
                    stage: 4,
                    lane: l as u8,
                    param: StripLParam::CU,
                },
            );
            push_kind(
                out,
                AfarsTargetKind::StripL {
                    strip: 0,
                    stage: 5,
                    lane: l as u8,
                    param: StripLParam::Log2Fc,
                },
            );
            push_kind(
                out,
                AfarsTargetKind::StripL {
                    strip: 0,
                    stage: 5,
                    lane: l as u8,
                    param: StripLParam::K,
                },
            );
        }
    }

    if eff.dynamic {
        for c in 0..2 {
            for l in 0..2 {
                push_kind(
                    out,
                    AfarsTargetKind::StripD {
                        strip: 0,
                        cell: c as u8,
                        lane: l as u8,
                        param: StripDParam::VcaThreshold,
                    },
                );
                push_kind(
                    out,
                    AfarsTargetKind::StripD {
                        strip: 0,
                        cell: c as u8,
                        lane: l as u8,
                        param: StripDParam::VcaSlope,
                    },
                );
                push_kind(
                    out,
                    AfarsTargetKind::StripD {
                        strip: 0,
                        cell: c as u8,
                        lane: l as u8,
                        param: StripDParam::BDyn,
                    },
                );
            }
            push_kind(
                out,
                AfarsTargetKind::StripD {
                    strip: 0,
                    cell: c as u8,
                    lane: 0,
                    param: StripDParam::Log2TauAtk,
                },
            );
            push_kind(
                out,
                AfarsTargetKind::StripD {
                    strip: 0,
                    cell: c as u8,
                    lane: 2,
                    param: StripDParam::Log2TauRel,
                },
            );
        }
        for st in [1_u8, 2, 4, 5] {
            for l in 0..2 {
                push_kind(
                    out,
                    AfarsTargetKind::StripL {
                        strip: 0,
                        stage: st,
                        lane: l as u8,
                        param: StripLParam::EnvWG,
                    },
                );
                push_kind(
                    out,
                    AfarsTargetKind::StripL {
                        strip: 0,
                        stage: st,
                        lane: l as u8,
                        param: StripLParam::EnvWK,
                    },
                );
            }
        }
        push_kind(out, AfarsTargetKind::D0SenseVcaLogBias);
    }

    if eff.temporal {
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
            push_kind(out, AfarsTargetKind::OpTQuad { quad: 0, param });
        }
        if has_freeze {
            push_kind(
                out,
                AfarsTargetKind::OpTQuad {
                    quad: 0,
                    param: OpTQuadParam::FreezeMix,
                },
            );
        }
        push_kind(out, AfarsTargetKind::GlobalReflGainMod);
        push_kind(out, AfarsTargetKind::ReflBankGain { bank: 0 });
    }

    if eff.carrier_lfo {
        push_kind(out, AfarsTargetKind::PooledPPhasorRateOct);
        push_kind(out, AfarsTargetKind::LfoRateDelta { lfo: 0 });
        push_kind(out, AfarsTargetKind::LfoSkewDelta { lfo: 0 });
        push_kind(out, AfarsTargetKind::DynGateCh { ch: 0 });
        push_kind(out, AfarsTargetKind::Slot31 { ch: 0 });
        if is_stereo {
            push_kind(out, AfarsTargetKind::Slot31 { ch: 1 });
        }
        for st in 0..SONA_V5_STAGES_L {
            push_kind(
                out,
                AfarsTargetKind::StripL {
                    strip: 0,
                    stage: st as u8,
                    lane: 0,
                    param: StripLParam::PWG,
                },
            );
        }
    }

    if eff.quantizer {
        push_kind(
            out,
            AfarsTargetKind::PooledQ {
                param: PooledQParam::GammaBc,
            },
        );
        push_kind(
            out,
            AfarsTargetKind::PooledQ {
                param: PooledQParam::ZohHoldDepth,
            },
        );
        push_kind(
            out,
            AfarsTargetKind::PooledQ {
                param: PooledQParam::BetaQ,
            },
        );
    }

    if eff.parallel_dry {
        // Route both L/R channels even on mono rigs so `mono_fast` stays active and `0.5*(L+R)`
        // folding preserves full direct-dry cancellation authority.
        push_kind(out, AfarsTargetKind::GDi { ch: 0 });
        push_kind(out, AfarsTargetKind::GDi { ch: 1 });
    }

    // Add tier-sorted upper-strip output gains so higher tiers can co-modulate gain cleanly.
    let n_strips = SonaV5ModelF64::tier_strip_count(tier);
    for s in 1..n_strips {
        push_kind(out, AfarsTargetKind::StripLog2Gain { strip: s as u8 });
    }
}

fn target_priority_bucket(kind: AfarsTargetKind) -> u8 {
    match kind {
        AfarsTargetKind::StripLog2Gain { strip: 0 }
        | AfarsTargetKind::GDi { .. }
        | AfarsTargetKind::PooledQ { .. }
        | AfarsTargetKind::OpTQuad { .. }
        | AfarsTargetKind::PooledPPhasorRateOct
        | AfarsTargetKind::LfoRateDelta { .. }
        | AfarsTargetKind::LfoSkewDelta { .. }
        | AfarsTargetKind::DynGateCh { .. }
        | AfarsTargetKind::Slot31 { .. }
        | AfarsTargetKind::D0SenseVcaLogBias
        | AfarsTargetKind::GlobalReflGainMod
        | AfarsTargetKind::ReflBankGain { .. } => 0,
        AfarsTargetKind::StripS { .. } => 1,
        AfarsTargetKind::StripD { .. } => 2,
        AfarsTargetKind::StripL { lane, .. } if lane < 2 => 3,
        AfarsTargetKind::StripL { .. } => 4,
        _ => 5,
    }
}

/// Routes every varying control (`0..P`) into unaliased tier-sorted `AfarsTargetId`s strictly from
/// audio observables (`0` control-name heuristics, `<= 128` active targets; `REQ-1.6`).
#[must_use]
pub fn route_controls_from_audio_observables(
    board: &CircuitUnionBoardResult,
    stems: &[AfarsControlStem<'_>],
    meta: &AfarsControlMeta,
    tier: Tier,
    is_stereo: bool,
) -> AfarsRoutingPlan {
    let p = meta.num_controls.min(16);
    let has_freeze = stems.iter().any(|s| s.freeze_hold_window.is_some());
    let mut per_ctrl_effects = Vec::with_capacity(p);
    let mut per_ctrl_kinds: Vec<Vec<AfarsTargetKind>> = Vec::with_capacity(p);
    let mut all_kinds: Vec<AfarsTargetKind> = Vec::new();

    for c in 0..p {
        let mut eff = classify_single_control(c, board, stems, meta, is_stereo);
        if !eff.pure_output_gain && board.board_model.g_di_lr.iter().any(|&g| g.abs() > 1.0e-4) {
            eff.parallel_dry = true;
        }
        let mut ck = Vec::new();
        collect_targets_for_effect_mask(eff, is_stereo, has_freeze, tier, &mut ck);
        for &k in &ck {
            push_kind(&mut all_kinds, k);
        }
        per_ctrl_effects.push(eff);
        per_ctrl_kinds.push(ck);
    }

    // Encode, deduplicate, prioritize core operator targets before capping at `128`, then sort
    // strictly by `(owner_tier(), raw_u16)` so Arena 0 prefix slicing is valid (`REQ-5.6`).
    let mut encoded: Vec<(u8, u16, AfarsTargetId, AfarsTargetKind)> = all_kinds
        .into_iter()
        .filter_map(|k| {
            let tid = AfarsTargetId::encode(k)?;
            Some((tid.owner_tier(), tid.0, tid, k))
        })
        .collect();
    encoded.sort_by_key(|&(t, raw, _, _)| (t, raw));
    encoded.dedup_by_key(|item| item.1);
    if encoded.len() > AFARS_MAX_TARGETS {
        encoded.sort_by_key(|&(t, raw, _, k)| (target_priority_bucket(k), t, raw));
        encoded.truncate(AFARS_MAX_TARGETS);
        encoded.sort_by_key(|&(t, raw, _, _)| (t, raw));
    }

    let target_ids: Vec<AfarsTargetId> = encoded.iter().map(|e| e.2).collect();
    let target_kinds: Vec<AfarsTargetKind> = encoded.iter().map(|e| e.3).collect();

    let per_ctrl_slots: Vec<Vec<usize>> = per_ctrl_kinds
        .iter()
        .map(|ck| {
            ck.iter()
                .filter_map(|k| target_kinds.iter().position(|tk| tk == k))
                .collect()
        })
        .collect();

    let enable_gdi = target_kinds
        .iter()
        .any(|k| matches!(k, AfarsTargetKind::GDi { .. }));
    let enable_lfo_dyn = per_ctrl_effects.iter().any(|e| e.carrier_lfo);
    let enable_freeze_mix = target_kinds.iter().any(|k| {
        matches!(
            k,
            AfarsTargetKind::OpTQuad {
                param: OpTQuadParam::FreezeMix,
                ..
            }
        )
    });

    AfarsRoutingPlan {
        target_ids,
        target_kinds,
        per_ctrl_slots,
        per_ctrl_effects,
        enable_gdi,
        enable_lfo_dyn,
        enable_freeze_mix,
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;
    use crate::solver::afars::board::{CircuitUnionBoardConfig, build_simo_circuit_union_board};

    #[test]
    fn test_harmonic_scaling_router_distinguishes_drive_from_tone_and_zoh_without_labels() {
        let sr = 48_000.0;
        let n = 4_096;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.3 * (TAU * 180.0 * t).sin() + 0.25 * (TAU * 1_450.0 * t).sin()
            })
            .collect();
        // Control 0: increases nonlinear clipping; Control 1: pure linear LP tone; Control 2: ZOH staircase.
        let wet_star = dry.clone();
        let wet_drive: Vec<f64> = dry.iter().map(|&x| (8.0 * x).tanh()).collect();
        let mut wet_tone = vec![0.0_f64; n];
        let mut lp = 0.0_f64;
        for i in 0..n {
            lp = 0.85 * lp + 0.15 * dry[i];
            wet_tone[i] = lp;
        }
        let mut wet_zoh = vec![0.0_f64; n];
        for i in 0..n {
            wet_zoh[i] = dry[(i / 8) * 8];
        }

        let mk_u = |idx: usize| {
            let mut u = [0.0_f32; 16];
            u[idx] = 1.0;
            u
        };
        let stems = [
            AfarsControlStem {
                stem_index: 0,
                is_star_center: true,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &wet_star,
                target_r: &wet_star,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 1,
                is_star_center: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: mk_u(0),
                dry_l: &dry,
                dry_r: &dry,
                target_l: &wet_drive,
                target_r: &wet_drive,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 2,
                is_star_center: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: mk_u(1),
                dry_l: &dry,
                dry_r: &dry,
                target_l: &wet_tone,
                target_r: &wet_tone,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 3,
                is_star_center: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: mk_u(2),
                dry_l: &dry,
                dry_r: &dry,
                target_l: &wet_zoh,
                target_r: &wet_zoh,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
        ];

        let meta = AfarsControlMeta {
            num_controls: 3,
            ..AfarsControlMeta::default()
        };
        let board = build_simo_circuit_union_board(
            None,
            &stems,
            &meta,
            CircuitUnionBoardConfig {
                is_stereo: false,
                ..CircuitUnionBoardConfig::default()
            },
        )
        .unwrap();
        let plan = route_controls_from_audio_observables(&board, &stems, &meta, Tier::Ultra, false);

        assert!(plan.target_ids.len() <= AFARS_MAX_TARGETS);
        for w in plan.target_ids.windows(2) {
            assert!(w[0].owner_tier() <= w[1].owner_tier());
        }
        assert!(plan.per_ctrl_effects[0].pre_nonlinear);
        assert!(plan.per_ctrl_effects[1].post_nonlinear);
        assert!(plan.per_ctrl_effects[2].quantizer);
        assert!(
            plan.target_kinds
                .iter()
                .any(|k| matches!(k, AfarsTargetKind::PooledQ { .. }))
        );

        // Exercise dynamics, transport/delay/freeze, carrier LFO/Op-P, and stereo G_di routing arms.
        let mut rich_board = board.clone();
        rich_board.has_active_dynamics = true;
        rich_board.has_active_transport = true;
        rich_board.has_active_pooled_p = true;
        rich_board.needs_parallel_gdi = true;
        rich_board.board_model.transport_quads[0].g_loop = 0.35;
        rich_board.board_model.transport_quads[0].input_gains = [0.4; 4];
        rich_board.board_model.transport_quads[0].delay_samples = [96.0; 4];
        rich_board.board_model.pooled_p.phasor_freq_hz[0] = 2.5;
        if let Some(p1) = rich_board.stem_profiles.get_mut(1) {
            p1.crest_ratio += 0.45;
            p1.peak_delay_48k = 240.0;
            p1.delay_strength = 12.0;
            p1.lfo_rate_hz = 3.5;
            p1.lfo_depth_score = 0.45;
            p1.has_pooled_p = true;
        }
        let mut rich_stems = stems;
        rich_stems[1].freeze_hold_window = Some((1_024, 2_048));
        let rich_plan = route_controls_from_audio_observables(
            &rich_board,
            &rich_stems,
            &meta,
            Tier::Ultra,
            true,
        );
        assert!(rich_plan.target_ids.len() <= AFARS_MAX_TARGETS);
        assert!(
            rich_plan
                .target_kinds
                .iter()
                .any(|k| matches!(k, AfarsTargetKind::StripD { .. }))
        );
        assert!(
            rich_plan
                .target_kinds
                .iter()
                .any(|k| matches!(k, AfarsTargetKind::OpTQuad { .. }))
        );
        assert!(
            rich_plan
                .target_kinds
                .iter()
                .any(|k| matches!(k, AfarsTargetKind::GDi { .. }))
        );
        assert!(
            rich_plan
                .target_kinds
                .iter()
                .any(|k| matches!(k, AfarsTargetKind::PooledPPhasorRateOct))
        );
    }
}
