#![forbid(unsafe_code)]
//! Reordered `Pass 3` `G_ERB` readout warm-start gate (`UattScore` + condition-number
//! tie-breaker) and frozen-feature `STAT uplo='U'` contraction helpers (`ADR-0029` Pillar 5).

use dnam_engine::schema::DnamError;
use dnam_train::perceptual::{UattRepeatabilityBaseline, is_phase_coherent};
use dnam_train::solver::StereoTrainingPairs;
use dnam_train::solver::pass3_varpro::cond_metric::{
    NestedUattEvalConfig, PASS3_MAX_TIER_REGRESS_DB, compute_stat_digest_from_gram,
    eval_nested_uatt_scores_db, macro_capsule_len, max_tier_for_quads,
    should_commit_pass3_warm_start,
};
use dnam_train::{
    ControlLeverageAnchor, Pass3VarProOptions, SonaModelF64, TrainRunner, decode_dnam_bin_to_model,
    extract_stat_256d_gram, run_pass3_varpro_readout_with_options, uplo_u_packed_len,
};

use crate::proj::capsules::verify_proj_stat_uplo_u;

use super::spectral_bus::preserves_control_leverage_floors;
use super::stat_helpers::{build_stereo_buffers, map_stage_err, serialize_v3_stat_chunk_ultra};

const ANCHOR_READOUT_HARD_FLOOR_RATIO: f64 = 0.25;
const PASS3_PARETO_COMPOSITE_GAIN_SCALE: f64 = 0.25;
const PASS3_PARETO_COMPOSITE_GAIN_CAP_DB: f64 = 4.0;
const _: () = assert!(
    ANCHOR_READOUT_HARD_FLOOR_RATIO == 0.25
        && PASS3_PARETO_COMPOSITE_GAIN_SCALE == 0.25
        && PASS3_PARETO_COMPOSITE_GAIN_CAP_DB == 4.0
);

#[inline]
#[must_use]
fn should_commit_pass3_warm_start_pareto(
    pre_accept_obj: f64,
    cand_accept_obj: f64,
    pre_tiers: &[f64; 4],
    cand_tiers: &[f64; 4],
    max_tier: usize,
    pre_cond: f64,
    post_cond: f64,
) -> bool {
    if !should_commit_pass3_warm_start(pre_accept_obj, cand_accept_obj, pre_cond, post_cond) {
        return false;
    }
    let composite_gain_db = if pre_accept_obj.is_finite() && cand_accept_obj.is_finite() {
        (pre_accept_obj - cand_accept_obj).clamp(0.0, PASS3_PARETO_COMPOSITE_GAIN_CAP_DB)
    } else {
        0.0
    };
    let max_tier_regress_db =
        PASS3_MAX_TIER_REGRESS_DB + PASS3_PARETO_COMPOSITE_GAIN_SCALE * composite_gain_db;
    (0..=max_tier.min(3)).all(|t| {
        cand_tiers[t].is_finite()
            && (!pre_tiers[t].is_finite() || cand_tiers[t] <= pre_tiers[t] + max_tier_regress_db)
    })
}

/// Outcome of [`Pass3WarmStartGate::apply`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Pass3WarmStartOutcome {
    pub committed: bool,
    pub pre_cond_number: f64,
    pub post_cond_number: f64,
    pub pre_accept_obj: f64,
    pub cand_accept_obj: f64,
}

/// Configuration for gating `Pass 3` `G_ERB` readout warm-starts on the macro capsule.
pub(super) struct Pass3WarmStartGate<'a> {
    pub runner: &'a TrainRunner,
    pub pairs: StereoTrainingPairs<'a>,
    pub warmup: usize,
    pub repeatability: Option<&'a UattRepeatabilityBaseline>,
    pub single_input: bool,
    pub is_stereo: bool,
    pub fast_threshold_stop: bool,
    pub active_quads: usize,
    pub control_leverage_anchor: Option<&'a ControlLeverageAnchor>,
}

impl Pass3WarmStartGate<'_> {
    /// Runs `Pass 3` `G_ERB` readout warm-start and commits iff unweighted repeatability-normalized
    /// nested `UattScore` strictly improves OR stays within `+0.10 dB` with strictly lower readout
    /// Gram condition number; returns an exact no-op when `!is_phase_coherent(phase_coherence)`.
    pub(super) fn apply(
        &self,
        model: &mut SonaModelF64,
        pass3_opts: Pass3VarProOptions,
    ) -> Result<Pass3WarmStartOutcome, DnamError> {
        if !is_phase_coherent(pass3_opts.phase_coherence) {
            return Ok(Pass3WarmStartOutcome {
                committed: false,
                pre_cond_number: 1.0,
                post_cond_number: 1.0,
                pre_accept_obj: 0.0,
                cand_accept_obj: 0.0,
            });
        }
        let pre_model = model.clone();
        let report = run_pass3_varpro_readout_with_options(
            self.runner,
            model,
            &self.pairs,
            self.warmup,
            pass3_opts,
        )
        .map_err(map_stage_err)?;

        if let Some(anchor) = self.control_leverage_anchor {
            for (lane, &active) in anchor.active_lane_mask.iter().enumerate() {
                if !active {
                    continue;
                }
                let floor_r = ANCHOR_READOUT_HARD_FLOOR_RATIO * anchor.lane_floor_readout_sq[lane];
                let top_r_l: f64 = model.w_ro[lane].iter().map(|&w| w * w).sum();
                let top_collapsed = top_r_l < floor_r;
                if top_collapsed {
                    model.w_ro[lane] = pre_model.w_ro[lane];
                }
                for (ti, ovr_opt) in model.tier_overrides.iter_mut().enumerate() {
                    let Some(ovr) = ovr_opt.as_mut() else {
                        continue;
                    };
                    let ovr_r_l: f64 = model.w_ro[lane][..6]
                        .iter()
                        .chain(&ovr.w_ro[lane][6..12])
                        .map(|&w| w * w)
                        .sum();
                    if top_collapsed || ovr_r_l < floor_r {
                        ovr.w_ro[lane] = pre_model.tier_overrides[ti]
                            .as_ref()
                            .map_or(pre_model.w_ro[lane], |pre_ovr| pre_ovr.w_ro[lane]);
                    }
                }
            }
        }

        let n_macro = macro_capsule_len(
            model.sample_rate_hz,
            self.pairs.aligned_len(),
            self.fast_threshold_stop,
        );
        if n_macro <= self.warmup + 16 {
            let committed = preserves_control_leverage_floors(self.control_leverage_anchor, model);
            if !committed {
                *model = pre_model;
            }
            return Ok(Pass3WarmStartOutcome {
                committed,
                pre_cond_number: report.pre_readout_cond_number,
                post_cond_number: report.post_readout_cond_number,
                pre_accept_obj: 0.0,
                cand_accept_obj: 0.0,
            });
        }
        let macro_pairs = StereoTrainingPairs {
            in_l: &self.pairs.in_l[..n_macro],
            in_r: &self.pairs.in_r[..n_macro],
            target_l: &self.pairs.target_l[..n_macro],
            target_r: &self.pairs.target_r[..n_macro],
        };
        let max_tier = max_tier_for_quads(self.active_quads.clamp(1, 10));
        let eval_cfg = NestedUattEvalConfig {
            warmup: self.warmup,
            repeatability: self.repeatability,
            single_input: self.single_input,
            is_stereo: self.is_stereo,
            max_tier,
        };
        let (pre_accept_obj, pre_tiers) =
            eval_nested_uatt_scores_db(self.runner, &pre_model, &macro_pairs, eval_cfg)
                .map_err(map_stage_err)?;
        let (cand_accept_obj, cand_tiers) =
            eval_nested_uatt_scores_db(self.runner, model, &macro_pairs, eval_cfg)
                .map_err(map_stage_err)?;

        let committed = preserves_control_leverage_floors(self.control_leverage_anchor, model)
            && should_commit_pass3_warm_start_pareto(
                pre_accept_obj,
                cand_accept_obj,
                &pre_tiers,
                &cand_tiers,
                max_tier,
                report.pre_readout_cond_number,
                report.post_readout_cond_number,
            );
        if !committed {
            *model = pre_model;
        }
        Ok(Pass3WarmStartOutcome {
            committed,
            pre_cond_number: report.pre_readout_cond_number,
            post_cond_number: report.post_readout_cond_number,
            pre_accept_obj,
            cand_accept_obj,
        })
    }
}

pub(super) struct ContractedStatBundle {
    pub stat_bytes: Vec<u8>,
    pub packed_gram_256: Vec<f64>,
    pub cross_256: [[f64; 2]; 256],
    pub stat_gram_digest: [u8; 32],
}

/// Input slice and channel routing parameters for [`contract_stat_from_dnam_bin`].
#[derive(Clone, Copy)]
pub(super) struct StatContractionInput<'a> {
    pub mono_out: bool,
    pub dual_in: bool,
    pub dry_lr: &'a [[f32; 2]],
    pub wet_lr: &'a [[f32; 2]],
    pub active_samples: usize,
    pub warmup: usize,
    pub stride: usize,
}

/// Contracts wire-exact `256 × 256` `uplo='U'` `STAT` sufficient statistics directly from
/// `dnam_bin` (`PROJ_STAT_BYTES_ULTRA = 267,264 B`) alongside its canonical `hash_gram_input_v3_f32`
/// digest (`ADR-0029` Pillar 5).
pub(super) fn contract_stat_from_dnam_bin(
    runner: &TrainRunner,
    dnam_bin: &[u8],
    input: StatContractionInput<'_>,
) -> Result<ContractedStatBundle, DnamError> {
    let StatContractionInput {
        mono_out,
        dual_in,
        dry_lr,
        wet_lr,
        active_samples,
        warmup,
        stride,
    } = input;
    let (packed_gram_256, cross_256) = if active_samples > warmup + 1 {
        let model = Box::new(decode_dnam_bin_to_model(dnam_bin).map_err(map_stage_err)?);
        let (in_l, in_r, tgt_l, tgt_r) =
            build_stereo_buffers(dry_lr, wet_lr, mono_out, dual_in, active_samples);
        extract_stat_256d_gram(
            runner,
            &model,
            &StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt_l,
                target_r: &tgt_r,
            },
            warmup,
            stride.max(1),
        )
        .map_err(map_stage_err)?
    } else {
        (vec![0.0; uplo_u_packed_len(256)], [[0.0; 2]; 256])
    };
    let stat_bytes = serialize_v3_stat_chunk_ultra(&packed_gram_256, &cross_256);
    let _ = verify_proj_stat_uplo_u(&stat_bytes)?;
    let stat_gram_digest = compute_stat_digest_from_gram(&packed_gram_256, &cross_256);
    Ok(ContractedStatBundle {
        stat_bytes,
        packed_gram_256,
        cross_256,
        stat_gram_digest,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;
    use crate::proj::PROJ_STAT_BYTES_ULTRA;
    use crate::proj::schema::DnamProjManifest;
    use crate::proj::vault::initialize_backbone_dnam_bin_if_needed;
    use crate::solver::progress::TrainerProgressHandle;
    use crate::solver::stage_b_backbone::{
        StageBSolveConfig, solve_stage_b_backbone_with_progress,
    };
    use crate::solver::{ComputeBackendPreference, SolverQualityMode};

    #[test]
    fn test_pass3_warm_start_gate_incoherent_noop_and_commit_reject() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let n = 1_024_usize;
        let warmup = 64_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.30 * (TAU * 210.0 * t).sin() + 0.18 * (TAU * 1_150.0 * t + 0.5).cos()
            })
            .collect();
        let in_r = in_l.clone();
        let tgt_l: Vec<f64> = in_l.iter().map(|&x| 0.72 * x).collect();
        let tgt_r: Vec<f64> = in_r.iter().map(|&x| 0.65 * x).collect();

        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let gate = Pass3WarmStartGate {
            runner: &runner,
            pairs,
            warmup,
            repeatability: None,
            single_input: false,
            is_stereo: true,
            fast_threshold_stop: false,
            active_quads: 10,
            control_leverage_anchor: None,
        };

        // 1. Incoherent (`phase_coherence <= 0.15`) is an exact bit-for-bit no-op with cond (1.0, 1.0).
        let mut incoh_model = SonaModelF64::new(sr);
        incoh_model.direct_s2_u_gain = [0.42, -0.37];
        incoh_model.ro_pole_48k = 0.5;
        let snap_incoh = incoh_model.clone();
        let out_incoh = gate
            .apply(
                &mut incoh_model,
                Pass3VarProOptions {
                    phase_coherence: 0.12,
                    ..Pass3VarProOptions::default()
                },
            )
            .unwrap();
        assert!(!out_incoh.committed);
        assert_eq!(out_incoh.pre_cond_number, 1.0);
        assert_eq!(out_incoh.post_cond_number, 1.0);
        assert_eq!(incoh_model.direct_s2_u_gain, snap_incoh.direct_s2_u_gain);
        assert_eq!(incoh_model.ro_pole_48k, snap_incoh.ro_pole_48k);

        // 2. Coherent weak baseline commits cleanly and improves UattScore substantially.
        let mut weak_model = SonaModelF64::new(sr);
        weak_model.active_fir_taps = 64;
        weak_model.direct_s2_u_gain = [0.10, 0.10];
        let out_commit = gate
            .apply(&mut weak_model, Pass3VarProOptions::default())
            .unwrap();
        assert!(out_commit.committed);
        assert!(
            out_commit.cand_accept_obj < out_commit.pre_accept_obj - 6.0,
            "expected >6 dB improvement, pre={}, cand={}",
            out_commit.pre_accept_obj,
            out_commit.cand_accept_obj
        );
        assert!(out_commit.pre_cond_number.is_finite() && out_commit.pre_cond_number >= 1.0);
        assert!(out_commit.post_cond_number.is_finite() && out_commit.post_cond_number >= 1.0);

        // 3. Bounded Pareto decision gate blocks small-gain single-tier collapses (`+0.5 dB` when
        //    composite gains `0.1 dB`), allows large multi-tier Pareto repairs (`-5.0 dB` composite
        //    recovering broken lower tiers with `+0.49 dB` on one tier), and preserves rollback.
        let pre_t = [-20.0; 4];
        assert!(!should_commit_pass3_warm_start_pareto(
            -20.0, -19.8, &pre_t, &pre_t, 3, 12.0, 12.0
        ));
        assert!(!should_commit_pass3_warm_start_pareto(
            -20.0, -19.95, &pre_t, &pre_t, 3, 10.0, 15.0
        ));
        assert!(should_commit_pass3_warm_start_pareto(
            -20.0, -19.95, &pre_t, &pre_t, 3, 25.0, 12.0
        ));
        // Small composite gain (`0.1 dB`) rejects `+0.5 dB` regression on `Full` / `Pro` (`cap = 0.275 dB`).
        assert!(!should_commit_pass3_warm_start_pareto(
            -20.0,
            -20.1,
            &pre_t,
            &[-20.2, -19.50, -20.2, -20.2],
            3,
            12.0,
            12.0
        ));
        assert!(!should_commit_pass3_warm_start_pareto(
            -20.0,
            -20.1,
            &pre_t,
            &[-20.2, -20.1, -19.50, -20.2],
            3,
            12.0,
            12.0
        ));
        // Large composite repair (`-5.0 dB` composite gain -> cap `1.25 dB`) allows `+0.49 dB` on one tier.
        assert!(should_commit_pass3_warm_start_pareto(
            11.18,
            6.13,
            &[3.89, 15.21, 16.15, 8.80],
            &[1.94, 4.10, 5.24, 9.29],
            3,
            12.0,
            12.0
        ));
    }

    #[test]
    fn test_frozen_stat_parity_without_and_with_finalize_pass5_and_recontraction() {
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.sample_rate_train_hz = 48_000;
        let n = 2_048_usize;
        let dry: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let t = (i as f64) / 48_000.0;
                let s = (0.28 * (TAU * 240.0 * t).sin() + 0.16 * (TAU * 1_100.0 * t).cos()) as f32;
                [s, s]
            })
            .collect();
        let wet: Vec<[f32; 2]> = dry.iter().map(|&[l, r]| [0.70 * l, 0.65 * r]).collect();

        for finalize_pass5 in [false, true] {
            let mut dnam_bin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
            let out = solve_stage_b_backbone_with_progress(
                &manifest,
                &mut dnam_bin,
                &dry,
                &wet,
                n,
                StageBSolveConfig {
                    gram_frame_stride: 2,
                    preserve_existing_backbone: false,
                    quality_mode: SolverQualityMode::ThresholdStop {
                        target_slack_milli_db: 0,
                        max_polish_iters: 1,
                    },
                    backend_preference: ComputeBackendPreference::Cpu,
                    rep_profiles: None,
                    spectral_control_pivot_hz: None,
                    finalize_pass5,
                },
                &TrainerProgressHandle::default(),
            )
            .unwrap();
            assert_eq!(out.stat_bytes.len(), PROJ_STAT_BYTES_ULTRA);
            assert_eq!(verify_proj_stat_uplo_u(&out.stat_bytes).unwrap(), 256);

            // Emitted STAT must match `extract_stat_256d_gram` on the final wire-exact model.
            let warmup = crate::solver::canonical_eval_warmup(n).min(n.saturating_sub(1));
            let expected = contract_stat_from_dnam_bin(
                &TrainRunner::cpu(),
                &dnam_bin,
                StatContractionInput {
                    mono_out: false,
                    dual_in: true,
                    dry_lr: &dry,
                    wet_lr: &wet,
                    active_samples: n,
                    warmup,
                    stride: 2,
                },
            )
            .unwrap();
            assert_eq!(out.stat_bytes, expected.stat_bytes);
            assert_eq!(out.packed_gram_256, expected.packed_gram_256);
            assert_eq!(out.cross_256, expected.cross_256);
        }
    }

    #[test]
    fn test_stat_recontraction_guard_detects_tier_override_ultra_fallback() {
        use dnam_train::solver::pass3_varpro::cond_metric::ultra_weights_changed;
        use dnam_train::{
            Pass5EmitConfig, TierReadoutPrefixF64, encode_model_to_dnam_bin,
            run_pass5_emit_and_certify_with_repeatability,
        };
        let sr = 48_000.0_f64;
        let n = 1_024_usize;
        let warmup = 64_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.30 * (TAU * 220.0 * (i as f64) / sr).sin())
            .collect();
        let in_r = in_l.clone();
        let tgt_l: Vec<f64> = in_l.iter().map(|&x| 0.72 * x).collect();
        let tgt_r = tgt_l.clone();
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };

        let mut reg = SonaModelF64::new(sr);
        reg.active_fir_taps = 128;
        reg.active_kautz_pairs = 24;
        reg.prefix_override_needed = [false, true, true, true];
        let mut ov_good = TierReadoutPrefixF64 {
            pre_conv_u_gain: [0.8, 0.8],
            direct_s2_u_gain: [0.72, 0.72],
            ..Default::default()
        };
        ov_good.fir_l[0] = 0.0;
        let mut ov_bad = TierReadoutPrefixF64 {
            pre_conv_u_gain: [0.2, 0.2],
            direct_s2_u_gain: [1.5, 1.5],
            ..Default::default()
        };
        ov_bad.fir_l[0] = 0.0;
        reg.tier_overrides = [
            Some(Box::new(ov_good.clone())),
            Some(Box::new(ov_good.clone())),
            Some(Box::new(ov_good)),
            Some(Box::new(ov_bad)),
        ];
        reg.pre_conv_u_gain = [0.2, 0.2];
        reg.direct_s2_u_gain = [1.5, 1.5];
        reg.fir_l[0] = 0.0;

        let pre_bin = encode_model_to_dnam_bin(&reg, Pass5EmitConfig::default()).unwrap();
        let mut p5_model = decode_dnam_bin_to_model(&pre_bin).unwrap();
        let pre_p5 = p5_model.clone();
        let p5_res = run_pass5_emit_and_certify_with_repeatability(
            &mut p5_model,
            &pairs,
            warmup,
            Pass5EmitConfig::default(),
            None,
            None,
        )
        .unwrap();
        assert_eq!(p5_res.head_gain_scale, 1.0);
        let post_wire_model = decode_dnam_bin_to_model(&p5_res.dnam_bin).unwrap();
        let actual_stat_inputs_changed = ultra_weights_changed(&pre_p5, &post_wire_model);
        let detector_result = ultra_weights_changed(&pre_p5, &p5_model);
        assert_eq!(
            detector_result, actual_stat_inputs_changed,
            "STAT re-contraction guard missed tier_overrides[3] fallback: detector={detector_result} actual={actual_stat_inputs_changed} pre_pre_conv={:?} post_wire_pre_conv={:?}",
            pre_p5.pre_conv_u_gain, post_wire_model.pre_conv_u_gain
        );
    }

    #[test]
    fn test_pass3_warm_start_gate_preserves_control_leverage_anchor_lanes() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let n = 1_024_usize;
        let warmup = 64_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.28 * (TAU * 220.0 * t).sin() + 0.14 * (TAU * 1_120.0 * t).cos()
            })
            .collect();
        let tgt_l: Vec<f64> = in_l.iter().map(|&x| 0.72 * x).collect();
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_l,
            target_l: &tgt_l,
            target_r: &tgt_l,
        };

        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 64;
        model.core_quads[0].adaa_drive[1] = 0.22;
        model.core_quads[0].out_gain[1] = 0.12;
        model.w_ro[1][6] = 0.35;
        model.w_ro[1][7] = -0.25;
        let pre_w_ro_1 = model.w_ro[1];

        let mut anchor = ControlLeverageAnchor::default();
        anchor.active_lane_mask[1] = true;
        anchor.lane_floor_carrier_sq[1] = 0.25 * (0.22_f64 * 0.22 + 0.12 * 0.12);
        anchor.lane_floor_readout_sq[1] = 0.25 * (0.35_f64 * 0.35 + 0.25 * 0.25);
        anchor.anchor_weight = 0.05;

        let gate = Pass3WarmStartGate {
            runner: &runner,
            pairs,
            warmup,
            repeatability: None,
            single_input: true,
            is_stereo: false,
            fast_threshold_stop: false,
            active_quads: 10,
            control_leverage_anchor: Some(&anchor),
        };
        let _ = gate
            .apply(&mut model, Pass3VarProOptions::default())
            .unwrap();
        assert!(
            preserves_control_leverage_floors(Some(&anchor), &model),
            "Pass3WarmStartGate must never let Pass 3 collapse an active anchored Arena 0 lane"
        );
        let r_1: f64 = model.w_ro[1].iter().map(|&w| w * w).sum();
        let pre_r_1: f64 = pre_w_ro_1.iter().map(|&w| w * w).sum();
        assert!(
            r_1 >= ANCHOR_READOUT_HARD_FLOOR_RATIO * anchor.lane_floor_readout_sq[1]
                && pre_r_1 > 0.0
        );
        for ovr in model.tier_overrides.iter().flatten() {
            let ovr_r_1: f64 = model.w_ro[1][..6]
                .iter()
                .chain(&ovr.w_ro[1][6..12])
                .map(|&w| w * w)
                .sum();
            assert!(
                ovr_r_1 >= ANCHOR_READOUT_HARD_FLOOR_RATIO * anchor.lane_floor_readout_sq[1],
                "tier_overrides must never retain collapsed Pass 3 readout on anchored lane"
            );
        }
    }
}
