#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Repeatability-aware `8-Domain` 4-tier composite `UattScore` gating and
//! `ControlLeverageAnchor` floor helpers for `spectral_bus` (`ADR-0029` Pillar 5).

use dnam_engine::schema::DnamError;
use dnam_train::perceptual::UattRepeatabilityBaseline;
use dnam_train::perceptual::loss::dual_weights::{
    MAX_ULTRA_UATT_SCORE_REGRESSION_DB, uatt_score_db,
};
use dnam_train::perceptual::loss::{
    SharedUattLossEvaluator, UattLossConfig, build_dry_guide_signal,
};
use dnam_train::{
    ControlLeverageAnchor, SonaModelF64, StereoTrainingPairs, all_active_probe_weights,
    encode_model_to_dnam_bin,
};
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

use super::builder::map_err;

/// Canonical 4-tier composite weights `[Lite, Full, Pro, Ultra]` (`dnam_train::MATRYOSHKA_TIER_WEIGHTS`).
pub(super) const SPECTRAL_BUS_TIER_WEIGHTS: [f64; 4] = [0.15, 0.20, 0.25, 0.40];
/// Parsimony tolerance in `UattScore_dB` favoring pure `Arena 0` spectral bus over hybrid.
pub(super) const SPECTRAL_BUS_PURE_PARSIMONY_TOL_DB: f64 = 0.50;
/// Maximum allowed per-tier `UattScore_dB` regression (`ADR-0029` §2.1).
pub(super) const SPECTRAL_BUS_MAX_ULTRA_REGRESS_DB: f64 = MAX_ULTRA_UATT_SCORE_REGRESSION_DB;
/// Composite `UattScore_dB` margin above `base` within which nonlinear residual polish still runs.
const SPECTRAL_BUS_POLISH_TRIGGER_MARGIN_DB: f64 = 3.0;

const ANCHOR_DISCOVERY_FLOOR_FRACTION: f64 = 0.25;
const ANCHOR_FLOOR_MIN: f64 = 1.0e-4;
const ANCHOR_FLOOR_MAX: f64 = 0.25;
const ANCHOR_INIT_WEIGHT: f64 = 0.05;
const ANCHOR_HARD_FLOOR_RATIO: f64 = 0.25;

const _: () = assert!(
    SPECTRAL_BUS_TIER_WEIGHTS[0] > 0.0
        && SPECTRAL_BUS_TIER_WEIGHTS[1] > 0.0
        && SPECTRAL_BUS_TIER_WEIGHTS[2] > 0.0
        && SPECTRAL_BUS_TIER_WEIGHTS[3] > 0.0
        && (SPECTRAL_BUS_TIER_WEIGHTS[0]
            + SPECTRAL_BUS_TIER_WEIGHTS[1]
            + SPECTRAL_BUS_TIER_WEIGHTS[2]
            + SPECTRAL_BUS_TIER_WEIGHTS[3]
            - 1.0)
            .abs()
            < 1.0e-12
        && SPECTRAL_BUS_PURE_PARSIMONY_TOL_DB > 0.0
        && SPECTRAL_BUS_MAX_ULTRA_REGRESS_DB == 0.25
        && SPECTRAL_BUS_POLISH_TRIGGER_MARGIN_DB > 0.0
        && ANCHOR_HARD_FLOOR_RATIO == 0.25
        && ANCHOR_FLOOR_MIN > 0.0
        && ANCHOR_FLOOR_MIN < ANCHOR_FLOOR_MAX
);

/// Repeatability-aware 4-tier composite `UattScore` evaluator bound to `StarCenter` target audio.
pub(super) struct SpectralBusUattEvaluator<'a> {
    pub(super) pairs: &'a StereoTrainingPairs<'a>,
    pub(super) aligned_len: usize,
    is_stereo: bool,
    loss_eval: SharedUattLossEvaluator,
}

impl<'a> SpectralBusUattEvaluator<'a> {
    /// Builds a [`SpectralBusUattEvaluator`] over `pairs` using `build_dry_guide_signal` and optional
    /// empirical `RepeatabilityBaseline` (matching `cond_metric.rs`).
    pub(super) fn new(
        pairs: &'a StereoTrainingPairs<'a>,
        warmup: usize,
        sample_rate_hz: f64,
        repeatability: Option<&'a UattRepeatabilityBaseline>,
        single_input: bool,
        is_stereo: bool,
    ) -> Result<Self, DnamError> {
        let aligned_len = pairs.aligned_len();
        let w = warmup.min(aligned_len.saturating_sub(4));
        let in_l = &pairs.in_l[..aligned_len];
        let in_r = &pairs.in_r[..aligned_len];
        let tgt_l = &pairs.target_l[..aligned_len];
        let tgt_r = &pairs.target_r[..aligned_len];
        let dry_guide = build_dry_guide_signal(in_l, in_r, single_input);
        let sr = if sample_rate_hz.is_finite() && sample_rate_hz > 0.0 {
            sample_rate_hz
        } else {
            48_000.0
        };
        let loss_eval = SharedUattLossEvaluator::new_with_repeatability(
            &dry_guide,
            tgt_l,
            tgt_r,
            repeatability,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup: w,
                is_stereo,
                single_input,
                ..UattLossConfig::default()
            },
        )
        .map_err(map_err)?;
        Ok(Self {
            pairs,
            aligned_len,
            is_stereo,
            loss_eval,
        })
    }

    /// Evaluates `[Lite, Full, Pro, Ultra]` deterministic `SonaVm` renders via
    /// `eval_forward_snapshot` + `uatt_score_db`.
    pub(super) fn eval_vm_all_tier_scores(
        &self,
        model: &SonaModelF64,
    ) -> Result<[f64; 4], DnamError> {
        let n = self.aligned_len;
        let bin = encode_model_to_dnam_bin(
            model,
            dnam_train::Pass5EmitConfig {
                calibrate_lufs_trims: false,
                ..dnam_train::Pass5EmitConfig::default()
            },
        )
        .map_err(map_err)?;
        let in_l32: Vec<f32> = self.pairs.in_l[..n].iter().map(|&v| v as f32).collect();
        let in_r32: Vec<f32> = self.pairs.in_r[..n].iter().map(|&v| v as f32).collect();

        let active_mask = self.loss_eval.active_domain_mask();
        let probe = all_active_probe_weights(self.is_stereo);
        let need_bands = probe.needs_bands() && active_mask[1..].iter().any(|&a| a);

        let eval_tier = |tier: Tier| -> Result<f64, DnamError> {
            let mut vm = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(
                &bin,
                tier,
                model.sample_rate_hz as f32,
            )
            .map_err(map_err)?;
            let lat = vm.get_latency_samples();
            let mut pad_l = in_l32.clone();
            pad_l.resize(n + lat, 0.0);
            let mut pad_r = in_r32.clone();
            pad_r.resize(n + lat, 0.0);
            let (mut ol, mut or) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
            vm.process_block(&pad_l, &pad_r, &mut ol, &mut or)
                .map_err(map_err)?;
            let pred_l: Vec<f64> = ol[lat..lat + n].iter().copied().map(f64::from).collect();
            let pred_r: Vec<f64> = or[lat..lat + n].iter().copied().map(f64::from).collect();
            let snap = self
                .loss_eval
                .eval_forward_snapshot(&pred_l, &pred_r, need_bands)
                .map_err(map_err)?;
            Ok(uatt_score_db(tier, &snap.raw, active_mask))
        };

        #[cfg(not(target_arch = "wasm32"))]
        {
            let results: [Result<f64, DnamError>; 4] = std::thread::scope(|s| {
                let h0 = s.spawn(|| eval_tier(Tier::Lite));
                let h1 = s.spawn(|| eval_tier(Tier::Full));
                let h2 = s.spawn(|| eval_tier(Tier::Pro));
                let r3 = eval_tier(Tier::Ultra);
                let map_panic = |_| {
                    DnamError::SchemaValidationError("spectral_bus tier worker panicked".into())
                };
                [
                    h0.join().unwrap_or_else(|e| Err(map_panic(e))),
                    h1.join().unwrap_or_else(|e| Err(map_panic(e))),
                    h2.join().unwrap_or_else(|e| Err(map_panic(e))),
                    r3,
                ]
            });
            let [r0, r1, r2, r3] = results;
            Ok([r0?, r1?, r2?, r3?])
        }

        #[cfg(target_arch = "wasm32")]
        {
            let mut scores = [f64::INFINITY; 4];
            for (idx, tier) in [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra]
                .into_iter()
                .enumerate()
            {
                scores[idx] = eval_tier(tier)?;
            }
            Ok(scores)
        }
    }
}

/// Computes normalized `[Lite, Full, Pro, Ultra]` composite `UattScore_dB`.
#[inline]
#[must_use]
pub(super) fn composite_uatt_score_db(scores: [f64; 4]) -> f64 {
    SPECTRAL_BUS_TIER_WEIGHTS[0] * scores[0]
        + SPECTRAL_BUS_TIER_WEIGHTS[1] * scores[1]
        + SPECTRAL_BUS_TIER_WEIGHTS[2] * scores[2]
        + SPECTRAL_BUS_TIER_WEIGHTS[3] * scores[3]
}

#[inline]
#[must_use]
pub(super) fn all_tiers_finite(scores: [f64; 4]) -> bool {
    scores.into_iter().all(f64::is_finite)
}

/// Returns `true` iff pure `Arena 0` spectral bus `cand1` should be preferred over `best_hybrid`
/// (`composite(cand1) <= composite(best_hybrid) + 0.50` and `cand1[t] <= best_hybrid[t] + 0.50`
/// for all `t in 0..4`).
#[inline]
#[must_use]
pub(super) fn should_prefer_pure_uatt(cand1: [f64; 4], best_hybrid: [f64; 4]) -> bool {
    if !all_tiers_finite(cand1) {
        return false;
    }
    if !all_tiers_finite(best_hybrid) {
        return true;
    }
    composite_uatt_score_db(cand1)
        <= composite_uatt_score_db(best_hybrid) + SPECTRAL_BUS_PURE_PARSIMONY_TOL_DB
        && (0..4).all(|t| cand1[t] <= best_hybrid[t] + SPECTRAL_BUS_PURE_PARSIMONY_TOL_DB)
}

/// Returns `true` iff `cand` should be chosen over `cur` under the 4-tier non-regression gate
/// relative to `base`: gate-passing candidates always beat gate-failing ones before comparing
/// finite 4-tier composite `UattScore_dB`.
#[inline]
#[must_use]
pub(super) fn should_prefer_candidate_uatt(cand: [f64; 4], cur: [f64; 4], base: [f64; 4]) -> bool {
    let cand_ok = should_commit_spectral_bus_uatt(cand, base);
    let cur_ok = should_commit_spectral_bus_uatt(cur, base);
    (cand_ok && !cur_ok)
        || (cand_ok == cur_ok
            && all_tiers_finite(cand)
            && (!all_tiers_finite(cur)
                || composite_uatt_score_db(cand) < composite_uatt_score_db(cur)))
}

/// Returns `true` iff `chosen` improves 4-tier composite `UattScore_dB` relative to `base` without
/// regressing any tier `0..4` beyond `SPECTRAL_BUS_MAX_ULTRA_REGRESS_DB` (`0.25 dB`).
#[inline]
#[must_use]
pub(super) fn should_commit_spectral_bus_uatt(chosen: [f64; 4], base: [f64; 4]) -> bool {
    if !all_tiers_finite(chosen) {
        return false;
    }
    if !all_tiers_finite(base) {
        return true;
    }
    composite_uatt_score_db(chosen) < composite_uatt_score_db(base)
        && (0..4).all(|t| chosen[t] <= base[t] + SPECTRAL_BUS_MAX_ULTRA_REGRESS_DB)
}

/// Computes `(adaa_drive^2 + out_gain^2, sum_{col=0..12} w_ro[lane][col]^2)` for `Arena 0` `lane`.
#[inline]
#[must_use]
pub(in crate::solver::stage_b_backbone) fn lane_carrier_and_readout_sq(
    model: &SonaModelF64,
    lane: usize,
) -> (f64, f64) {
    let q = lane / 4;
    let c = lane % 4;
    let quad = &model.core_quads[q];
    let c_l = quad.adaa_drive[c] * quad.adaa_drive[c] + quad.out_gain[c] * quad.out_gain[c];
    let mut r_l = 0.0_f64;
    for col in 0..12 {
        let w = model.w_ro[lane][col];
        r_l += w * w;
    }
    (c_l, r_l)
}

/// Returns `true` iff `anchor_opt` is `None` or every active `Arena 0` lane maintains at least
/// `0.25 * floor_c[l]` carrier energy and `0.25 * floor_r[l]` readout energy across both top-level
/// `w_ro` and any populated `tier_overrides[t].w_ro[..][6..12]`.
#[must_use]
pub(in crate::solver::stage_b_backbone) fn preserves_control_leverage_floors(
    anchor_opt: Option<&ControlLeverageAnchor>,
    model: &SonaModelF64,
) -> bool {
    let Some(anchor) = anchor_opt else {
        return true;
    };
    for lane in 0..16 {
        if !anchor.active_lane_mask[lane] {
            continue;
        }
        let (c_l, r_l) = lane_carrier_and_readout_sq(model, lane);
        let floor_c = ANCHOR_HARD_FLOOR_RATIO * anchor.lane_floor_carrier_sq[lane];
        let floor_r = ANCHOR_HARD_FLOOR_RATIO * anchor.lane_floor_readout_sq[lane];
        if c_l < floor_c || r_l < floor_r {
            return false;
        }
        for ovr in model.tier_overrides.iter().flatten() {
            let tier_r_l: f64 = model.w_ro[lane][..6]
                .iter()
                .chain(&ovr.w_ro[lane][6..12])
                .map(|&w| w * w)
                .sum();
            if tier_r_l < floor_r {
                return false;
            }
        }
    }
    true
}

/// Remaps `anchor` cleanly onto committed pure-bus `cand1` lanes (`q * 4 + 3` for `q in 0..4`),
/// zeroing cleared non-bus lanes so subsequent `Pass 2D` optimization never fights `cand1`.
pub(super) fn remap_control_leverage_anchor_to_bus_lanes(
    anchor: &mut ControlLeverageAnchor,
    committed: &SonaModelF64,
) {
    anchor.active_lane_mask = [false; 16];
    anchor.lane_floor_carrier_sq = [0.0; 16];
    anchor.lane_floor_readout_sq = [0.0; 16];
    for q in 0..4 {
        let lane = q * 4 + 3;
        let (c_l, r_l) = lane_carrier_and_readout_sq(committed, lane);
        anchor.active_lane_mask[lane] = true;
        anchor.lane_floor_carrier_sq[lane] =
            (ANCHOR_DISCOVERY_FLOOR_FRACTION * c_l).clamp(ANCHOR_FLOOR_MIN, ANCHOR_FLOOR_MAX);
        anchor.lane_floor_readout_sq[lane] =
            (ANCHOR_DISCOVERY_FLOOR_FRACTION * r_l).clamp(ANCHOR_FLOOR_MIN, ANCHOR_FLOOR_MAX);
    }
    if !anchor.anchor_weight.is_finite() || anchor.anchor_weight <= 0.0 {
        anchor.anchor_weight = ANCHOR_INIT_WEIGHT;
    }
}

/// Repeatability- and leverage-anchor-aware options for
/// [`super::try_apply_spectral_control_bus_pass3_with_repeatability`].
#[derive(Debug)]
pub(crate) struct SpectralBusRepeatabilityOpts<'a> {
    pub pivot_hz: f64,
    pub skip_spectral_refine: bool,
    pub repeatability: Option<&'a UattRepeatabilityBaseline>,
    pub single_input: bool,
    pub is_stereo: bool,
    pub control_leverage_anchor: Option<&'a mut ControlLeverageAnchor>,
}

#[inline]
#[must_use]
fn should_try_polish(scores: [f64; 4], base_scores: [f64; 4]) -> bool {
    all_tiers_finite(scores)
        && all_tiers_finite(base_scores)
        && composite_uatt_score_db(scores)
            <= composite_uatt_score_db(base_scores) + SPECTRAL_BUS_POLISH_TRIGGER_MARGIN_DB
}

/// Executes candidate solving (`cand1` pure bus, `best_hybrid` with anchored-lane exclusion,
/// and `zero_sum_hybrid` fallback on quiet lanes) and commits onto `model` iff 4-tier composite
/// `UattScore` improves without violating `MAX_ULTRA_UATT_SCORE_REGRESSION_DB` on any tier `0..4`
/// or `ControlLeverageAnchor` floors.
pub(super) fn run_spectral_bus_uatt_gate(
    runner: &dnam_train::TrainRunner,
    model: &mut SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    warmup: usize,
    mut opts: SpectralBusRepeatabilityOpts<'_>,
) -> Result<bool, DnamError> {
    let gate_eval = SpectralBusUattEvaluator::new(
        pairs,
        warmup,
        model.sample_rate_hz,
        opts.repeatability,
        opts.single_input,
        opts.is_stereo,
    )?;
    let base_scores = gate_eval.eval_vm_all_tier_scores(model)?;
    let cand1 = super::builder::solve_spectral_bus_model(
        runner,
        model,
        pairs,
        warmup,
        opts.pivot_hz,
        true,
        opts.skip_spectral_refine,
        None,
    )?;
    let scores1 = gate_eval.eval_vm_all_tier_scores(&cand1)?;
    let excluded_mask = opts
        .control_leverage_anchor
        .as_deref()
        .map(|a| &a.active_lane_mask);
    let mut best_preserved: Option<(SonaModelF64, [f64; 4])> = None;
    for zero_direct_s2_hp in [true, false] {
        if let Some(cand_p) = super::preserved_hybrid::solve_preserved_spectral_bus_hybrid(
            runner,
            model,
            pairs,
            warmup,
            opts.pivot_hz,
            excluded_mask,
            zero_direct_s2_hp,
        )? {
            let cand_scores = if preserves_control_leverage_floors(
                opts.control_leverage_anchor.as_deref(),
                &cand_p,
            ) {
                gate_eval.eval_vm_all_tier_scores(&cand_p)?
            } else {
                [f64::INFINITY; 4]
            };
            let take = match best_preserved {
                None => true,
                Some((_, cur_scores)) => {
                    should_prefer_candidate_uatt(cand_scores, cur_scores, base_scores)
                }
            };
            if take {
                best_preserved = Some((cand_p, cand_scores));
            }
            if should_commit_spectral_bus_uatt(cand_scores, base_scores) {
                break;
            }
        }
    }
    let varpro_hybrid = super::builder::solve_spectral_bus_model(
        runner,
        model,
        pairs,
        warmup,
        opts.pivot_hz,
        false,
        opts.skip_spectral_refine,
        excluded_mask,
    )?;
    let varpro_scores = if preserves_control_leverage_floors(
        opts.control_leverage_anchor.as_deref(),
        &varpro_hybrid,
    ) {
        gate_eval.eval_vm_all_tier_scores(&varpro_hybrid)?
    } else {
        [f64::INFINITY; 4]
    };
    let (best_hybrid, best_hybrid_scores) = match best_preserved {
        Some((p_model, p_scores))
            if should_prefer_candidate_uatt(p_scores, varpro_scores, base_scores) =>
        {
            (p_model, p_scores)
        }
        _ => (varpro_hybrid, varpro_scores),
    };
    let prefer_pure = should_prefer_pure_uatt(scores1, best_hybrid_scores);
    let (mut chosen, mut chosen_scores, mut chosen_is_pure, alt_pair) = if prefer_pure {
        (
            cand1,
            scores1,
            true,
            (best_hybrid, best_hybrid_scores, false),
        )
    } else {
        (
            best_hybrid,
            best_hybrid_scores,
            false,
            (cand1, scores1, true),
        )
    };
    if !should_commit_spectral_bus_uatt(chosen_scores, base_scores)
        && should_try_polish(chosen_scores, base_scores)
        && let Some((polished, polished_scores)) =
            super::polish::polish_spectral_bus_nonlinear_residual(
                runner,
                &gate_eval,
                &chosen,
                chosen_scores,
                base_scores,
                chosen_is_pure,
                opts.control_leverage_anchor.as_deref(),
            )?
    {
        chosen = polished;
        chosen_scores = polished_scores;
    }
    if !should_commit_spectral_bus_uatt(chosen_scores, base_scores) {
        let (alt, alt_scores, alt_is_pure) = alt_pair;
        if should_commit_spectral_bus_uatt(alt_scores, base_scores) {
            chosen = alt;
            chosen_scores = alt_scores;
            chosen_is_pure = alt_is_pure;
        } else if should_try_polish(alt_scores, base_scores)
            && let Some((polished, polished_scores)) =
                super::polish::polish_spectral_bus_nonlinear_residual(
                    runner,
                    &gate_eval,
                    &alt,
                    alt_scores,
                    base_scores,
                    alt_is_pure,
                    opts.control_leverage_anchor.as_deref(),
                )?
        {
            chosen = polished;
            chosen_scores = polished_scores;
            chosen_is_pure = alt_is_pure;
        }
    }
    if should_commit_spectral_bus_uatt(chosen_scores, base_scores) {
        if chosen_is_pure && let Some(anchor) = opts.control_leverage_anchor.as_deref_mut() {
            remap_control_leverage_anchor_to_bus_lanes(anchor, &chosen);
        }
        *model = chosen;
        Ok(true)
    } else {
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_train::perceptual::loss::dual_weights::N_DUAL_DOMAINS;
    use dnam_train::perceptual::loss::{UattDomainRawLoss, uatt_score_db};

    use super::*;

    #[test]
    fn test_composite_uatt_gating_commits_strong_net_gain_and_rejects_ultra_regression() {
        // Synthetic comparison matching ADR-0029 Pillar 5: strong PhaseLock (-44.15 vs -16.86 dB)
        // and LTAS (0.029 vs 3.194 dB) commits cleanly even if a secondary band drifts slightly,
        // whereas regressing Ultra past MAX_ULTRA_UATT_SCORE_REGRESSION_DB (0.25 dB) is rejected.
        let sr = 48_000.0_f64;
        let n = 1_024_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.25 * (TAU * 320.0 * (i as f64) / sr).sin())
            .collect();
        let tgt_l: Vec<f64> = in_l.iter().map(|&x| 0.8 * x).collect();
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_l,
            target_l: &tgt_l,
            target_r: &tgt_l,
        };
        let eval = SpectralBusUattEvaluator::new(&pairs, 128, sr, None, true, false)
            .expect("evaluator builds");
        let mut base_model = SonaModelF64::new(sr);
        base_model.direct_s2_u_gain = [0.2, 0.2];
        let base_scores = eval.eval_vm_all_tier_scores(&base_model).unwrap();

        let mut improved_model = base_model.clone();
        improved_model.direct_s2_u_gain = [0.8, 0.8];
        let cand_scores = eval.eval_vm_all_tier_scores(&improved_model).unwrap();
        assert!(
            should_commit_spectral_bus_uatt(cand_scores, base_scores),
            "improved spectral bus must commit: cand={cand_scores:?}, base={base_scores:?}"
        );

        let base_raw = UattDomainRawLoss {
            phase_lock: 10.0_f64.powf(-16.86 / 10.0),
            ltas_erb: 3.194 * 3.194,
            dyn_env: 0.20 * 0.20,
            ..UattDomainRawLoss::default()
        };
        let cand_raw = UattDomainRawLoss {
            phase_lock: 10.0_f64.powf(-44.15 / 10.0),
            ltas_erb: 0.029 * 0.029,
            dyn_env: 0.45 * 0.45,
            ..UattDomainRawLoss::default()
        };
        let active = [true; N_DUAL_DOMAINS];
        let base_all = [
            uatt_score_db(Tier::Lite, &base_raw, active),
            uatt_score_db(Tier::Full, &base_raw, active),
            uatt_score_db(Tier::Pro, &base_raw, active),
            uatt_score_db(Tier::Ultra, &base_raw, active),
        ];
        let cand_all = [
            uatt_score_db(Tier::Lite, &cand_raw, active),
            uatt_score_db(Tier::Full, &cand_raw, active),
            uatt_score_db(Tier::Pro, &cand_raw, active),
            uatt_score_db(Tier::Ultra, &cand_raw, active),
        ];
        assert!(
            should_commit_spectral_bus_uatt(cand_all, base_all),
            "net >10 dB UattScore improvement must commit despite auxiliary dyn drift: cand={cand_all:?}, base={base_all:?}"
        );

        let regressed_ultra = [
            base_all[0] - 3.0,
            base_all[1] - 2.0,
            base_all[2] - 2.0,
            base_all[3] + 0.30,
        ];
        assert!(
            !should_commit_spectral_bus_uatt(regressed_ultra, base_all),
            "Ultra regression > 0.25 dB must reject commit"
        );
        let regressed_full = [
            base_all[0] - 3.0,
            base_all[1] + 0.30,
            base_all[2] - 2.0,
            base_all[3] - 3.0,
        ];
        assert!(
            !should_commit_spectral_bus_uatt(regressed_full, base_all),
            "Full regression > 0.25 dB must reject commit even when Lite and Ultra improve"
        );
        let regressed_pro = [
            base_all[0] - 3.0,
            base_all[1] - 2.0,
            base_all[2] + 0.30,
            base_all[3] - 3.0,
        ];
        assert!(
            !should_commit_spectral_bus_uatt(regressed_pro, base_all),
            "Pro regression > 0.25 dB must reject commit even when Lite and Ultra improve"
        );
        assert!(should_prefer_pure_uatt(cand_all.map(|v| v + 0.3), cand_all));
        assert!(!should_prefer_pure_uatt(
            [cand_all[0], cand_all[1] + 0.8, cand_all[2], cand_all[3]],
            cand_all
        ));
        assert!(!should_prefer_pure_uatt(
            [cand_all[0], cand_all[1], cand_all[2], cand_all[3] + 0.8],
            cand_all
        ));

        // Gate-aware hybrid selection (`best_preserved` vs `varpro_hybrid`): `best_preserved`
        // passes the 4-tier non-regression gate while `varpro_hybrid` achieves lower composite
        // yet violates +0.25 dB on Full/Pro — must prefer `best_preserved`.
        let base_hybrid = [-10.0, -10.0, -10.0, -10.0];
        let best_preserved = [-12.0, -10.1, -10.1, -12.0];
        let varpro_hybrid_bad_full = [-14.0, -9.70, -10.5, -14.0];
        let varpro_hybrid_bad_pro = [-14.0, -10.5, -9.70, -14.0];
        assert!(should_commit_spectral_bus_uatt(best_preserved, base_hybrid));
        assert!(!should_commit_spectral_bus_uatt(
            varpro_hybrid_bad_full,
            base_hybrid
        ));
        assert!(!should_commit_spectral_bus_uatt(
            varpro_hybrid_bad_pro,
            base_hybrid
        ));
        assert!(
            composite_uatt_score_db(varpro_hybrid_bad_full)
                < composite_uatt_score_db(best_preserved)
        );
        assert!(
            composite_uatt_score_db(varpro_hybrid_bad_pro)
                < composite_uatt_score_db(best_preserved)
        );
        assert!(should_prefer_candidate_uatt(
            best_preserved,
            varpro_hybrid_bad_full,
            base_hybrid
        ));
        assert!(should_prefer_candidate_uatt(
            best_preserved,
            varpro_hybrid_bad_pro,
            base_hybrid
        ));
        assert!(!should_prefer_candidate_uatt(
            varpro_hybrid_bad_full,
            best_preserved,
            base_hybrid
        ));
    }

    #[test]
    fn test_control_leverage_anchor_floor_preservation_and_cand1_remap() {
        let mut model = SonaModelF64::new(48_000.0);
        model.core_quads[0].adaa_drive[1] = 0.20;
        model.core_quads[0].out_gain[1] = 0.10;
        model.w_ro[1][6] = 0.25;
        let (c1, r1) = lane_carrier_and_readout_sq(&model, 1);
        let mut anchor = ControlLeverageAnchor::default();
        anchor.active_lane_mask[1] = true;
        anchor.lane_floor_carrier_sq[1] = 0.25 * c1;
        anchor.lane_floor_readout_sq[1] = 0.25 * r1;
        anchor.anchor_weight = 0.05;
        assert!(preserves_control_leverage_floors(Some(&anchor), &model));

        // Even with intact top-level w_ro, a collapsed tier_overrides[t].w_ro[lane][6..12] must fail.
        let mut collapsed_ovr = dnam_train::TierReadoutPrefixF64::default();
        collapsed_ovr.w_ro[1][6] = 0.01;
        model.tier_overrides[3] = Some(Box::new(collapsed_ovr));
        assert!(!preserves_control_leverage_floors(Some(&anchor), &model));
        model.tier_overrides[3] = None;

        model.w_ro[1][6] = 0.01;
        assert!(!preserves_control_leverage_floors(Some(&anchor), &model));

        // Pure-bus cand1 remap clears lane 1 and installs floors on committed bus lanes q * 4 + 3.
        let mut cand1 = SonaModelF64::new(48_000.0);
        for q in 0..4 {
            cand1.core_quads[q].adaa_drive[3] = 1.0 / 32.0;
            cand1.w_ro[q * 4 + 3][0] = 48.0;
        }
        remap_control_leverage_anchor_to_bus_lanes(&mut anchor, &cand1);
        assert!(!anchor.active_lane_mask[1]);
        assert!(anchor.active_lane_mask[3] && anchor.active_lane_mask[15]);
        assert!(preserves_control_leverage_floors(Some(&anchor), &cand1));
    }

    #[test]
    fn test_spectral_bus_rejects_ultra_regression_even_below_clear_floor() {
        let sr = 48_000.0_f64;
        let n = 1_024_usize;
        let warmup = 128_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.28 * (TAU * 220.0 * t).sin()
                    + 0.16 * (TAU * 1_100.0 * t).cos()
                    + 0.10 * (TAU * 3_800.0 * t).sin()
            })
            .collect();

        // Strong nonlinear `base` achieving ~-30 dB UattScore (< -12 dB), while a purely linear
        // spectral bus (`clear_non_bus_core = true` / zeroed `direct_s2_u_gain`) leaves nonlinear
        // residual around -14 dB (< -12 dB) and therefore regresses Ultra by > +10 dB!
        let mut base = SonaModelF64::new(sr);
        base.active_fir_taps = 4;
        base.direct_s2_u_gain = [0.75, 0.75];
        for q in 0..4 {
            base.core_quads[q].svf_g = [0.18, 0.30, 0.45, 0.65];
            base.core_quads[q].svf_k = [0.85; 4];
            base.core_quads[q].tone_dir = [0.5; 4];
            base.core_quads[q].in_mid_weight = [0.8; 4];
            base.core_quads[q].adaa_drive = [1.4; 4];
            for c in 0..4 {
                base.w_ro[q * 4 + c][6] = 0.08;
                base.w_ro[q * 4 + c][7] = 0.08;
            }
        }

        let base_bin = encode_model_to_dnam_bin(
            &base,
            dnam_train::Pass5EmitConfig {
                calibrate_lufs_trims: false,
                ..dnam_train::Pass5EmitConfig::default()
            },
        )
        .unwrap();
        let mut vm =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&base_bin, Tier::Ultra, sr as f32)
                .unwrap();
        let lat = vm.get_latency_samples();
        let mut pad: Vec<f32> = in_l.iter().map(|&v| v as f32).collect();
        pad.resize(n + lat, 0.0);
        let (mut ol, mut or) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
        vm.process_block(&pad, &pad, &mut ol, &mut or).unwrap();
        // Exact target from `base`: `base` already clears ~-50 dB (`<< -12 dB`), so NO spectral
        // bus rewrite can improve it; any `chosen` scoring `-12..-20 dB` would be a massive regression.
        let tgt_l: Vec<f64> = (0..n).map(|i| f64::from(ol[lat + i])).collect();
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_l,
            target_l: &tgt_l,
            target_r: &tgt_l,
        };
        let eval = SpectralBusUattEvaluator::new(&pairs, warmup, sr, None, true, false).unwrap();
        let pre_scores = eval.eval_vm_all_tier_scores(&base).unwrap();
        assert!(
            pre_scores[3] < -20.0,
            "expected strong base pre={pre_scores:?}"
        );

        let runner = dnam_train::TrainRunner::cpu();
        for skip_refine in [false, true] {
            let mut after = base.clone();
            let committed = run_spectral_bus_uatt_gate(
                &runner,
                &mut after,
                &pairs,
                warmup,
                SpectralBusRepeatabilityOpts {
                    pivot_hz: 1_000.0,
                    skip_spectral_refine: skip_refine,
                    repeatability: None,
                    single_input: true,
                    is_stereo: false,
                    control_leverage_anchor: None,
                },
            )
            .unwrap();
            let post_scores = eval.eval_vm_all_tier_scores(&after).unwrap();
            for (ti, (&post_t, &pre_t)) in post_scores.iter().zip(pre_scores.iter()).enumerate() {
                assert!(
                    post_t <= pre_t + SPECTRAL_BUS_MAX_ULTRA_REGRESS_DB,
                    "spectral_bus committed a tier {ti} UattScore regression (skip_refine={skip_refine})! committed={committed} pre={pre_scores:?} post={post_scores:?}"
                );
            }
        }
    }
}
