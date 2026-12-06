#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Repeatability-aware `8-Domain` composite `(Lite, Ultra)` `UattScore` gating and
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
    ControlLeverageAnchor, Pass3VarProOptions, Pass5EmitConfig, SonaModelF64, StereoTrainingPairs,
    TrainRunner, all_active_probe_weights, encode_model_to_dnam_bin,
    run_pass3_varpro_readout_with_options,
};
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

use super::builder::map_err;

/// Normalized `Lite` composite weight (`0.15 / 0.55`, matching `TIER_WEIGHTS[0]`).
pub(super) const SPECTRAL_BUS_LITE_WEIGHT: f64 = 0.15 / 0.55;
/// Normalized `Ultra` composite weight (`0.40 / 0.55`, matching `TIER_WEIGHTS[3]`).
pub(super) const SPECTRAL_BUS_ULTRA_WEIGHT: f64 = 0.40 / 0.55;
/// Parsimony tolerance in composite `UattScore_dB` favoring pure `Arena 0` spectral bus over hybrid.
pub(super) const SPECTRAL_BUS_PURE_PARSIMONY_TOL_DB: f64 = 0.50;
/// Maximum allowed `Ultra` `UattScore_dB` regression (`ADR-0029` §2.1).
pub(super) const SPECTRAL_BUS_MAX_ULTRA_REGRESS_DB: f64 = MAX_ULTRA_UATT_SCORE_REGRESSION_DB;

const ANCHOR_DISCOVERY_FLOOR_FRACTION: f64 = 0.25;
const ANCHOR_FLOOR_MIN: f64 = 1.0e-4;
const ANCHOR_FLOOR_MAX: f64 = 0.25;
const ANCHOR_INIT_WEIGHT: f64 = 0.05;
const ANCHOR_HARD_FLOOR_RATIO: f64 = 0.25;

const _: () = assert!(
    (SPECTRAL_BUS_LITE_WEIGHT + SPECTRAL_BUS_ULTRA_WEIGHT - 1.0).abs() < 1.0e-12
        && SPECTRAL_BUS_PURE_PARSIMONY_TOL_DB > 0.0
        && SPECTRAL_BUS_MAX_ULTRA_REGRESS_DB == 0.25
        && ANCHOR_HARD_FLOOR_RATIO == 0.25
        && ANCHOR_FLOOR_MIN > 0.0
        && ANCHOR_FLOOR_MIN < ANCHOR_FLOOR_MAX
);

/// Repeatability-aware composite `(Lite, Ultra)` `UattScore` evaluator bound to `StarCenter` target audio.
pub(super) struct SpectralBusUattEvaluator<'a> {
    pairs: &'a StereoTrainingPairs<'a>,
    aligned_len: usize,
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
        repeatability: Option<&UattRepeatabilityBaseline>,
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

    /// Evaluates `[Lite, Ultra]` deterministic `SonaVm` renders via `eval_forward_snapshot` +
    /// `uatt_score_db`.
    pub(super) fn eval_vm_lite_ultra_scores(
        &self,
        model: &SonaModelF64,
    ) -> Result<[f64; 2], DnamError> {
        let n = self.aligned_len;
        let bin = encode_model_to_dnam_bin(
            model,
            Pass5EmitConfig {
                calibrate_lufs_trims: false,
                ..Pass5EmitConfig::default()
            },
        )
        .map_err(map_err)?;
        let in_l32: Vec<f32> = self.pairs.in_l[..n].iter().map(|&v| v as f32).collect();
        let in_r32: Vec<f32> = self.pairs.in_r[..n].iter().map(|&v| v as f32).collect();

        let active_mask = self.loss_eval.active_domain_mask();
        let probe = all_active_probe_weights(self.is_stereo);
        let need_bands = probe.needs_bands() && active_mask[1..].iter().any(|&a| a);

        let mut scores = [f64::INFINITY; 2];
        for (idx, tier) in [Tier::Lite, Tier::Ultra].into_iter().enumerate() {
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
            scores[idx] = uatt_score_db(tier, &snap.raw, active_mask);
        }
        Ok(scores)
    }
}

/// Computes normalized `(Lite, Ultra)` composite `UattScore_dB`.
#[inline]
#[must_use]
pub(super) fn composite_uatt_score_db(scores: [f64; 2]) -> f64 {
    SPECTRAL_BUS_LITE_WEIGHT * scores[0] + SPECTRAL_BUS_ULTRA_WEIGHT * scores[1]
}

#[inline]
#[must_use]
fn pair_finite(scores: [f64; 2]) -> bool {
    scores[0].is_finite() && scores[1].is_finite()
}

/// Returns `true` iff pure `Arena 0` spectral bus `cand1` should be preferred over `best_hybrid`
/// (`composite(cand1) <= composite(best_hybrid) + 0.50` and `cand1[Ultra] <= best_hybrid[Ultra] + 0.50`).
#[inline]
#[must_use]
pub(super) fn should_prefer_pure_uatt(cand1: [f64; 2], best_hybrid: [f64; 2]) -> bool {
    if !pair_finite(cand1) {
        return false;
    }
    if !pair_finite(best_hybrid) {
        return true;
    }
    composite_uatt_score_db(cand1)
        <= composite_uatt_score_db(best_hybrid) + SPECTRAL_BUS_PURE_PARSIMONY_TOL_DB
        && cand1[1] <= best_hybrid[1] + SPECTRAL_BUS_PURE_PARSIMONY_TOL_DB
}

/// Returns `true` iff `chosen` improves composite `(Lite, Ultra)` `UattScore_dB` relative to `base`
/// without regressing `Ultra` beyond `SPECTRAL_BUS_MAX_ULTRA_REGRESS_DB` (`0.25 dB`).
#[inline]
#[must_use]
pub(super) fn should_commit_spectral_bus_uatt(chosen: [f64; 2], base: [f64; 2]) -> bool {
    if !pair_finite(chosen) {
        return false;
    }
    if !pair_finite(base) {
        return true;
    }
    composite_uatt_score_db(chosen) < composite_uatt_score_db(base)
        && chosen[1] <= base[1] + SPECTRAL_BUS_MAX_ULTRA_REGRESS_DB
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

/// Executes candidate solving (`cand1` pure bus vs `best_hybrid` with anchored-lane exclusion)
/// and commits onto `model` iff composite `(Lite, Ultra)` `UattScore` improves without violating
/// `MAX_ULTRA_UATT_SCORE_REGRESSION_DB` or `ControlLeverageAnchor` floors.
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
    let base_scores = gate_eval.eval_vm_lite_ultra_scores(model)?;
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
    let scores1 = gate_eval.eval_vm_lite_ultra_scores(&cand1)?;
    let excluded_mask = opts
        .control_leverage_anchor
        .as_deref()
        .map(|a| &a.active_lane_mask);
    let best_hybrid = super::builder::solve_spectral_bus_model(
        runner,
        model,
        pairs,
        warmup,
        opts.pivot_hz,
        false,
        opts.skip_spectral_refine,
        excluded_mask,
    )?;
    let best_hybrid_scores =
        if preserves_control_leverage_floors(opts.control_leverage_anchor.as_deref(), &best_hybrid)
        {
            gate_eval.eval_vm_lite_ultra_scores(&best_hybrid)?
        } else {
            [f64::INFINITY; 2]
        };
    let prefer_pure = should_prefer_pure_uatt(scores1, best_hybrid_scores);
    let (mut chosen, mut chosen_scores) = if prefer_pure {
        (cand1, scores1)
    } else {
        (best_hybrid, best_hybrid_scores)
    };
    if !should_commit_spectral_bus_uatt(chosen_scores, base_scores)
        && pair_finite(chosen_scores)
        && pair_finite(base_scores)
        && composite_uatt_score_db(chosen_scores) < composite_uatt_score_db(base_scores)
        && let Some((polished, polished_scores)) = polish_spectral_bus_nonlinear_residual(
            runner,
            &gate_eval,
            &chosen,
            chosen_scores,
            base_scores,
            prefer_pure,
            opts.control_leverage_anchor.as_deref(),
        )?
    {
        chosen = polished;
        chosen_scores = polished_scores;
    }
    if should_commit_spectral_bus_uatt(chosen_scores, base_scores) {
        if prefer_pure && let Some(anchor) = opts.control_leverage_anchor.as_deref_mut() {
            remap_control_leverage_anchor_to_bus_lanes(anchor, &chosen);
        }
        *model = chosen;
        Ok(true)
    } else {
        Ok(false)
    }
}

fn render_ultra_stereo_f64(
    pairs: &StereoTrainingPairs<'_>,
    model: &SonaModelF64,
) -> Result<(Vec<f64>, Vec<f64>), DnamError> {
    let n = pairs.aligned_len();
    let bin = encode_model_to_dnam_bin(
        model,
        Pass5EmitConfig {
            calibrate_lufs_trims: false,
            ..Pass5EmitConfig::default()
        },
    )
    .map_err(map_err)?;
    let mut vm = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(
        &bin,
        Tier::Ultra,
        model.sample_rate_hz as f32,
    )
    .map_err(map_err)?;
    let lat = vm.get_latency_samples();
    let mut pad_l: Vec<f32> = pairs.in_l[..n].iter().map(|&v| v as f32).collect();
    pad_l.resize(n + lat, 0.0);
    let mut pad_r: Vec<f32> = pairs.in_r[..n].iter().map(|&v| v as f32).collect();
    pad_r.resize(n + lat, 0.0);
    let (mut ol, mut or) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
    vm.process_block(&pad_l, &pad_r, &mut ol, &mut or)
        .map_err(map_err)?;
    let pred_l: Vec<f64> = ol[lat..lat + n].iter().copied().map(f64::from).collect();
    let pred_r: Vec<f64> = or[lat..lat + n].iter().copied().map(f64::from).collect();
    Ok((pred_l, pred_r))
}

/// Polishes `chosen` via exact least-squares nonlinear residual projection onto an idle `Arena 0`
/// saturator lane when `spectral_bus` already improves composite `(Lite, Ultra)` `UattScore_dB`
/// relative to `base_scores` yet `Ultra` trails `base_scores[1] + MAX_ULTRA_UATT_SCORE_REGRESSION_DB`.
fn polish_spectral_bus_nonlinear_residual(
    runner: &TrainRunner,
    gate_eval: &SpectralBusUattEvaluator<'_>,
    chosen: &SonaModelF64,
    chosen_scores: [f64; 2],
    base_scores: [f64; 2],
    pure_bus: bool,
    anchor: Option<&ControlLeverageAnchor>,
) -> Result<Option<(SonaModelF64, [f64; 2])>, DnamError> {
    let bus_gain = (super::DEDICATED_PRE_BAND_WEIGHT + super::DEDICATED_PRE_DIR_WEIGHT)
        * super::DEDICATED_ADAA_DRIVE;
    if bus_gain.abs() < 1.0e-9 {
        return Ok(None);
    }
    // Prefer an idle non-bus `Arena 0` lane in quads 1..3 (bypassing `front_svf[0]`) outside
    // any active `ControlLeverageAnchor`.
    let aux_lane = (4..16).chain(0..4).find(|&lane| {
        let is_bus = chosen.w_ro[lane][0].abs() > 0.5;
        let is_anchored = anchor.is_some_and(|a| a.active_lane_mask[lane]);
        let is_idle = chosen.w_ro[lane].iter().all(|&v| v.abs() < 1.0e-6)
            && chosen
                .tier_overrides
                .iter()
                .flatten()
                .all(|ov| ov.w_ro[lane].iter().all(|&v| v.abs() < 1.0e-6));
        !is_bus && !is_anchored && is_idle
    });
    let Some(lane) = aux_lane else {
        return Ok(None);
    };
    let q = lane / 4;
    let l_q = lane % 4;
    let n = gate_eval.aligned_len;
    let warmup = n / 8;
    let (base_l, base_r) = render_ultra_stereo_f64(gate_eval.pairs, chosen)?;

    let set_aux = |cand: &mut SonaModelF64, d: f64, wl: f64, wr: f64| {
        for (tile_idx, &(src_q, dst_q)) in dnam_kernels::SONA_V4_INTERBLOCK_TILES.iter().enumerate()
        {
            if tile_idx >= cand.tiles.len() {
                break;
            }
            if src_q == q {
                cand.tiles[tile_idx].w_odd_4x4[l_q].fill(0.0);
                cand.tiles[tile_idx].w_even_4x4[l_q].fill(0.0);
                cand.tiles[tile_idx].w_lru_4x4[l_q].fill(0.0);
            }
            if dst_q == q {
                for row in 0..4 {
                    cand.tiles[tile_idx].w_odd_4x4[row][l_q] = 0.0;
                    cand.tiles[tile_idx].w_even_4x4[row][l_q] = 0.0;
                    cand.tiles[tile_idx].w_lru_4x4[row][l_q] = 0.0;
                }
            }
        }
        cand.op_p_to_core[q][l_q] = 0.0;
        cand.phasor_to_core[q][l_q] = 0.0;
        let cq = &mut cand.core_quads[q];
        cq.svf_g[l_q] = 0.125;
        cq.svf_k[l_q] = core::f64::consts::FRAC_1_SQRT_2;
        cq.svf_k_nl[l_q] = 0.0;
        cq.sag_depth[l_q] = 0.0;
        cq.tone_lp[l_q] = 0.0;
        cq.tone_bp[l_q] = 0.0;
        cq.tone_hp[l_q] = 0.0;
        cq.tone_ap[l_q] = 0.0;
        cq.tone_dir[l_q] = 1.0;
        cq.lru_alpha_rel[l_q] = 0.0;
        cq.lru_alpha_atk[l_q] = 1.0;
        cq.lru_kappa[l_q] = 0.0;
        cq.lru_bias_drive[l_q] = 0.0;
        cq.lru_duhem_gamma[l_q] = 0.0;
        cq.lru_signed_mix[l_q] = 0.0;
        cq.lru_stereo_link[l_q] = 0.0;
        cq.wavefolder_mix[l_q] = 0.0;
        cq.glu_mix[l_q] = 0.0;
        cq.g0[l_q] = 1.0;
        cq.g_inf[l_q] = 1.0;
        cq.d_pre[l_q] = 0.0;
        cq.se_w_sq[l_q] = 0.0;
        cq.se_d_bus[l_q] = 0.0;
        cq.lin_mix[l_q] = 0.0;
        cq.out_gain[l_q] = 1.0;
        cq.in_mid_weight[l_q] = 1.0;
        cq.in_side_weight[l_q] = 1.0;
        cq.rect_sign[l_q] = 1.0;
        cq.adaa_drive[l_q] = d;
        cand.w_ro[lane] = [0.0; 12];
        cand.w_ro[lane][0] = wl;
        cand.w_ro[lane][1] = wr;
        let scale_l = bus_gain / (bus_gain + wl * d);
        let scale_r = bus_gain / (bus_gain + wr * d);
        for k in 0..cand.fir_l.len() {
            cand.fir_l[k] = chosen.fir_l[k] * scale_l;
            cand.fir_r[k] = chosen.fir_r[k] * scale_r;
        }
        for (kp, base_kp) in cand.kautz.iter_mut().zip(&chosen.kautz) {
            kp.c_re_l = base_kp.c_re_l * scale_l;
            kp.c_im_l = base_kp.c_im_l * scale_l;
            kp.c_re_r = base_kp.c_re_r * scale_r;
            kp.c_im_r = base_kp.c_im_r * scale_r;
        }
        for (ti, ov_slot) in cand.tier_overrides.iter_mut().enumerate() {
            if let (Some(ov), Some(base_ov)) =
                (ov_slot.as_deref_mut(), chosen.tier_overrides[ti].as_deref())
            {
                ov.w_ro[lane] = [0.0; 12];
                ov.w_ro[lane][0] = wl;
                ov.w_ro[lane][1] = wr;
                for k in 0..ov.fir_l.len() {
                    ov.fir_l[k] = base_ov.fir_l[k] * scale_l;
                    ov.fir_r[k] = base_ov.fir_r[k] * scale_r;
                }
                for m in 0..ov.kautz_c_re_l.len() {
                    ov.kautz_c_re_l[m] = base_ov.kautz_c_re_l[m] * scale_l;
                    ov.kautz_c_im_l[m] = base_ov.kautz_c_im_l[m] * scale_l;
                    ov.kautz_c_re_r[m] = base_ov.kautz_c_re_r[m] * scale_r;
                    ov.kautz_c_im_r[m] = base_ov.kautz_c_im_r[m] * scale_r;
                }
            }
        }
    };

    let mut best_model = chosen.clone();
    let mut best_scores = chosen_scores;
    for &d in &[0.5_f64, 1.0, 2.0] {
        let probe_w = 0.5_f64 / d;
        let probe_scale = bus_gain / (bus_gain + probe_w * d);
        let mut probe = chosen.clone();
        set_aux(&mut probe, d, probe_w, probe_w);
        let (probe_l, probe_r) = render_ultra_stereo_f64(gate_eval.pairs, &probe)?;
        let (mut num_l, mut den_l, mut num_r, mut den_r) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for t in warmup.min(n)..n {
            let ph_l = probe_l[t] - base_l[t];
            let res_l = gate_eval.pairs.target_l[t] - base_l[t];
            num_l += ph_l * res_l;
            den_l += ph_l * ph_l;
            let ph_r = probe_r[t] - base_r[t];
            let res_r = gate_eval.pairs.target_r[t] - base_r[t];
            num_r += ph_r * res_r;
            den_r += ph_r * ph_r;
        }
        if den_l < 1.0e-18 && den_r < 1.0e-18 {
            continue;
        }
        let max_neg = -0.5 * bus_gain / d;
        let solve_w = |num: f64, den: f64| -> f64 {
            let eff = (num / den) * probe_w * probe_scale;
            let denom = (bus_gain - eff * d).max(0.25 * bus_gain);
            (eff * bus_gain / denom).clamp(max_neg, 4.0)
        };
        let wl = if den_l >= 1.0e-18 {
            solve_w(num_l, den_l)
        } else {
            0.0
        };
        let wr = if den_r >= 1.0e-18 {
            solve_w(num_r, den_r)
        } else {
            wl
        };
        let mut cand = chosen.clone();
        set_aux(&mut cand, d, wl, wr);
        let mut lane_mask = if pure_bus { u64::MAX } else { 0_u64 };
        for l in 0..16_usize {
            if cand.w_ro[l][0].abs() > 1.0e-6 || cand.w_ro[l][1].abs() > 1.0e-6 {
                lane_mask |= 1_u64 << l;
            }
        }
        cand.tier_overrides = [None, None, None, None];
        cand.prefix_override_needed = [false; 4];
        let _ = run_pass3_varpro_readout_with_options(
            runner,
            &mut cand,
            gate_eval.pairs,
            warmup,
            Pass3VarProOptions {
                suppress_direct_s2_linear: true,
                suppress_post_core_lane_mask: lane_mask,
                skip_spectral_refine: false,
                ..Pass3VarProOptions::default()
            },
        )
        .map_err(map_err)?;
        if !preserves_control_leverage_floors(anchor, &cand) {
            continue;
        }
        let scores = gate_eval.eval_vm_lite_ultra_scores(&cand)?;
        if pair_finite(scores)
            && (scores[1] < best_scores[1]
                || (scores[1] <= best_scores[1] + 0.02
                    && composite_uatt_score_db(scores) < composite_uatt_score_db(best_scores)))
        {
            best_scores = scores;
            best_model = cand;
        }
    }
    if should_commit_spectral_bus_uatt(best_scores, base_scores) {
        Ok(Some((best_model, best_scores)))
    } else {
        Ok(None)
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
        let base_scores = eval.eval_vm_lite_ultra_scores(&base_model).unwrap();

        let mut improved_model = base_model.clone();
        improved_model.direct_s2_u_gain = [0.8, 0.8];
        let cand_scores = eval.eval_vm_lite_ultra_scores(&improved_model).unwrap();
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
        let base_pair = [
            uatt_score_db(Tier::Lite, &base_raw, active),
            uatt_score_db(Tier::Ultra, &base_raw, active),
        ];
        let cand_pair = [
            uatt_score_db(Tier::Lite, &cand_raw, active),
            uatt_score_db(Tier::Ultra, &cand_raw, active),
        ];
        assert!(
            should_commit_spectral_bus_uatt(cand_pair, base_pair),
            "net >10 dB UattScore improvement must commit despite auxiliary dyn drift: cand={cand_pair:?}, base={base_pair:?}"
        );

        let regressed_ultra = [base_pair[0] - 3.0, base_pair[1] + 0.30];
        assert!(
            !should_commit_spectral_bus_uatt(regressed_ultra, base_pair),
            "Ultra regression > 0.25 dB must reject commit"
        );
        assert!(should_prefer_pure_uatt(
            [cand_pair[0] + 0.3, cand_pair[1] + 0.3],
            cand_pair
        ));
        assert!(!should_prefer_pure_uatt(
            [cand_pair[0], cand_pair[1] + 0.8],
            cand_pair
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
            Pass5EmitConfig {
                calibrate_lufs_trims: false,
                ..Pass5EmitConfig::default()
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
        let pre_scores = eval.eval_vm_lite_ultra_scores(&base).unwrap();
        assert!(
            pre_scores[1] < -20.0,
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
            let post_scores = eval.eval_vm_lite_ultra_scores(&after).unwrap();
            assert!(
                post_scores[1] <= pre_scores[1] + SPECTRAL_BUS_MAX_ULTRA_REGRESS_DB,
                "spectral_bus committed an Ultra UattScore regression (skip_refine={skip_refine})! committed={committed} pre={pre_scores:?} post={post_scores:?}"
            );
        }
    }
}
