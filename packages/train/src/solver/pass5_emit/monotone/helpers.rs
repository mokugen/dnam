//! Helpers for single-pass deterministic Pass-5 adjacent-tier monotone enforcement
//! (`SPEC.md` §3.5, `ref[train.pipeline.host-parity-and-export]`).

use core::cell::RefCell;

use dnam_vm::Tier;
use dnam_vm::bin::{DnamBinView, strip_dnam_bin_to_tier};

use crate::error::TrainError;
use crate::losses::{DrySilentGapMask, StereoCertTargetCache};
use crate::perceptual::uatt::RepeatabilityBaseline;

use super::super::super::model::{
    InterBlockTileF64, NUM_FIR_TAPS_ULTRA, NUM_KAUTZ_PAIRS_ULTRA, SonaModelF64,
    TierReadoutPrefixF64,
};
use super::super::Pass5EmitConfig;
use super::super::certify::{
    RenderTierScratch, StereoCertBundle, StereoRender, TierRenderBundle,
    calibrate_lufs_trims_from_renders, certify_all_tier_renders_stereo_with_cache,
    certify_single_tier_stereo_with_cache, raw_render_safe_to_scale, recompute_pair_monotone,
    render_all_tiers_with_scratch, render_single_tier_with_scratch, scale_raw_render_in_place_f32,
};
use super::super::pack::encode_model_to_dnam_bin;
use super::uatt_check::{TierUattSummaries, UattPairCheckers, pair_monotone_from_summaries};

pub(super) const TIERS: [Tier; 4] = [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra];

pub(super) const TIER_LANE_COUNTS: [usize; 4] = [
    Tier::Lite.channels(),
    Tier::Full.channels(),
    Tier::Pro.channels(),
    Tier::Ultra.channels(),
];
pub(super) const TIER_FIR_TAPS: [usize; 4] = [
    Tier::Lite.early_fir_taps(),
    Tier::Full.early_fir_taps(),
    Tier::Pro.early_fir_taps(),
    Tier::Ultra.early_fir_taps(),
];
pub(super) const TIER_KAUTZ_COUNTS: [usize; 4] = [
    Tier::Lite.kautz_pairs(),
    Tier::Full.kautz_pairs(),
    Tier::Pro.kautz_pairs(),
    Tier::Ultra.kautz_pairs(),
];
pub(super) const TIER_TILE_RANGES: [(usize, usize); 4] = [
    (0, dnam_kernels::SONA_V4_TILE_COUNTS[0]),
    (
        dnam_kernels::SONA_V4_TILE_COUNTS[0],
        dnam_kernels::SONA_V4_TILE_COUNTS[1],
    ),
    (
        dnam_kernels::SONA_V4_TILE_COUNTS[1],
        dnam_kernels::SONA_V4_TILE_COUNTS[2],
    ),
    (
        dnam_kernels::SONA_V4_TILE_COUNTS[2],
        dnam_kernels::SONA_V4_TILE_COUNTS[3],
    ),
];

const _: () = assert!(
    TIER_LANE_COUNTS[0] == 16
        && TIER_LANE_COUNTS[1] == 24
        && TIER_LANE_COUNTS[2] == 32
        && TIER_LANE_COUNTS[3] == 40
        && TIER_FIR_TAPS[0] == 32
        && TIER_FIR_TAPS[1] == 48
        && TIER_FIR_TAPS[2] == 96
        && TIER_FIR_TAPS[3] == 128
        && TIER_KAUTZ_COUNTS[0] == 8
        && TIER_KAUTZ_COUNTS[1] == 12
        && TIER_KAUTZ_COUNTS[2] == 24
        && TIER_KAUTZ_COUNTS[3] == 32
        && TIER_TILE_RANGES[0].1 == 5
        && TIER_TILE_RANGES[1].0 == 5
        && TIER_TILE_RANGES[1].1 == 13
        && TIER_TILE_RANGES[2].0 == 13
        && TIER_TILE_RANGES[2].1 == 24
        && TIER_TILE_RANGES[3].0 == 24
        && TIER_TILE_RANGES[3].1 == 37
);

pub(in crate::solver::pass5_emit) struct MonotoneEvalCtx<'a> {
    pub in_l32: Vec<f32>,
    pub in_r32: Vec<f32>,
    pub target_l: &'a [f64],
    pub target_r: &'a [f64],
    pub warmup: usize,
    pub gap_masks: &'a [DrySilentGapMask; 2],
    pub config: Pass5EmitConfig,
    pub repeatability: Option<&'a RepeatabilityBaseline>,
    pub cert_cache: RefCell<StereoCertTargetCache>,
    pub render_scratch: RefCell<RenderTierScratch>,
}

impl<'a> MonotoneEvalCtx<'a> {
    #[cfg(test)]
    pub(in crate::solver::pass5_emit) fn new(
        inputs: (&'a [f64], &'a [f64]),
        targets: (&'a [f64], &'a [f64]),
        warmup: usize,
        gap_masks: &'a [DrySilentGapMask; 2],
        config: Pass5EmitConfig,
        sample_rate_hz: f64,
    ) -> Result<Self, TrainError> {
        Self::with_repeatability(
            inputs,
            targets,
            warmup,
            gap_masks,
            config,
            sample_rate_hz,
            None,
        )
    }

    #[cfg(test)]
    pub(in crate::solver::pass5_emit) fn with_repeatability(
        inputs: (&'a [f64], &'a [f64]),
        targets: (&'a [f64], &'a [f64]),
        warmup: usize,
        gap_masks: &'a [DrySilentGapMask; 2],
        config: Pass5EmitConfig,
        sample_rate_hz: f64,
        repeatability: Option<&'a RepeatabilityBaseline>,
    ) -> Result<Self, TrainError> {
        let (in_l, in_r) = inputs;
        let (target_l, target_r) = targets;
        let n = in_l.len().min(in_r.len());
        let cert_cache = StereoCertTargetCache::new(
            &in_l[..n],
            &in_r[..n],
            target_l,
            target_r,
            None,
            sample_rate_hz,
            warmup,
        )?;
        Ok(Self {
            in_l32: in_l[..n].iter().map(|&v| v as f32).collect(),
            in_r32: in_r[..n].iter().map(|&v| v as f32).collect(),
            target_l,
            target_r,
            warmup,
            gap_masks,
            config,
            repeatability,
            cert_cache: RefCell::new(cert_cache),
            render_scratch: RefCell::new(RenderTierScratch::default()),
        })
    }
}

#[derive(Clone)]
pub(in crate::solver::pass5_emit) struct MonotoneState {
    pub final_bin: Vec<u8>,
    pub final_bundle: TierRenderBundle,
    pub cert: StereoCertBundle,
}

pub(super) fn build_masked_override_from_model(
    model: &SonaModelF64,
    tier_idx: usize,
) -> TierReadoutPrefixF64 {
    let mut ov = TierReadoutPrefixF64 {
        pre_conv_u_gain: model.pre_conv_u_gain,
        pre_conv_hp_gain: model.pre_conv_hp_gain,
        direct_s2_u_gain: model.direct_s2_u_gain,
        direct_s2_hp_gain: model.direct_s2_hp_gain,
        w_ro: model.w_ro,
        fir_l: model.fir_l,
        fir_r: model.fir_r,
        kautz_b_gamma: core::array::from_fn(|k| model.kautz[k].b_gamma),
        kautz_c_re_l: core::array::from_fn(|k| model.kautz[k].c_re_l),
        kautz_c_im_l: core::array::from_fn(|k| model.kautz[k].c_im_l),
        kautz_c_re_r: core::array::from_fn(|k| model.kautz[k].c_re_r),
        kautz_c_im_r: core::array::from_fn(|k| model.kautz[k].c_im_r),
    };
    for lane in &mut ov.w_ro[TIER_LANE_COUNTS[tier_idx]..TIER_LANE_COUNTS[3]] {
        *lane = [0.0; 12];
    }
    ov.fir_l[TIER_FIR_TAPS[tier_idx]..NUM_FIR_TAPS_ULTRA].fill(0.0);
    ov.fir_r[TIER_FIR_TAPS[tier_idx]..NUM_FIR_TAPS_ULTRA].fill(0.0);
    for k in TIER_KAUTZ_COUNTS[tier_idx]..NUM_KAUTZ_PAIRS_ULTRA {
        ov.kautz_c_re_l[k] = 0.0;
        ov.kautz_c_im_l[k] = 0.0;
        ov.kautz_c_re_r[k] = 0.0;
        ov.kautz_c_im_r[k] = 0.0;
    }
    ov
}

pub(in crate::solver::pass5_emit) fn isolate_tier_delta_zero_to_prev_prefix(
    model: &mut SonaModelF64,
    tier_idx: usize,
) {
    if !(1..4).contains(&tier_idx) {
        return;
    }
    let prev_idx = tier_idx - 1;
    let mut ov = model.tier_overrides[prev_idx]
        .as_deref()
        .cloned()
        .unwrap_or_else(|| build_masked_override_from_model(model, prev_idx));
    let lane_start = TIER_LANE_COUNTS[prev_idx];
    let fir_start = TIER_FIR_TAPS[prev_idx];
    let kautz_start = TIER_KAUTZ_COUNTS[prev_idx];
    for lane in &mut ov.w_ro[lane_start..] {
        *lane = [0.0; 12];
    }
    ov.fir_l[fir_start..].fill(0.0);
    ov.fir_r[fir_start..].fill(0.0);
    ov.kautz_b_gamma[kautz_start..].fill(0.0);
    ov.kautz_c_re_l[kautz_start..].fill(0.0);
    ov.kautz_c_im_l[kautz_start..].fill(0.0);
    ov.kautz_c_re_r[kautz_start..].fill(0.0);
    ov.kautz_c_im_r[kautz_start..].fill(0.0);
    model.tier_overrides[tier_idx] = Some(Box::new(ov));
    for u in (tier_idx + 1)..4 {
        if model.tier_overrides[u].is_none() {
            model.prefix_override_needed[u] = true;
        }
    }
    if tier_idx == 1 {
        model.prefix_override_needed[1] = false;
    } else if tier_idx == 2 {
        model.prefix_override_needed[2] = false;
        let (_, skip_full, _) = super::super::pack::resolve_prefix_override_flags(model);
        if !skip_full {
            model.prefix_override_needed[2] = true;
        }
    } else {
        model.prefix_override_needed[tier_idx] = true;
    }
    model.tier_gain_trim[tier_idx] = model.tier_gain_trim[prev_idx];
}

pub(super) fn has_nonzero_tier_tiles_or_transport(model: &SonaModelF64, tier_idx: usize) -> bool {
    if !(1..4).contains(&tier_idx) {
        return false;
    }
    let (tile_start, tile_end) = TIER_TILE_RANGES[tier_idx];
    let tq = &model.transport_quads[tier_idx];
    let has_tq = tq.input_gains.iter().any(|&v| v != 0.0)
        || tq.wet_tap_l.iter().any(|&v| v != 0.0)
        || tq.wet_tap_r.iter().any(|&v| v != 0.0);
    let def_tile = InterBlockTileF64::default();
    has_tq
        || model.tiles[tile_start..tile_end]
            .iter()
            .any(|tile| *tile != def_tile)
}

pub(super) fn zero_tier_tiles_and_transport(model: &mut SonaModelF64, tier_idx: usize) {
    if !(1..4).contains(&tier_idx) {
        return;
    }
    let (tile_start, tile_end) = TIER_TILE_RANGES[tier_idx];
    for tile in &mut model.tiles[tile_start..tile_end] {
        *tile = InterBlockTileF64::default();
    }
    model.transport_quads[tier_idx].input_gains = [0.0; 4];
    model.transport_quads[tier_idx].wet_tap_l = [0.0; 4];
    model.transport_quads[tier_idx].wet_tap_r = [0.0; 4];
}

/// When every upper tier (`1..=3`) falls back to `Lite`, aligns the shared `F32` convolver prefix
/// (`fir[..32]`, `kautz[..8]`) and restores unsnapped `ov0` copies on `tier_overrides[1..=3]`
/// (zeroed above `Lite`) so `SONA_META_CONVOLVER_PREFIX_OVERRIDES` clears cleanly and `Full..Ultra`
/// match `Lite` bit-for-bit without `fp16` quantization loss.
pub(super) fn align_all_upper_tiers_to_lite_f32_prefix(
    model: &mut SonaModelF64,
    ov0: &TierReadoutPrefixF64,
) {
    let lite_firs = TIER_FIR_TAPS[0];
    let lite_kautz = TIER_KAUTZ_COUNTS[0];
    model.fir_l[..lite_firs].copy_from_slice(&ov0.fir_l[..lite_firs]);
    model.fir_r[..lite_firs].copy_from_slice(&ov0.fir_r[..lite_firs]);
    for (k, kz) in model.kautz.iter_mut().enumerate().take(lite_kautz) {
        kz.b_gamma = ov0.kautz_b_gamma[k];
        kz.c_re_l = ov0.kautz_c_re_l[k];
        kz.c_im_l = ov0.kautz_c_im_l[k];
        kz.c_re_r = ov0.kautz_c_re_r[k];
        kz.c_im_r = ov0.kautz_c_im_r[k];
    }
    for (ti, slot) in model.tier_overrides.iter_mut().enumerate().skip(1) {
        let mut copy = ov0.clone();
        for lane in &mut copy.w_ro[TIER_LANE_COUNTS[ti]..] {
            *lane = [0.0; 12];
        }
        copy.fir_l[lite_firs..].fill(0.0);
        copy.fir_r[lite_firs..].fill(0.0);
        copy.kautz_c_re_l[lite_kautz..].fill(0.0);
        copy.kautz_c_im_l[lite_kautz..].fill(0.0);
        copy.kautz_c_re_r[lite_kautz..].fill(0.0);
        copy.kautz_c_im_r[lite_kautz..].fill(0.0);
        *slot = Some(Box::new(copy));
    }
}

#[cfg(test)]
pub(super) fn materialize_tier_overrides(model: &mut SonaModelF64) {
    for ti in 0..4 {
        if let Some(ref mut ov) = model.tier_overrides[ti] {
            for lane in &mut ov.w_ro[TIER_LANE_COUNTS[ti]..TIER_LANE_COUNTS[3]] {
                *lane = [0.0; 12];
            }
            ov.fir_l[TIER_FIR_TAPS[ti]..NUM_FIR_TAPS_ULTRA].fill(0.0);
            ov.fir_r[TIER_FIR_TAPS[ti]..NUM_FIR_TAPS_ULTRA].fill(0.0);
            for k in TIER_KAUTZ_COUNTS[ti]..NUM_KAUTZ_PAIRS_ULTRA {
                ov.kautz_c_re_l[k] = 0.0;
                ov.kautz_c_im_l[k] = 0.0;
                ov.kautz_c_re_r[k] = 0.0;
                ov.kautz_c_im_r[k] = 0.0;
            }
        } else {
            let ov = build_masked_override_from_model(model, ti);
            model.tier_overrides[ti] = Some(Box::new(ov));
        }
    }
    model.prefix_override_needed = [false, true, true, true];
}

#[inline]
fn exact_packed_trim_f32(val: f64) -> f32 {
    if val.is_finite() {
        (val as f32).clamp(0.0625, 16.0)
    } else {
        1.0
    }
}

pub(in crate::solver::pass5_emit) fn re_eval_with_ctx(
    model: &mut SonaModelF64,
    eval: &MonotoneEvalCtx<'_>,
) -> Result<(Vec<u8>, TierRenderBundle, StereoCertBundle), TrainError> {
    let MonotoneEvalCtx {
        ref in_l32,
        ref in_r32,
        target_l,
        target_r,
        warmup,
        gap_masks,
        config,
        ref cert_cache,
        ref render_scratch,
        ..
    } = *eval;
    let sr_f32 = model.sample_rate_hz as f32;
    let mut scratch = render_scratch.borrow_mut();
    let raw_bundle = if config.calibrate_lufs_trims {
        model.tier_gain_trim = [1.0; 4];
        let mid_bin = encode_model_to_dnam_bin(model, config)?;
        let mid_bundle =
            render_all_tiers_with_scratch(&mid_bin, in_l32, in_r32, sr_f32, &mut scratch)?;
        calibrate_lufs_trims_from_renders(model, &mid_bundle.renders, warmup);
        Some(mid_bundle)
    } else {
        None
    };
    let final_bin = encode_model_to_dnam_bin(model, config)?;
    let _ = DnamBinView::parse(&final_bin)?;
    let final_bundle = if let Some(mut bdl) = raw_bundle {
        for k in 0..4 {
            let trim_f32 = exact_packed_trim_f32(model.tier_gain_trim[k]);
            bdl.stripped[k] = strip_dnam_bin_to_tier(&final_bin, TIERS[k])?.to_vec();
            if raw_render_safe_to_scale(&bdl.renders[k], trim_f32) {
                scale_raw_render_in_place_f32(&mut bdl.renders[k], trim_f32);
            } else {
                let (slice, render) = render_single_tier_with_scratch(
                    &final_bin,
                    TIERS[k],
                    in_l32,
                    in_r32,
                    sr_f32,
                    &mut scratch,
                )?;
                bdl.stripped[k] = slice;
                bdl.renders[k] = render;
            }
        }
        bdl
    } else {
        render_all_tiers_with_scratch(&final_bin, in_l32, in_r32, sr_f32, &mut scratch)?
    };
    let mut cache = cert_cache.borrow_mut();
    let cert = certify_all_tier_renders_stereo_with_cache(
        &mut cache,
        &final_bundle.renders,
        target_l,
        target_r,
        Some(gap_masks),
    )?;
    Ok((final_bin, final_bundle, cert))
}

#[cfg(test)]
pub(super) fn re_eval(
    model: &mut SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    warmup: usize,
    config: Pass5EmitConfig,
) -> Result<(Vec<u8>, TierRenderBundle, StereoCertBundle), TrainError> {
    let gaps = [DrySilentGapMask::default(), DrySilentGapMask::default()];
    let eval = MonotoneEvalCtx::new(
        (in_l, in_r),
        (target_l, target_r),
        warmup,
        &gaps,
        config,
        model.sample_rate_hz,
    )?;
    re_eval_with_ctx(model, &eval)
}

pub(super) struct DirtyEvalResult {
    pub final_bin: Vec<u8>,
    pub dirty_renders: [Option<StereoRender>; 4],
    pub cert: StereoCertBundle,
}

/// Re-encodes `model` and re-evaluates only the tiers marked in `dirty_mask` WITHOUT altering
/// `model.tier_gain_trim` or re-anchoring lower tiers `0..t` (`SPEC.md` §3.5).
pub(super) fn re_eval_dirty_tiers_no_reanchor(
    model: &mut SonaModelF64,
    eval: &MonotoneEvalCtx<'_>,
    prev: &MonotoneState,
    dirty_mask: u8,
) -> Result<DirtyEvalResult, TrainError> {
    let eff_mask = dirty_mask & 0b1111_u8;
    if eff_mask == 0 {
        return Ok(DirtyEvalResult {
            final_bin: prev.final_bin.clone(),
            dirty_renders: Default::default(),
            cert: prev.cert.clone(),
        });
    }

    let MonotoneEvalCtx {
        ref in_l32,
        ref in_r32,
        target_l,
        target_r,
        gap_masks,
        config,
        ref cert_cache,
        ref render_scratch,
        ..
    } = *eval;
    let sr_f32 = model.sample_rate_hz as f32;
    let final_bin = encode_model_to_dnam_bin(model, config)?;
    let _ = DnamBinView::parse(&final_bin)?;

    let mut scratch = render_scratch.borrow_mut();
    let mut cert = prev.cert.clone();
    let mut dirty_renders: [Option<StereoRender>; 4] = Default::default();
    let mut cache = cert_cache.borrow_mut();

    for k in 0..4 {
        if (eff_mask & (1_u8 << k)) == 0 {
            continue;
        }
        let (_, render) = render_single_tier_with_scratch(
            &final_bin,
            TIERS[k],
            in_l32,
            in_r32,
            sr_f32,
            &mut scratch,
        )?;
        let (lufs, worst, rep_l, rep_r) = certify_single_tier_stereo_with_cache(
            &mut cache,
            TIERS[k],
            &render,
            target_l,
            target_r,
            Some(gap_masks),
        )?;
        cert.tier_lufs[k] = lufs;
        cert.tier_reports[k] = worst;
        cert.rep_l[k] = rep_l;
        cert.rep_r[k] = rep_r;
        dirty_renders[k] = Some(render);
    }
    cert.pair_monotone = recompute_pair_monotone(&cert.rep_l, &cert.rep_r);

    Ok(DirtyEvalResult {
        final_bin,
        dirty_renders,
        cert,
    })
}

pub(super) fn commit_dirty_eval(
    state: &mut MonotoneState,
    mut res: DirtyEvalResult,
) -> Result<(), TrainError> {
    for (k, slot) in state.final_bundle.stripped.iter_mut().enumerate() {
        *slot = strip_dnam_bin_to_tier(&res.final_bin, TIERS[k])?.to_vec();
    }
    for (k, dst) in state.final_bundle.renders.iter_mut().enumerate() {
        if let Some(render) = res.dirty_renders[k].take() {
            *dst = render;
        }
    }
    state.final_bin = res.final_bin;
    state.cert = res.cert;
    Ok(())
}

pub(super) struct MonotoneCheckAcc<'a> {
    pub eval: &'a MonotoneEvalCtx<'a>,
    pub checkers: Option<&'a UattPairCheckers>,
    pub state: MonotoneState,
    pub uatt_sums: Option<TierUattSummaries>,
    pub uatt_ok: [bool; 4],
}

pub(super) fn apply_dirty_eval_and_update(
    model: &mut SonaModelF64,
    dirty_mask: u8,
    allow_lufs_reanchor: bool,
    acc: &mut MonotoneCheckAcc<'_>,
) -> Result<(), TrainError> {
    if allow_lufs_reanchor
        && (dirty_mask & (1_u8 << 3)) != 0
        && acc.eval.config.calibrate_lufs_trims
    {
        let (b, bdl, c) = re_eval_with_ctx(model, acc.eval)?;
        acc.state.final_bin = b;
        acc.state.final_bundle = bdl;
        acc.state.cert = c;
        if let Some(chk) = acc.checkers {
            let next_sums = chk.evaluate_all_tiers(&acc.state.final_bundle.renders)?;
            acc.uatt_ok = pair_monotone_from_summaries(&next_sums);
            acc.uatt_sums = Some(next_sums);
        }
    } else {
        let res = re_eval_dirty_tiers_no_reanchor(model, acc.eval, &acc.state, dirty_mask)?;
        if let (Some(chk), Some(prev_sums)) = (acc.checkers, acc.uatt_sums.as_mut()) {
            for (ti, slot) in res.dirty_renders.iter().enumerate() {
                if let Some(render) = slot.as_ref() {
                    prev_sums[ti] = chk.evaluate_tier(ti, render)?;
                }
            }
            acc.uatt_ok = pair_monotone_from_summaries(prev_sums);
        }
        commit_dirty_eval(&mut acc.state, res)?;
    }
    Ok(())
}

/// When `t in 2..=3` still violates `pair_monotone[t]` or `uatt_ok[t]` after zero-fallback while
/// `SONA_META_CONVOLVER_PREFIX_OVERRIDES` is active, snaps only tier `t - 1`'s own wire-`F32`
/// delta band (`t == 2`: Full; `t == 3`: Pro), re-evaluates affected tiers, and commits iff
/// `(t - 1, t)` satisfy pair monotonicity without regressing upper tiers `u > t`.
pub(super) fn try_snap_prev_wire_f32_delta_band(
    model: &mut SonaModelF64,
    t: usize,
    acc: &mut MonotoneCheckAcc<'_>,
) -> Result<(), TrainError> {
    if !(t == 2 || t == 3) {
        return Ok(());
    }
    let (emit_ov, _skip_full, skip_pro) = super::super::pack::resolve_prefix_override_flags(model);
    if !emit_ov || (t == 2 && skip_pro) {
        return Ok(());
    }
    let use_isolate = t < 3 && (t + 1..=3).any(|u| model.tier_overrides[u].is_none());
    let cleared_shared_tiles_or_transport =
        !use_isolate && t < 3 && has_nonzero_tier_tiles_or_transport(model, t);
    let prev_model = model.clone();
    if !super::super::certify::snap_prev_tier_delta_fp16_band(model, t) {
        return Ok(());
    }
    let mut retry_mask = (1_u8 << (t - 1)) | (1_u8 << t);
    for u in (t + 1)..=3 {
        if cleared_shared_tiles_or_transport || model.tier_overrides[u].is_none() {
            retry_mask |= 1_u8 << u;
        }
    }
    let res = re_eval_dirty_tiers_no_reanchor(model, acc.eval, &acc.state, retry_mask)?;
    let mut cand_sums = acc.uatt_sums.clone();
    if let (Some(chk), Some(sums)) = (acc.checkers, cand_sums.as_mut()) {
        for (ti, slot) in res.dirty_renders.iter().enumerate() {
            if let Some(render) = slot.as_ref() {
                sums[ti] = chk.evaluate_tier(ti, render)?;
            }
        }
    }
    let cand_uatt_ok = cand_sums
        .as_ref()
        .map_or([true; 4], pair_monotone_from_summaries);
    let upper_tiers_non_regressing = ((t + 1)..=3).all(|u| {
        let was_ok = acc.state.cert.pair_monotone[u] && acc.uatt_ok[u];
        !was_ok || (res.cert.pair_monotone[u] && cand_uatt_ok[u])
    });
    let accept = res.cert.pair_monotone[t - 1]
        && res.cert.pair_monotone[t]
        && cand_uatt_ok[t - 1]
        && cand_uatt_ok[t]
        && upper_tiers_non_regressing;
    if accept {
        acc.uatt_sums = cand_sums;
        acc.uatt_ok = cand_uatt_ok;
        commit_dirty_eval(&mut acc.state, res)?;
    } else {
        *model = prev_model;
    }
    Ok(())
}

/// Speculatively zeros shared `model.tiles[tile_range]` and `model.transport_quads[t]` when
/// `isolate_tier_delta_zero_to_prev_prefix` alone leaves tier `t` non-monotone, committing iff
/// tier `t` recovers monotonicity without regressing any previously monotone upper tier `u > t`.
pub(super) fn try_zero_tier_tiles_and_transport(
    model: &mut SonaModelF64,
    t: usize,
    acc: &mut MonotoneCheckAcc<'_>,
) -> Result<(), TrainError> {
    if !has_nonzero_tier_tiles_or_transport(model, t) {
        return Ok(());
    }
    let prev_model = model.clone();
    let prev_state = acc.state.clone();
    let prev_sums = acc.uatt_sums.clone();
    let prev_uatt_ok = acc.uatt_ok;

    zero_tier_tiles_and_transport(model, t);
    let mut tile_mask = 0_u8;
    for u in t..=3 {
        tile_mask |= 1_u8 << u;
    }
    apply_dirty_eval_and_update(model, tile_mask, t < 3, acc)?;
    if !(acc.state.cert.pair_monotone[t] && acc.uatt_ok[t]) {
        try_snap_prev_wire_f32_delta_band(model, t, acc)?;
    }

    let upper_tiers_non_regressing = ((t + 1)..=3).all(|u| {
        let was_ok = prev_state.cert.pair_monotone[u] && prev_uatt_ok[u];
        !was_ok || (acc.state.cert.pair_monotone[u] && acc.uatt_ok[u])
    });
    if !(acc.state.cert.pair_monotone[t] && acc.uatt_ok[t] && upper_tiers_non_regressing) {
        *model = prev_model;
        acc.state = prev_state;
        acc.uatt_sums = prev_sums;
        acc.uatt_ok = prev_uatt_ok;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_re_eval_dirty_no_reanchor_matches_zero_trim_re_eval() {
        let n = 512_usize;
        let sr = 48_000.0_f64;
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.30 * ((i as f64) * 0.09).sin() + 0.14 * ((i as f64) * 0.27).cos())
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| 0.26 * ((i as f64) * 0.11).cos() - 0.12 * ((i as f64) * 0.23).sin())
            .collect();
        let tgt_l: Vec<f64> = in_l.iter().map(|&x| 0.55 * x + 0.1 * x * x * x).collect();
        let tgt_r: Vec<f64> = in_r.iter().map(|&x| 0.48 * x).collect();

        let mut base = SonaModelF64::new(sr);
        base.active_fir_taps = 64;
        base.active_kautz_pairs = 16;
        base.pre_conv_u_gain = [0.6, 0.55];
        base.direct_s2_u_gain = [0.45, 0.40];
        base.fir_l[10] = 0.08;
        base.fir_r[20] = -0.07;
        materialize_tier_overrides(&mut base);
        let cfg = Pass5EmitConfig {
            calibrate_lufs_trims: false,
            ..Pass5EmitConfig::default()
        };
        let gap_masks = [DrySilentGapMask::default(), DrySilentGapMask::default()];
        let eval = MonotoneEvalCtx::new(
            (&in_l, &in_r),
            (&tgt_l, &tgt_r),
            64,
            &gap_masks,
            cfg,
            base.sample_rate_hz,
        )
        .unwrap();
        let (init_bin, init_bdl, init_cert) =
            re_eval(&mut base, &in_l, &in_r, &tgt_l, &tgt_r, 64, cfg).unwrap();
        let mut state = MonotoneState {
            final_bin: init_bin,
            final_bundle: init_bdl,
            cert: init_cert,
        };

        let mut m_dirty = base.clone();
        if let Some(ref mut ov3) = m_dirty.tier_overrides[3] {
            ov3.fir_l[10] += 0.12;
        }
        let mut m_full = m_dirty.clone();
        let (full_bin, full_bdl, full_cert) =
            re_eval(&mut m_full, &in_l, &in_r, &tgt_l, &tgt_r, 64, cfg).unwrap();
        let res = re_eval_dirty_tiers_no_reanchor(&mut m_dirty, &eval, &state, 1_u8 << 3).unwrap();
        commit_dirty_eval(&mut state, res).unwrap();

        assert_eq!(state.final_bin, full_bin);
        assert_eq!(state.cert.pair_monotone, full_cert.pair_monotone);
        for k in 0..4 {
            assert_eq!(
                state.cert.tier_lufs[k].to_bits(),
                full_cert.tier_lufs[k].to_bits()
            );
            assert_eq!(state.final_bundle.stripped[k], full_bdl.stripped[k]);
            assert_eq!(state.final_bundle.renders[k], full_bdl.renders[k]);
        }
    }

    #[test]
    fn test_isolate_tier_delta_with_nonzero_model_delta_band_keeps_lite_full_bit_identical() {
        use dnam_vm::math::DefaultMathBackend;
        use dnam_vm::{SonaVm, Tier};

        let sr = 48_000.0_f64;
        let n = 256_usize;
        let in_l: Vec<f32> = (0..n)
            .map(|i| 0.35 * ((i as f32) * 0.11).sin() + if i == 0 { 0.5 } else { 0.0 })
            .collect();
        let in_r: Vec<f32> = (0..n).map(|i| 0.30 * ((i as f32) * 0.17).cos()).collect();

        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 48;
        model.pre_conv_u_gain = [1.0, 1.0];
        model.direct_s2_u_gain = [0.25, 0.25];
        model.fir_l[5] = 0.45;
        model.fir_l[20] = 0.123_456_7;
        model.fir_r[8] = -0.35;
        // Regressive nonzero Full delta band taps in [32..48].
        model.fir_l[36] = 0.85;
        model.fir_r[40] = -0.65;
        materialize_tier_overrides(&mut model);
        model.prefix_override_needed = [false; 4];

        isolate_tier_delta_zero_to_prev_prefix(&mut model, 1);
        assert!(
            !model.prefix_override_needed[1],
            "SKIP_FULL preserves F32 [16..32] while reading zeroed [32..48] from tier_overrides[1]"
        );

        let bin = encode_model_to_dnam_bin(
            &model,
            Pass5EmitConfig {
                calibrate_lufs_trims: false,
                ..Pass5EmitConfig::default()
            },
        )
        .unwrap();
        let mut vm_lite =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, sr as f32).unwrap();
        let mut vm_full =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Full, sr as f32).unwrap();
        let (mut l0, mut r0) = (vec![0.0_f32; n], vec![0.0_f32; n]);
        let (mut l1, mut r1) = (vec![0.0_f32; n], vec![0.0_f32; n]);
        vm_lite
            .process_block(&in_l, &in_r, &mut l0, &mut r0)
            .unwrap();
        vm_full
            .process_block(&in_l, &in_r, &mut l1, &mut r1)
            .unwrap();
        for t in 0..n {
            assert_eq!(l0[t].to_bits(), l1[t].to_bits(), "L mismatch at {t}");
            assert_eq!(r0[t].to_bits(), r1[t].to_bits(), "R mismatch at {t}");
        }
    }
}
