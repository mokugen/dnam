//! Helpers for single-pass deterministic Pass-5 adjacent-tier monotone enforcement
//! (`SPEC.md` §3.5, `ref[train.pipeline.host-parity-and-export]`).

use core::cell::RefCell;

use dnam_vm::Tier;
use dnam_vm::bin::{DnamBinView, strip_dnam_bin_to_tier};

use crate::error::TrainError;
use crate::losses::{DrySilentGapMask, StereoCertTargetCache};
use crate::perceptual::uatt::RepeatabilityBaseline;

use super::super::super::model::SonaModelF64;
#[cfg(test)]
use super::super::super::model::{NUM_FIR_TAPS_ULTRA, NUM_KAUTZ_PAIRS_ULTRA, TierReadoutPrefixF64};
use super::super::Pass5EmitConfig;
use super::super::certify::{
    RenderTierScratch, StereoCertBundle, StereoRender, TierRenderBundle,
    calibrate_lufs_trims_from_renders, certify_all_tier_renders_stereo_with_cache,
    certify_single_tier_stereo_with_cache, raw_render_safe_to_scale, recompute_pair_monotone,
    render_all_tiers_with_scratch, render_single_tier_with_scratch, scale_raw_render_in_place_f32,
};
use super::super::pack::encode_model_to_dnam_bin;

pub(super) const TIERS: [Tier; 4] = [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra];

#[cfg(test)]
const TIER_LANES: [usize; 4] = [16, 24, 32, 40];
#[cfg(test)]
const TIER_FIRS: [usize; 4] = [32, 48, 96, 128];
#[cfg(test)]
const TIER_KAUTZ: [usize; 4] = [8, 12, 24, 32];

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

pub(in crate::solver::pass5_emit) struct MonotoneState {
    pub final_bin: Vec<u8>,
    pub final_bundle: TierRenderBundle,
    pub cert: StereoCertBundle,
}

#[cfg(test)]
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
    for lane in &mut ov.w_ro[TIER_LANES[tier_idx]..40] {
        *lane = [0.0; 12];
    }
    ov.fir_l[TIER_FIRS[tier_idx]..NUM_FIR_TAPS_ULTRA].fill(0.0);
    ov.fir_r[TIER_FIRS[tier_idx]..NUM_FIR_TAPS_ULTRA].fill(0.0);
    for k in TIER_KAUTZ[tier_idx]..NUM_KAUTZ_PAIRS_ULTRA {
        ov.kautz_c_re_l[k] = 0.0;
        ov.kautz_c_im_l[k] = 0.0;
        ov.kautz_c_re_r[k] = 0.0;
        ov.kautz_c_im_r[k] = 0.0;
    }
    ov
}

#[cfg(test)]
pub(super) fn materialize_tier_overrides(model: &mut SonaModelF64) {
    for ti in 0..4 {
        if let Some(ref mut ov) = model.tier_overrides[ti] {
            for lane in &mut ov.w_ro[TIER_LANES[ti]..40] {
                *lane = [0.0; 12];
            }
            ov.fir_l[TIER_FIRS[ti]..NUM_FIR_TAPS_ULTRA].fill(0.0);
            ov.fir_r[TIER_FIRS[ti]..NUM_FIR_TAPS_ULTRA].fill(0.0);
            for k in TIER_KAUTZ[ti]..NUM_KAUTZ_PAIRS_ULTRA {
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
}
