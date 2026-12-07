//! Pass-5 `SonaVm` stereo rendering, ITU-R BS.1770 LUFS trim calibration, full-quad Phase-3
//! dynamic/head-gain audit, independent Left & Right 4-metric certification, and monotone
//! non-regression enforcement (`ref[train.pipeline.host-parity-and-export]`).

use core::f64::consts::PI;

use dnam_kernels::{f32_to_fp16, fp16_to_f32};
use dnam_vm::bin::strip_dnam_bin_to_tier;
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

use crate::control::clamp::{
    Phase3AuditInput, audit_phase3_dynamic_and_head_gain, evaluate_readout_spectral_magnitudes,
};
use crate::control::stability::{MAX_RO_POLE_48K_F32, MAX_RO_POLE_48K_F64};
use crate::error::TrainError;
use crate::losses::{
    DrySilentGapMask, StereoCertTargetCache, TierCertificationReport,
    certify_tier_audio_with_cache, is_tier_pair_monotone,
};

use super::super::model::{InterBlockTileF64, SonaModelF64, TierReadoutPrefixF64};

/// Maximum inter-tier integrated loudness drift (`0.05 LU`, `REQ-5.4`).
pub const MAX_INTER_TIER_LU_DRIFT: f64 = 0.05;

pub(super) type StereoRender = (Vec<f64>, Vec<f64>);

#[derive(Clone)]
pub(super) struct TierRenderBundle {
    pub stripped: [Vec<u8>; 4],
    pub renders: [StereoRender; 4],
}

#[derive(Clone)]
pub(super) struct StereoCertBundle {
    pub tier_lufs: [f64; 4],
    pub tier_reports: [TierCertificationReport; 4],
    pub rep_l: [TierCertificationReport; 4],
    pub rep_r: [TierCertificationReport; 4],
    pub pair_monotone: [bool; 4],
}

/// Evaluates integrated ITU-R BS.1770 K-weighted stereo loudness (`LUFS`) over `[warmup..]`.
#[must_use]
pub fn compute_itu_bs1770_lufs(sig_l: &[f64], sig_r: &[f64], sr_hz: f64, warmup: usize) -> f64 {
    let n = sig_l.len().min(sig_r.len());
    if n <= warmup {
        return -120.0;
    }
    let k1 = (PI * 1_681.974_45 / sr_hz.max(8_000.0)).tan();
    let vh = 10.0_f64.powf(4.0 / 20.0);
    let vb = vh.sqrt();
    let d1 = 1.0 + k1 / 0.707_175_2 + k1 * k1;
    let b1 = [
        (vh + vb * k1 / 0.707_175_2 + k1 * k1) / d1,
        2.0 * (k1 * k1 - vh) / d1,
        (vh - vb * k1 / 0.707_175_2 + k1 * k1) / d1,
    ];
    let a1 = [
        2.0 * (k1 * k1 - 1.0) / d1,
        (1.0 - k1 / 0.707_175_2 + k1 * k1) / d1,
    ];

    let k2 = (PI * 38.135_47 / sr_hz.max(8_000.0)).tan();
    let d2 = 1.0 + k2 / 0.500_327_0 + k2 * k2;
    let b2 = [1.0 / d2, -2.0 / d2, 1.0 / d2];
    let a2 = [
        2.0 * (k2 * k2 - 1.0) / d2,
        (1.0 - k2 / 0.500_327_0 + k2 * k2) / d2,
    ];

    let k_filter = |sig: &[f64]| -> f64 {
        let (mut z1_1, mut z1_2) = (0.0_f64, 0.0_f64);
        let (mut z2_1, mut z2_2) = (0.0_f64, 0.0_f64);
        let mut sum_sq = 0.0_f64;
        for (idx, &x) in sig.iter().enumerate() {
            let y1 = b1[0] * x + z1_1;
            z1_1 = b1[1] * x - a1[0] * y1 + z1_2;
            z1_2 = b1[2] * x - a1[1] * y1;
            let y2 = b2[0] * y1 + z2_1;
            z2_1 = b2[1] * y1 - a2[0] * y2 + z2_2;
            z2_2 = b2[2] * y1 - a2[1] * y2;
            if idx >= warmup {
                sum_sq += y2 * y2;
            }
        }
        sum_sq / ((n - warmup) as f64)
    };

    let mean_pow = (k_filter(&sig_l[..n]) + k_filter(&sig_r[..n])).max(1.0e-18);
    (-0.691 + 10.0 * mean_pow.log10()).max(-120.0)
}

/// Reusable scratch buffers for [`render_single_tier_with_scratch`] eliminating per-candidate
/// audio vector reallocations in Pass-5 monotone repair loops.
#[derive(Default)]
pub(super) struct RenderTierScratch {
    pad_l: Vec<f32>,
    pad_r: Vec<f32>,
    out_l: Vec<f32>,
    out_r: Vec<f32>,
}

/// Checks whether a `trim == 1.0` raw `SonaVm` render `(sig_l, sig_r)` scales identically in `f32`
/// under `trim_f32` without triggering `sanitize_output_sample` `±1e9` clamping or `< 1e-18` flush.
#[inline]
pub(super) fn raw_render_safe_to_scale(render: &StereoRender, trim_f32: f32) -> bool {
    if !trim_f32.is_finite() || trim_f32 <= 0.0 {
        return false;
    }
    let scale = trim_f32.abs();
    render.0.iter().chain(render.1.iter()).all(|&v| {
        v.is_finite() && {
            let a = (v as f32).abs();
            let s = a * scale;
            s < 1.0e8 && (a == 0.0 || s > 1.0e-12)
        }
    })
}

/// Scales a `trim == 1.0` raw `SonaVm` render in-place by exact `f32` `trim_f32` (`0-ULP` parity
/// with `BlockTelemetry` end-of-frame `out *= eff_trim`).
#[inline]
pub(super) fn scale_raw_render_in_place_f32(render: &mut StereoRender, trim_f32: f32) {
    for v in &mut render.0 {
        *v = f64::from((*v as f32) * trim_f32);
    }
    for v in &mut render.1 {
        *v = f64::from((*v as f32) * trim_f32);
    }
}

/// Renders one stripped tier (`Lite..Ultra`) through `SonaVm` using caller scratch buffers.
pub(super) fn render_single_tier_with_scratch(
    dnam_bin: &[u8],
    tier: Tier,
    in_l32: &[f32],
    in_r32: &[f32],
    sr_hz: f32,
    scratch: &mut RenderTierScratch,
) -> Result<(Vec<u8>, StereoRender), TrainError> {
    let n = in_l32.len().min(in_r32.len());
    let slice = strip_dnam_bin_to_tier(dnam_bin, tier)?;
    let mut vm = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(slice, tier, sr_hz)?;
    let lat = vm.get_latency_samples();
    let total = n + lat;
    scratch.pad_l.clear();
    scratch.pad_l.extend_from_slice(&in_l32[..n]);
    scratch.pad_l.resize(total, 0.0);
    scratch.pad_r.clear();
    scratch.pad_r.extend_from_slice(&in_r32[..n]);
    scratch.pad_r.resize(total, 0.0);
    scratch.out_l.resize(total, 0.0);
    scratch.out_r.resize(total, 0.0);
    vm.process_block(
        &scratch.pad_l,
        &scratch.pad_r,
        &mut scratch.out_l,
        &mut scratch.out_r,
    )?;
    Ok((
        slice.to_vec(),
        (
            scratch.out_l[lat..lat + n]
                .iter()
                .copied()
                .map(f64::from)
                .collect(),
            scratch.out_r[lat..lat + n]
                .iter()
                .copied()
                .map(f64::from)
                .collect(),
        ),
    ))
}

pub(super) fn render_all_tiers_with_scratch(
    dnam_bin: &[u8],
    in_l32: &[f32],
    in_r32: &[f32],
    sr_hz: f32,
    scratch: &mut RenderTierScratch,
) -> Result<TierRenderBundle, TrainError> {
    let tiers = [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra];
    let mut stripped = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut renders: [(Vec<f64>, Vec<f64>); 4] = Default::default();

    for (i, &tier) in tiers.iter().enumerate() {
        let (slice, render) =
            render_single_tier_with_scratch(dnam_bin, tier, in_l32, in_r32, sr_hz, scratch)?;
        stripped[i] = slice;
        renders[i] = render;
    }
    Ok(TierRenderBundle { stripped, renders })
}

#[inline]
fn snap_scalar_fp16(val: &mut f64, lo: f32, hi: f32) {
    let clamped = if val.is_finite() {
        (*val as f32).clamp(lo, hi)
    } else {
        0.0
    };
    *val = f64::from(fp16_to_f32(f32_to_fp16(clamped)));
}

fn snap_slice_fp16(vals: &mut [f64], lo: f32, hi: f32) {
    for v in vals {
        snap_scalar_fp16(v, lo, hi);
    }
}

/// Returns whether `.dnam-bin` serialization activates `SONA_META_CONVOLVER_PREFIX_OVERRIDES`,
/// matching `pack::encode_model_to_dnam_bin`.
pub(super) fn has_prefix_overrides(model: &SonaModelF64) -> bool {
    let lite_differs_from_model = model.tier_overrides[0].as_deref().is_some_and(|t0| {
        t0.fir_l[..32]
            .iter()
            .zip(model.fir_l[..32].iter())
            .any(|(a, b)| (a - b).abs() > 1.0e-7)
            || t0.fir_r[..32]
                .iter()
                .zip(model.fir_r[..32].iter())
                .any(|(a, b)| (a - b).abs() > 1.0e-7)
            || t0.kautz_b_gamma[..8]
                .iter()
                .zip(model.kautz.iter().take(8))
                .any(|(bg, k)| (*bg - k.b_gamma).abs() > 1.0e-7)
            || t0.kautz_c_re_l[..8]
                .iter()
                .zip(model.kautz.iter().take(8))
                .any(|(c, k)| (*c - k.c_re_l).abs() > 1.0e-7)
            || t0.kautz_c_im_l[..8]
                .iter()
                .zip(model.kautz.iter().take(8))
                .any(|(c, k)| (*c - k.c_im_l).abs() > 1.0e-7)
            || t0.kautz_c_re_r[..8]
                .iter()
                .zip(model.kautz.iter().take(8))
                .any(|(c, k)| (*c - k.c_re_r).abs() > 1.0e-7)
            || t0.kautz_c_im_r[..8]
                .iter()
                .zip(model.kautz.iter().take(8))
                .any(|(c, k)| (*c - k.c_im_r).abs() > 1.0e-7)
    });
    model.prefix_override_needed[1..].iter().any(|&v| v) || lite_differs_from_model
}

fn copy_prefix_from_model(model: &SonaModelF64) -> TierReadoutPrefixF64 {
    TierReadoutPrefixF64 {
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
    }
}

fn sync_fp16_fallback_band(
    cur_opt: Option<&mut TierReadoutPrefixF64>,
    fir_band: core::ops::Range<usize>,
    bg_band: core::ops::Range<usize>,
    c_band: core::ops::Range<usize>,
) {
    if let Some(cur) = cur_opt {
        snap_slice_fp16(&mut cur.fir_l[fir_band.clone()], -16.0, 16.0);
        snap_slice_fp16(&mut cur.fir_r[fir_band], -16.0, 16.0);
        snap_slice_fp16(&mut cur.kautz_b_gamma[bg_band], 0.0, 8.0);
        snap_slice_fp16(&mut cur.kautz_c_re_l[c_band.clone()], -8.0, 8.0);
        snap_slice_fp16(&mut cur.kautz_c_im_l[c_band.clone()], -8.0, 8.0);
        snap_slice_fp16(&mut cur.kautz_c_re_r[c_band.clone()], -8.0, 8.0);
        snap_slice_fp16(&mut cur.kautz_c_im_r[c_band], -8.0, 8.0);
    }
}

pub(super) fn zero_tier_delta_weights(model: &mut SonaModelF64, tier_idx: usize) {
    model.prefix_override_needed[tier_idx] = model.prefix_override_needed[tier_idx - 1];
    let (lane_range, fir_range, kautz_range, tile_range) = match tier_idx {
        1 => (16..24, 32..48, 8..12, 5..13),
        2 => (24..32, 48..96, 12..24, 13..24),
        3 => (32..40, 96..128, 24..32, 24..37),
        _ => return,
    };
    for lane in &mut model.w_ro[lane_range.clone()] {
        *lane = [0.0; 12];
    }
    for k in fir_range.clone() {
        model.fir_l[k] = 0.0;
        model.fir_r[k] = 0.0;
    }
    for kz in &mut model.kautz[kautz_range.clone()] {
        kz.c_re_l = 0.0;
        kz.c_im_l = 0.0;
        kz.c_re_r = 0.0;
        kz.c_im_r = 0.0;
    }
    for tile in &mut model.tiles[tile_range] {
        *tile = InterBlockTileF64::default();
    }
    model.transport_quads[tier_idx].input_gains = [0.0; 4];
    model.transport_quads[tier_idx].wet_tap_l = [0.0; 4];
    model.transport_quads[tier_idx].wet_tap_r = [0.0; 4];
    model.tier_gain_trim[tier_idx] = model.tier_gain_trim[tier_idx - 1];

    let mut cur_opt = model.tier_overrides[tier_idx - 1].as_deref().cloned();
    if let Some(ref mut cur) = cur_opt {
        for lane in &mut cur.w_ro[lane_range] {
            *lane = [0.0; 12];
        }
        for k in fir_range {
            cur.fir_l[k] = 0.0;
            cur.fir_r[k] = 0.0;
        }
        for k in kautz_range {
            cur.kautz_c_re_l[k] = 0.0;
            cur.kautz_c_im_l[k] = 0.0;
            cur.kautz_c_re_r[k] = 0.0;
            cur.kautz_c_im_r[k] = 0.0;
        }
    } else {
        model.prefix_override_needed[tier_idx] = false;
    }

    let emit_prefix_overrides = has_prefix_overrides(model);
    if emit_prefix_overrides {
        match tier_idx {
            1 => sync_fp16_fallback_band(cur_opt.as_mut(), 16..32, 0..8, 4..8),
            2 => {
                sync_fp16_fallback_band(cur_opt.as_mut(), 16..32, 0..8, 4..8);
                sync_fp16_fallback_band(cur_opt.as_mut(), 32..48, 8..12, 8..12);
            }
            3 => {
                sync_fp16_fallback_band(cur_opt.as_mut(), 32..48, 0..12, 8..12);
                sync_fp16_fallback_band(cur_opt.as_mut(), 48..96, 12..24, 12..24);
            }
            _ => {}
        }
    }
    model.tier_overrides[tier_idx] = cur_opt.map(Box::new);
}

/// When `SONA_META_CONVOLVER_PREFIX_OVERRIDES` is active and tier `tier_idx` (`2` = `Pro`,
/// `3` = `Ultra`) still regresses vs `tier_idx - 1` after `zero_tier_delta_weights` solely due to
/// `F32 -> fp16` precision loss across `tier_idx - 1`'s own delta band (`Full` `[32..48]` /
/// `[8..12]`; `Pro` `[48..96]` / `[12..24]`), snaps ONLY that delta band on `tier_overrides[tier_idx - 1]`
/// (never touching `Lite` `t == 0` or `model.fir_l`/`kautz`) and re-copies into tier `tier_idx`.
pub(super) fn snap_prev_tier_delta_fp16_band(model: &mut SonaModelF64, tier_idx: usize) -> bool {
    let (fir_band, kautz_band) = match tier_idx {
        2 => (32..48, 8..12),
        3 => (48..96, 12..24),
        _ => return false,
    };
    let prev_idx = tier_idx - 1;
    let mut prev_pfx = model.tier_overrides[prev_idx]
        .as_deref()
        .cloned()
        .unwrap_or_else(|| copy_prefix_from_model(model));
    sync_fp16_fallback_band(
        Some(&mut prev_pfx),
        fir_band,
        kautz_band.clone(),
        kautz_band,
    );
    model.tier_overrides[prev_idx] = Some(Box::new(prev_pfx));
    model.prefix_override_needed[prev_idx] = true;
    if tier_idx < 3 && (tier_idx + 1..=3).any(|u| model.tier_overrides[u].is_none()) {
        super::monotone::isolate_tier_delta_zero_to_prev_prefix(model, tier_idx);
    } else {
        zero_tier_delta_weights(model, tier_idx);
    }
    true
}

pub(super) fn calibrate_lufs_trims_from_renders(
    model: &mut SonaModelF64,
    renders: &[(Vec<f64>, Vec<f64>); 4],
    warmup: usize,
) {
    let lufs_ultra =
        compute_itu_bs1770_lufs(&renders[3].0, &renders[3].1, model.sample_rate_hz, warmup);
    if lufs_ultra <= -100.0 {
        return;
    }
    for (i, (rl, rr)) in renders.iter().enumerate().take(3) {
        let lufs_t = compute_itu_bs1770_lufs(rl, rr, model.sample_rate_hz, warmup);
        if lufs_t > -100.0 {
            let delta_lu = (lufs_ultra - lufs_t).clamp(-12.0, 12.0);
            model.tier_gain_trim[i] =
                (model.tier_gain_trim[i] * 10.0_f64.powf(delta_lu / 20.0)).clamp(0.0625, 16.0);
        }
    }
}

#[inline]
fn worst_stereo_report(
    l: TierCertificationReport,
    r: TierCertificationReport,
) -> TierCertificationReport {
    TierCertificationReport {
        tier: l.tier,
        phase_lock_db: l.phase_lock_db.max(r.phase_lock_db),
        macro_phase_lock_db: [
            l.macro_phase_lock_db[0].max(r.macro_phase_lock_db[0]),
            l.macro_phase_lock_db[1].max(r.macro_phase_lock_db[1]),
            l.macro_phase_lock_db[2].max(r.macro_phase_lock_db[2]),
        ],
        dyn_env_db: l.dyn_env_db.max(r.dyn_env_db),
        ltas_max_db: l.ltas_max_db.max(r.ltas_max_db),
        excluded_bands: core::array::from_fn(|b| l.excluded_bands[b] && r.excluded_bands[b]),
        excluded_band_residuals: core::array::from_fn(|b| {
            l.excluded_band_residuals[b].max(r.excluded_band_residuals[b])
        }),
        meets_floor: l.meets_floor && r.meets_floor,
    }
}

pub(super) fn certify_single_tier_stereo_with_cache(
    cache: &mut StereoCertTargetCache,
    tier: Tier,
    render: &(Vec<f64>, Vec<f64>),
    target_l: &[f64],
    target_r: &[f64],
    gap_masks: Option<&[DrySilentGapMask; 2]>,
) -> Result<
    (
        f64,
        TierCertificationReport,
        TierCertificationReport,
        TierCertificationReport,
    ),
    TrainError,
> {
    let n = target_l.len().min(target_r.len()).min(cache.n);
    let lufs = compute_itu_bs1770_lufs(&render.0, &render.1, cache.sample_rate_hz, cache.warmup);
    let mask_l = gap_masks.map(|m| &m[0]);
    let mask_r = gap_masks.map(|m| &m[1]);
    let rep_l =
        certify_tier_audio_with_cache(cache, tier, 0, &render.0, &target_l[..n], None, mask_l)?;
    let rep_r = if render.0 == render.1 && target_l[..n] == target_r[..n] && mask_l == mask_r {
        rep_l
    } else {
        certify_tier_audio_with_cache(cache, tier, 1, &render.1, &target_r[..n], None, mask_r)?
    };
    Ok((lufs, worst_stereo_report(rep_l, rep_r), rep_l, rep_r))
}

#[must_use]
pub(super) fn recompute_pair_monotone(
    rep_l: &[TierCertificationReport; 4],
    rep_r: &[TierCertificationReport; 4],
) -> [bool; 4] {
    let mut pair_monotone = [true; 4];
    for i in 1..4 {
        pair_monotone[i] = is_tier_pair_monotone(&rep_l[i - 1], &rep_l[i])
            && is_tier_pair_monotone(&rep_r[i - 1], &rep_r[i]);
    }
    pair_monotone
}

pub(super) fn certify_all_tier_renders_stereo_with_cache(
    cache: &mut StereoCertTargetCache,
    renders: &[(Vec<f64>, Vec<f64>); 4],
    target_l: &[f64],
    target_r: &[f64],
    gap_masks: Option<&[DrySilentGapMask; 2]>,
) -> Result<StereoCertBundle, TrainError> {
    let mut tier_lufs = [0.0_f64; 4];
    let mut combined = Vec::with_capacity(4);
    let mut rep_l_vec = Vec::with_capacity(4);
    let mut rep_r_vec = Vec::with_capacity(4);
    for (i, tier) in [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra]
        .into_iter()
        .enumerate()
    {
        let (lufs, worst, rep_l, rep_r) = certify_single_tier_stereo_with_cache(
            cache,
            tier,
            &renders[i],
            target_l,
            target_r,
            gap_masks,
        )?;
        tier_lufs[i] = lufs;
        combined.push(worst);
        rep_l_vec.push(rep_l);
        rep_r_vec.push(rep_r);
    }

    let tier_reports: [TierCertificationReport; 4] =
        combined
            .try_into()
            .map_err(|_| TrainError::InvalidDimensions {
                context: "certify_all_tier_renders_stereo",
                expected: 4,
                actual: 0,
            })?;
    let rep_l: [TierCertificationReport; 4] =
        rep_l_vec
            .try_into()
            .map_err(|_| TrainError::InvalidDimensions {
                context: "certify_all_tier_renders_stereo_l",
                expected: 4,
                actual: 0,
            })?;
    let rep_r: [TierCertificationReport; 4] =
        rep_r_vec
            .try_into()
            .map_err(|_| TrainError::InvalidDimensions {
                context: "certify_all_tier_renders_stereo_r",
                expected: 4,
                actual: 0,
            })?;
    let pair_monotone = recompute_pair_monotone(&rep_l, &rep_r);
    Ok(StereoCertBundle {
        tier_lufs,
        tier_reports,
        rep_l,
        rep_r,
        pair_monotone,
    })
}

pub(super) fn apply_full_quad_phase3_audit(model: &mut SonaModelF64) -> Result<f64, TrainError> {
    // Evaluate `[CLAMP-HEAD-GAIN]` strictly on `LinearReadout`'s direct `{u, HP_p(u)}` bypass
    // per `ref[dsp.head.mid-side-factorization]` across Ultra and all tier overrides without
    // truncating resonant Kautz/FIR peaks.
    let mut readout_gains_l = vec![model.direct_s2_u_gain[0], model.direct_s2_hp_gain[0]];
    let mut readout_gains_r = vec![model.direct_s2_u_gain[1], model.direct_s2_hp_gain[1]];
    let mut mags_l = evaluate_readout_spectral_magnitudes(
        &readout_gains_l,
        model.ro_pole_48k,
        model.sample_rate_hz,
        32,
    );
    let mut mags_r = evaluate_readout_spectral_magnitudes(
        &readout_gains_r,
        model.ro_pole_48k,
        model.sample_rate_hz,
        32,
    );
    for pfx in model.tier_overrides.iter().flatten() {
        let gl = [pfx.direct_s2_u_gain[0], pfx.direct_s2_hp_gain[0]];
        let gr = [pfx.direct_s2_u_gain[1], pfx.direct_s2_hp_gain[1]];
        readout_gains_l.extend_from_slice(&gl);
        readout_gains_r.extend_from_slice(&gr);
        let ov_l =
            evaluate_readout_spectral_magnitudes(&gl, model.ro_pole_48k, model.sample_rate_hz, 32);
        let ov_r =
            evaluate_readout_spectral_magnitudes(&gr, model.ro_pole_48k, model.sample_rate_hz, 32);
        for (dst, src) in mags_l.iter_mut().zip(ov_l) {
            *dst = if dst.is_finite() && src.is_finite() {
                dst.max(src)
            } else {
                f64::NAN
            };
        }
        for (dst, src) in mags_r.iter_mut().zip(ov_r) {
            *dst = if dst.is_finite() && src.is_finite() {
                dst.max(src)
            } else {
                f64::NAN
            };
        }
    }

    let min_delay_samples = model
        .transport_quads
        .iter()
        .flat_map(|t| t.delay_samples)
        .filter(|v| v.is_finite())
        .fold(f64::INFINITY, f64::min)
        .clamp(5.0, 240_000.0);
    let max_delay_excursion = model
        .transport_quads
        .iter()
        .flat_map(|t| t.lfo_depths)
        .filter(|v| v.is_finite())
        .fold(0.0_f64, |a, v| a.max(v.abs()));
    let max_paralru_r_excursion = model
        .core_quads
        .iter()
        .flat_map(|q| q.lru_alpha_rel)
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max);
    let max_tank_g_excursion = model
        .transport_quads
        .iter()
        .map(|t| t.g_loop.abs())
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max);

    let mut p3_in = Phase3AuditInput {
        min_delay_samples,
        max_delay_excursion,
        max_paralru_r_excursion,
        max_tank_g_excursion,
        crossbar_coupled: true,
        ro_pole_48k: (model.ro_pole_48k as f32).clamp(0.0, MAX_RO_POLE_48K_F32),
        readout_gains_l,
        readout_gains_r,
        freq_mag_l: mags_l,
        freq_mag_r: mags_r,
        burst_peak_abs: 1.0,
    };
    let p3_rep = audit_phase3_dynamic_and_head_gain(&mut p3_in)?;

    for (q, tq) in model.transport_quads.iter_mut().enumerate() {
        tq.g_loop = tq
            .g_loop
            .clamp(-p3_in.max_tank_g_excursion, p3_in.max_tank_g_excursion);
        for k in 0..4 {
            let [wl, wr] = model.opt_to_lr[q * 4 + k];
            let lane_floor = if wl.abs() > 0.0 || wr.abs() > 0.0 {
                crate::control::stability::MIN_DELAY_CROSSBAR_V4_SAMP
            } else {
                p3_rep.tightened_min_delay
            };
            tq.lfo_depths[k] =
                tq.lfo_depths[k].clamp(0.0, p3_rep.clamped_delay_excursion.min(512.0));
            tq.ramp_spans_samples[k] = tq.ramp_spans_samples[k].clamp(0.0, 48_000.0);
            let req_d =
                (lane_floor + tq.lfo_depths[k].abs() + 0.5 * tq.ramp_spans_samples[k].abs())
                    .clamp(lane_floor, 240_000.0);
            tq.delay_samples[k] = tq.delay_samples[k]
                .max(p3_rep.tightened_min_delay)
                .max(req_d);
        }
    }
    if p3_rep.head_gain_scale < 1.0 {
        let s = p3_rep.head_gain_scale;
        scale_readout_gains_by(model, s);
    }
    model.ro_pole_48k = f64::from(p3_rep.ro_pole_48k).min(MAX_RO_POLE_48K_F64);
    Ok(p3_rep.head_gain_scale)
}

fn scale_readout_gains_by(model: &mut SonaModelF64, s: f64) {
    // Scale strictly the post-convolver summation side (`direct_s2` + `w_ro[..][6..12]` +
    // convolver outputs `fir` and `kautz.c_*`) so `direct_s2 + Convolver(pre_conv)` scales
    // linearly by `s` rather than quadratically (`s^2`).
    for slot in &mut model.direct_s2_u_gain {
        *slot *= s;
    }
    for slot in &mut model.direct_s2_hp_gain {
        *slot *= s;
    }
    for row in &mut model.w_ro {
        for col in &mut row[6..12] {
            *col *= s;
        }
    }
    for tap in &mut model.fir_l {
        *tap *= s;
    }
    for tap in &mut model.fir_r {
        *tap *= s;
    }
    for k in &mut model.kautz {
        k.c_re_l *= s;
        k.c_im_l *= s;
        k.c_re_r *= s;
        k.c_im_r *= s;
    }
    for ov in &mut model.tier_overrides {
        if let Some(pfx) = ov.as_deref_mut() {
            for c in 0..2 {
                pfx.direct_s2_u_gain[c] *= s;
                pfx.direct_s2_hp_gain[c] *= s;
            }
            for row in &mut pfx.w_ro {
                for cell in &mut row[6..12] {
                    *cell *= s;
                }
            }
            for tap in &mut pfx.fir_l {
                *tap *= s;
            }
            for tap in &mut pfx.fir_r {
                *tap *= s;
            }
            for k in 0..pfx.kautz_c_re_l.len() {
                pfx.kautz_c_re_l[k] *= s;
                pfx.kautz_c_im_l[k] *= s;
                pfx.kautz_c_re_r[k] *= s;
                pfx.kautz_c_im_r[k] *= s;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::model::{SonaModelF64, TierReadoutPrefixF64};
    use crate::solver::pass5_emit::{Pass5EmitConfig, run_pass5_emit_and_certify};

    #[test]
    fn test_head_gain_scale_across_overrides_and_empty_lufs_guard() {
        assert_eq!(compute_itu_bs1770_lufs(&[], &[], 48_000.0, 10), -120.0);
        assert_eq!(
            compute_itu_bs1770_lufs(&[0.0; 256], &[0.0; 256], 48_000.0, 32),
            -120.0
        );
        let mut model = SonaModelF64::new(48_000.0);
        model.pre_conv_u_gain = [0.6, 0.4];
        model.pre_conv_hp_gain = [0.25, -0.15];
        model.w_ro[0][2] = 0.5;
        model.w_ro[0][8] = 0.8;
        model.direct_s2_u_gain = [1.0, 1.0];
        model.direct_s2_hp_gain = [0.0, 0.0];
        model.tier_overrides = [
            Some(Box::new(TierReadoutPrefixF64 {
                pre_conv_u_gain: [0.6, 0.4],
                pre_conv_hp_gain: [0.25, -0.15],
                direct_s2_u_gain: [3.0, 2.5],
                direct_s2_hp_gain: [1.5, 1.25],
                ..Default::default()
            })),
            None,
            Some(Box::new(TierReadoutPrefixF64::default())),
            None,
        ];
        model.tier_overrides[0].as_deref_mut().unwrap().w_ro[0][2] = 0.5;
        model.tier_overrides[0].as_deref_mut().unwrap().w_ro[0][8] = 0.8;
        let n = 512_usize;
        let in_l: Vec<f64> = (0..n).map(|i| 0.25 * ((i as f64) * 0.08).sin()).collect();
        let res = run_pass5_emit_and_certify(
            &mut model,
            &in_l,
            &in_l,
            &in_l,
            &in_l,
            64,
            Pass5EmitConfig::default(),
        )
        .unwrap();
        assert!(res.head_gain_scale > 0.0 && res.head_gain_scale < 1.0);
        assert!((model.direct_s2_u_gain[0] - res.head_gain_scale).abs() <= 1.0e-12);
        assert_eq!(model.pre_conv_u_gain, [0.6, 0.4]);
        assert_eq!(model.pre_conv_hp_gain, [0.25, -0.15]);
        assert_eq!(model.w_ro[0][2], 0.5);
        assert!((model.w_ro[0][8] - 0.8 * res.head_gain_scale).abs() <= 1.0e-12);
        let ov0 = model.tier_overrides[0].as_deref().unwrap();
        assert_eq!(ov0.pre_conv_hp_gain, [0.25, -0.15]);
        assert_eq!(ov0.w_ro[0][2], 0.5);
        assert!((ov0.direct_s2_u_gain[0] - 3.0 * res.head_gain_scale).abs() <= 1.0e-12);
    }

    #[test]
    fn test_zero_tier_delta_weights_syncs_tier1_and_tier2_fp16_bands() {
        let mut model = SonaModelF64::new(48_000.0);
        model.prefix_override_needed = [false, true, true, true];
        model.fir_l[20] = 1.234_567_89;
        model.kautz[5].c_re_l = 0.456_789_12;
        model.kautz[5].b_gamma = 0.789_123_45;
        let mut base = TierReadoutPrefixF64::default();
        base.fir_l[20] = 1.234_567_89;
        base.kautz_c_re_l[5] = 0.456_789_12;
        base.kautz_b_gamma[5] = 0.789_123_45;
        model.tier_overrides = [
            Some(Box::new(base.clone())),
            Some(Box::new(base.clone())),
            Some(Box::new(base.clone())),
            Some(Box::new(base)),
        ];
        zero_tier_delta_weights(&mut model, 1);
        let snapped_fir = f64::from(fp16_to_f32(f32_to_fp16(1.234_567_89_f64 as f32)));
        assert_eq!(model.fir_l[20], 1.234_567_89);
        assert_eq!(model.kautz[5].c_re_l, 0.456_789_12);
        assert_eq!(model.kautz[5].b_gamma, 0.789_123_45);
        assert_eq!(
            model.tier_overrides[0].as_deref().unwrap().fir_l[20],
            1.234_567_89
        );
        assert_eq!(
            model.tier_overrides[1].as_deref().unwrap().fir_l[20],
            snapped_fir
        );

        let mut model2 = SonaModelF64::new(48_000.0);
        model2.prefix_override_needed = [false, false, false, true];
        let mut ov = TierReadoutPrefixF64::default();
        ov.fir_r[35] = -0.321_654_98;
        ov.kautz_b_gamma[9] = 1.111_222_33;
        model2.tier_overrides = [
            Some(Box::new(ov.clone())),
            Some(Box::new(ov.clone())),
            Some(Box::new(ov.clone())),
            Some(Box::new(ov)),
        ];
        zero_tier_delta_weights(&mut model2, 2);
        let snapped_bg = f64::from(fp16_to_f32(f32_to_fp16(1.111_222_33_f64 as f32)));
        assert_eq!(
            model2.tier_overrides[1].as_deref().unwrap().kautz_b_gamma[9],
            1.111_222_33
        );
        assert_eq!(
            model2.tier_overrides[2].as_deref().unwrap().kautz_b_gamma[9],
            snapped_bg
        );
    }
}
