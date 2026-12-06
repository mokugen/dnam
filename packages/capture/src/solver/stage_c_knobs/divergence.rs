#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Audio-only full-macro-window `8-Domain` stem divergence weights and empirical
//! [`RepeatabilityBaseline`] resolution for `Stage C` (`ADR-0029` Pillar 5).

use std::collections::BTreeMap;

use dnam_train::perceptual::UattRepeatabilityBaseline;
use dnam_train::perceptual::loss::dual_weights::N_DUAL_DOMAINS;
use dnam_train::perceptual::loss::{
    SharedUattLossEvaluator, UattDomainRawLoss, UattLossConfig, build_dry_guide_signal,
};
use dnam_train::{
    SonaModelF64, StemDivergenceProfile, compute_stem_divergence_profile,
    stem_divergence_profile_from_raw,
};
use dnam_vm::control::STAGE_TARGET_SLOTS;
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

use super::{decode_coreset_lr, parse_stem_control_values};
use crate::metrics::TargetRepeatabilityProfile;
use crate::proj::capsules::verify_proj_stmc_capsule;
use crate::proj::schema::DnamProjManifest;
use crate::proj::{STMC_FLAG_MODE_A_SWEEP, STMC_FLAG_STEREO};

const MACRO_DIV_MIN_FRAMES: usize = 20_480;
const MACRO_DIV_FAST_MIN_FRAMES: usize = 18_432;
const MACRO_DIV_DURATION_SEC: f64 = 0.50;
const MACRO_DIV_FAST_DURATION_SEC: f64 = 0.40;
const MACRO_DIV_MAX_WARMUP_FRAMES: usize = 1_024;
const MIN_MACRO_EVAL_FRAMES: usize = 16;

const _: () = assert!(
    MACRO_DIV_MIN_FRAMES >= 16_384 + MACRO_DIV_MAX_WARMUP_FRAMES
        && MACRO_DIV_FAST_MIN_FRAMES >= 16_384 + MACRO_DIV_MAX_WARMUP_FRAMES
        && MACRO_DIV_DURATION_SEC > 0.3413
        && MACRO_DIV_FAST_DURATION_SEC > 0.3413
        && MIN_MACRO_EVAL_FRAMES >= 8
);

/// Resolves an optional left/right [`TargetRepeatabilityProfile`] pair into a [`RepeatabilityBaseline`]
/// at the actual capture sample rate `sample_rate_hz`.
#[must_use]
pub(super) fn resolve_stage_c_repeatability_baseline(
    rep_profiles: Option<[TargetRepeatabilityProfile; 2]>,
    mono_out: bool,
    sample_rate_hz: f64,
) -> Option<UattRepeatabilityBaseline> {
    rep_profiles.map(|profs| {
        TargetRepeatabilityProfile::combine_profiles_to_uatt_baseline(
            profs,
            mono_out,
            sample_rate_hz,
        )
    })
}

/// Returns a uniform fallback [`StemDivergenceProfile`] (`w_mse == 0.0`, `w_stereo == 0.0` when
/// `!is_stereo`) when a control point has insufficient active dry energy or signal length.
#[must_use]
pub(super) fn uniform_fallback_divergence_profile(is_stereo: bool) -> StemDivergenceProfile {
    stem_divergence_profile_from_raw(
        &UattDomainRawLoss::default(),
        [true; N_DUAL_DOMAINS],
        is_stereo,
    )
}

#[inline]
fn inv_tier_trim(model: &SonaModelF64, tier: Tier) -> f64 {
    let trim = model.tier_gain_trim[tier.index()];
    if trim.is_finite() && trim.abs() > 1.0e-6 {
        1.0 / trim
    } else {
        1.0
    }
}

#[inline]
fn window_dry_msq(
    dry_lr: &[[f32; 2]],
    start: usize,
    warmup: usize,
    len: usize,
    keep_in_r: bool,
) -> f64 {
    let active = len.saturating_sub(warmup);
    if active == 0 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for &[l, r] in &dry_lr[start + warmup..start + len] {
        let lf = f64::from(l);
        let rf = f64::from(if keep_in_r { r } else { l });
        sum += 0.5 * (lf * lf + rf * rf);
    }
    sum / (active as f64)
}

fn render_star_zero_stage(
    vm_ultra: &mut SonaVm<'_, DefaultMathBackend>,
    dry_slice: &[[f32; 2]],
    keep_in_r: bool,
    mono_out: bool,
    scale: f64,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let n = dry_slice.len();
    let in_l32: Vec<f32> = dry_slice.iter().map(|lr| lr[0]).collect();
    let in_r32: Vec<f32> = dry_slice
        .iter()
        .map(|lr| if keep_in_r { lr[1] } else { lr[0] })
        .collect();
    vm_ultra.reset_with_latched_stage_targets(&[0.0_f32; STAGE_TARGET_SLOTS], &[0.0_f32; 8]);
    let lat = vm_ultra.get_latency_samples();
    let total = n + lat;
    let mut ext_l = Vec::with_capacity(total);
    ext_l.extend_from_slice(&in_l32);
    ext_l.resize(total, 0.0);
    let mut ext_r = Vec::with_capacity(total);
    ext_r.extend_from_slice(&in_r32);
    ext_r.resize(total, 0.0);
    let (mut out_l, mut out_r) = (vec![0.0_f32; total], vec![0.0_f32; total]);
    vm_ultra
        .process_block(&ext_l, &ext_r, &mut out_l, &mut out_r)
        .ok()?;
    let star_l: Vec<f64> = out_l[lat..total]
        .iter()
        .copied()
        .map(|v| f64::from(v) * scale)
        .collect();
    let star_r: Vec<f64> = if mono_out {
        star_l.clone()
    } else {
        out_r[lat..total]
            .iter()
            .copied()
            .map(|v| f64::from(v) * scale)
            .collect()
    };
    Some((star_l, star_r))
}

/// Pre-decoded macro `StarCenter` & stationary off-center `STMC` cache computing per-stem
/// `8-Domain` [`StemDivergenceProfile`] over the full macro window (`>= 16_384` frames when
/// available) at matched `tier_gain_trim` scale (`ADR-0029` Pillar 5).
pub(super) struct MacroDivergenceCtx<'a> {
    mono_out: bool,
    dual_in: bool,
    sample_rate_hz: f64,
    repeatability: Option<&'a UattRepeatabilityBaseline>,
    dry_lr: &'a [[f32; 2]],
    avail_frames: usize,
    max_macro_frames: usize,
    inv_u: f64,
    star_stmc_wet: Option<Vec<[f32; 2]>>,
    stationary_stems: Vec<(Vec<f32>, Vec<[f32; 2]>)>,
    cached_eval: Option<(usize, usize, SharedUattLossEvaluator)>,
}

impl<'a> MacroDivergenceCtx<'a> {
    /// Builds a [`MacroDivergenceCtx`] from `manifest`, `stmc_by_id`, `dry_lr`, and `base_ultra`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        manifest: &DnamProjManifest,
        stmc_by_id: &BTreeMap<u32, Vec<u8>>,
        dry_lr: &'a [[f32; 2]],
        base_ctrls: &[f32],
        base_ultra: &SonaModelF64,
        max_tier: Tier,
        mono_out: bool,
        dual_in: bool,
        sample_rate_hz: f64,
        active_frames_hint: usize,
        fast_mode: bool,
        repeatability: Option<&'a UattRepeatabilityBaseline>,
    ) -> Self {
        let avail_frames = if active_frames_hint == 0 {
            dry_lr.len()
        } else {
            active_frames_hint.min(dry_lr.len())
        };
        let target_frames = if fast_mode {
            ((MACRO_DIV_FAST_DURATION_SEC * sample_rate_hz).ceil() as usize)
                .max(MACRO_DIV_FAST_MIN_FRAMES)
        } else {
            ((MACRO_DIV_DURATION_SEC * sample_rate_hz).ceil() as usize).max(MACRO_DIV_MIN_FRAMES)
        };
        let max_macro_frames = avail_frames.min(target_frames);
        let inv_u = inv_tier_trim(base_ultra, max_tier);

        let mut star_stmc_wet = None;
        let mut stationary_stems = Vec::new();

        for stem in manifest.stems_registry.iter().filter(|s| s.enabled) {
            let Some(stmc_raw) = stmc_by_id.get(&stem.chunk_id) else {
                continue;
            };
            let Ok(stmc_view) = verify_proj_stmc_capsule(stmc_raw) else {
                continue;
            };
            if (stmc_view.flags & STMC_FLAG_MODE_A_SWEEP) != 0 {
                continue;
            }
            let ch = if (stmc_view.flags & STMC_FLAG_STEREO) != 0 {
                2
            } else {
                1
            };
            let wet_lr = decode_coreset_lr(stmc_view.wet_coreset_fp32, ch);
            if wet_lr.len() < MIN_MACRO_EVAL_FRAMES {
                continue;
            }
            if stem.is_star_center && star_stmc_wet.is_none() {
                star_stmc_wet = Some(wet_lr);
            } else if !stem.is_star_center {
                let ctrls = parse_stem_control_values(manifest, &stem.controls_meta, base_ctrls);
                stationary_stems.push((ctrls, wet_lr));
            }
        }

        Self {
            mono_out,
            dual_in,
            sample_rate_hz,
            repeatability,
            dry_lr,
            avail_frames,
            max_macro_frames,
            inv_u,
            star_stmc_wet,
            stationary_stems,
            cached_eval: None,
        }
    }

    fn find_full_stationary_stem(&self, pt_phys: &[f32], pt_len: usize) -> Option<&[[f32; 2]]> {
        self.stationary_stems.iter().find_map(|(ctrls, wet)| {
            (ctrls.len() == pt_phys.len()
                && wet.len() > pt_len
                && ctrls
                    .iter()
                    .zip(pt_phys)
                    .all(|(&a, &b)| (a - b).abs() <= 1.0e-5))
            .then_some(wet.as_slice())
        })
    }

    fn ensure_star_evaluator(
        &mut self,
        vm_ultra: &mut SonaVm<'_, DefaultMathBackend>,
        off: usize,
        macro_len: usize,
        warmup: usize,
    ) -> Option<&SharedUattLossEvaluator> {
        let cache_hit = self
            .cached_eval
            .as_ref()
            .is_some_and(|&(c_off, c_len, _)| c_off == off && c_len == macro_len);
        if !cache_hit {
            let dry_slice = &self.dry_lr[off..off + macro_len];
            let keep_in_r = self.dual_in || !self.mono_out;
            let in_l: Vec<f64> = dry_slice.iter().map(|lr| f64::from(lr[0])).collect();
            let in_r: Vec<f64> = dry_slice
                .iter()
                .map(|lr| f64::from(if keep_in_r { lr[1] } else { lr[0] }))
                .collect();
            let dry_guide = build_dry_guide_signal(&in_l, &in_r, !self.dual_in);

            let (star_l, star_r) = if let Some(ref star_wet) = self.star_stmc_wet
                && star_wet.len() >= off + macro_len
            {
                let sl: Vec<f64> = star_wet[off..off + macro_len]
                    .iter()
                    .map(|lr| f64::from(lr[0]) * self.inv_u)
                    .collect();
                let sr: Vec<f64> = star_wet[off..off + macro_len]
                    .iter()
                    .map(|lr| f64::from(if self.mono_out { lr[0] } else { lr[1] }) * self.inv_u)
                    .collect();
                (sl, sr)
            } else {
                render_star_zero_stage(vm_ultra, dry_slice, keep_in_r, self.mono_out, self.inv_u)?
            };

            let eval = SharedUattLossEvaluator::new_with_repeatability(
                &dry_guide,
                &star_l,
                &star_r,
                self.repeatability,
                UattLossConfig {
                    sample_rate_hz: self.sample_rate_hz,
                    warmup,
                    is_stereo: !self.mono_out,
                    single_input: !self.dual_in,
                    ..UattLossConfig::default()
                },
            )
            .ok()?;
            self.cached_eval = Some((off, macro_len, eval));
        }
        self.cached_eval.as_ref().map(|(_, _, e)| e)
    }

    /// Computes audio-only `8-Domain` [`StemDivergenceProfile`] for one control point over its
    /// fullest stationary macro window (falling back cleanly to `pt_wet_lr` on sweep points).
    pub(super) fn compute_point_divergence_profile(
        &mut self,
        vm_ultra: &mut SonaVm<'_, DefaultMathBackend>,
        pt_dry_off: usize,
        pt_len: usize,
        pt_wet_lr: &[[f32; 2]],
        pt_phys: &[f32],
    ) -> StemDivergenceProfile {
        let is_stereo = !self.mono_out;
        let (off, macro_len, stem_slice) =
            if let Some(full_wet) = self.find_full_stationary_stem(pt_phys, pt_len) {
                let len = full_wet.len().min(self.max_macro_frames);
                (0_usize, len, &full_wet[..len])
            } else {
                let len = pt_len
                    .min(pt_wet_lr.len())
                    .min(self.avail_frames.saturating_sub(pt_dry_off));
                (pt_dry_off, len, &pt_wet_lr[..len])
            };

        let warmup = (macro_len / 16)
            .min(MACRO_DIV_MAX_WARMUP_FRAMES)
            .min(macro_len.saturating_sub(8));
        let keep_in_r = self.dual_in || !self.mono_out;
        if macro_len < warmup + MIN_MACRO_EVAL_FRAMES
            || window_dry_msq(self.dry_lr, off, warmup, macro_len, keep_in_r) <= 1.0e-18
        {
            return uniform_fallback_divergence_profile(is_stereo);
        }

        let inv_u = self.inv_u;
        let mono_out = self.mono_out;
        let stem_l: Vec<f64> = stem_slice
            .iter()
            .map(|lr| f64::from(lr[0]) * inv_u)
            .collect();
        let stem_r: Vec<f64> = stem_slice
            .iter()
            .map(|lr| f64::from(if mono_out { lr[0] } else { lr[1] }) * inv_u)
            .collect();

        let Some(star_eval) = self.ensure_star_evaluator(vm_ultra, off, macro_len, warmup) else {
            return uniform_fallback_divergence_profile(is_stereo);
        };
        compute_stem_divergence_profile(star_eval, &stem_l, &stem_r, is_stereo)
            .unwrap_or_else(|_| uniform_fallback_divergence_profile(is_stereo))
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::proj::capsules::build_proj_stmc_capsule;
    use crate::proj::directory::StmcTrajectoryWindow;
    use crate::proj::schema::{StemProvenance, StemRegistryEntry};
    use crate::proj::{STMC_FLAG_ENABLED, STMC_FLAG_STAR_CENTER};
    use dnam_train::perceptual::loss::dual_weights::UattDualDomain;
    use dnam_train::{Pass5EmitConfig, encode_model_to_dnam_bin};
    use dnam_vm::bin::{DnamBinView, strip_dnam_bin_to_tier};
    use zerocopy::IntoBytes;

    use super::*;

    #[test]
    fn test_macro_divergence_uses_full_stmc_bispectrum_and_respects_mono_stereo_flag() {
        let sr = 48_000.0_f64;
        let n = 20_480_usize;
        let dry: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let s = (0.24 * (TAU * 180.0 * t).sin()
                    + 0.16 * (TAU * 1_200.0 * t).sin()
                    + 0.12 * (TAU * 4_500.0 * t).sin()) as f32;
                [s, s]
            })
            .collect();
        let star_wet = dry.clone();
        // Slow 3 Hz AM tremolo diverges strongly in ModAm + Bispectrum (which is only active on macro >= 16_384).
        let mod_wet: Vec<[f32; 2]> = dry
            .iter()
            .enumerate()
            .map(|(i, &[l, r])| {
                let g = (1.0 + 0.55 * (TAU * 3.0 * (i as f64) / sr).sin()) as f32;
                [g * l, g * r]
            })
            .collect();

        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.controls_schema.push(
            serde_json::from_value(serde_json::json!({
                "id": "depth",
                "name": "Depth",
                "type": "range",
                "lobatto_degree": 2,
                "declared_range": [0.0, 1.0],
                "safe_clamped_range": [0.0, 1.0],
                "default": 0.0
            }))
            .unwrap(),
        );
        let prov = StemProvenance {
            input_pcm_sha256: "0".repeat(64),
            target_pcm_sha256: "1".repeat(64),
            num_frames: n as u64,
        };
        manifest.stems_registry = vec![
            StemRegistryEntry {
                stem_id: "star".into(),
                chunk_id: 0,
                enabled: true,
                is_star_center: true,
                controls_meta: BTreeMap::from([("depth".into(), serde_json::json!(0.0))]),
                provenance: prov.clone(),
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
            },
            StemRegistryEntry {
                stem_id: "mod_hi".into(),
                chunk_id: 1,
                enabled: true,
                is_star_center: false,
                controls_meta: BTreeMap::from([("depth".into(), serde_json::json!(1.0))]),
                provenance: prov,
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
            },
        ];

        let mk_stmc = |id: u16, wet: &[[f32; 2]]| -> Vec<u8> {
            let stmc_frames = crate::CORESET_FP32_MIN_FRAMES_PER_STEM;
            let mut raw = Vec::with_capacity(stmc_frames * 2);
            for i in 0..stmc_frames {
                let [l, r] = if i < wet.len() { wet[i] } else { [0.0, 0.0] };
                raw.push(l);
                raw.push(r);
            }
            let flags = STMC_FLAG_ENABLED
                | STMC_FLAG_STEREO
                | if id == 0 { STMC_FLAG_STAR_CENTER } else { 0 };
            build_proj_stmc_capsule(
                id,
                flags,
                1.0,
                0.0,
                &[0; 88],
                0,
                &[StmcTrajectoryWindow {
                    control_id: 0,
                    ctrl_kind: 0,
                    active_opt: 0,
                    u_phys: f32::from(id),
                    window_weight: 1.0,
                    emr_velocity: 0.0,
                }],
                &[0; 4_096],
                raw.as_bytes(),
            )
            .unwrap()
        };
        let mut stmc_by_id = BTreeMap::new();
        stmc_by_id.insert(0, mk_stmc(0, &star_wet));
        stmc_by_id.insert(1, mk_stmc(1, &mod_wet));

        let mut model = SonaModelF64::new(sr);
        model.tier_gain_trim[3] = 2.0;
        let bin = encode_model_to_dnam_bin(&model, Pass5EmitConfig::default()).unwrap();
        let ultra_sl = strip_dnam_bin_to_tier(&bin, Tier::Ultra).unwrap();
        let uv = DnamBinView::parse(ultra_sl).unwrap();
        let mut vm_ultra =
            SonaVm::<DefaultMathBackend>::from_view_owned(&uv, Tier::Ultra, sr as f32, false)
                .unwrap();

        let mut ctx_mono = MacroDivergenceCtx::new(
            &manifest,
            &stmc_by_id,
            &dry,
            &[0.0],
            &model,
            Tier::Ultra,
            true,
            false,
            sr,
            n,
            false,
            None,
        );
        // Pass only 2_048 frames as pt_wet_lr; MacroDivergenceCtx must pull full 20_480 STMC slice.
        let prof_mono = ctx_mono.compute_point_divergence_profile(
            &mut vm_ultra,
            0,
            2_048,
            &mod_wet[..2_048],
            &[1.0],
        );
        assert!(prof_mono.active[UattDualDomain::Bispectrum as usize]);
        assert_eq!(prof_mono.weights.w_stereo, 0.0);
        assert_eq!(prof_mono.weights.w_mse, 0.0);
        assert!(
            prof_mono.rho[UattDualDomain::ModAm as usize] > 1.0,
            "full macro window must detect 3 Hz AM divergence: rho={:?}",
            prof_mono.rho
        );
    }
}
