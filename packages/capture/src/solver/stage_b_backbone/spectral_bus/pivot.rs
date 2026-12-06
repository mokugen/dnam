#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Audio-driven off-center `STMC` spectral-shape divergence detector returning the
//! slope-weighted log-frequency pivot in `[300, 6500] Hz` (`REQ-1.6`, `REQ-1.9`).

use std::collections::BTreeMap;

use dnam_train::perceptual::erblet::layouts::ErbletLayoutPreset;
use dnam_train::perceptual::{N_ERB_BANDS, UattCertTargetCache};
use zerocopy::FromBytes;

use crate::proj::STMC_FLAG_STEREO;
use crate::proj::directory::StmcHeader128BWire;
use crate::proj::schema::DnamProjManifest;
use crate::solver::{canonical_eval_warmup, decode_coreset_lr};

pub(super) const MIN_PIVOT_HZ: f64 = 300.0;
pub(super) const MAX_PIVOT_HZ: f64 = 6_500.0;
const MIN_SPECTRAL_SHAPE_SPREAD_DB: f64 = 0.75;

const _: () = assert!(MIN_PIVOT_HZ < MAX_PIVOT_HZ);
const _: () = assert!(MIN_SPECTRAL_SHAPE_SPREAD_DB > 0.0);

struct StarSliceErbCache {
    cache: UattCertTargetCache,
    centers_hz: [f64; N_ERB_BANDS],
    warmup: usize,
}

fn mid_channel_f64(lr: &[[f32; 2]]) -> Vec<f64> {
    lr.iter()
        .map(|&[l, r]| 0.5 * (f64::from(l) + f64::from(r)))
        .collect()
}

fn eval_slice_divergence(
    slice_mid: &[f64],
    star_slice: &mut StarSliceErbCache,
) -> Option<(f64, f64, f64)> {
    let n = slice_mid.len();
    if n < 512 || n <= star_slice.warmup + 8 {
        return None;
    }
    let stem_post = &slice_mid[star_slice.warmup..n];
    let (_, model_erb_power, _) = star_slice
        .cache
        .eval_erb36_tone_ltas_and_powers(stem_post, stem_post)
        .ok()?;
    let mut act_bands = Vec::with_capacity(N_ERB_BANDS);
    for b in 0..N_ERB_BANDS {
        let fc = star_slice.centers_hz[b];
        if (60.0..=14_000.0).contains(&fc) && star_slice.cache.band_excited(b) {
            let tgt_rms = star_slice.cache.band_target_rms(b).max(1.0e-18);
            let mdl_rms = star_slice
                .cache
                .band_model_rms(b, model_erb_power[b])
                .max(1.0e-18);
            let delta_db = 20.0 * (mdl_rms / tgt_rms).log10();
            act_bands.push((b, delta_db));
        }
    }
    if act_bands.len() < 4 {
        return None;
    }
    let mean_delta = act_bands.iter().map(|&(_, d)| d).sum::<f64>() / (act_bands.len() as f64);
    let residuals: Vec<(usize, f64)> = act_bands
        .iter()
        .map(|&(b, d)| (b, d - mean_delta))
        .collect();
    let rms_db =
        (residuals.iter().map(|&(_, r)| r * r).sum::<f64>() / (residuals.len() as f64)).sqrt();
    if rms_db < MIN_SPECTRAL_SHAPE_SPREAD_DB {
        return Some((rms_db, 0.0, 0.0));
    }
    let (mut sum_w, mut sum_w_logf) = (0.0_f64, 0.0_f64);
    for pair in residuals.windows(2) {
        let (b0, r0) = pair[0];
        let (b1, r1) = pair[1];
        let w = (r1 - r0).powi(2);
        sum_w += w;
        sum_w_logf += w * 0.5 * (star_slice.centers_hz[b0].ln() + star_slice.centers_hz[b1].ln());
    }
    Some((rms_db, sum_w, sum_w_logf))
}

fn build_star_slice_cache(
    star_mid: &[f64],
    range: core::ops::Range<usize>,
) -> Option<StarSliceErbCache> {
    let slice = star_mid.get(range)?;
    let n = slice.len();
    if n < 512 {
        return None;
    }
    let warmup = canonical_eval_warmup(n).min(n / 4);
    if n <= warmup + 8 {
        return None;
    }
    let star_post = &slice[warmup..n];
    let cache = UattCertTargetCache::new(star_post, star_post, star_post, 48_000.0, 0.0).ok()?;
    let centers_hz = ErbletLayoutPreset::for_sample_rate(48_000, star_post.len())
        .ok()?
        .centers_hz;
    Some(StarSliceErbCache {
        cache,
        centers_hz,
        warmup,
    })
}

/// Detects whether enabled non-`StarCenter` stems in `stmc_by_id` exhibit statistically
/// significant gain-normalized spectral-shape divergence (`>= 0.75 dB` RMS across excited
/// `36-band` Glasberg-Moore ERBlet bands) vs `star_wet_lr`, returning the slope-weighted
/// log-frequency pivot in `[300, 6500] Hz`. Strictly audio-driven (`REQ-1.6`, `REQ-1.9`).
#[must_use]
pub(crate) fn detect_offcenter_spectral_pivot_hz(
    manifest: &DnamProjManifest,
    stmc_by_id: &BTreeMap<u32, Vec<u8>>,
    star_wet_lr: &[[f32; 2]],
    active_frames: usize,
) -> Option<f64> {
    if manifest.base.controls_schema.is_empty() || star_wet_lr.len() < 1_024 {
        return None;
    }
    let star_n = if active_frames == 0 {
        star_wet_lr.len()
    } else {
        active_frames.min(star_wet_lr.len())
    };
    if star_n < 1_024 {
        return None;
    }
    let star_mid = mid_channel_f64(&star_wet_lr[..star_n]);
    let mut star_slice_cache: BTreeMap<(usize, usize), Option<StarSliceErbCache>> = BTreeMap::new();

    let mut max_rms_db = 0.0_f64;
    let (mut total_w, mut total_w_logf) = (0.0_f64, 0.0_f64);
    for stem in manifest
        .stems_registry
        .iter()
        .filter(|s| s.enabled && !s.is_star_center)
    {
        let Some(stmc_bytes) = stmc_by_id.get(&stem.chunk_id) else {
            continue;
        };
        if stmc_bytes.len() <= 4_800 {
            continue;
        }
        let flags =
            StmcHeader128BWire::ref_from_prefix(stmc_bytes).map_or(0, |(h, _)| h.flags.get());
        let ch = if (flags & STMC_FLAG_STEREO) != 0 {
            2
        } else {
            1
        };
        let wet_lr = decode_coreset_lr(&stmc_bytes[4_800..], ch);
        let n_s = if active_frames == 0 {
            wet_lr.len()
        } else {
            active_frames.min(wet_lr.len())
        }
        .min(star_n);
        if n_s < 512 {
            continue;
        }
        let stem_mid = mid_channel_f64(&wet_lr[..n_s]);
        let mut ranges = Vec::with_capacity(3);
        ranges.push(0..n_s);
        if n_s >= 12_288 {
            let third = n_s / 3;
            ranges.push(0..third);
            ranges.push((n_s - third)..n_s);
        }
        for r in ranges {
            let star_slice = star_slice_cache
                .entry((r.start, r.end))
                .or_insert_with(|| build_star_slice_cache(&star_mid, r.clone()));
            let Some(star_cache) = star_slice.as_mut() else {
                continue;
            };
            if let Some((rms_db, sw, sw_logf)) = eval_slice_divergence(&stem_mid[r], star_cache) {
                max_rms_db = max_rms_db.max(rms_db);
                total_w += sw;
                total_w_logf += sw_logf;
            }
        }
    }

    if max_rms_db < MIN_SPECTRAL_SHAPE_SPREAD_DB || total_w <= 1.0e-12 {
        return None;
    }
    let pivot = (total_w_logf / total_w).exp();
    pivot
        .is_finite()
        .then(|| pivot.clamp(MIN_PIVOT_HZ, MAX_PIVOT_HZ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proj::schema::{StemProvenance, StemRegistryEntry};
    use crate::proj::{STMC_FLAG_ENABLED, STMC_FLAG_STAR_CENTER};
    use dnam_engine::schema::ControlSchemaDef;
    use zerocopy::{FromZeros, IntoBytes};

    fn mk_stem(id: &str, chunk_id: u32, is_star: bool) -> StemRegistryEntry {
        StemRegistryEntry {
            stem_id: id.to_string(),
            chunk_id,
            enabled: true,
            is_star_center: is_star,
            controls_meta: BTreeMap::new(),
            provenance: StemProvenance {
                input_pcm_sha256: "a".repeat(64),
                target_pcm_sha256: "b".repeat(64),
                num_frames: 16_384,
            },
            user_metadata: BTreeMap::new(),
            extracted_physics: None,
        }
    }

    fn mk_stmc(chunk_id: u32, flags: u16, samples: &[[f32; 2]]) -> Vec<u8> {
        let mut hdr = [0_u8; 4_800];
        let mut wire = StmcHeader128BWire::new_zeroed();
        wire.stem_index.set(chunk_id as u16);
        wire.flags.set(flags);
        hdr[..core::mem::size_of::<StmcHeader128BWire>()].copy_from_slice(wire.as_bytes());
        let mut out = hdr.to_vec();
        if (flags & STMC_FLAG_STEREO) != 0 {
            for &[l, r] in samples {
                out.extend_from_slice(&l.to_le_bytes());
                out.extend_from_slice(&r.to_le_bytes());
            }
        } else {
            for &[l, _] in samples {
                out.extend_from_slice(&l.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn test_pivot_edge_guards_and_multislice_long_stems() {
        let mut manifest = DnamProjManifest::default_reference();
        let long_star = vec![[0.1_f32, 0.1_f32]; 1_024];
        assert!(
            detect_offcenter_spectral_pivot_hz(&manifest, &BTreeMap::new(), &long_star, 0)
                .is_none()
        );

        let sw: ControlSchemaDef = serde_json::from_value(serde_json::json!({
            "id": "voicing",
            "name": "Voicing",
            "type": "switch",
            "declared_options": ["A", "B"],
            "active_options": ["A", "B"],
            "default": "A"
        }))
        .unwrap();
        manifest.base.controls_schema.push(sw);
        assert!(
            detect_offcenter_spectral_pivot_hz(&manifest, &BTreeMap::new(), &long_star[..512], 0)
                .is_none()
        );
        assert!(
            detect_offcenter_spectral_pivot_hz(&manifest, &BTreeMap::new(), &long_star, 512)
                .is_none()
        );
        assert!(build_star_slice_cache(&[0.1; 256], 0..256).is_none());
        let mut valid_cache = build_star_slice_cache(&vec![0.1; 1_024], 0..1_024).unwrap();
        assert!(eval_slice_divergence(&[0.1; 256], &mut valid_cache).is_none());

        manifest.stems_registry = vec![
            mk_stem("star", 0, true),
            mk_stem("missing", 9, false),
            mk_stem("header_only", 1, false),
            mk_stem("short", 2, false),
            mk_stem("lp_long", 3, false),
        ];
        let n = 12_288_usize;
        let centers = ErbletLayoutPreset::for_sample_rate(48_000, n)
            .unwrap()
            .centers_hz;
        let star_lr: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let t = (i as f64) / 48_000.0;
                let s: f64 = centers
                    .iter()
                    .enumerate()
                    .map(|(k, &hz)| (core::f64::consts::TAU * hz * t + k as f64 * 0.2).sin())
                    .sum();
                let x = (0.04 * s) as f32;
                [x, x]
            })
            .collect();
        let alpha = (-core::f64::consts::TAU * 1_400.0 / 48_000.0).exp() as f32;
        let mut lp = 0.0_f32;
        let lp_lr: Vec<[f32; 2]> = star_lr
            .iter()
            .map(|&[l, _]| {
                lp = (1.0 - alpha) * l + alpha * lp;
                [lp, lp]
            })
            .collect();
        let mut stmc = BTreeMap::new();
        stmc.insert(1, vec![0_u8; 4_800]);
        stmc.insert(2, mk_stmc(2, STMC_FLAG_ENABLED, &star_lr[..256]));
        stmc.insert(
            3,
            mk_stmc(3, STMC_FLAG_ENABLED | STMC_FLAG_STAR_CENTER, &lp_lr),
        );
        let p = detect_offcenter_spectral_pivot_hz(&manifest, &stmc, &star_lr, 0)
            .expect("long mono slice pivot");
        assert!((MIN_PIVOT_HZ..=MAX_PIVOT_HZ).contains(&p));
    }
}
