#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Audio-driven off-center `STMC` spectral-shape divergence detector returning the
//! slope-weighted log-frequency pivot in `[300, 6500] Hz` (`REQ-1.6`, `REQ-1.9`).

use std::collections::BTreeMap;

use dnam_train::losses::{Welch33TargetCache, canonical_ltas_33_centers_hz};
use zerocopy::FromBytes;

use crate::proj::STMC_FLAG_STEREO;
use crate::proj::directory::StmcHeader128BWire;
use crate::proj::schema::DnamProjManifest;
use crate::solver::{canonical_besr_warmup, decode_coreset_lr};

pub(super) const MIN_PIVOT_HZ: f64 = 300.0;
pub(super) const MAX_PIVOT_HZ: f64 = 6_500.0;
const MIN_SPECTRAL_SHAPE_SPREAD_DB: f64 = 0.75;

const _: () = assert!(MIN_PIVOT_HZ < MAX_PIVOT_HZ);
const _: () = assert!(MIN_SPECTRAL_SHAPE_SPREAD_DB > 0.0);

fn mid_channel_f64(lr: &[[f32; 2]]) -> Vec<f64> {
    lr.iter()
        .map(|&[l, r]| 0.5 * (f64::from(l) + f64::from(r)))
        .collect()
}

fn eval_slice_divergence(
    slice_mid: &[f64],
    star_db: &[f64; 33],
    peak_star_db: f64,
    centers: &[f64; 33],
) -> Option<(f64, f64, f64)> {
    let n = slice_mid.len();
    if n < 512 {
        return None;
    }
    let warmup = canonical_besr_warmup(n).min(n / 4);
    let cache = Welch33TargetCache::new(slice_mid, warmup, 48_000.0).ok()?;
    let mut act_bands = Vec::with_capacity(33);
    for b in 0..33 {
        if centers[b] >= 60.0 && centers[b] <= 14_000.0 && star_db[b] > peak_star_db - 45.0 {
            let db = 10.0 * cache.tgt_band_p[b].max(1.0e-24).log10();
            act_bands.push((b, db - star_db[b]));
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
        sum_w_logf += w * 0.5 * (centers[b0].ln() + centers[b1].ln());
    }
    Some((rms_db, sum_w, sum_w_logf))
}

fn compute_star_slice_db(
    star_mid: &[f64],
    range: core::ops::Range<usize>,
) -> Option<([f64; 33], f64)> {
    let slice = star_mid.get(range)?;
    let n = slice.len();
    if n < 512 {
        return None;
    }
    let warmup = canonical_besr_warmup(n).min(n / 4);
    let cache = Welch33TargetCache::new(slice, warmup, 48_000.0).ok()?;
    let db: [f64; 33] = core::array::from_fn(|b| 10.0 * cache.tgt_band_p[b].max(1.0e-24).log10());
    let peak = db.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Some((db, peak))
}

/// Detects whether enabled non-`StarCenter` stems in `stmc_by_id` exhibit statistically
/// significant gain-normalized spectral-shape divergence (`>= 0.75 dB` RMS across active Welch-33
/// bands) vs `star_wet_lr`, returning the slope-weighted log-frequency pivot in `[300, 6500] Hz`.
/// Strictly audio-driven with zero fixture, device, or control-name heuristics (`REQ-1.6`, `REQ-1.9`).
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
    let centers = canonical_ltas_33_centers_hz();
    type StarSliceLtas = ([f64; 33], f64);
    let mut star_slice_cache: BTreeMap<(usize, usize), Option<StarSliceLtas>> = BTreeMap::new();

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
                .or_insert_with(|| compute_star_slice_db(&star_mid, r.clone()));
            let Some((star_db, peak_star_db)) = star_slice.as_ref() else {
                continue;
            };
            if let Some((rms_db, sw, sw_logf)) =
                eval_slice_divergence(&stem_mid[r], star_db, *peak_star_db, &centers)
            {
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
        assert!(eval_slice_divergence(&[0.1; 256], &[0.0; 33], 0.0, &[100.0; 33]).is_none());
        assert!(compute_star_slice_db(&[0.1; 256], 0..256).is_none());

        manifest.stems_registry = vec![
            mk_stem("star", 0, true),
            mk_stem("missing", 9, false),
            mk_stem("header_only", 1, false),
            mk_stem("short", 2, false),
            mk_stem("lp_long", 3, false),
        ];
        let n = 12_288_usize;
        let centers = canonical_ltas_33_centers_hz();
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
