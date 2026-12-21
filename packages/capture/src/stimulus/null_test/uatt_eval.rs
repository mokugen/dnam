#![forbid(unsafe_code)]
//! Coherence-gated `8-Domain UATT` fast certification and patch-retention helpers for
//! [`super::run_live_null_test_and_autopatch`] (`stimulus::null_test::uatt_eval`).

use dnam_train::perceptual::{
    PHASE_COHERENCE_COHERENT_MIN, UattCertTargetCache, UattFastCertMetrics, is_phase_coherent_f32,
};

use crate::proj::schema::DnamProjManifest;

/// Canonical `UATT` repeatability coherence threshold (`phase_coherence <= 0.15` -> incoherent).
pub(super) const PHASE_COHERENCE_INCOHERENT_MAX: f32 = PHASE_COHERENCE_COHERENT_MIN as f32;
/// Canonical `Stage D` / `UATT` phase-lock sentinel for incoherent targets in dB.
pub(super) const INCOHERENT_PHASE_LOCK_SENTINEL_DB: f32 = -120.0;
/// Fallback `Stage D` coreset `phase_lock_db` boundary identifying incoherent stems when
/// `fidelity_profile` is omitted (`-120.0 + 0.5`).
pub(super) const INCOHERENT_CORESET_PHASE_LOCK_SENTINEL_DB: f32 =
    INCOHERENT_PHASE_LOCK_SENTINEL_DB + 0.5;
/// Rig-drift threshold relative to `Stage D` `ReferencePivot` `Ultra` `phase_lock_db`.
pub(super) const RIG_DRIFT_DELTA_DB: f32 = 6.0;
/// Minimum post-patch `phase_lock_db` improvement required to invoke the `rig_drifted` bypass.
const RIG_DRIFT_IMPROVE_DB: f32 = 1.0;
/// Maximum allowed out-of-sample `tone_ltas_db` regression after Cholesky patching.
const OOS_TONE_LTAS_REGRESS_TOL_DB: f64 = 0.03;
/// Maximum allowed out-of-sample `dyn_env_db` regression after Cholesky patching.
const OOS_DYN_ENV_REGRESS_TOL_DB: f64 = 0.05;
/// Maximum allowed `ReferencePivot` coreset tier regression across `Lite..Ultra` in dB.
const CORESET_TIER_REGRESS_TOL_DB: f32 = 0.05;
/// Maximum allowed non-monotonicity slack between adjacent `ReferencePivot` tiers in dB.
const CORESET_TIER_MONO_TOL_DB: f32 = 1.0e-2;
/// Maximum allowed inter-tier loudness mismatch against `Ultra` in LU.
const CORESET_LUFS_TOL_LU: f64 = 0.05;
/// Silence/near-zero energy floor (`sum(x^2)`) used for guide fallback and LUFS gating.
const NEAR_ZERO_ENERGY_FLOOR: f64 = 1.0e-18;
/// Canonical evaluation sample rate in Hz for the 1.0 s null test.
const EVAL_SAMPLE_RATE_HZ: f64 = 48_000.0;

const _: () = assert!(PHASE_COHERENCE_INCOHERENT_MAX > 0.0 && PHASE_COHERENCE_INCOHERENT_MAX < 1.0);
const _: () =
    assert!(INCOHERENT_CORESET_PHASE_LOCK_SENTINEL_DB > INCOHERENT_PHASE_LOCK_SENTINEL_DB);
const _: () = assert!(INCOHERENT_CORESET_PHASE_LOCK_SENTINEL_DB < -119.0);
const _: () = assert!(RIG_DRIFT_DELTA_DB > 0.0 && RIG_DRIFT_IMPROVE_DB > 0.0);
const _: () = assert!(OOS_TONE_LTAS_REGRESS_TOL_DB > 0.0 && OOS_DYN_ENV_REGRESS_TOL_DB > 0.0);

/// Canonical warmup trim for the `1.0s` null-test `UattCertTargetCache` evaluation.
#[inline]
#[must_use]
pub(super) fn canonical_eval_warmup(n_frames: usize) -> usize {
    if n_frames > 64 {
        512.min(n_frames / 4)
    } else {
        0
    }
}

/// Resolves `phase_coherence` from `Ultra` `fidelity_profile`, falling back to `Stage D`
/// `prev_coreset_phase_lock[3]` (`<= -119.5`) or `ReferencePivot` `extracted_physics.law0a_ltv_flag`
/// when `fidelity_profile` is absent.
#[must_use]
pub(super) fn resolve_phase_coherence(
    manifest: &DnamProjManifest,
    prev_coreset_phase_lock: Option<[f32; 4]>,
) -> f32 {
    if let Some(fp) = manifest
        .base
        .slimmable_tiers
        .ultra
        .fidelity_profile
        .as_ref()
    {
        return fp.repeatability.phase_coherence;
    }
    let coreset_incoherent =
        prev_coreset_phase_lock.is_some_and(|p| p[3] <= INCOHERENT_CORESET_PHASE_LOCK_SENTINEL_DB);
    let star_ltv = manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_reference_pivot)
        .and_then(|s| s.extracted_physics.as_ref())
        .is_some_and(|ep| ep.law0a_ltv_flag);
    if coreset_incoherent || star_ltv {
        0.0_f32
    } else {
        1.0_f32
    }
}

/// Returns `true` when `phase_coherence` is non-finite or at/below the canonical `0.15` threshold.
#[inline]
#[must_use]
pub(super) fn is_phase_incoherent(phase_coherence: f32) -> bool {
    !is_phase_coherent_f32(phase_coherence)
}

/// Constructs [`UattCertTargetCache`] once up front over `[warmup..n_frames]`, passing the
/// real dry excitation `dry_l_48k[warmup..n_frames]` as `dry_guide` and falling back to
/// `tl64` only if `dry_l_48k[warmup..n_frames]` has zero/near-zero energy.
pub(super) fn build_uatt_cert_cache(
    dry_l_48k: &[f32],
    y_hw_l: &[f32],
    y_hw_r: Option<&[f32]>,
    n_frames: usize,
    warmup: usize,
    eval_stereo: bool,
) -> Option<UattCertTargetCache> {
    if n_frames <= warmup + 16 || dry_l_48k.len() < n_frames {
        return None;
    }
    let tl64: Vec<f64> = (warmup..n_frames)
        .map(|i| f64::from(y_hw_l.get(i).copied().unwrap_or(0.0)))
        .collect();
    let tr64: Vec<f64> = if eval_stereo {
        (warmup..n_frames)
            .map(|i| {
                f64::from(
                    y_hw_r
                        .and_then(|r| r.get(i).copied())
                        .unwrap_or_else(|| y_hw_l.get(i).copied().unwrap_or(0.0)),
                )
            })
            .collect()
    } else {
        tl64.clone()
    };
    let dry_e: f64 = dry_l_48k[warmup..n_frames]
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum();
    let dry_guide: Vec<f64> = if dry_e > NEAR_ZERO_ENERGY_FLOOR {
        dry_l_48k[warmup..n_frames]
            .iter()
            .map(|&v| f64::from(v))
            .collect()
    } else {
        tl64.clone()
    };
    UattCertTargetCache::new(&dry_guide, &tl64, &tr64, EVAL_SAMPLE_RATE_HZ, 0.0).ok()
}

/// Evaluates `UATT` fast-cert (`phase_lock_db`, `tone_ltas_db`, `dyn_env_db`) on `(ml, mr)`
/// over `[warmup..n_frames]` using a precomputed [`UattCertTargetCache`].
pub(super) fn eval_uatt_fast_cert(
    cache: Option<&mut UattCertTargetCache>,
    ml: &[f32],
    mr: &[f32],
    warmup: usize,
    n_frames: usize,
    eval_stereo: bool,
) -> Option<UattFastCertMetrics> {
    let c = cache?;
    if ml.len() < n_frames || mr.len() < n_frames || n_frames <= warmup {
        return None;
    }
    let ml64: Vec<f64> = ml[warmup..n_frames].iter().map(|&v| f64::from(v)).collect();
    let mr64: Vec<f64> = if eval_stereo {
        mr[warmup..n_frames].iter().map(|&v| f64::from(v)).collect()
    } else {
        ml64.clone()
    };
    c.eval_fast_cert_cached(&ml64, &mr64).ok()
}

/// Coherent patch retention check over out-of-sample `UATT` (`phase_lock_db`, `tone_ltas_db`,
/// `dyn_env_db`) and `ReferencePivot` coreset tier monotonicity / non-regression / LUFS parity.
pub(super) fn coherent_patch_retained(
    pre: &UattFastCertMetrics,
    post: &UattFastCertMetrics,
    prev_coreset_phase_lock: Option<[f32; 4]>,
    post_coreset_phase_lock: Option<[f32; 4]>,
    post_coreset_lufs: Option<[f64; 4]>,
) -> bool {
    let pre_phase_db = pre.phase_lock_db as f32;
    let post_phase_db = post.phase_lock_db as f32;
    let oos_phase_ok = post.phase_lock_db <= pre.phase_lock_db && post_phase_db <= pre_phase_db;
    let oos_ltas_ok = post.tone_ltas_db <= pre.tone_ltas_db + OOS_TONE_LTAS_REGRESS_TOL_DB;
    let oos_dyn_ok = post.dyn_env_db <= pre.dyn_env_db + OOS_DYN_ENV_REGRESS_TOL_DB;

    let coreset_lufs_ok = post_coreset_lufs.is_none_or(|lufs| {
        lufs[3] <= -100.0 || (0..3).all(|t| (lufs[t] - lufs[3]).abs() <= CORESET_LUFS_TOL_LU)
    });
    let coreset_tiers_ok = match (prev_coreset_phase_lock, post_coreset_phase_lock) {
        (Some(prev), Some(post_t)) => {
            let finite_ok = post_t.iter().all(|e| e.is_finite());
            let rig_drifted = pre_phase_db > prev[3] + RIG_DRIFT_DELTA_DB
                && post_phase_db + RIG_DRIFT_IMPROVE_DB < pre_phase_db;
            let mono = post_t[3] <= post_t[2] + CORESET_TIER_MONO_TOL_DB
                && post_t[2] <= post_t[1] + CORESET_TIER_MONO_TOL_DB
                && post_t[1] <= post_t[0] + CORESET_TIER_MONO_TOL_DB;
            let non_regressing = (0..4).all(|t| {
                post_t[t] <= prev[t] + CORESET_TIER_REGRESS_TOL_DB
                    && (prev[t] >= 0.0 || post_t[t] < 0.0)
            });
            coreset_lufs_ok && finite_ok && (rig_drifted || (mono && non_regressing))
        }
        _ => coreset_lufs_ok,
    };

    oos_phase_ok && oos_ltas_ok && oos_dyn_ok && coreset_tiers_ok
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;
    use std::collections::BTreeMap;

    use dnam_engine::schema::{TierFidelityProfile, TierRepeatabilityFidelity};

    use super::*;
    use crate::proj::schema::{ExtractedPhysics, StemProvenance, StemRegistryEntry};

    fn dummy_fast(phase_lock_db: f64, tone_ltas_db: f64, dyn_env_db: f64) -> UattFastCertMetrics {
        UattFastCertMetrics {
            tone_ltas_db,
            dyn_env_db,
            phase_lock_db,
            macro_phase_lock_db: [phase_lock_db; 3],
            model_erb_power: [0.0; 36],
            target_erb_power: [0.0; 36],
        }
    }

    #[test]
    fn test_resolve_phase_coherence_fidelity_and_fallbacks() {
        let mut manifest = DnamProjManifest::default_reference();
        assert_eq!(resolve_phase_coherence(&manifest, None), 1.0);
        assert!(!is_phase_incoherent(1.0));

        // Fallback 1: prev_coreset_phase_lock[3] <= -119.5 -> 0.0
        assert_eq!(
            resolve_phase_coherence(&manifest, Some([-15.0, -18.0, -22.0, -120.0])),
            0.0
        );
        assert_eq!(
            resolve_phase_coherence(&manifest, Some([-15.0, -18.0, -22.0, -25.0])),
            1.0
        );

        // Fallback 2: enabled ReferencePivot stem law0a_ltv_flag -> 0.0
        manifest.stems_registry.push(StemRegistryEntry {
            stem_id: "reference_pivot".into(),
            chunk_id: 0,
            enabled: true,
            is_reference_pivot: true,
            controls_meta: BTreeMap::new(),
            provenance: StemProvenance {
                input_pcm_sha256: "0".repeat(64),
                target_pcm_sha256: "0".repeat(64),
                num_frames: 1_024,
            },
            user_metadata: BTreeMap::new(),
            extracted_physics: Some(ExtractedPhysics {
                law0a_ltv_flag: true,
                ..ExtractedPhysics::default()
            }),
        });
        assert_eq!(resolve_phase_coherence(&manifest, None), 0.0);
        assert!(is_phase_incoherent(0.0));

        // Explicit fidelity_profile overrides fallbacks cleanly in both directions.
        let fp = TierFidelityProfile {
            repeatability: TierRepeatabilityFidelity {
                phase_coherence: 0.42,
                ..TierRepeatabilityFidelity::default()
            },
            ..TierFidelityProfile::default()
        };
        manifest.base.slimmable_tiers.ultra.fidelity_profile = Some(fp);
        assert_eq!(resolve_phase_coherence(&manifest, Some([-120.0; 4])), 0.42);
        assert!(!is_phase_incoherent(0.42));

        manifest
            .base
            .slimmable_tiers
            .ultra
            .fidelity_profile
            .as_mut()
            .unwrap()
            .repeatability
            .phase_coherence = 0.15;
        assert!(is_phase_incoherent(resolve_phase_coherence(
            &manifest, None
        )));
    }

    #[test]
    fn test_uatt_cache_uses_dry_guide_and_retention_enforces_phase_tone_dyn_gates() {
        let n = 4_096usize;
        let warmup = canonical_eval_warmup(n);
        assert_eq!(warmup, 512);
        let dry: Vec<f32> = (0..n)
            .map(|i| {
                let env = if i < 2_048 { 0.05 } else { 0.40 };
                let t = (i as f64) / 48_000.0;
                (env * (TAU * 440.0 * t).sin()) as f32
            })
            .collect();
        // Compressed/saturated target with flattened envelope so dry guide != target guide.
        let wet: Vec<f32> = dry.iter().map(|&x| (2.5 * x).tanh() * 0.2).collect();
        let mut cache =
            build_uatt_cert_cache(&dry, &wet, None, n, warmup, false).expect("uatt cache");
        let dry_zone_cnt = cache.guide().zone_cnt;
        // Dry excitation has soft Zone 0/1 first half + loud Zone 3 second half, unlike compressed wet.
        assert!(dry_zone_cnt[0] + dry_zone_cnt[1] > 0.0);
        let m_exact = eval_uatt_fast_cert(Some(&mut cache), &wet, &wet, warmup, n, false).unwrap();
        assert!(m_exact.phase_lock_db <= -119.5);
        assert!(m_exact.tone_ltas_db <= 1.0e-6);
        assert!(m_exact.dyn_env_db <= 1.0e-6);

        // Zero-dry fallback uses tl64 cleanly without error.
        let zero_dry = vec![0.0_f32; n];
        let mut fallback_cache =
            build_uatt_cert_cache(&zero_dry, &wet, None, n, warmup, false).expect("fallback");
        let m_fb =
            eval_uatt_fast_cert(Some(&mut fallback_cache), &wet, &wet, warmup, n, false).unwrap();
        assert!(m_fb.phase_lock_db <= -119.5);

        // Retention gate checks phase_lock_db, tone_ltas_db (+0.03), dyn_env_db (+0.05), and coreset.
        let pre = dummy_fast(-18.0, 0.20, 0.30);
        let post_ok = dummy_fast(-24.0, 0.22, 0.34);
        assert!(coherent_patch_retained(
            &pre,
            &post_ok,
            Some([-16.0, -18.0, -22.0, -25.0]),
            Some([-16.0, -18.0, -22.0, -25.0]),
            Some([-18.0; 4]),
        ));
        assert!(!coherent_patch_retained(
            &pre,
            &dummy_fast(-24.0, 0.24, 0.30),
            None,
            None,
            None
        ));
        assert!(!coherent_patch_retained(
            &pre,
            &dummy_fast(-24.0, 0.20, 0.36),
            None,
            None,
            None
        ));
        assert!(!coherent_patch_retained(
            &pre,
            &dummy_fast(-17.5, 0.20, 0.30),
            None,
            None,
            None
        ));

        assert!(is_phase_incoherent(f32::NAN));
        assert!(is_phase_incoherent(f32::INFINITY));
        assert!(is_phase_incoherent(PHASE_COHERENCE_INCOHERENT_MAX));
        assert!(!is_phase_incoherent(PHASE_COHERENCE_INCOHERENT_MAX + 0.01));
    }
}
