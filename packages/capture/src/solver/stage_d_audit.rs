#![forbid(unsafe_code)]
//! Stage D (`3-Phase Audit`, Mode-Matched `Live 2x` / `Master 4x` Certification, `REQ-5.5`
//! Single-Weight `Live <-> Master` Passband Parity, Psychoacoustic-JND Monotonicity,
//! `LUFS` Inter-Tier Loudness Parity, `[STAB-ZERO-DC]` Certification & `3-Layer Buyer Watermarking`,
//! `solver::stage_d_audit`).
//!
//! Canonical References:
//! - `docs/specs/training/webgpu_and_varpro_solver.md` (`ref[train.pipeline.host-parity-and-export]`)
//! - `docs/specs/architecture/psychoacoustic_quality_and_tiers.md` (`ref[qual.tiers.stratification]`)
//! - `docs/specs/security/watermarking_and_marketplace.md` (`ref[sec.watermark.reciprocal-gauge]`)

mod mode_cert;
pub mod watermark;

pub use mode_cert::{
    REQ_5_5_LIVE_MASTER_PARITY_MAX_DB, certification_offline_bounce_for_tier,
    compute_integrated_lufs, measure_live_master_passband_parity_db,
};
pub use watermark::{
    BuyerWatermarkConfig, derive_buyer_gauge_params, derive_buyer_phase_seed,
    derive_buyer_so8_gauge, derive_buyer_tardos_codebook, export_runtime_dnam_preview,
    export_runtime_dnam_watermarked, extract_arena_pole_angles_16, extract_arena_pole_angles_32,
    extract_arena_pole_angles_34, identify_pole_angles_blackbox_from_audio,
    render_blackbox_probe_response,
};

use dnam_engine::schema::{DnamError, FidelityAdvisoryReport};
use dnam_train::perceptual::{
    UattCertTargetCache, UattEvaluator, UattTierSummary, check_uatt_adjacent_monotone,
};
use dnam_train::{decode_dnam_bin_to_v5_model, encode_v5_model_to_dnam_bin};
use dnam_vm::Tier;
use dnam_vm::bin::DnamBinView;

use self::mode_cert::render_vm_tier_mode;
use crate::audit::{run_full_3phase_arena_audit, run_head_only_3phase_arena_audit};
use crate::metrics::{build_fidelity_advisory_report, to_engine_tier_fidelity_profile};
use crate::proj::bundle::sync_manifest_transport_delay_history;
use crate::proj::schema::{DnamProjManifest, SolverTelemetrySummary};
use crate::proj::verify_dnam_bin_zero_dc;
use crate::solver::canonical_eval_warmup;
use crate::solver::stage_a_probe::encode_v5_with_preserved_controls;

const ALL_TIERS: [Tier; 4] = [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra];

/// Options controlling Stage D 3-Phase audit depth and inter-tier loudness calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageDAuditOptions {
    /// `true` on Path 2 (`ReferencePivot` re-pool); `false` on Path 1 (`0-ULP` `ReferencePivot` invariance).
    pub full_backbone_audit: bool,
    /// `true` on Path 2 to calibrate `<= 0.05 LU` inter-tier `tier_gain_trim` multipliers.
    pub calibrate_tier_trims: bool,
    /// `true` to re-run mode-matched v5.0 `ReferencePivot` loudness trim re-emission during Stage D.
    pub reemit_pass5_backbone: bool,
    /// `true` to cap post-Stage-B `eval_tiers_via_vm` evaluation length to `16_384` samples in fast threshold-stop mode.
    pub fast_eval_cap: bool,
}

impl StageDAuditOptions {
    /// Path 2 full backbone audit with inter-tier loudness trim calibration and re-emission.
    pub const PATH2_FULL: Self = Self {
        full_backbone_audit: true,
        calibrate_tier_trims: true,
        reemit_pass5_backbone: true,
        fast_eval_cap: false,
    };
    /// Path 2 full audit after Stage B already certified `ReferencePivot` trims,
    /// avoiding post-Stage-C `tier_gain_trim` mutations.
    pub const PATH2_POST_STAGE_B_CERTIFIED: Self = Self {
        full_backbone_audit: true,
        calibrate_tier_trims: false,
        reemit_pass5_backbone: false,
        fast_eval_cap: false,
    };
    /// Fast threshold-stop variant of [`Self::PATH2_POST_STAGE_B_CERTIFIED`] bounding `eval_tiers_via_vm`
    /// to `16_384` samples while preserving full audit, zero-DC, and advisory invariants.
    pub const PATH2_POST_STAGE_B_FAST_STOP: Self = Self {
        full_backbone_audit: true,
        calibrate_tier_trims: false,
        reemit_pass5_backbone: false,
        fast_eval_cap: true,
    };
    /// Path 1 incremental head-only audit preserving existing trims and `ReferencePivot` outputs.
    pub const PATH1_HEAD_ONLY: Self = Self {
        full_backbone_audit: false,
        calibrate_tier_trims: false,
        reemit_pass5_backbone: false,
        fast_eval_cap: false,
    };
}

/// Output summary from Stage D finalization & 3-Phase audit (`ref[train.pipeline.host-parity-and-export]`).
#[derive(Debug, Clone, PartialEq)]
pub struct StageDSolveOutput {
    /// Wall-clock Stage D execution time in milliseconds.
    pub elapsed_ms: f32,
    /// Post-warmup `[Lite, Full, Pro, Ultra]` `ReferencePivot` `PhaseLock_dB` in dB
    /// (`Lite`/`Full` rendered in `RenderMode::Live`; `Pro`/`Ultra` in `RenderMode::Master`).
    pub tier_phase_lock_db: [f32; 4],
    /// Post-warmup `[Lite, Full, Pro, Ultra]` `ReferencePivot` integrated loudness in LUFS.
    pub tier_lufs: [f64; 4],
    /// Adjacent-tier psychoacoustic-JND monotonicity verdict (`check_uatt_adjacent_monotone`)
    /// when `ReferencePivot` UATT summaries were evaluated (`[Lite->Full, Full->Pro, Pro->Ultra]`).
    pub adjacent_monotone_ok: Option<bool>,
    /// Measured single-weight `REQ-5.5` `Live 2x <-> Master 4x` passband (`0..20 kHz`) delta in dB
    /// on the retained top tier when audio evaluation was active.
    pub live_master_parity_db: Option<f64>,
}

#[inline]
fn now_ms_token() -> Option<std::time::Instant> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        Some(std::time::Instant::now())
    }
    #[cfg(target_arch = "wasm32")]
    {
        None
    }
}

#[inline]
fn elapsed_ms_since(token: Option<std::time::Instant>) -> f32 {
    token.map_or(0.0, |t| t.elapsed().as_secs_f32() * 1_000.0)
}

#[inline]
fn map_stage_err(err: impl core::fmt::Display) -> DnamError {
    DnamError::SchemaValidationError(format!("{err}"))
}

fn eval_rendered_phase_lock_db(
    out_l: &[f32],
    out_r: &[f32],
    dry_lr: Option<&[[f32; 2]]>,
    wet_lr: &[[f32; 2]],
    mono_out: bool,
    warmup: usize,
) -> f32 {
    let n = out_l.len().min(out_r.len()).min(wet_lr.len());
    if n <= warmup {
        return 0.0;
    }
    let tgt_e: f64 = wet_lr[warmup..n]
        .iter()
        .map(|lr| {
            let l = f64::from(lr[0]);
            if mono_out {
                l * l
            } else {
                let r = f64::from(lr[1]);
                l * l + r * r
            }
        })
        .sum();
    if tgt_e <= 1.0e-18 {
        let out_e: f64 = out_l[warmup..n]
            .iter()
            .zip(&out_r[warmup..n])
            .map(|(&ol, &or)| {
                let l = f64::from(ol);
                if mono_out {
                    l * l
                } else {
                    let r = f64::from(or);
                    l * l + r * r
                }
            })
            .sum();
        return if out_e <= 1.0e-18 { -120.0 } else { 0.0 };
    }
    if n <= warmup + 8 {
        return 0.0;
    }
    let mdl_l: Vec<f64> = out_l[warmup..n].iter().copied().map(f64::from).collect();
    let mdl_r: Vec<f64> = if mono_out {
        mdl_l.clone()
    } else {
        out_r[warmup..n].iter().copied().map(f64::from).collect()
    };
    let tgt_l: Vec<f64> = wet_lr[warmup..n]
        .iter()
        .map(|lr| f64::from(lr[0]))
        .collect();
    let tgt_r: Vec<f64> = wet_lr[warmup..n]
        .iter()
        .map(|lr| f64::from(if mono_out { lr[0] } else { lr[1] }))
        .collect();
    let dry_mid: Vec<f64> = if let Some(dry) = dry_lr.filter(|d| d.len() >= n) {
        dry[warmup..n]
            .iter()
            .map(|lr| 0.5 * (f64::from(lr[0]) + f64::from(if mono_out { lr[0] } else { lr[1] })))
            .collect()
    } else {
        tgt_l
            .iter()
            .zip(&tgt_r)
            .map(|(&l, &r)| 0.5 * (l + r))
            .collect()
    };
    let Ok(mut cache) = UattCertTargetCache::new(&dry_mid, &tgt_l, &tgt_r, 48_000.0, 0.0) else {
        return 0.0;
    };
    cache
        .eval_fast_cert_cached(&mdl_l, &mdl_r)
        .map_or(0.0, |m| m.phase_lock_db as f32)
}

struct VmEvalInputs<'a> {
    dry_lr: &'a [[f32; 2]],
    star_wet_lr: Option<&'a [[f32; 2]]>,
    len: usize,
    warmup: usize,
    mono_out: bool,
    dual_in: bool,
}

fn eval_tiers_via_vm(
    dnam_bin: &[u8],
    inputs: &VmEvalInputs<'_>,
    tier_lufs: &mut [f64; 4],
    tier_phase_lock_db: &mut [f32; 4],
) -> Result<Option<[UattTierSummary; 4]>, DnamError> {
    let VmEvalInputs {
        dry_lr,
        star_wet_lr,
        len,
        warmup,
        mono_out,
        dual_in,
    } = *inputs;
    let view = DnamBinView::parse(dnam_bin).map_err(map_stage_err)?;
    let keep_in_r = dual_in || !mono_out;
    let in_l: Vec<f32> = dry_lr[..len].iter().map(|lr| lr[0]).collect();
    let in_r: Vec<f32> = dry_lr[..len]
        .iter()
        .map(|lr| if keep_in_r { lr[1] } else { lr[0] })
        .collect();
    let mut uatt_ctx = if let Some(wet_slice) = star_wet_lr
        && len > warmup + 8
    {
        let dry_mid: Vec<f64> = in_l[warmup..len]
            .iter()
            .zip(&in_r[warmup..len])
            .map(|(&l, &r)| 0.5 * (f64::from(l) + f64::from(r)))
            .collect();
        let tgt_l: Vec<f64> = wet_slice[warmup..len]
            .iter()
            .map(|lr| f64::from(lr[0]))
            .collect();
        let tgt_r: Vec<f64> = wet_slice[warmup..len]
            .iter()
            .map(|lr| f64::from(if mono_out { lr[0] } else { lr[1] }))
            .collect();
        let eval = UattEvaluator::new(&dry_mid, &tgt_l, &tgt_r, 48_000.0, 0.0, !mono_out)
            .map_err(map_stage_err)?;
        let ws = eval.new_workspace();
        Some((eval, ws))
    } else {
        None
    };

    let mut summaries = Vec::with_capacity(4);
    for (t_idx, &tier) in ALL_TIERS.iter().enumerate() {
        let offline_bounce = certification_offline_bounce_for_tier(tier);
        let (out_l, out_r) = render_vm_tier_mode(&view, tier, offline_bounce, &in_l, &in_r)?;
        let post: Vec<[f32; 2]> = out_l[warmup..]
            .iter()
            .zip(&out_r[warmup..])
            .map(|(&l, &r)| [l, if mono_out { l } else { r }])
            .collect();
        tier_lufs[t_idx] = compute_integrated_lufs(&post, 48_000);
        if let Some((ref eval, ref mut ws)) = uatt_ctx {
            let mdl_l: Vec<f64> = out_l[warmup..len].iter().map(|&v| f64::from(v)).collect();
            let mdl_r: Vec<f64> = if mono_out {
                mdl_l.clone()
            } else {
                out_r[warmup..len].iter().map(|&v| f64::from(v)).collect()
            };
            let summary = eval
                .evaluate_with_workspace(tier, &mdl_l, &mdl_r, false, ws)
                .map_err(map_stage_err)?;
            tier_phase_lock_db[t_idx] = summary.domains.phase_lock_db as f32;
            summaries.push(summary);
        } else if let Some(wet_slice) = star_wet_lr {
            tier_phase_lock_db[t_idx] = eval_rendered_phase_lock_db(
                &out_l,
                &out_r,
                Some(&dry_lr[..len]),
                &wet_slice[..len],
                mono_out,
                warmup,
            );
        }
    }
    Ok(<[UattTierSummary; 4]>::try_from(summaries).ok())
}

fn calibrate_v5_lufs_trims_in_place(
    dnam_bin: &mut Vec<u8>,
    dry_lr: &[[f32; 2]],
    len: usize,
    warmup: usize,
    mono_out: bool,
    dual_in: bool,
) -> Result<(), DnamError> {
    let mut model = decode_dnam_bin_to_v5_model(dnam_bin).map_err(map_stage_err)?;
    model.tier_gain_trim = [1.0; 4];
    let raw_bin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).map_err(map_stage_err)?;
    let raw_view = DnamBinView::parse(&raw_bin).map_err(map_stage_err)?;
    let keep_in_r = dual_in || !mono_out;
    let in_l: Vec<f32> = dry_lr[..len].iter().map(|lr| lr[0]).collect();
    let in_r: Vec<f32> = dry_lr[..len]
        .iter()
        .map(|lr| if keep_in_r { lr[1] } else { lr[0] })
        .collect();
    let mut lufs = [-120.0_f64; 4];
    for (t_idx, &tier) in ALL_TIERS.iter().enumerate() {
        let offline_bounce = certification_offline_bounce_for_tier(tier);
        let (out_l, out_r) = render_vm_tier_mode(&raw_view, tier, offline_bounce, &in_l, &in_r)?;
        let post: Vec<[f32; 2]> = out_l[warmup..len]
            .iter()
            .zip(&out_r[warmup..len])
            .map(|(&l, &r)| [l, if mono_out { l } else { r }])
            .collect();
        lufs[t_idx] = compute_integrated_lufs(&post, 48_000);
    }
    if lufs[3] > -100.0 {
        for t in 0..3 {
            if lufs[t] > -100.0 {
                let delta_lu = (lufs[3] - lufs[t]).clamp(-12.0, 12.0);
                model.tier_gain_trim[t] = 10.0_f64.powf(delta_lu / 20.0).clamp(0.0625, 16.0);
            }
        }
    }
    *dnam_bin = encode_v5_with_preserved_controls(&mut model, dnam_bin, mono_out, dual_in)?;
    Ok(())
}

/// Input slices and options for [`finalize_stage_d_and_audit_with_gras`].
#[derive(Clone, Copy)]
pub struct StageDFinalizeInputs<'a> {
    /// Aligned dry reference frames `[L, R]`.
    pub dry_lr: &'a [[f32; 2]],
    /// Optional aligned `ReferencePivot` target wet frames `[L, R]` (required for `Path 2` trims).
    pub star_wet_lr: Option<&'a [[f32; 2]]>,
    /// Fallback per-tier `PhaseLock_dB` values when no audio evaluation window is supplied.
    pub fallback_phase_lock: Option<[f32; 4]>,
    /// Prior Stage A/B/C cumulative solver wall time in milliseconds.
    pub prior_solve_ms: f32,
    /// Stage D audit mode (`PATH2_FULL` vs `PATH1_HEAD_ONLY`).
    pub audit_opts: StageDAuditOptions,
    /// Live packed `7,104 B` `"GRAS"` pullback capsules across enabled stems for `< 1.5 ms` `PAFA`.
    pub gras_capsules: &'a [&'a dnam_train::AfarsGrasCapsuleWire],
}

impl core::fmt::Debug for StageDFinalizeInputs<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StageDFinalizeInputs")
            .field("dry_lr_len", &self.dry_lr.len())
            .field("has_star_wet_lr", &self.star_wet_lr.is_some())
            .field("fallback_phase_lock", &self.fallback_phase_lock)
            .field("prior_solve_ms", &self.prior_solve_ms)
            .field("audit_opts", &self.audit_opts)
            .field("gras_capsules_len", &self.gras_capsules.len())
            .finish()
    }
}

/// Finalizes Stage D (`3-Phase Audit`, mode-matched `Live 2x` / `Master 4x` certification, `REQ-5.5`
/// passband parity, psychoacoustic-JND monotonicity, `LUFS` trim calibration on Path 2,
/// closed-form `[CLAMP-DYNAMIC]` + 256-frame extreme-corner `[STAB-ZERO-DC]` certification,
/// `< 1.5 ms` `PAFA` (`uatt_jnd`) probe recommendations, transport delay history synchronization,
/// and zero-DC verification) (`ref[train.pipeline.host-parity-and-export]`,
/// `ref[train.audit.report.prescription]`).
pub fn finalize_stage_d_and_audit_with_gras(
    manifest: &mut DnamProjManifest,
    dnam_bin: &mut Vec<u8>,
    inputs: StageDFinalizeInputs<'_>,
) -> Result<StageDSolveOutput, DnamError> {
    let dry_lr = inputs.dry_lr;
    let star_wet_lr = inputs.star_wet_lr;
    let fallback_phase_lock = inputs.fallback_phase_lock;
    let prior_solve_ms = inputs.prior_solve_ms;
    let audit_opts = inputs.audit_opts;
    let gras_capsules = inputs.gras_capsules;

    let _view_pre = DnamBinView::parse(dnam_bin).map_err(|_| DnamError::BufferTooSmall {
        expected: 128,
        actual: dnam_bin.len(),
    })?;
    let timer = now_ms_token();

    if audit_opts.full_backbone_audit {
        run_full_3phase_arena_audit(manifest, dnam_bin);
    } else {
        run_head_only_3phase_arena_audit(manifest, dnam_bin);
    }

    let mono_out = manifest.base.io_config.output_mode == "mono";
    let dual_in = manifest.base.io_config.inputs >= 2;
    let raw_n_eval = star_wet_lr.map_or(dry_lr.len(), |w| dry_lr.len().min(w.len()));
    let n_eval = crate::solver::resolve_eval_active_len(manifest, dry_lr, star_wet_lr, raw_n_eval);
    let eval_len = if audit_opts.fast_eval_cap {
        n_eval.min(16_384)
    } else {
        n_eval
    };
    let eval_warmup = canonical_eval_warmup(eval_len).min(eval_len.saturating_sub(1));

    if audit_opts.reemit_pass5_backbone
        && audit_opts.calibrate_tier_trims
        && star_wet_lr.is_some()
        && eval_len > eval_warmup + 8
    {
        calibrate_v5_lufs_trims_in_place(
            dnam_bin,
            dry_lr,
            eval_len,
            eval_warmup,
            mono_out,
            dual_in,
        )?;
    }

    let mut tier_lufs = [-120.0_f64; 4];
    let mut tier_phase_lock_db = fallback_phase_lock.unwrap_or([0.0; 4]);
    let uatt_summaries: Option<[UattTierSummary; 4]> = if eval_len > eval_warmup + 8 {
        eval_tiers_via_vm(
            dnam_bin,
            &VmEvalInputs {
                dry_lr,
                star_wet_lr,
                len: eval_len,
                warmup: eval_warmup,
                mono_out,
                dual_in,
            },
            &mut tier_lufs,
            &mut tier_phase_lock_db,
        )?
    } else {
        None
    };

    let live_master_parity_db = if eval_len > eval_warmup + 8 {
        let ref_tier = DnamBinView::parse(dnam_bin)
            .map_err(map_stage_err)?
            .retained_tier;
        Some(measure_live_master_passband_parity_db(
            dnam_bin,
            ref_tier,
            &dry_lr[..eval_len],
            mono_out,
            dual_in,
        )?)
    } else {
        None
    };

    crate::audit::audit_dynamic_corners_and_zero_dc(
        manifest,
        dnam_bin,
        audit_opts.full_backbone_audit,
    )?;
    let _ = crate::audit::append_pafa_prescriptions(manifest, dnam_bin, gras_capsules)?;
    sync_manifest_transport_delay_history(&mut manifest.base, dnam_bin);
    verify_dnam_bin_zero_dc(dnam_bin)?;

    let adjacent_monotone_ok = uatt_summaries.as_ref().map(check_uatt_adjacent_monotone);

    let fidelity_advisory: Option<FidelityAdvisoryReport> =
        if let Some(ref summaries) = uatt_summaries {
            manifest.base.slimmable_tiers.lite.fidelity_profile =
                Some(to_engine_tier_fidelity_profile(&summaries[0]));
            manifest.base.slimmable_tiers.full.fidelity_profile =
                Some(to_engine_tier_fidelity_profile(&summaries[1]));
            manifest.base.slimmable_tiers.pro.fidelity_profile =
                Some(to_engine_tier_fidelity_profile(&summaries[2]));
            manifest.base.slimmable_tiers.ultra.fidelity_profile =
                Some(to_engine_tier_fidelity_profile(&summaries[3]));
            let ref_tier = DnamBinView::parse(dnam_bin)
                .map_err(map_stage_err)?
                .retained_tier;
            Some(build_fidelity_advisory_report(summaries, ref_tier))
        } else {
            None
        };

    let stage_d_ms = elapsed_ms_since(timer);
    let active_stem_count = manifest.stems_registry.iter().filter(|s| s.enabled).count() as u32;
    manifest.solver_telemetry = Some(SolverTelemetrySummary {
        active_stem_count,
        total_solve_ms: (prior_solve_ms + stage_d_ms).max(0.0),
        tier_phase_lock_db,
        fidelity_advisory,
    });

    Ok(StageDSolveOutput {
        elapsed_ms: stage_d_ms,
        tier_phase_lock_db,
        tier_lufs,
        adjacent_monotone_ok,
        live_master_parity_db,
    })
}

/// Finalizes Stage D (`3-Phase Audit`, `LUFS` trim calibration on Path 2, transport delay history
/// synchronization, and `[STAB-ZERO-DC]` verification) (`ref[train.pipeline.host-parity-and-export]`).
pub fn finalize_stage_d_and_audit(
    manifest: &mut DnamProjManifest,
    dnam_bin: &mut Vec<u8>,
    dry_lr: &[[f32; 2]],
    star_wet_lr: Option<&[[f32; 2]]>,
    fallback_phase_lock: Option<[f32; 4]>,
    prior_solve_ms: f32,
    audit_opts: StageDAuditOptions,
) -> Result<StageDSolveOutput, DnamError> {
    finalize_stage_d_and_audit_with_gras(
        manifest,
        dnam_bin,
        StageDFinalizeInputs {
            dry_lr,
            star_wet_lr,
            fallback_phase_lock,
            prior_solve_ms,
            audit_opts,
            gras_capsules: &[],
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proj::vault::initialize_backbone_dnam_bin_if_needed;
    use std::f64::consts::TAU;

    #[test]
    fn test_lufs_mode_matched_parity_and_stage_d_path1_vs_path2() {
        assert_eq!(compute_integrated_lufs(&[], 48_000), -120.0);
        assert!(!certification_offline_bounce_for_tier(Tier::Lite));
        assert!(!certification_offline_bounce_for_tier(Tier::Full));
        assert!(certification_offline_bounce_for_tier(Tier::Pro));
        assert!(certification_offline_bounce_for_tier(Tier::Ultra));

        let n = 24_000usize; // 0.5 s > 400 ms BS.1770 gating window
        let tone: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let s = 0.25 * (TAU * 997.0 * (i as f64) / 48_000.0).sin() as f32;
                [s, s]
            })
            .collect();
        let lufs = compute_integrated_lufs(&tone, 48_000);
        assert!(lufs > -22.0 && lufs < -10.0, "unexpected LUFS {lufs}");

        let mut dnam_bin = initialize_backbone_dnam_bin_if_needed(None).expect("neutral dnam-bin");
        let mut manifest = DnamProjManifest::default_reference();

        let d_out = finalize_stage_d_and_audit(
            &mut manifest,
            &mut dnam_bin,
            &tone[..4_096],
            Some(&tone[..4_096]),
            None,
            1.5,
            StageDAuditOptions::PATH2_FULL,
        )
        .expect("stage d path 2 should succeed");
        assert!(d_out.tier_lufs.iter().all(|v| v.is_finite()));
        assert!(d_out.adjacent_monotone_ok.is_some());
        let parity_db = d_out.live_master_parity_db.expect("Live/Master parity");
        assert!(
            parity_db < REQ_5_5_LIVE_MASTER_PARITY_MAX_DB,
            "neutral v5 passband parity must be < 0.06 dB, got {parity_db:.5} dB"
        );
        assert!(manifest.solver_telemetry.is_some());

        let head_only = finalize_stage_d_and_audit(
            &mut manifest,
            &mut dnam_bin,
            &tone[..2_048],
            None,
            Some([-20.0; 4]),
            0.5,
            StageDAuditOptions::PATH1_HEAD_ONLY,
        )
        .expect("stage d path 1 should succeed");
        assert_eq!(head_only.tier_phase_lock_db, [-20.0; 4]);
    }

    #[test]
    fn test_stage_d_helpers_mono_vm_eval_and_invalid_bin() {
        assert!(compute_integrated_lufs(&[[f32::NAN, f32::INFINITY]; 16], 4_000).is_finite());
        assert_eq!(
            eval_rendered_phase_lock_db(&[0.1; 4], &[0.1; 4], None, &[[0.1; 2]; 4], true, 8),
            0.0
        );
        assert_eq!(
            eval_rendered_phase_lock_db(&[0.0; 16], &[0.0; 16], None, &[[0.0; 2]; 16], false, 4),
            -120.0
        );
        assert_eq!(
            eval_rendered_phase_lock_db(&[0.2; 16], &[0.2; 16], None, &[[0.0; 2]; 16], true, 4),
            0.0
        );

        let mut manifest = DnamProjManifest::default_reference();
        assert!(
            finalize_stage_d_and_audit(
                &mut manifest,
                &mut vec![0u8; 8],
                &[],
                None,
                None,
                0.0,
                StageDAuditOptions::PATH1_HEAD_ONLY,
            )
            .is_err()
        );

        let mut dnam_bin = initialize_backbone_dnam_bin_if_needed(None).expect("neutral dnam-bin");
        manifest.base.io_config.output_mode = String::from("mono");
        let n = 4_096usize;
        let dry: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let t = (i as f64) / 48_000.0;
                let s = (0.12 * (TAU * 120.0 * t).sin()
                    + 0.12 * (TAU * 997.0 * t).sin()
                    + 0.12 * (TAU * 5_500.0 * t).sin()) as f32;
                [s, s]
            })
            .collect();
        let wet: Vec<[f32; 2]> = dry.iter().map(|&[l, r]| [0.999 * l, 0.999 * r]).collect();
        let out = finalize_stage_d_and_audit(
            &mut manifest,
            &mut dnam_bin,
            &dry,
            Some(&wet),
            None,
            1.0,
            StageDAuditOptions::PATH1_HEAD_ONLY,
        )
        .unwrap();
        assert!(out.tier_phase_lock_db.iter().all(|v| v.is_finite()));
        assert!(manifest.solver_telemetry.as_ref().unwrap().total_solve_ms >= 1.0);
    }

    #[test]
    fn test_non_blocking_uatt_advisory_in_stage_d_and_export() {
        // verify[qual.advisory.non-blocking]
        let mut dnam_bin = initialize_backbone_dnam_bin_if_needed(None).expect("neutral dnam-bin");
        let mut manifest = DnamProjManifest::default_reference();
        let n = 4_096usize;
        let dry: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let t = (i as f64) / 48_000.0;
                let s = (0.18 * (TAU * 220.0 * t).sin() + 0.12 * (TAU * 1_100.0 * t).sin()) as f32;
                [s, s]
            })
            .collect();
        let mismatched_wet: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let t = (i as f64) / 48_000.0;
                let s = (0.45 * (TAU * 660.0 * t).sin() + 0.30 * (TAU * 4_500.0 * t).sin()) as f32;
                [s, -s]
            })
            .collect();
        finalize_stage_d_and_audit(
            &mut manifest,
            &mut dnam_bin,
            &dry,
            Some(&mismatched_wet),
            None,
            1.0,
            StageDAuditOptions::PATH1_HEAD_ONLY,
        )
        .expect("diverging perceptual advisory must NEVER fail Stage D");

        let advisory = manifest
            .solver_telemetry
            .as_ref()
            .and_then(|t| t.fidelity_advisory.as_ref())
            .expect("Stage D must populate fidelity_advisory");
        assert!(!advisory.meets_reference_profile);
        assert!(!advisory.callouts.is_empty());
        assert!(
            manifest
                .base
                .slimmable_tiers
                .ultra
                .fidelity_profile
                .as_ref()
                .is_some_and(|p| !p.meets_reference_profile)
        );

        let proj = crate::proj::bundle::build_dnam_proj_container_with_dnam_bin(
            &mut manifest,
            &[],
            &dnam_bin,
        )
        .expect("project container build succeeds with non-reference advisory");
        let exported = crate::proj::bundle::export_runtime_dnam(&proj, None)
            .expect("export_runtime_dnam succeeds when meets_reference_profile == false");
        assert!(!exported.is_empty());
    }
}
