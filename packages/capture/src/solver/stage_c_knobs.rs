#![forbid(unsafe_code)]
//! Stage C (`Parallel Multi-Knob & Switch Conditioning`: `CP1` + `"CEXT"` + `W_ctrl` + `U_int`,
//! `solver::stage_c_knobs`).
//!
//! Canonical References:
//! - `docs/specs/training/webgpu_and_varpro_solver.md` (`ref[train.pipeline.control-projection-fit]`)
//! - `docs/specs/dsp/parametric_control_bus.md` (`ref[dsp.ctrl.accum.cp1-scaling]`, `ref[dsp.ctrl.accum.anova-fm]`)

mod collect;
mod control_specs;
mod divergence;
pub(crate) mod lfo_inertia;
mod panama_rows;
mod point_gn;
mod sweep_windows;
mod wire_patch;

pub(crate) use wire_patch::clear_dnam_bin_control_bus_state;

use std::collections::BTreeMap;

use dnam_engine::schema::{ControlKind, DnamError};
use dnam_train::control::gra::{
    GraFitConfig, RowSensitivityWeights, fit_and_pack_gra_audited_with_weights,
};
use dnam_train::control::{
    FourBandTptBank, PanamaSampleRow, StageStabilityConstraint, StageTargetBounds,
    audit_phase1_controls,
};
use dnam_train::perceptual::{is_phase_coherent, is_phase_coherent_f32};
use dnam_train::{TrainRunner, decode_dnam_bin_to_model};
use dnam_vm::bin::{DnamBinView, strip_dnam_bin_to_tier};
use dnam_vm::control::{ControlBus, Cp1ContributorSlot, STAGE_TARGET_SLOTS};
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};
use zerocopy::FromBytes;
use zerocopy::byteorder::little_endian::F32;

use self::collect::{collect_stage_c_points, ensure_star_center_anchor_gra};
use self::control_specs::build_control_specs_from_observations;
use self::divergence::{MacroDivergenceCtx, resolve_stage_c_repeatability_baseline};
use self::panama_rows::build_panama_sample_rows_from_fitted_bus;
use self::point_gn::{GraPointSeed, PointSolveInputs, PointSolveVms, solve_point_gra_sample};
use self::wire_patch::{
    extract_view_delay_and_g_loop, patch_dnam_bin_control_bus,
    patch_lfo_skew_and_inertia_into_dnam_bin,
};
use crate::metrics::TargetRepeatabilityProfile;
use crate::proj::capsules::StmcTrajectoryWindow;
use crate::proj::schema::DnamProjManifest;
use crate::stimulus::sealing::CORESET_A5_FRAMES_48K;

pub(super) const A5_STATIONARY_FIT_LEN: usize = 4_096;
pub(super) const A5_ACTIVE_BURST_END: usize =
    (3 * CORESET_A5_FRAMES_48K) / 4 + ((CORESET_A5_FRAMES_48K / 4) * 55) / 100;
pub(super) const A5_STATIONARY_OFFSET: usize = A5_ACTIVE_BURST_END - A5_STATIONARY_FIT_LEN;
const _: () = assert!(A5_STATIONARY_OFFSET >= CORESET_A5_FRAMES_48K / 2);
const _: () = assert!(A5_STATIONARY_OFFSET + A5_STATIONARY_FIT_LEN == A5_ACTIVE_BURST_END);

/// Output from Stage C multi-knob / switch projection (`ref[train.pipeline.control-projection-fit]`).
#[derive(Debug, Clone)]
pub struct StageCKnobsOutput {
    /// Wall-clock Stage C duration in milliseconds.
    pub elapsed_ms: f32,
    /// Ordered `CP1` contributor records written inline or in the `"CP1\0"` overflow stream.
    pub cp1_slots: Vec<Cp1ContributorSlot>,
    /// Fitted Pass-4 static `ControlBus` sample rows across stationary and `MODE_A_SWEEP` stems,
    /// sorted ascending by `(stem_id, window_idx)` for Stage D `PANAMA` corner recommendation.
    pub panama_sample_rows: Vec<PanamaSampleRow>,
}

#[cfg(not(target_arch = "wasm32"))]
std::thread_local! {
    static STAGE_C_PARALLEL_DEPTH: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[cfg(not(target_arch = "wasm32"))]
struct StageCParallelGuard;

#[cfg(not(target_arch = "wasm32"))]
impl Drop for StageCParallelGuard {
    fn drop(&mut self) {
        STAGE_C_PARALLEL_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[must_use]
fn enter_stage_c_parallel_tier() -> StageCParallelGuard {
    STAGE_C_PARALLEL_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
    StageCParallelGuard
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
#[must_use]
pub(super) fn inner_stage_c_threads_allowed() -> bool {
    STAGE_C_PARALLEL_DEPTH.with(|d| d.get() == 0)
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

/// Returns the default `StarCenter` (`s = 0`) physical/index control vector `[0..P]` from `manifest`.
#[must_use]
pub fn star_center_control_values(manifest: &DnamProjManifest) -> Vec<f32> {
    manifest
        .base
        .controls_schema
        .iter()
        .map(|ctrl| match ctrl.kind {
            ControlKind::Range => ctrl.default.as_f64().unwrap_or(0.0) as f32,
            ControlKind::Switch => {
                let def_str = ctrl.default.as_str().unwrap_or("");
                let idx = ctrl
                    .declared_options
                    .as_ref()
                    .and_then(|opts| opts.iter().position(|o| o == def_str))
                    .unwrap_or(0);
                idx as f32
            }
        })
        .collect()
}

/// Decodes little-endian `fp32` (`<f4`) interleaved PCM bytes (`INPC` or `STMC`) into `[L, R]` frames.
#[must_use]
pub fn decode_coreset_lr(bytes_fp32: &[u8], channels: usize) -> Vec<[f32; 2]> {
    let ch = channels.max(1);
    let bytes_per_frame = ch * 4;
    let n_frames = bytes_fp32.len() / bytes_per_frame;
    let raw = &bytes_fp32[..n_frames * bytes_per_frame];
    let Ok(words) = <[F32]>::ref_from_bytes(raw) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let base = f * ch;
        let l = words[base].get();
        let r = if ch >= 2 { words[base + 1].get() } else { l };
        out.push([
            if l.is_finite() { l } else { 0.0 },
            if r.is_finite() { r } else { 0.0 },
        ]);
    }
    out
}

pub(super) fn parse_stem_control_values(
    manifest: &DnamProjManifest,
    controls_meta: &BTreeMap<String, serde_json::Value>,
    base_ctrls: &[f32],
) -> Vec<f32> {
    let mut out = base_ctrls.to_vec();
    for (p, ctrl) in manifest.base.controls_schema.iter().enumerate() {
        let Some(val) = controls_meta.get(&ctrl.id) else {
            continue;
        };
        match ctrl.kind {
            ControlKind::Range => {
                if let Some(v) = val.as_f64()
                    && v.is_finite()
                {
                    out[p] = v as f32;
                }
            }
            ControlKind::Switch => {
                if let Some(opt_name) = val.as_str()
                    && let Some(idx) = ctrl
                        .declared_options
                        .as_ref()
                        .and_then(|opts| opts.iter().position(|o| o == opt_name))
                {
                    out[p] = idx as f32;
                } else if let Some(v) = val.as_f64()
                    && v.is_finite()
                {
                    out[p] = v.round().max(0.0) as f32;
                }
            }
        }
    }
    out
}

fn collect_manifest_lfo_skew_and_brake(manifest: &DnamProjManifest) -> ([f32; 4], [f32; 4], bool) {
    let mut freqs = [0.0_f32; 4];
    let mut skews = [0.0_f32; 4];
    let mut brake = false;
    let ordered = manifest
        .stems_registry
        .iter()
        .filter(|s| s.enabled && s.is_star_center)
        .chain(
            manifest
                .stems_registry
                .iter()
                .filter(|s| s.enabled && !s.is_star_center),
        );
    for s in ordered {
        if let Some(ref ep) = s.extracted_physics {
            for (idx, &f) in ep.lfo_freqs_hz.iter().enumerate().take(4) {
                if freqs[idx] <= 0.0 && f.is_finite() && f > 0.15 {
                    freqs[idx] = f;
                }
            }
        }
        for (idx, key) in [
            "phys_lfo_skew_0",
            "phys_lfo_skew_1",
            "phys_lfo_skew_2",
            "phys_lfo_skew_3",
        ]
        .iter()
        .enumerate()
        {
            if skews[idx] == 0.0
                && let Some(val) = s.user_metadata.get(*key).and_then(|v| v.as_f64())
                && val.is_finite()
                && val.abs() > 1.0e-4
            {
                skews[idx] = val as f32;
            }
        }
        if s.user_metadata
            .get("phys_lfo_brake")
            .and_then(|v| v.as_f64())
            .is_some_and(|v| v >= 0.5)
        {
            brake = true;
        }
    }
    (freqs, skews, brake)
}

fn apply_manifest_lfo_skew_and_brake_fallback(
    manifest: &DnamProjManifest,
    dnam_bin: &mut Vec<u8>,
) -> Result<(), DnamError> {
    let (stem_lfos, stem_skews, brake) = collect_manifest_lfo_skew_and_brake(manifest);
    let mut inertia_fit = lfo_inertia::StageCLfoInertiaFit::default();
    if brake {
        let a_dn = lfo_inertia::alpha_3k_from_tau_seconds(0.8);
        let q_dn = lfo_inertia::quantize_alpha_3k_to_q8(a_dn);
        inertia_fit.alpha_dn_q8 = [q_dn; 4];
        inertia_fit.alpha_dn_3k = [dnam_vm::math::LOG_INERTIA_ALPHA_3K_LUT[usize::from(q_dn)]; 4];
        inertia_fit.brake_to_zero_detected[0] = true;
    }
    patch_lfo_skew_and_inertia_into_dnam_bin(dnam_bin, &stem_lfos, &stem_skews, Some(&inertia_fit))
}

/// Options controlling [`solve_stage_c_knobs_with_options`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StageCKnobsOptions {
    pub active_frames_hint: usize,
    pub clear_dynamic_w_ctrl: bool,
    pub fast_mode: bool,
    pub rep_profiles: Option<[TargetRepeatabilityProfile; 2]>,
}

fn resolve_stage_c_phase_coherent(
    manifest: &DnamProjManifest,
    rep_profiles: Option<[TargetRepeatabilityProfile; 2]>,
) -> bool {
    if let Some([rp_l, rp_r]) = rep_profiles {
        if !is_phase_coherent(rp_l.phase_coherence) {
            return false;
        }
        if manifest.base.io_config.output_mode != "mono" && !is_phase_coherent(rp_r.phase_coherence)
        {
            return false;
        }
        return true;
    }
    if let Some(fp) = manifest
        .base
        .slimmable_tiers
        .ultra
        .fidelity_profile
        .as_ref()
    {
        return is_phase_coherent_f32(fp.repeatability.phase_coherence);
    }
    !manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_star_center)
        .and_then(|s| s.extracted_physics.as_ref())
        .is_some_and(|ep| ep.law0a_ltv_flag)
}

/// Runs Stage C (`Parallel Multi-Knob & Switch Conditioning`), solving all `31` active dispatch
/// slots, `CP1`, `"CEXT"`, `U_int`, `W_ctrl`, and Pass-4 `PANAMA` sample rows while guaranteeing
/// bit-exact `0-ULP` invariance at `StarCenter` (`REQ-4.2`).
pub fn solve_stage_c_knobs(
    manifest: &DnamProjManifest,
    dnam_bin: &mut Vec<u8>,
    stmc_by_id: &BTreeMap<u32, Vec<u8>>,
    dry_lr: &[[f32; 2]],
    active_frames_hint: usize,
    clear_dynamic_w_ctrl: bool,
) -> Result<StageCKnobsOutput, DnamError> {
    solve_stage_c_knobs_with_options(
        manifest,
        dnam_bin,
        stmc_by_id,
        dry_lr,
        StageCKnobsOptions {
            active_frames_hint,
            clear_dynamic_w_ctrl,
            fast_mode: false,
            rep_profiles: None,
        },
    )
}

pub(crate) fn solve_stage_c_knobs_with_options(
    manifest: &DnamProjManifest,
    dnam_bin: &mut Vec<u8>,
    stmc_by_id: &BTreeMap<u32, Vec<u8>>,
    dry_lr: &[[f32; 2]],
    opts: StageCKnobsOptions,
) -> Result<StageCKnobsOutput, DnamError> {
    let active_frames_hint = opts.active_frames_hint;
    let clear_dynamic_w_ctrl = opts.clear_dynamic_w_ctrl;
    let fast_mode = opts.fast_mode;
    let phase_coherent = resolve_stage_c_phase_coherent(manifest, opts.rep_profiles);
    let view = DnamBinView::parse(dnam_bin).map_err(|_| DnamError::BufferTooSmall {
        expected: 128,
        actual: dnam_bin.len(),
    })?;
    let max_tier = view.retained_tier;
    let tsyn_existing = view.tsyn_entries.to_vec();
    let (min_base_delay, max_g_loop) = extract_view_delay_and_g_loop(&view, max_tier);
    let timer = now_ms_token();

    if manifest.base.controls_schema.is_empty() {
        let slots = patch_dnam_bin_control_bus(dnam_bin, None, None, clear_dynamic_w_ctrl)?;
        apply_manifest_lfo_skew_and_brake_fallback(manifest, dnam_bin)?;
        return Ok(StageCKnobsOutput {
            elapsed_ms: elapsed_ms_since(timer),
            cp1_slots: slots,
            panama_sample_rows: Vec::new(),
        });
    }

    let base_ctrls = star_center_control_values(manifest);
    let collected = collect_stage_c_points(
        manifest,
        stmc_by_id,
        dry_lr,
        &base_ctrls,
        active_frames_hint,
    );
    let win_refs: Vec<&[StmcTrajectoryWindow]> =
        collected.parsed_windows.iter().map(Vec::as_slice).collect();
    let specs = build_control_specs_from_observations(
        manifest,
        &base_ctrls,
        &collected.observed_points,
        &win_refs,
    );
    let stab = StageStabilityConstraint {
        base_tau: min_base_delay,
        base_g_lin: max_g_loop,
        crossbar_coupled: true,
        ..StageStabilityConstraint::default()
    };
    let mut phase1 = audit_phase1_controls(&specs, &stab).map_err(map_stage_err)?;
    if let Ok(schema_descs) = manifest.base.compile_clamp_descriptors() {
        for (dst, src) in phase1.wire_descriptors.iter_mut().zip(&schema_descs) {
            if dst.cond_rules.iter().all(|r| r.rule_op == 0) {
                dst.cond_rules = src.to_wire().cond_rules;
            }
        }
    }

    if collected.pending.is_empty() || dry_lr.is_empty() {
        let slots =
            patch_dnam_bin_control_bus(dnam_bin, Some(&phase1), None, clear_dynamic_w_ctrl)?;
        apply_manifest_lfo_skew_and_brake_fallback(manifest, dnam_bin)?;
        let panama_sample_rows = build_panama_sample_rows_from_fitted_bus(
            manifest,
            dnam_bin,
            stmc_by_id,
            active_frames_hint,
        )?;
        return Ok(StageCKnobsOutput {
            elapsed_ms: elapsed_ms_since(timer),
            cp1_slots: slots,
            panama_sample_rows,
        });
    }

    let mono_out = manifest.base.io_config.output_mode == "mono";
    let dual_in = manifest.base.io_config.inputs >= 2;
    let sr_hz = f64::from(manifest.base.sample_rate_train_hz.max(8_000));
    let sr_f32 = sr_hz as f32;
    let derived_baseline =
        resolve_stage_c_repeatability_baseline(opts.rep_profiles, mono_out, sr_hz);
    let bounds = StageTargetBounds::canonical_v4(true, min_base_delay);
    let bank = FourBandTptBank::new(sr_hz);
    // Single-stem <= 2,048-frame Stage C adjoint steps run on CPU to avoid global WgpuRunner arena
    // lock & Metal readback serialization across concurrent captures and test threads.
    let runner = TrainRunner::cpu();

    let mut samples = Vec::with_capacity(collected.pending.len() + 1);
    let mut stage_slot_weights = Vec::with_capacity(collected.pending.len() + 1);
    {
        let ultra_slice = strip_dnam_bin_to_tier(dnam_bin, max_tier).map_err(map_stage_err)?;
        let lite_slice = strip_dnam_bin_to_tier(dnam_bin, Tier::Lite).map_err(map_stage_err)?;
        let base_ultra = decode_dnam_bin_to_model(ultra_slice).map_err(map_stage_err)?;
        let base_lite = decode_dnam_bin_to_model(lite_slice).map_err(map_stage_err)?;
        let ultra_view = DnamBinView::parse(ultra_slice).map_err(map_stage_err)?;
        let lite_view = DnamBinView::parse(lite_slice).map_err(map_stage_err)?;
        let mut seed_bus = (ultra_view.header.num_controls.get() > 0)
            .then(|| {
                ControlBus::<DefaultMathBackend>::from_dnam_bin_owned(&ultra_view, max_tier, sr_f32)
            })
            .transpose()
            .map_err(map_stage_err)?;
        let mut vm_ultra =
            SonaVm::<DefaultMathBackend>::from_view_owned(&ultra_view, max_tier, sr_f32, false)
                .map_err(map_stage_err)?;
        let mut vm_lite =
            SonaVm::<DefaultMathBackend>::from_view_owned(&lite_view, Tier::Lite, sr_f32, false)
                .map_err(map_stage_err)?;

        let mut div_ctx = MacroDivergenceCtx::new(
            manifest,
            stmc_by_id,
            dry_lr,
            &base_ctrls,
            &base_ultra,
            max_tier,
            mono_out,
            dual_in,
            sr_hz,
            active_frames_hint,
            fast_mode,
            derived_baseline.as_ref(),
        );
        let mut prepared = Vec::with_capacity(collected.pending.len());
        for pt in collected.pending {
            let div_profile = div_ctx.compute_point_divergence_profile(
                &mut vm_ultra,
                pt.dry_off,
                pt.len,
                &pt.wet_lr,
                &pt.phys_controls,
            );
            let mut pt_seed = GraPointSeed::default();
            if let Some(bus) = seed_bus.as_mut() {
                for (c, &val) in pt.phys_controls.iter().enumerate() {
                    let _ = bus.set_control_physical(c, val);
                }
                bus.eval_static_and_snap_if_dirty();
                if bus.gra_cache.valid && (bus.gra_base.active || bus.gra_ultra.active) {
                    for (i, dst) in pt_seed.z_stage.iter_mut().enumerate() {
                        *dst = f64::from(bus.gra_cache.static_flat[33 + i]);
                    }
                    for (i, dst) in pt_seed.g_edge.iter_mut().enumerate() {
                        *dst = f64::from(bus.gra_cache.static_flat[45 + i]);
                    }
                    for (i, dst) in pt_seed.op_t_q.iter_mut().enumerate() {
                        *dst = f64::from(bus.gra_cache.static_flat[51 + i]);
                    }
                } else {
                    for (i, dst) in pt_seed.z_stage.iter_mut().enumerate() {
                        *dst = f64::from(bus.z_stage()[i]);
                    }
                }
            }
            prepared.push((pt, div_profile, pt_seed));
        }

        let solve_one = |pt: &collect::PendingPoint,
                         div_profile: dnam_train::StemDivergenceProfile,
                         pt_seed: &GraPointSeed,
                         vms: &mut PointSolveVms<'_, '_>| {
            let dry_slice = &dry_lr[pt.dry_off..pt.dry_off + pt.len];
            solve_point_gra_sample(
                PointSolveInputs {
                    runner: &runner,
                    base_ultra: &base_ultra,
                    base_lite: &base_lite,
                    bounds: &bounds,
                    max_tier,
                    mono_out,
                    dual_in,
                    phase_coherent,
                    sample_rate_hz: sr_hz,
                    repeatability: derived_baseline.as_ref(),
                    div_profile,
                    dispatch_base16_only: false,
                    fast_mode,
                    dry_win: dry_slice,
                    wet_win: &pt.wet_lr,
                    phys_controls: pt.phys_controls.clone(),
                    specs: &specs,
                    bank: &bank,
                },
                pt_seed,
                vms,
            )
        };

        #[cfg(not(target_arch = "wasm32"))]
        let mut parallel_done = false;
        #[cfg(not(target_arch = "wasm32"))]
        if prepared.len() > 1 {
            let workers = std::thread::available_parallelism()
                .map_or(4, |n| n.get())
                .min(prepared.len());
            if workers > 1 {
                parallel_done = true;
                let chunk_size = prepared.len().div_ceil(workers);
                let mut chunks = prepared.chunks(chunk_size);
                let first_chunk = chunks.next().unwrap_or(&[]);
                let results = std::thread::scope(|s| -> Result<Vec<_>, DnamError> {
                    let mut handles = Vec::with_capacity(workers - 1);
                    for sub in chunks {
                        let ultra_v = &ultra_view;
                        let lite_v = &lite_view;
                        handles.push(s.spawn(move || {
                            let _guard = enter_stage_c_parallel_tier();
                            let mut w_ultra = SonaVm::<DefaultMathBackend>::from_view_owned(
                                ultra_v, max_tier, sr_f32, false,
                            )
                            .map_err(map_stage_err)?;
                            let mut w_lite = SonaVm::<DefaultMathBackend>::from_view_owned(
                                lite_v,
                                Tier::Lite,
                                sr_f32,
                                false,
                            )
                            .map_err(map_stage_err)?;
                            let mut w_vms = PointSolveVms {
                                vm_ultra: &mut w_ultra,
                                vm_lite: &mut w_lite,
                            };
                            let mut out = Vec::with_capacity(sub.len());
                            for (pt, div_profile, pt_seed) in sub {
                                out.push(solve_one(pt, *div_profile, pt_seed, &mut w_vms)?);
                            }
                            Ok::<_, DnamError>(out)
                        }));
                    }
                    let mut all = Vec::with_capacity(prepared.len());
                    {
                        let _guard = enter_stage_c_parallel_tier();
                        let mut vms0 = PointSolveVms {
                            vm_ultra: &mut vm_ultra,
                            vm_lite: &mut vm_lite,
                        };
                        for (pt, div_profile, pt_seed) in first_chunk {
                            all.push(solve_one(pt, *div_profile, pt_seed, &mut vms0)?);
                        }
                    }
                    for h in handles {
                        let chunk_out = h.join().map_err(|_| {
                            DnamError::SchemaValidationError("Stage C worker panicked".into())
                        })??;
                        all.extend(chunk_out);
                    }
                    Ok(all)
                })?;
                for solved in results {
                    samples.push(solved.sample);
                    stage_slot_weights.push(solved.stage_slot_weights);
                }
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        let need_seq = !parallel_done;
        #[cfg(target_arch = "wasm32")]
        let need_seq = true;
        if need_seq {
            let mut vms = PointSolveVms {
                vm_ultra: &mut vm_ultra,
                vm_lite: &mut vm_lite,
            };
            for (pt, div_profile, pt_seed) in prepared {
                let solved = solve_one(&pt, div_profile, &pt_seed, &mut vms)?;
                samples.push(solved.sample);
                stage_slot_weights.push(solved.stage_slot_weights);
            }
        }
    }
    let pre_anchor_len = samples.len();
    ensure_star_center_anchor_gra(manifest, &base_ctrls, &specs, &mut samples);
    if samples.len() > pre_anchor_len {
        stage_slot_weights.insert(0, [0.0; STAGE_TARGET_SLOTS]);
    }

    let bundle_opt = if samples.is_empty() {
        None
    } else {
        let cfg = GraFitConfig {
            fit_ultra: max_tier == Tier::Ultra,
            min_tau_samp: min_base_delay,
            ..Default::default()
        };
        let row_weights = RowSensitivityWeights::from_stage_slot_sensitivities(stage_slot_weights);
        Some(
            fit_and_pack_gra_audited_with_weights(
                &specs,
                &phase1,
                &samples,
                &tsyn_existing,
                cfg,
                Some(&row_weights),
            )
            .map_err(map_stage_err)?,
        )
    };

    let slots = patch_dnam_bin_control_bus(
        dnam_bin,
        Some(&phase1),
        bundle_opt.as_ref().map(|b| &b.cp1),
        clear_dynamic_w_ctrl,
    )?;

    let (stem_lfos, stem_skews, brake) = collect_manifest_lfo_skew_and_brake(manifest);
    let inertia_fit = if !collected.mode_a_sweeps.is_empty() && !dry_lr.is_empty() {
        lfo_inertia::fit_stage_c_lfo_inertia_from_sweeps(
            &collected.mode_a_sweeps,
            dry_lr,
            &stem_lfos,
        )
    } else {
        None
    };
    let mut eff_inertia = inertia_fit.unwrap_or_default();
    if inertia_fit.is_none() && brake {
        let a_dn = lfo_inertia::alpha_3k_from_tau_seconds(0.8);
        let q_dn = lfo_inertia::quantize_alpha_3k_to_q8(a_dn);
        eff_inertia.alpha_dn_q8 = [q_dn; 4];
        eff_inertia.alpha_dn_3k = [dnam_vm::math::LOG_INERTIA_ALPHA_3K_LUT[usize::from(q_dn)]; 4];
        eff_inertia.brake_to_zero_detected[0] = true;
    }
    patch_lfo_skew_and_inertia_into_dnam_bin(
        dnam_bin,
        &stem_lfos,
        &stem_skews,
        Some(&eff_inertia),
    )?;

    let panama_sample_rows = build_panama_sample_rows_from_fitted_bus(
        manifest,
        dnam_bin,
        stmc_by_id,
        active_frames_hint,
    )?;

    Ok(StageCKnobsOutput {
        elapsed_ms: elapsed_ms_since(timer),
        cp1_slots: slots,
        panama_sample_rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proj::capsules::build_proj_stmc_capsule;
    use crate::proj::schema::StemProvenance;
    use crate::proj::vault::initialize_backbone_dnam_bin_if_needed;
    use crate::proj::{STMC_FLAG_ENABLED, STMC_FLAG_STAR_CENTER};
    use crate::solver::stage_b_backbone::{
        StageBSolveConfig, solve_stage_b_backbone_with_progress,
    };
    use crate::solver::{ComputeBackendPreference, SolverQualityMode, TrainerProgressHandle};
    use dnam_engine::container::build_dnam_container_from_dnam_bin;
    use dnam_engine::{DnamEngine, Tier};
    use dnam_vm::math::DefaultMathBackend;
    use std::f64::consts::TAU;

    #[test]
    fn test_stage_c_knobs_zero_ulp_star_invariance_and_cp1_projection() {
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.controls_schema = vec![
            serde_json::from_value(serde_json::json!({
                "id": "gain",
                "name": "Gain",
                "type": "range",
                "lobatto_degree": 3,
                "declared_range": [-1.0, 1.0],
                "safe_clamped_range": [-1.0, 1.0],
                "default": 0.0
            }))
            .unwrap(),
            serde_json::from_value(serde_json::json!({
                "id": "mode",
                "name": "Mode",
                "type": "switch",
                "declared_options": ["clean", "boost"],
                "active_options": ["clean", "boost"],
                "default": "clean"
            }))
            .unwrap(),
        ];
        assert_eq!(star_center_control_values(&manifest), vec![0.0, 0.0]);

        let raw_fp32: Vec<u8> = [0.25_f32, -0.5_f32, f32::NAN, 0.75_f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let dec_s = decode_coreset_lr(&raw_fp32, 2);
        assert_eq!(dec_s, vec![[0.25, -0.5], [0.0, 0.75]]);

        let n = 1_024usize;
        let dry: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let s = 0.28 * (TAU * 220.0 * (i as f64) / 48_000.0).sin() as f32;
                [s, s]
            })
            .collect();
        let wet_star: Vec<[f32; 2]> = dry.iter().map(|&[l, r]| [0.8 * l, 0.8 * r]).collect();
        let wet_gain_hi: Vec<[f32; 2]> = dry
            .iter()
            .map(|&[l, r]| [(1.4 * l).tanh(), (1.4 * r).tanh()])
            .collect();
        let wet_boost: Vec<[f32; 2]> = dry
            .iter()
            .map(|&[l, r]| [(2.0 * l).tanh(), (2.0 * r).tanh()])
            .collect();

        let mut dnam_bin = initialize_backbone_dnam_bin_if_needed(None).expect("init dnam-bin");
        let _sb = solve_stage_b_backbone_with_progress(
            &manifest,
            &mut dnam_bin,
            &dry,
            &wet_star,
            n,
            StageBSolveConfig {
                gram_frame_stride: 2,
                preserve_existing_backbone: false,
                quality_mode: SolverQualityMode::ThresholdStop {
                    target_slack_milli_db: 0,
                    max_polish_iters: 1,
                },
                backend_preference: ComputeBackendPreference::Cpu,
                ..StageBSolveConfig::default()
            },
            &TrainerProgressHandle::default(),
        )
        .expect("stage b should succeed");

        let mut stmc_by_id = BTreeMap::new();
        let cap_n = crate::CORESET_FP32_FRAMES_PER_STEM;
        let mk_stmc = |idx: u16, wet: &[[f32; 2]]| -> Vec<u8> {
            let mut bytes = vec![0u8; cap_n * 4];
            for t in 0..wet.len().min(cap_n) {
                bytes[t * 4..t * 4 + 4].copy_from_slice(&wet[t][0].to_le_bytes());
            }
            let flags = STMC_FLAG_ENABLED | if idx == 0 { STMC_FLAG_STAR_CENTER } else { 0 };
            let wins = [StmcTrajectoryWindow {
                control_id: 0,
                ctrl_kind: 0,
                active_opt: 0,
                u_phys: if idx == 1 { 1.0 } else { 0.0 },
                window_weight: 1.0,
                emr_velocity: 0.0,
            }];
            build_proj_stmc_capsule(
                idx,
                flags,
                1.0,
                0.0,
                &[0u8; 88],
                0,
                &wins,
                &[0u8; 4_096],
                &bytes,
            )
            .unwrap()
        };
        stmc_by_id.insert(0, mk_stmc(0, &wet_star));
        stmc_by_id.insert(1, mk_stmc(1, &wet_gain_hi));
        stmc_by_id.insert(2, mk_stmc(2, &wet_boost));

        let prov = StemProvenance {
            input_pcm_sha256: "0".repeat(64),
            target_pcm_sha256: "1".repeat(64),
            num_frames: n as u64,
        };
        manifest.stems_registry = vec![
            crate::proj::schema::StemRegistryEntry {
                stem_id: "star".to_string(),
                chunk_id: 0,
                enabled: true,
                is_star_center: true,
                controls_meta: BTreeMap::from([
                    ("gain".into(), serde_json::json!(0.0)),
                    ("mode".into(), serde_json::json!("clean")),
                ]),
                provenance: prov.clone(),
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
            },
            crate::proj::schema::StemRegistryEntry {
                stem_id: "gain_hi".to_string(),
                chunk_id: 1,
                enabled: true,
                is_star_center: false,
                controls_meta: BTreeMap::from([
                    ("gain".into(), serde_json::json!(1.0)),
                    ("mode".into(), serde_json::json!("clean")),
                ]),
                provenance: prov.clone(),
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
            },
            crate::proj::schema::StemRegistryEntry {
                stem_id: "boost_sw".to_string(),
                chunk_id: 2,
                enabled: true,
                is_star_center: false,
                controls_meta: BTreeMap::from([
                    ("gain".into(), serde_json::json!(0.0)),
                    ("mode".into(), serde_json::json!("boost")),
                ]),
                provenance: prov,
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
            },
        ];

        // Capture StarCenter output BEFORE Stage C
        let mut hdr_before = manifest.base.clone();
        let dnam_before = build_dnam_container_from_dnam_bin(&mut hdr_before, &dnam_bin).unwrap();
        let mut eng_before =
            DnamEngine::<DefaultMathBackend>::from_bytes_owned(&dnam_before, Tier::Ultra, 48_000)
                .unwrap();
        let mut ref_out = [0.0_f32; 64];
        for i in 0..64 {
            ref_out[i] = eng_before.step_frame_sona(dry[i][0], dry[i][1], false)[0];
        }

        let sc = solve_stage_c_knobs(&manifest, &mut dnam_bin, &stmc_by_id, &dry, n, true)
            .expect("stage c should succeed");
        assert_eq!(sc.cp1_slots.len(), 2);
        assert_eq!(sc.panama_sample_rows.len(), 3);
        assert_eq!(sc.panama_sample_rows[0].stem_id, "boost_sw");

        let mut hdr_after = manifest.base.clone();
        let dnam_after = build_dnam_container_from_dnam_bin(&mut hdr_after, &dnam_bin).unwrap();
        let mut eng_after =
            DnamEngine::<DefaultMathBackend>::from_bytes_owned(&dnam_after, Tier::Ultra, 48_000)
                .unwrap();
        for i in 0..64 {
            let y = eng_after.step_frame_sona(dry[i][0], dry[i][1], false)[0];
            assert_eq!(
                y.to_bits(),
                ref_out[i].to_bits(),
                "0-ULP StarCenter broken at {i}"
            );
        }

        // NaN phase_coherence on either stereo repeatability channel fails closed (incoherent).
        let mut nan_r = TargetRepeatabilityProfile::deterministic();
        nan_r.phase_coherence = f64::NAN;
        assert!(!resolve_stage_c_phase_coherent(
            &manifest,
            Some([TargetRepeatabilityProfile::deterministic(), nan_r])
        ));
    }
}
