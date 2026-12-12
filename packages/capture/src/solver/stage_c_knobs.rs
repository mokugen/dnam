#![forbid(unsafe_code)]
//! Stage C (`Unified Arena 0 GRA(u) Hypernetwork`, `MODE_A_SWEEP` End-to-End Conditioning,
//! `< 5 us` `O(P + M)` Convex-Hull BIBO, and Per-Stem `"GRAS"` Vault Summary Emission,
//! `solver::stage_c_knobs`).
//!
//! Canonical References:
//! - `docs/specs/training/webgpu_and_varpro_solver.md` (`ref[train.pipeline.control-projection-fit]`)
//! - `docs/specs/dsp/parametric_control_bus.md` (`ref[dsp.ctrl.gra.bibo-convex-hull]`)
//! - `docs/specs/containers/project_container_format.md` (`ref[container.proj.stat-uplo-u]`)

mod panama_rows;
mod sweep_windows;

use std::collections::BTreeMap;

use dnam_engine::provenance::sha256_digest;
use dnam_engine::schema::{ControlKind, DnamError};
use dnam_kernels::f32_to_fp16;
use dnam_train::control::PanamaSampleRow;
use dnam_train::{
    GraControlStem, GraTrainConfig, SonaV5EvalConfig, capture_gras_vault_summary_for_stem,
    decode_dnam_bin_to_v5_model, encode_v5_model_to_dnam_bin, train_gra_hypernetwork_end_to_end,
};
use dnam_vm::Tier;
use dnam_vm::bin::{ControlBusV5Wire, DnamBinBuildInput, DnamBinView, encode_dnam_bin};
use dnam_vm::control::bus::dispatch::control_stride_for_rate;
use zerocopy::byteorder::little_endian::{F32, U16};
use zerocopy::{FromBytes, IntoBytes};

use self::panama_rows::build_panama_sample_rows_from_fitted_bus;
use self::sweep_windows::{build_mode_a_sweep_schedule, eval_sweep_schedule_at_frame};
use crate::metrics::TargetRepeatabilityProfile;
use crate::proj::bundle::compile_tsyn_entries_from_schema;
use crate::proj::capsules::verify_proj_stmc_capsule;
use crate::proj::schema::DnamProjManifest;
use crate::proj::{STMC_FLAG_MODE_A_SWEEP, STMC_FLAG_STEREO};

/// Output from Stage C unified Arena 0 `GRA(u)` hypernetwork training (`ref[train.pipeline.control-projection-fit]`).
#[derive(Debug, Clone)]
pub struct StageCKnobsOutput {
    /// Wall-clock Stage C duration in milliseconds.
    pub elapsed_ms: f32,
    /// Per-stem `64 B`-aligned `15,808 B` `"GRAS"` Gauss-Newton summaries keyed by `stem.chunk_id`.
    pub gras_chunks_by_id: BTreeMap<u32, Vec<u8>>,
    /// Fitted Pass-4 static `ControlBus` sample rows across stationary and `MODE_A_SWEEP` stems,
    /// sorted ascending by `(stem_id, window_idx)` for Stage D `PANAMA` corner recommendation.
    pub panama_sample_rows: Vec<PanamaSampleRow>,
}

/// Options controlling [`solve_stage_c_knobs_with_options`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StageCKnobsOptions {
    pub active_frames_hint: usize,
    pub clear_dynamic_w_ctrl: bool,
    pub fast_mode: bool,
    pub rep_profiles: Option<[TargetRepeatabilityProfile; 2]>,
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

/// Clears unified Arena 0 `ControlBusV5Wire` back to resting inactive default while preserving
/// every other arena byte bit-for-bit.
pub(crate) fn clear_dnam_bin_control_bus_state(dnam_bin: &mut Vec<u8>) -> Result<(), DnamError> {
    let view = DnamBinView::parse(dnam_bin).map_err(map_stage_err)?;
    let mut a0 = *view.arena0;
    a0.control_bus = ControlBusV5Wire::inactive_default();
    *dnam_bin = encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: view.header.reference_sample_rate_hz.get(),
        header_flags: view.header.flags.get(),
        ext_ring_pow2_frames: view.runtime_meta.ext_ring_pow2_frames,
        ext_ring_lines: view.runtime_meta.ext_ring_lines,
        ext_ring_format: view.runtime_meta.ext_ring_format,
        declared_max_delay_48k: view.runtime_meta.declared_max_delay_48k.get(),
        dc_blocker_pole_5hz: view.runtime_meta.dc_blocker_pole_5hz.get(),
        tail_time_ms: view.runtime_meta.tail_time_ms.get(),
        switch_xfade_samples: view.runtime_meta.switch_xfade_samples.get(),
        content_hash_prefix: view.runtime_meta.content_hash_prefix,
        controls: view.control_descriptors,
        tsyn: view.tsyn_entries,
        arena0: &a0,
        arena1: view.arena1,
        arena2: view.arena2,
        arena3: view.arena3,
    })
    .map_err(map_stage_err)?;
    Ok(())
}

/// Builds `NW-PANAMA` `54-D` sample rows directly from a solved `.dnam-bin` (zero-WAV Path-1
/// vault resume helper).
#[must_use]
pub(crate) fn build_panama_rows_for_dnam_bin(
    manifest: &DnamProjManifest,
    dnam_bin: &[u8],
) -> Vec<PanamaSampleRow> {
    build_panama_sample_rows_from_fitted_bus(manifest, dnam_bin, &BTreeMap::new(), 0)
        .unwrap_or_default()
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

pub(crate) fn parse_stem_control_values(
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

struct OwnedGraStem {
    chunk_id: u32,
    stem_id: String,
    is_star_center: bool,
    is_sweep: bool,
    target_l: Vec<f64>,
    target_r: Vec<f64>,
    phys_controls: Vec<f64>,
    sweep_ticks: Option<Vec<Vec<f64>>>,
}

/// Runs Stage C (`Unified Arena 0 GRA(u)` Hypernetwork & Per-Stem `"GRAS"` Summary Emission),
/// guaranteeing bit-exact `0-ULP` invariance at `StarCenter` (`V_0 == 0` locked) and `< 5 us`
/// `O(P + M)` convex-hull BIBO safety (`REQ-4.2`, `REQ-5.3`, `REQ-5.6`).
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

/// Projects data-driven `StarCenter` extracted Quad-LFO rates, skews, active bitmask, and
/// brake/inertia slew coefficients from `manifest.stems_registry` onto `ControlBusV5Wire`
/// (`REQ-1.6`, `REQ-1.9`).
fn apply_extracted_lfo_physics_to_control_bus(
    manifest: &DnamProjManifest,
    bus: &mut ControlBusV5Wire,
) -> bool {
    let Some(star) = manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_star_center)
    else {
        return false;
    };
    let Some(ep) = star.extracted_physics.as_ref() else {
        return false;
    };
    if ep.lfo_freqs_hz.is_empty() {
        return false;
    }

    let mut active_mask = 0_u8;
    for j in 0..4 {
        let hz = ep.lfo_freqs_hz.get(j).copied().unwrap_or(0.0);
        if hz.is_finite() && hz > 0.0 {
            bus.lfo_base_hz[j] = F32::new(hz.clamp(0.01, 40.0));
            active_mask |= 1_u8 << j;
            let key = format!("phys_lfo_skew_{j}");
            let skew = star
                .user_metadata
                .get(&key)
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            let skew_f32 = if skew.is_finite() {
                (skew as f32).clamp(-0.98, 0.98)
            } else {
                0.0
            };
            bus.lfo_skew_fp16[j] = U16::new(f32_to_fp16(skew_f32));
        } else {
            bus.lfo_base_hz[j] = F32::new(0.0);
            bus.lfo_skew_fp16[j] = U16::new(0);
        }
    }
    if active_mask == 0 {
        return false;
    }
    bus.lfo_active_mask = active_mask & 0x0F;
    let brake_detected = star
        .user_metadata
        .get("phys_lfo_brake")
        .and_then(|v| v.as_f64())
        .is_some_and(|v| v > 0.5);
    for j in 0..4 {
        if brake_detected {
            bus.lfo_alpha_up_q8[j] = 144;
            bus.lfo_alpha_dn_q8[j] = 128;
        } else {
            if bus.lfo_alpha_up_q8[j] == 0 {
                bus.lfo_alpha_up_q8[j] = 239;
            }
            if bus.lfo_alpha_dn_q8[j] == 0 {
                bus.lfo_alpha_dn_q8[j] = 239;
            }
        }
    }
    true
}

pub(crate) fn solve_stage_c_knobs_with_options(
    manifest: &DnamProjManifest,
    dnam_bin: &mut Vec<u8>,
    stmc_by_id: &BTreeMap<u32, Vec<u8>>,
    dry_lr: &[[f32; 2]],
    options: StageCKnobsOptions,
) -> Result<StageCKnobsOutput, DnamError> {
    let timer = now_ms_token();
    if options.clear_dynamic_w_ctrl {
        clear_dnam_bin_control_bus_state(dnam_bin)?;
    }
    if manifest.base.controls_schema.is_empty() {
        if let Ok(mut model) = decode_dnam_bin_to_v5_model(dnam_bin)
            && apply_extracted_lfo_physics_to_control_bus(manifest, &mut model.control_bus)
        {
            *dnam_bin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).map_err(map_stage_err)?;
        }
        return Ok(StageCKnobsOutput {
            elapsed_ms: elapsed_ms_since(timer),
            gras_chunks_by_id: BTreeMap::new(),
            panama_sample_rows: Vec::new(),
        });
    }

    let mut model = decode_dnam_bin_to_v5_model(dnam_bin).map_err(map_stage_err)?;
    let _ = apply_extracted_lfo_physics_to_control_bus(manifest, &mut model.control_bus);
    let compiled_descs = manifest.base.compile_clamp_descriptors()?;
    model.controls = compiled_descs.iter().map(|d| d.to_wire()).collect();
    model.tsyn = compile_tsyn_entries_from_schema(manifest);

    let mono_out = manifest.base.io_config.output_mode == "mono";
    let dual_in = manifest.base.io_config.inputs >= 2;
    let sr_hz = f64::from(manifest.base.sample_rate_train_hz.max(8_000));
    let avail = dry_lr.len();
    let active_len = if options.active_frames_hint == 0 {
        avail
    } else {
        options.active_frames_hint.min(avail)
    };
    let fit_len = if options.fast_mode {
        active_len.min(1_536)
    } else {
        active_len.min(4_096)
    };
    if fit_len < 64 {
        *dnam_bin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).map_err(map_stage_err)?;
        return Ok(StageCKnobsOutput {
            elapsed_ms: elapsed_ms_since(timer),
            gras_chunks_by_id: BTreeMap::new(),
            panama_sample_rows: Vec::new(),
        });
    }

    let keep_in_r = dual_in || !mono_out;
    let in_l: Vec<f64> = dry_lr[..fit_len]
        .iter()
        .map(|lr| f64::from(lr[0]))
        .collect();
    let in_r: Vec<f64> = dry_lr[..fit_len]
        .iter()
        .map(|lr| f64::from(if keep_in_r { lr[1] } else { lr[0] }))
        .collect();
    let base_ctrls = star_center_control_values(manifest);
    let tick_stride = (control_stride_for_rate(sr_hz as f32) as usize).max(4);

    let mut owned_stems: Vec<OwnedGraStem> = Vec::new();
    for stem in manifest.stems_registry.iter().filter(|s| s.enabled) {
        let Some(stmc_raw) = stmc_by_id.get(&stem.chunk_id) else {
            continue;
        };
        let Ok(sv) = verify_proj_stmc_capsule(stmc_raw) else {
            continue;
        };
        let ch = if (sv.flags & STMC_FLAG_STEREO) != 0 {
            2
        } else {
            1
        };
        let wet_lr = decode_coreset_lr(sv.wet_coreset_fp32, ch);
        let full_wet_len = wet_lr.len();
        let n_s = full_wet_len.min(fit_len);
        if n_s < 64 {
            continue;
        }
        let target_l_raw: Vec<f64> = wet_lr[..n_s].iter().map(|lr| f64::from(lr[0])).collect();
        let target_r_raw: Vec<f64> = wet_lr[..n_s]
            .iter()
            .map(|lr| f64::from(if mono_out { lr[0] } else { lr[1] }))
            .collect();
        let target_l = crate::solver::stage_b_backbone::shift_v5_target_by_pdc(
            &target_l_raw,
            crate::solver::stage_b_backbone::V5_TRAIN_PDC_2X,
        );
        let target_r = crate::solver::stage_b_backbone::shift_v5_target_by_pdc(
            &target_r_raw,
            crate::solver::stage_b_backbone::V5_TRAIN_PDC_2X,
        );
        let phys_f32 = parse_stem_control_values(manifest, &stem.controls_meta, &base_ctrls);
        let phys_controls: Vec<f64> = phys_f32.iter().copied().map(f64::from).collect();
        let is_sweep = (sv.flags & STMC_FLAG_MODE_A_SWEEP) != 0;
        let sweep_ticks = if is_sweep {
            let sched = build_mode_a_sweep_schedule(&sv.windows, &phys_f32);
            let n_ticks = n_s.div_ceil(tick_stride).max(1);
            let ticks: Vec<Vec<f64>> = (0..n_ticks)
                .map(|tk| {
                    let frame = (tk * tick_stride).min(full_wet_len.saturating_sub(1));
                    eval_sweep_schedule_at_frame(&sched, frame, full_wet_len)
                        .into_iter()
                        .map(f64::from)
                        .collect()
                })
                .collect();
            Some(ticks)
        } else {
            None
        };
        owned_stems.push(OwnedGraStem {
            chunk_id: stem.chunk_id,
            stem_id: stem.stem_id.clone(),
            is_star_center: stem.is_star_center,
            is_sweep,
            target_l,
            target_r,
            phys_controls,
            sweep_ticks,
        });
    }

    let has_non_star = owned_stems.iter().any(|s| !s.is_star_center);
    let mut gras_chunks_by_id = BTreeMap::new();

    let active_tier_for_gra = {
        let strip_active = |s: usize| -> bool {
            let st = &model.strips[s];
            st.w_in_mid.iter().any(|&v| v.abs() > 1.0e-7)
                && (st.w_ro_lr[0].iter().any(|&v| v.abs() > 1.0e-7)
                    || st.w_ro_lr[1].iter().any(|&v| v.abs() > 1.0e-7))
        };
        let modal_active = |range: core::ops::Range<usize>| -> bool {
            model.l_modal[range].iter().any(|m| {
                m.b_gamma.abs() > 1.0e-7
                    && (m.w_lp_l.abs() + m.w_lp_r.abs() + m.w_bp_l.abs() + m.w_bp_r.abs()) > 1.0e-7
            })
        };
        if (4..8).any(strip_active) || modal_active(24..32) {
            Tier::Ultra
        } else if (2..4).any(strip_active) || modal_active(16..24) {
            Tier::Pro
        } else if strip_active(1) || modal_active(8..16) {
            Tier::Full
        } else {
            Tier::Lite
        }
    };

    if has_non_star {
        let gra_stems: Vec<GraControlStem<'_>> = owned_stems
            .iter()
            .map(|s| {
                let n = s.target_l.len();
                GraControlStem {
                    stem_id: &s.stem_id,
                    is_star_center: s.is_star_center,
                    is_sweep: s.is_sweep,
                    dry_l: &in_l[..n],
                    dry_r: &in_r[..n],
                    target_l: &s.target_l,
                    target_r: &s.target_r,
                    phys_controls: &s.phys_controls,
                    sweep_phys_ticks: s.sweep_ticks.as_deref(),
                    stem_weight: 1.0,
                }
            })
            .collect();

        let gra_cfg = GraTrainConfig {
            tier: if options.fast_mode {
                Tier::Lite
            } else {
                active_tier_for_gra
            },
            sample_rate_hz: sr_hz,
            oversample_factor: 2,
            is_stereo: !mono_out,
            steps: if options.fast_mode { 8 } else { 88 },
            lr: 3.5e-2,
            optimize_strip_ctrl_weights: true,
            use_audio_only_divergence_weights: true,
            ..GraTrainConfig::default()
        };

        let train_res = train_gra_hypernetwork_end_to_end(&mut model, &gra_stems, &gra_cfg)
            .map_err(map_stage_err)?;
        *model.control_bus = train_res.control_bus_wire;
        let _ = apply_extracted_lfo_physics_to_control_bus(manifest, &mut model.control_bus);

        // Capture per-stem `15,808 B` `"GRAS"` Gauss-Newton vault summaries for `< 10 ms` zero-WAV resume.
        let dep_digest = sha256_digest(dnam_bin);
        let gras_len = fit_len.min(1_024);
        let base_eval_cfg = SonaV5EvalConfig {
            tier: active_tier_for_gra,
            sample_rate_hz: sr_hz,
            oversample_factor: 2,
            ..SonaV5EvalConfig::default()
        };
        for stem in &owned_stems {
            let n_g = stem.target_l.len().min(gras_len);
            if n_g < 64 {
                continue;
            }
            if let Ok(wire) = capture_gras_vault_summary_for_stem(
                stem.chunk_id as u16,
                stem.is_star_center,
                1.0,
                dep_digest,
                &model,
                &train_res.gra,
                &stem.phys_controls,
                &in_l[..n_g],
                &in_r[..n_g],
                &stem.target_l[..n_g],
                &stem.target_r[..n_g],
                &base_eval_cfg,
                !mono_out,
            ) {
                gras_chunks_by_id.insert(stem.chunk_id, wire.as_bytes().to_vec());
            }
        }
    }

    let _ = options.rep_profiles;
    *dnam_bin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).map_err(map_stage_err)?;
    let panama_sample_rows = build_panama_sample_rows_from_fitted_bus(
        manifest,
        dnam_bin,
        stmc_by_id,
        options.active_frames_hint,
    )?;

    Ok(StageCKnobsOutput {
        elapsed_ms: elapsed_ms_since(timer),
        gras_chunks_by_id,
        panama_sample_rows,
    })
}
