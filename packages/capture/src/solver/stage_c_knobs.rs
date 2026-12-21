#![forbid(unsafe_code)]
//! Stage C (SIMO Multi-Port Circuit-Union Board, Label-Free Harmonic-Scaling Router, 2-Batch
//! Parallel Star-Ray `P = 0` Homotopy + Warm-State `MODE_A_SWEEP`, `< 10 ms` Closed-Form `AFARS`
//! Assembly, and `7,104 B` `"GRAS"` Pullback Sufficiency Capsule Emission, `solver::stage_c_knobs`).
//!
//! Canonical References:
//! - `docs/specs/training/webgpu_and_varpro_solver.md` (`ref[train.pipeline.control-projection-fit]`)
//! - `docs/specs/dsp/parametric_control_bus.md` (`ref[dsp.ctrl.afars.bibo-convex-hull]`)
//! - `docs/specs/containers/project_container_format.md` (`ref[container.proj.stat-uplo-u]`)

mod board_prep;
mod bus_helpers;
mod panama_rows;
mod sweep_windows;

use std::collections::BTreeMap;

use dnam_engine::schema::DnamError;
use dnam_kernels::SONA_V5_MAX_STRIPS;
use dnam_train::control::PanamaSampleRow;
use dnam_train::{
    AfarsAssemblyConfig, AfarsControlMeta, AfarsControlStem, AfarsHomotopyConfig,
    AfarsTierBoostConfig, CircuitUnionBoardConfig, SweepWindowSlice,
    assemble_afars_from_solved_settings, boost_afars_upper_tiers_monotone,
    build_simo_circuit_union_board, compute_board_digest, decode_dnam_bin_to_v5_model,
    encode_v5_model_to_dnam_bin, route_controls_from_audio_observables,
    solve_stems_two_wave_homotopy,
};
use dnam_vm::Tier;
use dnam_vm::bin::AFARS_Z_HEAD_DIM;

use self::board_prep::{
    build_sweep_window_slices, normalize_phys_controls_to_sw_and_u,
    prepare_board_preserving_star_center, serialize_gras_capsules_by_chunk_id,
};
use self::bus_helpers::apply_extracted_lfo_physics_to_control_bus;
pub(crate) use self::bus_helpers::{
    build_panama_rows_for_dnam_bin, clear_dnam_bin_control_bus_state, parse_stem_control_values,
};
pub use self::bus_helpers::{decode_coreset_lr, star_center_control_values};

use self::panama_rows::build_panama_sample_rows_from_fitted_bus;
use crate::metrics::TargetRepeatabilityProfile;
use crate::proj::bundle::compile_tsyn_entries_from_schema;
use crate::proj::capsules::verify_proj_stmc_capsule;
use crate::proj::schema::DnamProjManifest;
use crate::proj::{STMC_FLAG_MODE_A_SWEEP, STMC_FLAG_STEREO};

/// Output from Stage C `AFARS` control-space solve (`ref[train.pipeline.control-projection-fit]`).
#[derive(Debug, Clone)]
pub struct StageCKnobsOutput {
    /// Wall-clock Stage C duration in milliseconds.
    pub elapsed_ms: f32,
    /// Per-stem `64 B`-aligned `7,104 B` `"GRAS"` pullback sufficiency capsules keyed by `stem.chunk_id`.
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
    pub preserve_backbone_0ulp: bool,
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

struct OwnedAfarsStem {
    chunk_id: u32,
    is_star_center: bool,
    is_sweep: bool,
    target_l: Vec<f64>,
    target_r: Vec<f64>,
    switch_opts: [u8; 16],
    u_norm: [f32; 16],
    sweep_windows: Vec<SweepWindowSlice>,
}

/// Runs Stage C (SIMO Circuit-Union board + 2-batch ray-homotopy solver + `< 10 ms` closed-form
/// `AFARS` assembly + `7,104 B` `"GRAS"` capsule emission), guaranteeing `0-ULP` invariance at
/// `StarCenter` (`AFARS(s_0, u_0) === 0`) and `< 1.5 µs` cubic-Bernstein BIBO safety (`REQ-4.2`,
/// `REQ-5.3`, `REQ-5.6`).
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
            preserve_backbone_0ulp: false,
            rep_profiles: None,
        },
    )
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
    if options.clear_dynamic_w_ctrl {
        for st in &mut model.strips {
            st.w_ro_head = [[[0.0; 28]; 2]; 8];
        }
    }
    let _ = apply_extracted_lfo_physics_to_control_bus(manifest, &mut model.control_bus);
    let compiled_descs = manifest.base.compile_clamp_descriptors()?;
    model.controls = compiled_descs.iter().map(|d| d.to_wire()).collect();
    model.tsyn = compile_tsyn_entries_from_schema(manifest);
    let meta = AfarsControlMeta::from_descriptors(&model.controls);

    let mono_out = manifest.base.io_config.output_mode == "mono";
    let dual_in = manifest.base.io_config.inputs >= 2;
    let sr_hz = f64::from(manifest.base.sample_rate_train_hz.max(8_000));
    let avail = dry_lr.len();
    let active_len = if options.active_frames_hint == 0 {
        avail
    } else {
        options.active_frames_hint.min(avail)
    };
    let stationary_fit_len = if options.fast_mode {
        active_len.min(1_536)
    } else {
        active_len.min(4_096)
    };
    if stationary_fit_len < 128 {
        *dnam_bin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).map_err(map_stage_err)?;
        return Ok(StageCKnobsOutput {
            elapsed_ms: elapsed_ms_since(timer),
            gras_chunks_by_id: BTreeMap::new(),
            panama_sample_rows: Vec::new(),
        });
    }

    let keep_in_r = dual_in || !mono_out;
    let base_ctrls = star_center_control_values(manifest);
    let star_input_sha = manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_star_center)
        .map(|s| s.provenance.input_pcm_sha256.as_str())
        .filter(|h| !h.is_empty());
    let matches_inpc_dry = |stem: &crate::proj::schema::StemRegistryEntry| -> bool {
        match star_input_sha {
            Some(ref_sha) if !stem.provenance.input_pcm_sha256.is_empty() => {
                stem.provenance.input_pcm_sha256 == ref_sha
            }
            _ => true,
        }
    };
    let any_sweep_enabled = manifest.stems_registry.iter().any(|stem| {
        stem.enabled
            && matches_inpc_dry(stem)
            && stmc_by_id
                .get(&stem.chunk_id)
                .and_then(|raw| verify_proj_stmc_capsule(raw).ok())
                .is_some_and(|sv| (sv.flags & STMC_FLAG_MODE_A_SWEEP) != 0)
    });

    let mut owned_stems: Vec<OwnedAfarsStem> = Vec::new();
    let mut max_stem_len = 0_usize;
    for stem in manifest
        .stems_registry
        .iter()
        .filter(|s| s.enabled && matches_inpc_dry(s))
    {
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
        let is_sweep = (sv.flags & STMC_FLAG_MODE_A_SWEEP) != 0;
        let wet_lr = decode_coreset_lr(sv.wet_coreset_fp32, ch);
        let full_wet_len = wet_lr.len();
        let prov_frames = usize::try_from(stem.provenance.num_frames).unwrap_or(0);
        let stem_active_len = if options.active_frames_hint == 0 && prov_frames >= 128 {
            prov_frames.min(active_len)
        } else {
            active_len
        };
        let stem_cap =
            if is_sweep || (stem.is_star_center && (any_sweep_enabled || !options.fast_mode)) {
                stem_active_len
            } else {
                stationary_fit_len.min(stem_active_len)
            };
        let n_s = full_wet_len.min(stem_cap);
        if n_s < 128 {
            continue;
        }
        max_stem_len = max_stem_len.max(n_s);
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
        let (switch_opts, u_norm) =
            normalize_phys_controls_to_sw_and_u(&compiled_descs, &meta, &phys_f32);
        let mut sweep_windows = if is_sweep {
            build_sweep_window_slices(
                &sv.windows,
                &phys_f32,
                &dry_lr[..n_s.min(avail)],
                n_s,
                &compiled_descs,
                &meta,
            )
        } else {
            Vec::new()
        };
        if options.fast_mode && sweep_windows.len() > 5 {
            // Deduplicate symmetric V-fold return legs while preserving all 5 unique canonical
            // knots (`[-1, -0.5, 0, +0.5, +1]`) so fast-mode routing and spline fits supervise
            // every interior knot even when an endpoint is muted (`Master = 0%`).
            let mut dedup: Vec<SweepWindowSlice> = Vec::with_capacity(5);
            for w in &sweep_windows {
                let is_dup = dedup.iter().any(|prev| {
                    prev.switch_opts == w.switch_opts
                        && prev
                            .u_norm
                            .iter()
                            .zip(&w.u_norm)
                            .all(|(&a, &b)| (a - b).abs() <= 1.0e-3)
                });
                if !is_dup {
                    dedup.push(*w);
                    if dedup.len() == 5 {
                        break;
                    }
                }
            }
            if dedup.len() >= 2 {
                sweep_windows = dedup;
            }
        }
        owned_stems.push(OwnedAfarsStem {
            chunk_id: stem.chunk_id,
            is_star_center: stem.is_star_center,
            is_sweep,
            target_l,
            target_r,
            switch_opts,
            u_norm,
            sweep_windows,
        });
    }

    let decode_dry_len = max_stem_len.min(avail);
    let in_l: Vec<f64> = dry_lr[..decode_dry_len]
        .iter()
        .map(|lr| f64::from(lr[0]))
        .collect();
    let in_r: Vec<f64> = dry_lr[..decode_dry_len]
        .iter()
        .map(|lr| f64::from(if keep_in_r { lr[1] } else { lr[0] }))
        .collect();

    let has_non_star = owned_stems.iter().any(|s| !s.is_star_center);
    let mut gras_chunks_by_id = BTreeMap::new();

    if has_non_star {
        let afars_stems: Vec<AfarsControlStem<'_>> = owned_stems
            .iter()
            .map(|s| {
                let n = s.target_l.len().min(decode_dry_len);
                AfarsControlStem {
                    stem_index: s.chunk_id as u16,
                    is_star_center: s.is_star_center,
                    is_sweep: s.is_sweep,
                    enabled: true,
                    stem_weight: 1.0,
                    switch_opts: s.switch_opts,
                    u_norm: s.u_norm,
                    dry_l: &in_l[..n],
                    dry_r: &in_r[..n],
                    target_l: &s.target_l[..n],
                    target_r: &s.target_r[..n],
                    sweep_windows: &s.sweep_windows,
                    freeze_hold_window: None,
                }
            })
            .collect();

        // Solve `AFARS` on Arena 0 (`Tier::Lite`) so all four tiers (`Lite ⊂ Full ⊂ Pro ⊂ Ultra`)
        // share the exact same `0-ULP` control law (`REQ-5.5`, `REQ-5.6`).
        let solve_tier = Tier::Lite;
        let warmup_fit = 256_usize.min(stationary_fit_len / 4);

        let mut board_res = build_simo_circuit_union_board(
            Some(&model),
            &afars_stems,
            &meta,
            CircuitUnionBoardConfig {
                tier: solve_tier,
                sample_rate_hz: sr_hz,
                oversample_factor: 2,
                warmup_frames: warmup_fit,
                is_stereo: !mono_out,
                target_pdc_samples: crate::solver::stage_b_backbone::V5_TRAIN_PDC_2X,
                ..CircuitUnionBoardConfig::default()
            },
        )
        .map_err(map_stage_err)?;

        let star_departs_from_default =
            afars_stems
                .iter()
                .find(|s| s.is_star_center)
                .is_some_and(|s| {
                    !meta
                        .moved_controls_from_default(&s.switch_opts, &s.u_norm)
                        .is_empty()
                });
        let (board_for_homotopy, board_needs_shift) = if options.preserve_backbone_0ulp {
            // Path 1 edit: physical backbone (`meta_and_pooled_pq`, strips `L/M/D/S/w_ro_lr`,
            // `t_reflections`, `transport_quads`) MUST stay 0-ULP bit-identical; adopt only
            // control-only `Strip 0` `w_ro_head` and `ControlBusAfarsV5Wire`.
            let mut b = model.clone();
            b.strips[0].w_ro_head = board_res.board_model.strips[0].w_ro_head;
            (b, false)
        } else {
            prepare_board_preserving_star_center(&model, &board_res)
        };
        let needs_origin_shift =
            !options.preserve_backbone_0ulp && (board_needs_shift || star_departs_from_default);
        board_res.board_model.g_di_lr = board_for_homotopy.g_di_lr;
        let routing = route_controls_from_audio_observables(
            &board_res,
            &afars_stems,
            &meta,
            solve_tier,
            !mono_out,
        );

        let homotopy_cfg = AfarsHomotopyConfig {
            tier: solve_tier,
            sample_rate_hz: sr_hz,
            oversample_factor: 2,
            warmup_frames: warmup_fit,
            is_stereo: !mono_out,
            max_iters_per_setting: if options.fast_mode { 4 } else { 32 },
            max_eval_frames: stationary_fit_len,
            ..AfarsHomotopyConfig::default()
        };
        let mut homotopy_res = solve_stems_two_wave_homotopy(
            &board_for_homotopy,
            &afars_stems,
            &meta,
            &routing,
            &homotopy_cfg,
        )
        .map_err(map_stage_err)?;

        if !board_needs_shift {
            for s in &mut homotopy_res.settings {
                if s.is_star_center {
                    s.theta_hat_delta.fill(0.0);
                    s.z_head_hat_per_strip = [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
                }
            }
        }

        let asm_cfg = AfarsAssemblyConfig {
            tier: solve_tier,
            verify_board_digest: true,
            enable_cliques: true,
            enable_origin_shift: needs_origin_shift,
        };
        let mut asm = assemble_afars_from_solved_settings(
            &board_for_homotopy,
            &homotopy_res.settings,
            &meta,
            &homotopy_res.sweep_summaries,
            &asm_cfg,
        )
        .map_err(map_stage_err)?;

        let _ = apply_extracted_lfo_physics_to_control_bus(manifest, &mut asm.model.control_bus);

        // Audit existing Stage B upper tiers and progressively boost (`Live 2x` Full / `Master 4x`
        // Pro & Ultra) with strict cross-stem JND & LUFS non-regression, falling back to `0-ULP`
        // `W_ro,t = 0` whenever any upper tier regresses `StarCenter` or an off-center stem.
        if !options.fast_mode && !options.preserve_backbone_0ulp {
            let _ = boost_afars_upper_tiers_monotone(
                &mut asm.model,
                &afars_stems,
                &meta,
                &AfarsTierBoostConfig {
                    sample_rate_hz: sr_hz,
                    oversample_factor: 2,
                    warmup_frames: warmup_fit,
                    is_stereo: !mono_out,
                    max_eval_frames: stationary_fit_len,
                    star_max_eval_frames: 0,
                    ..AfarsTierBoostConfig::default()
                },
            );
        }

        let absorbed_deltas = asm.absorbed_deltas;
        let absorbed_z_head = asm.absorbed_z_head;

        model = asm.model;
        *dnam_bin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).map_err(map_stage_err)?;
        let decoded_persisted = decode_dnam_bin_to_v5_model(dnam_bin).map_err(map_stage_err)?;
        let persisted_board_digest = compute_board_digest(&decoded_persisted, Tier::Ultra);
        gras_chunks_by_id = serialize_gras_capsules_by_chunk_id(
            &homotopy_res.settings,
            &meta,
            Tier::Ultra,
            persisted_board_digest,
            &absorbed_deltas,
            &absorbed_z_head,
        );
    } else {
        *dnam_bin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).map_err(map_stage_err)?;
    }

    let _ = options.rep_profiles;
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

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_engine::schema::ControlSchemaDef;
    use dnam_train::{
        AfarsAssemblyConfig, GRAS_FLAG_ENABLED, GRAS_FLAG_MODE_A_SWEEP, GRAS_FLAG_STAR_CENTER,
        GRAS_WIRE_BYTES, SonaV5ModelF64, set_strip_unity_passthrough,
    };
    use dnam_vm::SonaVm;
    use dnam_vm::math::DefaultMathBackend;
    use zerocopy::IntoBytes;
    use zerocopy::byteorder::little_endian::F32;

    use super::*;
    use crate::CORESET_FP32_MIN_FRAMES_PER_STEM;
    use crate::proj::STMC_FLAG_ENABLED;
    use crate::proj::STMC_FLAG_STAR_CENTER;
    use crate::proj::capsules::build_proj_stmc_capsule;
    use crate::proj::capsules::stat::{
        resolve_proj_gras_zero_wav, verify_proj_gras_chunk, verify_proj_gras_slice,
    };
    use crate::proj::directory::StmcTrajectoryWindow;
    use crate::proj::schema::{StemProvenance, StemRegistryEntry};

    fn encode_mono_fp32_bytes(samples: &[f32]) -> Vec<u8> {
        let words: Vec<F32> = samples.iter().copied().map(F32::new).collect();
        words.as_bytes().to_vec()
    }

    fn dummy_provenance(num_frames: usize) -> StemProvenance {
        StemProvenance {
            input_pcm_sha256: "0".repeat(64),
            target_pcm_sha256: "1".repeat(64),
            num_frames: num_frames as u64,
        }
    }

    fn measure_vm_rms_gain(dnam_bin: &[u8], dry: &[f32], u_val: f32) -> f64 {
        let mut vm =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(dnam_bin, Tier::Lite, 48_000.0)
                .expect("open solved .dnam-bin");
        vm.reset_and_set_controls_immediate(&[(0, u_val)])
            .expect("set control immediate");
        let lat = vm.get_latency_samples();
        let mut pad = dry.to_vec();
        pad.resize(dry.len() + lat, 0.0);
        let mut out_l = vec![0.0_f32; pad.len()];
        let mut out_r = vec![0.0_f32; pad.len()];
        vm.process_block(&pad, &pad, &mut out_l, &mut out_r)
            .expect("process block");
        let warm = 512_usize;
        let aligned = &out_l[lat..lat + dry.len()];
        let e_in: f64 = dry[warm..].iter().map(|&x| f64::from(x).powi(2)).sum();
        let e_out: f64 = aligned[warm..].iter().map(|&y| f64::from(y).powi(2)).sum();
        (e_out / e_in.max(1.0e-12)).sqrt()
    }

    #[test]
    fn test_stage_c_mode_a_sweep_fits_full_trajectory_beyond_4096_prefix_and_gras_resolves() {
        let n_frames = CORESET_FP32_MIN_FRAMES_PER_STEM;
        let active_sweep_frames = 8_192_usize;
        assert!(n_frames >= 24_576 && active_sweep_frames > 4_096);

        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.io_config.inputs = 1;
        manifest.base.io_config.output_mode = "mono".to_string();
        let ctrl_def: ControlSchemaDef = serde_json::from_value(serde_json::json!({
            "id": "boost",
            "name": "Upper-Half Boost",
            "type": "range",
            "lobatto_degree": 3,
            "declared_range": [-1.0, 1.0],
            "safe_clamped_range": [-1.0, 1.0],
            "default": 0.0
        }))
        .expect("valid range schema");
        manifest.base.controls_schema = vec![ctrl_def];

        let dry_mono: Vec<f32> = (0..n_frames)
            .map(|t| {
                let ts = t as f64 / 48_000.0;
                (0.22 * (TAU * 185.0 * ts).sin()
                    + 0.16 * (TAU * 670.0 * ts).cos()
                    + 0.11 * (TAU * 2_150.0 * ts).sin()
                    + 0.07 * (TAU * 5_400.0 * ts).cos()) as f32
            })
            .collect();
        let dry_lr: Vec<[f32; 2]> = dry_mono.iter().map(|&x| [x, x]).collect();

        // Hardware response across `[0..active_sweep_frames]` (`8,192` frames, `2x` past `4,096`)
        // is identical to StarCenter across the first `4,505` frames (`u <= +0.10`) and boosts
        // strictly in the upper sweep tail `4,506..8,192` (`u in (+0.10, +1.0] -> 1.85x`).
        let star_wet: Vec<f32> = dry_mono.clone();
        let sweep_wet: Vec<f32> = dry_mono
            .iter()
            .enumerate()
            .map(|(t, &x)| {
                let u = if t < active_sweep_frames {
                    -1.0 + 2.0 * (t as f64 / (active_sweep_frames - 1) as f64)
                } else {
                    1.0
                };
                let gain = 1.0 + 0.85 * ((u - 0.10) / 0.90).max(0.0);
                (f64::from(x) * gain) as f32
            })
            .collect();

        let star_stmc = build_proj_stmc_capsule(
            0,
            STMC_FLAG_ENABLED | STMC_FLAG_STAR_CENTER,
            1.0,
            0.0,
            &[0_u8; 88],
            0,
            &[StmcTrajectoryWindow {
                control_id: 0,
                ctrl_kind: 0,
                active_opt: 0,
                u_phys: 0.0,
                window_weight: 1.0,
                emr_velocity: 0.0,
            }],
            &[0_u8; 4_096],
            &encode_mono_fp32_bytes(&star_wet),
        )
        .expect("build star STMC");

        let sweep_stmc = build_proj_stmc_capsule(
            1,
            STMC_FLAG_ENABLED | STMC_FLAG_MODE_A_SWEEP,
            1.0,
            0.0,
            &[0_u8; 88],
            0,
            &[
                StmcTrajectoryWindow {
                    control_id: 0,
                    ctrl_kind: 0,
                    active_opt: 0,
                    u_phys: -1.0,
                    window_weight: 1.0,
                    emr_velocity: 0.1,
                },
                StmcTrajectoryWindow {
                    control_id: 0,
                    ctrl_kind: 0,
                    active_opt: 0,
                    u_phys: 1.0,
                    window_weight: 1.0,
                    emr_velocity: 0.1,
                },
            ],
            &[0_u8; 4_096],
            &encode_mono_fp32_bytes(&sweep_wet),
        )
        .expect("build sweep STMC");

        manifest.stems_registry = vec![
            StemRegistryEntry {
                stem_id: "star_center".to_string(),
                chunk_id: 10,
                enabled: true,
                is_star_center: true,
                controls_meta: BTreeMap::from([("boost".to_string(), serde_json::json!(0.0))]),
                provenance: dummy_provenance(n_frames),
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
            },
            StemRegistryEntry {
                stem_id: "sweep_ctrl_0".to_string(),
                chunk_id: 11,
                enabled: true,
                is_star_center: false,
                controls_meta: BTreeMap::from([("boost".to_string(), serde_json::json!(1.0))]),
                provenance: dummy_provenance(n_frames),
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
            },
            StemRegistryEntry {
                stem_id: "mismatched_dry_stem".to_string(),
                chunk_id: 12,
                enabled: true,
                is_star_center: false,
                controls_meta: BTreeMap::from([("boost".to_string(), serde_json::json!(-1.0))]),
                provenance: StemProvenance {
                    input_pcm_sha256: "f".repeat(64),
                    target_pcm_sha256: "e".repeat(64),
                    num_frames: n_frames as u64,
                },
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
            },
        ];

        let mismatched_wet: Vec<f32> = dry_mono.iter().map(|&x| -8.0 * x).collect();
        let mismatched_stmc = build_proj_stmc_capsule(
            2,
            STMC_FLAG_ENABLED,
            1.0,
            0.0,
            &[0_u8; 88],
            0,
            &[StmcTrajectoryWindow {
                control_id: 0,
                ctrl_kind: 0,
                active_opt: 0,
                u_phys: -1.0,
                window_weight: 1.0,
                emr_velocity: 0.0,
            }],
            &[0_u8; 4_096],
            &encode_mono_fp32_bytes(&mismatched_wet),
        )
        .expect("build mismatched STMC");

        let mut stmc_by_id = BTreeMap::new();
        stmc_by_id.insert(10, star_stmc);
        stmc_by_id.insert(11, sweep_stmc);
        stmc_by_id.insert(12, mismatched_stmc);

        let mut base_model = SonaV5ModelF64::default();
        set_strip_unity_passthrough(&mut base_model.strips[0]);
        let compiled = manifest.base.compile_clamp_descriptors().unwrap();
        base_model.controls = compiled.iter().map(|d| d.to_wire()).collect();
        let mut dnam_bin = encode_v5_model_to_dnam_bin(&base_model, Tier::Ultra).unwrap();

        let eval_dry = &dry_mono[..4_096];
        let g_star_before = measure_vm_rms_gain(&dnam_bin, eval_dry, 0.0);

        let out = solve_stage_c_knobs(
            &manifest,
            &mut dnam_bin,
            &stmc_by_id,
            &dry_lr,
            active_sweep_frames,
            false,
        )
        .expect("solve_stage_c_knobs full-span MODE_A_SWEEP");

        let g_lo = measure_vm_rms_gain(&dnam_bin, eval_dry, -1.0);
        let g_center = measure_vm_rms_gain(&dnam_bin, eval_dry, 0.0);
        let g_hi = measure_vm_rms_gain(&dnam_bin, eval_dry, 1.0);

        // 0-ULP StarCenter lock (`AFARS(s_0, u_0) === 0`) while recovering upper-half `+1.0` boost
        // (`~1.75x`) strictly beyond the `4,096`-frame stationary prefix.
        assert!(
            (g_center - g_star_before).abs() < 1.0e-6,
            "StarCenter gain shifted: before={g_star_before:.6}, after={g_center:.6}"
        );
        assert!(
            (g_lo - 1.0).abs() < 0.18,
            "Lower sweep half u=-1.0 should stay near unity (1.0), got {g_lo:.4}"
        );
        assert!(
            g_hi > 1.45,
            "Upper sweep half u=+1.0 must recover boost beyond 4,096-frame prefix, got {g_hi:.4}"
        );

        // Verify mismatched-INPC dry stem was excluded and packed `W_s x 7,104 B` `"GRAS"` verified.
        assert!(!out.gras_chunks_by_id.contains_key(&12));
        let star_gras_raw = out.gras_chunks_by_id.get(&10).expect("star GRAS chunk");
        let sweep_gras_raw = out.gras_chunks_by_id.get(&11).expect("sweep GRAS chunk");
        assert_eq!(star_gras_raw.len(), GRAS_WIRE_BYTES);
        assert!(
            sweep_gras_raw.len() >= GRAS_WIRE_BYTES
                && sweep_gras_raw.len().is_multiple_of(GRAS_WIRE_BYTES)
        );
        let star_gras = verify_proj_gras_chunk(star_gras_raw).expect("valid star GRAS");
        let sweep_gras_slice =
            verify_proj_gras_slice(sweep_gras_raw).expect("valid sweep GRAS slice");
        assert_ne!(star_gras.flags.get() & GRAS_FLAG_STAR_CENTER, 0);
        let max_th_energy = sweep_gras_slice
            .iter()
            .map(|sweep_gras| {
                assert_eq!(
                    sweep_gras.flags.get() & (GRAS_FLAG_ENABLED | GRAS_FLAG_MODE_A_SWEEP),
                    GRAS_FLAG_ENABLED | GRAS_FLAG_MODE_A_SWEEP
                );
                let nc = usize::from(sweep_gras.num_coords);
                for i in 0..nc {
                    let h_ii = sweep_gras.hess_diag[i].get();
                    assert!(
                        h_ii.is_finite() && h_ii >= 0.0,
                        "Sweep GRAS diagonal H[{i}]={h_ii}"
                    );
                }
                sweep_gras.theta_hat_delta[..nc]
                    .iter()
                    .map(|v| v.get().powi(2))
                    .sum::<f64>()
            })
            .fold(0.0_f64, f64::max);
        assert!(
            max_th_energy > 1.0e-3,
            "Sweep GRAS slice must carry non-zero solved delta, got max_th_energy={max_th_energy}"
        );

        // Mute sweep via `< 10 ms` zero-WAV AFARS GRAS re-solve, then re-enable from neutral bus.
        let max_resolve_ms = if cfg!(debug_assertions) { 50.0 } else { 10.0 };
        let mut mute_ms = f64::INFINITY;
        let mut muted_pair = None;
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            let res = resolve_proj_gras_zero_wav(
                &[
                    (star_gras_raw.as_slice(), true, 1.0),
                    (sweep_gras_raw.as_slice(), false, 1.0),
                ],
                &dnam_bin,
                &AfarsAssemblyConfig::default(),
            )
            .expect("mute sweep zero-WAV");
            mute_ms = mute_ms.min(t0.elapsed().as_secs_f64() * 1_000.0);
            muted_pair = Some(res);
        }
        let (muted_dbin, muted_res) = muted_pair.unwrap();
        assert!(
            mute_ms < max_resolve_ms,
            "zero-WAV mute exceeded {max_resolve_ms} ms: {mute_ms:.2} ms"
        );
        assert!(muted_res.bibo_report.vm_report.is_bibo_safe);
        let g_hi_muted = measure_vm_rms_gain(&muted_dbin, eval_dry, 1.0);
        assert!(
            (g_hi_muted - 1.0).abs() < 0.01,
            "muting all non-center stems must clamp +1.0 back to StarCenter, got {g_hi_muted:.4}"
        );

        let mut cleared_dbin = muted_dbin;
        clear_dnam_bin_control_bus_state(&mut cleared_dbin).unwrap();
        let mut reenable_ms = f64::INFINITY;
        let mut reenabled_pair = None;
        for _ in 0..3 {
            let t1 = std::time::Instant::now();
            let res = resolve_proj_gras_zero_wav(
                &[
                    (star_gras_raw.as_slice(), true, 1.0),
                    (sweep_gras_raw.as_slice(), true, 1.0),
                ],
                &cleared_dbin,
                &AfarsAssemblyConfig::default(),
            )
            .expect("re-enable sweep zero-WAV");
            reenable_ms = reenable_ms.min(t1.elapsed().as_secs_f64() * 1_000.0);
            reenabled_pair = Some(res);
        }
        let (reenabled_dbin, reenabled_res) = reenabled_pair.unwrap();
        assert!(
            reenable_ms < max_resolve_ms,
            "zero-WAV re-enable exceeded {max_resolve_ms} ms: {reenable_ms:.2} ms"
        );
        assert!(reenabled_res.bibo_report.vm_report.is_bibo_safe);
        assert_eq!(
            reenabled_res.num_active_settings,
            1 + sweep_gras_slice.len()
        );
        let g_hi_reenabled = measure_vm_rms_gain(&reenabled_dbin, eval_dry, 1.0);
        assert!(
            g_hi_reenabled > 1.35,
            "re-enabling sweep via zero-WAV AFARS GRAS must restore +1.0 boost, got {g_hi_reenabled:.4}"
        );
    }
}
