#![forbid(unsafe_code)]
//! Stage A (`Physics Probe` & Universal Anchor-Stem Lifting, `solver::stage_a_probe`).
//!
//! Delegates `< 0.5 ms` `Op-P` quadrature probing, `< 5 ms` ERB Vector Fitting (`L_modal` +
//! `T_dense` + `T_sparse_ER`), and `Op-T` comb delay / Quad-LFO seeding onto `dnam_train`,
//! encoding a validated `SONA v5.0` `.dnam-bin` payload (`ref[train.pipeline.physics-probe]`).

use dnam_engine::schema::DnamError;
use dnam_train::{
    ErbVectorFitConfig, SonaV5ModelF64, decode_dnam_bin_to_v5_model, encode_v5_model_to_dnam_bin,
    run_cpu_op_p_probe, run_phase2_rail_burst, seed_ssm_lfo_and_shimmer,
    seed_v5_acoustic_and_temporal_from_audio,
};
use dnam_vm::Tier;
use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT, DnamBinView};
use zerocopy::FromBytes;
use zerocopy::byteorder::little_endian::F32;

use crate::proj::schema::DnamProjManifest;
use crate::proj::verify_dnam_bin_zero_dc;

/// 100% data-driven scalar physics hint extracted strictly from audio measurements and
/// `extracted_physics` (`REQ-1.6`, `REQ-1.9`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Pass1PhysicsHint {
    /// Confirmed time-invariant (`Schoukens–Pintelon` `Law 0.A` passed with `bla_mag_33_db`).
    pub confirmed_time_invariant: bool,
    /// Estimated reverb decay `RT60` in seconds.
    pub rt60_s: Option<f64>,
    /// Detected dominant echo/delay time in milliseconds.
    pub delay_ms: Option<f64>,
    /// Estimated total harmonic distortion ratio.
    pub thd_ratio: Option<f64>,
    /// Even-vs-odd harmonic asymmetry in `[-1.0, 1.0]`.
    pub even_odd_asymmetry: Option<f64>,
    /// Primary LFO modulation rate in Hz.
    pub modulation_rate_hz: Option<f64>,
    /// Up to 4 detected LFO modulation frequencies in Hz.
    pub lfo_freqs_hz: [f64; 4],
    /// Measured repeatability noise floor in dB.
    pub noise_floor_db: Option<f64>,
    /// Whether stereo decorrelation/width was detected.
    pub has_stereo_width: Option<bool>,
}

/// Stage A precomputed physics seed handed directly to Stage B without repeating Pass-1 probing.
#[derive(Debug, Clone)]
pub struct StageAPhysicsSeed {
    /// Seeded `SONA v5.0` model (`L_modal`, `T_dense`, `T_sparse_ER`, `pooled_p`, `Op-T`).
    pub model: SonaV5ModelF64,
    /// Extracted data-driven scalar physics hint.
    pub hint: Pass1PhysicsHint,
    /// Count of active `L_modal` biquad resonators seeded (`0..=32`).
    pub active_l_modal_count: usize,
}

/// Configuration for Stage A physics probing & anchor seeding (`ref[train.pipeline.physics-probe]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageAConfig {
    /// Preserve an already-populated `SONA v5.0` `.dnam-bin` physical backbone (`true` for
    /// white-box oracles or Path-1 incremental vault edits; `false` to seed fresh physical priors).
    pub preserve_existing_backbone: bool,
    /// Number of coordinate Variable-Projection refinement passes (`1..=2`).
    pub vp_gn_steps: usize,
}

impl Default for StageAConfig {
    fn default() -> Self {
        Self {
            preserve_existing_backbone: true,
            vp_gn_steps: 2,
        }
    }
}

/// Telemetry emitted by [`run_stage_a_physics_probe`] (`ref[train.pipeline.physics-probe]`).
#[derive(Debug, Clone, PartialEq)]
pub struct StageAReport {
    /// Wall-clock Stage A execution time in milliseconds.
    pub elapsed_ms: f32,
    /// True if an existing non-trivial `SONA v5.0` backbone was preserved rather than re-synthesized.
    pub preserved_backbone: bool,
    /// Spectral low/mid energy transition balance estimate in Hz (`80..260 Hz`).
    pub crossover_hz: f32,
    /// Energy of the lifted `T_dense` early FIR impulse response.
    pub early_fir_energy: f64,
    /// Number of lifted active `L_modal` biquad resonators (`0..=32`).
    pub kautz_poles_lifted: usize,
    /// Optional Phase-2 `[CLAMP-RAIL]` prescription emitted if corner drive saturated.
    pub phase2_rail_warning: Option<String>,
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

/// Returns `true` if `dnam_bin` parses as a validated `SONA v5.0` `.dnam-bin` with non-default
/// learned backbone parameters (distinct from zero buffers or resting identity templates).
#[must_use]
pub fn has_populated_v3_backbone(dnam_bin: &[u8]) -> bool {
    let Ok(view) = DnamBinView::parse(dnam_bin) else {
        return false;
    };
    let a0 = view.arena0;
    let strip_active = a0.strip_0.w_ro_lr_f32[0]
        .iter()
        .chain(&a0.strip_0.w_ro_lr_f32[1])
        .any(|w| w.get().abs() > 1.0e-6)
        || a0.strip_0.stages_s.iter().any(|s| {
            s.drive_fp16
                .iter()
                .any(|w| w.get() != 0 && w.get() != 0x3C00)
                || s.g_even_fp16.iter().any(|w| w.get() != 0)
                || s.wf_mix_fp16.iter().any(|w| w.get() != 0)
        })
        || a0.strip_0.stages_l.iter().any(|l| {
            l.c_lp_fp16.iter().any(|w| w.get() != 0) || l.c_bp_fp16.iter().any(|w| w.get() != 0)
        });
    let fir_active = a0.t_dense_lite.fir_l.iter().any(|w| w.get().abs() > 1.0e-6)
        || a0.t_dense_lite.fir_r.iter().any(|w| w.get().abs() > 1.0e-6);
    let modal_active = a0.l_modal_lite.iter().any(|q| {
        q.w_lp_l.iter().any(|w| w.get().abs() > 1.0e-6)
            || q.w_lp_r.iter().any(|w| w.get().abs() > 1.0e-6)
            || q.w_bp_l.iter().any(|w| w.get().abs() > 1.0e-6)
            || q.w_bp_r.iter().any(|w| w.get().abs() > 1.0e-6)
    });
    let sparse_active = a0
        .t_sparse_er_lite
        .gain_l_f32
        .iter()
        .chain(&a0.t_sparse_er_lite.gain_r_f32)
        .any(|w| w.get().abs() > 1.0e-6);
    let transport_active = a0.transport_lite.g_loop.get().abs() > 1.0e-6
        || a0
            .transport_lite
            .wet_tap_l_fp16
            .iter()
            .chain(&a0.transport_lite.wet_tap_r_fp16)
            .any(|w| w.get() != 0);
    let g_di_active = a0
        .meta_and_pooled_pq
        .g_di_lr
        .iter()
        .any(|w| w.get().abs() > 1.0e-6);
    strip_active || fir_active || modal_active || sparse_active || transport_active || g_di_active
}

fn estimate_crossover_hz(spectral_summary_4096: Option<&[u8; 4_096]>) -> f32 {
    let Some(spec) = spectral_summary_4096 else {
        return 140.0;
    };
    let Ok(words) = <[F32]>::ref_from_bytes(spec) else {
        return 140.0;
    };
    if words.len() < 32 {
        return 140.0;
    }
    let bin_hz = 48_000.0_f64 / 4_096.0;
    let mut sub_e = 0.0_f64;
    let mut mid_e = 0.0_f64;
    for b in 2..64usize {
        let m = f64::from(words[b / 2].get());
        let f_hz = (b as f64) * bin_hz;
        if f_hz < 180.0 {
            sub_e += m * m;
        } else {
            mid_e += m * m;
        }
    }
    let ratio = (sub_e / (sub_e + mid_e + 1.0e-12)).clamp(0.0, 1.0);
    (95.0 + 130.0 * ratio as f32).clamp(80.0, 260.0)
}

fn check_rail_warning(dnam_bin: &[u8], ctx: &str) -> Option<String> {
    match run_phase2_rail_burst(dnam_bin, Tier::Lite, 48_000.0, 1.0) {
        Ok(rail) if rail.flagged => Some(format!(
            "[CLAMP-RAIL] corner drive saturated ({ctx}); scale {:.3}",
            rail.safe_scale
        )),
        Err(err) => Some(format!("[CLAMP-RAIL] probe burst failed ({ctx}): {err}")),
        Ok(_) => None,
    }
}

pub(crate) fn encode_v5_with_preserved_controls(
    model: &mut SonaV5ModelF64,
    prev_dbin: &[u8],
    mono_out: bool,
    dual_in: bool,
) -> Result<Vec<u8>, DnamError> {
    if let Ok(prev) = decode_dnam_bin_to_v5_model(prev_dbin) {
        if model.controls.is_empty() && !prev.controls.is_empty() {
            model.controls = prev.controls;
        }
        if model.tsyn.is_empty() && !prev.tsyn.is_empty() {
            model.tsyn = prev.tsyn;
        }
        if (model.control_bus.flags & dnam_vm::bin::CTRL_BUS_V5_FLAG_ACTIVE) == 0
            && (prev.control_bus.flags & dnam_vm::bin::CTRL_BUS_V5_FLAG_ACTIVE) != 0
        {
            model.control_bus = prev.control_bus;
        }
        let model_trims_default = model
            .tier_gain_trim
            .iter()
            .all(|&v| (v - 1.0).abs() < 1.0e-12);
        if model_trims_default
            && prev
                .tier_gain_trim
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
        {
            model.tier_gain_trim = prev.tier_gain_trim;
        }
    }
    let prev_stereo = DnamBinView::parse(prev_dbin)
        .ok()
        .map(|v| (v.header.flags.get() & DNBN_FLAG_STEREO_OUT) != 0);
    let stereo_out = prev_stereo.unwrap_or(!mono_out);
    let mut flags = 0_u16;
    if stereo_out {
        flags |= DNBN_FLAG_STEREO_OUT;
    }
    if !dual_in && !stereo_out {
        flags |= DNBN_FLAG_SINGLE_INPUT;
    }
    model.header_flags = flags;
    encode_v5_model_to_dnam_bin(model, Tier::Ultra).map_err(map_stage_err)
}

/// Builds a 100% data-driven [`Pass1PhysicsHint`] strictly from numeric scalar descriptors on
/// `manifest.stems_registry` (`extracted_physics` and `user_metadata["phys_*"]`) without any
/// device, brand, or control-name heuristics (`REQ-1.6`, `REQ-1.9`).
#[must_use]
pub fn pass1_hint_from_manifest(manifest: &DnamProjManifest) -> Pass1PhysicsHint {
    let mut hint = Pass1PhysicsHint {
        has_stereo_width: Some(manifest.base.io_config.output_mode != "mono"),
        ..Pass1PhysicsHint::default()
    };
    let stem_opt = manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_star_center)
        .or_else(|| manifest.stems_registry.iter().find(|s| s.enabled));
    let Some(stem) = stem_opt else {
        return hint;
    };
    let has_schoukens = stem
        .extracted_physics
        .as_ref()
        .is_some_and(|ep| ep.bla_mag_33_db.len() == 33);
    let schoukens_ltv = stem
        .extracted_physics
        .as_ref()
        .is_some_and(|ep| ep.law0a_ltv_flag);
    if let Some(ref ep) = stem.extracted_physics {
        hint.confirmed_time_invariant = has_schoukens && !ep.law0a_ltv_flag;
        if let Some(&d) = ep.delays_ms.iter().find(|&&v| v.is_finite() && v > 0.0) {
            hint.delay_ms = Some(f64::from(d));
            if let Some(&g) = ep
                .decay_gains_lin
                .iter()
                .find(|&&v| v.is_finite() && v > 1.0e-4 && v < 0.9999)
            {
                let rt60 = -3.0 * (f64::from(d) * 1.0e-3) / f64::from(g).log10();
                if rt60.is_finite() && rt60 > 0.0 {
                    hint.rt60_s = Some(rt60);
                }
            }
        }
        if !has_schoukens || ep.law0a_ltv_flag {
            let mut slot = 0usize;
            for &r in &ep.lfo_freqs_hz {
                let rf = f64::from(r);
                if rf.is_finite() && rf > 0.0 && slot < 4 {
                    hint.lfo_freqs_hz[slot] = rf;
                    slot += 1;
                }
            }
            if hint.lfo_freqs_hz[0] > 0.0 {
                hint.modulation_rate_hz = Some(hint.lfo_freqs_hz[0]);
            }
        }
        if ep.edc_t60_s.is_finite() {
            if ep.edc_t60_s > 0.0 {
                hint.rt60_s = Some(f64::from(ep.edc_t60_s));
            } else if has_schoukens {
                hint.rt60_s = None;
            }
        }
        if ep.bla_mag_33_db.len() == 33 {
            let even_amp = if ep.even_dist_ratio_db.is_finite() {
                10.0_f64.powf(f64::from(ep.even_dist_ratio_db) / 20.0)
            } else {
                0.0
            };
            let odd_amp = if ep.odd_dist_ratio_db.is_finite() {
                10.0_f64.powf(f64::from(ep.odd_dist_ratio_db) / 20.0)
            } else {
                0.0
            };
            let thd = even_amp.hypot(odd_amp);
            if thd.is_finite() {
                hint.thd_ratio = Some(thd);
            }
            let sum_eo = even_amp + odd_amp;
            hint.even_odd_asymmetry = Some(if sum_eo > 1.0e-9 {
                ((even_amp - odd_amp) / sum_eo).clamp(-1.0, 1.0)
            } else {
                0.0
            });
        }
        if !ep.noise_var_33_lin.is_empty() {
            let total_var: f64 = ep
                .noise_var_33_lin
                .iter()
                .filter(|v| v.is_finite() && **v >= 0.0)
                .map(|&v| f64::from(v))
                .sum();
            hint.noise_floor_db = Some((10.0 * total_var.max(1.0e-18).log10()).clamp(-140.0, 0.0));
        }
        if ep.law0a_ltv_flag && hint.modulation_rate_hz.is_none() {
            hint.modulation_rate_hz = Some(1.0);
        }
    }
    let read_f64 = |key: &str| stem.user_metadata.get(key).and_then(|v| v.as_f64());
    if let Some(v) = read_f64("phys_rt60_s") {
        hint.rt60_s = Some(v);
    } else if !has_schoukens
        && let Some(v_ms) = read_f64("phys_rt60_ms").filter(|v| v.is_finite() && *v > 0.0)
    {
        hint.rt60_s = Some(v_ms * 1.0e-3);
    }
    if let Some(v) = read_f64("phys_delay_ms") {
        hint.delay_ms = Some(v);
    } else if let Some(v) = read_f64("phys_short_delay_ms").filter(|v| v.is_finite() && *v > 0.0) {
        hint.delay_ms = Some(v);
    }
    let odd_harm = read_f64("phys_odd_harm").filter(|v| v.is_finite());
    let even_harm = read_f64("phys_even_harm").filter(|v| v.is_finite());
    if let Some(v) = read_f64("phys_thd_ratio") {
        hint.thd_ratio = Some(v);
    } else if !has_schoukens && (odd_harm.is_some() || even_harm.is_some()) {
        let thd = odd_harm.unwrap_or(0.0).max(0.0) + even_harm.unwrap_or(0.0).max(0.0);
        hint.thd_ratio = Some(thd);
    }
    if let Some(v) = read_f64("phys_even_odd_asymmetry") {
        hint.even_odd_asymmetry = Some(v);
    } else if !has_schoukens && (odd_harm.is_some() || even_harm.is_some()) {
        let odd = odd_harm.unwrap_or(0.0).max(0.0);
        let even = even_harm.unwrap_or(0.0).max(0.0);
        let denom = odd.abs() + even.abs();
        hint.even_odd_asymmetry = Some(if denom > 1.0e-9 {
            ((even - odd) / denom).clamp(-1.0, 1.0)
        } else {
            0.0
        });
    }
    if let Some(v) = read_f64("phys_modulation_rate_hz") {
        hint.modulation_rate_hz = Some(v);
    } else if (!has_schoukens || schoukens_ltv)
        && let Some(v) = read_f64("phys_lfo_hz").filter(|v| v.is_finite() && *v > 0.0)
    {
        hint.modulation_rate_hz = Some(v);
    }
    if let Some(v) = read_f64("phys_noise_floor_db") {
        hint.noise_floor_db = Some(v);
    }
    if let Some(v) = stem
        .user_metadata
        .get("phys_has_stereo_width")
        .and_then(|v| v.as_bool())
    {
        hint.has_stereo_width = Some(v);
    } else if let Some(stereo_diff) = read_f64("phys_stereo_diff").filter(|v| v.is_finite()) {
        hint.has_stereo_width = Some(stereo_diff > 0.05);
    }
    hint
}

fn count_active_l_modal(model: &SonaV5ModelF64) -> usize {
    model
        .l_modal
        .iter()
        .filter(|b| {
            b.w_lp_l.abs() > 1.0e-7
                || b.w_lp_r.abs() > 1.0e-7
                || b.w_bp_l.abs() > 1.0e-7
                || b.w_bp_r.abs() > 1.0e-7
        })
        .count()
}

/// Runs Stage A (`Physics Probe` & Anchor Seeding) on `SONA v5.0` `.dnam-bin`, returning both
/// [`StageAReport`] and [`StageAPhysicsSeed`] for direct Stage B reuse
/// (`ref[train.pipeline.physics-probe]`).
pub fn run_stage_a_physics_probe_with_result(
    manifest: &DnamProjManifest,
    dnam_bin: &mut Vec<u8>,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
    spectral_summary_4096: Option<&[u8; 4_096]>,
    config: StageAConfig,
) -> (StageAReport, Option<StageAPhysicsSeed>) {
    let timer = now_ms_token();
    let mono_out = manifest.base.io_config.output_mode == "mono";
    let dual_in = manifest.base.io_config.inputs >= 2;
    let crossover_hz = estimate_crossover_hz(spectral_summary_4096);

    if config.preserve_existing_backbone && has_populated_v3_backbone(dnam_bin) {
        let model =
            decode_dnam_bin_to_v5_model(dnam_bin).unwrap_or_else(|_| SonaV5ModelF64::new(48_000.0));
        let fir_e: f64 = model.t_dense_l.iter().map(|&v| v * v).sum();
        let active_l_modal = count_active_l_modal(&model);
        let warn = check_rail_warning(dnam_bin, "preserved backbone");
        return (
            StageAReport {
                elapsed_ms: elapsed_ms_since(timer),
                preserved_backbone: true,
                crossover_hz,
                early_fir_energy: fir_e,
                kautz_poles_lifted: active_l_modal,
                phase2_rail_warning: warn,
            },
            None,
        );
    }

    let hint = pass1_hint_from_manifest(manifest);
    let n_fit = dry_lr.len().min(wet_lr.len());
    let mut model = SonaV5ModelF64::new(48_000.0);
    let mut active_l_modal = 0_usize;

    if n_fit >= 64 {
        let in_l: Vec<f64> = dry_lr[..n_fit].iter().map(|lr| f64::from(lr[0])).collect();
        let in_r: Vec<f64> = dry_lr[..n_fit]
            .iter()
            .map(|lr| f64::from(if dual_in || !mono_out { lr[1] } else { lr[0] }))
            .collect();
        let tgt_l: Vec<f64> = wet_lr[..n_fit].iter().map(|lr| f64::from(lr[0])).collect();
        let tgt_r: Vec<f64> = wet_lr[..n_fit]
            .iter()
            .map(|lr| f64::from(if mono_out { lr[0] } else { lr[1] }))
            .collect();

        let vf_cfg = ErbVectorFitConfig {
            core_os_delay_samples: 0.0,
            ..ErbVectorFitConfig::default()
        };
        if seed_v5_acoustic_and_temporal_from_audio(
            &mut model, &in_l, &in_r, &tgt_l, &tgt_r, &vf_cfg,
        )
        .is_ok()
        {
            active_l_modal = count_active_l_modal(&model);
        }
        let op_p = run_cpu_op_p_probe(&in_l, &tgt_l, 48_000.0);
        if op_p.recommend_op_p
            && op_p.estimated_f0_hz.is_finite()
            && op_p.estimated_f0_hz > 1.0
            && !hint.confirmed_time_invariant
        {
            model.pooled_p.phasor_freq_hz[0] = op_p.estimated_f0_hz.clamp(0.0, 20_000.0);
        }
        if !hint.confirmed_time_invariant {
            let lfo_seed = seed_ssm_lfo_and_shimmer(&in_l, &tgt_l, 48_000.0);
            if lfo_seed.lfo_freqs_hz[0] > 0.05 && model.pooled_p.phasor_freq_hz[0] == 0.0 {
                model.pooled_p.phasor_freq_hz[0] = lfo_seed.lfo_freqs_hz[0];
            }
        }
    } else {
        model.g_di_lr = [1.0, 1.0];
    }

    if let Ok(encoded) = encode_v5_with_preserved_controls(&mut model, dnam_bin, mono_out, dual_in)
    {
        *dnam_bin = encoded;
    }
    let _ = verify_dnam_bin_zero_dc(dnam_bin);
    let fir_e: f64 = model.t_dense_l.iter().map(|&v| v * v).sum();
    if active_l_modal == 0 {
        active_l_modal = count_active_l_modal(&model);
    }
    let warn = check_rail_warning(dnam_bin, "Stage A probe");

    let seed = StageAPhysicsSeed {
        model,
        hint,
        active_l_modal_count: active_l_modal,
    };
    (
        StageAReport {
            elapsed_ms: elapsed_ms_since(timer),
            preserved_backbone: false,
            crossover_hz,
            early_fir_energy: fir_e,
            kautz_poles_lifted: active_l_modal,
            phase2_rail_warning: warn,
        },
        Some(seed),
    )
}

/// Runs Stage A (`Physics Probe` & Anchor Seeding) on `SONA v5.0` `.dnam-bin` (`ref[train.pipeline.physics-probe]`).
pub fn run_stage_a_physics_probe(
    manifest: &DnamProjManifest,
    dnam_bin: &mut Vec<u8>,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
    spectral_summary_4096: Option<&[u8; 4_096]>,
    config: StageAConfig,
) -> StageAReport {
    run_stage_a_physics_probe_with_result(
        manifest,
        dnam_bin,
        dry_lr,
        wet_lr,
        spectral_summary_4096,
        config,
    )
    .0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proj::vault::initialize_backbone_dnam_bin_if_needed;

    #[test]
    fn test_stage_a_physics_probe_seeds_and_preserves_sona_v5_dnam_bin() {
        let blank = vec![0u8; 256];
        assert!(!has_populated_v3_backbone(&blank));

        let mut dnam_bin = initialize_backbone_dnam_bin_if_needed(None).expect("neutral dnam-bin");
        assert!(!has_populated_v3_backbone(&dnam_bin));

        let manifest = DnamProjManifest::default_reference();
        let n = 2_048usize;
        let dry: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let s = 0.25 * ((i as f32) * 0.08).sin() + 0.15 * ((i as f32) * 0.23).cos();
                [s, s * 0.8]
            })
            .collect();
        let wet: Vec<[f32; 2]> = dry.iter().map(|&[l, r]| [l * 0.9, r * 0.9]).collect();

        let rep = run_stage_a_physics_probe(
            &manifest,
            &mut dnam_bin,
            &dry,
            &wet,
            None,
            StageAConfig {
                preserve_existing_backbone: false,
                vp_gn_steps: 1,
            },
        );
        assert!(!rep.preserved_backbone);
        assert!(DnamBinView::parse(&dnam_bin).is_ok());
        assert!((80.0..=260.0).contains(&rep.crossover_hz));

        let mut model = decode_dnam_bin_to_v5_model(&dnam_bin).expect("decode");
        model.strips[0].stages_s[0].drive[0] = 2.0;
        dnam_bin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).expect("encode");
        assert!(has_populated_v3_backbone(&dnam_bin));

        let rep_pres = run_stage_a_physics_probe(
            &manifest,
            &mut dnam_bin,
            &dry,
            &wet,
            None,
            StageAConfig::default(),
        );
        assert!(rep_pres.preserved_backbone);
    }

    #[test]
    fn test_pass1_hint_from_manifest_consumes_schoukens_extracted_physics_fields() {
        let mut manifest = DnamProjManifest::default_reference();
        let mut stale_meta = std::collections::BTreeMap::new();
        stale_meta.insert("phys_odd_harm".to_string(), serde_json::json!(0.9));
        stale_meta.insert("phys_even_harm".to_string(), serde_json::json!(0.9));
        stale_meta.insert("phys_rt60_ms".to_string(), serde_json::json!(450.0));
        stale_meta.insert("phys_lfo_hz".to_string(), serde_json::json!(1.85));
        manifest
            .stems_registry
            .push(crate::proj::schema::StemRegistryEntry {
                stem_id: "star_center".to_string(),
                chunk_id: 0,
                enabled: true,
                is_star_center: true,
                controls_meta: Default::default(),
                provenance: crate::proj::schema::StemProvenance {
                    input_pcm_sha256: "0".repeat(64),
                    target_pcm_sha256: "0".repeat(64),
                    num_frames: 120_000,
                },
                user_metadata: stale_meta,
                extracted_physics: Some(crate::proj::schema::ExtractedPhysics {
                    bla_mag_33_db: vec![-3.0; 33],
                    even_dist_ratio_db: -20.0,
                    odd_dist_ratio_db: -40.0,
                    noise_var_33_lin: vec![1.0e-6 / 33.0; 33],
                    edc_t60_s: 1.45,
                    law0a_ltv_flag: true,
                    lfo_freqs_hz: vec![1.85],
                    coreset_regime_offsets: [0, 32_768, 73_568, 99_968, 120_000],
                    ..Default::default()
                }),
            });
        let hint = pass1_hint_from_manifest(&manifest);
        assert!(!hint.confirmed_time_invariant);
        assert!((hint.rt60_s.unwrap() - 1.45).abs() < 1.0e-5);
        assert!((hint.thd_ratio.unwrap() - 0.10_f64.hypot(0.01)).abs() < 1.0e-6);
        assert!(hint.even_odd_asymmetry.unwrap() > 0.8);
        assert!((hint.noise_floor_db.unwrap() + 60.0).abs() < 0.05);
        assert_eq!(hint.modulation_rate_hz, Some(1.85));

        let ep_mut = manifest.stems_registry[0]
            .extracted_physics
            .as_mut()
            .unwrap();
        ep_mut.edc_t60_s = 0.0;
        ep_mut.law0a_ltv_flag = false;
        let lti_hint = pass1_hint_from_manifest(&manifest);
        assert!(lti_hint.confirmed_time_invariant);
        assert!(lti_hint.rt60_s.is_none());
        assert!(lti_hint.modulation_rate_hz.is_none());
    }
}
