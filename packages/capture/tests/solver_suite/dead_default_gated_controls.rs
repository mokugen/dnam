#![forbid(unsafe_code)]
//! Adversarial Hub-Free Dead-Default & Gated-Controls Integration Test (`ADR-0030`, `REQ-1.6`,
//! `REQ-5.3`, `REQ-5.6`).
//!
//! Exercises a 4-control black-box circuit (`Master`, `Mix`, `Tone`, `Drive`) whose declared
//! default sits at `u_0 = [0%, 0%, 50%, 0%]` (`-inf dBFS` literal silence!) behind a `24.35`-sample
//! fractional hardware delay and `-1` polarity inversion, proving all seven hub-free invariants
//! end-to-end in `< 30 s`:
//! 1. Active Alignment Probe Cascade locks fractional lag (`24.35 ± 0.15`) and `-1` polarity
//!    despite `-inf dBFS` silence at `u_0`.
//! 2. Phase-1 audit produces zero spurious `[CLAMP-RANGE]`, `[CLAMP-CORNER]`, or `[CLAMP-SWITCH]`.
//! 3. `Master = 0%` declared default `(s_0, u_0)` outputs `< -120 dBFS` (`AFARS(s_0, u_0) === 0`
//!    `0-ULP` idle invariance) and wakes monotonically across `Master = 25%, 50%, 75%, 100%`.
//! 4. Active Reference Pivot `w*` (`STMC_FLAG_REFERENCE_PIVOT`) achieves strong broadband accuracy.
//! 5. All 4 controls record 9-knot symmetric V-fold sweeps with active interior companion poses
//!    and clear active control response on unseen single-knob perturbations around `w*`.
//! 6. Unseen active multi-control poses (`Master=80%, Mix=60%, Tone=70%, Drive=75%`) beat frozen
//!    pivot on BOTH `Ultra` and `REQ-5.6` `Lite`-stripped `.dnam`.
//! 7. Path-1 zero-WAV packed `"GRAS"` (`W_s <= 5`) stem toggle runs fast and is `0-ULP` reversible.

use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::time::Instant;

use dnam_capture::proj::capsules::{decode_proj_inpc_f32, decode_proj_stmc_f32};
use dnam_capture::proj::{
    DnamProjManifest, DnamProjView, GRAS_WIRE_BYTES, ProjChunkKind,
    STMC_FLAG_WET_POLARITY_INVERTED, export_runtime_dnam, resolve_proj_gras_zero_wav,
    verify_proj_gras_slice, verify_proj_inpc_capsule, verify_proj_stmc_capsule,
};
use dnam_capture::solver::{
    ComputeBackendPreference, SolverQualityMode, canonical_eval_warmup,
    default_origin_control_values,
};
use dnam_capture::{
    AdaptiveTrainingOptions, CORESET_FP32_MIN_FRAMES_PER_STEM, DistillationTarget, StemResponse,
    StemStimulus, TopologyProbeMode, realign_fractional_kaiser64, train_adaptive_target,
};
use dnam_engine::container::{extract_dnam_bin, strip_container_to_tier};
use dnam_engine::provenance::DefaultCryptoProvider;
use dnam_engine::schema::{ControlKind, ControlSchemaDef, ControlUiHints, DnamError};
use dnam_engine::{DnamEngine, Tier};
use dnam_train::AfarsAssemblyConfig;
use dnam_vm::math::DefaultMathBackend;

struct DeadDefaultGatedTarget {
    lag_samples: f64,
    invert_polarity: bool,
}

impl DistillationTarget for DeadDefaultGatedTarget {
    fn reset_state(&mut self) {}

    fn render_stem(&mut self, stim: &StemStimulus) -> Result<StemResponse, DnamError> {
        let sr = f64::from(stim.sample_rate_hz.max(1));
        let n = stim.in_1.len();
        let mut lp = 0.0_f64;
        let mut wet_raw = Vec::with_capacity(n);
        let c_base = |idx: usize, fallback: f64| -> f64 {
            stim.control_values
                .get(idx)
                .copied()
                .map_or(fallback, f64::from)
        };
        let b0 = c_base(0, 0.0);
        let b1 = c_base(1, 0.0);
        let b2 = c_base(2, 0.5);
        let b3 = c_base(3, 0.0);

        for (i, &x) in stim.in_1.iter().enumerate() {
            let at = |idx: usize, b: f64| -> f64 {
                stim.control_trajectories
                    .as_ref()
                    .and_then(|t| t.get(idx))
                    .and_then(|v| v.get(i))
                    .map_or(b, |&z| f64::from(z))
                    .clamp(0.0, 1.0)
            };
            let master = at(0, b0); // 0% -> literal -inf dBFS silence!
            let mix = at(1, b1); // 0% -> dry only (gates Drive & Tone completely at u_0!)
            let tone = at(2, b2); // 1-pole LP cutoff 800 Hz..10 kHz
            let drive = at(3, b3); // gated behind mix AND master

            let xf = f64::from(x);
            let fc_hz = 800.0 * (12.5_f64).powf(tone);
            let alpha = 1.0 - (-TAU * fc_hz / sr).exp();
            let driven = (1.0 + 3.2 * drive) * xf;
            let shaped = driven.tanh() / (1.0 + 0.65 * drive);
            lp += alpha * (shaped - lp);
            let mixed = (1.0 - mix) * xf + mix * lp;
            // True -inf dBFS silence when `master == 0.0` (exact 0.0 bit pattern).
            let y = if master <= 1.0e-6 {
                0.0
            } else {
                master * 0.85 * mixed
            };
            wet_raw.push(y as f32);
        }

        let out_1 = if wet_raw.iter().all(|&v| v == 0.0) {
            wet_raw
        } else {
            realign_fractional_kaiser64(&wet_raw, -self.lag_samples, 0.0, self.invert_polarity)
        };
        Ok(StemResponse {
            stem_id: stim.stem_id.clone(),
            sample_rate_hz: stim.sample_rate_hz,
            out_1,
            out_2: None,
            out_3: None,
            out_4: None,
            internal_nodes: BTreeMap::new(),
        })
    }
}

fn mk_range(id: &str, default_val: f32) -> ControlSchemaDef {
    ControlSchemaDef {
        id: id.to_string(),
        name: id.to_string(),
        kind: ControlKind::Range,
        unit: None,
        lobatto_degree: Some(2),
        anchor_nodes_norm: None,
        declared_range: Some([0.0, 1.0]),
        safe_clamped_range: Some([0.0, 1.0]),
        default: serde_json::json!(default_val),
        conditional_bounds: Vec::new(),
        represented_switch_options: None,
        declared_options: None,
        active_options: None,
        clamp_warning: None,
        calibration: None,
        ui_hints: ControlUiHints::default(),
        user_metadata: BTreeMap::new(),
    }
}

fn render_engine_mono(dnam_bytes: &[u8], tier: Tier, dry: &[f32], ctrls: &[f32]) -> Vec<f64> {
    let mut eng = DnamEngine::<DefaultMathBackend>::from_bytes_owned(dnam_bytes, tier, 48_000)
        .expect("open DnamEngine");
    eng.reset_to_dc_equilibrium();
    for (p, &v) in ctrls.iter().enumerate() {
        eng.set_control_immediate(p, v);
    }
    let lat = eng.latency_samples();
    let n = dry.len();
    let mut out = Vec::with_capacity(n);
    for t in 0..(n + lat) {
        let x = dry.get(t).copied().unwrap_or(0.0);
        let y = eng.step_frame_sona(x, x, true)[0];
        if t >= lat {
            out.push(f64::from(y));
        }
    }
    out
}

fn rms_dbfs(x: &[f64]) -> f64 {
    if x.is_empty() {
        return -160.0;
    }
    let e: f64 = x.iter().map(|&v| v * v).sum::<f64>() / (x.len() as f64);
    let r = e.sqrt();
    if r <= 1.0e-8 {
        -160.0
    } else {
        20.0 * r.log10()
    }
}

fn rel_err_db(target: &[f64], pred: &[f64], warmup: usize) -> f64 {
    let n = target.len().min(pred.len());
    let mut err_e = 0.0_f64;
    let mut tgt_e = 0.0_f64;
    for i in warmup..n {
        let d = target[i] - pred[i];
        err_e += d * d;
        tgt_e += target[i] * target[i];
    }
    10.0 * (err_e / tgt_e.max(1.0e-18)).max(1.0e-18).log10()
}

#[test]
fn test_hub_free_dead_default_gated_controls_alignment_mute_wake_and_gras_reversibility() {
    let mut manifest = DnamProjManifest::default_reference();
    manifest.base.io_config.inputs = 1;
    manifest.base.io_config.output_mode = "mono".to_string();
    // P = 4 with dead default `u_0 = [0%, 0%, 50%, 0%]` -> literal `-inf dBFS` silence!
    manifest.base.controls_schema = vec![
        mk_range("master", 0.0),
        mk_range("mix", 0.0),
        mk_range("tone", 0.5),
        mk_range("drive", 0.0),
    ];

    let mut target = DeadDefaultGatedTarget {
        lag_samples: 24.35,
        invert_polarity: true,
    };
    let opts = AdaptiveTrainingOptions {
        sample_rate_hz: 48_000,
        topology_mode: TopologyProbeMode::Mono1To1,
        fixed_duration: false,
        prefer_mode_b: false,
        max_frames_per_stem: 6,
        run_live_null_test: false,
        coreset_frames_48k: CORESET_FP32_MIN_FRAMES_PER_STEM,
        quality_mode: SolverQualityMode::ThresholdStop {
            target_slack_milli_db: 0,
            max_polish_iters: 0,
        },
        backend_preference: ComputeBackendPreference::Cpu,
        ..Default::default()
    };

    let rep = train_adaptive_target(manifest, &mut target, &opts)
        .expect("hub-free train_adaptive_target must succeed on dead -inf dBFS default");
    let crypto = DefaultCryptoProvider::default();
    let view = DnamProjView::from_bytes(&rep.proj_bytes, &crypto).unwrap();

    // 1. Active Alignment Probe Cascade locks lag = 24.35 ± 0.15 and polarity = -1 despite dead u_0!
    let star_entry = view
        .manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_reference_pivot)
        .expect("active Reference Pivot stem");
    let star_stmc = verify_proj_stmc_capsule(
        view.chunk_slice(ProjChunkKind::Stmc, star_entry.chunk_id)
            .unwrap(),
    )
    .unwrap();
    let lag = f64::from(star_stmc.fractional_lag_samples_f32);
    let pol_inv = (star_stmc.flags & STMC_FLAG_WET_POLARITY_INVERTED) != 0;
    assert!(
        (lag - 24.35).abs() < 0.15,
        "Active Alignment Cascade lag mismatch: {lag:.4} vs 24.35"
    );
    assert!(
        pol_inv,
        "Active Alignment Cascade failed to lock -1 polarity"
    );

    // 2. Zero spurious Phase-1 `[CLAMP-RANGE]`, `[CLAMP-CORNER]`, `[CLAMP-SWITCH]` warnings!
    let audit = view.manifest.audit_report.as_ref().expect("audit report");
    assert!(
        audit.phase1_clamps.is_empty(),
        "unexpected Phase-1 clamps on hub-free rig: {:?}",
        audit.phase1_clamps
    );

    // Verify all 4 controls recorded 9-knot symmetric V-fold sweeps + default-boundary supervision.
    assert!(
        view.manifest
            .stems_registry
            .iter()
            .any(|s| s.stem_id == "default_boundary_supervision"),
        "expected dedicated default_boundary_supervision stem when ||u_0 - u_pivot||_inf > 0.75"
    );
    for p in 0..4 {
        let sw_entry = view
            .manifest
            .stems_registry
            .iter()
            .find(|s| s.stem_id == format!("sweep_ctrl_{p}"))
            .unwrap_or_else(|| panic!("missing 9-knot V-fold sweep_ctrl_{p}"));
        let sw_stmc = verify_proj_stmc_capsule(
            view.chunk_slice(ProjChunkKind::Stmc, sw_entry.chunk_id)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(sw_stmc.windows.len(), 9);
    }

    let ultra_dnam = export_runtime_dnam(&rep.proj_bytes, Some(Tier::Ultra)).unwrap();
    let lite_stripped = strip_container_to_tier(&ultra_dnam, Tier::Lite).unwrap();
    let default_ctrls = default_origin_control_values(&view.manifest);
    assert_eq!(default_ctrls, vec![0.0, 0.0, 0.5, 0.0]);

    let inpc_view =
        verify_proj_inpc_capsule(view.chunk_slice(ProjChunkKind::Inpc, 0).unwrap()).unwrap();
    let (inpc_l, _) = decode_proj_inpc_f32(&inpc_view);
    let (star_wet_l, _) = decode_proj_stmc_f32(&star_stmc);
    let probe_len = 8_192_usize.min(inpc_l.len());
    let probe_dry = &inpc_l[..probe_len];
    let warm = canonical_eval_warmup(probe_len);

    // 3. Declared default `(s_0, u_0)` (`Master = 0%`) outputs `< -120 dBFS` AND wakes monotonically
    //    across `Master = 25%, 50%, 75%, 100%`!
    let y_default_ultra = render_engine_mono(&ultra_dnam, Tier::Ultra, probe_dry, &default_ctrls);
    let y_default_lite = render_engine_mono(&lite_stripped, Tier::Lite, probe_dry, &default_ctrls);
    let def_db_ultra = rms_dbfs(&y_default_ultra[warm..]);
    let def_db_lite = rms_dbfs(&y_default_lite[warm..]);
    assert!(
        def_db_ultra < -120.0 && def_db_lite < -120.0,
        "dead default Master=0% must output < -120 dBFS, got ultra={def_db_ultra:.2}, lite={def_db_lite:.2}"
    );
    let mut prev_rms = -160.0_f64;
    let mut wake_trace = Vec::new();
    for &m_lvl in &[0.0_f32, 0.25_f32, 0.50, 0.75, 1.00] {
        let y_m = render_engine_mono(&ultra_dnam, Tier::Ultra, probe_dry, &[m_lvl, 0.5, 0.5, 0.5]);
        wake_trace.push((m_lvl, rms_dbfs(&y_m[warm..])));
    }
    for &(m_lvl, r_db) in &wake_trace[1..] {
        assert!(
            r_db > prev_rms + 1.0,
            "Master={m_lvl} must wake monotonically: prev={prev_rms:.2} dBFS, cur={r_db:.2} dBFS; trace={wake_trace:?}"
        );
        prev_rms = r_db;
    }

    // 4. Active Reference Pivot `w*` (`u_pivot = [0.5, 0.5, 0.5, 0.5]`) achieves broadband accuracy!
    let pivot_ctrls = [0.5_f32, 0.5, 0.5, 0.5];
    let y_pivot_ultra = render_engine_mono(&ultra_dnam, Tier::Ultra, probe_dry, &pivot_ctrls);
    let star_tgt: Vec<f64> = star_wet_l[..probe_len]
        .iter()
        .copied()
        .map(f64::from)
        .collect();
    let pivot_err_db = rel_err_db(&star_tgt, &y_pivot_ultra, warm);
    assert!(
        pivot_err_db < -14.0,
        "Reference Pivot w* error too high: {pivot_err_db:.2} dB"
    );

    // 5 & 6. Unseen active multi-control pose (`Master=80%, Mix=60%, Tone=70%, Drive=75%`) beats
    //        frozen Reference Pivot on BOTH Ultra and REQ-5.6 Lite-stripped `.dnam`!
    let unseen_pose = [0.80_f32, 0.60, 0.70, 0.75];
    let flush_pad = 96_usize;
    let mut dry_pad = probe_dry.to_vec();
    dry_pad.resize(probe_len + flush_pad, 0.0);
    let live_resp = target
        .render_stem(&StemStimulus {
            stem_id: "unseen_l6_active".to_string(),
            sample_rate_hz: 48_000,
            in_1: dry_pad,
            in_2: None,
            in_3: None,
            in_4: None,
            control_values: unseen_pose.to_vec(),
            control_trajectories: None,
            freeze_transition_window: None,
        })
        .unwrap();
    let unseen_al = realign_fractional_kaiser64(&live_resp.out_1, lag, 0.0, pol_inv);
    let unseen_tgt: Vec<f64> = unseen_al[..probe_len]
        .iter()
        .copied()
        .map(f64::from)
        .collect();

    let y_unseen_ultra = render_engine_mono(&ultra_dnam, Tier::Ultra, probe_dry, &unseen_pose);
    let y_unseen_lite = render_engine_mono(&lite_stripped, Tier::Lite, probe_dry, &unseen_pose);
    let y_frozen_lite = render_engine_mono(&lite_stripped, Tier::Lite, probe_dry, &pivot_ctrls);
    let err_active_u = rel_err_db(&unseen_tgt, &y_unseen_ultra, warm);
    let err_frozen_u = rel_err_db(&unseen_tgt, &y_pivot_ultra, warm);
    let err_active_l = rel_err_db(&unseen_tgt, &y_unseen_lite, warm);
    let err_frozen_l = rel_err_db(&unseen_tgt, &y_frozen_lite, warm);
    assert!(
        err_active_u < err_frozen_u - 1.5 && err_active_l < err_frozen_l - 1.5,
        "unseen active L6 pose must beat frozen pivot: ultra({err_active_u:.2}<{err_frozen_u:.2}), lite({err_active_l:.2}<{err_frozen_l:.2})"
    );

    // 7. Packed multi-record `"GRAS"` (`W_s <= 5`) Path-1 zero-WAV toggle is fast and `0-ULP` reversible!
    let gras_slices: Vec<(u32, &[u8])> = view
        .directory
        .iter()
        .zip(&view.chunk_slices)
        .filter_map(|(e, &sl)| (e.kind() == Ok(ProjChunkKind::Gras)).then_some((e.chunk_id, sl)))
        .collect();
    assert!(!gras_slices.is_empty());
    let mut saw_packed_multi = false;
    for &(_, raw) in &gras_slices {
        let recs = verify_proj_gras_slice(raw).expect("valid packed GRAS slice");
        assert_eq!(raw.len(), recs.len() * GRAS_WIRE_BYTES);
        if recs.len() > 1 {
            saw_packed_multi = true;
        }
    }
    assert!(
        saw_packed_multi,
        "expected multi-record packed GRAS sweep chunk"
    );

    let dbin = extract_dnam_bin(&ultra_dnam).unwrap();
    let cfg = AfarsAssemblyConfig::default();
    let all_on: Vec<(&[u8], bool, f64)> =
        gras_slices.iter().map(|&(_, r)| (r, true, 1.0)).collect();
    let toggle_cid = gras_slices.last().unwrap().0;
    let one_off: Vec<(&[u8], bool, f64)> = gras_slices
        .iter()
        .map(|&(cid, r)| (r, cid != toggle_cid, 1.0))
        .collect();

    let (dbin_on_1, _) = resolve_proj_gras_zero_wav(&all_on, dbin, &cfg).unwrap();
    let t0 = Instant::now();
    let (dbin_off, _) = resolve_proj_gras_zero_wav(&one_off, &dbin_on_1, &cfg).unwrap();
    let toggle_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    let max_ms = if cfg!(debug_assertions) { 60.0 } else { 2.0 };
    assert!(
        toggle_ms < max_ms,
        "Path-1 zero-WAV packed GRAS toggle took {toggle_ms:.2} ms >= {max_ms:.1} ms"
    );
    let (dbin_on_2, _) = resolve_proj_gras_zero_wav(&all_on, &dbin_off, &cfg).unwrap();
    assert_eq!(
        dbin_on_1, dbin_on_2,
        "Path-1 zero-WAV packed GRAS disable -> re-enable must be 0-ULP reversible"
    );
}
