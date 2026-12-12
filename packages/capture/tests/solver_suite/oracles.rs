#![forbid(unsafe_code)]
//! Structural Isomorphism Oracles (`Oracle-01`, `Oracle-02`, `Oracle-03`) for the SONA v5.0
//! Constructive Strip Booster, Block-Triangular `STAT`, and `GRA(u)` Solver (`dnam_capture::solver`).
//!
//! Canonical References:
//! - `docs/specs/training/webgpu_and_varpro_solver.md` (`r[train.pipeline.*]`, `r[train.gram.*]`)
//! - `docs/specs/containers/project_container_format.md` (`r[container.proj.*]`)

#[path = "oracles/cp1_and_vault.rs"]
mod cp1_and_vault;

use std::collections::BTreeMap;

use dnam_capture::CORESET_FP32_FRAMES_PER_STEM;
use dnam_capture::metrics::UattEvaluator;
use dnam_capture::proj::{
    DnamProjManifest, PROJ_STAT_BYTES_ULTRA, StemProvenance, StmcTrajectoryWindow,
    VaultCaptureSpec, add_capture_with_options, build_dnam_proj_container_with_dnam_bin,
    build_proj_inpc_capsule, export_runtime_dnam,
};
use dnam_capture::solver::{
    SolverOptions, StageAConfig, Wide192Accum, compute_integrated_lufs, run_stage_a_physics_probe,
    solve_stage_b_backbone,
};
use dnam_capture::stimulus::encode_coreset_fp32;
use dnam_engine::container::{
    build_dnam_container_from_dnam_bin, extract_dnam_bin, strip_container_to_tier,
};
use dnam_engine::provenance::{
    apply_isometric_gauge_watermark, apply_sona_sign_gauge_watermark, extract_structural_hash_224d,
    structural_cosine_similarity,
};
use dnam_engine::schema::{ControlSchemaDef, DnamJsonHeader};
use dnam_engine::{DnamEngine, Tier};
use dnam_train::{
    GraParamsF64, SonaV5ModelF64, decode_dnam_bin_to_v5_model, encode_v5_model_to_dnam_bin,
};
use dnam_vm::bin::{
    ARENA_TIER_BYTES, Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire,
    Arena3UltraDeltaWire, DNBN_FLAG_STEREO_OUT, DnamBinBuildInput, DnamBinView, encode_dnam_bin,
};
use dnam_vm::math::DefaultMathBackend;
use sha2::{Digest, Sha256};
use zerocopy::FromBytes;

pub(super) fn clear_output_readout_weights(m: &mut SonaV5ModelF64) {
    m.g_di_lr = [0.0; 2];
    for strip in m.strips.iter_mut() {
        strip.w_ro_lr = [[0.0; 24]; 2];
    }
    *m.t_dense_l = [0.0; 128];
    *m.t_dense_r = [0.0; 128];
}

pub(super) fn pack_dnam_from_dbin(hdr: &DnamJsonHeader, dbin: &[u8]) -> Vec<u8> {
    let mut h = hdr.clone();
    build_dnam_container_from_dnam_bin(&mut h, dbin).unwrap()
}

fn reencode_dbin_with_arena(base_dbin: &[u8], arena_bytes: &[u8]) -> Vec<u8> {
    let view = DnamBinView::parse(base_dbin).unwrap();
    let retained_idx = view.retained_tier.index();
    let (a0, _) = Arena0LiteWire::ref_from_prefix(arena_bytes).unwrap();
    let a1 = (retained_idx >= 1).then(|| {
        Arena1FullDeltaWire::ref_from_prefix(&arena_bytes[ARENA_TIER_BYTES[0]..])
            .unwrap()
            .0
    });
    let a2 = (retained_idx >= 2).then(|| {
        Arena2ProDeltaWire::ref_from_prefix(&arena_bytes[ARENA_TIER_BYTES[1]..])
            .unwrap()
            .0
    });
    let a3 = (retained_idx >= 3).then(|| {
        Arena3UltraDeltaWire::ref_from_prefix(&arena_bytes[ARENA_TIER_BYTES[2]..])
            .unwrap()
            .0
    });
    encode_dnam_bin(&DnamBinBuildInput {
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
        arena0: a0,
        arena1: a1,
        arena2: a2,
        arena3: a3,
    })
    .unwrap()
}

pub(super) fn inject_controls_and_gra_into_dbin(
    base_dbin: &[u8],
    manifest: &DnamProjManifest,
    gra: &GraParamsF64,
) -> Vec<u8> {
    let mut model = decode_dnam_bin_to_v5_model(base_dbin).unwrap();
    let compiled = manifest.base.compile_clamp_descriptors().unwrap();
    model.controls = compiled.iter().map(|d| d.to_wire()).collect();
    *model.control_bus = gra.to_wire().unwrap();
    encode_v5_model_to_dnam_bin(&model, Tier::Ultra).unwrap()
}

pub(super) fn ctrl_meta(gain: f64, channel: &str) -> BTreeMap<String, serde_json::Value> {
    BTreeMap::from([
        ("gain".into(), serde_json::json!(gain)),
        ("channel".into(), serde_json::json!(channel)),
    ])
}

pub(super) fn make_range_ctrl(id: &str, lo: f32, hi: f32, def: f32) -> ControlSchemaDef {
    serde_json::from_value(serde_json::json!({
        "id": id, "name": id, "type": "range", "lobatto_degree": 2,
        "declared_range": [lo, hi], "safe_clamped_range": [lo, hi], "default": def
    }))
    .unwrap()
}

pub(super) fn make_switch_ctrl(id: &str, opts: &[&str], def_idx: usize) -> ControlSchemaDef {
    serde_json::from_value(serde_json::json!({
        "id": id, "name": id, "type": "switch",
        "declared_options": opts, "active_options": opts, "default": opts[def_idx]
    }))
    .unwrap()
}

pub(super) fn stmc_win(
    control_id: u16,
    ctrl_kind: u8,
    active_opt: u8,
    u_phys: f32,
) -> StmcTrajectoryWindow {
    StmcTrajectoryWindow {
        control_id,
        ctrl_kind,
        active_opt,
        u_phys,
        window_weight: 1.0,
        emr_velocity: 0.0,
    }
}

pub(super) fn pcm_sha256_hex(samples: &[f32]) -> String {
    let mut h = Sha256::new();
    for &s in samples {
        h.update((if s == 0.0 { 0.0_f32 } else { s }).to_le_bytes());
    }
    let digest: [u8; 32] = h.finalize().into();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub(super) fn make_vault_spec(
    stem_id: &str,
    is_star_center: bool,
    meta: BTreeMap<String, serde_json::Value>,
    dry: &[f32],
    wet_interleaved: &[f32],
    windows: Vec<StmcTrajectoryWindow>,
    optional_spcm: Option<Vec<u8>>,
) -> VaultCaptureSpec {
    let mut wet_padded = vec![0.0_f32; CORESET_FP32_FRAMES_PER_STEM * 2];
    let copy_len = wet_interleaved.len().min(wet_padded.len());
    wet_padded[..copy_len].copy_from_slice(&wet_interleaved[..copy_len]);
    VaultCaptureSpec {
        stem_id: stem_id.to_string(),
        is_star_center,
        enabled: true,
        is_stereo: true,
        controls_meta: meta,
        pad_gain_f32: 1.0,
        fractional_lag_samples_f32: 0.0,
        provenance: StemProvenance {
            input_pcm_sha256: pcm_sha256_hex(dry),
            target_pcm_sha256: pcm_sha256_hex(&wet_padded),
            num_frames: CORESET_FP32_FRAMES_PER_STEM as u64,
        },
        user_metadata: BTreeMap::new(),
        extracted_physics: None,
        windows,
        band_psd_summary_88: [0u8; 88],
        n_comb_bins: 32,
        spectral_summary_4096: [0u8; 4_096],
        wet_coreset_fp32: {
            let mut out = Vec::with_capacity(wet_padded.len() * 4);
            for &s in &wet_padded {
                out.extend_from_slice(&s.to_le_bytes());
            }
            out
        },
        optional_spcm,
    }
}

pub(super) fn synthesize_rich_coreset_dry(n: usize) -> Vec<f32> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    (0..n)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let noise = ((state >> 40) as f32 / ((1u64 << 24) as f32)) * 2.0 - 1.0;
            let t = (i as f32) / 48_000.0;
            let env = 0.25 + 0.65 * ((i as f32 * 0.0017).sin().abs());
            let tones = 0.45 * (std::f32::consts::TAU * 110.0 * t).sin()
                + 0.30 * (std::f32::consts::TAU * 440.0 * t).cos()
                + 0.20 * (std::f32::consts::TAU * 1_760.0 * t).sin();
            (env * (0.65 * tones + 0.35 * noise)).clamp(-0.85, 0.85)
        })
        .collect()
}

/// Builds a ground-truth `SONA v5.0` `.dnam-bin` with active homogeneous strips (`0..8`),
/// `32` `L_modal` biquads, `128` `T_dense` taps, and nested 4-tier stereo readouts.
pub(super) fn build_oracle01_teacher_dbin() -> Vec<u8> {
    let mut model = SonaV5ModelF64::new(48_000.0);
    model.header_flags = DNBN_FLAG_STEREO_OUT;
    model.g_di_lr = [0.22, -0.18];

    let tier_scales = [0.36_f64, 0.16, 0.07, 0.025];
    for (s_idx, strip) in model.strips.iter_mut().enumerate() {
        let t_idx = if s_idx == 0 {
            0
        } else if s_idx == 1 {
            1
        } else if s_idx < 4 {
            2
        } else {
            3
        };
        let sc = tier_scales[t_idx];
        for lane in 0..4 {
            let phase = (((s_idx * 7 + lane * 3 + 1) % 11) as f64 - 5.0) / 5.0;
            strip.w_in_mid[lane] = 0.40 + 0.08 * phase;
            strip.w_in_side[lane] = 0.14 * (-phase);
            for st in 0..5 {
                strip.stages_l[st].log2_fc_hz[lane] =
                    8.0 + 0.7 * (lane as f64) + 0.35 * (st as f64);
                strip.stages_l[st].k[lane] = 0.75 + 0.12 * (lane as f64);
            }
            for c in 0..4 {
                strip.stages_s[c].drive[lane] = 0.90 + 0.15 * phase;
                strip.stages_s[c].lin_mix[lane] = 0.35;
                strip.stages_d[c].b_dyn[lane] = 0.05 * phase;
            }
        }
        for f in 0..24 {
            let p = (((s_idx * 5 + f * 3 + t_idx) % 7) as f64 - 3.0) / 3.0;
            strip.w_ro_lr[0][f] = sc * 0.15 * p;
            strip.w_ro_lr[1][f] = sc * 0.14 * (-p);
        }
    }

    for (m, lm) in model.l_modal.iter_mut().enumerate() {
        let t_idx = m / 8;
        let sc = tier_scales[t_idx];
        let sign = if m % 2 == 0 { 1.0 } else { -0.8 };
        lm.log2_fc_hz = 7.0 + 0.22 * (m as f64);
        lm.k = 0.55 + 0.04 * (m as f64);
        lm.b_gamma = 1.0;
        lm.w_lp_l = sc * 0.12 * sign;
        lm.w_bp_l = -sc * 0.09 * sign;
        lm.w_lp_r = sc * 0.10 * sign;
        lm.w_bp_r = sc * 0.08 * sign;
    }

    let fir_ranges = [0..32_usize, 32..48, 48..96, 96..128];
    for (t_idx, &sc) in tier_scales.iter().enumerate() {
        for idx in fir_ranges[t_idx].clone() {
            let vl = sc * 0.35 * ((((idx * 11 + t_idx * 5 + 3) % 13) as f64) - 6.0) / 6.0;
            let vr = sc * 0.35 * ((((idx * 7 + t_idx * 9 + 2) % 13) as f64) - 6.0) / 6.0;
            model.t_dense_l[idx] = vl;
            model.t_dense_r[idx] = vr;
        }
    }

    encode_v5_model_to_dnam_bin(&model, Tier::Ultra).unwrap()
}

pub(super) fn render_stereo_dnam(
    dnam_bytes: &[u8],
    tier: Tier,
    dry: &[f32],
    ctrls: &[(usize, f32)],
) -> Vec<[f32; 2]> {
    let mut eng =
        DnamEngine::<DefaultMathBackend>::from_bytes_owned(dnam_bytes, tier, 48_000).unwrap();
    for &(idx, val) in ctrls {
        eng.set_control_immediate(idx, val);
    }
    let lat = eng.latency_samples();
    let mut out = Vec::with_capacity(dry.len());
    for i in 0..(dry.len() + lat) {
        let x = if i < dry.len() { dry[i] } else { 0.0 };
        let frame = eng.step_frame_sona(x, x, false);
        if i >= lat {
            out.push(frame);
        }
    }
    out
}

pub(super) fn esr_db_stereo(target: &[[f32; 2]], pred: &[[f32; 2]]) -> f64 {
    let skip = 128.min(target.len() / 8);
    let mut err = 0.0_f64;
    let mut sig = 0.0_f64;
    for (&[tl, tr], &[pl, pr]) in target[skip..].iter().zip(&pred[skip..]) {
        let dl = f64::from(tl) - f64::from(pl);
        let dr = f64::from(tr) - f64::from(pr);
        err += dl * dl + dr * dr;
        sig += f64::from(tl) * f64::from(tl) + f64::from(tr) * f64::from(tr);
    }
    10.0 * (err / sig.max(1.0e-15)).max(1.0e-15).log10()
}

pub(super) fn phase_lock_and_macro_stereo_db(
    target: &[[f32; 2]],
    pred: &[[f32; 2]],
) -> (f64, [f64; 3]) {
    let n = target.len().min(pred.len());
    let w = 512.min(n.saturating_sub(16));
    let tl: Vec<f64> = target[w..n].iter().map(|v| f64::from(v[0])).collect();
    let tr: Vec<f64> = target[w..n].iter().map(|v| f64::from(v[1])).collect();
    let ml: Vec<f64> = pred[w..n].iter().map(|v| f64::from(v[0])).collect();
    let mr: Vec<f64> = pred[w..n].iter().map(|v| f64::from(v[1])).collect();
    let dry: Vec<f64> = tl.iter().zip(&tr).map(|(&l, &r)| 0.5 * (l + r)).collect();
    if let Ok(eval) = UattEvaluator::new(&dry, &tl, &tr, 48_000.0, 0.0, true)
        && let Ok(sum) = eval.evaluate(Tier::Ultra, &ml, &mr, false)
    {
        return (sum.domains.phase_lock_db, sum.domains.macro_phase_lock_db);
    }
    let ch_esr = |ch: usize| {
        let t: Vec<f64> = target[w..n].iter().map(|v| f64::from(v[ch])).collect();
        let p: Vec<f64> = pred[w..n].iter().map(|v| f64::from(v[ch])).collect();
        let sig: f64 = t.iter().map(|&v| v * v).sum();
        let err: f64 = t.iter().zip(&p).map(|(&a, &b)| (a - b) * (a - b)).sum();
        if sig <= 0.0 {
            if err <= 0.0 { -120.0 } else { 0.0 }
        } else {
            10.0 * (err / sig).max(1.0e-12).log10()
        }
    };
    let db = ch_esr(0).max(ch_esr(1));
    (db, [db; 3])
}

pub(super) fn interleave_lr(frames: &[[f32; 2]]) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames.len() * 2);
    for &[l, r] in frames {
        out.push(l);
        out.push(r);
    }
    out
}

pub(super) fn assert_0_ulp_stereo(a: &[[f32; 2]], b: &[[f32; 2]], msg: &str) {
    assert_eq!(a.len(), b.len(), "{msg}: length mismatch");
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x[0].to_bits(), y[0].to_bits(), "{msg}: L ULP mismatch");
        assert_eq!(x[1].to_bits(), y[1].to_bits(), "{msg}: R ULP mismatch");
    }
}

#[test]
fn test_oracle_01_prefix_strip_and_gauge_invariance_fast_contract() {
    // verify[train.gram.wide192]
    let teacher_dbin = build_oracle01_teacher_dbin();
    let mut teacher_hdr = DnamJsonHeader::default_reference();
    teacher_hdr.io_config.output_mode = "stereo".to_string();
    let teacher_dnam = pack_dnam_from_dbin(&teacher_hdr, &teacher_dbin);

    let tiny = 2.0_f64.powi(-30);
    let mut wide = Wide192Accum::default();
    let mut naive = 0.0_f64;
    for _ in 0..4_096 {
        wide.add_f64(1.0e8);
        wide.add_f64(tiny);
        wide.add_f64(-1.0e8);
        naive = ((naive + 1.0e8) + tiny) - 1.0e8;
    }
    let expected_sum = 4_096.0 * tiny;
    assert!((wide.to_f64() - expected_sum).abs() <= 1.0e-18);
    assert!((naive - expected_sum).abs() > 1.0e-7);

    let dry = synthesize_rich_coreset_dry(512);
    for tier in [Tier::Pro, Tier::Full, Tier::Lite] {
        let stripped = strip_container_to_tier(&teacher_dnam, tier).unwrap();
        let direct_dbin = dnam_vm::bin::strip_dnam_bin_to_tier(&teacher_dbin, tier).unwrap();
        let direct = pack_dnam_from_dbin(&teacher_hdr, direct_dbin);
        let y_s = render_stereo_dnam(&stripped, tier, &dry, &[]);
        let y_d = render_stereo_dnam(&direct, tier, &dry, &[]);
        assert_0_ulp_stereo(&y_s, &y_d, &format!("teacher prefix strip {tier:?}"));
    }

    let arena0_off = DnamBinView::parse(&teacher_dbin)
        .unwrap()
        .header
        .arena0_offset
        .get() as usize;
    let mut kappa = [1.0_f32; 32];
    for (i, k) in kappa.iter_mut().enumerate() {
        *k = [0.5_f32, 2.0, 1.0][i % 3];
    }
    let q_ident: [[f32; 4]; 4] =
        std::array::from_fn(|r| std::array::from_fn(|c| if r == c { 1.0 } else { 0.0 }));
    let mut gauged_arena = teacher_dbin[arena0_off..].to_vec();
    apply_isometric_gauge_watermark(&mut gauged_arena, &kappa, &q_ident).unwrap();

    let h_orig = extract_structural_hash_224d(&teacher_dbin[arena0_off..]).unwrap();
    let h_gaug = extract_structural_hash_224d(&gauged_arena).unwrap();
    assert!(1.0 - structural_cosine_similarity(&h_orig, &h_gaug) < 1.0e-12);

    let gauged_dbin = reencode_dbin_with_arena(&teacher_dbin, &gauged_arena);
    let d_gaug = pack_dnam_from_dbin(&teacher_hdr, &gauged_dbin);
    let y0 = render_stereo_dnam(&teacher_dnam, Tier::Ultra, &dry[..256], &[]);
    let y1 = render_stereo_dnam(&d_gaug, Tier::Ultra, &dry[..256], &[]);
    assert_0_ulp_stereo(&y0, &y1, "dyadic modal isometric gauge");

    let signs_128: [f32; 128] = std::array::from_fn(|i| if i % 2 == 0 { 1.0 } else { -1.0 });
    let mut sign_arena = teacher_dbin[arena0_off..].to_vec();
    apply_sona_sign_gauge_watermark(&mut sign_arena, &signs_128).unwrap();
    let sign_dbin = reencode_dbin_with_arena(&teacher_dbin, &sign_arena);
    let d_sign = pack_dnam_from_dbin(&teacher_hdr, &sign_dbin);
    let y_sign = render_stereo_dnam(&d_sign, Tier::Ultra, &dry[..256], &[]);
    assert_0_ulp_stereo(&y0, &y_sign, "SONA signed-lane gauge");
}

#[test]
#[ignore = "full 4-tier Oracle-01 Schur recovery; run via moon run capture:qualify"]
fn test_oracle_01_256d_schur_recovery_prefix_strip_and_gauge_invariance() {
    // verify[train.pipeline.backbone-trajectory-opt]
    // verify[train.pipeline.nested-varpro-schur]
    // verify[train.pipeline.isomorphism-parity]
    // verify[train.gram.accuracy-contract]
    // verify[train.gram.wide192]
    let teacher_dbin = build_oracle01_teacher_dbin();
    let mut teacher_hdr = DnamJsonHeader::default_reference();
    teacher_hdr.io_config.output_mode = "stereo".to_string();
    let teacher_dnam = pack_dnam_from_dbin(&teacher_hdr, &teacher_dbin);

    let dry = synthesize_rich_coreset_dry(CORESET_FP32_FRAMES_PER_STEM);
    let dry_fp32 = encode_coreset_fp32(&dry, None);
    let wet_ultra = render_stereo_dnam(&teacher_dnam, Tier::Ultra, &dry, &[]);
    let dry_lr: Vec<[f32; 2]> = dry.iter().map(|&x| [x, x]).collect();

    let mut student_model = decode_dnam_bin_to_v5_model(&teacher_dbin).unwrap();
    clear_output_readout_weights(&mut student_model);
    let mut student_dbin = encode_v5_model_to_dnam_bin(&student_model, Tier::Ultra).unwrap();

    let mut manifest = DnamProjManifest::default_reference();
    manifest.base.io_config.output_mode = "stereo".to_string();
    let stage_b = solve_stage_b_backbone(
        &manifest,
        &mut student_dbin,
        &dry_lr,
        &wet_ultra,
        0,
        1,
        true,
    )
    .expect("Stage B SONA v5 backbone solve");
    assert_eq!(stage_b.stat_bytes.len(), PROJ_STAT_BYTES_ULTRA);
    let exact_student_dnam = pack_dnam_from_dbin(&manifest.base, &student_dbin);
    let pred_exact_ultra = render_stereo_dnam(&exact_student_dnam, Tier::Ultra, &dry, &[]);
    let esr_exact_db = esr_db_stereo(&wet_ultra, &pred_exact_ultra);
    let (phase_lock_exact_db, _bands) =
        phase_lock_and_macro_stereo_db(&wet_ultra, &pred_exact_ultra);
    assert!(
        esr_exact_db < -40.0 && phase_lock_exact_db < -40.0,
        "Oracle-01 Stage B recovery ESR={esr_exact_db:.2}, PhaseLock={phase_lock_exact_db:.2}"
    );

    let mut seed_model = decode_dnam_bin_to_v5_model(&teacher_dbin).unwrap();
    clear_output_readout_weights(&mut seed_model);
    let seed_dbin = encode_v5_model_to_dnam_bin(&seed_model, Tier::Ultra).unwrap();
    let seed_proj =
        build_dnam_proj_container_with_dnam_bin(&mut manifest.clone(), &[], &seed_dbin).unwrap();
    let wet_inter = interleave_lr(&wet_ultra);
    let inpc = build_proj_inpc_capsule(1, &[0x11; 256], &[0u8; 320], &dry_fp32).unwrap();
    let star_spec = make_vault_spec(
        "oracle01_star",
        true,
        BTreeMap::new(),
        &dry,
        &wet_inter,
        vec![stmc_win(0, 0, 0xFF, 0.0)],
        None,
    );
    let solved_proj = add_capture_with_options(
        &seed_proj,
        star_spec,
        Some(&inpc),
        SolverOptions::preserve_backbone(),
    )
    .unwrap();

    let dnam_ultra = export_runtime_dnam(&solved_proj, Some(Tier::Ultra)).unwrap();
    let dnam_pro = export_runtime_dnam(&solved_proj, Some(Tier::Pro)).unwrap();
    let dnam_full = export_runtime_dnam(&solved_proj, Some(Tier::Full)).unwrap();
    let dnam_lite = export_runtime_dnam(&solved_proj, Some(Tier::Lite)).unwrap();

    let tiers = [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra];
    let tier_dnams = [&dnam_lite, &dnam_full, &dnam_pro, &dnam_ultra];
    for i in 0..4 {
        let pred = render_stereo_dnam(tier_dnams[i], tiers[i], &dry[..2_048], &[]);
        assert!(compute_integrated_lufs(&pred[512..], 48_000).is_finite());
    }

    let stripped_pro = strip_container_to_tier(&dnam_ultra, Tier::Pro).unwrap();
    let stripped_full = strip_container_to_tier(&stripped_pro, Tier::Full).unwrap();
    let stripped_lite = strip_container_to_tier(&stripped_full, Tier::Lite).unwrap();
    for (tier, stripped, direct) in [
        (Tier::Pro, &stripped_pro, &dnam_pro),
        (Tier::Full, &stripped_full, &dnam_full),
        (Tier::Lite, &stripped_lite, &dnam_lite),
    ] {
        let y_s = render_stereo_dnam(stripped, tier, &dry[..512], &[]);
        let y_d = render_stereo_dnam(direct, tier, &dry[..512], &[]);
        assert_0_ulp_stereo(&y_s, &y_d, &format!("prefix strip {tier:?}"));
    }

    let sol_dbin = extract_dnam_bin(&dnam_ultra).unwrap();
    let mut fresh_dbin = sol_dbin.to_vec();
    let rep_a = run_stage_a_physics_probe(
        &manifest,
        &mut fresh_dbin,
        &dry_lr[..2_048],
        &wet_ultra[..2_048],
        None,
        StageAConfig {
            preserve_existing_backbone: false,
            vp_gn_steps: 1,
        },
    );
    assert!(
        !rep_a.preserved_backbone && rep_a.kautz_poles_lifted > 0 && rep_a.kautz_poles_lifted <= 32
    );
}
