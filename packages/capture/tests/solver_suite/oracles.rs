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
use dnam_capture::proj::{
    DnamProjManifest, StemProvenance, StmcTrajectoryWindow, VaultCaptureSpec,
};
use dnam_capture::solver::Wide192Accum;
use dnam_engine::container::{build_dnam_container_from_dnam_bin, strip_container_to_tier};
use dnam_engine::provenance::{
    KAUTZ_TOTAL_CHANNELS, apply_isometric_gauge_watermark, apply_sona_sign_gauge_watermark,
    extract_structural_hash_224d, structural_cosine_similarity,
};
use dnam_engine::schema::{ControlSchemaDef, DnamJsonHeader};
use dnam_engine::{DnamEngine, Tier};
use dnam_train::{SonaV5ModelF64, decode_dnam_bin_to_v5_model, encode_v5_model_to_dnam_bin};
use dnam_vm::bin::{
    ARENA_TIER_BYTES, Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire,
    Arena3UltraDeltaWire, DNBN_FLAG_STEREO_OUT, DnamBinBuildInput, DnamBinView, encode_dnam_bin,
};
use dnam_vm::bin::{AfarsSpline1DTermWire, AfarsTargetId, AfarsTargetKind, ControlBusAfarsV5Wire};
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::math::f32_to_fp16;
use sha2::{Digest, Sha256};
use zerocopy::FromBytes;
use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::U16;

pub(super) fn clear_output_readout_weights(m: &mut SonaV5ModelF64) {
    m.g_di_lr = [0.0; 2];
    for strip in m.strips.iter_mut() {
        strip.w_ro_lr = [[0.0; 28]; 2];
    }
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

pub(super) fn build_linear_strip_gain_afars_wire(
    strip_gains_oct: &[(u8, f32)],
    anchor_u_norm: f32,
) -> ControlBusAfarsV5Wire {
    let mut cb = ControlBusAfarsV5Wire::active_empty();
    let n = strip_gains_oct.len().min(8);
    cb.hdr.num_targets = n as u8;
    for (slot, &(strip, _)) in strip_gains_oct.iter().take(n).enumerate() {
        let tid = AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip }).unwrap();
        cb.target_ids[slot] = U16::new(tid.0);
    }
    cb.recompute_tier_target_ends().unwrap();
    cb.hdr.num_curves_1d = 1;
    cb.hdr.num_terms_1d = n as u8;
    let knots = [-1.0_f32, 0.0, 1.0];
    let anchor_idx = if anchor_u_norm <= -0.5 {
        0
    } else if anchor_u_norm >= 0.5 {
        2
    } else {
        1
    };
    cb.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
        0,
        &knots,
        anchor_idx,
        &[1.0, 1.0],
        None,
        0,
        n as u8,
    )
    .unwrap();
    for (slot, &(_, slope)) in strip_gains_oct.iter().take(n).enumerate() {
        let mut term = AfarsSpline1DTermWire::new_zeroed();
        term.target_slot = slot as u8;
        term.curve_idx = 0;
        for (k, &uk) in knots.iter().enumerate() {
            let y = if k == usize::from(anchor_idx) {
                0.0
            } else {
                slope * (uk - knots[usize::from(anchor_idx)])
            };
            term.y_knots_fp16[k] = U16::new(f32_to_fp16(y));
            term.s_knots_fp16[k] = U16::new(f32_to_fp16(slope));
        }
        cb.terms_1d[slot] = term;
    }
    cb
}

pub(super) fn inject_controls_and_afars_into_dbin(
    base_dbin: &[u8],
    manifest: &DnamProjManifest,
    afars_wire: &ControlBusAfarsV5Wire,
) -> Vec<u8> {
    let mut model = decode_dnam_bin_to_v5_model(base_dbin).unwrap();
    let compiled = manifest.base.compile_clamp_descriptors().unwrap();
    model.controls = compiled.iter().map(|d| d.to_wire()).collect();
    *model.control_bus = *afars_wire;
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
    is_reference_pivot: bool,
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
        is_reference_pivot,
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
/// post-clip `[L_4 -> M_4 -> L_5]` modal tails, `64` `1x` `T` reflection taps, and nested 4-tier
/// stereo readouts.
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
            for st in 0..6 {
                strip.stages_l[st].log2_fc_hz[lane] =
                    8.0 + 0.7 * (lane as f64) + 0.30 * (st as f64);
                strip.stages_l[st].k[lane] = 0.75 + 0.12 * (lane as f64);
            }
            for c in 0..4 {
                strip.stages_s[c].drive[lane] = 0.90 + 0.15 * phase;
                strip.stages_s[c].lin_mix[lane] = 0.35;
                strip.stages_d[c].b_dyn[lane] = 0.05 * phase;
            }
        }
        for f in 0..28 {
            let p = (((s_idx * 5 + f * 3 + t_idx) % 7) as f64 - 3.0) / 3.0;
            strip.w_ro_lr[0][f] = sc * 0.15 * p;
            strip.w_ro_lr[1][f] = sc * 0.14 * (-p);
        }
    }

    let refl_ranges = [0..16_usize, 16..32, 32..48, 48..64];
    for (t_idx, &sc) in tier_scales.iter().enumerate() {
        for idx in refl_ranges[t_idx].clone() {
            let vl = sc * 0.18 * ((((idx * 11 + t_idx * 5 + 3) % 13) as f64) - 6.0) / 6.0;
            let vr = sc * 0.18 * ((((idx * 7 + t_idx * 9 + 2) % 13) as f64) - 6.0) / 6.0;
            model.t_reflections[idx] = dnam_train::SparseErTapF64 {
                delay_samples_48k: 12.0 + 3.5 * (idx as f64),
                gain_l: vl,
                gain_r: vr,
                damp_log2_fc_hz: if (idx & 1) == 0 { 11.5 } else { 0.0 },
            };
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

pub(super) fn assert_0_ulp_stereo(a: &[[f32; 2]], b: &[[f32; 2]], msg: &str) {
    assert_eq!(a.len(), b.len(), "{msg}: length mismatch");
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x[0].to_bits(), y[0].to_bits(), "{msg}: L ULP mismatch");
        assert_eq!(x[1].to_bits(), y[1].to_bits(), "{msg}: R ULP mismatch");
    }
}

#[test]
fn test_oracle_01_prefix_strip_and_gauge_invariance_fast_contract() {
    // verify[train.pipeline.backbone-trajectory-opt]
    // verify[train.pipeline.nested-varpro-schur]
    // verify[train.pipeline.isomorphism-parity]
    // verify[train.gram.accuracy-contract]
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
    let mut kappa = [1.0_f32; KAUTZ_TOTAL_CHANNELS];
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
