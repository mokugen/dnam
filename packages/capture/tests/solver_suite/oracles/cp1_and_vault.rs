#![forbid(unsafe_code)]
//! `Oracle-02` (`P = 6` & `P = 16` unified Arena 0 `GRA(u)` + Hadamard FM) and `Oracle-03`
//! (zero-WAV `.dnam-proj` v5.0 `"STAT"`/`"CTLC"` vault fast-paths, `SPCM` compaction, HTTP Range
//! streaming, and `[CLAMP-RANGE]` / `[CLAMP-SWITCH]`).

use dnam_capture::CORESET_FP32_FRAMES_PER_STEM;
use dnam_capture::proj::{
    DnamProjManifest, DnamProjView, PROJ_FLAG_COMPACTED_CAPSULES, PROJ_FLAG_HAS_CTLC,
    PROJ_FLAG_HAS_RAW_STEMS, ProjChunkKind, add_capture_with_options, build_dnam_proj_container,
    build_proj_inpc_capsule, compact_to_capsules, export_runtime_dnam, parse_proj_manifest_range,
    remove_capture_with_options, replace_capture_with_options, set_capture_enabled_with_options,
};
use dnam_capture::solver::SolverOptions;
use dnam_capture::stimulus::encode_coreset_fp32;
use dnam_engine::Tier;
use dnam_engine::provenance::DefaultCryptoProvider;

use super::{
    assert_0_ulp_stereo, ctrl_meta, make_range_ctrl, make_switch_ctrl, make_vault_spec,
    render_stereo_dnam, stmc_win, synthesize_rich_coreset_dry,
};

#[test]
fn test_oracle_03_zero_wav_dnam_proj_vault_fastpath_and_clamping() {
    // verify[train.pipeline.control-projection-fit]
    // verify[train.pipeline.dispatch-solve]
    // verify[train.pipeline.host-parity-and-export]
    // verify[train.resume.kronecker-reassembly]
    // verify[train.cache.proj-vault]
    let crypto = DefaultCryptoProvider::default();
    let mut manifest = DnamProjManifest::default_reference();
    manifest.base.io_config.output_mode = "stereo".to_string();
    manifest.base.controls_schema = vec![
        make_range_ctrl("gain", 0.0, 10.0, 5.0),
        make_switch_ctrl("channel", &["Clean", "Crunch", "Lead"], 0),
    ];
    let empty_proj = build_dnam_proj_container(&manifest, &[]).unwrap();

    let dry = synthesize_rich_coreset_dry(CORESET_FP32_FRAMES_PER_STEM);
    let wet_star: Vec<f32> = dry
        .iter()
        .flat_map(|&x| [(1.4 * x).tanh(), (1.2 * x).tanh()])
        .collect();
    let mut spcm_raw = vec![0u8; 64 + 96_000 * 4];
    spcm_raw[0..4].copy_from_slice(b"SPCM");
    spcm_raw[4..6].copy_from_slice(&2u16.to_le_bytes());

    let dry_fp32 = encode_coreset_fp32(&dry, None);
    let mut sched_fast = [0u8; 320];
    sched_fast[8..12].copy_from_slice(&1_024_u32.to_le_bytes());
    let inpc = build_proj_inpc_capsule(1, &[0x44; 256], &sched_fast, &dry_fp32).unwrap();
    let star_spec = make_vault_spec(
        "star_0",
        true,
        ctrl_meta(5.0, "Clean"),
        &dry,
        &wet_star,
        vec![stmc_win(0, 0, 0xFF, 5.0)],
        Some(spcm_raw),
    );
    let fast_opts = SolverOptions::fast_threshold_stop();
    let proj_with_spcm =
        add_capture_with_options(&empty_proj, star_spec, Some(&inpc), fast_opts).unwrap();
    assert!(proj_with_spcm.len() > 65_536);

    let view_spcm = DnamProjView::from_bytes(&proj_with_spcm, &crypto).unwrap();
    assert_eq!(view_spcm.preamble.version_major, 5);
    assert_ne!(
        view_spcm.preamble.lifecycle_flags & PROJ_FLAG_HAS_RAW_STEMS,
        0
    );
    let compacted = compact_to_capsules(&proj_with_spcm).unwrap();
    assert!(compacted.len() < proj_with_spcm.len());
    let view_cmp = DnamProjView::from_bytes(&compacted, &crypto).unwrap();
    assert_eq!(
        view_cmp.preamble.lifecycle_flags & PROJ_FLAG_HAS_RAW_STEMS,
        0
    );
    assert_ne!(
        view_cmp.preamble.lifecycle_flags & PROJ_FLAG_COMPACTED_CAPSULES,
        0
    );
    let prefix_end = (view_cmp.preamble.chunk_count as usize) * 64 + 65_536;
    let range_parsed =
        parse_proj_manifest_range(&compacted[..prefix_end.min(compacted.len())]).unwrap();
    assert_eq!(range_parsed.manifest.stems_registry.len(), 1);
    let stat_payload = view_cmp
        .chunk_slice(ProjChunkKind::Stat, 0)
        .unwrap()
        .to_vec();
    let dnam_star_orig = export_runtime_dnam(&compacted, Some(Tier::Ultra)).unwrap();
    let star_ctrls = [(0, 5.0), (1, 0.0)];
    let audio_star_orig =
        render_stereo_dnam(&dnam_star_orig, Tier::Ultra, &dry[..512], &star_ctrls);

    let wet_off: Vec<f32> = dry
        .iter()
        .flat_map(|&x| [(3.2 * x).tanh(), (2.9 * x).tanh()])
        .collect();
    let off_spec = make_vault_spec(
        "off_lead_9",
        false,
        ctrl_meta(9.0, "Lead"),
        &dry,
        &wet_off,
        vec![stmc_win(0, 0, 0xFF, 9.0)],
        None,
    );
    let proj_added = add_capture_with_options(&compacted, off_spec, None, fast_opts).unwrap();
    let added_view = DnamProjView::from_bytes(&proj_added, &crypto).unwrap();
    assert_ne!(added_view.preamble.lifecycle_flags & PROJ_FLAG_HAS_CTLC, 0);
    let added_schema = &added_view.manifest.base.controls_schema;
    assert_eq!(added_schema[0].safe_clamped_range, Some([5.0, 9.0]));
    assert_eq!(
        added_schema[1].active_options,
        Some(vec!["Clean".to_string(), "Lead".to_string()])
    );
    let dnam_added = export_runtime_dnam(&proj_added, Some(Tier::Ultra)).unwrap();
    let audio_star_after_add =
        render_stereo_dnam(&dnam_added, Tier::Ultra, &dry[..512], &star_ctrls);
    assert_0_ulp_stereo(
        &audio_star_orig,
        &audio_star_after_add,
        "Path 1 ReferencePivot",
    );

    // Zero-WAV Path-1 stem toggle uses persisted CTLC chunks without mutating ReferencePivot.
    let proj_muted =
        set_capture_enabled_with_options(&proj_added, "off_lead_9", false, fast_opts).unwrap();
    let muted_view = DnamProjView::from_bytes(&proj_muted, &crypto).unwrap();
    let muted_schema = &muted_view.manifest.base.controls_schema;
    assert_eq!(muted_schema[0].safe_clamped_range, Some([5.0, 5.0]));
    assert_eq!(
        muted_schema[1].active_options,
        Some(vec!["Clean".to_string()])
    );
    let dnam_muted = export_runtime_dnam(&proj_muted, Some(Tier::Ultra)).unwrap();
    let audio_star_after_mute =
        render_stereo_dnam(&dnam_muted, Tier::Ultra, &dry[..512], &star_ctrls);
    assert_0_ulp_stereo(
        &audio_star_orig,
        &audio_star_after_mute,
        "Path 1 CTLC toggle ReferencePivot 0-ULP",
    );
    let proj_removed = remove_capture_with_options(&proj_muted, "off_lead_9", fast_opts).unwrap();

    let wet_star_2: Vec<f32> = dry.iter().flat_map(|&x| [0.55 * x, -0.45 * x]).collect();
    let rep_spec = make_vault_spec(
        "star_0",
        true,
        ctrl_meta(3.0, "Crunch"),
        &dry,
        &wet_star_2,
        vec![stmc_win(0, 0, 0xFF, 3.0)],
        None,
    );
    let proj_rep =
        replace_capture_with_options(&proj_removed, "star_0", rep_spec, fast_opts).unwrap();
    let rep_view = DnamProjView::from_bytes(&proj_rep, &crypto).unwrap();
    assert_ne!(
        rep_view.chunk_slice(ProjChunkKind::Stat, 0).unwrap(),
        stat_payload.as_slice()
    );
}
