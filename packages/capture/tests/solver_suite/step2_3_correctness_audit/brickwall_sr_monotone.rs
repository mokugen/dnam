#![forbid(unsafe_code)]
//! Multi-sample-rate (`48_000`, `96_000`, `192_000` Hz) `Scale 1` (`N_fast`, `< 24 Hz` slow-mod
//! masking) invariance and steep-filter adjacent-tier monotonicity verification across
//! Joint 4-Tier `STE-QAT` (`Pass 2D`) and simplified `alpha = 0.0` `Pass 5` (`ADR-0029` Pillars 3–4).

use dnam_capture::stimulus::waveforms::{
    deterministic_seed_256, synthesize_a5_musical_transient_coreset,
};
use dnam_train::losses::check_adjacent_tier_monotone;
use dnam_train::perceptual::{
    SharedUattLossEvaluator, UattDualDomain, UattLossConfig, UattLossWeights,
    UattRepeatabilityBaseline,
};
use dnam_train::solver::pass3_varpro::cond_metric::{
    NestedUattEvalConfig, eval_nested_uatt_accept_obj_db, macro_capsule_len, max_tier_for_quads,
    should_commit_pass3_warm_start,
};
use dnam_train::{
    MAX_INTER_TIER_LU_DRIFT, Pass2OptConfig, Pass3VarProOptions, Pass5EmitConfig, SonaModelF64,
    StereoTrainingPairs, TrainRunner, run_pass1_probe, run_pass2_continuous_with_repeatability,
    run_pass2d_joint_ste_qat_with_repeatability, run_pass3_varpro_readout_with_options,
    run_pass5_emit_and_certify_with_repeatability,
};

const FAST_SCALE_DURATION_SEC: f64 = 4_096.0 / 48_000.0;
const FAST_SCALE_SLOW_MOD_CUTOFF_HZ: f64 = 24.0;

fn synthesize_brickwall_bp_pair(
    sr_hz: f64,
    total_len: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let pre_warm = (0.020 * sr_hz).round() as usize;
    let gen_len = pre_warm + total_len;
    let seed = deterministic_seed_256(0xB41C_C045_u64 ^ (sr_hz as u64));
    let (dry_mono, _) = synthesize_a5_musical_transient_coreset(&seed, gen_len, 1, sr_hz as u32);
    let full_in: Vec<f64> = dry_mono.iter().map(|&x| f64::from(x)).collect();

    let r_hp450 = (-2.0 * core::f64::consts::PI * 450.0 / sr_hz).exp();
    let r_lp800 = (-2.0 * core::f64::consts::PI * 800.0 / sr_hz).exp();
    let mut s_hp8 = [0.0_f64; 8];
    let mut s_lp8 = [0.0_f64; 8];
    let mut full_tgt = vec![0.0_f64; gen_len];
    for (i, &x) in full_in.iter().enumerate() {
        let mut v = x;
        for st in &mut s_hp8 {
            let lp = (1.0 - r_hp450) * v + r_hp450 * *st;
            *st = lp;
            v -= lp;
        }
        for st in &mut s_lp8 {
            *st = (1.0 - r_lp800) * v + r_lp800 * *st;
            v = *st;
        }
        full_tgt[i] = 3.5 * v;
    }
    let in_l = full_in[pre_warm..].to_vec();
    let in_r = in_l.clone();
    let tgt_l = full_tgt[pre_warm..].to_vec();
    let tgt_r = tgt_l.clone();
    (in_l, in_r, tgt_l, tgt_r)
}

fn synthesize_steep_lp_1200hz_pair(
    sr_hz: f64,
    total_len: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let pre_warm = (0.020 * sr_hz).round() as usize;
    let gen_len = pre_warm + total_len;
    // Generate `4/3 * gen_len` so `full_in[..gen_len]` spans `[0..75%]` (plucks, chugs, and
    // broadband chord) without ending in a truncated `< 20 ms` (`< MIN_DRY_SILENT_GAP_SECS`)
    // zero tail that bypasses `DrySilentGapMask`.
    let coreset_len = (gen_len * 4) / 3;
    let seed = deterministic_seed_256(0xB41C_1200_u64 ^ (sr_hz as u64));
    let (dry_mono, _) =
        synthesize_a5_musical_transient_coreset(&seed, coreset_len, 1, sr_hz as u32);
    let full_in: Vec<f64> = dry_mono[..gen_len].iter().map(|&x| f64::from(x)).collect();

    let r_lp1200 = (-2.0 * core::f64::consts::PI * 1_200.0 / sr_hz).exp();
    let mut s_lp4 = [0.0_f64; 4];
    let mut full_tgt = vec![0.0_f64; gen_len];
    for (i, &x) in full_in.iter().enumerate() {
        let mut v = x;
        for st in &mut s_lp4 {
            *st = (1.0 - r_lp1200) * v + r_lp1200 * *st;
            v = *st;
        }
        full_tgt[i] = v;
    }
    let in_l = full_in[pre_warm..].to_vec();
    let in_r = in_l.clone();
    let tgt_l = full_tgt[pre_warm..].to_vec();
    let tgt_r = tgt_l.clone();
    (in_l, in_r, tgt_l, tgt_r)
}

#[derive(Clone, Debug, PartialEq)]
struct EffectiveLiteSnapshot {
    pre_conv_u_gain: [f64; 2],
    pre_conv_hp_gain: [f64; 2],
    direct_s2_u_gain: [f64; 2],
    direct_s2_hp_gain: [f64; 2],
    core_quads: [dnam_train::CoreQuadF64; 4],
    w_ro: [[f64; 12]; 16],
    fir_l: [f64; 32],
    fir_r: [f64; 32],
    kautz_b_gamma: [f64; 8],
    kautz_c_re_l: [f64; 8],
    kautz_c_im_l: [f64; 8],
    kautz_c_re_r: [f64; 8],
    kautz_c_im_r: [f64; 8],
}

fn snapshot_effective_lite(model: &SonaModelF64) -> EffectiveLiteSnapshot {
    if let Some(ov0) = model.tier_overrides[0].as_deref() {
        EffectiveLiteSnapshot {
            pre_conv_u_gain: ov0.pre_conv_u_gain,
            pre_conv_hp_gain: ov0.pre_conv_hp_gain,
            direct_s2_u_gain: ov0.direct_s2_u_gain,
            direct_s2_hp_gain: ov0.direct_s2_hp_gain,
            core_quads: core::array::from_fn(|i| model.core_quads[i]),
            w_ro: core::array::from_fn(|i| ov0.w_ro[i]),
            fir_l: core::array::from_fn(|i| ov0.fir_l[i]),
            fir_r: core::array::from_fn(|i| ov0.fir_r[i]),
            kautz_b_gamma: core::array::from_fn(|i| ov0.kautz_b_gamma[i]),
            kautz_c_re_l: core::array::from_fn(|i| ov0.kautz_c_re_l[i]),
            kautz_c_im_l: core::array::from_fn(|i| ov0.kautz_c_im_l[i]),
            kautz_c_re_r: core::array::from_fn(|i| ov0.kautz_c_re_r[i]),
            kautz_c_im_r: core::array::from_fn(|i| ov0.kautz_c_im_r[i]),
        }
    } else {
        EffectiveLiteSnapshot {
            pre_conv_u_gain: model.pre_conv_u_gain,
            pre_conv_hp_gain: model.pre_conv_hp_gain,
            direct_s2_u_gain: model.direct_s2_u_gain,
            direct_s2_hp_gain: model.direct_s2_hp_gain,
            core_quads: core::array::from_fn(|i| model.core_quads[i]),
            w_ro: core::array::from_fn(|i| model.w_ro[i]),
            fir_l: core::array::from_fn(|i| model.fir_l[i]),
            fir_r: core::array::from_fn(|i| model.fir_r[i]),
            kautz_b_gamma: core::array::from_fn(|i| model.kautz[i].b_gamma),
            kautz_c_re_l: core::array::from_fn(|i| model.kautz[i].c_re_l),
            kautz_c_im_l: core::array::from_fn(|i| model.kautz[i].c_im_l),
            kautz_c_re_r: core::array::from_fn(|i| model.kautz[i].c_re_r),
            kautz_c_im_r: core::array::from_fn(|i| model.kautz[i].c_im_r),
        }
    }
}

fn verify_scale1_masking_at_sr(
    sr_hz: f64,
    expected_n_fast: usize,
    warmup: usize,
    pairs: &StereoTrainingPairs<'_>,
    rep: &UattRepeatabilityBaseline,
) {
    let computed_n_fast = ((FAST_SCALE_DURATION_SEC * sr_hz).round() as usize).clamp(2_048, 16_384);
    assert_eq!(
        computed_n_fast, expected_n_fast,
        "Scale 1 N_fast formula mismatch at {sr_hz} Hz"
    );
    let scale1_pairs = StereoTrainingPairs {
        in_l: &pairs.in_l[..expected_n_fast],
        in_r: &pairs.in_r[..expected_n_fast],
        target_l: &pairs.target_l[..expected_n_fast],
        target_r: &pairs.target_r[..expected_n_fast],
    };
    let scale1_eval = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
        scale1_pairs,
        None,
        Some(rep),
        UattLossConfig {
            sample_rate_hz: sr_hz,
            warmup: warmup.min(expected_n_fast / 4),
            single_input: false,
            is_stereo: true,
            mask_slow_modulation_below_hz: Some(FAST_SCALE_SLOW_MOD_CUTOFF_HZ),
            ..UattLossConfig::default()
        },
    )
    .expect("Scale 1 UATT evaluator");
    let mask = scale1_eval.active_domain_mask();
    assert!(
        !mask[UattDualDomain::Bispectrum as usize],
        "Scale 1 N_fast={expected_n_fast} @ {sr_hz} Hz must disable Bispectrum"
    );
    assert!(mask[UattDualDomain::ModAm as usize]);
    assert!(mask[UattDualDomain::PhaseLock as usize]);
    let pert_l: Vec<f64> = pairs.target_l[..expected_n_fast]
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            0.85 * v * (1.0 + 0.15 * (2.0 * core::f64::consts::PI * 6.0 * (i as f64) / sr_hz).sin())
        })
        .collect();
    let bd = scale1_eval
        .eval_and_adjoint(
            &pert_l,
            &pert_l,
            &UattLossWeights::homotopy_at(1.0),
            None,
            None,
        )
        .expect("Scale 1 forward eval");
    assert_eq!(bd.raw.bispectrum, 0.0);
    assert_eq!(bd.bispectrum, 0.0);
}

fn verify_pass5_monotone_invariants(
    sr_hz: f64,
    model: &mut SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    warmup: usize,
    rep: &UattRepeatabilityBaseline,
) -> dnam_train::Pass5EmitResult {
    let lite_before = snapshot_effective_lite(model);
    let p5 = run_pass5_emit_and_certify_with_repeatability(
        model,
        pairs,
        warmup,
        Pass5EmitConfig::default(),
        None,
        Some(rep),
    )
    .expect("Pass 5 emit & certify");

    assert_eq!(p5.head_gain_scale, 1.0);
    assert_eq!(
        snapshot_effective_lite(model),
        lite_before,
        "Pass 5 must not mutate Lite at {sr_hz} Hz"
    );
    assert!(
        p5.adjacent_tier_monotone && check_adjacent_tier_monotone(&p5.tier_reports),
        "Steep filter @ {sr_hz} Hz must satisfy adjacent-tier monotonicity (p5_mono={}, cert_mono={}, pfx_needed={:?}), got {:?}",
        p5.adjacent_tier_monotone,
        check_adjacent_tier_monotone(&p5.tier_reports),
        model.prefix_override_needed,
        p5.tier_reports
            .iter()
            .map(|r| (
                r.phase_lock_db,
                r.ltas_max_db,
                r.dyn_env_db,
                r.macro_phase_lock_db,
            ))
            .collect::<Vec<_>>()
    );
    assert!(
        p5.tier_reports[3].phase_lock_db < -5.0,
        "Steep filter Ultra @ {sr_hz} Hz PhaseLock_dB must be < -5.0 dB, got {}",
        p5.tier_reports[3].phase_lock_db
    );
    for t in 1..4 {
        assert!(
            p5.tier_reports[t].phase_lock_db <= p5.tier_reports[t - 1].phase_lock_db + 1.0e-2,
            "Tier {t} PhaseLock_dB regressed at {sr_hz} Hz: cur={} vs prev={}",
            p5.tier_reports[t].phase_lock_db,
            p5.tier_reports[t - 1].phase_lock_db
        );
    }
    for (t, &lu) in p5.tier_lufs.iter().enumerate() {
        assert!(
            (lu - p5.tier_lufs[3]).abs() <= MAX_INTER_TIER_LU_DRIFT,
            "Tier {t} LUFS drift at {sr_hz} Hz: {lu} vs {}",
            p5.tier_lufs[3]
        );
    }
    p5
}

fn make_fast_pass2_config(sr_hz: f64, warmup: usize, adamw_steps: usize) -> Pass2OptConfig {
    Pass2OptConfig {
        num_prescreen_seeds: 2,
        top_k_seeds: 1,
        max_epochs: 1,
        diminishing_patience: 1,
        sample_rate_hz: sr_hz,
        warmup_frames: warmup,
        active_quads: 10,
        qat_polish_steps: 0,
        adamw_steps,
        chunk_frames: 2_048,
        varpro_refresh_interval: 2,
        use_progressive_matryoshka: false,
        use_pcgrad: false,
        ssbroyden_block_iters: 1,
        ssbroyden_history_m: 16,
        single_input: false,
        is_stereo: true,
        fast_threshold_stop: true,
        ..Pass2OptConfig::default()
    }
}

fn run_gated_pass3_warm_start(
    runner: &TrainRunner,
    model: &mut SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    sr_hz: f64,
    warmup: usize,
    rep: &UattRepeatabilityBaseline,
    opts: Pass3VarProOptions,
) {
    let pre_pass3 = model.clone();
    let p3 = run_pass3_varpro_readout_with_options(runner, model, pairs, warmup, opts)
        .expect("Pass 3 G_ERB warm-start");
    let n_macro = macro_capsule_len(sr_hz, pairs.aligned_len(), true);
    if n_macro > warmup + 16 {
        let macro_pairs = StereoTrainingPairs {
            in_l: &pairs.in_l[..n_macro],
            in_r: &pairs.in_r[..n_macro],
            target_l: &pairs.target_l[..n_macro],
            target_r: &pairs.target_r[..n_macro],
        };
        let eval_cfg = NestedUattEvalConfig {
            warmup,
            repeatability: Some(rep),
            single_input: false,
            is_stereo: true,
            max_tier: max_tier_for_quads(10),
        };
        let pre_obj = eval_nested_uatt_accept_obj_db(runner, &pre_pass3, &macro_pairs, eval_cfg)
            .expect("pre-Pass3 UATT eval");
        let cand_obj = eval_nested_uatt_accept_obj_db(runner, model, &macro_pairs, eval_cfg)
            .expect("cand-Pass3 UATT eval");
        if !should_commit_pass3_warm_start(
            pre_obj,
            cand_obj,
            p3.pre_readout_cond_number,
            p3.post_readout_cond_number,
        ) {
            *model = pre_pass3;
        }
    }
}

#[test]
fn test_brickwall_48k_scale1_and_reordered_pass5_monotone() {
    // verify[train.pipeline.backbone-trajectory-opt]
    // verify[train.pipeline.host-parity-and-export]
    let sr_hz = 48_000.0;
    let expected_n_fast = 4_096;
    let warmup = expected_n_fast / 16;
    let (in_l, in_r, tgt_l, tgt_r) = synthesize_brickwall_bp_pair(sr_hz, expected_n_fast + warmup);
    let pairs = StereoTrainingPairs {
        in_l: &in_l,
        in_r: &in_r,
        target_l: &tgt_l,
        target_r: &tgt_r,
    };
    let rep = UattRepeatabilityBaseline::deterministic(0.25, sr_hz, 0.0);
    verify_scale1_masking_at_sr(sr_hz, expected_n_fast, warmup, &pairs, &rep);
    let runner = TrainRunner::cpu();
    let (_, mut model) = run_pass1_probe(&in_l, &in_r, &tgt_l, &tgt_r, sr_hz, 128, 32)
        .expect("Pass 1 brickwall 48k probe");
    let pass2_cfg = make_fast_pass2_config(sr_hz, warmup, 1);
    let _p2 = run_pass2_continuous_with_repeatability(
        &runner,
        &mut model,
        &pairs,
        None,
        Some(&rep),
        None,
        pass2_cfg,
        None,
    )
    .expect("Pass 2 continuous 48k");

    run_gated_pass3_warm_start(
        &runner,
        &mut model,
        &pairs,
        sr_hz,
        warmup,
        &rep,
        Pass3VarProOptions::default(),
    );

    let p2d = run_pass2d_joint_ste_qat_with_repeatability(
        &runner,
        &mut model,
        &pairs,
        None,
        Some(&rep),
        Pass2OptConfig {
            use_progressive_matryoshka: true,
            use_pcgrad: true,
            qat_polish_steps: 4,
            ..pass2_cfg
        },
        None,
    )
    .expect("Pass 2D Joint 4-Tier STE-QAT 48k");
    assert_eq!(p2d.qat_polish_steps_run, 4);
    assert!(p2d.best_loss.is_finite());

    let p5 = verify_pass5_monotone_invariants(sr_hz, &mut model, &pairs, warmup, &rep);

    let mut reg_model = model.clone();
    let lite_snap_reg = snapshot_effective_lite(&reg_model);
    let lite_pl_before = p5.tier_reports[0].phase_lock_db;
    reg_model.fir_l[100] = 2.5;
    if let Some(ref mut ov3) = reg_model.tier_overrides[3] {
        ov3.fir_l[100] = 2.5;
    }
    let p5_reg = run_pass5_emit_and_certify_with_repeatability(
        &mut reg_model,
        &pairs,
        warmup,
        Pass5EmitConfig {
            calibrate_lufs_trims: false,
            ..Pass5EmitConfig::default()
        },
        None,
        Some(&rep),
    )
    .expect("Pass 5 zero-fallback on regressed Ultra");
    assert!(p5_reg.adjacent_tier_monotone);
    assert!(check_adjacent_tier_monotone(&p5_reg.tier_reports));
    assert_eq!(snapshot_effective_lite(&reg_model), lite_snap_reg);
    assert!(
        (p5_reg.tier_reports[0].phase_lock_db - lite_pl_before).abs() <= 1.0e-4,
        "Lite PhaseLock_dB changed after Ultra zero-fallback: {} vs {}",
        p5_reg.tier_reports[0].phase_lock_db,
        lite_pl_before
    );
}

#[test]
fn test_brickwall_96k_scale1_and_steep_lpf_monotone() {
    // verify[train.pipeline.backbone-trajectory-opt]
    // verify[train.pipeline.host-parity-and-export]
    let sr_hz = 96_000.0;
    let expected_n_fast = 8_192;
    let warmup = expected_n_fast / 16;
    let (in_l, in_r, tgt_l, tgt_r) =
        synthesize_steep_lp_1200hz_pair(sr_hz, expected_n_fast + warmup);
    let pairs = StereoTrainingPairs {
        in_l: &in_l,
        in_r: &in_r,
        target_l: &tgt_l,
        target_r: &tgt_r,
    };
    let rep = UattRepeatabilityBaseline::deterministic(0.25, sr_hz, 0.0);
    verify_scale1_masking_at_sr(sr_hz, expected_n_fast, warmup, &pairs, &rep);
    let runner = TrainRunner::cpu();
    let (_, mut model) = run_pass1_probe(&in_l, &in_r, &tgt_l, &tgt_r, sr_hz, 128, 32)
        .expect("Pass 1 steep LPF 96k probe");
    let pass2_cfg = make_fast_pass2_config(sr_hz, warmup, 1);
    let p2d = run_pass2d_joint_ste_qat_with_repeatability(
        &runner,
        &mut model,
        &pairs,
        None,
        Some(&rep),
        Pass2OptConfig {
            use_progressive_matryoshka: true,
            use_pcgrad: true,
            qat_polish_steps: 2,
            ..pass2_cfg
        },
        None,
    )
    .expect("Pass 2D Joint 4-Tier STE-QAT 96k");
    assert_eq!(p2d.qat_polish_steps_run, 2);
    assert!(p2d.best_loss.is_finite());

    let _ = verify_pass5_monotone_invariants(sr_hz, &mut model, &pairs, warmup, &rep);
}

#[test]
fn test_brickwall_192k_scale1_and_steep_lpf_monotone() {
    // verify[train.pipeline.backbone-trajectory-opt]
    // verify[train.pipeline.host-parity-and-export]
    let sr_hz = 192_000.0;
    let expected_n_fast = 16_384;
    let warmup = expected_n_fast / 16;
    let (in_l, in_r, tgt_l, tgt_r) =
        synthesize_steep_lp_1200hz_pair(sr_hz, expected_n_fast + warmup);
    let pairs = StereoTrainingPairs {
        in_l: &in_l,
        in_r: &in_r,
        target_l: &tgt_l,
        target_r: &tgt_r,
    };
    let rep = UattRepeatabilityBaseline::deterministic(0.25, sr_hz, 0.0);
    verify_scale1_masking_at_sr(sr_hz, expected_n_fast, warmup, &pairs, &rep);
    let runner = TrainRunner::cpu();
    let (_, mut model) = run_pass1_probe(&in_l, &in_r, &tgt_l, &tgt_r, sr_hz, 128, 32)
        .expect("Pass 1 steep LPF 192k probe");
    let pass2_cfg = make_fast_pass2_config(sr_hz, warmup, 1);
    run_gated_pass3_warm_start(
        &runner,
        &mut model,
        &pairs,
        sr_hz,
        warmup,
        &rep,
        Pass3VarProOptions {
            skip_spectral_refine: true,
            ..Pass3VarProOptions::default()
        },
    );

    let p2d = run_pass2d_joint_ste_qat_with_repeatability(
        &runner,
        &mut model,
        &pairs,
        None,
        Some(&rep),
        Pass2OptConfig {
            use_progressive_matryoshka: true,
            use_pcgrad: true,
            qat_polish_steps: 2,
            ..pass2_cfg
        },
        None,
    )
    .expect("Pass 2D Joint 4-Tier STE-QAT 192k");
    assert_eq!(p2d.qat_polish_steps_run, 2);
    assert!(p2d.best_loss.is_finite());

    let _ = verify_pass5_monotone_invariants(sr_hz, &mut model, &pairs, warmup, &rep);
}
