#![forbid(unsafe_code)]

use core::f64::consts::TAU;

use dnam_train::perceptual::UattEvaluator;
use dnam_train::{
    Pass1ProbeConfig, Pass2OptConfig, Pass5EmitConfig, StereoTrainingPairs, TrainRunner,
    run_pass1_probe_with_hint, run_pass2_optimize, run_pass3_varpro_readout,
    run_pass5_emit_and_certify,
};

#[test]
#[ignore = "8192-sample Pass-1/2/3/5 LTI ERB36 convergence test (31s debug); run via moon run train:qualify"]
fn test_pass3_lti_4tap_erb36_ltas_below_010() {
    let sr = 48_000.0_f64;
    let n = 8_192_usize;
    let w = 128_usize;
    let mut in_l = vec![0.0_f64; n];
    let mut rng = 0x5A17_C0DE_1234_5678_u64;
    for (i, dst) in in_l.iter_mut().enumerate() {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let white = ((rng >> 33) as f64) / ((1_u64 << 31) as f64) - 1.0;
        let t = (i as f64) / sr;
        *dst = 0.20 * white
            + 0.12 * (TAU * 110.0 * t).sin()
            + 0.10 * (TAU * 1_200.0 * t).sin()
            + 0.10 * (TAU * 16_500.0 * t).sin()
            + 0.08 * (TAU * 18_500.0 * t).sin();
    }
    let in_r = in_l.clone();
    let mut tgt_l = vec![0.0_f64; n];
    let mut tgt_r = vec![0.0_f64; n];
    for t in 0..n {
        tgt_l[t] = 0.72 * in_l[t] + if t >= 2 { 0.14 * in_l[t - 2] } else { 0.0 };
        tgt_r[t] = (if t >= 1 { 0.68 * in_l[t - 1] } else { 0.0 })
            - (if t >= 3 { 0.11 * in_l[t - 3] } else { 0.0 });
    }

    let runner = TrainRunner::cpu();
    let mut model = run_pass1_probe_with_hint(
        &in_l,
        &in_r,
        &tgt_l,
        &tgt_r,
        Pass1ProbeConfig {
            sample_rate_hz: sr,
            max_fir_taps: 128,
            max_kautz_pairs: 32,
            hint: None,
        },
    )
    .unwrap()
    .model;
    let p2_cfg = Pass2OptConfig {
        num_prescreen_seeds: 16,
        top_k_seeds: 1,
        max_epochs: 2,
        sample_rate_hz: sr,
        warmup_frames: w,
        active_quads: 10,
        use_progressive_matryoshka: true,
        adamw_steps: 4,
        ssbroyden_block_iters: 2,
        diminishing_patience: 2,
        qat_polish_steps: 1,
        ..Pass2OptConfig::browser_webgpu(sr, w)
    };
    let p2_pairs = StereoTrainingPairs {
        in_l: &in_l,
        in_r: &in_r,
        target_l: &tgt_l,
        target_r: &tgt_r,
    };
    let mut p2_clone = model.clone();
    let p2_out = run_pass2_optimize(&runner, &mut p2_clone, &p2_pairs, p2_cfg, None).unwrap();
    assert!(
        p2_clone
            .core_quads
            .iter()
            .all(|q| q.adaa_drive.iter().all(|&d| d.abs() <= 1.0e-12)),
        "Pass 2 must keep LTI 4-tap linear-only (best_besr={:.2})",
        p2_out.best_besr_db
    );
    model.oversample_upper_tiers_2x = false;
    let rep =
        run_pass3_varpro_readout(&runner, &mut model, &in_l, &in_r, &tgt_l, &tgt_r, w).unwrap();
    let p5 = run_pass5_emit_and_certify(
        &mut model,
        &in_l,
        &in_r,
        &tgt_l,
        &tgt_r,
        w,
        Pass5EmitConfig::default(),
    )
    .unwrap();

    let eval_l =
        UattEvaluator::new(&in_l[w..n], &tgt_l[w..n], &tgt_l[w..n], sr, 0.0, false).unwrap();
    let mut ws_l = eval_l.new_workspace();
    let mut ltas_l = [0.0_f64; 4];
    let mut pl_l = [0.0_f64; 4];
    for (ti, tier) in [
        dnam_vm::Tier::Lite,
        dnam_vm::Tier::Full,
        dnam_vm::Tier::Pro,
        dnam_vm::Tier::Ultra,
    ]
    .into_iter()
    .enumerate()
    {
        let pred = &p5.vm_renders[ti].0[w..n];
        let sum = eval_l
            .evaluate_with_workspace(tier, pred, pred, false, &mut ws_l)
            .unwrap();
        ltas_l[ti] = sum.domains.tone_ltas_db;
        pl_l[ti] = sum.domains.phase_lock_db;
    }
    assert!(
        ltas_l[3] <= 0.10,
        "Ultra ch0 tone_ltas_db={:.4} > 0.10 (active_fir_taps={}, active_k={}, ltas={ltas_l:?}, pl={pl_l:?}, rep_mse={:?}, ov={:?})",
        ltas_l[3],
        model.active_fir_taps,
        model.active_kautz_pairs,
        rep.tier_mse,
        model.prefix_override_needed,
    );
}
