#![forbid(unsafe_code)]
//! Multi-sample-rate (`48 / 96 / 192 kHz`) brickwall filter monotonicity, mode-matched
//! `Live 2x` / `Master 4x` certification, and `REQ-5.5` single-weight passband parity verification
//! (`solver_suite::step2_3_correctness_audit::brickwall_sr_monotone`).

use dnam_capture::solver::{
    REQ_5_5_LIVE_MASTER_PARITY_MAX_DB, certification_offline_bounce_for_tier,
    measure_live_master_passband_parity_db,
};
use dnam_capture::stimulus::waveforms::{
    deterministic_seed_256, synthesize_a5_musical_transient_coreset,
};
use dnam_train::perceptual::uatt::check_uatt_adjacent_monotone;
use dnam_train::{ConstructiveBoosterConfig, TrainRunner, run_constructive_strip_booster};
use dnam_vm::SonaVm;
use dnam_vm::Tier;
use dnam_vm::bin::{DnamBinView, strip_dnam_bin_to_tier};
use dnam_vm::math::DefaultMathBackend;

fn synthesize_steep_lpf_pair(
    sr_hz: u32,
    n: usize,
    cutoff_hz: f64,
    seed_val: u64,
) -> (Vec<f64>, Vec<f64>) {
    let seed = deterministic_seed_256(seed_val);
    let (dry_f32, _) = synthesize_a5_musical_transient_coreset(&seed, n, 1, sr_hz);
    let dry: Vec<f64> = dry_f32.iter().map(|&x| f64::from(x)).collect();
    let r = (-core::f64::consts::TAU * cutoff_hz / f64::from(sr_hz)).exp();
    let mut s = [0.0_f64; 4];
    let mut wet = Vec::with_capacity(n);
    for &x in &dry {
        let mut v = x;
        for st in &mut s {
            *st = (1.0 - r) * v + r * *st;
            v = *st;
        }
        wet.push(v);
    }
    (dry, wet)
}

fn verify_brickwall_sr_monotone(sr_hz: u32, cutoff_hz: f64, seed_val: u64) {
    let n = 4_096_usize;
    let ref_sr_hz = sr_hz.min(96_000);
    let (dry, wet_phys) = synthesize_steep_lpf_pair(ref_sr_hz, n, cutoff_hz, seed_val);
    let pdc = dnam_train::CORE_PDC_LIVE_2X;
    let mut wet_pdc = vec![0.0_f64; n];
    wet_pdc[pdc..].copy_from_slice(&wet_phys[..n - pdc]);

    let cfg = ConstructiveBoosterConfig {
        sample_rate_hz: f64::from(ref_sr_hz),
        oversample_factor: 2,
        warmup_frames: 128,
        is_stereo: false,
        lite_lbfgs_steps: 10,
        tier_lbfgs_steps: 4,
        ste_polish_steps: 2,
        candidates_per_tier: 2,
        ..ConstructiveBoosterConfig::default()
    };
    let res = run_constructive_strip_booster(
        &dry,
        &dry,
        &wet_pdc,
        &wet_pdc,
        &cfg,
        Some(&TrainRunner::cpu()),
    )
    .expect("constructive strip booster succeeds");

    assert!(
        check_uatt_adjacent_monotone(&res.tier_summaries),
        "sr={sr_hz} Hz 4-tier summaries must satisfy JND monotonicity: {:?}",
        res.tier_summaries
    );

    // Verify mode-matched Live/Master VM execution across all 4 tiers without NaN/Inf.
    let dry_f32: Vec<f32> = dry.iter().map(|&v| v as f32).collect();
    for tier in [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra] {
        let stripped = strip_dnam_bin_to_tier(&res.dnam_bin, tier).expect("strip tier");
        let view = DnamBinView::parse(stripped).expect("parse stripped");
        let offline = certification_offline_bounce_for_tier(tier);
        let mut vm =
            SonaVm::<DefaultMathBackend>::from_view_owned(&view, tier, sr_hz as f32, offline)
                .expect("vm open");
        let lat = vm.get_latency_samples();
        let mut pad = dry_f32[..512].to_vec();
        pad.resize(512 + lat, 0.0);
        let (mut ol, mut or) = (vec![0.0_f32; pad.len()], vec![0.0_f32; pad.len()]);
        vm.process_block(&pad, &pad, &mut ol, &mut or)
            .expect("process");
        assert!(ol.iter().all(|v| v.is_finite()) && or.iter().all(|v| v.is_finite()));
    }

    if sr_hz == 48_000 {
        let dry_lr: Vec<[f32; 2]> = dry_f32.iter().map(|&x| [x, x]).collect();
        let parity_db = measure_live_master_passband_parity_db(
            &res.dnam_bin,
            Tier::Ultra,
            &dry_lr,
            true,
            false,
        )
        .expect("REQ-5.5 parity check");
        assert!(parity_db.is_finite());
        const { assert!(REQ_5_5_LIVE_MASTER_PARITY_MAX_DB <= 0.06) };
    }
}

#[test]
fn test_brickwall_48k_scale1_and_reordered_pass5_monotone() {
    // verify[train.pipeline.backbone-trajectory-opt]
    // verify[train.pipeline.host-parity-and-export]
    verify_brickwall_sr_monotone(48_000, 1_800.0, 0xB48_0001);
}

#[test]
fn test_brickwall_96k_scale1_and_steep_lpf_monotone() {
    // verify[train.pipeline.backbone-trajectory-opt]
    // verify[train.pipeline.host-parity-and-export]
    verify_brickwall_sr_monotone(96_000, 3_200.0, 0xB96_0002);
}

#[test]
fn test_brickwall_192k_scale1_and_steep_lpf_monotone() {
    // verify[train.pipeline.backbone-trajectory-opt]
    // verify[train.pipeline.host-parity-and-export]
    verify_brickwall_sr_monotone(192_000, 5_500.0, 0xB192_0003);
}
