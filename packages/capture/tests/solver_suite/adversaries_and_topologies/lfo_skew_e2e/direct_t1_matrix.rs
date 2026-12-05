#![forbid(unsafe_code)]

use dnam_capture::stimulus::physics_probe::{
    StarAudioProbeInput, StarPhysicsAnalysis, extract_star_physics_from_input,
};
use dnam_capture::stimulus::{
    ADAPTIVE_FRAME_SAMPLES, BatchStimulusOptions, PEDESTAL_BIN_MONO, TopologyProbeMode,
    build_disjoint_comb_schedule, generate_stimulus_batch,
};
use dnam_capture::{DistillationTarget, StemResponse};
use dnam_fixtures::{
    BlackBoxModel, Chain01SymmetricOd, Chain07StereoChorusAndRotary,
    Chain08LongBbdEchoAnd30sShimmer, Chain09La2aOpticalCompressor,
    Chain10Oc2OctaveDividerAndRingMod, Chain16GranularPitchShimmer, Chain17BarberpoleSweep,
    FixtureBitDepth, MainsHumAndNoiseFloorDecorator,
};

pub(crate) use super::direct_t1_models::Leslie122Target;
use super::direct_t1_models::{
    COMB_OFFSET_48K, CORESET_WITH_SETTLE_48K, FixedControlsWrapper, LFO_PROBE_START_48K,
    ProbeRigKind, ProbeRigModel, StereoHaasWrapper, TAIL_OFFSET_48K,
};
use super::targets::SyntheticStaticNonlinearTiltHaasTarget;
use super::{BlackBoxDistillationAdapter, manifest_for_fixture};

fn run_direct_probe<M: BlackBoxModel>(
    model: M,
    topology_mode: TopologyProbeMode,
    seed: u64,
) -> StarPhysicsAnalysis {
    let manifest = manifest_for_fixture(&model, 0);
    let batch = generate_stimulus_batch(
        &manifest,
        &BatchStimulusOptions {
            sample_rate_hz: 48_000,
            topology_mode,
            prefer_mode_b: false,
            master_seed: seed,
        },
    )
    .unwrap();
    let mut adapter = BlackBoxDistillationAdapter::from_model(model);
    let stim = &batch.stems[0];
    let resp: StemResponse = adapter.render_stem(stim).unwrap();
    let dry_l = &stim.in_1;
    let dry_r = stim.in_2.as_deref();
    let wet_l = &resp.out_1;
    let wet_r = resp.out_2.as_deref();
    let c_end = CORESET_WITH_SETTLE_48K.min(dry_l.len()).min(wet_l.len());
    let comb_end = (COMB_OFFSET_48K + ADAPTIVE_FRAME_SAMPLES)
        .min(dry_l.len())
        .min(wet_l.len());
    let tail_end = (TAIL_OFFSET_48K + 8 * ADAPTIVE_FRAME_SAMPLES).min(wet_l.len());
    let lfo_common = dry_l
        .len()
        .min(wet_l.len())
        .saturating_sub(LFO_PROBE_START_48K);
    assert!(
        lfo_common >= 48_000,
        "missing 192k LFO probe in generated batch"
    );
    let e = LFO_PROBE_START_48K + lfo_common;
    let sched = build_disjoint_comb_schedule(
        48_000,
        matches!(topology_mode, TopologyProbeMode::TrueStereo2To2),
        Some(PEDESTAL_BIN_MONO),
        &std::collections::BTreeSet::new(),
        &[],
    );
    extract_star_physics_from_input(&StarAudioProbeInput {
        coreset_dry_l: &dry_l[..c_end],
        coreset_dry_r: dry_r.map(|r| &r[..c_end.min(r.len())]),
        coreset_wet_l: &wet_l[..c_end],
        coreset_wet_r: wet_r.map(|r| &r[..c_end.min(r.len())]),
        comb_dry_l: &dry_l[COMB_OFFSET_48K..comb_end],
        comb_wet_l: &wet_l[COMB_OFFSET_48K..comb_end],
        comb_wet_r: wet_r.map(|r| &r[COMB_OFFSET_48K.min(r.len())..comb_end.min(r.len())]),
        tail_wet_l: &wet_l[TAIL_OFFSET_48K..tail_end],
        tail_wet_r: wet_r.map(|r| &r[TAIL_OFFSET_48K.min(r.len())..tail_end.min(r.len())]),
        lfo_probe_dry_l: Some(&dry_l[LFO_PROBE_START_48K..e]),
        lfo_probe_wet_l: Some(&wet_l[LFO_PROBE_START_48K..e]),
        lfo_probe_wet_r: wet_r
            .filter(|r| r.len() >= e)
            .map(|r| &r[LFO_PROBE_START_48K..e]),
        carrier_bins: &sched.carrier_bins,
    })
}

fn assert_exact_lfos(label: &str, phys: &StarPhysicsAnalysis, want: &[f64], tol_hz: f64) {
    let got = &phys.extracted.lfo_freqs_hz;
    assert_eq!(
        got.len(),
        want.len(),
        "{label}: expected {want:?}, got {got:?}"
    );
    for &w in want {
        assert!(
            got.iter().any(|&g| (f64::from(g) - w).abs() <= tol_hz),
            "{label}: missing {w} Hz (+/- {tol_hz}) in {got:?}"
        );
    }
}

#[test]
fn test_t1_direct_static_ti_chain01_and_chain09_matrix() {
    for seed in 0x51A0_0001_u64..=0x51A0_000A {
        let phys = run_direct_probe(Chain01SymmetricOd::new(), TopologyProbeMode::Mono1To1, seed);
        assert_exact_lfos(&format!("Chain01 seed={seed:#x}"), &phys, &[], 0.15);
    }
    let hardclip = run_direct_probe(
        SyntheticStaticNonlinearTiltHaasTarget::new(),
        TopologyProbeMode::TrueStereo2To2,
        0x51A0_0010,
    );
    assert_exact_lfos("Chain01 HardClip/Haas37", &hardclip, &[], 0.15);

    for lag in [37_usize, 600] {
        let phys = run_direct_probe(
            StereoHaasWrapper::new(Chain01SymmetricOd::new(), lag),
            TopologyProbeMode::TrueStereo2To2,
            0x51A0_0020 + lag as u64,
        );
        assert_exact_lfos(&format!("Chain01+Haas{lag}"), &phys, &[], 0.15);
    }
    for sr in [44_100_u32, 96_000] {
        let phys = run_direct_probe(
            Chain01SymmetricOd::with_format(sr, FixtureBitDepth::Float32),
            TopologyProbeMode::Mono1To1,
            0x51A0_0030 + u64::from(sr),
        );
        assert_exact_lfos(&format!("Chain01 sr={sr}"), &phys, &[], 0.15);
    }
    for f_hum in [50.0_f64, 60.0] {
        for amp in [0.001_258_9_f64, 0.01] {
            let mut m = MainsHumAndNoiseFloorDecorator::new(Chain01SymmetricOd::new(), f_hum);
            m.hum_amp = amp;
            let phys = run_direct_probe(m, TopologyProbeMode::Mono1To1, 0x51A0_0040);
            assert_exact_lfos(
                &format!("Chain01+Hum {f_hum}Hz amp={amp}"),
                &phys,
                &[],
                0.15,
            );
        }
    }
    for sr in [48_000_u32, 44_100, 96_000] {
        for (ctrls, sw) in [(vec![0.0_f32, 0.0], vec![0_u8]), (vec![0.9, 0.2], vec![1])] {
            let m = FixedControlsWrapper::new(
                Chain09La2aOpticalCompressor::with_format(sr, FixtureBitDepth::Float32),
                ctrls.clone(),
                sw.clone(),
            );
            let phys = run_direct_probe(m, TopologyProbeMode::Mono1To1, 0x51A0_0900);
            assert_exact_lfos(&format!("Chain09 sr={sr} {ctrls:?}"), &phys, &[], 0.15);
        }
    }
}

fn assert_chain07_slow_pert_seeds(seeds: std::ops::RangeInclusive<u64>) {
    for seed in seeds {
        let phys = run_direct_probe(
            Chain07StereoChorusAndRotary::new(),
            TopologyProbeMode::TrueStereo2To2,
            seed,
        );
        assert_exact_lfos(
            &format!("Chain07 Slow_Pert {seed:#x}"),
            &phys,
            &[0.8, 2.0, 3.0],
            0.16,
        );
    }
}

#[test]
fn test_t1_direct_chain07_slow_pert_seeds_1_to_5_matrix() {
    assert_chain07_slow_pert_seeds(0xC707_0001_u64..=0xC707_0005);
}

#[test]
fn test_t1_direct_chain07_slow_pert_seeds_6_to_10_matrix() {
    assert_chain07_slow_pert_seeds(0xC707_0006_u64..=0xC707_000A);
}

#[test]
fn test_t1_direct_chain07_variants_matrix() {
    let slow_hi = run_direct_probe(
        FixedControlsWrapper::new(
            Chain07StereoChorusAndRotary::new(),
            vec![1.0, 0.0, 0.0],
            vec![0],
        ),
        TopologyProbeMode::TrueStereo2To2,
        0xC707_0010,
    );
    assert_exact_lfos("Chain07 Slow_RateHi", &slow_hi, &[1.1, 2.0, 3.0], 0.16);

    let fast = run_direct_probe(
        FixedControlsWrapper::new(
            Chain07StereoChorusAndRotary::new(),
            vec![0.0, 0.0, 0.0],
            vec![1],
        ),
        TopologyProbeMode::TrueStereo2To2,
        0xC707_0011,
    );
    assert_exact_lfos("Chain07 Fast", &fast, &[6.3, 2.0, 3.0], 0.25);

    let inertia = run_direct_probe(
        FixedControlsWrapper::new(
            Chain07StereoChorusAndRotary::new(),
            vec![0.0, 0.8, 0.8],
            vec![0],
        ),
        TopologyProbeMode::TrueStereo2To2,
        0xC707_0012,
    );
    assert_exact_lfos("Chain07 Inertia", &inertia, &[0.8, 2.0, 3.0], 0.16);
}

#[test]
fn test_t1_direct_leslie122_nominal_and_rate_matrix() {
    let off = run_direct_probe(
        Leslie122Target::new(0.8, 6.7, false),
        TopologyProbeMode::TrueStereo2To2,
        0xBB00_0000,
    );
    assert_exact_lfos("Leslie122 Off", &off, &[], 0.15);

    let nom = run_direct_probe(
        Leslie122Target::new(0.8, 6.7, true),
        TopologyProbeMode::TrueStereo2To2,
        0xBB00_0001,
    );
    assert_exact_lfos("Leslie122 Nom", &nom, &[0.8, 6.7], 0.15);

    let lo5 = run_direct_probe(
        Leslie122Target::new(0.76, 6.365, true),
        TopologyProbeMode::TrueStereo2To2,
        0xBB00_0002,
    );
    assert_exact_lfos("Leslie122 -5%", &lo5, &[0.76, 6.365], 0.15);

    let hi5 = run_direct_probe(
        Leslie122Target::new(0.84, 7.035, true),
        TopologyProbeMode::TrueStereo2To2,
        0xBB00_0003,
    );
    assert_exact_lfos("Leslie122 +5%", &hi5, &[0.84, 7.035], 0.15);
}

#[test]
fn test_t1_direct_leslie122_perturbations_and_hum_matrix() {
    let mut phase_pert = Leslie122Target::new(0.8, 6.7, true);
    phase_pert.ph_d = 1.9;
    phase_pert.ph_h = 2.7;
    assert_exact_lfos(
        "Leslie122 PhasePert",
        &run_direct_probe(phase_pert, TopologyProbeMode::TrueStereo2To2, 0xBB00_0004),
        &[0.8, 6.7],
        0.15,
    );

    let mut mix_pert = Leslie122Target::new(0.8, 6.7, true);
    mix_pert.mix = 0.65;
    assert_exact_lfos(
        "Leslie122 MixPert",
        &run_direct_probe(mix_pert, TopologyProbeMode::TrueStereo2To2, 0xBB00_0005),
        &[0.8, 6.7],
        0.15,
    );

    for amp in [0.001_258_9_f64, 0.01] {
        let mut hum =
            MainsHumAndNoiseFloorDecorator::new(Leslie122Target::new(0.8, 6.7, true), 60.0);
        hum.hum_amp = amp;
        assert_exact_lfos(
            &format!("Leslie122+Hum amp={amp}"),
            &run_direct_probe(hum, TopologyProbeMode::TrueStereo2To2, 0xBB00_0006),
            &[0.8, 6.7],
            0.15,
        );
    }
}

#[test]
fn test_t1_direct_brake_matrix() {
    for (seed, is_tri) in [(0xC420_0001_u64, false), (0xB8A0_0004, true)] {
        let phys = run_direct_probe(
            ProbeRigModel::new(ProbeRigKind::Brake {
                f_brk: 0.4,
                head_frac: 0.35,
                steady: Some((2.30, is_tri)),
            }),
            TopologyProbeMode::TrueStereo2To2,
            seed,
        );
        assert_exact_lfos(
            &format!("BrakedWithTri is_tri={is_tri}"),
            &phys,
            &[2.30],
            0.15,
        );
        assert_eq!(
            phys.metadata.get("phys_lfo_brake").and_then(|v| v.as_f64()),
            Some(1.0)
        );
    }
    for hf in [0.30_f64, 0.35, 0.40] {
        let phys = run_direct_probe(
            ProbeRigModel::new(ProbeRigKind::Brake {
                f_brk: 2.0,
                head_frac: hf,
                steady: None,
            }),
            TopologyProbeMode::TrueStereo2To2,
            0xB8A0_0010,
        );
        assert_exact_lfos(&format!("BrakedSolo hf={hf}"), &phys, &[], 0.15);
    }
}

#[test]
fn test_t1_direct_biphase_and_harmtrem_matrix() {
    for (label, kind, want) in [
        (
            "BiPhase DualTilt",
            ProbeRigKind::BiPhaseDualTilt { f1: 1.3, f2: 3.7 },
            vec![1.3, 3.7],
        ),
        (
            "BiPhase AP4",
            ProbeRigKind::BiPhaseAp4 { f1: 0.8, f2: 6.7 },
            vec![0.8, 6.7],
        ),
        (
            "HarmTrem [3.70, 1.80]",
            ProbeRigKind::HarmTrem {
                f_lo: 3.70,
                f_hi: 1.80,
            },
            vec![3.70, 1.80],
        ),
        (
            "HarmTrem [3.70, 2.00]",
            ProbeRigKind::HarmTrem {
                f_lo: 3.70,
                f_hi: 2.00,
            },
            vec![3.70, 2.00],
        ),
        (
            "HarmTrem [3.70, 1.71]",
            ProbeRigKind::HarmTrem {
                f_lo: 3.70,
                f_hi: 1.71,
            },
            vec![3.70, 1.71],
        ),
    ] {
        let phys = run_direct_probe(
            ProbeRigModel::new(kind),
            TopologyProbeMode::TrueStereo2To2,
            0x51A0_1000,
        );
        assert_exact_lfos(label, &phys, &want, 0.15);
    }
}

#[test]
fn test_t1_direct_chorus_and_indep_1f2f_matrix() {
    for (label, kind, want) in [
        (
            "CHORUS_9.6 StereoITD",
            ProbeRigKind::Chorus96 { stereo_itd: true },
            vec![9.6],
        ),
        (
            "CHORUS_9.6 Mono50",
            ProbeRigKind::Chorus96 { stereo_itd: false },
            vec![9.6],
        ),
        (
            "Indep_1f2f [1.1, 2.2]",
            ProbeRigKind::Indep1f2f { f1: 1.1, f2: 2.2 },
            vec![1.1, 2.2],
        ),
        (
            "Indep_1f2f [1.4, 5.2]",
            ProbeRigKind::Indep1f2f { f1: 1.4, f2: 5.2 },
            vec![1.4, 5.2],
        ),
        (
            "Indep_1f2f [1.7, 3.4]",
            ProbeRigKind::Indep1f2f { f1: 1.7, f2: 3.4 },
            vec![1.7, 3.4],
        ),
    ] {
        let phys = run_direct_probe(
            ProbeRigModel::new(kind),
            TopologyProbeMode::TrueStereo2To2,
            0x51A0_1000,
        );
        assert_exact_lfos(label, &phys, &want, 0.15);
    }
}

#[test]
fn test_t1_direct_skew_matrix() {
    for (beta, is_sin) in [(0.72, false), (-0.72, false), (0.72, true), (-0.72, true)] {
        let phys = run_direct_probe(
            ProbeRigModel::new(ProbeRigKind::Skew {
                hz: 1.3,
                beta,
                is_sin,
            }),
            TopologyProbeMode::TrueStereo2To2,
            0x51A0_2000,
        );
        assert_exact_lfos(
            &format!("Skew beta={beta} sin={is_sin}"),
            &phys,
            &[1.3],
            0.15,
        );
        let sk = phys
            .metadata
            .get("phys_lfo_skew_0")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        assert!(
            sk * beta > 0.0 && sk.abs() > 0.35,
            "beta={beta} is_sin={is_sin} got sk={sk}"
        );
    }
}

#[test]
fn test_t1_direct_aperiodic_fallback_matrix() {
    // Aperiodic fallback check on Leslie122 & Chain01 via deterministic white-noise 4.0 s segment
    let n = 192_000_usize;
    let mut s = 0xCAFE_BABE_9001_0001_u64;
    let noise: Vec<f32> = (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((((s >> 40) as f64) / ((1_u32 << 24) as f64) - 0.5) * 0.34) as f32
        })
        .collect();
    let mut leslie = Leslie122Target::new(0.8, 6.7, true);
    let (mut wl, mut wr) = (vec![0.0_f32; n], vec![0.0_f32; n]);
    for (i, &x) in noise.iter().enumerate() {
        let mut out = [0.0_f32; 2];
        leslie.process_frame(&[x, x], &mut out, &[], &[]);
        (wl[i], wr[i]) = (out[0], out[1]);
    }
    let ap_leslie = extract_star_physics_from_input(&StarAudioProbeInput {
        coreset_dry_l: &noise[..13_824],
        coreset_dry_r: None,
        coreset_wet_l: &wl[..13_824],
        coreset_wet_r: Some(&wr[..13_824]),
        comb_dry_l: &[],
        comb_wet_l: &[],
        comb_wet_r: None,
        tail_wet_l: &[],
        tail_wet_r: None,
        lfo_probe_dry_l: Some(&noise),
        lfo_probe_wet_l: Some(&wl),
        lfo_probe_wet_r: Some(&wr),
        carrier_bins: &[2, 3, 4],
    });
    assert_exact_lfos(
        "Aperiodic fallback Leslie122",
        &ap_leslie,
        &[0.8, 6.7],
        0.15,
    );

    let mut c1 = Chain01SymmetricOd::new();
    let mut c1_w = vec![0.0_f32; n];
    for (i, &x) in noise.iter().enumerate() {
        let mut out = [0.0_f32; 1];
        c1.process_frame(&[x], &mut out, &[], &[]);
        c1_w[i] = out[0];
    }
    let ap_c1 = extract_star_physics_from_input(&StarAudioProbeInput {
        coreset_dry_l: &noise[..13_824],
        coreset_dry_r: None,
        coreset_wet_l: &c1_w[..13_824],
        coreset_wet_r: None,
        comb_dry_l: &[],
        comb_wet_l: &[],
        comb_wet_r: None,
        tail_wet_l: &[],
        tail_wet_r: None,
        lfo_probe_dry_l: Some(&noise),
        lfo_probe_wet_l: Some(&c1_w),
        lfo_probe_wet_r: None,
        carrier_bins: &[2, 3, 4],
    });
    assert_exact_lfos("Aperiodic fallback Chain01", &ap_c1, &[], 0.15);
}

#[test]
fn test_t1_direct_probe_b_shimmer_matrix() {
    // Probe B: Shimmer64Hz_LeakGuard (lin, tanh 3x, tanh 6x -> []) & Active (1.5 Hz @ 0.35/0.10)
    for nl_gain in [0.0_f64, 3.0, 6.0] {
        let phys = run_direct_probe(
            ProbeRigModel::new(ProbeRigKind::Shimmer64 {
                nl_gain,
                lfo_depth: 0.0,
            }),
            TopologyProbeMode::Mono1To1,
            0xB064_0001,
        );
        assert_exact_lfos(
            &format!("Shimmer64Hz_LeakGuard nl={nl_gain}"),
            &phys,
            &[],
            0.15,
        );
    }
    for depth in [0.35_f64, 0.10] {
        let phys = run_direct_probe(
            ProbeRigModel::new(ProbeRigKind::Shimmer64 {
                nl_gain: 0.0,
                lfo_depth: depth,
            }),
            TopologyProbeMode::Mono1To1,
            0xB064_0010,
        );
        assert_exact_lfos(
            &format!("Shimmer64Hz_Active depth={depth}"),
            &phys,
            &[1.5],
            0.15,
        );
    }
}

#[test]
fn test_t1_direct_opt_ramp_and_chorus_shimmer_matrix() {
    // OpT_64Hz_Ramp_Shimmer -> [], OpT_40Hz_Ramp -> []
    for rate_hz in [64.0_f64, 40.0] {
        let ramp = run_direct_probe(
            ProbeRigModel::new(ProbeRigKind::OpTGrainRamp { rate_hz }),
            TopologyProbeMode::TrueStereo2To2,
            0xB064_0030,
        );
        assert_exact_lfos(&format!("OpT_{rate_hz}Hz_Ramp"), &ramp, &[], 0.15);
    }

    // Chorus9.6 + Shimmer64 -> [9.6]
    let ch_sh = run_direct_probe(
        ProbeRigModel::new(ProbeRigKind::Chorus96Shimmer64),
        TopologyProbeMode::TrueStereo2To2,
        0xB064_0020,
    );
    assert_exact_lfos("Chorus9.6+Shimmer64", &ch_sh, &[9.6], 0.15);
}

#[test]
fn test_t1_direct_chain16_granular_shimmer_matrix() {
    // Chain-16 granular pitch shimmer (20/35/80 ms, +/-12 st -> [])
    for (label, pitch_u, grain_u) in [
        ("Chain16_35ms_+12", 0.5_f32, -0.5_f32),
        ("Chain16_20ms_+12", 0.5_f32, -1.0_f32),
        ("Chain16_20ms_-12", -0.5_f32, -1.0_f32),
        ("Chain16_80ms_+12", 0.5_f32, 1.0_f32),
    ] {
        let m = FixedControlsWrapper::new(
            Chain16GranularPitchShimmer::new(),
            vec![pitch_u, grain_u, 0.5, 0.5],
            vec![1],
        );
        let phys = run_direct_probe(m, TopologyProbeMode::TrueStereo2To2, 0xC160_0001);
        assert_exact_lfos(label, &phys, &[], 0.15);
    }
}

#[test]
fn test_t1_direct_chain08_chain10_chain17_matrix() {
    // Chain-10 OC-2 Octavia & RingMod -> []
    for (label, sw) in [("Chain10_Octavia", 0_u8), ("Chain10_RingMod", 1_u8)] {
        let m = FixedControlsWrapper::new(
            Chain10Oc2OctaveDividerAndRingMod::new(),
            vec![0.0, 0.2, -0.2],
            vec![sw],
        );
        let phys = run_direct_probe(m, TopologyProbeMode::Mono1To1, 0xC100_0001);
        assert_exact_lfos(label, &phys, &[], 0.15);
    }

    // Chain-08 Long BBD Echo + 30s Shimmer (fb=0.0, fb=0.8 -> []) & Chain-17 Barberpole (-> [3.6])
    for fb_u in [0.0_f32, 0.8] {
        let m = FixedControlsWrapper::new(
            Chain08LongBbdEchoAnd30sShimmer::new(),
            vec![0.0, fb_u, 0.0],
            vec![],
        );
        let phys = run_direct_probe(m, TopologyProbeMode::TrueStereo2To2, 0xC080_0001);
        assert_exact_lfos(&format!("Chain08 fb={fb_u}"), &phys, &[], 0.15);
    }
    let c17 = run_direct_probe(
        Chain17BarberpoleSweep::new(),
        TopologyProbeMode::TrueStereo2To2,
        0xC170_0001,
    );
    assert_exact_lfos("Chain17BarberpoleSweep", &c17, &[3.6], 0.16);
}
