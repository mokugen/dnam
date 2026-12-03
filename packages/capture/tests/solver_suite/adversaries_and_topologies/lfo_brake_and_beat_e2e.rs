#![forbid(unsafe_code)]

use dnam_capture::proj::DnamProjView;
use dnam_capture::stimulus::{
    BatchStimulusOptions, TopologyProbeMode, generate_stimulus_batch, solve_from_responses,
};
use dnam_capture::{DistillationTarget, StemResponse};
use dnam_engine::provenance::DefaultCryptoProvider;
use dnam_fixtures::BlackBoxModel;

use super::{BlackBoxDistillationAdapter, manifest_for_fixture};

/// Aligns braked LFO deceleration schedules to `lfo_probe_start = 78_336` in `batch/solve.rs`.
const LFO_PROBE_START_48K: usize = 78_336;
const LFO_PROBE_LEN_48K: f64 = 192_000.0;

#[derive(Clone, Debug)]
struct SyntheticLfoAdversaryConfig {
    am_hz: f64,
    am_depth: f64,
    am_skew: f64,
    is_sin_am: bool,
    am_phi0: f64,
    am2_hz: f64,
    am_additive: bool,
    lpf_hz: Option<f64>,
    sandwich_asym_clip: bool,
    brake_head_frac: Option<f64>,
    tilt_hz: f64,
    tilt_depth: f64,
    pan_hz: f64,
    pan_depth: f64,
    haas_samples: f64,
    chorus_hz: f64,
    chorus_depth: f64,
}

impl Default for SyntheticLfoAdversaryConfig {
    fn default() -> Self {
        Self {
            am_hz: 0.0,
            am_depth: 0.28,
            am_skew: 0.0,
            is_sin_am: true,
            am_phi0: 0.4,
            am2_hz: 0.0,
            am_additive: false,
            lpf_hz: None,
            sandwich_asym_clip: false,
            brake_head_frac: None,
            tilt_hz: 0.0,
            tilt_depth: 0.35,
            pan_hz: 0.0,
            pan_depth: 0.26,
            haas_samples: 18.0,
            chorus_hz: 0.0,
            chorus_depth: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
struct SyntheticLfoAdversaryTarget {
    cfg: SyntheticLfoAdversaryConfig,
    sample_rate_hz: u32,
    t_idx: usize,
    ph_am: f64,
    z_lp_l: f64,
    z_lp_r: f64,
    lp_z1: f64,
    lp_z2: f64,
    hpf_z1: f64,
    hpf_z2: f64,
    delay_ring: Vec<f64>,
    write_pos: usize,
}

impl SyntheticLfoAdversaryTarget {
    fn new(cfg: SyntheticLfoAdversaryConfig) -> Self {
        Self {
            cfg,
            sample_rate_hz: 48_000,
            t_idx: 0,
            ph_am: 0.0,
            z_lp_l: 0.0,
            z_lp_r: 0.0,
            lp_z1: 0.0,
            lp_z2: 0.0,
            hpf_z1: 0.0,
            hpf_z2: 0.0,
            delay_ring: vec![0.0; 256],
            write_pos: 0,
        }
    }
}

impl BlackBoxModel for SyntheticLfoAdversaryTarget {
    fn reset(&mut self) {
        self.t_idx = 0;
        self.ph_am = self.cfg.am_phi0;
        self.z_lp_l = 0.0;
        self.z_lp_r = 0.0;
        self.lp_z1 = 0.0;
        self.lp_z2 = 0.0;
        self.hpf_z1 = 0.0;
        self.hpf_z2 = 0.0;
        self.delay_ring.fill(0.0);
        self.write_pos = 0;
    }

    fn metadata(&self) -> dnam_fixtures::FixtureDeviceMetadata {
        dnam_fixtures::FixtureDeviceMetadata {
            id: "synthetic_lfo_adversary_400hz_r_hpf",
            name: "synthetic_lfo_adversary_400hz_r_hpf",
            category: "modulation",
            sample_rate_hz: self.sample_rate_hz,
            bit_depth: dnam_fixtures::FixtureBitDepth::Float32,
            expected_tail_ms: 25.0,
            supports_tempo_sync: false,
            controls: &[],
            switches: &[],
        }
    }

    fn set_sample_rate_hz(&mut self, sample_rate_hz: u32) {
        self.sample_rate_hz = dnam_fixtures::clamp_sample_rate_hz(sample_rate_hz);
        self.reset();
    }

    fn num_inputs(&self) -> usize {
        2
    }

    fn num_outputs(&self) -> usize {
        2
    }

    fn process_frame(
        &mut self,
        inputs: &[f32],
        outputs: &mut [f32],
        _controls: &[f32],
        _switches: &[u8],
    ) {
        let sr64 = f64::from(self.sample_rate_hz.max(8_000));
        let t = (self.t_idx as f64) / sr64;
        let k = (core::f64::consts::PI * 400.0 / sr64).tan();
        let k2 = k * k;
        let inv_q = core::f64::consts::SQRT_2;
        let dn = 1.0 + k * inv_q + k2;
        let (b0, b1, b2, a1, a2) = (
            1.0 / dn,
            -2.0 / dn,
            1.0 / dn,
            2.0 * (k2 - 1.0) / dn,
            (1.0 - k * inv_q + k2) / dn,
        );

        let d_raw = f64::from(inputs.first().copied().unwrap_or(0.0));
        let d = if self.cfg.sandwich_asym_clip || self.cfg.lpf_hz.is_some() {
            let fc = if self.cfg.sandwich_asym_clip {
                1500.0
            } else {
                self.cfg.lpf_hz.unwrap_or(1500.0)
            };
            let kl = (core::f64::consts::PI * fc / sr64).tan();
            let kl2 = kl * kl;
            let dl = 1.0 + kl * inv_q + kl2;
            let pre = if self.cfg.sandwich_asym_clip {
                (3.6 * d_raw + 0.06).clamp(-0.32, 0.41) - 0.06
            } else {
                d_raw
            };
            let y = (kl2 / dl) * pre + self.lp_z1;
            self.lp_z1 = (2.0 * kl2 / dl) * pre - (2.0 * (kl2 - 1.0) / dl) * y + self.lp_z2;
            self.lp_z2 = (kl2 / dl) * pre - ((1.0 - kl * inv_q + kl2) / dl) * y;
            if self.cfg.sandwich_asym_clip {
                (2.2 * y + 0.04).clamp(-0.40, 0.45) - 0.04
            } else {
                y
            }
        } else {
            d_raw
        };
        self.z_lp_l += 0.30 * (d - self.z_lp_l);
        let r_hp = b0 * d + self.hpf_z1;
        self.hpf_z1 = b1 * d - a1 * r_hp + self.hpf_z2;
        self.hpf_z2 = b2 * d - a2 * r_hp;
        self.z_lp_r += 0.30 * (r_hp - self.z_lp_r);

        let tilt = if self.cfg.tilt_hz > 0.0 {
            self.cfg.tilt_depth * (core::f64::consts::TAU * self.cfg.tilt_hz * t + 0.7).cos()
        } else {
            0.0
        };
        let sl = (1.0 - tilt) * self.z_lp_l + (1.0 + tilt) * (d - self.z_lp_l);
        let sr = (1.0 - tilt) * self.z_lp_r + (1.0 + tilt) * (r_hp - self.z_lp_r);

        let len = self.delay_ring.len();
        self.delay_ring[self.write_pos] = sr;
        let del = if self.cfg.chorus_hz > 0.0 {
            self.cfg.haas_samples
                + self.cfg.chorus_depth
                    * (core::f64::consts::TAU * self.cfg.chorus_hz * t + 2.1).cos()
        } else {
            self.cfg.haas_samples
        }
        .clamp(1.0, (len - 2) as f64);
        let i0 = del.floor() as usize;
        let frac_d = del - del.floor();
        let p0 = (self.write_pos + len - i0) % len;
        let p1 = (self.write_pos + len - (i0 + 1)) % len;
        let d_del = (1.0 - frac_d) * self.delay_ring[p0] + frac_d * self.delay_ring[p1];
        self.write_pos = (self.write_pos + 1) % len;

        let am = if self.cfg.am_hz > 0.0 {
            let f_inst = if let Some(hf) = self.cfg.brake_head_frac {
                let frac = (self.t_idx.saturating_sub(LFO_PROBE_START_48K) as f64)
                    / (LFO_PROBE_LEN_48K * (sr64 / 48_000.0));
                if frac < hf {
                    self.cfg.am_hz
                } else if frac < hf + 0.30 {
                    self.cfg.am_hz * (1.0 - (frac - hf) / 0.30)
                } else {
                    0.0
                }
            } else {
                self.cfg.am_hz
            };
            self.ph_am =
                (self.ph_am + core::f64::consts::TAU * f_inst / sr64) % core::f64::consts::TAU;
            let base = if self.cfg.is_sin_am {
                self.ph_am.sin() + self.cfg.am_skew * (2.0 * self.ph_am).sin()
            } else {
                self.ph_am.cos() + self.cfg.am_skew * (2.0 * self.ph_am).cos()
            };
            let am2 = if self.cfg.am2_hz > 0.0 {
                self.cfg.am_depth * (core::f64::consts::TAU * self.cfg.am2_hz * t + 1.1).sin()
            } else {
                0.0
            };
            if self.cfg.am_additive {
                1.0 + self.cfg.am_depth * base + am2
            } else {
                (1.0 + self.cfg.am_depth * base) * (1.0 + am2)
            }
        } else {
            1.0
        };
        let pan = if self.cfg.pan_hz > 0.0 {
            self.cfg.pan_depth * (core::f64::consts::TAU * self.cfg.pan_hz * t + 1.3).sin()
        } else {
            0.0
        };

        self.t_idx += 1;
        if let Some(out_l) = outputs.get_mut(0) {
            *out_l = (0.8 * am * (1.0 + pan) * sl) as f32;
        }
        if let Some(out_r) = outputs.get_mut(1) {
            *out_r = (0.8 * am * (1.0 - pan) * d_del) as f32;
        }
    }
}

fn solve_adversary_case(
    label: &str,
    cfg: SyntheticLfoAdversaryConfig,
    seed: u64,
    expected_freqs: &[f64],
    expected_brake: bool,
) -> (Vec<f32>, f64) {
    let crypto = DefaultCryptoProvider::default();
    let model = SyntheticLfoAdversaryTarget::new(cfg);
    let manifest = manifest_for_fixture(&model, 0);
    let batch = generate_stimulus_batch(
        &manifest,
        &BatchStimulusOptions {
            sample_rate_hz: 48_000,
            topology_mode: TopologyProbeMode::TrueStereo2To2,
            prefer_mode_b: false,
            master_seed: seed,
        },
    )
    .unwrap();
    let mut adapter = BlackBoxDistillationAdapter::from_model(model);
    let resps: Vec<StemResponse> = batch
        .stems
        .iter()
        .map(|s| adapter.render_stem(s).unwrap())
        .collect();
    let solved = solve_from_responses(manifest, &[(&batch, &resps)], None)
        .unwrap_or_else(|e| panic!("{label} solve_from_responses failed: {e}"));
    let view = DnamProjView::from_bytes(&solved.proj_bytes, &crypto).unwrap();
    let star = view
        .manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_star_center)
        .unwrap();
    let ep = star.extracted_physics.as_ref().unwrap();
    assert_eq!(
        ep.lfo_freqs_hz.len(),
        expected_freqs.len(),
        "{label}: expected {:?}, got {:?}",
        expected_freqs,
        ep.lfo_freqs_hz
    );
    for &tgt in expected_freqs {
        assert!(
            ep.lfo_freqs_hz
                .iter()
                .any(|&f| (f64::from(f) - tgt).abs() < 0.20),
            "{label}: missing {tgt} Hz in {:?}",
            ep.lfo_freqs_hz
        );
    }
    let phys_brake = star
        .user_metadata
        .get("phys_lfo_brake")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let want_brake = if expected_brake { 1.0 } else { 0.0 };
    assert!(
        (phys_brake - want_brake).abs() < 0.1,
        "{label}: expected phys_lfo_brake={want_brake}, got {phys_brake}"
    );
    let phys_skew_0 = star
        .user_metadata
        .get("phys_lfo_skew_0")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    (ep.lfo_freqs_hz.clone(), phys_skew_0)
}

#[test]
fn test_static_sandwich_asym_clip_haas_zero_lfos_fast_contract() {
    use dnam_capture::{SolverOptions, solve_from_responses_with_options};
    let crypto = DefaultCryptoProvider::default();
    let model = SyntheticLfoAdversaryTarget::new(SyntheticLfoAdversaryConfig {
        sandwich_asym_clip: true,
        haas_samples: 37.0,
        ..Default::default()
    });
    let manifest = manifest_for_fixture(&model, 0);
    let batch = generate_stimulus_batch(
        &manifest,
        &BatchStimulusOptions {
            sample_rate_hz: 48_000,
            topology_mode: TopologyProbeMode::TrueStereo2To2,
            prefer_mode_b: false,
            master_seed: 0xC420_00F0,
        },
    )
    .unwrap();
    let mut adapter = BlackBoxDistillationAdapter::from_model(model);
    let resps: Vec<StemResponse> = batch
        .stems
        .iter()
        .map(|s| adapter.render_stem(s).unwrap())
        .collect();
    let solved = solve_from_responses_with_options(
        manifest,
        &[(&batch, &resps)],
        None,
        SolverOptions::fast_threshold_stop(),
    )
    .unwrap();
    let view = DnamProjView::from_bytes(&solved.proj_bytes, &crypto).unwrap();
    let star = view
        .manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_star_center)
        .unwrap();
    let lfos = &star.extracted_physics.as_ref().unwrap().lfo_freqs_hz;
    assert!(lfos.is_empty(), "static sandwich TI got LFOs {lfos:?}");
}

#[test]
fn test_t2_braked_with_tri_control_bus_plumbing_fast() {
    use dnam_capture::proj::export_runtime_dnam_bin;
    use dnam_capture::{SolverOptions, solve_from_responses_with_options};
    use dnam_engine::Tier;
    use dnam_vm::bin::DnamBinView;
    let crypto = DefaultCryptoProvider::default();
    let model = SyntheticLfoAdversaryTarget::new(SyntheticLfoAdversaryConfig {
        am_hz: 0.4,
        am_depth: 0.28,
        is_sin_am: false,
        brake_head_frac: Some(0.35),
        tilt_hz: 1.3,
        pan_hz: 3.7,
        chorus_hz: 6.4,
        chorus_depth: 14.0,
        ..Default::default()
    });
    let manifest = manifest_for_fixture(&model, 0);
    let batch = generate_stimulus_batch(
        &manifest,
        &BatchStimulusOptions {
            sample_rate_hz: 48_000,
            topology_mode: TopologyProbeMode::TrueStereo2To2,
            prefer_mode_b: false,
            master_seed: 0xC420_00F1,
        },
    )
    .unwrap();
    let mut adapter = BlackBoxDistillationAdapter::from_model(model);
    let resps: Vec<StemResponse> = batch
        .stems
        .iter()
        .map(|s| adapter.render_stem(s).unwrap())
        .collect();
    let solved = solve_from_responses_with_options(
        manifest,
        &[(&batch, &resps)],
        None,
        SolverOptions::fast_threshold_stop(),
    )
    .unwrap();
    let view = DnamProjView::from_bytes(&solved.proj_bytes, &crypto).unwrap();
    let star = view
        .manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_star_center)
        .unwrap();
    let ep = star.extracted_physics.as_ref().unwrap();
    for tgt in [1.3, 3.7, 6.4] {
        assert!(
            ep.lfo_freqs_hz
                .iter()
                .any(|&f| (f64::from(f) - tgt).abs() < 0.20),
            "BrakedWithTri T2 missing {tgt} Hz in {:?}",
            ep.lfo_freqs_hz
        );
    }
    let phys_brake = star
        .user_metadata
        .get("phys_lfo_brake")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    assert!((phys_brake - 1.0).abs() < 0.1, "brake={phys_brake}");
    let dbin_bytes = export_runtime_dnam_bin(&solved.proj_bytes, Some(Tier::Ultra)).unwrap();
    let dbin = DnamBinView::parse(&dbin_bytes).unwrap();
    assert!(dbin.arena0.control_bus_lite.lfo_dphi_train[0].get() > 0.0);
}

#[test]
#[ignore = "full 4-tier E2E QUAD_4LFO_2 braked 0.4 Hz; run via moon run capture:qualify"]
fn test_quad_4lfo_2_braked_0p4hz_under_400hz_r_hpf_e2e() {
    let crypto = DefaultCryptoProvider::default();
    let model = SyntheticLfoAdversaryTarget::new(SyntheticLfoAdversaryConfig {
        am_hz: 0.4,
        am_depth: 0.28,
        is_sin_am: false,
        brake_head_frac: Some(0.35),
        tilt_hz: 1.3,
        pan_hz: 3.7,
        chorus_hz: 6.4,
        chorus_depth: 14.0,
        ..Default::default()
    });
    let manifest = manifest_for_fixture(&model, 0);
    let batch = generate_stimulus_batch(
        &manifest,
        &BatchStimulusOptions {
            sample_rate_hz: 48_000,
            topology_mode: TopologyProbeMode::TrueStereo2To2,
            prefer_mode_b: false,
            master_seed: 0xC420_0001,
        },
    )
    .unwrap();
    let mut adapter = BlackBoxDistillationAdapter::from_model(model);
    let resps: Vec<StemResponse> = batch
        .stems
        .iter()
        .map(|s| adapter.render_stem(s).unwrap())
        .collect();
    let solved = solve_from_responses(manifest, &[(&batch, &resps)], None).unwrap();
    let view = DnamProjView::from_bytes(&solved.proj_bytes, &crypto).unwrap();
    let star = view
        .manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_star_center)
        .unwrap();
    let ep = star.extracted_physics.as_ref().unwrap();
    for tgt in [1.3, 3.7, 6.4] {
        assert!(
            ep.lfo_freqs_hz
                .iter()
                .any(|&f| (f64::from(f) - tgt).abs() < 0.20),
            "QUAD_4LFO_2 missing {tgt} Hz in {:?}",
            ep.lfo_freqs_hz
        );
    }
    assert!(
        ep.lfo_freqs_hz.iter().all(|&f| f < 12.0),
        "QUAD_4LFO_2 leaked 2f in {:?}",
        ep.lfo_freqs_hz
    );
    let phys_brake = star
        .user_metadata
        .get("phys_lfo_brake")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    assert!((phys_brake - 1.0).abs() < 0.1, "brake={phys_brake}");
}

#[test]
#[ignore = "full 4-tier E2E INDEP_1 1.4+5.2 Hz AmLog; run via moon run capture:qualify"]
fn test_indep_1_amlog_1p4_5p2_no_2f_leak_e2e() {
    solve_adversary_case(
        "INDEP_1",
        SyntheticLfoAdversaryConfig {
            am_hz: 1.4,
            am2_hz: 5.2,
            haas_samples: 29.0,
            ..Default::default()
        },
        0xC420_0002,
        &[1.4, 5.2],
        false,
    );
}

#[test]
#[ignore = "full 4-tier E2E SKEW_sin_0.72_0.9_clean zero-brake; run via moon run capture:qualify"]
fn test_skew_sin_0p72_0p9_clean_zero_brake_e2e() {
    let (_, skew0) = solve_adversary_case(
        "SKEW_sin_0.72_0.9_clean",
        SyntheticLfoAdversaryConfig {
            am_hz: 0.9,
            am_skew: 0.72,
            is_sin_am: true,
            ..Default::default()
        },
        0xC420_0003,
        &[0.9],
        false,
    );
    assert!(skew0 > 0.40, "expected positive skew, got {skew0}");
}

#[test]
#[ignore = "full 4-tier E2E AM/Pan/Chorus 9.6 Hz; run via moon run capture:qualify"]
fn test_am_pan_and_chorus_9p6hz_under_400hz_r_hpf_e2e() {
    solve_adversary_case(
        "AM_pi_9.6",
        SyntheticLfoAdversaryConfig {
            am_hz: 9.6,
            am_phi0: core::f64::consts::PI,
            ..Default::default()
        },
        0xC420_0004,
        &[9.6],
        false,
    );
    solve_adversary_case(
        "PAN_9.6",
        SyntheticLfoAdversaryConfig {
            pan_hz: 9.6,
            pan_depth: 0.28,
            ..Default::default()
        },
        0xC420_0005,
        &[9.6],
        false,
    );
    solve_adversary_case(
        "CHORUS_9.6",
        SyntheticLfoAdversaryConfig {
            chorus_hz: 9.6,
            chorus_depth: 10.0,
            ..Default::default()
        },
        0xC420_0006,
        &[9.6],
        false,
    );
}

#[test]
#[ignore = "full 4-tier E2E skewed cos/sin & Tilt+Pan topologies; run via moon run capture:qualify"]
fn test_skew_cos_sin_and_tilt_pan_topologies_e2e() {
    let (_, sk_neg) = solve_adversary_case(
        "SKEW_cos_-0.72_0.9",
        SyntheticLfoAdversaryConfig {
            am_hz: 0.9,
            am_skew: -0.72,
            is_sin_am: false,
            ..Default::default()
        },
        0xC420_0007,
        &[0.9],
        false,
    );
    assert!(sk_neg < -0.40, "expected negative skew, got {sk_neg}");

    let (_, sk_pos) = solve_adversary_case(
        "SKEW_sin_0.72_1.8",
        SyntheticLfoAdversaryConfig {
            am_hz: 1.8,
            am_skew: 0.72,
            is_sin_am: true,
            ..Default::default()
        },
        0xC420_0008,
        &[1.8],
        false,
    );
    assert!(sk_pos > 0.40, "expected positive skew, got {sk_pos}");

    solve_adversary_case(
        "TILT_1p3hz",
        SyntheticLfoAdversaryConfig {
            tilt_hz: 1.3,
            tilt_depth: 0.42,
            ..Default::default()
        },
        0xC420_0009,
        &[1.3],
        false,
    );
    solve_adversary_case(
        "TILT_1p3_PAN_8p7",
        SyntheticLfoAdversaryConfig {
            tilt_hz: 1.3,
            tilt_depth: 0.40,
            pan_hz: 8.7,
            pan_depth: 0.28,
            ..Default::default()
        },
        0xC420_000A,
        &[1.3, 8.7],
        false,
    );
}

#[test]
#[ignore = "full 4-tier E2E sandwich, H2 LPF ILD, independent 1f+2f, and additive AM; run via moon run capture:qualify"]
fn test_sandwich_lpf_independent_1f_2f_and_additive_am_e2e() {
    solve_adversary_case(
        "SANDWICH_asym_clip_haas37",
        SyntheticLfoAdversaryConfig {
            sandwich_asym_clip: true,
            haas_samples: 37.0,
            ..Default::default()
        },
        0x51A0_0005,
        &[],
        false,
    );
    solve_adversary_case(
        "INDEP_1f_2f_1p10_am_2p20_tilt",
        SyntheticLfoAdversaryConfig {
            am_hz: 1.10,
            tilt_hz: 2.20,
            ..Default::default()
        },
        0x51A0_0006,
        &[1.10, 2.20],
        false,
    );
    solve_adversary_case(
        "CROSS_MOD_1p15_am_1p75_tilt",
        SyntheticLfoAdversaryConfig {
            am_hz: 1.15,
            tilt_hz: 1.75,
            ..Default::default()
        },
        0x51A0_0007,
        &[1.15, 1.75],
        false,
    );
    solve_adversary_case(
        "LPF1200_ILD_9p6hz",
        SyntheticLfoAdversaryConfig {
            pan_hz: 9.6,
            pan_depth: 0.28,
            lpf_hz: Some(1200.0),
            ..Default::default()
        },
        0x51A0_0008,
        &[9.6],
        false,
    );
    solve_adversary_case(
        "INDEP_1_add",
        SyntheticLfoAdversaryConfig {
            am_hz: 1.4,
            am2_hz: 5.2,
            am_additive: true,
            haas_samples: 29.0,
            ..Default::default()
        },
        0x51A0_0009,
        &[1.4, 5.2],
        false,
    );
    solve_adversary_case(
        "INDEP_0",
        SyntheticLfoAdversaryConfig {
            am_hz: 0.8,
            tilt_hz: 3.1,
            haas_samples: 29.0,
            ..Default::default()
        },
        0x51A0_000A,
        &[0.8, 3.1],
        false,
    );
}
