#![forbid(unsafe_code)]

use dnam_capture::proj::{
    DnamProjView, export_runtime_dnam, export_runtime_dnam_bin, verify_wght_zero_dc,
};
use dnam_capture::stimulus::{
    BatchStimulusOptions, TopologyProbeMode, generate_stimulus_batch, solve_from_responses,
};
use dnam_capture::{DistillationTarget, StemResponse};
use dnam_engine::Tier;
use dnam_engine::provenance::DefaultCryptoProvider;
use dnam_fixtures::BlackBoxModel;
use dnam_kernels::fp16_to_f32;
use dnam_vm::bin::DnamBinView;
use dnam_vm::control::bus::load::wire_gra::decode_gra_weights;
use dnam_vm::control::{GraBaseWeights, GraTierProfile, GraUltraWeights};

use super::super::{BlackBoxDistillationAdapter, manifest_for_fixture};

#[derive(Clone, Debug)]
pub(crate) struct SyntheticQuadSkewTarget {
    freqs_hz: [f64; 4],
    skew: f64,
    is_sin_skew: bool,
    num_controls: usize,
    sample_rate_hz: u32,
    phase: [f64; 4],
    z_lp: f64,
    delay_ring: Vec<f64>,
    write_pos: usize,
}

impl SyntheticQuadSkewTarget {
    pub(crate) fn new(
        freqs_hz: [f64; 4],
        skew: f64,
        is_sin_skew: bool,
        num_controls: usize,
    ) -> Self {
        Self {
            freqs_hz,
            skew,
            is_sin_skew,
            num_controls,
            sample_rate_hz: 48_000,
            phase: [0.0, 0.7, 1.3, 2.1],
            z_lp: 0.0,
            delay_ring: vec![0.0; 256],
            write_pos: 0,
        }
    }
}

static SYNTH_QUAD_CONTROLS: [dnam_fixtures::FixtureControlSpec; 1] =
    [dnam_fixtures::FixtureControlSpec {
        id: "depth",
        name: "Depth",
        unit: "%",
        default_norm: 0.0,
        min_physical: 0.0,
        max_physical: 100.0,
    }];

impl BlackBoxModel for SyntheticQuadSkewTarget {
    fn reset(&mut self) {
        self.phase = [0.0, 0.7, 1.3, 2.1];
        self.z_lp = 0.0;
        self.delay_ring.fill(0.0);
        self.write_pos = 0;
    }

    fn metadata(&self) -> dnam_fixtures::FixtureDeviceMetadata {
        dnam_fixtures::FixtureDeviceMetadata {
            id: "synthetic_quad_lfo_probe",
            name: "synthetic_quad_lfo_probe",
            category: "modulation",
            sample_rate_hz: self.sample_rate_hz,
            bit_depth: dnam_fixtures::FixtureBitDepth::Float32,
            expected_tail_ms: 50.0,
            supports_tempo_sync: false,
            controls: if self.num_controls > 0 {
                &SYNTH_QUAD_CONTROLS
            } else {
                &[]
            },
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
        controls: &[f32],
        _switches: &[u8],
    ) {
        let sr64 = f64::from(self.sample_rate_hz.max(8_000));
        let drive = controls
            .first()
            .copied()
            .map_or(0.5, |u| f64::from((0.5 * (u + 1.0)).clamp(0.0, 1.0)));
        let depth_scale = 0.7 + 0.6 * drive;
        let mut vals = [0.0_f64; 4];
        for j in 0..4 {
            let p = self.phase[j];
            self.phase[j] =
                (p + core::f64::consts::TAU * self.freqs_hz[j] / sr64) % core::f64::consts::TAU;
            if self.freqs_hz[j] > 0.0 {
                vals[j] = if self.is_sin_skew {
                    p.sin()
                        + if j == 0 {
                            self.skew * (2.0 * p).sin()
                        } else {
                            0.0
                        }
                } else {
                    p.cos()
                        + if j == 0 {
                            self.skew * (2.0 * p).cos()
                        } else {
                            0.0
                        }
                };
            }
        }
        let x = f64::from(inputs.first().copied().unwrap_or(0.0));
        self.z_lp += 0.30 * (x - self.z_lp);
        let am = 1.0 + 0.25 * depth_scale * vals[0];
        let tilt = if self.freqs_hz[1] > 0.0 {
            0.35 * depth_scale * vals[1]
        } else {
            0.0
        };
        let shaped = (1.0 - tilt) * self.z_lp + (1.0 + tilt) * (x - self.z_lp);
        let pan = if self.freqs_hz[2] > 0.0 {
            0.25 * depth_scale * vals[2]
        } else {
            0.0
        };
        self.delay_ring[self.write_pos] = shaped;
        let del_samp = if self.freqs_hz[3] > 0.0 {
            (18.0 + 14.0 * vals[3]).clamp(2.0, 200.0)
        } else {
            18.0
        };
        let i0 = del_samp.floor() as usize;
        let frac = del_samp - del_samp.floor();
        let len = self.delay_ring.len();
        let p0 = (self.write_pos + len - i0) % len;
        let p1 = (self.write_pos + len - (i0 + 1)) % len;
        let d_del = (1.0 - frac) * self.delay_ring[p0] + frac * self.delay_ring[p1];
        self.write_pos = (self.write_pos + 1) % len;
        if let Some(out_l) = outputs.get_mut(0) {
            *out_l = (0.8 * am * (1.0 + pan) * shaped) as f32;
        }
        if let Some(out_r) = outputs.get_mut(1) {
            *out_r = (0.8 * am * (1.0 - pan) * d_del) as f32;
        }
    }
}

pub(crate) fn verify_quad_lfo_skew_solve_from_responses_case(
    label: &str,
    freqs_hz: [f64; 4],
    skew: f64,
    is_sin: bool,
    n_ctrl: usize,
) {
    let crypto = DefaultCryptoProvider::default();
    let model = SyntheticQuadSkewTarget::new(freqs_hz, skew, is_sin, n_ctrl);
    let manifest = manifest_for_fixture(&model, n_ctrl);
    let batch = generate_stimulus_batch(
        &manifest,
        &BatchStimulusOptions {
            sample_rate_hz: 48_000,
            topology_mode: TopologyProbeMode::TrueStereo2To2,
            prefer_mode_b: false,
            master_seed: 0x51A0_0001 + (n_ctrl as u64),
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
        .unwrap_or_else(|e| panic!("{label} solve_from_responses failed cleanly? err={e}"));
    let view = DnamProjView::from_bytes(&solved.proj_bytes, &crypto).unwrap();
    let star = view
        .manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_star_center)
        .unwrap();
    let ep = star
        .extracted_physics
        .as_ref()
        .unwrap_or_else(|| panic!("{label}: missing extracted_physics"));
    assert!(
        !ep.lfo_freqs_hz.is_empty(),
        "{label}: expected extracted lfo_freqs_hz, got empty"
    );
    for &target_f in freqs_hz.iter().filter(|&&f| f > 0.0) {
        assert!(
            ep.lfo_freqs_hz
                .iter()
                .any(|&f| (f64::from(f) - target_f).abs() < 0.20),
            "{label}: missing extracted LFO {target_f} Hz in {:?}",
            ep.lfo_freqs_hz
        );
    }

    let dbin_bytes = export_runtime_dnam_bin(&solved.proj_bytes, Some(Tier::Ultra)).unwrap();
    let dbin = DnamBinView::parse(&dbin_bytes).unwrap();
    let rt = export_runtime_dnam(&solved.proj_bytes, Some(Tier::Ultra)).unwrap();
    verify_wght_zero_dc(&rt).unwrap();
    assert!(
        dbin.arena0.control_bus_lite.lfo_dphi_train[0].get() > 0.0,
        "{label}: lfo_dphi_train[0] must be > 0"
    );
    if skew.abs() > 0.0 {
        let phys_skew_0: f64 = star
            .user_metadata
            .get("phys_lfo_skew_0")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        assert!(
            phys_skew_0 * skew > 0.0,
            "{label}: expected phys_lfo_skew_0 sign matching {skew}, got {phys_skew_0}"
        );
        let wire_skew = fp16_to_f32(dbin.arena0.control_bus_lite.lfo_skew_fp16[0].get());
        assert!(
            wire_skew * (skew as f32) > 0.0,
            "{label}: expected lfo_skew_fp16[0] sign matching {skew}, got {wire_skew}"
        );
    }
    let mut gra_base = GraBaseWeights::zeros(GraTierProfile::Lite);
    let mut gra_ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
    let mut has_ultra = false;
    decode_gra_weights(
        &dbin.arena0.control_bus_lite,
        dbin.arena3.map(|a| &a.control_bus_ultra_delta),
        dbin.cp1_overflow,
        &mut gra_base,
        &mut gra_ultra,
        &mut has_ultra,
    )
    .unwrap();
    if freqs_hz[2] > 0.0 {
        assert!(
            gra_base.dyn_gate.lfo_dphi_train_ext[0] > 0.0
                && gra_base.dyn_gate.lfo_dphi_train_ext[1] > 0.0,
            "{label}: expected non-zero Quad-LFO ext dphi for LFO 2..3, got {:?}",
            gra_base.dyn_gate.lfo_dphi_train_ext
        );
    }
    assert!(
        gra_base.dyn_gate.lfo_alpha_up_3k.iter().all(|&a| a > 0.0)
            && gra_base.dyn_gate.lfo_alpha_dn_3k.iter().all(|&a| a > 0.0),
        "{label}: expected non-zero lfo_alpha_up/dn_3k"
    );
}

#[derive(Clone, Debug)]
pub(crate) struct SyntheticStaticNonlinearTiltHaasTarget {
    sample_rate_hz: u32,
    z_lp_l: f64,
    z_lp_r: f64,
    hpf_z1: f64,
    hpf_z2: f64,
    delay_ring: Vec<f64>,
    write_pos: usize,
}

impl SyntheticStaticNonlinearTiltHaasTarget {
    pub(crate) fn new() -> Self {
        Self {
            sample_rate_hz: 48_000,
            z_lp_l: 0.0,
            z_lp_r: 0.0,
            hpf_z1: 0.0,
            hpf_z2: 0.0,
            delay_ring: vec![0.0; 64],
            write_pos: 0,
        }
    }
}

impl BlackBoxModel for SyntheticStaticNonlinearTiltHaasTarget {
    fn reset(&mut self) {
        self.z_lp_l = 0.0;
        self.z_lp_r = 0.0;
        self.hpf_z1 = 0.0;
        self.hpf_z2 = 0.0;
        self.delay_ring.fill(0.0);
        self.write_pos = 0;
    }

    fn metadata(&self) -> dnam_fixtures::FixtureDeviceMetadata {
        dnam_fixtures::FixtureDeviceMetadata {
            id: "synthetic_static_tanh_tilt_haas",
            name: "synthetic_static_tanh_tilt_haas",
            category: "saturator",
            sample_rate_hz: self.sample_rate_hz,
            bit_depth: dnam_fixtures::FixtureBitDepth::Float32,
            expected_tail_ms: 15.0,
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
        let k = (core::f64::consts::PI * 400.0 / sr64).tan();
        let k2 = k * k;
        let inv_q = core::f64::consts::SQRT_2;
        let d_norm = 1.0 + k * inv_q + k2;
        let b0 = 1.0 / d_norm;
        let b1 = -2.0 / d_norm;
        let b2 = 1.0 / d_norm;
        let a1 = 2.0 * (k2 - 1.0) / d_norm;
        let a2 = (1.0 - k * inv_q + k2) / d_norm;

        let x = f64::from(inputs.first().copied().unwrap_or(0.0));
        let nl = (4.5 * x).tanh();
        self.z_lp_l += 0.30 * (nl - self.z_lp_l);

        let r_hpf = b0 * nl + self.hpf_z1;
        self.hpf_z1 = b1 * nl - a1 * r_hpf + self.hpf_z2;
        self.hpf_z2 = b2 * nl - a2 * r_hpf;
        self.z_lp_r += 0.30 * (r_hpf - self.z_lp_r);

        let len = self.delay_ring.len();
        self.delay_ring[self.write_pos] = self.z_lp_r;
        let r_del = self.delay_ring[(self.write_pos + len - 29) % len];
        self.write_pos = (self.write_pos + 1) % len;

        if let Some(out_l) = outputs.get_mut(0) {
            *out_l = (0.75 * self.z_lp_l) as f32;
        }
        if let Some(out_r) = outputs.get_mut(1) {
            *out_r = (0.75 * r_del) as f32;
        }
    }
}

#[derive(Clone, Debug)]
struct SyntheticStaticHardClipTiltHaasTarget {
    sample_rate_hz: u32,
    lfo_hz: Option<f64>,
    phase: f64,
    z_lp_l: f64,
    z_lp_r: f64,
    hpf_z1: f64,
    hpf_z2: f64,
    delay_ring: Vec<f64>,
    write_pos: usize,
}

impl SyntheticStaticHardClipTiltHaasTarget {
    fn new(lfo_hz: Option<f64>) -> Self {
        Self {
            sample_rate_hz: 48_000,
            lfo_hz,
            phase: 0.0,
            z_lp_l: 0.0,
            z_lp_r: 0.0,
            hpf_z1: 0.0,
            hpf_z2: 0.0,
            delay_ring: vec![0.0; 64],
            write_pos: 0,
        }
    }
}

impl BlackBoxModel for SyntheticStaticHardClipTiltHaasTarget {
    fn reset(&mut self) {
        self.phase = 0.0;
        self.z_lp_l = 0.0;
        self.z_lp_r = 0.0;
        self.hpf_z1 = 0.0;
        self.hpf_z2 = 0.0;
        self.delay_ring.fill(0.0);
        self.write_pos = 0;
    }

    fn metadata(&self) -> dnam_fixtures::FixtureDeviceMetadata {
        dnam_fixtures::FixtureDeviceMetadata {
            id: "synthetic_hardclip_tilt_haas",
            name: "synthetic_hardclip_tilt_haas",
            category: "saturator",
            sample_rate_hz: self.sample_rate_hz,
            bit_depth: dnam_fixtures::FixtureBitDepth::Float32,
            expected_tail_ms: 15.0,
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
        let k = (core::f64::consts::PI * 400.0 / sr64).tan();
        let k2 = k * k;
        let inv_q = core::f64::consts::SQRT_2;
        let d_norm = 1.0 + k * inv_q + k2;
        let (b0, b1, b2, a1, a2) = (
            1.0 / d_norm,
            -2.0 / d_norm,
            1.0 / d_norm,
            2.0 * (k2 - 1.0) / d_norm,
            (1.0 - k * inv_q + k2) / d_norm,
        );
        let am = if let Some(hz) = self.lfo_hz {
            let p = self.phase;
            self.phase = (p + core::f64::consts::TAU * hz / sr64) % core::f64::consts::TAU;
            1.0 + 0.35 * p.sin()
        } else {
            1.0
        };
        let x = f64::from(inputs.first().copied().unwrap_or(0.0));
        let nl = (3.6 * x + 0.06).clamp(-0.32, 0.41) * am;
        self.z_lp_l += 0.30 * (nl - self.z_lp_l);

        let r_hpf = b0 * nl + self.hpf_z1;
        self.hpf_z1 = b1 * nl - a1 * r_hpf + self.hpf_z2;
        self.hpf_z2 = b2 * nl - a2 * r_hpf;
        self.z_lp_r += 0.30 * (r_hpf - self.z_lp_r);

        let len = self.delay_ring.len();
        self.delay_ring[self.write_pos] = self.z_lp_r;
        let r_del = self.delay_ring[(self.write_pos + len - 37) % len];
        self.write_pos = (self.write_pos + 1) % len;

        if let Some(out_l) = outputs.get_mut(0) {
            *out_l = (0.75 * self.z_lp_l) as f32;
        }
        if let Some(out_r) = outputs.get_mut(1) {
            *out_r = (0.75 * r_del) as f32;
        }
    }
}

pub(crate) fn verify_hardclip_tilt_37haas_e2e(label: &str, lfo_hz: Option<f64>) {
    let crypto = DefaultCryptoProvider::default();
    let model = SyntheticStaticHardClipTiltHaasTarget::new(lfo_hz);
    let manifest = manifest_for_fixture(&model, 0);
    let batch = generate_stimulus_batch(
        &manifest,
        &BatchStimulusOptions {
            sample_rate_hz: 48_000,
            topology_mode: TopologyProbeMode::TrueStereo2To2,
            prefer_mode_b: false,
            master_seed: 0x51A0_9999 + if lfo_hz.is_some() { 1 } else { 0 },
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
    if let Some(expected_hz) = lfo_hz {
        assert!(
            ep.lfo_freqs_hz
                .iter()
                .any(|&f| (f64::from(f) - expected_hz).abs() < 0.25),
            "{label}: expected LFO {expected_hz} Hz, got {:?}",
            ep.lfo_freqs_hz
        );
    } else {
        assert!(
            ep.lfo_freqs_hz.is_empty(),
            "{label}: static HardClip+tilt+37Haas falsely detected LFOs {:?}",
            ep.lfo_freqs_hz
        );
    }
}
