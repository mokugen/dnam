#![forbid(unsafe_code)]

use dnam_fixtures::BlackBoxModel;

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
