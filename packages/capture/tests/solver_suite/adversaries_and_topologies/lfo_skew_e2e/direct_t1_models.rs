#![forbid(unsafe_code)]

use core::f64::consts::{FRAC_1_SQRT_2, PI, TAU};

use dnam_capture::stimulus::ADAPTIVE_FRAME_SAMPLES;
use dnam_fixtures::{
    BlackBoxModel, FixtureBitDepth, FixtureControlSpec, FixtureDeviceMetadata, FixtureSwitchSpec,
    clamp_sample_rate_hz,
};

pub(super) const CORESET_WITH_SETTLE_48K: usize = 3 * ADAPTIVE_FRAME_SAMPLES;
pub(super) const COMB_OFFSET_48K: usize = CORESET_WITH_SETTLE_48K;
pub(super) const TAIL_OFFSET_48K: usize = COMB_OFFSET_48K + 6 * ADAPTIVE_FRAME_SAMPLES;
pub(super) const LFO_PROBE_START_48K: usize = COMB_OFFSET_48K + 14 * ADAPTIVE_FRAME_SAMPLES;

const _: () = assert!(
    ADAPTIVE_FRAME_SAMPLES == 4_608
        && CORESET_WITH_SETTLE_48K == 13_824
        && LFO_PROBE_START_48K == 78_336
);

#[derive(Clone, Debug)]
pub(super) struct FixedControlsWrapper<M: BlackBoxModel> {
    inner: M,
    controls: Vec<f32>,
    switches: Vec<u8>,
}

impl<M: BlackBoxModel> FixedControlsWrapper<M> {
    pub(super) fn new(inner: M, controls: Vec<f32>, switches: Vec<u8>) -> Self {
        Self {
            inner,
            controls,
            switches,
        }
    }
}

impl<M: BlackBoxModel> BlackBoxModel for FixedControlsWrapper<M> {
    fn reset(&mut self) {
        self.inner.reset();
    }
    fn metadata(&self) -> FixtureDeviceMetadata {
        self.inner.metadata()
    }
    fn set_sample_rate_hz(&mut self, sr: u32) {
        self.inner.set_sample_rate_hz(sr);
    }
    fn set_bit_depth(&mut self, bd: FixtureBitDepth) {
        self.inner.set_bit_depth(bd);
    }
    fn num_inputs(&self) -> usize {
        self.inner.num_inputs()
    }
    fn num_outputs(&self) -> usize {
        self.inner.num_outputs()
    }
    fn process_frame(
        &mut self,
        inputs: &[f32],
        outputs: &mut [f32],
        _controls: &[f32],
        _switches: &[u8],
    ) {
        self.inner
            .process_frame(inputs, outputs, &self.controls, &self.switches);
    }
}

#[derive(Clone, Debug)]
pub(super) struct StereoHaasWrapper<M: BlackBoxModel> {
    inner: M,
    lag_r: usize,
    ring_r: Vec<f32>,
    pos: usize,
}

impl<M: BlackBoxModel> StereoHaasWrapper<M> {
    pub(super) fn new(inner: M, lag_r: usize) -> Self {
        Self {
            inner,
            lag_r,
            ring_r: vec![0.0; lag_r.max(1) + 4],
            pos: 0,
        }
    }
}

impl<M: BlackBoxModel> BlackBoxModel for StereoHaasWrapper<M> {
    fn reset(&mut self) {
        self.inner.reset();
        self.ring_r.fill(0.0);
        self.pos = 0;
    }
    fn metadata(&self) -> FixtureDeviceMetadata {
        self.inner.metadata()
    }
    fn set_sample_rate_hz(&mut self, sr: u32) {
        self.inner.set_sample_rate_hz(sr);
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
        switches: &[u8],
    ) {
        let mut mono = [0.0_f32; 1];
        self.inner
            .process_frame(&inputs[..1], &mut mono, controls, switches);
        let y = mono[0];
        let len = self.ring_r.len();
        self.ring_r[self.pos] = y;
        let yr = self.ring_r[(self.pos + len - self.lag_r) % len];
        self.pos = (self.pos + 1) % len;
        if let Some(o0) = outputs.get_mut(0) {
            *o0 = y;
        }
        if let Some(o1) = outputs.get_mut(1) {
            *o1 = yr;
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Leslie122Target {
    pub sr: u32,
    pub drum_hz: f64,
    pub horn_hz: f64,
    pub enabled: bool,
    pub mix: f64,
    pub ph_d: f64,
    pub ph_h: f64,
    pub xo_lp: f64,
    pub ring_d: Vec<f64>,
    pub ring_h: Vec<f64>,
    pub wr: usize,
}

static ONE_CTRL: [FixtureControlSpec; 1] = [FixtureControlSpec {
    id: "speed",
    name: "Speed",
    unit: "%",
    default_norm: 0.0,
    min_physical: 0.0,
    max_physical: 100.0,
}];
static ONE_SW: [FixtureSwitchSpec; 1] = [FixtureSwitchSpec {
    id: "fast",
    name: "Fast",
    options: &["Slow", "Fast"],
    default_index: 0,
}];

impl Leslie122Target {
    pub(crate) fn new(drum_hz: f64, horn_hz: f64, enabled: bool) -> Self {
        Self {
            sr: 48_000,
            drum_hz,
            horn_hz,
            enabled,
            mix: 1.0,
            ph_d: 0.2,
            ph_h: 0.9,
            xo_lp: 0.0,
            ring_d: vec![0.0; 256],
            ring_h: vec![0.0; 256],
            wr: 0,
        }
    }
}

impl BlackBoxModel for Leslie122Target {
    fn reset(&mut self) {
        self.ph_d = 0.2;
        self.ph_h = 0.9;
        self.xo_lp = 0.0;
        self.ring_d.fill(0.0);
        self.ring_h.fill(0.0);
        self.wr = 0;
    }
    fn metadata(&self) -> FixtureDeviceMetadata {
        FixtureDeviceMetadata {
            id: "leslie122_rotary",
            name: "Leslie 122 Rotary",
            category: "modulation",
            sample_rate_hz: self.sr,
            bit_depth: FixtureBitDepth::Float32,
            expected_tail_ms: 40.0,
            supports_tempo_sync: false,
            controls: &ONE_CTRL,
            switches: &ONE_SW,
        }
    }
    fn set_sample_rate_hz(&mut self, sr: u32) {
        self.sr = clamp_sample_rate_hz(sr);
        self.reset();
    }
    fn num_inputs(&self) -> usize {
        2
    }
    fn num_outputs(&self) -> usize {
        2
    }
    fn process_frame(&mut self, inputs: &[f32], outputs: &mut [f32], _c: &[f32], _s: &[u8]) {
        let sr64 = f64::from(self.sr.max(8_000));
        let x = 0.5 * (f64::from(inputs[0]) + f64::from(*inputs.get(1).unwrap_or(&inputs[0])));
        let alpha_xo = 1.0 - (-TAU * 800.0 / sr64).exp();
        self.xo_lp += alpha_xo * (x - self.xo_lp);
        let (lo, hi) = (self.xo_lp, x - self.xo_lp);
        self.ring_d[self.wr] = lo;
        self.ring_h[self.wr] = hi;
        if self.enabled {
            self.ph_d = (self.ph_d + TAU * self.drum_hz / sr64) % TAU;
            self.ph_h = (self.ph_h + TAU * self.horn_hz / sr64) % TAU;
        }
        let read = |ring: &[f64], d: f64| -> f64 {
            let n = ring.len();
            let i0 = d.floor() as usize;
            let f = d - d.floor();
            (1.0 - f) * ring[(self.wr + n - i0) % n] + f * ring[(self.wr + n - i0 - 1) % n]
        };
        let (sd, cd) = if self.enabled {
            self.ph_d.sin_cos()
        } else {
            (0.0, 1.0)
        };
        let (sh, ch) = if self.enabled {
            self.ph_h.sin_cos()
        } else {
            (0.0, 1.0)
        };
        let dl = read(&self.ring_d, 16.0 + 6.0 * sd) * (1.0 + 0.32 * cd);
        let dr = read(&self.ring_d, 16.0 - 6.0 * sd) * (1.0 - 0.32 * cd);
        let hl = read(&self.ring_h, 14.0 + 8.0 * sh) * (1.0 + 0.35 * ch);
        let hr = read(&self.ring_h, 14.0 - 8.0 * sh) * (1.0 - 0.35 * ch);
        self.wr = (self.wr + 1) % self.ring_d.len();
        let yl = (1.0 - self.mix) * x + self.mix * (dl + hl);
        let yr = (1.0 - self.mix) * x + self.mix * (dr + hr);
        if let Some(o0) = outputs.get_mut(0) {
            *o0 = yl as f32;
        }
        if let Some(o1) = outputs.get_mut(1) {
            *o1 = yr as f32;
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum ProbeRigKind {
    HarmTrem {
        f_lo: f64,
        f_hi: f64,
    },
    BiPhaseDualTilt {
        f1: f64,
        f2: f64,
    },
    BiPhaseAp4 {
        f1: f64,
        f2: f64,
    },
    Chorus96 {
        stereo_itd: bool,
    },
    Indep1f2f {
        f1: f64,
        f2: f64,
    },
    Skew {
        hz: f64,
        beta: f64,
        is_sin: bool,
    },
    Brake {
        f_brk: f64,
        head_frac: f64,
        steady: Option<(f64, bool)>,
    },
    Shimmer64 {
        nl_gain: f64,
        lfo_depth: f64,
    },
    Chorus96Shimmer64,
    OpTGrainRamp {
        rate_hz: f64,
    },
}

#[derive(Clone)]
pub(super) struct ProbeRigModel {
    kind: ProbeRigKind,
    t_idx: usize,
    ph: [f64; 2],
    xo: f64,
    ap_x1: [f64; 4],
    ap_y1: [f64; 4],
    ring: Vec<f64>,
    wr: usize,
}

impl ProbeRigModel {
    pub(super) fn new(kind: ProbeRigKind) -> Self {
        Self {
            kind,
            t_idx: 0,
            ph: [0.2, 1.1],
            xo: 0.0,
            ap_x1: [0.0; 4],
            ap_y1: [0.0; 4],
            ring: vec![0.0; 2_048],
            wr: 0,
        }
    }
}

impl BlackBoxModel for ProbeRigModel {
    fn reset(&mut self) {
        self.t_idx = 0;
        self.ph = [0.2, 1.1];
        self.xo = 0.0;
        self.ap_x1 = [0.0; 4];
        self.ap_y1 = [0.0; 4];
        self.ring.fill(0.0);
        self.wr = 0;
    }
    fn metadata(&self) -> FixtureDeviceMetadata {
        FixtureDeviceMetadata {
            id: "probe_rig_model",
            name: "Probe Rig Model",
            category: "modulation",
            sample_rate_hz: 48_000,
            bit_depth: FixtureBitDepth::Float32,
            expected_tail_ms: 25.0,
            supports_tempo_sync: false,
            controls: &[],
            switches: &[],
        }
    }
    fn num_inputs(&self) -> usize {
        2
    }
    fn num_outputs(&self) -> usize {
        2
    }
    fn process_frame(&mut self, inputs: &[f32], outputs: &mut [f32], _c: &[f32], _s: &[u8]) {
        let t = (self.t_idx as f64) / 48_000.0;
        let x = f64::from(inputs[0]);
        self.xo += 0.28 * (x - self.xo);
        let (lo, hi) = (self.xo, x - self.xo);
        let [yl, yr] = match self.kind {
            ProbeRigKind::HarmTrem { f_lo, f_hi } => {
                let gl = 1.0 + 0.42 * (TAU * f_lo * t + 0.3).sin();
                let gh = 1.0 + 0.42 * (TAU * f_hi * t + 1.4).sin();
                [gl * lo + gh * hi, gl * lo + gh * hi]
            }
            ProbeRigKind::BiPhaseDualTilt { f1, f2 } => {
                let t1 = 0.40 * (TAU * f1 * t + 0.3).sin();
                let t2 = 0.40 * (TAU * f2 * t + 1.1).sin();
                [
                    (1.0 - t1) * lo + (1.0 + t1) * hi,
                    (1.0 - t2) * lo + (1.0 + t2) * hi,
                ]
            }
            ProbeRigKind::BiPhaseAp4 { f1, f2 } => {
                let mut step_ap = |mut v: f64, f: f64, off: usize| {
                    let fc = 550.0 + 420.0 * (TAU * f * t + (off as f64) * 0.5).sin();
                    let k = (PI * fc / 48_000.0).tan();
                    let a = (k - 1.0) / (k + 1.0);
                    for s in 0..2 {
                        let y = a * v + self.ap_x1[off + s] - a * self.ap_y1[off + s];
                        self.ap_x1[off + s] = v;
                        self.ap_y1[off + s] = y;
                        v = y;
                    }
                    0.5 * (x + v)
                };
                [step_ap(x, f1, 0), step_ap(x, f2, 2)]
            }
            ProbeRigKind::Chorus96 { stereo_itd } => {
                let n = self.ring.len();
                self.ring[self.wr] = x;
                let rd = |d: f64| {
                    let i0 = d.floor() as usize;
                    let fr = d - d.floor();
                    (1.0 - fr) * self.ring[(self.wr + n - i0) % n]
                        + fr * self.ring[(self.wr + n - i0 - 1) % n]
                };
                let (s, c) = (TAU * 9.6 * t).sin_cos();
                let y0 = rd(22.0 + 7.0 * s);
                let y1 = rd(22.0 + 7.0 * (if stereo_itd { c } else { s }));
                self.wr = (self.wr + 1) % n;
                if stereo_itd {
                    [y0, y1]
                } else {
                    let m = 0.5 * (x + y0);
                    [m, m]
                }
            }
            ProbeRigKind::Indep1f2f { f1, f2 } => {
                let am1 = 1.0 + 0.30 * (TAU * f1 * t + 0.4).sin();
                let t2 = 0.42 * (TAU * f2 * t + 1.3).sin();
                let y = am1 * ((1.0 - t2) * lo + (1.0 + t2) * hi);
                [y, y]
            }
            ProbeRigKind::Skew { hz, beta, is_sin } => {
                let p = TAU * hz * t + 0.8;
                let g = 1.0
                    + 0.30
                        * if is_sin {
                            p.sin() + beta * (2.0 * p).sin()
                        } else {
                            p.cos() + beta * (2.0 * p).cos()
                        };
                [g * x, g * x]
            }
            ProbeRigKind::Brake {
                f_brk,
                head_frac,
                steady,
            } => {
                let frac = (self.t_idx.saturating_sub(LFO_PROBE_START_48K) as f64) / 192_000.0;
                let f_inst = if frac < head_frac {
                    f_brk
                } else if frac < head_frac + 0.30 {
                    f_brk * (1.0 - (frac - head_frac) / 0.30)
                } else {
                    0.0
                };
                self.ph[0] = (self.ph[0] + TAU * f_inst / 48_000.0) % TAU;
                let g_brk = 1.0 + 0.34 * self.ph[0].sin();
                let g_st = match steady {
                    None => 1.0,
                    Some((fs, is_tri)) => {
                        let ph = (fs * t + 0.25).fract();
                        let wave = if is_tri {
                            1.0 - 4.0 * (ph - 0.5).abs()
                        } else {
                            (TAU * ph).sin()
                        };
                        1.0 + 0.32 * wave
                    }
                };
                let y = g_brk * g_st * x;
                [y, y]
            }
            ProbeRigKind::Shimmer64 { nl_gain, lfo_depth } => {
                let raw = (0.65 + 0.35 * (TAU * 64.0 * t).cos())
                    * (1.0 + lfo_depth * (TAU * 1.5 * t).sin())
                    * x;
                let y = if nl_gain > 0.0 {
                    (nl_gain * raw).tanh()
                } else {
                    raw
                };
                [y, y]
            }
            ProbeRigKind::Chorus96Shimmer64 => {
                let n = self.ring.len();
                self.ring[self.wr] = x;
                let rd = |d: f64| {
                    let i0 = d.floor() as usize;
                    let fr = d - d.floor();
                    (1.0 - fr) * self.ring[(self.wr + n - i0) % n]
                        + fr * self.ring[(self.wr + n - i0 - 1) % n]
                };
                let (s, c) = (TAU * 9.6 * t).sin_cos();
                let y0 = rd(22.0 + 7.0 * s);
                let y1 = rd(22.0 + 7.0 * c);
                self.wr = (self.wr + 1) % n;
                let sh = 0.65 + 0.35 * (TAU * 64.0 * t).cos();
                [y0 * sh, y1 * sh]
            }
            ProbeRigKind::OpTGrainRamp { rate_hz } => {
                let n = self.ring.len();
                self.ring[self.wr] = x;
                let rd = |d: f64| {
                    let i0 = d.floor() as usize;
                    let fr = d - d.floor();
                    (1.0 - fr) * self.ring[(self.wr + n - i0) % n]
                        + fr * self.ring[(self.wr + n - i0 - 1) % n]
                };
                let grain_len = (48_000.0 / rate_hz).min(1_600.0);
                let p0 = (rate_hz * t).fract();
                let p1 = (p0 + 0.5).fract();
                let win = |p: f64| {
                    let u = (1.0 - (2.0 * p - 1.0).abs()).clamp(0.0, 1.0);
                    u * u * (3.0 - 2.0 * u)
                };
                let g = win(p0) * rd(4.0 + grain_len * (1.0 - p0))
                    + win(p1) * rd(4.0 + grain_len * (1.0 - p1));
                self.wr = (self.wr + 1) % n;
                [0.65 * x + 0.35 * g, 0.65 * x + 0.35 * g]
            }
        };
        self.t_idx += 1;
        outputs[0] = (yl * FRAC_1_SQRT_2) as f32;
        if let Some(o1) = outputs.get_mut(1) {
            *o1 = (yr * FRAC_1_SQRT_2) as f32;
        }
    }
}
