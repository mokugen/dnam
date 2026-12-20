#![forbid(unsafe_code)]
//! Synthetic parametric-drive and `SonaVm` rendering helpers for
//! `tests/v5_afars_circuit_union.rs` (`ADR-0030`, `REQ-5.5`).

use core::f64::consts::TAU;

use dnam_train::{DefaultMathBackend, Radix2FftPlan, SweepWindowSlice};
use dnam_vm::bin::DnamBinView;
use dnam_vm::{SonaVm, Tier};

/// Evaluates the synthetic parametric soft-clipper (`0.88 * d + 0.12 * tanh(d) = d - 0.04 * d^3 + ...`)
/// using zero-phase `4x` (`192 kHz`) FFT band-limited oversampling so `13.2 kHz` harmonics do not
/// fold back onto `18.48 kHz` digital aliases at `48 kHz`, matching continuous-time analog physics.
pub fn synth_parametric_drive_signal(
    dry: &[f64],
    u0_fn: impl Fn(usize) -> f64,
    u1_fn: impl Fn(usize) -> f64,
    sw: u8,
) -> Vec<f64> {
    let n = dry.len();
    let nl_1x: Vec<f64> = if n >= 64
        && n.is_power_of_two()
        && let (Ok(fft_1x), Ok(fft_4x)) = (Radix2FftPlan::new(n), Radix2FftPlan::new(n * 4))
    {
        let n4 = n * 4;
        let half = n / 2;
        let mut re1 = dry.to_vec();
        let mut im1 = vec![0.0_f64; n];
        fft_1x.fft_in_place(&mut re1, &mut im1);

        let mut re4 = vec![0.0_f64; n4];
        let mut im4 = vec![0.0_f64; n4];
        re4[0] = re1[0] * 4.0;
        for k in 1..half {
            re4[k] = re1[k] * 4.0;
            im4[k] = im1[k] * 4.0;
            re4[n4 - k] = re1[n - k] * 4.0;
            im4[n4 - k] = im1[n - k] * 4.0;
        }
        re4[half] = re1[half] * 2.0;
        re4[n4 - half] = re1[half] * 2.0;
        fft_4x.ifft_in_place(&mut re4, &mut im4);

        let mut lp_s = 0.0_f64;
        // Continuous-time analog 1-pole RC voicing filter (`fc = 6,100 Hz`, matching `pole = 0.45`
        // at `48 kHz`) discretized via `4x` (`192 kHz`) trapezoidal integration so `18..20 kHz`
        // matches physical analog roll-off without `1x` (`48 kHz`) Nyquist warping.
        let lp_a = if sw == 1 {
            let g = (core::f64::consts::PI * 6_100.0 / 192_000.0).tan();
            g / (1.0 + g)
        } else {
            0.0
        };
        for k in 0..n4 {
            let i = k / 4;
            let gain = 0.65 + 0.25 * u0_fn(i);
            let out_trim = 0.85 + 0.15 * u1_fn(i);
            let d = (gain * re4[k]).clamp(-1.5, 1.5);
            let nl = out_trim * (0.88 * d + 0.12 * d.tanh());
            re4[k] = if sw == 1 {
                let v = lp_a * (nl - lp_s);
                let y = v + lp_s;
                lp_s = y + v;
                y
            } else {
                nl
            };
            im4[k] = 0.0;
        }
        fft_4x.fft_in_place(&mut re4, &mut im4);

        re1.fill(0.0);
        im1.fill(0.0);
        // Band-limit decimation with a raised-cosine transition across 20..22.5 kHz (sr = 48 kHz).
        let k_pass = (half * 20) / 24;
        let k_stop = (half * 225) / 240;
        re1[0] = re4[0] * 0.25;
        for k in 1..half {
            let gain = if k <= k_pass {
                1.0
            } else if k >= k_stop {
                0.0
            } else {
                let t = ((k - k_pass) as f64) / ((k_stop - k_pass).max(1) as f64);
                0.5 * (1.0 + (core::f64::consts::PI * t).cos())
            };
            let sc = 0.25 * gain;
            re1[k] = re4[k] * sc;
            im1[k] = im4[k] * sc;
            re1[n - k] = re4[n4 - k] * sc;
            im1[n - k] = im4[n4 - k] * sc;
        }
        fft_1x.ifft_in_place(&mut re1, &mut im1);
        re1
    } else {
        let mut lp_z = 0.0_f64;
        let pole = if sw == 1 { 0.45 } else { 0.0 };
        dry.iter()
            .enumerate()
            .map(|(i, &x)| {
                let gain = 0.65 + 0.25 * u0_fn(i);
                let out_trim = 0.85 + 0.15 * u1_fn(i);
                let d = (gain * x).clamp(-1.5, 1.5);
                let nl = out_trim * (0.88 * d + 0.12 * d.tanh());
                lp_z = (1.0 - pole) * nl + pole * lp_z;
                lp_z
            })
            .collect()
    };

    nl_1x
}

/// Builds a deterministic stationary `40 Hz..19 kHz` pink (`1/f` power) broadband floor
/// normalized to `target_rms` so every ERB band remains continuously excited above `-80 dB`
/// across all four stimulus regimes while staying strictly below `axis.rs`'s `-35 dB` per-log-band
/// narrowband threshold during tonal Regimes 3 and 4.
fn build_deterministic_pink_bed(n: usize, sr: f64, target_rms: f64, seed: u64) -> Vec<f64> {
    let n_fft = n.next_power_of_two().max(64);
    let Ok(plan) = Radix2FftPlan::new(n_fft) else {
        return vec![0.0_f64; n];
    };
    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    let df = sr / (n_fft as f64);
    let f_hi = (19_000.0_f64).min(0.42 * sr);
    let mut state: u64 = seed;
    for k in 1..(n_fft / 2) {
        let f = (k as f64) * df;
        if !(40.0..=f_hi).contains(&f) {
            continue;
        }
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let phase = TAU * ((z >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
        let mag = 1.0 / f.sqrt();
        let (s, c) = phase.sin_cos();
        re[k] = mag * c;
        im[k] = mag * s;
        re[n_fft - k] = mag * c;
        im[n_fft - k] = -mag * s;
    }
    plan.ifft_in_place(&mut re, &mut im);
    let mean = re[..n].iter().sum::<f64>() / (n.max(1) as f64);
    let mut bed: Vec<f64> = re[..n].iter().map(|&v| v - mean).collect();
    let rms = (bed.iter().map(|&v| v * v).sum::<f64>() / (n.max(1) as f64))
        .sqrt()
        .max(1.0e-12);
    let scale = target_rms / rms;
    for v in &mut bed {
        *v *= scale;
    }
    bed
}

pub fn synth_4regime_dry(n: usize, sr: f64) -> Vec<f64> {
    let q = (n / 4).max(1);
    let fade = 32_usize;
    let pink_bed = build_deterministic_pink_bed(n, sr, 0.012, 0x51A7_C0DE_9E37_79B9);
    let mut out = Vec::with_capacity(n);
    let mut chirp_phase = 0.0_f64;
    for (i, &bed_sample) in pink_bed.iter().enumerate() {
        let t = (i as f64) / sr;
        let local = i % q;
        let env = if local < fade {
            0.5 - 0.5 * (core::f64::consts::PI * (local as f64) / (fade as f64)).cos()
        } else if local + fade >= q {
            let rem = q - 1 - local;
            0.5 - 0.5 * (core::f64::consts::PI * (rem as f64) / (fade as f64)).cos()
        } else {
            1.0
        };
        let outer_env = if i < fade {
            0.5 - 0.5 * (core::f64::consts::PI * (i as f64) / (fade as f64)).cos()
        } else if i + fade >= n {
            let rem = n - 1 - i;
            0.5 - 0.5 * (core::f64::consts::PI * (rem as f64) / (fade as f64)).cos()
        } else {
            1.0
        };
        let x = if i < q {
            0.22 * (TAU * 110.0 * t).sin()
                + 0.20 * (TAU * 370.0 * t + 0.5).cos()
                + 0.18 * (TAU * 1_190.0 * t + 1.1).sin()
                + 0.16 * (TAU * 3_120.0 * t + 1.7).cos()
                + 0.14 * (TAU * 5_400.0 * t + 2.3).sin()
                + 0.10 * (TAU * 8_900.0 * t + 0.3).cos()
                + 0.08 * (TAU * 13_200.0 * t + 1.4).sin()
                + 0.06 * (TAU * 16_500.0 * t + 0.8).cos()
        } else if i < 2 * q {
            let frac = ((i - q) as f64) / (q as f64);
            let f = 140.0 * (5_600.0_f64 / 140.0).powf(frac);
            chirp_phase += TAU * f / sr;
            0.35 * chirp_phase.sin() + 0.18 * (TAU * 2_400.0 * t).cos()
        } else if i < 3 * q {
            0.40 * (TAU * 196.0 * t).sin() + 0.20 * (TAU * 392.0 * t).cos()
        } else {
            0.38 * (TAU * 293.0 * t).sin() + 0.18 * (TAU * 586.0 * t).cos()
        };
        out.push(env * x + outer_env * bed_sample);
    }
    out
}

/// Builds an unseen broadband holdout evaluation waveform (`n = 16,384` = `341 ms`, `85` `4 ms`
/// frames -> `cnt = 70` at `Spin ±` `lag = 15`) combining a stationary `40 Hz..19 kHz` pink
/// backbone with smoothly amplitude-modulated out-of-sample multi-tones and a continuous
/// `150..4,800 Hz` chirp so all 36 ERB bands remain continuously excited with realistic dynamics.
pub fn synth_broadband_holdout_dry(n: usize, sr: f64) -> Vec<f64> {
    let fade = 64_usize.min(n / 8);
    let pink = build_deterministic_pink_bed(n, sr, 0.18, 0xA1B2_C3D4_E5F6_7891);
    let mut raw = Vec::with_capacity(n);
    let mut chirp_phase = 0.0_f64;
    for (i, &p_s) in pink.iter().enumerate() {
        let t = (i as f64) / sr;
        let frac = (i as f64) / (n.max(1) as f64);
        let f_chirp = 150.0 * (4_800.0_f64 / 150.0).powf(frac);
        chirp_phase += TAU * f_chirp / sr;
        let dyn_mod = 0.75 + 0.25 * (TAU * 5.0 * t).sin();
        let tones = 0.11 * (TAU * 130.81 * t + 0.2).sin()
            + 0.10 * (TAU * 329.63 * t + 0.9).cos()
            + 0.09 * (TAU * 880.0 * t + 1.5).sin()
            + 0.08 * (TAU * 2_217.46 * t + 2.1).cos()
            + 0.07 * (TAU * 5_274.04 * t + 0.7).sin()
            + 0.05 * (TAU * 10_548.08 * t + 1.9).cos();
        let outer_env = if i < fade {
            0.5 - 0.5 * (core::f64::consts::PI * (i as f64) / (fade as f64)).cos()
        } else if i + fade >= n {
            let rem = n - 1 - i;
            0.5 - 0.5 * (core::f64::consts::PI * (rem as f64) / (fade as f64)).cos()
        } else {
            1.0
        };
        raw.push(outer_env * (p_s + dyn_mod * (tones + 0.14 * chirp_phase.sin())));
    }
    let rms = (raw.iter().map(|&v| v * v).sum::<f64>() / (n.max(1) as f64))
        .sqrt()
        .max(1.0e-12);
    let scale = 0.26 / rms;
    for v in &mut raw {
        *v *= scale;
    }
    raw
}

pub fn shift_right(sig: &[f64], pdc: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; sig.len()];
    if pdc < sig.len() {
        out[pdc..].copy_from_slice(&sig[..sig.len() - pdc]);
    }
    out
}

pub fn make_linear_sweep_windows(n: usize, ctrl_idx: usize, nw: usize) -> Vec<SweepWindowSlice> {
    let step = n / nw.max(1);
    (0..nw)
        .map(|w| {
            let start_frame = w * step;
            let end_frame = if w + 1 == nw { n } else { (w + 1) * step };
            let mid = 0.5 * ((start_frame + end_frame) as f64) / (n as f64);
            let mut u = [0.0_f32; 16];
            u[ctrl_idx] = (-1.0 + 2.0 * mid) as f32;
            SweepWindowSlice {
                start_frame,
                end_frame,
                u_norm: u,
                switch_opts: [0; 16],
                weight: 1.0,
            }
        })
        .collect()
}

pub fn render_sona_vm_at_pose(
    bin: &[u8],
    tier: Tier,
    sr: f64,
    offline_bounce: bool,
    dry: &[f64],
    phys_ctrls: &[f32],
) -> Vec<f64> {
    let view = DnamBinView::parse(bin).expect("parse dnam-bin");
    let mut vm =
        SonaVm::<DefaultMathBackend>::from_view_owned(&view, tier, sr as f32, offline_bounce)
            .expect("init SonaVm");
    let updates: Vec<(usize, f32)> = phys_ctrls.iter().copied().enumerate().collect();
    vm.set_controls_batch(&updates).expect("set_controls_batch");
    let lat = vm.get_latency_samples();
    let n = dry.len();
    let mut in_f32: Vec<f32> = dry.iter().map(|&v| v as f32).collect();
    in_f32.resize(n + lat, 0.0);
    let mut ol = vec![0.0_f32; n + lat];
    let mut or = vec![0.0_f32; n + lat];
    vm.process_block(&in_f32, &in_f32, &mut ol, &mut or)
        .expect("process_block");
    ol[lat..lat + n].iter().map(|&v| f64::from(v)).collect()
}

pub fn rms_db_mono(sig: &[f64]) -> f64 {
    let e: f64 = sig.iter().map(|&v| v * v).sum::<f64>() / (sig.len().max(1) as f64);
    20.0 * e.sqrt().max(1.0e-12).log10()
}
