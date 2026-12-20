#![forbid(unsafe_code)]
//! Synthetic parametric-drive and `SonaVm` rendering helpers for
//! `tests/v5_afars_circuit_union.rs` (`ADR-0030`, `REQ-5.5`).

use core::f64::consts::TAU;

use dnam_train::{DefaultMathBackend, SweepWindowSlice};
use dnam_vm::bin::DnamBinView;
use dnam_vm::{SonaVm, Tier};

pub fn synth_parametric_drive_signal(
    dry: &[f64],
    u0_fn: impl Fn(usize) -> f64,
    u1_fn: impl Fn(usize) -> f64,
    sw: u8,
) -> Vec<f64> {
    let mut lp_z = 0.0_f64;
    let pole = if sw == 1 { 0.45 } else { 0.0 };
    let mut out = Vec::with_capacity(dry.len());
    for (i, &x) in dry.iter().enumerate() {
        let gain = 0.65 + 0.25 * u0_fn(i);
        let out_trim = 0.85 + 0.15 * u1_fn(i);
        let d = (gain * x).clamp(-1.5, 1.5);
        let nl = out_trim * (d - 0.04 * d * d * d);
        lp_z = (1.0 - pole) * nl + pole * lp_z;
        out.push(lp_z);
    }
    out
}

pub fn synth_4regime_dry(n: usize, sr: f64) -> Vec<f64> {
    let q = (n / 4).max(1);
    let fade = 32_usize;
    let mut out = Vec::with_capacity(n);
    let mut chirp_phase = 0.0_f64;
    for i in 0..n {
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
        let x = if i < q {
            0.22 * (TAU * 110.0 * t).sin()
                + 0.20 * (TAU * 370.0 * t + 0.5).cos()
                + 0.18 * (TAU * 1_190.0 * t + 1.1).sin()
                + 0.16 * (TAU * 3_120.0 * t + 1.7).cos()
                + 0.14 * (TAU * 5_400.0 * t + 2.3).sin()
                + 0.10 * (TAU * 8_900.0 * t + 0.3).cos()
                + 0.08 * (TAU * 13_200.0 * t + 1.4).sin()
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
        out.push(env * x);
    }
    out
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
