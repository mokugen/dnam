#![forbid(unsafe_code)]
//! Shared deterministic fixtures and model builders for `v5_bilevel_gnvpro_oracles.rs`.

use core::f64::consts::{FRAC_PI_2, PI, TAU};

use dnam_kernels::SONA_V5_FEATURES_PER_STRIP;
use dnam_train::{
    DefaultMathBackend, EmpiricalFisherLbfgs, MAX_LOG2_FC_HZ, MIN_LOG2_FC_HZ, POINCARE_H2_MIN_K,
    SonaV5ModelF64, decode_contractive_m4, poincare_h0_scale_for_k,
    safeguarded_quadratic_armijo_step, set_strip_unity_passthrough, uplo_u_index,
    uplo_u_packed_len,
};
use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DnamBinView};
use dnam_vm::{SonaVm, Tier};

pub(crate) fn make_multisine_dry(n: usize, sr: f64, seed_phase: f64) -> Vec<f64> {
    let freqs = [
        98.0_f64, 146.83, 220.0, 329.63, 493.88, 739.99, 1_108.73, 1_661.22, 2_489.02, 3_729.31,
        5_587.65,
    ];
    (0..n)
        .map(|i| {
            let t = (i as f64) / sr;
            let env = if i < 64 {
                (i as f64) / 64.0
            } else if i < n / 2 {
                0.88
            } else {
                0.42
            };
            let mut s = 0.0_f64;
            for (k, &f) in freqs.iter().enumerate() {
                let amp = 0.22 / (1.0 + 0.14 * (k as f64));
                let ph = seed_phase + 1.19 * (k as f64) * (k as f64 + 1.0);
                s += amp * (TAU * f * t + ph).sin();
            }
            (env * s).clamp(-0.95, 0.95)
        })
        .collect()
}

pub(crate) fn make_incoherent_target(n: usize, sr: f64) -> Vec<f64> {
    let freqs = [
        104.65_f64, 155.56, 233.08, 349.23, 523.25, 783.99, 1_174.66, 1_760.0, 2_637.02, 3_951.07,
    ];
    (0..n)
        .map(|i| {
            let t = (i as f64) / sr;
            let env = if i < 64 {
                (i as f64) / 64.0
            } else if i < n / 2 {
                0.88
            } else {
                0.42
            };
            let mut s = 0.0_f64;
            for (k, &f) in freqs.iter().enumerate() {
                let amp = 0.19 / (1.0 + 0.14 * (k as f64));
                s += amp * (TAU * f * t + 0.83 * (k as f64) + FRAC_PI_2).cos();
            }
            (0.85 * (2.2 * env * s).tanh()).clamp(-0.95, 0.95)
        })
        .collect()
}

pub(crate) fn shift_right_pdc(src: &[f64], pdc: usize) -> Vec<f64> {
    let n = src.len();
    let mut out = vec![0.0_f64; n];
    if pdc < n {
        out[pdc..n].copy_from_slice(&src[..n - pdc]);
    }
    out
}

pub(crate) fn render_vm_mono(
    bin: &[u8],
    tier: Tier,
    sr: f64,
    offline_bounce: bool,
    in_l: &[f64],
) -> (Vec<f64>, usize) {
    let view = DnamBinView::parse(bin).expect("valid v5 dnam-bin");
    let mut vm =
        SonaVm::<DefaultMathBackend>::from_view_owned(&view, tier, sr as f32, offline_bounce)
            .expect("hydrate SonaVm");
    let pdc = vm.get_latency_samples();
    let n = in_l.len();
    let in_f32: Vec<f32> = in_l.iter().map(|&v| v as f32).collect();
    let mut ol = vec![0.0_f32; n];
    let mut or = vec![0.0_f32; n];
    vm.process_block(&in_f32, &in_f32, &mut ol, &mut or)
        .expect("SonaVm process_block");
    (ol.into_iter().map(f64::from).collect(), pdc)
}

/// Runs `EmpiricalFisherLbfgs` on a real 6-pole mixed-Q (`k = 0.05` `Q = 20` + `k = 1.0` broad)
/// `TPT-SVF` transfer-matching problem (`18`-D `>> m = 7`) with or without Poincaré $\mathbb{H}^2$
/// diagonal `H_0` preconditioning, returning steps to reach `1e-4 * f_init`.
pub(crate) fn run_poincare_q20_svf_valley(use_poincare: bool) -> usize {
    let sr = 48_000.0_f64;
    let target_fc = [160.0_f64, 480.0, 920.0, 1_850.0, 3_900.0, 7_600.0];
    let target_k = [1.05_f64, 0.05, 0.95, 0.05, 0.05, 1.15];
    let target_g = [0.75_f64, 0.90, -0.65, 0.85, -0.80, 0.70];
    let init_fc = [195.0_f64, 496.0, 790.0, 1_795.0, 4_025.0, 6_600.0];
    let init_k = [0.85_f64, 0.09, 0.75, 0.085, 0.095, 0.80];
    let init_g = [0.55_f64, 0.70, -0.45, 0.65, -0.60, 0.50];

    let n_bins = 128_usize;
    let w_bins: Vec<f64> = (0..n_bins)
        .map(|b| {
            let t = (b as f64) / ((n_bins - 1) as f64);
            let f = 60.0 * (12_000.0 / 60.0_f64).powf(t);
            (PI * f / sr).tan()
        })
        .collect();

    let tanh_lim = 6.5_f64;
    let encode_tanh = |v: f64, lo: f64, hi: f64| -> f64 {
        let mid = 0.5 * (lo + hi);
        let half = 0.5 * (hi - lo);
        let tl = tanh_lim.tanh();
        ((v - mid) / half).clamp(-tl, tl).atanh()
    };
    let decode_tanh = |u: f64, lo: f64, hi: f64| -> f64 {
        0.5 * (lo + hi) + 0.5 * (hi - lo) * u.clamp(-tanh_lim, tanh_lim).tanh()
    };
    let eval_svf_bp = |u_fc: f64, eta: f64, u_g: f64, w_b: f64| -> (f64, f64) {
        let fc = decode_tanh(u_fc, MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ).exp2();
        let k = eta.exp().clamp(POINCARE_H2_MIN_K, 4.0);
        let gain = decode_tanh(u_g, -4.0, 4.0);
        let g = (PI * fc / sr).tan();
        let num_im = gain * k * g * w_b;
        let den_re = g * g - w_b * w_b;
        let den_im = k * g * w_b;
        let d2 = (den_re * den_re + den_im * den_im).max(1.0e-24);
        (num_im * den_im / d2, num_im * den_re / d2)
    };

    let n_poles = 6_usize;
    let dim = 3 * n_poles;
    let (mut x_tgt, mut x, mut lo, mut hi) = (
        vec![0.0; dim],
        vec![0.0; dim],
        vec![0.0; dim],
        vec![0.0; dim],
    );
    for p in 0..n_poles {
        x_tgt[3 * p] = encode_tanh(target_fc[p].log2(), MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
        x_tgt[3 * p + 1] = target_k[p].ln();
        x_tgt[3 * p + 2] = encode_tanh(target_g[p], -4.0, 4.0);
        x[3 * p] = encode_tanh(init_fc[p].log2(), MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
        x[3 * p + 1] = init_k[p].ln();
        x[3 * p + 2] = encode_tanh(init_g[p], -4.0, 4.0);
        lo[3 * p] = -tanh_lim;
        hi[3 * p] = tanh_lim;
        lo[3 * p + 1] = POINCARE_H2_MIN_K.ln();
        hi[3 * p + 1] = 4.0_f64.ln();
        lo[3 * p + 2] = -tanh_lim;
        hi[3 * p + 2] = tanh_lim;
    }

    let mut tgt_re = vec![0.0_f64; n_bins];
    let mut tgt_im = vec![0.0_f64; n_bins];
    for (bi, &wb) in w_bins.iter().enumerate() {
        for p in 0..n_poles {
            let (hr, hi_im) = eval_svf_bp(x_tgt[3 * p], x_tgt[3 * p + 1], x_tgt[3 * p + 2], wb);
            tgt_re[bi] += hr;
            tgt_im[bi] += hi_im;
        }
    }
    let eval_loss = |v: &[f64]| -> f64 {
        w_bins
            .iter()
            .enumerate()
            .map(|(bi, &wb)| {
                let (mut re, mut im) = (0.0_f64, 0.0_f64);
                for p in 0..n_poles {
                    let (hr, hi_im) = eval_svf_bp(v[3 * p], v[3 * p + 1], v[3 * p + 2], wb);
                    re += hr;
                    im += hi_im;
                }
                0.5 * ((re - tgt_re[bi]).powi(2) + (im - tgt_im[bi]).powi(2))
            })
            .sum()
    };
    let eval_grad = |v: &[f64]| -> Vec<f64> {
        let eps = 1.0e-6;
        (0..dim)
            .map(|i| {
                let (mut vp, mut vm) = (v.to_vec(), v.to_vec());
                vp[i] += eps;
                vm[i] -= eps;
                (eval_loss(&vp) - eval_loss(&vm)) / (2.0 * eps)
            })
            .collect()
    };

    let mut opt = EmpiricalFisherLbfgs::new(dim);
    let f_init = eval_loss(&x);
    let target_loss = 1.0e-4 * f_init;
    let mut f = f_init;
    let mut g = eval_grad(&x);
    for step in 1..=120 {
        if f <= target_loss {
            return step - 1;
        }
        if use_poincare {
            let mut scales = vec![1.0_f64; dim];
            for p in 0..n_poles {
                scales[3 * p] = poincare_h0_scale_for_k(x[3 * p + 1].exp());
            }
            opt.set_poincare_h0_scales(&scales);
        }
        let dir = opt.compute_direction(&g);
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        for _ in 0..10 {
            let cand: Vec<f64> = (0..dim)
                .map(|i| (x[i] + alpha * dir[i]).clamp(lo[i], hi[i]))
                .collect();
            let f_tr = eval_loss(&cand);
            if f_tr < f {
                let g_tr = eval_grad(&cand);
                let s: Vec<f64> = (0..dim).map(|i| cand[i] - x[i]).collect();
                let y: Vec<f64> = (0..dim).map(|i| g_tr[i] - g[i]).collect();
                opt.record_curvature(s, y);
                x = cand;
                f = f_tr;
                g = g_tr;
                accepted = true;
                break;
            }
            let g0_eff: f64 =
                (0..dim).map(|i| g[i] * (cand[i] - x[i])).sum::<f64>() / alpha.max(1.0e-12);
            alpha = safeguarded_quadratic_armijo_step(f, f_tr, g0_eff, alpha);
        }
        if !accepted {
            opt.reset_history();
        }
    }
    120
}

pub(crate) fn build_dark_cab_overdrive_truth(sr: f64) -> SonaV5ModelF64 {
    let mut truth = SonaV5ModelF64::new(sr);
    truth.oversample_factor = 2;
    truth.header_flags = DNBN_FLAG_SINGLE_INPUT;
    set_strip_unity_passthrough(&mut truth.strips[0]);
    truth.g_di_lr = [0.0; 2];
    for c in 0..4 {
        truth.strips[0].stages_s[c].drive = [4.5; 4];
        truth.strips[0].stages_s[c].g_even = [0.35; 4];
        truth.strips[0].stages_s[c].lin_mix = [0.05; 4];
    }
    for st in 4..6 {
        truth.strips[0].stages_l[st].log2_fc_hz = [9.75; 4];
        truth.strips[0].stages_l[st].k = [0.75; 4];
        truth.strips[0].stages_l[st].c_u = [0.0; 4];
        truth.strips[0].stages_l[st].c_lp = [1.0; 4];
        truth.strips[0].stages_l[st].c_bp = [0.0; 4];
    }
    truth.strips[0].w_ro_lr = [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2];
    for l in 0..4 {
        truth.strips[0].w_ro_lr[0][16 + l] = 0.25;
        truth.strips[0].w_ro_lr[1][16 + l] = 0.25;
    }
    truth
}

pub(crate) fn build_multi_rhs_truth_triplet(
    sr: f64,
) -> (SonaV5ModelF64, SonaV5ModelF64, SonaV5ModelF64) {
    let mut truth = SonaV5ModelF64::new(sr);
    truth.oversample_factor = 1;
    truth.header_flags = DNBN_FLAG_SINGLE_INPUT;
    set_strip_unity_passthrough(&mut truth.strips[0]);
    truth.strips[0].stages_l[0].log2_fc_hz = [7.6, 8.9, 10.2, 11.4];
    // Nonlinear `S_0` + `S_2` sandwiching `M_1` so cross-lane mixing in `M_1` generates genuine
    // intermodulation products that linear readout projection alone cannot recover when `M_1 = I`.
    truth.strips[0].stages_s[0].lin_mix = [0.0; 4];
    truth.strips[0].stages_s[0].drive = [3.8, 0.25, 3.0, 0.25];
    truth.strips[0].stages_s[0].g_even = [0.35, 0.0, -0.30, 0.0];
    truth.strips[0].stages_s[2].lin_mix = [0.0; 4];
    truth.strips[0].stages_s[2].drive = [2.8, 2.6, 2.4, 2.2];
    truth.strips[0].stages_s[2].g_even = [-0.20, 0.25, -0.15, 0.20];
    let u_m1 = [
        0.55, -0.45, 0.35, 0.20, 0.40, 0.50, -0.35, 0.25, -0.30, 0.35, 0.45, -0.20, -0.25, -0.20,
        0.30, 0.50,
    ];
    truth.strips[0].stages_m[1].cols = decode_contractive_m4(&u_m1);

    let mut m_aux1 = truth.clone();
    m_aux1.strips[0].w_ro_lr = [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2];
    m_aux1.strips[0].w_ro_lr[0][16] = 0.85;
    m_aux1.strips[0].w_ro_lr[0][18] = -0.60;
    m_aux1.strips[0].w_ro_lr[1] = m_aux1.strips[0].w_ro_lr[0];

    let mut m_aux2 = truth.clone();
    m_aux2.strips[0].w_ro_lr = [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2];
    m_aux2.strips[0].w_ro_lr[0][17] = -0.75;
    m_aux2.strips[0].w_ro_lr[0][19] = 0.90;
    m_aux2.strips[0].w_ro_lr[1] = m_aux2.strips[0].w_ro_lr[0];

    (truth, m_aux1, m_aux2)
}

pub(crate) fn make_correlated_gram(dim: usize) -> Vec<f64> {
    let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
    for c in 0..dim {
        let sc = 0.2 + 2.5 * (((c * 5) % 7) as f64) / 6.0;
        for r in 0..=c {
            let sr = 0.2 + 2.5 * (((r * 5) % 7) as f64) / 6.0;
            let corr = if r == c {
                1.0
            } else {
                0.96_f64.powi((c - r) as i32)
            };
            gram[uplo_u_index(r, c)] = sc * sr * corr;
        }
    }
    gram
}

/// Computes `(rms_parity_db, spectral_parity_db)` between `Live 2x` and `Master 4x` VM renders.
pub(crate) fn measure_live_vs_master_parity_db(
    y_live: &[f64],
    pdc_live: usize,
    y_master: &[f64],
    pdc_master: usize,
    warmup: usize,
) -> (f64, f64) {
    let n = y_live.len().min(y_master.len());
    let active = n - pdc_master.max(pdc_live) - warmup;
    let e_live: f64 = (0..active)
        .map(|i| y_live[pdc_live + warmup + i].powi(2))
        .sum();
    let e_master: f64 = (0..active)
        .map(|i| y_master[pdc_master + warmup + i].powi(2))
        .sum();
    let rms_db = (10.0 * (e_live.max(1.0e-18) / e_master.max(1.0e-18)).log10()).abs();

    let n_fft = 1_024_usize;
    let plan = dnam_train::Radix2FftPlan::new(n_fft).expect("fft");
    let mut rl = vec![0.0_f64; n_fft];
    let mut il = vec![0.0_f64; n_fft];
    let mut rm = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    for i in 0..n_fft {
        rl[i] = y_live[pdc_live + warmup + i];
        rm[i] = y_master[pdc_master + warmup + i];
    }
    plan.fft_in_place(&mut rl, &mut il);
    plan.fft_in_place(&mut rm, &mut im);
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for k in 2..=(n_fft * 18_000 / 48_000) {
        let pl = rl[k] * rl[k] + il[k] * il[k];
        let pm = rm[k] * rm[k] + im[k] * im[k];
        if pm > 1.0e-4 {
            num += pm * (10.0 * (pl.max(1.0e-18) / pm).log10()).abs();
            den += pm;
        }
    }
    (rms_db, num / den.max(1.0e-12))
}
