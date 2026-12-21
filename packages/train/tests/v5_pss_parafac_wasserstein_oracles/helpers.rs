#![forbid(unsafe_code)]
//! Shared synthetic test-signal and model builders for `v5_pss_parafac_wasserstein_oracles`.

use core::f64::consts::{PI, TAU};

use dnam_train::losses::fft::Radix2FftPlan;
use dnam_train::solver::booster::set_strip_unity_passthrough;
use dnam_train::solver::model::{SonaV5ModelF64, SparseErTapF64};
use dnam_train::solver::vector_fit::BlaStimulusFraming;
use dnam_train::solver::vector_fit::wh_split::parafac::{PARAFAC_ERB_MAX_HZ, PARAFAC_ERB_MIN_HZ};
use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT};

pub(super) fn synth_periodic_odd_multisine(
    sr: f64,
    n_per: usize,
) -> (Vec<f64>, BlaStimulusFraming) {
    let df = sr / (n_per as f64);
    let k_min = ((PARAFAC_ERB_MIN_HZ / df).floor() as usize).max(3) | 1;
    let k_max = ((PARAFAC_ERB_MAX_HZ / df).ceil() as usize).min(n_per / 2 - 3);
    let odds: Vec<usize> = (k_min..=k_max).step_by(2).collect();
    let mut rng = 0x5EED_9182_7364_55AA_u64;
    let mut excited_bins = Vec::new();
    for chunk in odds.chunks(4) {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let drop_idx = ((rng >> 33) as usize) % chunk.len();
        for (i, &k) in chunk.iter().enumerate() {
            if i != drop_idx {
                excited_bins.push(k);
            }
        }
    }
    let plan = Radix2FftPlan::new(n_per).expect("valid radix-2 FFT");
    let mut re = vec![0.0_f64; n_per];
    let mut im = vec![0.0_f64; n_per];
    let amp = 0.5 * (n_per as f64) / (excited_bins.len() as f64).sqrt();
    for &k in &excited_bins {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let ph = TAU * (((rng >> 11) as f64) / ((1_u64 << 53) as f64));
        let (s, c) = ph.sin_cos();
        re[k] = amp * c;
        im[k] = amp * s;
        re[n_per - k] = amp * c;
        im[n_per - k] = -amp * s;
    }
    plan.ifft_in_place(&mut re, &mut im);
    let rms = (re.iter().map(|&v| v * v).sum::<f64>() / (n_per as f64))
        .sqrt()
        .max(1.0e-12);
    let scale = 0.28 / rms;
    for v in &mut re {
        *v *= scale;
    }
    let framing = BlaStimulusFraming {
        period_fft_len: Some(n_per),
        sample_range: Some((0, n_per)),
        excited_bins: Some(excited_bins),
    };
    (re, framing)
}

pub(super) fn svf_biquad_process(
    x: &[f64],
    sr: f64,
    fc_hz: f64,
    k: f64,
    c_u: f64,
    c_bp: f64,
    c_lp: f64,
) -> Vec<f64> {
    let g = (PI * fc_hz.clamp(10.0, 0.46 * sr) / sr).tan();
    let a1 = 1.0 / (1.0 + g * (g + k));
    let a2 = g * a1;
    let a3 = g * a2;
    let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
    x.iter()
        .map(|&u| {
            let v3 = u - s2;
            let v1 = a1 * s1 + a2 * v3;
            let v2 = s2 + a2 * s1 + a3 * v3;
            s1 = 2.0 * v1 - s1;
            s2 = 2.0 * v2 - s2;
            c_u * u + c_bp * v1 + c_lp * v2
        })
        .collect()
}

pub(super) fn play_adaa1_process(x: &[f64], drive: f64, rho: f64, eta: f64, sr: f64) -> Vec<f64> {
    let demag = (-1.0 / (0.015 * sr)).exp();
    let mut z = 0.0_f64;
    let mut r_prev = 0.0_f64;
    let mut y_out = Vec::with_capacity(x.len());
    let adaa = |a: f64, b: f64| -> f64 {
        let diff = b - a;
        if diff.abs() < 1.0e-6 {
            let m = 0.5 * (a + b);
            m / (1.0 + m * m).sqrt()
        } else {
            ((1.0 + b * b).sqrt() - (1.0 + a * a).sqrt()) / diff
        }
    };
    for &u in x {
        let r = (drive * u).clamp(-64.0, 64.0);
        let z_dec = demag * z;
        let z_next = z_dec.clamp(r - rho, r + rho);
        let s_curr = (1.0 - eta) * r + eta * z_next;
        let s_prev = (1.0 - eta) * r_prev + eta * z;
        y_out.push(adaa(s_prev, s_curr));
        r_prev = r;
        z = z_next;
    }
    y_out
}

pub(super) fn build_pss_test_model(sr: f64, tau_rel_s: f64) -> SonaV5ModelF64 {
    let mut model = SonaV5ModelF64::new(sr);
    model.oversample_factor = 1;
    model.header_flags = DNBN_FLAG_SINGLE_INPUT | DNBN_FLAG_STEREO_OUT;
    set_strip_unity_passthrough(&mut model.strips[0]);
    let s0 = &mut model.strips[0];
    s0.stages_l[0].log2_fc_hz = [
        420.0_f64.log2(),
        1_100.0_f64.log2(),
        2_600.0_f64.log2(),
        5_200.0_f64.log2(),
    ];
    s0.stages_l[0].k = [0.65, 0.80, 0.90, 1.10];
    s0.stages_l[0].c_u = [0.55; 4];
    s0.stages_l[0].c_bp = [0.30, -0.25, 0.20, -0.15];
    s0.stages_l[0].c_lp = [0.45, 0.35, 0.25, 0.20];
    s0.stages_d[0].tau_atk_inv_hz = [1.0 / 0.0015; 4];
    s0.stages_d[0].tau_rel_inv_hz = [1.0 / tau_rel_s; 4];
    s0.stages_d[0].beta_rect = [1.0; 4];
    s0.stages_d[0].vca_theta_lin = [0.06; 4];
    s0.stages_d[0].vca_c_knee = [0.08; 4];
    s0.stages_d[0].vca_l_scale = [0.08_f64.log2(); 4];
    s0.stages_d[0].vca_slope = [-0.55; 4];
    s0.stages_d[0].vca_b_makeup = [0.18; 4];
    s0.stages_s[0].drive = [2.4, 2.8, 2.2, 3.0];
    s0.stages_s[0].lin_mix = [0.20; 4];
    s0.stages_s[0].hyst_rho = [0.22; 4];
    s0.stages_s[0].hyst_eta = [0.48; 4];
    s0.stages_l[4].log2_fc_hz = [
        320.0_f64.log2(),
        950.0_f64.log2(),
        2_400.0_f64.log2(),
        6_000.0_f64.log2(),
    ];
    s0.stages_l[4].k = [0.75; 4];
    s0.stages_l[4].c_u = [0.65; 4];
    s0.stages_l[4].c_lp = [0.35; 4];
    s0.w_ro_lr[0][0] = 0.85;
    s0.w_ro_lr[1][0] = 0.78;
    s0.w_ro_lr[0][1] = 0.12;
    s0.w_ro_lr[1][1] = -0.10;
    model.t_reflections[0] = SparseErTapF64 {
        delay_samples_48k: 17.5,
        gain_l: 0.14,
        gain_r: -0.11,
        damp_log2_fc_hz: 3_800.0_f64.log2(),
    };
    model
}
