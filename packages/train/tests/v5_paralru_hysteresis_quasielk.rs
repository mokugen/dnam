#![forbid(unsafe_code)]

//! End-to-end verification of `SONA v5.0` asymmetric `ParaLRU` ballistics, demagnetized
//! `Play-ADAA1` hysteresis, `SimdF64x4` BPTT central-FD exactness (`< 1e-6`), multi-rate
//! `44.1..384 kHz` `REQ-5.5 < 0.06 dB` parity, and live `wgpu <-> CPU` single-encoder
//! `262,144`-subsample (`1,024`-tile) hierarchical `Quasi-ELK` + `Play-ADAA1` forward/adjoint
//! parity (`ADR-0030`, `REQ-4.2`, `REQ-5.5`, `ref[train.pipeline.webgpu-scans-and-ozaki]`,
//! `ref[train.pipeline.isomorphism-parity]`).

use dnam_kernels::{MAX_PARALRU_R_F32, SHAPE_S_DEMAG_TAU_SEC};
use dnam_train::{
    CpuRunner, SonaV5EvalConfig, SonaV5ModelF64, StripDsAdjInput, StripDsFwdInput, StripLmAdjInput,
    StripLmFwdInput, WgpuRunner,
    abi::{
        DS_PARAMS_VEC4_STRIDE, LM_PARAMS_VEC4_STRIDE, MAX_HIER_FRAMES, MAX_HIER_TILES,
        STRIP_DS_FLAG_MASTER_4X, STRIP_LM_FLAG_HAS_MOD_INPUTS, STRIP_LM_STAGE_CELL_LM,
        StripDsUniforms, StripLmUniforms, ds_param_slots, lm_param_slots,
    },
    encode_v5_model_to_dnam_bin, eval_v5_model_chunked_bptt_carrying_state, eval_v5_model_forward,
    eval_v5_model_forward_and_bptt, eval_v5_model_forward_carrying_state, reduce_tile_param_grads,
};
use dnam_vm::bin::{DNBN_FLAG_STEREO_OUT, DnamBinView};
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

fn max_vec4_err(a: &[[f32; 4]], b: &[[f32; 4]]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let mut err = 0.0_f32;
    let mut peak = 1.0_f32;
    for (va, vb) in a.iter().zip(b) {
        for l in 0..4 {
            err = err.max((va[l] - vb[l]).abs());
            peak = peak.max(va[l].abs()).max(vb[l].abs());
        }
    }
    (err, peak)
}

fn build_strip0_model(
    tau_atk: [f64; 4],
    tau_rel: [f64; 4],
    hyst_rho: [f64; 4],
    hyst_eta: [f64; 4],
) -> SonaV5ModelF64 {
    let mut m = SonaV5ModelF64::new(48_000.0);
    m.oversample_factor = 2;
    m.header_flags = DNBN_FLAG_STEREO_OUT;
    m.tier_gain_trim = [1.0; 4];
    m.g_di_lr = [0.0; 2];

    let st = &mut m.strips[0];
    st.w_in_mid = [0.65, -0.45, 0.50, 0.35];
    st.w_in_side = [0.20, 0.15, -0.18, 0.12];
    for i in 0..6 {
        st.stages_l[i].log2_fc_hz = [8.8, 9.8, 10.8, 11.8];
        st.stages_l[i].k = [0.75, 0.90, 1.05, 0.80];
        st.stages_l[i].c_lp = [0.35, 0.30, 0.25, 0.40];
        st.stages_l[i].c_bp = [0.15, -0.12, 0.18, -0.10];
        st.stages_l[i].c_u = [0.55, 0.60, 0.50, 0.55];
        if i > 0 {
            st.stages_l[i].env_w_g = [0.25, -0.20, 0.18, -0.15];
            st.stages_l[i].env_w_k = [0.20, 0.15, 0.25, 0.10];
        }
    }
    for m_idx in 0..5 {
        st.stages_m[m_idx].cols = [
            [0.85, 0.06, -0.04, 0.03],
            [-0.05, 0.82, 0.07, -0.03],
            [0.04, -0.06, 0.84, 0.05],
            [-0.03, 0.04, -0.05, 0.86],
        ];
        st.stages_m[m_idx].ms_couple = 0.15;
    }
    for c in 0..4 {
        st.stages_d[c].tau_atk_inv_hz = tau_atk;
        st.stages_d[c].tau_rel_inv_hz = tau_rel;
        st.stages_d[c].beta_signed = [0.15, -0.12, 0.10, -0.08];
        st.stages_d[c].beta_rect = [0.85, 0.75, 0.80, 0.70];
        st.stages_d[c].stereo_link = [0.35, 0.45, 0.25, 0.50];
        st.stages_d[c].vca_theta_lin = [0.02; 4];
        st.stages_d[c].vca_c_knee = [0.08; 4];
        st.stages_d[c].vca_l_scale = [-3.0; 4];
        st.stages_d[c].vca_slope = [0.55, 0.45, -0.25, 0.60];
        st.stages_d[c].vca_b_makeup = [0.12, -0.06, 0.15, 0.08];
        st.stages_d[c].b_dyn = [0.08, -0.05, 0.06, -0.04];

        st.stages_s[c].drive = [2.2, 1.9, 2.5, 1.7];
        st.stages_s[c].g_even = [0.14, -0.11, 0.16, -0.09];
        st.stages_s[c].wf_mix = [0.20, 0.15, 0.25, 0.10];
        st.stages_s[c].lin_mix = [0.15, 0.20, 0.10, 0.25];
        st.stages_s[c].hyst_rho = hyst_rho;
        st.stages_s[c].hyst_eta = hyst_eta;
    }
    for f in 0..28 {
        st.w_ro_lr[0][f] = 0.20 * ((f as f64) * 0.41 + 0.5).sin();
        st.w_ro_lr[1][f] = 0.20 * ((f as f64) * 0.59 - 0.3).cos();
    }
    m.snap_to_v5_wire_precision();
    m
}

#[test]
fn test_legacy_0x0000_0ulp_parity_and_asymmetric_10ms_1_5s_step_oracle() {
    // 1. Legacy 0x0000 0-ULP parity across wire encoding, SonaVm, and SonaV5ModelF64.
    let m_leg_a = build_strip0_model([0.0; 4], [80.0; 4], [0.0; 4], [0.0; 4]);
    let m_leg_b = build_strip0_model([80.0; 4], [80.0; 4], [0.0; 4], [0.5; 4]);
    let bin_a = encode_v5_model_to_dnam_bin(&m_leg_a, Tier::Lite).expect("encode legacy A");
    let bin_b = encode_v5_model_to_dnam_bin(&m_leg_b, Tier::Lite).expect("encode legacy B");
    let view_a = DnamBinView::parse(&bin_a).expect("parse legacy A");
    assert_eq!(view_a.arena0.strip_0._pad_64, [0; 4]);
    assert!(
        view_a
            .arena0
            .strip_0
            .hyst_rho_fp16
            .iter()
            .flatten()
            .all(|w| w.get() == 0)
    );

    let mut vm_a =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_a, Tier::Lite, 48_000.0).unwrap();
    let mut vm_b =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_b, Tier::Lite, 48_000.0).unwrap();
    let n = 512_usize;
    let in_l: Vec<f32> = (0..n)
        .map(|i| 0.5 * ((i as f32) * 0.071).sin() + 0.2 * ((i as f32) * 0.19).cos())
        .collect();
    let in_r: Vec<f32> = (0..n)
        .map(|i| -0.45 * ((i as f32) * 0.083).cos() + 0.25 * ((i as f32) * 0.13).sin())
        .collect();
    let (mut out_al, mut out_ar) = (vec![0.0_f32; n], vec![0.0_f32; n]);
    let (mut out_bl, mut out_br) = (vec![0.0_f32; n], vec![0.0_f32; n]);
    vm_a.process_block(&in_l, &in_r, &mut out_al, &mut out_ar)
        .unwrap();
    vm_b.process_block(&in_l, &in_r, &mut out_bl, &mut out_br)
        .unwrap();
    for i in 0..n {
        assert_eq!(
            out_al[i].to_bits(),
            out_bl[i].to_bits(),
            "legacy 0-ULP mismatch L at i={i}"
        );
        assert_eq!(
            out_ar[i].to_bits(),
            out_br[i].to_bits(),
            "legacy 0-ULP mismatch R at i={i}"
        );
    }

    // 2. 10 ms attack / 1.5 s release (150x asymmetry) Atom D step oracle:
    // isolate b_dyn * e through identity L/M/S so output directly reads envelope e[n]!
    let mut m_asym = SonaV5ModelF64::new(48_000.0);
    m_asym.oversample_factor = 2;
    m_asym.header_flags = DNBN_FLAG_STEREO_OUT;
    m_asym.tier_gain_trim = [1.0; 4];
    let st = &mut m_asym.strips[0];
    st.w_in_mid = [1.0, 0.0, 0.0, 0.0];
    st.stages_d[0].tau_atk_inv_hz = [100.0, 0.0, 0.0, 0.0]; // 10 ms attack
    st.stages_d[0].tau_rel_inv_hz = [1.0 / 1.5, 0.0, 0.0, 0.0]; // 1.5 s release
    st.stages_d[0].beta_rect = [1.0, 0.0, 0.0, 0.0];
    st.stages_d[0].vca_b_makeup = [-5.0, 0.0, 0.0, 0.0]; // suppress direct u_c -> 2^-5 * u_c
    st.stages_d[0].b_dyn = [1.0, 0.0, 0.0, 0.0];
    for c in 0..4 {
        st.stages_s[c].lin_mix = [1.0; 4];
    }
    st.stages_l[4].c_u = [1.0; 4];
    st.stages_l[5].log2_fc_hz = [14.0; 4]; // wide passband LP_5 reads DC envelope directly
    st.stages_l[5].k = [core::f64::consts::SQRT_2; 4];
    st.w_ro_lr[0][16] = 1.0; // L_5 LP lane 0
    st.w_ro_lr[1][16] = 1.0;
    m_asym.snap_to_v5_wire_precision();

    let n_step = 16_000_usize; // 333 ms at 48 kHz: 50 ms pulse (2,400) + 283 ms release
    let pulse_len = 2_400_usize;
    let x_l: Vec<f64> = (0..n_step)
        .map(|i| if i < pulse_len { 1.0 } else { 0.0 })
        .collect();
    let cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: 48_000.0,
        oversample_factor: 2,
        ..SonaV5EvalConfig::default()
    };
    let fwd = eval_v5_model_forward(&m_asym, &x_l, &x_l, &cfg).unwrap();
    let bin_asym = encode_v5_model_to_dnam_bin(&m_asym, Tier::Lite).unwrap();
    let mut vm =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_asym, Tier::Lite, 48_000.0).unwrap();
    let x_f32: Vec<f32> = x_l.iter().map(|&v| v as f32).collect();
    let (mut vm_l, mut vm_r) = (vec![0.0_f32; n_step], vec![0.0_f32; n_step]);
    vm.process_block(&x_f32, &x_f32, &mut vm_l, &mut vm_r)
        .unwrap();

    // Attack rises rapidly (after 25 ms = 1,200 frames, 1 - exp(-2.5) = 0.918).
    let peak_val = fwd.out_l[pulse_len - 1];
    let atk_25ms = fwd.out_l[1_200];
    assert!(
        atk_25ms > 0.85 * peak_val && peak_val > 0.90,
        "10 ms attack too slow: atk_25ms={atk_25ms} peak={peak_val}"
    );
    // Release decays slowly (after 250 ms = 12,000 frames post-pulse, exp(-0.25 / 1.5) = 0.846).
    let rel_250ms = fwd.out_l[pulse_len + 12_000];
    let ratio = rel_250ms / peak_val;
    assert!(
        (ratio - (-0.25_f64 / 1.5).exp()).abs() < 0.04,
        "1.5 s release mismatch: ratio={ratio} expected={}",
        (-0.25_f64 / 1.5).exp()
    );
    // Verify tight SonaV5ModelF64 <-> SonaVm forward parity across both the active attack pulse
    // (`< 1e-4`, proving exact `[0, 2*eps]` quartic rectifier parity) and the full `16,000`-frame
    // (`32,000`-subsample) `1.5 s` release tail (`< 8e-4`, bounded by the `0.5 ULP` `binary32`
    // `alpha_rel` quantization floor `27,200 * 2.93e-8 * e ~= 6.5e-4`).
    let max_attack_diff = fwd.out_l[..pulse_len]
        .iter()
        .zip(&vm_l[..pulse_len])
        .fold(0.0_f64, |m, (&a, &b)| m.max((a - f64::from(b)).abs()));
    assert!(
        max_attack_diff < 1.0e-4,
        "asymmetric ParaLRU attack SonaV5ModelF64 <-> SonaVm mismatch={max_attack_diff}"
    );
    let max_vm_diff = fwd
        .out_l
        .iter()
        .zip(&vm_l)
        .fold(0.0_f64, |m, (&a, &b)| m.max((a - f64::from(b)).abs()));
    assert!(
        max_vm_diff < 8.0e-4,
        "asymmetric ParaLRU SonaV5ModelF64 <-> SonaVm mismatch={max_vm_diff}"
    );

    // 3. [STAB-ZERO-DC] silence equilibrium on eval_v5_model_forward with active asymmetric ParaLRU:
    // zero input must yield exact 0.0 on every sample with zero non-zero DC floor.
    let zero_in = vec![0.0_f64; 1_024];
    let fwd_zero = eval_v5_model_forward(&m_asym, &zero_in, &zero_in, &cfg).unwrap();
    assert!(
        fwd_zero.out_l.iter().all(|&v| v == 0.0) && fwd_zero.out_r.iter().all(|&v| v == 0.0),
        "[STAB-ZERO-DC] active asymmetric ParaLRU leaked non-zero DC on silence: max_l={} max_r={}",
        fwd_zero.out_l.iter().fold(0.0_f64, |m, &v| m.max(v.abs())),
        fwd_zero.out_r.iter().fold(0.0_f64, |m, &v| m.max(v.abs())),
    );
}

#[test]
fn test_play_adaa1_rate_independent_bh_loop_and_multirate_parity_under_0_06_db() {
    // Pure Atom S Play-ADAA1 strip isolating hysteresis B-H loop and multi-rate parity!
    let mut m = SonaV5ModelF64::new(48_000.0);
    m.oversample_factor = 2;
    m.header_flags = DNBN_FLAG_STEREO_OUT;
    m.tier_gain_trim = [1.0; 4];
    let st = &mut m.strips[0];
    st.w_in_mid = [1.0, 0.0, 0.0, 0.0];
    st.stages_s[0].drive = [2.0, 0.0, 0.0, 0.0];
    st.stages_s[0].lin_mix = [0.0, 1.0, 1.0, 1.0];
    st.stages_s[0].hyst_rho = [0.30, 0.0, 0.0, 0.0];
    st.stages_s[0].hyst_eta = [0.55, 0.0, 0.0, 0.0];
    for c in 1..4 {
        st.stages_s[c].lin_mix = [1.0; 4];
    }
    st.stages_l[4].c_u = [1.0; 4];
    st.stages_l[5].log2_fc_hz = [14.5; 4];
    st.stages_l[5].k = [core::f64::consts::SQRT_2; 4];
    st.w_ro_lr[0][16] = 1.0;
    st.w_ro_lr[1][16] = 1.0;
    m.snap_to_v5_wire_precision();

    let bin = encode_v5_model_to_dnam_bin(&m, Tier::Lite).unwrap();

    // 1. Open B-H hysteresis loop + [STAB-ZERO-DC] silence relaxation at 48 kHz.
    let mut vm48 =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 48_000.0).unwrap();
    let f0 = 250.0_f64;
    let n_tone = 1_920_usize; // 10 full cycles of 250 Hz at 48 kHz (192 samples/cycle)
    let mut ys = vec![0.0_f32; n_tone];
    let mut yr = vec![0.0_f32; n_tone];
    let stim: Vec<f32> = (0..n_tone)
        .map(|i| (2.0 * core::f64::consts::PI * f0 * (i as f64) / 48_000.0).sin() as f32)
        .collect();
    vm48.process_block(&stim, &stim, &mut ys, &mut yr).unwrap();
    // Compare rising vs falling zero crossings in cycle 8 (samples 1536..1728):
    let c0 = 8 * 192;
    let y_rising = ys[c0];
    let y_falling = ys[c0 + 96];
    assert!(
        (y_rising - y_falling).abs() > 0.05,
        "Play-ADAA1 B-H loop must open at zero crossings: rising={y_rising} falling={y_falling}"
    );
    // Feed 300 ms of silence -> demagnetization tau = 25 ms decays state to < 1e-4 ([STAB-ZERO-DC]).
    let sil = vec![0.0_f32; 14_400];
    let (mut sl, mut sr) = (vec![0.0_f32; 14_400], vec![0.0_f32; 14_400]);
    vm48.process_block(&sil, &sil, &mut sl, &mut sr).unwrap();
    assert!(
        sl[14_399].abs() < 1.0e-4,
        "[STAB-ZERO-DC] violation after 300 ms silence: tail={}",
        sl[14_399]
    );

    // 2. Rate-independent B-H loop & REQ-5.5 < 0.06 dB parity across 44.1..384 kHz (Live & Master).
    let measure_rms_db = |sr_hz: f32, offline_4x: bool| -> f64 {
        let mut vm =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, sr_hz).unwrap();
        if offline_4x {
            vm.set_offline_bounce(true).unwrap();
        }
        let dur_sec = 0.08_f64;
        let n_tot = (f64::from(sr_hz) * dur_sec).round() as usize;
        let n_skip = n_tot / 2;
        let x: Vec<f32> = (0..n_tot)
            .map(|i| {
                let t = (i as f64) / f64::from(sr_hz);
                (0.75 * (2.0 * core::f64::consts::PI * 300.0 * t).sin()) as f32
            })
            .collect();
        let (mut ol, mut or) = (vec![0.0_f32; n_tot], vec![0.0_f32; n_tot]);
        vm.process_block(&x, &x, &mut ol, &mut or).unwrap();
        let mut e = 0.0_f64;
        for &v in &ol[n_skip..] {
            e += f64::from(v) * f64::from(v);
        }
        10.0 * (e / ((n_tot - n_skip) as f64)).max(1.0e-20).log10()
    };

    let ref_db = measure_rms_db(48_000.0, false);
    for &(sr, offline) in &[
        (44_100.0_f32, false),
        (48_000.0, true),
        (96_000.0, false),
        (96_000.0, true),
        (192_000.0, false),
        (384_000.0, false),
    ] {
        let db = measure_rms_db(sr, offline);
        let diff = (db - ref_db).abs();
        assert!(
            diff < 0.06,
            "Play-ADAA1 REQ-5.5 multirate parity exceeded 0.06 dB at sr={sr} offline={offline}: diff={diff:.4} dB"
        );
    }
}

#[test]
fn test_full_model_central_fd_asym_paralru_and_play_adaa1_under_1e6() {
    let model = build_strip0_model(
        [12_000.0, 10_000.0, 14_000.0, 16_000.0],
        [4_000.0, 3_200.0, 4_500.0, 5_000.0],
        [0.18, 0.24, 0.15, 0.22],
        [0.45, 0.35, 0.55, 0.40],
    );
    let n = 128_usize;
    // Burst-then-release stimulus so both fast attack and slow release transitions are strongly active.
    let in_l: Vec<f64> = (0..n)
        .map(|i| {
            let env = if i < 48 { 0.85 } else { 0.08 };
            env * ((i as f64) * 0.17).sin()
        })
        .collect();
    let in_r: Vec<f64> = (0..n)
        .map(|i| {
            let env = if i < 48 { 0.80 } else { 0.08 };
            -env * ((i as f64) * 0.23).cos()
        })
        .collect();
    let w_l: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.19).cos()).collect();
    let w_r: Vec<f64> = (0..n).map(|i| -0.85 * ((i as f64) * 0.11).sin()).collect();
    let cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: 48_000.0,
        oversample_factor: 2,
        ..SonaV5EvalConfig::default()
    };

    let bptt = eval_v5_model_forward_and_bptt(&model, &in_l, &in_r, &w_l, &w_r, &cfg).unwrap();
    let g = &bptt.grads.strips[0];

    let eval_scalar = |m: &SonaV5ModelF64| -> f64 {
        let f = eval_v5_model_forward(m, &in_l, &in_r, &cfg).unwrap();
        f.out_l.iter().zip(&w_l).map(|(&y, &w)| y * w).sum::<f64>()
            + f.out_r.iter().zip(&w_r).map(|(&y, &w)| y * w).sum::<f64>()
    };

    let eps = 2.0e-5_f64;
    let eps_tau = 2.0e-1_f64;
    type MutFn = fn(&mut SonaV5ModelF64, f64);
    let probes: [(&str, f64, f64, MutFn); 8] = [
        (
            "D0.tau_atk[0]",
            g.stages_d[0].tau_atk_inv_hz[0],
            eps_tau,
            |m, d| m.strips[0].stages_d[0].tau_atk_inv_hz[0] += d,
        ),
        (
            "D0.tau_rel[0]",
            g.stages_d[0].tau_rel_inv_hz[0],
            eps_tau,
            |m, d| m.strips[0].stages_d[0].tau_rel_inv_hz[0] += d,
        ),
        (
            "D2.tau_atk[1]",
            g.stages_d[2].tau_atk_inv_hz[1],
            eps_tau,
            |m, d| m.strips[0].stages_d[2].tau_atk_inv_hz[1] += d,
        ),
        (
            "D2.tau_rel[1]",
            g.stages_d[2].tau_rel_inv_hz[1],
            eps_tau,
            |m, d| m.strips[0].stages_d[2].tau_rel_inv_hz[1] += d,
        ),
        ("S0.hyst_rho[0]", g.stages_s[0].hyst_rho[0], eps, |m, d| {
            m.strips[0].stages_s[0].hyst_rho[0] += d
        }),
        ("S0.hyst_eta[0]", g.stages_s[0].hyst_eta[0], eps, |m, d| {
            m.strips[0].stages_s[0].hyst_eta[0] += d
        }),
        ("S3.hyst_rho[2]", g.stages_s[3].hyst_rho[2], eps, |m, d| {
            m.strips[0].stages_s[3].hyst_rho[2] += d
        }),
        ("S3.hyst_eta[2]", g.stages_s[3].hyst_eta[2], eps, |m, d| {
            m.strips[0].stages_s[3].hyst_eta[2] += d
        }),
    ];
    for (name, ana, h, mutate) in probes {
        let (mut mp1, mut mm1, mut mp2, mut mm2) =
            (model.clone(), model.clone(), model.clone(), model.clone());
        mutate(&mut mp1, h);
        mutate(&mut mm1, -h);
        mutate(&mut mp2, 2.0 * h);
        mutate(&mut mm2, -2.0 * h);
        let fd = (8.0 * (eval_scalar(&mp1) - eval_scalar(&mm1))
            - (eval_scalar(&mp2) - eval_scalar(&mm2)))
            / (12.0 * h);
        let rel = (ana - fd).abs() / ana.abs().max(fd.abs()).max(1.0e-9);
        assert!(
            rel < 1.0e-6 && ana.abs() > 1.0e-7,
            "full-model central FD mismatch on {name}: ana={ana:.12e} fd={fd:.12e} rel={rel:.3e}"
        );
    }
}

#[test]
fn test_live_wgpu_cpu_parity_active_asym_play_and_262k_single_encoder_hier_scans() {
    let cpu = CpuRunner::detect();
    let Ok(gpu) = WgpuRunner::try_shared() else {
        return;
    };

    // 1. High-accuracy (< 1e-5) CPU <-> live Metal wgpu forward & 3-pass adjoint parity
    //    with active asymmetric ParaLRU (10 ms / 1.5 s) + Play-ADAA1 + Master 4x.
    let fs = 96_000.0_f64;
    let alpha_rel = (-1.0 / (fs * 1.5)).exp().min(f64::from(MAX_PARALRU_R_F32)) as f32;
    let alpha_atk = (-1.0 / (fs * 0.010)).exp() as f32;
    let delta_alpha = (alpha_rel - alpha_atk).max(0.0);
    let alpha_demag = (-1.0 / (fs * f64::from(SHAPE_S_DEMAG_TAU_SEC))).exp() as f32;

    let mut ds_p = [[0.0_f32; 4]; DS_PARAMS_VEC4_STRIDE];
    ds_p[ds_param_slots::ALPHA] = [alpha_rel, alpha_rel, 0.94, 0.92];
    ds_p[ds_param_slots::DELTA_ALPHA] = [delta_alpha, 0.5 * delta_alpha, 0.08, 0.0];
    ds_p[ds_param_slots::BETA_SIGNED] = [0.18, -0.14, 0.12, -0.09];
    ds_p[ds_param_slots::BETA_RECT] = [0.85, 0.78, 0.82, 0.70];
    ds_p[ds_param_slots::STEREO_LINK] = [0.45, 0.30, 0.60, 0.0];
    ds_p[ds_param_slots::VCA_THETA_LIN] = [0.04; 4];
    ds_p[ds_param_slots::VCA_C_KNEE] = [0.12; 4];
    ds_p[ds_param_slots::VCA_L_SCALE] = [-2.5; 4];
    ds_p[ds_param_slots::VCA_SLOPE] = [0.55, 0.40, -0.20, 0.65];
    ds_p[ds_param_slots::VCA_B_MAKEUP] = [0.12, -0.08, 0.16, 0.05];
    ds_p[ds_param_slots::B_DYN] = [0.09, -0.06, 0.07, -0.05];
    ds_p[ds_param_slots::S_DRIVE] = [2.0, 1.7, 2.3, 1.5];
    ds_p[ds_param_slots::S_G_EVEN] = [0.15, -0.12, 0.10, -0.08];
    ds_p[ds_param_slots::S_WF_MIX] = [0.20, 0.0, 0.25, 0.15];
    ds_p[ds_param_slots::S_LIN_MIX] = [0.18, 0.22, 0.15, 0.25];
    ds_p[ds_param_slots::S_HYST_RHO] = [0.22, 0.18, 0.28, 0.0];
    ds_p[ds_param_slots::S_HYST_ETA] = [0.45, 0.38, 0.52, 0.0];
    ds_p[ds_param_slots::S_ALPHA_DEMAG] = [alpha_demag; 4];

    let n_small = 768_usize; // 3 tiles -> exercises single-encoder hierarchical forward + 3-pass adjoint
    let x_small: Vec<[f32; 4]> = (0..n_small * 2)
        .map(|i| {
            let ph = (i as f32) * 0.057;
            let env = if (i / 2) % 300 < 120 {
                0.8_f32
            } else {
                0.1_f32
            };
            [
                env * ph.sin(),
                -env * (1.2 * ph).cos(),
                env * 0.85 * (0.75 * ph).sin(),
                -env * 0.9 * (1.35 * ph).cos(),
            ]
        })
        .collect();
    let up_small: Vec<[f32; 4]> = (0..2 * n_small * 2)
        .map(|i| {
            let ph = (i as f32) * 0.043;
            [0.25 * ph.cos(), -0.22 * ph.sin(), 0.18, -0.15]
        })
        .collect();

    let u_small = StripDsUniforms {
        num_frames: n_small as u32,
        num_tiles: 3,
        num_strips: 1,
        num_stems: 1,
        tile_start: 0,
        pass_mode: 0,
        mode_flags: STRIP_DS_FLAG_MASTER_4X,
        _pad0: 0,
    };
    let fc = cpu
        .strip_ds_fwd_256(&StripDsFwdInput {
            uniforms: u_small,
            inputs: &x_small,
            p_carrier: &[],
            cell_params: &ds_p,
            init_checkpoints: None,
        })
        .unwrap();
    let fg = gpu
        .strip_ds_fwd_256(&StripDsFwdInput {
            uniforms: u_small,
            inputs: &x_small,
            p_carrier: &[],
            cell_params: &ds_p,
            init_checkpoints: None,
        })
        .unwrap();
    let (ey, py) = max_vec4_err(&fc.y_s_outputs, &fg.y_s_outputs);
    let (ee, pe) = max_vec4_err(&fc.e_outputs, &fg.e_outputs);
    assert!(
        ey <= 1.0e-5 * py && ee <= 1.0e-5 * pe,
        "wgpu <-> CPU active asym/Play-ADAA1 fwd parity exceeded 1e-5: ys={ey}/{py} e={ee}/{pe}"
    );

    let ac = cpu
        .strip_ds_adj_256(&StripDsAdjInput {
            uniforms: u_small,
            inputs: &x_small,
            p_carrier: &[],
            cell_params: &ds_p,
            tile_checkpoints: &fc.tile_checkpoints,
            upstream_adjs: &up_small,
            exit_boundary_adjs: None,
        })
        .unwrap();
    let ag = gpu
        .strip_ds_adj_256(&StripDsAdjInput {
            uniforms: u_small,
            inputs: &x_small,
            p_carrier: &[],
            cell_params: &ds_p,
            tile_checkpoints: &fg.tile_checkpoints,
            upstream_adjs: &up_small,
            exit_boundary_adjs: None,
        })
        .unwrap();
    let (ed, pd) = max_vec4_err(&ac.downstream_adjs, &ag.downstream_adjs);
    let gc = reduce_tile_param_grads(&ac.param_grads, 1, 3, DS_PARAMS_VEC4_STRIDE);
    let gg = reduce_tile_param_grads(&ag.param_grads, 1, 3, DS_PARAMS_VEC4_STRIDE);
    let (eg, pg) = max_vec4_err(&gc, &gg);
    assert!(
        ed <= 1.0e-5 * pd && eg <= 1.0e-5 * pg,
        "wgpu <-> CPU active asym/Play-ADAA1 adj parity exceeded 1e-5: down={ed}/{pd} grad={eg}/{pg}"
    );
    assert!(
        gg[ds_param_slots::DELTA_ALPHA][0].abs() > 1.0e-3
            && gg[ds_param_slots::S_HYST_RHO][0].abs() > 1.0e-3
            && gg[ds_param_slots::S_HYST_ETA][0].abs() > 1.0e-3,
        "new DS gradient slots must be non-trivial: da={} rho={} eta={}",
        gg[ds_param_slots::DELTA_ALPHA][0],
        gg[ds_param_slots::S_HYST_RHO][0],
        gg[ds_param_slots::S_HYST_ETA][0]
    );

    // 2. Full 262,144-subsample (1,024-tile = MAX_HIER_FRAMES) single-encoder hierarchical
    //    strip_lm_fwd/adj AND strip_ds_fwd/adj live Metal wgpu <-> CPU parity!
    let n_262k = MAX_HIER_FRAMES;
    let t_262k = MAX_HIER_TILES;
    assert_eq!((n_262k, t_262k), (262_144, 1_024));

    let x_262k: Vec<[f32; 4]> = (0..n_262k * 2)
        .map(|i| {
            let f = i / 2;
            let env = if (f % 32_768) < 4_096 {
                0.8_f32
            } else {
                0.08_f32
            };
            let ph = (f as f32) * 0.049 + ((i & 1) as f32) * 0.7;
            [
                env * ph.sin(),
                -env * (1.15 * ph).cos(),
                env * 0.8 * (0.7 * ph).sin(),
                -env * 0.85 * (1.3 * ph).cos(),
            ]
        })
        .collect();
    let u_ds_262k = StripDsUniforms {
        num_frames: n_262k as u32,
        num_tiles: t_262k as u32,
        num_strips: 1,
        num_stems: 1,
        tile_start: 0,
        pass_mode: 0,
        mode_flags: 0,
        _pad0: 0,
    };
    let ds_fc = cpu
        .strip_ds_fwd_256(&StripDsFwdInput {
            uniforms: u_ds_262k,
            inputs: &x_262k,
            p_carrier: &[],
            cell_params: &ds_p,
            init_checkpoints: None,
        })
        .unwrap();
    let ds_fg = gpu
        .strip_ds_fwd_256(&StripDsFwdInput {
            uniforms: u_ds_262k,
            inputs: &x_262k,
            p_carrier: &[],
            cell_params: &ds_p,
            init_checkpoints: None,
        })
        .unwrap();
    let (ey262, py262) = max_vec4_err(&ds_fc.y_s_outputs, &ds_fg.y_s_outputs);
    let (ee262, pe262) = max_vec4_err(&ds_fc.e_outputs, &ds_fg.e_outputs);
    assert!(
        ey262 <= 1.0e-4 * py262 && ee262 <= 1.0e-4 * pe262,
        "262,144-frame single-encoder D+S fwd parity: ys={ey262}/{py262} e={ee262}/{pe262}"
    );

    // Verify 262,144-subsample single-encoder hierarchical strip_lm_fwd_256 + strip_lm_adj_256!
    let mut lm_p = [[0.0_f32; 4]; LM_PARAMS_VEC4_STRIDE];
    lm_p[lm_param_slots::G_BASE] = [0.15, 0.28, 0.45, 0.70];
    lm_p[lm_param_slots::K_BASE] = [0.90, 1.10, 0.80, 1.25];
    lm_p[lm_param_slots::W_G] = [0.20, -0.15, 0.25, -0.18];
    lm_p[lm_param_slots::W_K] = [0.25, 0.30, 0.20, 0.35];
    lm_p[lm_param_slots::C_LP] = [0.45, -0.25, 0.35, 0.30];
    lm_p[lm_param_slots::C_BP] = [0.25, 0.35, -0.20, 0.22];
    lm_p[lm_param_slots::C_U] = [0.30, 0.25, 0.35, 0.28];
    lm_p[lm_param_slots::M_COL0] = [0.92, 0.02, -0.01, 0.01];
    lm_p[lm_param_slots::M_COL1] = [-0.02, 0.91, 0.02, -0.01];
    lm_p[lm_param_slots::M_COL2] = [0.01, -0.02, 0.93, 0.01];
    lm_p[lm_param_slots::M_COL3] = [-0.01, 0.01, -0.02, 0.90];
    lm_p[lm_param_slots::MS_COUPLE] = [0.20, 0.0, 0.0, 0.0];

    let mod_262k: Vec<[f32; 4]> = (0..n_262k * 4)
        .map(|i| [0.15 + 0.08 * ((i as f32) * 0.01).sin(), 0.18, 0.12, 0.20])
        .collect();
    let u_lm_262k = StripLmUniforms {
        num_frames: n_262k as u32,
        num_tiles: t_262k as u32,
        num_strips: 1,
        num_stems: 1,
        tile_start: 0,
        pass_mode: 0,
        stage_mode: STRIP_LM_STAGE_CELL_LM,
        mode_flags: STRIP_LM_FLAG_HAS_MOD_INPUTS,
    };
    let lm_fc = cpu
        .strip_lm_fwd_256(&StripLmFwdInput {
            uniforms: u_lm_262k,
            inputs: &x_262k,
            mod_inputs: &mod_262k,
            stage_params: &lm_p,
            init_checkpoints: None,
        })
        .unwrap();
    let lm_fg = gpu
        .strip_lm_fwd_256(&StripLmFwdInput {
            uniforms: u_lm_262k,
            inputs: &x_262k,
            mod_inputs: &mod_262k,
            stage_params: &lm_p,
            init_checkpoints: None,
        })
        .unwrap();
    let (elm, plm) = max_vec4_err(&lm_fc.outputs, &lm_fg.outputs);
    assert!(
        elm <= 1.0e-4 * plm,
        "262,144-frame single-encoder L+M fwd parity: err={elm}/{plm}"
    );

    // 262,144-frame (1,024-tile) 3-pass adjoint on GPU vs CPU for BOTH strip_lm and strip_ds!
    let up_lm_262k: Vec<[f32; 4]> = (0..n_262k * 2)
        .map(|i| {
            let ph = (i as f32) * 0.031;
            [0.2 * ph.cos(), -0.18 * ph.sin(), 0.14, -0.12]
        })
        .collect();
    let lm_ac = cpu
        .strip_lm_adj_256(&StripLmAdjInput {
            uniforms: u_lm_262k,
            inputs: &x_262k,
            mod_inputs: &mod_262k,
            stage_params: &lm_p,
            tile_checkpoints: &lm_fg.tile_checkpoints,
            upstream_adjs: &up_lm_262k,
            exit_state_adjs: None,
        })
        .unwrap();
    let lm_ag = gpu
        .strip_lm_adj_256(&StripLmAdjInput {
            uniforms: u_lm_262k,
            inputs: &x_262k,
            mod_inputs: &mod_262k,
            stage_params: &lm_p,
            tile_checkpoints: &lm_fg.tile_checkpoints,
            upstream_adjs: &up_lm_262k,
            exit_state_adjs: None,
        })
        .unwrap();
    let (elmd, plmd) = max_vec4_err(&lm_ac.downstream_adjs, &lm_ag.downstream_adjs);
    assert!(
        elmd <= 2.0e-4 * plmd,
        "262,144-frame 1,024-tile L+M adj parity: err={elmd}/{plmd}"
    );

    let up_ds_262k = vec![[0.1_f32, -0.08, 0.07, -0.06]; 2 * n_262k * 2];
    let ds_ac = cpu
        .strip_ds_adj_256(&StripDsAdjInput {
            uniforms: u_ds_262k,
            inputs: &x_262k,
            p_carrier: &[],
            cell_params: &ds_p,
            tile_checkpoints: &ds_fg.tile_checkpoints,
            upstream_adjs: &up_ds_262k,
            exit_boundary_adjs: None,
        })
        .unwrap();
    let ds_ag = gpu
        .strip_ds_adj_256(&StripDsAdjInput {
            uniforms: u_ds_262k,
            inputs: &x_262k,
            p_carrier: &[],
            cell_params: &ds_p,
            tile_checkpoints: &ds_fg.tile_checkpoints,
            upstream_adjs: &up_ds_262k,
            exit_boundary_adjs: None,
        })
        .unwrap();
    let (edsd, pdsd) = max_vec4_err(&ds_ac.downstream_adjs, &ds_ag.downstream_adjs);
    assert!(
        edsd <= 2.5e-4 * pdsd,
        "262,144-frame 1,024-tile D+S adj parity: err={edsd}/{pdsd}"
    );
}

#[test]
fn test_mono4_carry_state_asymmetric_paralru_central_fd_under_1e6() {
    let sr = 48_000.0;
    let mut m = SonaV5ModelF64::new(sr);
    m.oversample_factor = 1;
    m.header_flags &= !DNBN_FLAG_STEREO_OUT;
    m.strips[0].w_in_mid = [0.9, 0.0, 0.0, 0.0];
    m.strips[0].w_ro_lr[0][16] = 0.9;
    m.strips[0].w_ro_lr[1][16] = 0.9;
    m.strips[0].stages_d[0].tau_atk_inv_hz = [100.0; 4];
    m.strips[0].stages_d[0].tau_rel_inv_hz = [16.0; 4];
    m.strips[0].stages_d[0].beta_rect = [2.0; 4];
    m.strips[0].stages_d[0].vca_theta_lin = [0.08; 4];
    m.strips[0].stages_d[0].vca_c_knee = [0.04; 4];
    m.strips[0].stages_d[0].vca_l_scale = [0.04_f64.log2(); 4];
    m.strips[0].stages_d[0].vca_slope = [0.45; 4];

    let cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        ..SonaV5EvalConfig::default()
    };
    let n_pre = 1_024_usize;
    let pre: Vec<f64> = (0..n_pre)
        .map(|i| 0.35 * ((i as f64) * 0.13).sin())
        .collect();
    let (_, carry) = eval_v5_model_forward_carrying_state(&m, &pre, &pre, &cfg, None).unwrap();

    let n = 1_024_usize;
    let x: Vec<f64> = (0..n)
        .map(|i| {
            let env = if i < 256 { 0.40 } else { 0.04 };
            env * ((i as f64) * 0.17).sin()
        })
        .collect();
    let adj_l: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.11).cos()).collect();
    let adj_r: Vec<f64> = (0..n).map(|i| -0.7 * ((i as f64) * 0.19).sin()).collect();

    let (bptt, _) =
        eval_v5_model_chunked_bptt_carrying_state(&m, &x, &x, &adj_l, &adj_r, &cfg, Some(&carry))
            .unwrap();
    assert!(bptt.used_mono_4lane);
    let g = &bptt.grads.strips[0].stages_d[0];

    let eval_s = |cand: &SonaV5ModelF64| -> f64 {
        let (f, _) =
            eval_v5_model_forward_carrying_state(cand, &x, &x, &cfg, Some(&carry)).unwrap();
        f.out_l
            .iter()
            .zip(&adj_l)
            .map(|(&y, &w)| y * w)
            .sum::<f64>()
            + f.out_r
                .iter()
                .zip(&adj_r)
                .map(|(&y, &w)| y * w)
                .sum::<f64>()
    };
    type MutFn = fn(&mut SonaV5ModelF64, f64);
    let probes: [(&str, f64, f64, MutFn); 3] = [
        ("D0.tau_atk[0]", g.tau_atk_inv_hz[0], 1.0e-2, |c, d| {
            c.strips[0].stages_d[0].tau_atk_inv_hz[0] += d
        }),
        ("D0.tau_rel[0]", g.tau_rel_inv_hz[0], 5.0e-3, |c, d| {
            c.strips[0].stages_d[0].tau_rel_inv_hz[0] += d
        }),
        ("D0.vca_slope[0]", g.vca_slope[0], 1.0e-5, |c, d| {
            c.strips[0].stages_d[0].vca_slope[0] += d
        }),
    ];
    for (name, ana, h, mutate) in probes {
        let (mut mp1, mut mm1, mut mp2, mut mm2) = (m.clone(), m.clone(), m.clone(), m.clone());
        mutate(&mut mp1, h);
        mutate(&mut mm1, -h);
        mutate(&mut mp2, 2.0 * h);
        mutate(&mut mm2, -2.0 * h);
        let fd = (8.0 * (eval_s(&mp1) - eval_s(&mm1)) - (eval_s(&mp2) - eval_s(&mm2))) / (12.0 * h);
        let rel = (ana - fd).abs() / ana.abs().max(fd.abs()).max(1.0e-9);
        assert!(
            rel < 1.0e-6 && ana.abs() > 1.0e-6,
            "mono4 carry-state FD mismatch on {name}: ana={ana:.12e} fd={fd:.12e} rel={rel:.3e}"
        );
    }
}
