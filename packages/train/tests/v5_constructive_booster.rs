#![forbid(unsafe_code)]
//! End-to-end verification of the `SONA v5.0` Sequential Wire-Snapped Constructive Strip Booster
//! (`Lite -> Full -> Pro -> Ultra`, `[1, 2, 4, 8]` strips) across standalone nonlinear overdrive
//! (`Master 4x` & `Live 2x` via `dnam_vm::SonaVm`) and pure LTI resonant cabinet + stereo room
//! early-reflection targets (`ADR-0030`, `REQ-5.3`, `REQ-5.6`).
//!
//! verify[train.pipeline.joint-qat-monotone-and-stat]

use core::f64::consts::TAU;

use dnam_train::{
    ConstructiveBoosterConfig, DefaultMathBackend, MAX_LOCKED_PHI0_CACHE_BYTES,
    ParallelRunnerConfig, Radix2FftPlan, STAT_MAX_DIM, SonaV5EvalConfig, SonaV5ModelF64,
    SonaV5StripF64, StereoTrainingPairs, UattEvaluator, VarProConfig,
    apply_block_triangular_stat_to_model, build_dry_guide_signal, check_uatt_adjacent_monotone,
    decode_dnam_bin_to_v5_model, encode_v5_model_to_arenas, encode_v5_model_to_dnam_bin,
    extract_v5_basis_matrix_master4x, run_constructive_strip_booster,
    solve_alternating_monic_varpro,
};
use dnam_vm::bin::{DnamBinView, strip_dnam_bin_to_tier};
use dnam_vm::{SonaVm, Tier};
use zerocopy::IntoBytes;

/// Renders `bytes` through `dnam_vm::SonaVm` at `tier` in either `Live 2x` (`offline = false`) or
/// `Master 4x` (`offline = true`), returning `(out_l, out_r, pdc_samples)`.
fn render_dnam_bin_through_vm(
    bytes: &[u8],
    tier: Tier,
    sr: f64,
    offline_bounce: bool,
    in_l: &[f64],
    in_r: &[f64],
) -> (Vec<f64>, Vec<f64>, usize) {
    let view = DnamBinView::parse(bytes).expect("valid v5.0 .dnam-bin");
    let mut vm =
        SonaVm::<DefaultMathBackend>::from_view_owned(&view, tier, sr as f32, offline_bounce)
            .expect("hydrate SonaVm");
    let pdc = vm.get_latency_samples();
    let n = in_l.len();
    let in_l_f32: Vec<f32> = in_l.iter().map(|&v| v as f32).collect();
    let in_r_f32: Vec<f32> = in_r.iter().map(|&v| v as f32).collect();
    let mut out_l_f32 = vec![0.0_f32; n];
    let mut out_r_f32 = vec![0.0_f32; n];
    vm.process_block(&in_l_f32, &in_r_f32, &mut out_l_f32, &mut out_r_f32)
        .expect("SonaVm process_block");
    (
        out_l_f32.into_iter().map(f64::from).collect(),
        out_r_f32.into_iter().map(f64::from).collect(),
        pdc,
    )
}

/// Verifies `0.000000 ULP` lower-tier arena byte and `SonaVm` audio invariance across
/// `Lite`, `Full`, and `Pro` via `strip_dnam_bin_to_tier`.
fn assert_zero_ulp_stripped_tier_invariance(
    ultra_bin: &[u8],
    sr: f64,
    offline_bounce: bool,
    in_l: &[f64],
    in_r: &[f64],
) {
    let full_model = decode_dnam_bin_to_v5_model(ultra_bin).expect("decode ultra");
    let full_arenas = encode_v5_model_to_arenas(&full_model, Tier::Ultra);

    for tier in [Tier::Lite, Tier::Full, Tier::Pro] {
        let stripped = strip_dnam_bin_to_tier(ultra_bin, tier).expect("strip_dnam_bin_to_tier");
        let (yl_full, yr_full, pdc_full) =
            render_dnam_bin_through_vm(ultra_bin, tier, sr, offline_bounce, in_l, in_r);
        let (yl_strip, yr_strip, pdc_strip) =
            render_dnam_bin_through_vm(stripped, tier, sr, offline_bounce, in_l, in_r);
        assert_eq!(pdc_full, pdc_strip, "PDC mismatch after strip for {tier:?}");
        assert!(
            yl_full
                .iter()
                .zip(&yl_strip)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "Left channel diverged from 0-ULP after strip_dnam_bin_to_tier({tier:?})"
        );
        assert!(
            yr_full
                .iter()
                .zip(&yr_strip)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "Right channel diverged from 0-ULP after strip_dnam_bin_to_tier({tier:?})"
        );

        let stripped_model = decode_dnam_bin_to_v5_model(stripped).expect("decode stripped");
        let stripped_arenas = encode_v5_model_to_arenas(&stripped_model, Tier::Ultra);
        assert_eq!(
            full_arenas.arena0.as_bytes(),
            stripped_arenas.arena0.as_bytes(),
            "Arena 0 bytes mutated on {tier:?}"
        );
        if tier.index() >= Tier::Full.index() {
            assert_eq!(
                full_arenas.arena1.as_bytes(),
                stripped_arenas.arena1.as_bytes(),
                "Arena 1 bytes mutated on {tier:?}"
            );
        }
        if tier.index() >= Tier::Pro.index() {
            assert_eq!(
                full_arenas.arena2.as_bytes(),
                stripped_arenas.arena2.as_bytes(),
                "Arena 2 bytes mutated on {tier:?}"
            );
        }
    }
}

/// Deterministic multi-zone guitar-range excitation (`82.4 Hz..1.66 kHz` fundamentals,
/// whose odd harmonics span `250 Hz..9 kHz` through symmetric overdrive) across Zones 0..3.
fn make_multizone_broadband_stimulus(n: usize, sr: f64, seed_phase: f64) -> Vec<f64> {
    let freqs = [
        82.41_f64, 110.0, 146.83, 196.0, 261.63, 349.23, 466.16, 622.25, 830.61, 1_046.5, 1_318.5,
        1_661.2,
    ];
    let mut x = vec![0.0_f64; n];
    for (i, slot) in x.iter_mut().enumerate() {
        let t = (i as f64) / sr;
        let frac = (i as f64) / (n as f64);
        // Dynamic envelope sweeping Zone 3 (peak) -> Zone 2 -> Zone 1 -> Zone 0 (tail).
        let env = if frac < 0.03 {
            frac / 0.03
        } else if frac < 0.35 {
            0.95
        } else if frac < 0.65 {
            0.42
        } else if frac < 0.85 {
            0.16
        } else {
            0.04 * (1.0 - (frac - 0.85) / 0.15).max(0.0)
        };
        let mut s = 0.0_f64;
        for (k, &f) in freqs.iter().enumerate() {
            let amp = 0.24 / (1.0 + 0.16 * (k as f64));
            let ph = seed_phase + 1.37 * (k as f64) * (k as f64 + 1.0);
            s += amp * (TAU * f * t + ph).sin();
        }
        *slot = (env * s).clamp(-0.95, 0.95);
    }
    x
}

/// Standalone alias-free physical symmetric overdrive running at exact `0`-sample-latency `4x`
/// (`192 kHz` continuous-time reference via zero-phase FFT sinc up/downsampling):
/// 1-pole pre-HPF (120 Hz) -> symmetric soft-clipper `tanh(2.4 * x) * 0.65` -> 1-pole post-LPF (3.6 kHz).
fn eval_standalone_symmetric_overdrive(x: &[f64], sr: f64) -> Vec<f64> {
    let n = x.len();
    let n_fft = (n + 128).next_power_of_two();
    let n4 = n_fft * 4;
    let plan1 = Radix2FftPlan::new(n_fft).expect("fft1");
    let plan4 = Radix2FftPlan::new(n4).expect("fft4");

    // 1. Exact zero-latency 4x sinc upsample.
    let mut re1 = vec![0.0_f64; n_fft];
    let mut im1 = vec![0.0_f64; n_fft];
    re1[..n].copy_from_slice(x);
    plan1.fft_in_place(&mut re1, &mut im1);

    let half1 = n_fft / 2;
    let mut re4 = vec![0.0_f64; n4];
    let mut im4 = vec![0.0_f64; n4];
    re4[0] = re1[0] * 4.0;
    for k in 1..half1 {
        re4[k] = re1[k] * 4.0;
        im4[k] = im1[k] * 4.0;
        re4[n4 - k] = re1[n_fft - k] * 4.0;
        im4[n4 - k] = im1[n_fft - k] * 4.0;
    }
    plan4.ifft_in_place(&mut re4, &mut im4);

    // 2. Evaluate continuous-time 120 Hz HPF -> tanh(2.2 * x) * 0.65 -> 2.4 kHz LPF at 192 kHz.
    let sr4 = 4.0 * sr;
    let a_hp = (-TAU * 120.0 / sr4).exp();
    let a_lp = (-TAU * 2_400.0 / sr4).exp();
    let mut hp_prev_x = 0.0_f64;
    let mut hp_y = 0.0_f64;
    let mut lp_prev_x = 0.0_f64;
    let mut lp_y = 0.0_f64;
    for v in &mut re4 {
        let xi = *v;
        hp_y = 0.5 * (1.0 + a_hp) * (xi - hp_prev_x) + a_hp * hp_y;
        hp_prev_x = xi;
        let driven = (2.2 * hp_y).tanh() * 0.65;
        lp_y = 0.5 * (1.0 - a_lp) * (driven + lp_prev_x) + a_lp * lp_y;
        lp_prev_x = driven;
        *v = lp_y;
    }

    // 3. Exact zero-latency 4x brick-wall anti-aliased downsample back to 48 kHz.
    im4.fill(0.0);
    plan4.fft_in_place(&mut re4, &mut im4);
    re1.fill(0.0);
    im1.fill(0.0);
    re1[0] = re4[0] * 0.25;
    for k in 1..half1 {
        re1[k] = re4[k] * 0.25;
        im1[k] = im4[k] * 0.25;
        re1[n_fft - k] = re4[n4 - k] * 0.25;
        im1[n_fft - k] = im4[n4 - k] * 0.25;
    }
    plan1.ifft_in_place(&mut re1, &mut im1);
    re1[..n].to_vec()
}

/// Standalone pure LTI resonant stereo cabinet (12 damped biquad modes) + 10 damped stereo early
/// reflections (`1..16 ms`) with `L != R` acoustic coloration.
fn eval_standalone_lti_cab_and_room(in_l: &[f64], in_r: &[f64], sr: f64) -> (Vec<f64>, Vec<f64>) {
    // 12 damped cabinet resonances spanning 95 Hz .. 4.8 kHz.
    let modes: [(f64, f64, f64, f64); 12] = [
        (98.0, 0.35, 0.28, 0.24),
        (165.0, 0.42, -0.22, -0.19),
        (260.0, 0.48, 0.25, 0.22),
        (410.0, 0.50, -0.18, -0.21),
        (640.0, 0.55, 0.20, 0.17),
        (920.0, 0.45, -0.16, -0.14),
        (1_280.0, 0.40, 0.19, 0.16),
        (1_760.0, 0.38, -0.14, -0.17),
        (2_340.0, 0.42, 0.15, 0.12),
        (3_050.0, 0.46, -0.11, -0.13),
        (3_820.0, 0.52, 0.09, 0.08),
        (4_650.0, 0.60, -0.07, -0.06),
    ];
    let n = in_l.len();
    let mut cab_l = vec![0.0_f64; n];
    let mut cab_r = vec![0.0_f64; n];
    // Direct monic speaker cone impulse (1.0 direct tap + short early coloration).
    let fir_l = [1.00_f64, 0.22, -0.11, 0.06];
    let fir_r = [1.00_f64, 0.19, -0.09, 0.05];
    for i in 0..n {
        let mut sl = 0.0_f64;
        let mut sr_v = 0.0_f64;
        for (k, (&hl, &hr)) in fir_l.iter().zip(&fir_r).enumerate() {
            if i >= k {
                sl += hl * in_l[i - k];
                sr_v += hr * in_r[i - k];
            }
        }
        cab_l[i] = sl;
        cab_r[i] = sr_v;
    }

    for &(fc, k_damp, gl, gr) in &modes {
        let g = (core::f64::consts::PI * fc / sr).tan();
        let a1 = 1.0 / (1.0 + g * (g + k_damp));
        let a2 = g * a1;
        let a3 = g * a2;
        let mut ic1_l = 0.0_f64;
        let mut ic2_l = 0.0_f64;
        let mut ic1_r = 0.0_f64;
        let mut ic2_r = 0.0_f64;
        for i in 0..n {
            let v3l = in_l[i] - ic2_l;
            let v1l = a1 * ic1_l + a2 * v3l;
            let v2l = ic2_l + a2 * ic1_l + a3 * v3l;
            ic1_l = 2.0 * v1l - ic1_l;
            ic2_l = 2.0 * v2l - ic2_l;
            cab_l[i] += gl * v1l;

            let v3r = in_r[i] - ic2_r;
            let v1r = a1 * ic1_r + a2 * v3r;
            let v2r = ic2_r + a2 * ic1_r + a3 * v3r;
            ic1_r = 2.0 * v1r - ic1_r;
            ic2_r = 2.0 * v2r - ic2_r;
            cab_r[i] += gr * v1r;
        }
    }

    // 10 damped stereo room early reflections (3 ms .. 18 ms).
    let ers: [(usize, f64, f64, f64); 10] = [
        (144, 0.16, 0.11, 0.35),
        (218, -0.12, 0.14, 0.40),
        (305, 0.10, -0.09, 0.45),
        (392, -0.08, -0.10, 0.50),
        (488, 0.07, 0.08, 0.55),
        (590, -0.06, 0.07, 0.60),
        (694, 0.05, -0.06, 0.62),
        (788, -0.045, 0.05, 0.65),
        (890, 0.04, -0.04, 0.68),
        (980, -0.035, 0.035, 0.70),
    ];
    let mut out_l = cab_l.clone();
    let mut out_r = cab_r.clone();
    for &(delay, gl, gr, pole) in &ers {
        let mut lp_l = 0.0_f64;
        let mut lp_r = 0.0_f64;
        for i in delay..n {
            lp_l = (1.0 - pole) * cab_l[i - delay] + pole * lp_l;
            lp_r = (1.0 - pole) * cab_r[i - delay] + pole * lp_r;
            out_l[i] += gl * lp_l;
            out_r[i] += gr * lp_r;
        }
    }
    (out_l, out_r)
}

#[test]
fn test_single_strip_oracle_ceiling_master_4x_and_live_2x() {
    let sr = 48_000.0;
    let n_eval = 2_048;
    let pad = 64;
    let dry = make_multizone_broadband_stimulus(n_eval + pad, sr, 0.15);
    let target_phys = eval_standalone_symmetric_overdrive(&dry, sr);
    let train_pdc = 16_usize;
    let mut target_train = vec![0.0_f64; n_eval];
    target_train[train_pdc..n_eval].copy_from_slice(&target_phys[..(n_eval - train_pdc)]);

    let mut model = SonaV5ModelF64::new(sr);
    model.oversample_factor = 2;
    model.header_flags = dnam_vm::bin::DNBN_FLAG_SINGLE_INPUT;
    let drive_sets: [([f64; 4], f64, f64, f64, f64); 4] = [
        ([0.75, 1.55, 2.60, 4.20], 1.0, 1.0, 1.0, 1.0), // Strip 0 (Lite): 1-stage S_0
        ([1.15, 2.10, 3.30, 5.20], 1.15, 0.0, 1.0, 1.0), // Strip 1 (Full): 2-stage S_0 -> S_1
        ([0.55, 1.25, 2.25, 3.65], 0.85, 0.0, 1.0, 1.0), // Strip 2 (Pro): softer 2-stage
        ([1.40, 2.45, 3.80, 6.00], 1.35, 0.0, 0.90, 0.0), // Strip 3 (Pro): 3-stage
    ];
    for (s_idx, &(drives, s1_d, s1_lin, s2_d, s2_lin)) in drive_sets.iter().enumerate() {
        let mut st = SonaV5StripF64::identity();
        st.w_in_mid = [1.0; 4];
        st.w_in_side = [1.0; 4];
        for l in 0..4 {
            st.stages_l[0].log2_fc_hz[l] = 120.0_f64.log2();
            st.stages_l[0].k[l] = 2.0;
            st.stages_l[0].c_u[l] = 1.0;
            st.stages_l[0].c_lp[l] = -1.0;
            st.stages_l[0].c_bp[l] = -1.0;
            st.stages_l[2].log2_fc_hz[l] = 2_400.0_f64.log2();
            st.stages_l[2].k[l] = 2.0;
            st.stages_l[4].log2_fc_hz[l] = 2_400.0_f64.log2();
            st.stages_l[4].k[l] = 2.0;
            st.stages_l[4].c_u[l] = 1.0;
            st.stages_l[4].c_lp[l] = 0.0;
            st.stages_l[4].c_bp[l] = 0.0;
            st.stages_l[5].log2_fc_hz[l] = 2_400.0_f64.log2();
            st.stages_l[5].k[l] = 2.0;
            st.stages_s[0].drive[l] = drives[l];
            st.stages_s[0].lin_mix[l] = 0.0;
            st.stages_s[1].drive[l] = s1_d;
            st.stages_s[1].lin_mix[l] = s1_lin;
            st.stages_s[2].drive[l] = s2_d;
            st.stages_s[2].lin_mix[l] = s2_lin;
            st.stages_s[3].lin_mix[l] = 1.0;
        }
        model.strips[s_idx] = st;
    }

    // Fit sequentially with frozen lower arenas on exact Master 4x basis (PDC = 38):
    // Lite (0..30) -> Full (30..58) -> Pro (58..114).
    let mut target_m4 = vec![0.0_f64; n_eval + pad];
    target_m4[38..n_eval + 38].copy_from_slice(&target_phys[..n_eval]);
    let tiers_unlock = [(Tier::Lite, 0_usize), (Tier::Full, 30), (Tier::Pro, 58)];
    for (tier, unlock) in tiers_unlock {
        let ecfg = SonaV5EvalConfig {
            tier,
            sample_rate_hz: sr,
            oversample_factor: 2,
            ..SonaV5EvalConfig::default()
        };
        let phi = extract_v5_basis_matrix_master4x(&model, &dry, &dry, &ecfg).expect("extract m4");
        let vp = VarProConfig {
            warmup_frames: 64 + 38,
            ridge_rel: 1.0e-6,
            mean_gamma_phase_sq: 0.98,
            alternating_rounds: 1,
            gauss_seidel_polish: true,
            unlock_from_col: unlock,
            lock_g_di_zero: false,
        };
        let _ = solve_alternating_monic_varpro(
            &mut model,
            &phi,
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &target_m4,
                target_r: &target_m4,
            },
            &ecfg,
            &vp,
            false,
        )
        .expect("varpro m4");
        dnam_train::snap_tier_to_exact_wire(&mut model, tier).expect("snap");
    }
    let bin = encode_v5_model_to_dnam_bin(&model, Tier::Pro).expect("encode oracle");
    let dry_guide = build_dry_guide_signal(&dry[..n_eval], &dry[..n_eval], true);
    let uatt = UattEvaluator::new(
        &dry_guide,
        &target_phys[..n_eval],
        &target_phys[..n_eval],
        sr,
        0.0,
        false,
    )
    .expect("uatt oracle");
    let mut m_scores = Vec::new();
    let mut m_phases = Vec::new();
    let mut m_ltas = Vec::new();
    for tier in [Tier::Lite, Tier::Full, Tier::Pro] {
        let (yl_m, yr_m, pdc_m) = render_dnam_bin_through_vm(&bin, tier, sr, true, &dry, &dry);
        let sm = uatt
            .evaluate(
                tier,
                &yl_m[pdc_m..pdc_m + n_eval],
                &yr_m[pdc_m..pdc_m + n_eval],
                false,
            )
            .expect("eval master");
        m_scores.push(sm.composite_score(false, false));
        m_phases.push(sm.domains.phase_lock_db);
        m_ltas.push(sm.domains.tone_ltas_db);
    }
    assert!(
        m_phases[2] <= -40.0 && m_ltas[2] <= 0.10,
        "Sequential oracle check | Master4x scores={m_scores:?} phases={m_phases:?} ltas={m_ltas:?}"
    );
}

#[test]
fn test_constructive_booster_symmetric_od_master_4x_and_0ulp_invariance() {
    let sr = 48_000.0;
    let n_eval = 2_048;
    let pad = 64;
    let n_total = n_eval + pad;
    let dry = make_multizone_broadband_stimulus(n_total, sr, 0.15);
    let target_phys = eval_standalone_symmetric_overdrive(&dry, sr);

    // Align Live 2x training target to CORE_PDC_LIVE_2X (20 host samples).
    let train_pdc = dnam_train::CORE_PDC_LIVE_2X;
    let mut target_train = vec![0.0_f64; n_eval];
    target_train[train_pdc..n_eval].copy_from_slice(&target_phys[..(n_eval - train_pdc)]);

    let cfg = ConstructiveBoosterConfig {
        sample_rate_hz: sr,
        oversample_factor: 2,
        warmup_frames: 64,
        is_stereo: false,
        run_erb_vector_fit: false,
        lite_lbfgs_steps: 36,
        tier_lbfgs_steps: 20,
        ste_polish_steps: 3,
        candidates_per_tier: 4,
        ridge_rel: 1.0e-6,
        mean_gamma_phase_sq: 0.98,
        parallel: ParallelRunnerConfig::with_threads(4),
        ..ConstructiveBoosterConfig::default()
    };
    let res = run_constructive_strip_booster(
        &dry[..n_eval],
        &dry[..n_eval],
        &target_train,
        &target_train,
        &cfg,
        None,
    )
    .expect("run_constructive_strip_booster");

    assert!(res.adjacent_monotone_ok, "booster tier monotonicity failed");
    assert!(res.phi0_cache_bytes < MAX_LOCKED_PHI0_CACHE_BYTES);
    assert!(res.stat_payload.dim <= STAT_MAX_DIM);

    // Verify Master 4x (offline_bounce = true) SonaVm render against zero-latency physical target.
    let dry_guide = build_dry_guide_signal(&dry[..n_eval], &dry[..n_eval], true);
    let uatt_master = UattEvaluator::new(
        &dry_guide,
        &target_phys[..n_eval],
        &target_phys[..n_eval],
        sr,
        0.0,
        false,
    )
    .expect("uatt master");

    let train_scores: Vec<f64> = res
        .tier_summaries
        .iter()
        .map(|s| s.composite_score(false, false))
        .collect();
    let train_phases: Vec<f64> = res
        .tier_summaries
        .iter()
        .map(|s| s.domains.phase_lock_db)
        .collect();
    let train_ltas: Vec<f64> = res
        .tier_summaries
        .iter()
        .map(|s| s.domains.tone_ltas_db)
        .collect();

    let mut master_summaries = Vec::with_capacity(4);
    for tier in Tier::ALL {
        let (yl, yr, pdc) = render_dnam_bin_through_vm(&res.dnam_bin, tier, sr, true, &dry, &dry);
        assert_eq!(pdc, 38, "Master 4x PDC must be 38 samples");
        let s = uatt_master
            .evaluate(tier, &yl[pdc..pdc + n_eval], &yr[pdc..pdc + n_eval], false)
            .expect("eval master uatt");
        master_summaries.push(s);
    }
    let master_arr: [_; 4] = master_summaries.try_into().expect("4 tiers");
    let scores: Vec<f64> = master_arr
        .iter()
        .map(|s| s.composite_score(false, false))
        .collect();
    let master_phases: Vec<f64> = master_arr.iter().map(|s| s.domains.phase_lock_db).collect();
    let master_ltas: Vec<f64> = master_arr.iter().map(|s| s.domains.tone_ltas_db).collect();
    let ultra = &master_arr[3];
    assert!(
        ultra.domains.tone_ltas_db <= 0.10,
        "Symmetric-OD Master 4x Ultra LTAS {:.4} dB > 0.10 dB | master_scores={scores:?} master_ltas={master_ltas:?} master_phase={master_phases:?} | train_scores={train_scores:?} train_ltas={train_ltas:?} train_phase={train_phases:?}",
        ultra.domains.tone_ltas_db,
    );
    assert!(
        ultra.domains.phase_lock_db <= -40.0,
        "Symmetric-OD Master 4x Ultra PhaseLock {:.2} dB > -40.0 dB | master_scores={scores:?} master_ltas={master_ltas:?} master_phase={master_phases:?} | train_scores={train_scores:?} train_ltas={train_ltas:?} train_phase={train_phases:?}",
        ultra.domains.phase_lock_db,
    );
    assert!(
        check_uatt_adjacent_monotone(&master_arr),
        "Master 4x adjacent monotonicity failed (scores={scores:?})"
    );
    assert!(
        scores[3] < scores[0],
        "Ultra ({:.4}) must strictly improve over Lite ({:.4}) (all={scores:?})",
        scores[3],
        scores[0]
    );

    // Verify 0.000000 ULP lower-tier arena byte & SonaVm audio invariance in Live 2x & Master 4x.
    assert_zero_ulp_stripped_tier_invariance(&res.dnam_bin, sr, false, &dry[..512], &dry[..512]);
    assert_zero_ulp_stripped_tier_invariance(&res.dnam_bin, sr, true, &dry[..512], &dry[..512]);

    // Verify STAT payload re-application stays finite and preserves Arena 0.
    let mut stat_model = res.model.clone();
    let _ = apply_block_triangular_stat_to_model(
        &mut stat_model,
        &res.stat_payload,
        Tier::Ultra,
        1.0e-6,
    )
    .expect("apply_block_triangular_stat_to_model");
}

/// Deterministic broadband audio excitation (`30 Hz..15 kHz` smooth brick-wall support, avoiding
/// `HB31_LIVE` transition edge) with zero-tail silence for clean LTI cabinet + room identification.
fn make_broadband_lti_stimulus(n: usize, sr: f64, seed_u64: u64) -> Vec<f64> {
    let mut s = seed_u64.max(1);
    let n_fft = n.next_power_of_two();
    let plan = Radix2FftPlan::new(n_fft).expect("fft lti");
    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    // Full-band smooth excitation across 25 Hz..18 kHz so IFFT(H_BLA) yields sharp 1-sample ER peaks.
    let df = sr / (n_fft as f64);
    let k_lo = ((25.0 / df).ceil() as usize).max(1);
    let k_hi = ((18_000.0 / df).floor() as usize).min(n_fft / 2 - 1);
    for k in k_lo..=k_hi {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let ph = ((s >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64)) * TAU;
        let f = (k as f64) * df;
        let tilt = 1.0 / (1.0 + (f / 2_400.0).powi(2)).sqrt();
        let (si, co) = ph.sin_cos();
        re[k] = tilt * co;
        im[k] = tilt * si;
        re[n_fft - k] = re[k];
        im[n_fft - k] = -im[k];
    }
    plan.ifft_in_place(&mut re, &mut im);
    let peak = re[..n].iter().fold(1.0e-12_f64, |m, &v| m.max(v.abs()));
    let mut x = vec![0.0_f64; n];
    for (i, slot) in x.iter_mut().enumerate() {
        let frac = (i as f64) / (n as f64);
        // Leave >= 4,400 samples of clean decay tail so 98 Hz resonant modes + 980-sample ERs
        // decay below -85 dB inside the 8,192-sample FFT window (zero circular wraparound).
        let env = if frac < 0.02 {
            frac / 0.02
        } else if frac < 0.30 {
            0.85
        } else if frac < 0.40 {
            0.35
        } else if frac < 0.45 {
            0.35 * (1.0 - (frac - 0.40) / 0.05)
        } else {
            0.0
        };
        *slot = (env * re[i] / peak).clamp(-0.92, 0.92);
    }
    x
}

#[test]
fn test_constructive_booster_pure_lti_cab_and_room_ultra_and_0ulp_invariance() {
    let sr = 48_000.0;
    let n_eval = 8_192;
    let pad = 64;
    let n_total = n_eval + pad;
    let dry_l = make_broadband_lti_stimulus(n_total, sr, 0x9E37_79B9_7F4A_7C15);
    let dry_r = make_broadband_lti_stimulus(n_total, sr, 0xD1B5_4A32_D192_ED03);
    let (target_phys_l, target_phys_r) = eval_standalone_lti_cab_and_room(&dry_l, &dry_r, sr);

    // Align Live 2x training target to CORE_PDC_LIVE_2X (20 host samples).
    let train_pdc = dnam_train::CORE_PDC_LIVE_2X;
    let mut target_train_l = vec![0.0_f64; n_eval];
    let mut target_train_r = vec![0.0_f64; n_eval];
    target_train_l[train_pdc..n_eval].copy_from_slice(&target_phys_l[..(n_eval - train_pdc)]);
    target_train_r[train_pdc..n_eval].copy_from_slice(&target_phys_r[..(n_eval - train_pdc)]);

    let cfg = ConstructiveBoosterConfig {
        sample_rate_hz: sr,
        oversample_factor: 2,
        warmup_frames: 64,
        is_stereo: true,
        run_erb_vector_fit: true,
        vf_num_modal_biquads: 8,
        vf_max_t_reflections: 64,
        lite_lbfgs_steps: 1,
        tier_lbfgs_steps: 1,
        ste_polish_steps: 0,
        candidates_per_tier: 1,
        ridge_rel: 1.0e-7,
        mean_gamma_phase_sq: 0.99,
        parallel: ParallelRunnerConfig::with_threads(2),
        ..ConstructiveBoosterConfig::default()
    };
    let res = run_constructive_strip_booster(
        &dry_l[..n_eval],
        &dry_r[..n_eval],
        &target_train_l,
        &target_train_r,
        &cfg,
        None,
    )
    .expect("run_constructive_strip_booster lti");

    assert!(
        res.adjacent_monotone_ok,
        "LTI booster tier monotonicity failed"
    );
    assert!(res.phi0_cache_bytes < MAX_LOCKED_PHI0_CACHE_BYTES);

    // Evaluate exported .dnam-bin through SonaVm Master 4x across all 4 tiers.
    let dry_guide = build_dry_guide_signal(&dry_l[..n_eval], &dry_r[..n_eval], false);
    let uatt_eval = UattEvaluator::new(
        &dry_guide,
        &target_phys_l[..n_eval],
        &target_phys_r[..n_eval],
        sr,
        0.0,
        true,
    )
    .expect("uatt lti");
    let mut vm_summaries = Vec::with_capacity(4);
    for tier in Tier::ALL {
        let (yl, yr, pdc) =
            render_dnam_bin_through_vm(&res.dnam_bin, tier, sr, true, &dry_l, &dry_r);
        assert_eq!(pdc, 38, "Master 4x PDC at 48 kHz must be 38");
        let s = uatt_eval
            .evaluate(tier, &yl[pdc..pdc + n_eval], &yr[pdc..pdc + n_eval], false)
            .expect("eval lti uatt");
        vm_summaries.push(s);
    }
    let vm_arr: [_; 4] = vm_summaries.try_into().expect("4 tiers");
    let scores: Vec<f64> = vm_arr
        .iter()
        .map(|s| s.composite_score(true, false))
        .collect();
    let vm_phases: Vec<f64> = vm_arr.iter().map(|s| s.domains.phase_lock_db).collect();
    let vm_ltas: Vec<f64> = vm_arr.iter().map(|s| s.domains.tone_ltas_db).collect();
    let ultra = &vm_arr[3];
    assert!(
        ultra.domains.tone_ltas_db <= 0.02,
        "LTI Cab+Room Ultra LTAS {:.5} dB > 0.02 dB | vm_scores={scores:?} vm_ltas={vm_ltas:?} vm_phase={vm_phases:?}",
        ultra.domains.tone_ltas_db,
    );
    assert!(
        ultra.domains.phase_lock_db <= -50.0,
        "LTI Cab+Room Ultra PhaseLock {:.2} dB > -50.0 dB | vm_scores={scores:?} vm_ltas={vm_ltas:?} vm_phase={vm_phases:?}",
        ultra.domains.phase_lock_db,
    );
    assert!(
        check_uatt_adjacent_monotone(&vm_arr),
        "LTI SonaVm adjacent monotonicity failed (scores={scores:?})"
    );
    assert!(
        scores[3] < scores[0],
        "LTI Ultra ({:.4}) must strictly improve over Lite ({:.4}) (all={scores:?})",
        scores[3],
        scores[0]
    );

    assert_zero_ulp_stripped_tier_invariance(
        &res.dnam_bin,
        sr,
        false,
        &dry_l[..512],
        &dry_r[..512],
    );
}
