#![forbid(unsafe_code)]
//! Adversarial integration suite for offline cross-stem attention, `G_0`-whitened `PiSSA-DoRA`
//! readouts, Envelope-Theorem `L-BFGS` curvature persistence, rational envelope-flux weights, and
//! anisotropic `1.5-Entmax` homotopy warm-starts (`ADR-0030`, `REQ-1.6`, `REQ-4.3`, `REQ-5.3`,
//! `REQ-5.5`, `REQ-5.6`).

use core::f64::consts::TAU;

use dnam_kernels::{SONA_V5_FEATURES_PER_STRIP, SONA_V5_MAX_STRIPS};
use dnam_vm::Tier;
use dnam_vm::bin::{
    AFARS_FLAG_ACTIVE, AFARS_Z_HEAD_DIM, CONTROL_BUS_AFARS_MAGIC, ControlBusAfarsV5Wire,
    ControlClampDescriptorWire, DNBN_FLAG_SINGLE_INPUT,
};
use dnam_vm::math::f32_to_fp16;
use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::U16;

use dnam_train::solver::afars::attention::symmetric_jacobi_eigen_sorted;
use dnam_train::{
    AfarsControlMeta, AfarsControlStem, AfarsRoutingPlan, AfarsTierBoostConfig, BlaStemInput,
    DryGuideZoneWeights, ErbSpectrum2048, LEVERAGE_ATTENTION_MAX_DIM, LeverageAttentionCandidate,
    MAX_MODULATED_OBSERVATIONS, NUM_ERB_VF_BINS, PerSettingSolveResult, SonaV5EvalConfig,
    SonaV5ModelF64, StereoTrainingPairs, SubspaceNoveltyCandidate, SweepWindowSlice, TierParamMask,
    apply_afars_targets_to_model_f64, boost_afars_upper_tiers_monotone, build_erb_frequency_grid,
    compute_control_salience_weights, compute_strip0_regularized_metric_gram,
    eval_v5_model_forward, extract_subspace_novelty_heads, extract_v5_basis_matrix_1x,
    optimize_single_tier_reduced_manifold_with_stats, pool_simo_bla_entmax_phasor,
    predict_anisotropic_entmax_warm_start, project_z_head_varpro_with_radial_gate,
    safeguarded_quadratic_armijo_step, seed_strip_staggered_m_and_d,
    seed_strip0_w_ro_head_from_off_center_svd, seed_upper_tier_strips_from_attended_residuals,
    select_z_head_leverage_observations, set_strip_unity_passthrough, strip_basis_col_offset,
    symv_uplo_u,
};

fn broadband_lcg_signal(n: usize, seed: u64, scale: f64) -> Vec<f64> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((state >> 11) as f64) / ((1_u64 << 53) as f64);
            scale * (2.0 * u - 1.0)
        })
        .collect()
}

fn make_multisine(n: usize, sr: f64) -> Vec<f64> {
    let freqs = [
        95.0, 190.0, 340.0, 620.0, 1_120.0, 2_050.0, 3_680.0, 6_400.0, 10_200.0,
    ];
    (0..n)
        .map(|i| {
            let t = (i as f64) / sr;
            freqs
                .iter()
                .enumerate()
                .map(|(k, &f)| 0.08 * (TAU * f * t + 0.55 * (k as f64)).sin())
                .sum()
        })
        .collect()
}

#[test]
fn test_bla_180deg_anti_cancellation_handoff_continuity_and_s1_identity() {
    let sr = 48_000.0;
    let freqs = build_erb_frequency_grid(sr, NUM_ERB_VF_BINS);

    // 1. S = 1 exact 0-ULP identity.
    let mut h_single = Vec::with_capacity(NUM_ERB_VF_BINS);
    for k in 0..NUM_ERB_VF_BINS {
        let ang = 0.017 * (k as f64);
        let mag = 0.4 + 0.8 * ((k as f64) / (NUM_ERB_VF_BINS as f64));
        h_single.push([mag * ang.cos(), mag * ang.sin()]);
    }
    let spec_s1 = ErbSpectrum2048 {
        sample_rate_hz: sr,
        freqs_hz: freqs.clone(),
        h_l: h_single.clone(),
        h_r: h_single.clone(),
        weights: vec![1.0; NUM_ERB_VF_BINS],
        ir_l: Vec::new(),
        ir_r: Vec::new(),
    };
    let pooled_s1 = pool_simo_bla_entmax_phasor(
        &[BlaStemInput {
            stem_index: 0,
            linear_coherence: 0.99,
            rms_gain_db: 0.0,
            bla_spec: &spec_s1,
        }],
        sr,
    );
    assert_eq!(pooled_s1.h_l, spec_s1.h_l, "S = 1 must be 0-ULP identity");
    assert_eq!(pooled_s1.h_r, spec_s1.h_r, "S = 1 must be 0-ULP identity");

    // 2. +2j vs -2j exact 180-deg anti-cancellation (|H_bar| === 2.0, never 0.0).
    let spec_pos = ErbSpectrum2048 {
        sample_rate_hz: sr,
        freqs_hz: freqs.clone(),
        h_l: vec![[0.0, 2.0]; NUM_ERB_VF_BINS],
        h_r: vec![[0.0, 2.0]; NUM_ERB_VF_BINS],
        weights: vec![1.0; NUM_ERB_VF_BINS],
        ir_l: Vec::new(),
        ir_r: Vec::new(),
    };
    let spec_neg = ErbSpectrum2048 {
        sample_rate_hz: sr,
        freqs_hz: freqs.clone(),
        h_l: vec![[0.0, -2.0]; NUM_ERB_VF_BINS],
        h_r: vec![[0.0, -2.0]; NUM_ERB_VF_BINS],
        weights: vec![1.0; NUM_ERB_VF_BINS],
        ir_l: Vec::new(),
        ir_r: Vec::new(),
    };
    let pooled_opp = pool_simo_bla_entmax_phasor(
        &[
            BlaStemInput {
                stem_index: 0,
                linear_coherence: 0.99,
                rms_gain_db: 0.0,
                bla_spec: &spec_pos,
            },
            BlaStemInput {
                stem_index: 1,
                linear_coherence: 0.99,
                rms_gain_db: 0.0,
                bla_spec: &spec_neg,
            },
        ],
        sr,
    );
    for h in &pooled_opp.h_l {
        let mag = (h[0] * h[0] + h[1] * h[1]).sqrt();
        assert!(
            (mag - 2.0).abs() < 1.0e-12,
            "180-deg anti-cancellation expected |H_bar| == 2.0, got {mag}"
        );
    }

    // 3. Soft argmax-stem handoff across k -> k+1: Stem 0 dominates below bin 512 with +1.0,
    //    Stem 1 dominates above bin 512 with -1.0 -> 1-bin hemisphere continuity forbids 180-deg flip.
    let mut hl_a = vec![[1.0, 0.0]; NUM_ERB_VF_BINS];
    let mut hl_b = vec![[-1.0, 0.0]; NUM_ERB_VF_BINS];
    for k in 0..NUM_ERB_VF_BINS {
        let ga = if k < 512 { 3.0 } else { 0.5 };
        let gb = if k < 512 { 0.5 } else { 3.0 };
        hl_a[k] = [ga, 0.0];
        hl_b[k] = [-gb, 0.0];
    }
    let spec_a = ErbSpectrum2048 {
        sample_rate_hz: sr,
        freqs_hz: freqs.clone(),
        h_l: hl_a.clone(),
        h_r: hl_a,
        weights: vec![1.0; NUM_ERB_VF_BINS],
        ir_l: Vec::new(),
        ir_r: Vec::new(),
    };
    let spec_b = ErbSpectrum2048 {
        sample_rate_hz: sr,
        freqs_hz: freqs,
        h_l: hl_b.clone(),
        h_r: hl_b,
        weights: vec![1.0; NUM_ERB_VF_BINS],
        ir_l: Vec::new(),
        ir_r: Vec::new(),
    };
    let pooled_handoff = pool_simo_bla_entmax_phasor(
        &[
            BlaStemInput {
                stem_index: 0,
                linear_coherence: 0.99,
                rms_gain_db: 0.0,
                bla_spec: &spec_a,
            },
            BlaStemInput {
                stem_index: 1,
                linear_coherence: 0.99,
                rms_gain_db: 0.0,
                bla_spec: &spec_b,
            },
        ],
        sr,
    );
    let mut flips = 0_usize;
    for k in 1..NUM_ERB_VF_BINS {
        let prev = pooled_handoff.h_l[k - 1];
        let cur = pooled_handoff.h_l[k];
        if prev[0] * cur[0] + prev[1] * cur[1] < 0.0 {
            flips += 1;
        }
    }
    assert_eq!(
        flips, 0,
        "1-bin hemisphere continuity must prevent 180-deg sign flips across dominant stem swaps"
    );
}

#[test]
fn test_pissa_dora_12to1_novelty_conditioning_radial_gate_and_vfold() {
    // 1. 12:1 clone invariance in subspace-novelty 1.5-Entmax extractor.
    let mut cands = Vec::with_capacity(13);
    let mut e0 = vec![0.0_f64; 16];
    e0[0] = 1.0;
    let mut e1 = vec![0.0_f64; 16];
    e1[7] = 1.0;
    for _ in 0..12 {
        cands.push(SubspaceNoveltyCandidate {
            unit_dir: e0.clone(),
            explained_r2: 0.95,
            audibility: 1.0,
        });
    }
    cands.push(SubspaceNoveltyCandidate {
        unit_dir: e1.clone(),
        explained_r2: 0.85,
        audibility: 1.0,
    });
    let heads = extract_subspace_novelty_heads(&cands, 16, 4);
    assert_eq!(
        heads.len(),
        2,
        "12 clones + 1 rare voice must yield exactly 2 novelty heads"
    );
    assert!(heads[0][0].abs() > 0.999);
    assert!(heads[1][7].abs() > 0.999);

    // 2. G_0-whitened PiSSA-DoRA on V-fold-only capture (no off-pivot stationary stems).
    let sr = 48_000.0;
    let n = 2_048;
    let dry = make_multisine(n, sr);
    let mut model = SonaV5ModelF64::new(sr);
    model.oversample_factor = 2;
    model.header_flags = DNBN_FLAG_SINGLE_INPUT;
    set_strip_unity_passthrough(&mut model.strips[0]);
    model.strips[0].stages_l[4].log2_fc_hz = [
        260.0_f64.log2(),
        820.0_f64.log2(),
        2_300.0_f64.log2(),
        6_100.0_f64.log2(),
    ];
    model.strips[0].stages_l[5].log2_fc_hz = [
        380.0_f64.log2(),
        1_150.0_f64.log2(),
        3_200.0_f64.log2(),
        8_400.0_f64.log2(),
    ];
    model.strips[0].w_ro_lr[0][16] = 0.6;
    model.strips[0].w_ro_lr[1][16] = 0.6;

    let mut off_m = model.clone();
    off_m.strips[0].w_ro_lr[0][20] = 0.45;
    off_m.strips[0].w_ro_lr[1][20] = 0.45;
    let cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 2,
        ..SonaV5EvalConfig::default()
    };
    let y_piv = eval_v5_model_forward(&model, &dry, &dry, &cfg).unwrap();
    let y_off = eval_v5_model_forward(&off_m, &dry, &dry, &cfg).unwrap();
    let mut u_far = [0.0_f32; 16];
    u_far[0] = 0.95;
    let wins = [SweepWindowSlice {
        start_frame: 0,
        end_frame: n,
        switch_opts: [0; 16],
        u_norm: u_far,
        weight: 1.0,
    }];
    let stems = [
        AfarsControlStem {
            stem_index: 0,
            is_reference_pivot: true,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: [0.0; 16],
            dry_l: &dry,
            dry_r: &dry,
            target_l: &y_piv.out_l,
            target_r: &y_piv.out_r,
            sweep_windows: &[],
            freeze_hold_window: None,
        },
        AfarsControlStem {
            stem_index: 1,
            is_reference_pivot: false,
            is_sweep: true,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: u_far,
            dry_l: &dry,
            dry_r: &dry,
            target_l: &y_off.out_l,
            target_r: &y_off.out_r,
            sweep_windows: &wins,
            freeze_hold_window: None,
        },
    ];
    let rep =
        seed_strip0_w_ro_head_from_off_center_svd(&mut model, &stems, 0, &cfg, 128, false, 1.0e-6)
            .unwrap();
    assert_eq!(
        rep.accepted_stems, 1,
        "V-fold-only outer window must be accepted"
    );
    assert!(rep.empirical_heads >= 1 && rep.max_r2 > 0.5);

    // Head 0 == w_base (0-ULP linear mute at z_head[0] = -1.0).
    assert_eq!(model.strips[0].w_ro_head[0], model.strips[0].w_ro_lr);
    let z_neg_one = -1.0_f64;
    for f in 0..SONA_V5_FEATURES_PER_STRIP {
        assert_eq!(
            model.strips[0].w_ro_lr[0][f] + z_neg_one * model.strips[0].w_ro_head[0][0][f],
            0.0
        );
    }

    // B_{1..7}^T G_tilde w_base ~ 0 and kappa(B_{1..7}^T G_tilde B_{1..7}) <= 2.5.
    let (g_tilde, _) =
        compute_strip0_regularized_metric_gram(&model, &stems[0], &cfg, 128, false).unwrap();
    let g_wbase = symv_uplo_u(
        SONA_V5_FEATURES_PER_STRIP,
        &g_tilde,
        &model.strips[0].w_ro_lr[0],
    );
    let wbase_norm = model.strips[0].w_ro_lr[0]
        .iter()
        .zip(&g_wbase)
        .map(|(&a, &b)| a * b)
        .sum::<f64>()
        .sqrt();
    for k in 1..AFARS_Z_HEAD_DIM {
        let dot: f64 = model.strips[0].w_ro_head[k][0]
            .iter()
            .zip(&g_wbase)
            .map(|(&a, &b)| a * b)
            .sum();
        assert!(
            dot.abs() < 1.0e-10 * wbase_norm.max(1.0),
            "head {k} must be G_tilde-orthogonal to w_base: dot={dot:.3e}"
        );
    }
    let mut gram7 = vec![0.0_f64; 49];
    for i in 0..7 {
        let g_bi = symv_uplo_u(
            SONA_V5_FEATURES_PER_STRIP,
            &g_tilde,
            &model.strips[0].w_ro_head[1 + i][0],
        );
        for j in 0..7 {
            gram7[i * 7 + j] = model.strips[0].w_ro_head[1 + j][0]
                .iter()
                .zip(&g_bi)
                .map(|(&a, &b)| a * b)
                .sum();
        }
    }
    let eig = symmetric_jacobi_eigen_sorted(&gram7, 7);
    let cond = eig[0].0 / eig[6].0.max(1.0e-18);
    assert!(
        cond <= 2.5,
        "expected kappa(B_{{1..7}}^T G_tilde B_{{1..7}}) <= 2.5, got {cond:.4}"
    );

    // 3. -12 dB radial gate locks normal level and unlocks linear mute.
    let app_z0 = apply_afars_targets_to_model_f64(&model, &cfg, &[], &[], &[0.0; AFARS_Z_HEAD_DIM]);
    let piv_rms =
        (y_piv.out_l[128..].iter().map(|&v| v * v).sum::<f64>() / ((n - 128) as f64)).sqrt();
    let y_half: Vec<f64> = y_piv.out_l.iter().map(|&v| 0.5 * v).collect();
    let (z_lock, _) = project_z_head_varpro_with_radial_gate(
        &app_z0,
        &dry,
        &dry,
        &y_half,
        &y_half,
        128,
        &[0.0; AFARS_Z_HEAD_DIM],
        Some(piv_rms),
        true,
    );
    assert_eq!(z_lock[0], 0.0, "-6 dB stem must lock Head 0 at 0.0");
    let y_zero = vec![0.0_f64; n];
    let (z_mute, _) = project_z_head_varpro_with_radial_gate(
        &app_z0,
        &dry,
        &dry,
        &y_zero,
        &y_zero,
        128,
        &[0.0; AFARS_Z_HEAD_DIM],
        Some(piv_rms),
        true,
    );
    assert!(
        (z_mute[0] + 1.0).abs() < 1.0e-3,
        "digital silence must unlock Head 0 to -1.0, got {}",
        z_mute[0]
    );
}

#[test]
fn test_pro_and_ultra_non_collinear_strip_rank_scaling() {
    let sr = 48_000.0;
    let n = 4_096;
    let dry = broadband_lcg_signal(n, 0xA5A5_1234_5678_9ABC, 0.65);

    let mut locked = SonaV5ModelF64::new(sr);
    locked.oversample_factor = 1;
    set_strip_unity_passthrough(&mut locked.strips[0]);
    locked.strips[0].stages_s[0].lin_mix = [0.0; 4];
    locked.strips[0].stages_s[0].drive = [2.4; 4];
    let cb = *locked.control_bus;

    let pro_nc = seed_upper_tier_strips_from_attended_residuals(
        &locked,
        &cb,
        Tier::Pro,
        Tier::Full,
        &[(&dry[128..], &dry[128..], 1.0)],
        sr,
        false,
    );
    let ultra_nc = seed_upper_tier_strips_from_attended_residuals(
        &pro_nc,
        &cb,
        Tier::Ultra,
        Tier::Pro,
        &[(&dry[128..], &dry[128..], 1.0)],
        sr,
        false,
    );
    // Lower-tier lock preserved bit-for-bit.
    assert_eq!(ultra_nc.strips[0], locked.strips[0]);

    let rank_of = |m: &SonaV5ModelF64, tier: Tier, range: core::ops::Range<usize>| -> usize {
        let cfg = SonaV5EvalConfig {
            tier,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let phi = extract_v5_basis_matrix_1x(m, &dry, &dry, &cfg).unwrap();
        let cols: Vec<usize> = range
            .flat_map(|s| {
                let off = strip_basis_col_offset(s);
                off..(off + SONA_V5_FEATURES_PER_STRIP)
            })
            .collect();
        let d = cols.len();
        let mut gram = vec![0.0_f64; d * d];
        for r in 0..d {
            let cr = &phi.col_l(cols[r])[128..];
            for c in r..d {
                let cc = &phi.col_l(cols[c])[128..];
                let dot: f64 = cr.iter().zip(cc).map(|(&a, &b)| a * b).sum();
                gram[r * d + c] = dot;
                gram[c * d + r] = dot;
            }
        }
        let eig = symmetric_jacobi_eigen_sorted(&gram, d);
        let top = eig.first().map_or(0.0, |p| p.0);
        eig.iter().filter(|&&(ev, _)| ev > top * 1.0e-6).count()
    };

    let rank_1strip = rank_of(&pro_nc, Tier::Pro, 2..3);
    let rank_pro = rank_of(&pro_nc, Tier::Pro, 2..4);
    let rank_ultra = rank_of(&ultra_nc, Tier::Ultra, 4..8);
    assert!(
        rank_pro > rank_1strip + 10 && rank_ultra > rank_pro + 10,
        "expected strict non-collinear rank growth 1strip({rank_1strip}) < Pro({rank_pro}) < Ultra({rank_ultra})"
    );
}

#[test]
fn test_upper_ro_head_leverage_vfold_and_registry_permutation_invariance() {
    // 1. Submodular 9x9 Woodbury leverage selects all 8 trailing orthogonal probes out of 20 stems
    //    and is 0-ULP invariant under reversed candidate order.
    let mut cands_fwd = Vec::with_capacity(20);
    for i in 0..12_u16 {
        let mut key = [0.0_f64; LEVERAGE_ATTENTION_MAX_DIM];
        key[0] = 1.0;
        cands_fwd.push(LeverageAttentionCandidate {
            key,
            salience: 0.5,
            base_weight: if i == 0 { 2.0 } else { 1.0 },
            pinned: i == 0,
            is_muted_default: false,
            is_reference_pivot: i == 0,
            tie_id: (i, 0),
        });
    }
    for h in 0..AFARS_Z_HEAD_DIM {
        let mut key = [0.0_f64; LEVERAGE_ATTENTION_MAX_DIM];
        key[0] = 1.0;
        key[1 + h] = 1.0;
        cands_fwd.push(LeverageAttentionCandidate {
            key,
            salience: 0.8,
            base_weight: 1.0,
            pinned: false,
            is_muted_default: false,
            is_reference_pivot: false,
            tie_id: (12 + h as u16, 0),
        });
    }
    let mut cands_rev = cands_fwd.clone();
    cands_rev.reverse();

    let sel_fwd = select_z_head_leverage_observations(
        &cands_fwd,
        9,
        MAX_MODULATED_OBSERVATIONS,
        1.0e-3,
        1.0e-2,
        0.50,
    );
    let sel_rev = select_z_head_leverage_observations(
        &cands_rev,
        9,
        MAX_MODULATED_OBSERVATIONS,
        1.0e-3,
        1.0e-2,
        0.50,
    );
    let ids_fwd: Vec<((u16, usize), u64)> = sel_fwd
        .iter()
        .map(|&(idx, w)| (cands_fwd[idx].tie_id, w.to_bits()))
        .collect();
    let ids_rev: Vec<((u16, usize), u64)> = sel_rev
        .iter()
        .map(|&(idx, w)| (cands_rev[idx].tie_id, w.to_bits()))
        .collect();
    assert_eq!(ids_fwd.len(), MAX_MODULATED_OBSERVATIONS);
    assert_eq!(
        ids_fwd, ids_rev,
        "9x9 Woodbury leverage selection must be 0-ULP permutation-invariant"
    );
    for h in 0..AFARS_Z_HEAD_DIM {
        let expected_id = (12 + h as u16, 0);
        assert!(
            ids_fwd.iter().any(|&(tid, _)| tid == expected_id),
            "trailing orthogonal z_head[{h}] probe must be selected"
        );
    }

    // 2. End-to-end boost_afars_upper_tiers_monotone permutation invariance with V-fold sweep.
    let sr = 48_000.0;
    let n = 4_096;
    let dry = make_multisine(n, sr);
    let mut sw_desc = ControlClampDescriptorWire::new_zeroed();
    sw_desc.ctrl_kind = 1;
    sw_desc.active_options_mask = U16::new(0b11);
    let mut wire = ControlBusAfarsV5Wire::active_empty();
    wire.hdr.magic = CONTROL_BUS_AFARS_MAGIC;
    wire.hdr.flags = AFARS_FLAG_ACTIVE;
    wire.hdr.switch_ctrl_mask = U16::new(1);
    wire.hdr.num_sw_rows = 1;
    wire.sw_rows[0].match_mask = U16::new(1);
    wire.sw_rows[0].match_opts[0] = 1;
    wire.sw_z_head_fp16[0][0] = U16::new(f32_to_fp16(1.0));

    let mut base = SonaV5ModelF64::new(sr);
    base.oversample_factor = 2;
    base.header_flags = DNBN_FLAG_SINGLE_INPUT;
    base.controls = vec![sw_desc];
    *base.control_bus = wire;
    set_strip_unity_passthrough(&mut base.strips[0]);
    base.strips[0].w_ro_lr[0][16] = 0.5;
    base.strips[0].w_ro_lr[1][16] = 0.5;

    let mut truth = base.clone();
    set_strip_unity_passthrough(&mut truth.strips[1]);
    seed_strip_staggered_m_and_d(&mut truth.strips[1]);
    truth.strips[1].w_in_mid = [0.5, 0.35, 0.25, 0.2];
    truth.strips[1].w_ro_lr[0][20] = 0.25;
    truth.strips[1].w_ro_lr[1][20] = 0.25;
    truth.strips[1].w_ro_head[0][0][20] = 0.35;
    truth.strips[1].w_ro_head[0][1][20] = 0.35;
    let cfg_eval = SonaV5EvalConfig {
        tier: Tier::Full,
        sample_rate_hz: sr,
        oversample_factor: 2,
        ..SonaV5EvalConfig::default()
    };
    let y0 = eval_v5_model_forward(&truth, &dry, &dry, &cfg_eval).unwrap();
    let app1 = apply_afars_targets_to_model_f64(
        &truth,
        &cfg_eval,
        &[],
        &[],
        &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    );
    let y1 = eval_v5_model_forward(&app1.model, &dry, &dry, &cfg_eval).unwrap();

    let mut sw1 = [0_u8; 16];
    sw1[0] = 1;
    let sw_wins = [SweepWindowSlice {
        start_frame: 1_024,
        end_frame: 3_072,
        switch_opts: sw1,
        u_norm: [0.0; 16],
        weight: 1.0,
    }];
    let stems_fwd = [
        AfarsControlStem {
            stem_index: 0,
            is_reference_pivot: true,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: [0.0; 16],
            dry_l: &dry,
            dry_r: &dry,
            target_l: &y0.out_l,
            target_r: &y0.out_r,
            sweep_windows: &[],
            freeze_hold_window: None,
        },
        AfarsControlStem {
            stem_index: 1,
            is_reference_pivot: false,
            is_sweep: true,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: sw1,
            u_norm: [0.0; 16],
            dry_l: &dry,
            dry_r: &dry,
            target_l: &y1.out_l,
            target_r: &y1.out_r,
            sweep_windows: &sw_wins,
            freeze_hold_window: None,
        },
    ];
    let stems_rev = [stems_fwd[1], stems_fwd[0]];
    let meta = AfarsControlMeta::from_descriptors(&base.controls);
    let boost_cfg = AfarsTierBoostConfig {
        is_stereo: false,
        warmup_frames: 128,
        ..AfarsTierBoostConfig::default()
    };
    let mut m_fwd = base.clone();
    let mut m_rev = base.clone();
    boost_afars_upper_tiers_monotone(&mut m_fwd, &stems_fwd, &meta, &boost_cfg).unwrap();
    boost_afars_upper_tiers_monotone(&mut m_rev, &stems_rev, &meta, &boost_cfg).unwrap();
    assert_eq!(
        m_fwd.strips[1].w_ro_head, m_rev.strips[1].w_ro_head,
        "upper-tier boost must be 0-ULP invariant to stem registry order"
    );
}

#[test]
fn test_envelope_lbfgs_persistence_parabolic_armijo_and_flux_weights() {
    // 1. Parabolic Armijo interpolation hits quadratic minimum directly.
    let f0 = 1.0_f64;
    let g0 = -2.0_f64;
    let alpha = 2.0_f64;
    let f_a = (1.0 - alpha).powi(2); // min at alpha = 1.0 (0.5 * alpha)
    let next_a = safeguarded_quadratic_armijo_step(f0, f_a, g0, alpha);
    assert!(
        (next_a - 1.0).abs() < 1.0e-12,
        "parabolic Armijo must jump to exact minimum 1.0, got {next_a}"
    );

    // 2. Envelope-Theorem L-BFGS persists >= 5 secant pairs across 4-step VarPro refreshes
    //    with zero mid-secant AdaptiveDualWeights mutations.
    let sr = 48_000.0;
    let n = 4_096;
    let dry = make_multisine(n, sr);
    let mut target_m = SonaV5ModelF64::new(sr);
    target_m.oversample_factor = 1;
    target_m.header_flags = DNBN_FLAG_SINGLE_INPUT;
    set_strip_unity_passthrough(&mut target_m.strips[0]);
    seed_strip_staggered_m_and_d(&mut target_m.strips[0]);
    target_m.strips[0].stages_s[0].drive = [2.4, 2.6, 2.8, 3.0];
    target_m.strips[0].stages_s[0].lin_mix = [0.0; 4];
    target_m.strips[0].stages_l[5].log2_fc_hz = [
        340.0_f64.log2(),
        1_100.0_f64.log2(),
        3_100.0_f64.log2(),
        7_800.0_f64.log2(),
    ];
    target_m.strips[0].w_ro_lr[0][16] = 0.55;
    target_m.strips[0].w_ro_lr[0][20] = 0.35;
    target_m.strips[0].w_ro_lr[1][16] = 0.55;
    target_m.strips[0].w_ro_lr[1][20] = 0.35;
    let cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        ..SonaV5EvalConfig::default()
    };
    let y_tgt = eval_v5_model_forward(&target_m, &dry, &dry, &cfg).unwrap();

    let mut init_m = target_m.clone();
    init_m.strips[0].stages_s[0].drive = [0.6, 0.7, 0.8, 0.9];
    init_m.strips[0].stages_s[0].lin_mix = [0.4; 4];
    init_m.strips[0].stages_l[5].log2_fc_hz = [
        620.0_f64.log2(),
        1_900.0_f64.log2(),
        5_200.0_f64.log2(),
        11_000.0_f64.log2(),
    ];
    let locked_snap = init_m.clone();
    let mask = TierParamMask {
        tier: Tier::Lite,
        is_stereo: false,
        opt_acoustic: false,
        opt_dynamics: false,
        min_svf_k: 0.05,
        lock_post_clip_tail: false,
    };
    let stats = optimize_single_tier_reduced_manifold_with_stats(
        &mut init_m,
        &locked_snap,
        StereoTrainingPairs {
            in_l: &dry,
            in_r: &dry,
            target_l: &y_tgt.out_l,
            target_r: &y_tgt.out_r,
        },
        cfg,
        mask,
        128,
        16,
        2,
        1.0e-5,
        0.10,
    )
    .unwrap();
    assert!(
        stats.max_lbfgs_history_len >= 5,
        "L-BFGS history must mature to >= 5 across 4-step VarPro refreshes, got {}",
        stats.max_lbfgs_history_len
    );
    assert!(
        stats.varpro_refreshes_preserved >= 1,
        "at least one 4-step VarPro refresh must preserve L-BFGS history"
    );
    assert!(stats.dual_outer_updates >= 1);
    assert_eq!(stats.mid_segment_weight_mutations, 0);

    // 3. Rational envelope-flux temporal attention boosts transient attack > 1.6x over sustain
    //    while preserving exact unit mean and pre-warmed stability on short warmups.
    let n_flux = 16_384;
    let mut sig = vec![0.0_f64; n_flux];
    for (i, dst) in sig.iter_mut().enumerate() {
        let t = (i as f64) / sr;
        let amp = if i < 2_000 { 0.05 } else { 0.85 };
        *dst = amp * (TAU * 440.0 * t).sin();
    }
    let w_flux = DryGuideZoneWeights::build(&sig, &sig, &sig, &sig, 64, sr);
    let mean: f64 = w_flux.frame_weights[64..].iter().sum::<f64>() / ((n_flux - 64) as f64);
    assert!((mean - 1.0).abs() < 1.0e-12);
    let attack_avg: f64 = w_flux.frame_weights[2_040..2_240].iter().sum::<f64>() / 200.0;
    let sustain_avg: f64 = w_flux.frame_weights[10_000..14_000].iter().sum::<f64>() / 4_000.0;
    assert!(
        attack_avg / sustain_avg > 1.6,
        "transient attack must receive > 1.6x flux boost over sustain, got {:.2}x",
        attack_avg / sustain_avg
    );
}

#[test]
fn test_two_switch_inclusion_exclusion_and_anisotropic_entmax_warm_start() {
    let dry = [0.5_f64; 256];
    let mut sw_desc = ControlClampDescriptorWire::new_zeroed();
    sw_desc.ctrl_kind = 1;
    sw_desc.active_options_mask = U16::new(0b11);
    let mut kn_desc = ControlClampDescriptorWire::new_zeroed();
    kn_desc.ctrl_kind = 0;
    let meta = AfarsControlMeta::from_descriptors(&[sw_desc, sw_desc, kn_desc]);

    let routing = AfarsRoutingPlan {
        target_ids: Vec::new(),
        target_kinds: Vec::new(),
        per_ctrl_slots: vec![vec![0; 16], vec![1; 12], vec![2; 2]],
        per_ctrl_effects: Vec::new(),
        enable_gdi: false,
        enable_lfo_dyn: false,
        enable_freeze_mix: false,
    };
    let w = compute_control_salience_weights(&routing, &meta);
    assert!((w[0] - 1.25).abs() < 1.0e-12);
    assert!((w[1] - 1.0).abs() < 1.0e-12);
    assert!((w[2] - 0.375).abs() < 1.0e-12);

    let mk_stem = |idx: u16, s0: u8, s1: u8, u2: f32, is_piv: bool| AfarsControlStem {
        stem_index: idx,
        is_reference_pivot: is_piv,
        is_sweep: false,
        enabled: true,
        stem_weight: 1.0,
        switch_opts: {
            let mut sw = [0_u8; 16];
            sw[0] = s0;
            sw[1] = s1;
            sw
        },
        u_norm: {
            let mut u = [0.0_f32; 16];
            u[2] = u2;
            u
        },
        dry_l: &dry,
        dry_r: &dry,
        target_l: &dry,
        target_r: &dry,
        sweep_windows: &[],
        freeze_hold_window: None,
    };
    let mk_res = |idx: u16, th: [f64; 3], z0: f32| PerSettingSolveResult {
        stem_index: idx,
        is_reference_pivot: idx == 0,
        is_sweep: false,
        is_switch_flip: idx != 0,
        enabled: true,
        switch_opts: [0; 16],
        u_norm: [0.0; 16],
        stem_weight: 1.0,
        uatt_loss: 0.0,
        target_ids: Vec::new(),
        theta_hat_delta: th.to_vec(),
        z_head_hat_per_strip: {
            let mut z = [[0.0_f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
            z[0][0] = z0;
            z
        },
        z_head_prec: [[1.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
        hess_diag: vec![1.0; 3],
        pullback_b_rows: Vec::new(),
    };

    let stems = [
        mk_stem(0, 0, 0, 0.0, true),
        mk_stem(1, 1, 0, 0.0, false),
        mk_stem(2, 0, 1, 0.0, false),
        mk_stem(3, 0, 0, 1.0, false),
    ];
    let solved = [
        Some(mk_res(0, [0.2, 0.1, 0.0], 0.1)),
        Some(mk_res(1, [1.1, 0.1, 0.0], 0.6)),
        Some(mk_res(2, [0.2, 0.9, 0.0], -0.2)),
        Some(mk_res(3, [0.2, 0.1, 1.0], 0.1)),
    ];

    // 2-switch OA anchor `(1, 1)` + Halton continuous midpoint `u[2] = 0.5`:
    let mut sw11 = [0_u8; 16];
    sw11[0] = 1;
    sw11[1] = 1;
    let mut u_mid = [0.0_f32; 16];
    u_mid[2] = 0.5;
    let (th11, z11) = predict_anisotropic_entmax_warm_start(
        &sw11,
        &u_mid,
        Some(0),
        &stems,
        &solved,
        &meta,
        &w,
        3,
    );
    assert!(
        (th11[0] - 1.1).abs() < 1.0e-12 && (th11[1] - 0.9).abs() < 1.0e-12,
        "2-switch inclusion-exclusion must recover both switches exactly: {th11:?}"
    );
    assert!(
        (th11[2] - 0.5).abs() < 1.0e-3,
        "Halton continuous companion midpoint must blend cleanly: {th11:?}"
    );
    assert!((z11[0] - 0.3).abs() < 1.0e-6);
}
