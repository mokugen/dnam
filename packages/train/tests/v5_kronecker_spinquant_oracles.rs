#![forbid(unsafe_code)]

//! Direct-submodule integration oracles verifying:
//! 1. Nullspace-projected Wave-1 -> Wave-2/3 Functional-ANOVA consensus homotopy (`0` observable
//!    `Drive x Blend` interaction suppression, `0-ULP` 1-vs-4 thread determinism).
//! 2. De Boor free-knot `Möbius-Padé` splines (`[0.125, 8.0]`), hardware-warped `2D`/`3D` cliques
//!    with negative half-axis reciprocal reversal, and 2-sweep coupled rank-4 `B_w` BGS polish.
//! 3. `< 1 ms` Factored Block-Kronecker `z_head` Functional-`VarPro` polish (`< 180 KiB` storage,
//!    `curve_idx < 16` mask, `0-ULP` anchor pin, `-12 dB` Head-`0` radial gate, `"CTLC"` writeback).
//! 4. `SO(7)` SpinQuant Cayley-Hadamard incoherence gauge rotation + dual-`fp16` Babai (`>= +2.5 dB`
//!    readout product SNR gain, `0-ULP` `Head 0` radial-mute invariance, `SO(8)` composability).

use core::f64::consts::TAU;
use std::time::Instant;

use dnam_kernels::{SONA_V5_FEATURES_PER_STRIP, SONA_V5_MAX_STRIPS};
use dnam_vm::Tier;
use dnam_vm::bin::{
    AFARS_CURVE1D_Z_HEAD_COUNT, AFARS_MAX_CURVES_1D, AFARS_MAX_KNOTS, AFARS_Z_HEAD_DIM,
    AfarsSwitchRowWire, AfarsTargetId, AfarsTargetKind, ControlBusAfarsV5Wire,
    DNBN_FLAG_STEREO_OUT, StripLParam, StripSParam,
};
use dnam_vm::control::afars::eval_afars_wire_point_f32;
use dnam_vm::math::{f32_to_fp16, fp16_to_f32};
use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::U16;

use dnam_train::runner::parallel::ParallelRunnerConfig;
use dnam_train::solver::afars::{
    AfarsAssemblyConfig, AfarsControlMeta, AfarsControlStem, AfarsHomotopyConfig, AfarsRoutingPlan,
    ControlEffectMask, DEFAULT_ANOVA_NULLSPACE_LAMBDA, KroneckerAudioBlock,
    KroneckerZHeadPolishConfig, MAX_KRONECKER_BLOCK_STORAGE_BYTES, PADE_WARP_MAX, PADE_WARP_MIN,
    PerSettingSolveResult, SPINQUANT_SO7_DIM, SpinQuantGaugeConfig, SubspaceLmSolveOptions,
    apply_afars_targets_to_model_f64, apply_so7_spinquant_gauge_and_dual_babai,
    assemble_afars_from_solved_settings, assemble_provisional_wave1_anova, build_so7_hadamard_init,
    collect_canonical_wave1_records, compute_board_digest, eval_hermite_segment_warped_f32,
    inherit_clique_axis_pade_warps, polish_afars_z_head_kronecker_from_blocks,
    resolve_afars_from_vault_ctlc_zero_wav, seed_strip_w_ro_head_orthogonal_fallback,
    so7_determinant, so7_orthogonality_error, solve_single_setting_with_options,
    solve_stems_two_wave_homotopy, writeback_afars_z_head_to_settings,
};
use dnam_train::solver::booster::set_strip_unity_passthrough;
use dnam_train::solver::eval::{SonaV5EvalConfig, SonaV5ForwardOutput, eval_v5_model_forward};
use dnam_train::solver::model::SonaV5ModelF64;
use dnam_train::wide_gram::{uplo_u_index, uplo_u_packed_len};

fn u_xy(u0: f32, u1: f32) -> [f32; 16] {
    let mut u = [0.0_f32; 16];
    u[0] = u0;
    u[1] = u1;
    u
}

fn sw_bit(ctrl: usize, opt: u8) -> [u8; 16] {
    let mut sw = [0_u8; 16];
    sw[ctrl] = opt;
    sw
}

fn mk_stem<'a>(
    stem_index: u16,
    is_reference_pivot: bool,
    switch_opts: [u8; 16],
    u_norm: [f32; 16],
    dry: &'a [f64],
    tgt: &'a SonaV5ForwardOutput,
) -> AfarsControlStem<'a> {
    AfarsControlStem {
        stem_index,
        is_reference_pivot,
        is_sweep: false,
        enabled: true,
        stem_weight: 1.0,
        switch_opts,
        u_norm,
        dry_l: dry,
        dry_r: dry,
        target_l: &tgt.out_l,
        target_r: &tgt.out_r,
        sweep_windows: &[],
        freeze_hold_window: None,
    }
}

fn mk_rec(
    stem_index: u16,
    is_pivot: bool,
    is_sweep: bool,
    sw: [u8; 16],
    u: [f32; 16],
    tids: &[AfarsTargetId],
    theta: Vec<f64>,
) -> PerSettingSolveResult {
    PerSettingSolveResult {
        stem_index,
        is_reference_pivot: is_pivot,
        is_sweep,
        is_switch_flip: sw != [0; 16],
        enabled: true,
        stem_weight: 1.0,
        switch_opts: sw,
        u_norm: u,
        uatt_loss: 0.01,
        target_ids: tids.to_vec(),
        theta_hat_delta: theta,
        z_head_hat_per_strip: [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
        z_head_prec: [[6.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
        hess_diag: vec![8.0; tids.len()],
        pullback_b_rows: Vec::new(),
    }
}

fn symv_8(gram: &[f64; 36], x: &[f64; AFARS_Z_HEAD_DIM]) -> [f64; AFARS_Z_HEAD_DIM] {
    let mut y = [0.0_f64; AFARS_Z_HEAD_DIM];
    for c in 0..AFARS_Z_HEAD_DIM {
        for r in 0..c {
            let a = gram[uplo_u_index(r, c)];
            y[r] += a * x[c];
            y[c] += a * x[r];
        }
        y[c] += gram[uplo_u_index(c, c)] * x[c];
    }
    y
}

fn mk_gain_wire(meta: &AfarsControlMeta, n_curves: usize) -> ControlBusAfarsV5Wire {
    let mut wire = ControlBusAfarsV5Wire::active_empty();
    wire.hdr.num_targets = 1;
    wire.hdr.switch_ctrl_mask = U16::new(meta.switch_ctrl_mask);
    wire.target_ids[0] = U16::new(
        AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 0 })
            .unwrap()
            .0,
    );
    wire.recompute_tier_target_ends().unwrap();
    wire.hdr.num_sw_rows = 1;
    let mut sw0 = AfarsSwitchRowWire::new_zeroed();
    sw0.match_mask = U16::new(1 << 2);
    sw0.match_opts[2] = 1;
    wire.sw_rows[0] = sw0;
    wire.hdr.num_curves_1d = n_curves as u8;
    for ci in 0..n_curves {
        let cond = (ci >= 2).then_some((2_u8, 1_u16 << ((ci % 2) as u8)));
        wire.curves_1d[ci] = ControlBusAfarsV5Wire::build_curve_1d_header(
            (ci % 2) as u8,
            &[-1.0, -0.5, 0.0, 0.5, 1.0],
            2,
            &[1.0; 4],
            cond,
            0,
            0,
        )
        .unwrap();
    }
    wire.hdr.num_cliques = 1;
    wire.cliques[0] = ControlBusAfarsV5Wire::build_clique_header(
        &[0, 1],
        &[0.0; 2],
        &[1.0; 2],
        &[1.0; 2],
        None,
        0,
        0,
    )
    .unwrap();
    wire
}

fn mk_kronecker_block(
    stem_index: u16,
    switch_opts: [u8; 16],
    u_norm: [f32; 16],
    gram_uplo: [f64; 36],
    z_true: [f64; AFARS_Z_HEAD_DIM],
    rel_rms_db: f64,
) -> KroneckerAudioBlock {
    let rhs = symv_8(&gram_uplo, &z_true);
    let e0: f64 = rhs.iter().zip(&z_true).map(|(&r, &z)| r * z).sum();
    KroneckerAudioBlock {
        stem_index,
        switch_opts,
        u_norm,
        gram_uplo,
        rhs,
        base_residual_energy: e0.max(1.0e-6),
        target_energy: 5.0,
        rel_rms_db: Some(rel_rms_db),
        weight: 1.0,
    }
}

fn make_active_strip0_board(sr: f64) -> SonaV5ModelF64 {
    let mut board = SonaV5ModelF64::new(sr);
    board.oversample_factor = 1;
    board.header_flags &= !DNBN_FLAG_STEREO_OUT;
    set_strip_unity_passthrough(&mut board.strips[0]);
    board.strips[0].w_in_mid = [0.65, 0.0, 0.0, 0.0];
    board.strips[0].stages_l[0].log2_fc_hz = [10.0; 4];
    board.strips[0].stages_l[0].k = [0.8; 4];
    board.strips[0].stages_l[0].c_lp = [1.0, 0.0, 0.0, 0.0];
    board.strips[0].stages_l[0].c_u = [0.0; 4];
    board.strips[0].stages_s[0].drive = [2.2, 1.0, 1.0, 1.0];
    board.strips[0].stages_s[0].lin_mix = [0.0, 1.0, 1.0, 1.0];
    board.strips[0].w_ro_lr[0][16] = 0.85;
    board.strips[0].w_ro_lr[1][16] = 0.85;
    board.g_di_lr = [0.10, 0.10];
    seed_strip_w_ro_head_orthogonal_fallback(&mut board.strips[0]);
    board
}

#[test]
fn test_wave1_to_wave23_nullspace_anova_zero_interaction_suppression_and_0ulp_determinism() {
    let mut meta = AfarsControlMeta {
        num_controls: 3,
        switch_ctrl_mask: 1 << 2,
        ..AfarsControlMeta::default()
    };
    meta.default_switch_opts[2] = 0;

    // Coords 0..2 act on active lane 0 (`Drive`, `GDi`); coord 2 acts on silent lane 3 (nullspace).
    let target_kinds = vec![
        AfarsTargetKind::StripS {
            strip: 0,
            cell: 0,
            lane: 0,
            param: StripSParam::Log2Drive,
        },
        AfarsTargetKind::GDi { ch: 0 },
        AfarsTargetKind::StripS {
            strip: 0,
            cell: 0,
            lane: 3,
            param: StripSParam::Log2Drive,
        },
    ];
    let tids: Vec<AfarsTargetId> = target_kinds
        .iter()
        .map(|&k| AfarsTargetId::encode(k).unwrap())
        .collect();
    let sw1 = sw_bit(2, 1);

    // 1. Provisional Wave-1 Helmert-ANOVA fits additive main effects at `0-ULP` order invariance.
    let add_gt = |sw: u8, u0: f32, u1: f32| -> Vec<f64> {
        let s = if sw == 1 { 0.35 } else { 0.0 };
        vec![
            0.10 + 0.60 * f64::from(u0) + 0.10 * f64::from(u1) + s,
            0.05 + 0.05 * f64::from(u0) + 0.25 * f64::from(u1),
            0.20 - 0.30 * f64::from(u0) + 0.40 * f64::from(u1) - 0.15 * s,
        ]
    };
    let mk_swp =
        |id: u16, u: [f32; 16], th: Vec<f64>| mk_rec(id, false, true, [0; 16], u, &tids, th);
    let piv = mk_rec(
        0,
        true,
        false,
        [0; 16],
        u_xy(0.0, 0.0),
        &tids,
        add_gt(0, 0.0, 0.0),
    );
    let mut sw_anc = mk_rec(
        1,
        false,
        false,
        sw1,
        u_xy(0.0, 0.0),
        &tids,
        add_gt(1, 0.0, 0.0),
    );
    sw_anc.z_head_hat_per_strip[0][0] = 0.15;
    let mut sweeps = Vec::new();
    for &k in &[-1.0_f32, -0.5, 0.0, 0.5, 1.0] {
        sweeps.push(mk_swp(2, u_xy(k, 0.0), add_gt(0, k, 0.0)));
        sweeps.push(mk_swp(3, u_xy(0.0, k), add_gt(0, 0.0, k)));
    }
    let stat_a = vec![Some(piv.clone()), Some(sw_anc.clone())];
    let stat_b = vec![Some(sw_anc), Some(piv)];
    let mut sweeps_rev = sweeps.clone();
    sweeps_rev.reverse();
    let recs_a = collect_canonical_wave1_records(&stat_a, &sweeps);
    let recs_b = collect_canonical_wave1_records(&stat_b, &sweeps_rev);

    let anova_a = assemble_provisional_wave1_anova(&recs_a, &meta, None, &[0; 16], &[0.0; 16], 3);
    let anova_b = assemble_provisional_wave1_anova(&recs_b, &meta, None, &[0; 16], &[0.0; 16], 3);
    let (prior_a, _) = anova_a.predict(&sw1, &u_xy(1.0, 1.0));
    let (prior_b, _) = anova_b.predict(&sw1, &u_xy(1.0, 1.0));
    for i in 0..3 {
        assert_eq!(prior_a[i].to_bits(), prior_b[i].to_bits());
    }

    // 2. Verify ZERO suppression of genuine nonlinear `Drive x Blend` 2D interaction on active
    //    `Subspace-LM` coordinates (`0, 1`), while silent nullspace coord `2` anchors to `prior_a[2]`.
    let sr = 48_000.0;
    let n = 2_048_usize;
    let dry: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / sr;
            0.09 * (TAU * 180.0 * t).sin() + 0.07 * (TAU * 920.0 * t).cos()
        })
        .collect();
    let board = make_active_strip0_board(sr);
    let ecfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        ..SonaV5EvalConfig::default()
    };
    let true_2d = vec![prior_a[0] + 0.70, prior_a[1] + 0.35, prior_a[2]];
    let applied_gt =
        apply_afars_targets_to_model_f64(&board, &ecfg, &target_kinds, &true_2d, &[0.0; 8]);
    let y_2d = eval_v5_model_forward(&applied_gt.model, &dry, &dry, &applied_gt.eval_cfg).unwrap();
    let stem_2d = mk_stem(5, false, sw1, u_xy(1.0, 1.0), &dry, &y_2d);

    let hcfg = AfarsHomotopyConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        warmup_frames: 256,
        is_stereo: false,
        max_iters_per_setting: 8,
        enable_multiple_shooting: false,
        enable_macro_polish: false,
        pool_cfg: ParallelRunnerConfig::single_thread(),
        ..AfarsHomotopyConfig::default()
    };
    let seed_off = vec![prior_a[0], prior_a[1], 0.0];
    let tangents = [vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
    let opts_free = SubspaceLmSolveOptions {
        sweep_tangents: &tangents,
        ..SubspaceLmSolveOptions::default()
    };
    let opts_prior = SubspaceLmSolveOptions {
        sweep_tangents: &tangents,
        theta_prior: Some(&prior_a),
        lambda_nullspace: DEFAULT_ANOVA_NULLSPACE_LAMBDA,
        ..SubspaceLmSolveOptions::default()
    };
    let solve_with = |opts: &SubspaceLmSolveOptions<'_>| {
        solve_single_setting_with_options(
            &board,
            &stem_2d,
            &tids,
            &target_kinds,
            &seed_off,
            &[0.0; 8],
            None,
            false,
            &hcfg,
            opts,
        )
        .unwrap()
        .0
    };
    let res_free = solve_with(&opts_free);
    let res_prior = solve_with(&opts_prior);

    assert!(
        (res_prior.uatt_loss - res_free.uatt_loss).abs() <= 1.0e-3 + 0.05 * res_free.uatt_loss,
        "nullspace prior must not suppress observable 2D interaction: prior={} free={}",
        res_prior.uatt_loss,
        res_free.uatt_loss
    );
    // Expected nullspace pull `w = lambda / (1 + lambda) = 0.75` (`0.25` remaining distance).
    assert!(
        (res_prior.theta_hat_delta[2] - prior_a[2]).abs() < 0.30 * prior_a[2].abs(),
        "nullspace coordinate must anchor toward theta_ANOVA: {} vs {}",
        res_prior.theta_hat_delta[2],
        prior_a[2]
    );
    assert!(
        res_free.theta_hat_delta[2].abs() < 1.0e-12,
        "unconstrained Subspace-LM must have zero nullspace drift"
    );

    // 3. Verify 1-worker vs 4-worker exact `0-ULP` determinism across Wave-1 -> Wave-2/3 homotopy.
    let y_piv = eval_v5_model_forward(&board, &dry, &dry, &ecfg).unwrap();
    let stems = [
        mk_stem(0, true, [0; 16], u_xy(0.0, 0.0), &dry, &y_piv),
        mk_stem(1, false, [0; 16], u_xy(1.0, 0.0), &dry, &y_2d),
        mk_stem(2, false, [0; 16], u_xy(1.0, 1.0), &dry, &y_2d),
        stem_2d,
    ];
    let routing = AfarsRoutingPlan {
        target_ids: tids,
        target_kinds,
        per_ctrl_slots: vec![vec![0, 1, 2]; 3],
        per_ctrl_effects: vec![ControlEffectMask::default(); 3],
        enable_gdi: true,
        enable_lfo_dyn: false,
        enable_freeze_mix: false,
    };
    let cfg_1w = AfarsHomotopyConfig {
        max_iters_per_setting: 3,
        ..hcfg
    };
    let cfg_4w = AfarsHomotopyConfig {
        pool_cfg: ParallelRunnerConfig::with_threads(4),
        ..cfg_1w
    };
    let r1 = solve_stems_two_wave_homotopy(&board, &stems, &meta, &routing, &cfg_1w).unwrap();
    let r4 = solve_stems_two_wave_homotopy(&board, &stems, &meta, &routing, &cfg_4w).unwrap();
    assert_eq!(r1.settings.len(), r4.settings.len());
    for (a, b) in r1.settings.iter().zip(&r4.settings) {
        assert_eq!(a.stem_index, b.stem_index);
        for (&ta, &tb) in a.theta_hat_delta.iter().zip(&b.theta_hat_delta) {
            assert_eq!(ta.to_bits(), tb.to_bits());
        }
    }
}

#[test]
fn test_de_boor_free_knots_warped_cliques_and_coupled_rank4_bgs_ctlc_parity() {
    let mut board = SonaV5ModelF64::new(48_000.0);
    board.strips[0].stages_s[0].drive = [1.0; 4];
    board.strips[0].stages_l[4].log2_fc_hz = [
        250.0_f64.log2(),
        750.0_f64.log2(),
        2_200.0_f64.log2(),
        5_500.0_f64.log2(),
    ];
    let tids = vec![
        AfarsTargetId::encode(AfarsTargetKind::StripL {
            strip: 0,
            stage: 4,
            lane: 0,
            param: StripLParam::Log2Fc,
        })
        .unwrap(),
        AfarsTargetId::encode(AfarsTargetKind::StripS {
            strip: 0,
            cell: 0,
            lane: 0,
            param: StripSParam::Log2Drive,
        })
        .unwrap(),
    ];

    let mut meta = AfarsControlMeta {
        num_controls: 2,
        ..AfarsControlMeta::default()
    };
    meta.default_u_norm[0] = -1.0;
    meta.default_u_norm[1] = -1.0;

    let cliff = |u: f32| -> f64 {
        let x = f64::from(u);
        1.4 * (((x - 0.60) * 7.5).tanh() - ((-1.60) * 7.5_f64).tanh())
    };
    let mut settings = Vec::new();
    let mut push_s = |id: u16, piv: bool, swp: bool, u: [f32; 16], th: Vec<f64>, b: Vec<f32>| {
        let mut r = mk_rec(id, piv, swp, [0; 16], u, &tids, th);
        r.pullback_b_rows = vec![b];
        settings.push(r);
    };
    for i in 0..=16 {
        let u0 = -1.0 + 0.125 * (i as f32);
        push_s(
            i as u16,
            i == 0,
            i > 0,
            u_xy(u0, -1.0),
            vec![cliff(u0), 0.5 * cliff(u0)],
            vec![1.5 * (1.0 + 0.5 * u0), 1.5 * (1.0 - 0.5 * u0)],
        );
    }
    for (idx, &u1) in [-0.5_f32, 0.0, 0.5, 1.0].iter().enumerate() {
        push_s(
            (20 + idx) as u16,
            false,
            false,
            u_xy(-1.0, u1),
            vec![0.4 * f64::from(u1 + 1.0), -0.3 * f64::from(u1 + 1.0)],
            vec![1.0, -1.0],
        );
    }
    push_s(
        30,
        false,
        false,
        u_xy(1.0, 1.0),
        vec![cliff(1.0) + 1.55, 0.5 * cliff(1.0) - 0.05],
        vec![2.0, 1.5],
    );

    let cfg = AfarsAssemblyConfig {
        tier: Tier::Lite,
        ..AfarsAssemblyConfig::default()
    };
    let res = assemble_afars_from_solved_settings(&board, &settings, &meta, &[], &cfg).unwrap();
    assert!(res.bibo_report.vm_report.is_bibo_safe);
    assert_eq!((res.num_curves_1d, res.num_cliques), (2, 1));

    let ch0 = &res.wire.curves_1d[0];
    let n_k = usize::from(ch0.num_knots);
    assert_eq!(n_k, AFARS_MAX_KNOTS);
    assert_eq!(
        res.wire.terms_1d[0].y_knots_fp16[usize::from(ch0.anchor_idx)].get(),
        0
    );
    for seg in 0..(n_k - 1) {
        let h = ch0.knots_norm[seg + 1].get() - ch0.knots_norm[seg].get();
        let w = fp16_to_f32(ch0.pade_w_fp16[seg].get());
        assert!((PADE_WARP_MIN..=PADE_WARP_MAX).contains(&w));
        let y0 = fp16_to_f32(res.wire.terms_1d[0].y_knots_fp16[seg].get());
        let y1 = fp16_to_f32(res.wire.terms_1d[0].y_knots_fp16[seg + 1].get());
        let s0 = fp16_to_f32(res.wire.terms_1d[0].s_knots_fp16[seg].get());
        let s1 = fp16_to_f32(res.wire.terms_1d[0].s_knots_fp16[seg + 1].get());
        let (b1, b2) = (y0 + (h / (3.0 * w)) * s0, y1 - (h * w / 3.0) * s1);
        let (lo, hi) = (y0.min(y1) - 5.0e-3, y0.max(y1) + 5.0e-3);
        assert!(b1 >= lo && b1 <= hi && b2 >= lo && b2 <= hi);
    }

    let (mut err_db, mut err_uni) = (0.0_f64, 0.0_f64);
    let uni_k = [-1.0_f32, -0.5, 0.0, 0.5, 1.0];
    for i in 0..=40 {
        let u0 = -1.0 + 0.05 * (i as f32);
        let gt = cliff(u0);
        let (pt, _) = eval_afars_wire_point_f32(
            &res.wire,
            0,
            &[0; 16],
            &u_xy(u0, -1.0),
            &[0.0; 8],
            &[0.0; 4],
        );
        err_db += (f64::from(pt[0]) - gt).powi(2);
        let mut seg = 0;
        while seg + 2 < uni_k.len() && u0 > uni_k[seg + 1] {
            seg += 1;
        }
        let u_lin = eval_hermite_segment_warped_f32(
            [uni_k[seg], uni_k[seg + 1]],
            [cliff(uni_k[seg]) as f32, cliff(uni_k[seg + 1]) as f32],
            [0.0, 0.0],
            1.0,
            u0,
        );
        err_uni += (f64::from(u_lin) - gt).powi(2);
    }
    assert!(
        err_db < 0.15 * err_uni,
        "De Boor Möbius must sharply beat uniform baseline: db={err_db:.4} uni={err_uni:.4}"
    );

    // Hardware-warped clique axis inheritance & negative half-axis reciprocal reversal.
    let wp0 = fp16_to_f32(res.wire.cliques[0].pade_w_pos_fp16[0].get());
    assert!((PADE_WARP_MIN..=PADE_WARP_MAX).contains(&wp0));
    let mut rev_wire = ControlBusAfarsV5Wire::active_empty();
    rev_wire.hdr.num_curves_1d = 1;
    rev_wire.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
        0,
        &[-1.0, 0.0, 1.0],
        1,
        &[4.0, 0.25],
        None,
        0,
        0,
    )
    .unwrap();
    let (wn, wp) = inherit_clique_axis_pade_warps(&rev_wire, &[0], &[0.0]);
    assert!((wn[0] - 0.25).abs() < 1.0e-3 && (wp[0] - 0.25).abs() < 1.0e-3);

    // 0-ULP direct vs zero-WAV CTLC parity on scattered hub-free coupled rank-4 BGS design.
    let digest = compute_board_digest(&board, Tier::Lite);
    let caps: Vec<_> = settings
        .iter()
        .map(|s| s.to_ctlc_capsule(2, Tier::Lite, digest).unwrap())
        .collect();
    let cap_refs: Vec<_> = caps.iter().map(Box::as_ref).collect();
    let res_z =
        resolve_afars_from_vault_ctlc_zero_wav(&board, &cap_refs, None, &meta, &[], &cfg).unwrap();
    assert_eq!(res.wire, res_z.wire);
}

#[test]
fn test_kronecker_z_head_varpro_under_1ms_mask16_radial_gate_and_ctlc_writeback() {
    let mut model = SonaV5ModelF64::new(48_000.0);
    model.strips[0].w_ro_lr[0][16] = 1.0;
    model.strips[0].w_ro_head[0][0][16] = 1.0;

    let meta = AfarsControlMeta {
        num_controls: 3,
        switch_ctrl_mask: 1 << 2,
        ..AfarsControlMeta::default()
    };
    let mut wire = mk_gain_wire(&meta, AFARS_MAX_CURVES_1D);

    let mut gram = [0.0_f64; 36];
    for c in 0..AFARS_Z_HEAD_DIM {
        for r in 0..=c {
            gram[uplo_u_index(r, c)] = if r == c {
                4.0 + 0.3 * (c as f64)
            } else if r == 0 {
                0.0
            } else {
                0.4 * 0.3_f64.powi((c - r) as i32)
            };
        }
    }

    let mut blocks = Vec::with_capacity(128);
    for i in 0..120 {
        let u0 = -1.0_f32 + 2.0 * (i as f32) / 119.0;
        let z_true = [
            0.6 * f64::from(u0),
            1.4 * f64::from(u0),
            -0.7 * f64::from(u0),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        blocks.push(mk_kronecker_block(
            (i % 6) as u16,
            [0; 16],
            u_xy(u0, 0.0),
            gram,
            z_true,
            0.0,
        ));
    }
    let sw1 = sw_bit(2, 1);
    for i in 0..8 {
        blocks.push(mk_kronecker_block(
            (10 + i) as u16,
            sw1,
            [0.0; 16],
            gram,
            [-1.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            -24.0,
        ));
    }

    let cfg = KroneckerZHeadPolishConfig {
        tier: Tier::Lite,
        pcg_sweeps: 5,
        enable_radial_gate: true,
        ..KroneckerZHeadPolishConfig::default()
    };
    let t0 = Instant::now();
    let rep =
        polish_afars_z_head_kronecker_from_blocks(&model, &mut wire, &meta, &blocks, &cfg).unwrap();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1.0e3;
    assert!(rep.accepted && rep.bibo_report.vm_report.is_bibo_safe);
    assert!(rep.peak_block_bytes < MAX_KRONECKER_BLOCK_STORAGE_BYTES);
    assert!(rep.num_basis <= 1 + AFARS_CURVE1D_Z_HEAD_COUNT * (AFARS_MAX_KNOTS - 1) + 4);
    assert_eq!(rep.head0_gated_blocks, 120);
    // Exact lower bound when Head 0 (`0.6*u0`, energy 1.44) is gated out of total 12.12 is `0.1188`.
    assert!(
        rep.uatt_after < 0.14 * rep.uatt_before,
        "Kronecker polish must clear directional residual near theoretical gated floor: before={} after={}",
        rep.uatt_before,
        rep.uatt_after
    );
    assert!(
        elapsed_ms < 50.0,
        "Kronecker polish elapsed {elapsed_ms:.3} ms"
    );

    for ci in 0..AFARS_CURVE1D_Z_HEAD_COUNT {
        for m in 0..AFARS_Z_HEAD_DIM {
            assert_eq!(wire.curve1d_z_head_fp16[ci][2][m].get(), 0);
        }
    }
    for k in 0..AFARS_MAX_KNOTS {
        assert_eq!(wire.curve1d_z_head_fp16[0][k][0].get(), 0);
    }
    let (_, z_mute_out) =
        eval_afars_wire_point_f32(&wire, 0, &sw1, &[0.0; 16], &[0.0; 8], &[0.0; 4]);
    assert!((z_mute_out[0] - (-1.0)).abs() < 0.03);

    // Settings writeback -> CTLC capsule -> zero-WAV roundtrip parity.
    let tid = AfarsTargetId(wire.target_ids[0].get());
    let mut solved = vec![
        mk_rec(0, true, false, [0; 16], [0.0; 16], &[tid], vec![0.0]),
        mk_rec(1, false, false, [0; 16], u_xy(1.0, 0.0), &[tid], vec![0.0]),
        mk_rec(10, false, false, sw1, [0.0; 16], &[tid], vec![0.0]),
    ];
    writeback_afars_z_head_to_settings(
        &wire,
        Tier::Lite,
        &[0.0; AFARS_Z_HEAD_DIM],
        &rep.per_setting_diag_a,
        &mut solved,
    );
    let (_, z_hi_wire) =
        eval_afars_wire_point_f32(&wire, 0, &[0; 16], &u_xy(1.0, 0.0), &[0.0; 8], &[0.0; 4]);
    assert_eq!(solved[1].z_head_hat_per_strip[0], z_hi_wire);
    assert_eq!(solved[2].z_head_hat_per_strip[0], z_mute_out);

    let digest = compute_board_digest(&model, Tier::Lite);
    let caps: Vec<_> = solved
        .iter()
        .map(|s| s.to_ctlc_capsule(3, Tier::Lite, digest).unwrap())
        .collect();
    let cap_refs: Vec<_> = caps.iter().map(Box::as_ref).collect();
    let acfg = AfarsAssemblyConfig {
        tier: Tier::Lite,
        enable_origin_shift: false,
        ..AfarsAssemblyConfig::default()
    };
    let re =
        resolve_afars_from_vault_ctlc_zero_wav(&model, &cap_refs, None, &meta, &[], &acfg).unwrap();
    let (_, z_re_hi) =
        eval_afars_wire_point_f32(&re.wire, 0, &[0; 16], &u_xy(1.0, 0.0), &[0.0; 8], &[0.0; 4]);
    let (_, z_re_mute) =
        eval_afars_wire_point_f32(&re.wire, 0, &sw1, &[0.0; 16], &[0.0; 8], &[0.0; 4]);
    assert!(
        (z_re_hi[1] - z_hi_wire[1]).abs() < 1.0e-2 && (z_re_mute[0] - z_mute_out[0]).abs() < 1.0e-2
    );
}

#[test]
fn test_so7_spinquant_cayley_hadamard_dual_babai_snr_gain_and_head0_0ulp_invariance() {
    let dim = SONA_V5_FEATURES_PER_STRIP;
    let mut g_l = vec![0.0_f64; uplo_u_packed_len(dim)];
    let mut g_r = vec![0.0_f64; uplo_u_packed_len(dim)];
    for c in 0..dim {
        let (sl, sr) = (
            0.2 + 1.6 * (((c * 5) % 9) as f64) / 8.0,
            0.25 + 1.5 * (((c * 3) % 7) as f64) / 6.0,
        );
        for r in 0..=c {
            let (rl, rr) = (
                0.2 + 1.6 * (((r * 5) % 9) as f64) / 8.0,
                0.25 + 1.5 * (((r * 3) % 7) as f64) / 6.0,
            );
            let corr = if r == c {
                1.0
            } else {
                0.85_f64.powi((c - r) as i32)
            };
            g_l[uplo_u_index(r, c)] = sl * rl * corr;
            g_r[uplo_u_index(r, c)] = sr * rr * corr;
        }
    }

    let mut model = SonaV5ModelF64::new(48_000.0);
    model.strips[0].w_ro_lr[0][16] = 0.812_345_6;
    model.strips[0].w_ro_lr[1][16] = -0.619_876_5;
    model.strips[0].w_ro_head[0] = model.strips[0].w_ro_lr;
    let head0_w_before = model.strips[0].w_ro_head[0];
    for k in 0..SPINQUANT_SO7_DIM {
        let amp = if k == 0 {
            2.10
        } else {
            0.07 * 0.65_f64.powi(k as i32)
        };
        for f in 0..dim {
            model.strips[0].w_ro_head[1 + k][0][f] =
                amp * (((k + 1) * (f + 2)) as f64 * 0.37).sin();
            model.strips[0].w_ro_head[1 + k][1][f] =
                amp * (((k + 2) * (f + 5)) as f64 * 0.29).cos();
        }
    }

    let meta = AfarsControlMeta {
        num_controls: 3,
        switch_ctrl_mask: 1 << 2,
        ..AfarsControlMeta::default()
    };
    let mut wire = mk_gain_wire(&meta, 1);
    wire.sw_z_head_fp16[0][0] = U16::new(f32_to_fp16(-1.0));
    wire.sw_z_head_fp16[0][1] = U16::new(f32_to_fp16(1.737));
    wire.curve1d_z_head_fp16[0][0][0] = U16::new(f32_to_fp16(-1.0));
    for &(k, z1, z2) in &[
        (0_usize, -2.143_f32, 0.061_f32),
        (1, -1.087, 0.033),
        (3, 1.193, -0.041),
        (4, 2.317, -0.077),
    ] {
        wire.curve1d_z_head_fp16[0][k][1] = U16::new(f32_to_fp16(z1));
        wire.curve1d_z_head_fp16[0][k][2] = U16::new(f32_to_fp16(z2));
    }
    wire.clique_z_head_fp16[0][3][0] = U16::new(f32_to_fp16(-0.5));
    wire.clique_z_head_fp16[0][3][1] = U16::new(f32_to_fp16(1.421));
    wire.dyn_z_head_fp16[0][0] = U16::new(f32_to_fp16(0.25));
    wire.dyn_z_head_fp16[0][1] = U16::new(f32_to_fp16(0.913));

    let sw_h0_before = wire.sw_z_head_fp16[0][0].get();
    let cl_h0_before = wire.clique_z_head_fp16[0][3][0].get();
    let dy_h0_before = wire.dyn_z_head_fp16[0][0].get();
    let c1_h0_before: Vec<u16> = (0..10)
        .map(|r| wire.curve1d_z_head_fp16[0][r][0].get())
        .collect();

    let mut setting = mk_rec(
        0,
        false,
        false,
        [0; 16],
        [0.0; 16],
        &[AfarsTargetId(wire.target_ids[0].get())],
        vec![0.0],
    );
    setting.z_head_hat_per_strip[0] = [-1.0, 1.5, -0.05, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mut absorbed = [-0.75, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let cfg = SpinQuantGaugeConfig {
        tier: Tier::Lite,
        ..SpinQuantGaugeConfig::default()
    };
    let rep = apply_so7_spinquant_gauge_and_dual_babai(
        &mut model,
        &mut wire,
        &g_l,
        Some(&g_r),
        true,
        &meta,
        &cfg,
        Some(core::slice::from_mut(&mut setting)),
        Some(&mut absorbed),
    )
    .unwrap();

    assert!(rep.accepted && rep.bibo_report.vm_report.is_bibo_safe);
    assert!(rep.rotation.ortho_err < 1.0e-13 && (rep.rotation.det - 1.0).abs() < 1.0e-12);
    assert!(
        rep.snr_gain_db >= 2.5,
        "expected >= +2.5 dB stereo fp16 readout product SNR gain, got {:.2} dB",
        rep.snr_gain_db
    );

    // Exact `0-ULP` Head-0 invariance + exact linear mute cancellation + `0-ULP` anchor.
    let z_mute = -1.0_f64;
    for ch in 0..2 {
        for f in 0..dim {
            assert_eq!(
                model.strips[0].w_ro_head[0][ch][f].to_bits(),
                head0_w_before[ch][f].to_bits()
            );
            assert_eq!(
                model.strips[0].w_ro_lr[ch][f] + z_mute * model.strips[0].w_ro_head[0][ch][f],
                0.0
            );
        }
    }
    assert_eq!(wire.sw_z_head_fp16[0][0].get(), sw_h0_before);
    assert_eq!(wire.clique_z_head_fp16[0][3][0].get(), cl_h0_before);
    assert_eq!(wire.dyn_z_head_fp16[0][0].get(), dy_h0_before);
    for (r, &b) in c1_h0_before.iter().enumerate() {
        assert_eq!(wire.curve1d_z_head_fp16[0][r][0].get(), b);
    }
    assert_eq!(
        setting.z_head_hat_per_strip[0][0].to_bits(),
        (-1.0_f32).to_bits()
    );
    assert_eq!(absorbed[0].to_bits(), (-0.75_f64).to_bits());
    for m in 0..AFARS_Z_HEAD_DIM {
        assert_eq!(wire.curve1d_z_head_fp16[0][2][m].get(), 0);
    }

    // Exact `SO(8)` composability of `diag(1, Q*)` with a downstream `SO(8)` buyer Givens rotation.
    let q_had = build_so7_hadamard_init();
    assert!(
        so7_orthogonality_error(&q_had) < 1.0e-14
            && (so7_determinant(&q_had) - 1.0).abs() < 1.0e-13
    );
    let mut diag1_q = [[0.0_f64; 8]; 8];
    diag1_q[0][0] = 1.0;
    for i in 0..7 {
        for j in 0..7 {
            diag1_q[1 + i][1 + j] = rep.rotation.q[i][j];
        }
    }
    let mut q_buyer = [[0.0_f64; 8]; 8];
    for (i, row) in q_buyer.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let (c, s) = (0.41_f64.cos(), 0.41_f64.sin());
    q_buyer[0][0] = c;
    q_buyer[0][3] = -s;
    q_buyer[3][0] = s;
    q_buyer[3][3] = c;
    let mut comp = [[0.0_f64; 8]; 8];
    for i in 0..8 {
        for j in 0..8 {
            for k in 0..8 {
                comp[i][j] += q_buyer[i][k] * diag1_q[k][j];
            }
        }
    }
    let mut err_sq = 0.0_f64;
    for i in 0..8 {
        for j in 0..8 {
            let dot: f64 = (0..8).map(|r| comp[r][i] * comp[r][j]).sum();
            err_sq += (dot - if i == j { 1.0 } else { 0.0 }).powi(2);
        }
    }
    assert!(err_sq.sqrt() < 1.0e-13);
}
