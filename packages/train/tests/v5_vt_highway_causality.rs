#![forbid(unsafe_code)]
//! Tier-causal `v_T -> Strip` Strip-Highway return verification with a live `Op-T` export path.
//!
//! The scenario opens the `Op-T` crossbar gain (`crossbar_op_gains[1] > 0`), exports `v_T` from
//! `Quad 2` only, lets only the `Pro`-exclusive strips (`2..4`) read `v_T`, and couples `Quad 2`
//! back onto `Quad 0` / `Quad 1` through non-zero `m_series` and `alpha_sum_fb` so the backward
//! transitive `quad_vt_causal_mask` pulls the lower quads into the decimated `v_T` prefix
//! (`ref[train.pipeline.isomorphism-parity]`). It verifies `SonaV5ModelF64 <-> SonaVm` forward
//! parity on `Pro` and `Ultra`, proves every coupling term changes the output, and checks central
//! FD (`rel_err < 1e-6`) with non-vanishing analytic gradients for `w_vt_*`, `m_series`,
//! `alpha_sum_fb`, the `Op-T` crossbar gain, and the `Quad 2` `v_T` export weights.

use dnam_train::{
    SonaV5EvalConfig, SonaV5ModelF64, SparseErTapF64, encode_v5_model_to_dnam_bin,
    eval_v5_model_chunked_bptt, eval_v5_model_forward,
};
use dnam_vm::bin::DNBN_FLAG_STEREO_OUT;
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

/// `Quad` index that exports `v_T` back into the strips.
const VT_EXPORT_QUAD: usize = 2;
/// `Pro`-exclusive strip range (`tier_strip_range_by_idx(2)`) reading `v_T`.
const VT_READER_STRIPS: core::ops::Range<usize> = 2..4;
/// Lower-triangular `m_series` storage slots coupling `Quad 2 <- Quad 0` and `Quad 2 <- Quad 1`.
const M_SERIES_Q2_FROM_Q0: usize = 1;
/// See [`M_SERIES_Q2_FROM_Q0`].
const M_SERIES_Q2_FROM_Q1: usize = 2;
/// Opened `Op-T` crossbar gain (`crossbar_op_gains[1]`, open interval `(0, 4)`).
const OP_T_CROSSBAR_GAIN: f64 = 0.5;
/// Analytic-gradient magnitude floor proving each FD coordinate is live (not trivially `0 == 0`).
const LIVE_GRAD_FLOOR: f64 = 1.0e-6;
/// Minimum peak output deviation proving a coupling term reaches the stereo output.
const LIVE_OUTPUT_FLOOR: f64 = 1.0e-5;

fn build_vt_highway_model() -> SonaV5ModelF64 {
    let mut m = SonaV5ModelF64::new(48_000.0);
    m.oversample_factor = 2;
    m.header_flags = DNBN_FLAG_STEREO_OUT;
    m.tier_gain_trim = [0.95, 1.02, 0.98, 1.05];
    m.g_di_lr = [0.18, -0.14];

    for s in 0..8 {
        let sf = (s as f64) + 1.0;
        let st = &mut m.strips[s];
        st.w_in_mid = [0.45, -0.30, 0.22, 0.35];
        st.w_in_side = [0.15, 0.25, -0.20, 0.12];
        if s >= 1 {
            st.w_hwy_mid = [0.35, -0.22, 0.18, 0.25];
            st.w_hwy_side = [0.14, 0.18, -0.15, 0.10];
        }
        if VT_READER_STRIPS.contains(&s) {
            st.w_vt_mid = [0.42, -0.31, 0.27, 0.36];
            st.w_vt_side = [0.21, 0.24, -0.18, 0.16];
        }
        for (l_idx, stage) in st.stages_l.iter_mut().enumerate() {
            let lf = l_idx as f64;
            stage.log2_fc_hz = [
                7.2 + 0.18 * lf,
                9.1 + 0.14 * lf,
                10.8 + 0.09 * lf,
                12.1 - 0.08 * lf,
            ];
            stage.k = [0.55, 0.80, 1.15, 0.65];
            stage.c_lp = [0.55, 0.45, 0.35, 0.50];
            stage.c_bp = [0.25, -0.20, 0.30, -0.15];
            stage.c_u = [0.20, 0.30, 0.15, 0.25];
        }
        for (m_idx, stage) in st.stages_m.iter_mut().enumerate() {
            stage.cols = [
                [0.85, 0.12, -0.08, 0.05],
                [-0.10, 0.80, 0.14, -0.06],
                [0.07, -0.11, 0.82, 0.09],
                [-0.05, 0.08, -0.12, 0.88],
            ];
            stage.ms_couple = 0.20 + 0.04 * (m_idx as f64);
        }
        for stage in &mut st.stages_s {
            stage.drive = [1.8, 2.4, 1.2, 1.6];
            stage.g_even = [0.18, -0.14, 0.22, -0.12];
            stage.wf_mix = [0.35, 0.25, 0.45, 0.15];
            stage.lin_mix = [0.20, 0.30, 0.15, 0.25];
        }
        let inv = 0.25 / sf;
        for f in 0..28 {
            st.w_ro_lr[0][f] = inv * (((f as f64) * 0.37 + sf).sin());
            st.w_ro_lr[1][f] = inv * (((f as f64) * 0.53 - sf).cos());
        }
    }

    for (e, tap) in m.t_reflections.iter_mut().enumerate() {
        *tap = SparseErTapF64 {
            delay_samples_48k: 6.375 + 3.25 * (e as f64),
            gain_l: 0.014 * ((e as f64) * 0.5).cos(),
            gain_r: -0.012 * ((e as f64) * 0.7).sin(),
            damp_log2_fc_hz: 11.4,
        };
    }

    m.pooled_p.crossbar_op_gains = [0.0, OP_T_CROSSBAR_GAIN];
    m.temporal_route.quad_uin_send = 0.35;
    for (q, quad) in m.transport_quads.iter_mut().enumerate() {
        let qf = q as f64;
        quad.delay_samples = [46.25 + 3.0 * qf, 54.5 + 2.0 * qf, 62.75 + qf, 71.0];
        quad.g_loop = 0.36;
        quad.damp_pole = 0.35;
        quad.input_gains = [0.22, -0.18, 0.15, 0.12];
        quad.wet_tap_l = [0.25, -0.12, 0.18, 0.08];
        quad.wet_tap_r = [-0.10, 0.24, -0.14, 0.16];
        quad.fb_psi = 0.25;
        quad.scat_psi = 0.18;
        quad.ext_f32 = true;
    }
    let q2 = &mut m.transport_quads[VT_EXPORT_QUAD];
    q2.m_series[M_SERIES_Q2_FROM_Q0] = 0.30;
    q2.m_series[M_SERIES_Q2_FROM_Q1] = -0.25;
    q2.alpha_sum_fb = 0.20;
    m.temporal_route.opt_to_lr[VT_EXPORT_QUAD * 4] = [0.38, -0.26];
    m.temporal_route.opt_to_lr[VT_EXPORT_QUAD * 4 + 1] = [-0.21, 0.33];
    m
}

fn gen_stereo_excitation(n: usize) -> (Vec<f64>, Vec<f64>) {
    let l = (0..n)
        .map(|t| {
            let tf = t as f64;
            0.45 * (tf * 0.11).sin() + 0.25 * (tf * 0.29 + 0.4).cos()
        })
        .collect();
    let r = (0..n)
        .map(|t| {
            let tf = t as f64;
            0.40 * (tf * 0.17 + 0.7).cos() - 0.22 * (tf * 0.31).sin()
        })
        .collect();
    (l, r)
}

fn eval_cfg(tier: Tier, chunk_frames: usize) -> SonaV5EvalConfig {
    SonaV5EvalConfig {
        tier,
        sample_rate_hz: 48_000.0,
        oversample_factor: 2,
        chunk_frames,
        allow_mono_4lane: false,
        ..SonaV5EvalConfig::default()
    }
}

fn peak_output_deviation(
    a: &SonaV5ModelF64,
    b: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    cfg: &SonaV5EvalConfig,
) -> f64 {
    let fa = eval_v5_model_forward(a, in_l, in_r, cfg).expect("forward a");
    let fb = eval_v5_model_forward(b, in_l, in_r, cfg).expect("forward b");
    (0..in_l.len())
        .map(|t| {
            (fa.out_l[t] - fb.out_l[t])
                .abs()
                .max((fa.out_r[t] - fb.out_r[t]).abs())
        })
        .fold(0.0_f64, f64::max)
}

#[test]
fn test_vt_highway_quad2_export_transitive_coupling_vm_parity_pro_and_ultra() {
    let n = 256_usize;
    let (in_l, in_r) = gen_stereo_excitation(n);
    let in_l_f32: Vec<f32> = in_l.iter().map(|&v| v as f32).collect();
    let in_r_f32: Vec<f32> = in_r.iter().map(|&v| v as f32).collect();
    let mut model = build_vt_highway_model();
    model.snap_to_v5_wire_precision();

    for tier in [Tier::Pro, Tier::Ultra] {
        let cfg = eval_cfg(tier, n);

        // Every coupling term must reach the output, otherwise the parity check is vacuous.
        let mut no_vt = model.clone();
        for s in VT_READER_STRIPS {
            no_vt.strips[s].w_vt_mid = [0.0; 4];
            no_vt.strips[s].w_vt_side = [0.0; 4];
        }
        let mut no_series = model.clone();
        no_series.transport_quads[VT_EXPORT_QUAD].m_series = [0.0; 6];
        let mut no_sum_fb = model.clone();
        no_sum_fb.transport_quads[VT_EXPORT_QUAD].alpha_sum_fb = 0.0;
        for (label, ablated) in [
            ("w_vt", &no_vt),
            ("m_series", &no_series),
            ("alpha_sum_fb", &no_sum_fb),
        ] {
            let dev = peak_output_deviation(&model, ablated, &in_l, &in_r, &cfg);
            assert!(
                dev > LIVE_OUTPUT_FLOOR,
                "{tier:?}: ablating {label} left the output unchanged (peak dev={dev:.3e})"
            );
        }

        let bin = encode_v5_model_to_dnam_bin(&model, tier).expect("encode dnam-bin");
        let mut vm =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, tier, 48_000.0).expect("vm");
        let mut vm_l = vec![0.0_f32; n];
        let mut vm_r = vec![0.0_f32; n];
        vm.process_block(&in_l_f32, &in_r_f32, &mut vm_l, &mut vm_r)
            .expect("vm block");

        let fwd = eval_v5_model_forward(&model, &in_l, &in_r, &cfg).expect("fwd");
        let mut max_diff = 0.0_f64;
        let mut peak = 0.0_f64;
        for t in 0..n {
            max_diff = max_diff
                .max((fwd.out_l[t] - f64::from(vm_l[t])).abs())
                .max((fwd.out_r[t] - f64::from(vm_r[t])).abs());
            peak = peak.max(fwd.out_l[t].abs()).max(fwd.out_r[t].abs());
        }
        assert!(peak > 1.0e-2, "{tier:?} produced silent output");
        assert!(
            max_diff < 5.0e-3,
            "v_T Strip-Highway SonaV5ModelF64 <-> SonaVm mismatch at {tier:?}: max_diff={max_diff}"
        );
    }
}

#[test]
fn test_vt_highway_central_fd_live_vt_m_series_and_alpha_sum_fb_rel_err_below_1e6() {
    let n = 192_usize;
    let (in_l, in_r) = gen_stereo_excitation(n);
    let adj_l: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.13).cos()).collect();
    let adj_r: Vec<f64> = (0..n).map(|t| -0.8 * ((t as f64) * 0.19).sin()).collect();
    let model = build_vt_highway_model();
    let cfg = eval_cfg(Tier::Pro, 64);

    let bptt =
        eval_v5_model_chunked_bptt(&model, &in_l, &in_r, &adj_l, &adj_r, &cfg).expect("bptt");
    assert_eq!(bptt.num_chunks, 3);
    let g = &bptt.grads;

    let eval_obj = |m: &SonaV5ModelF64| -> f64 {
        let out = eval_v5_model_forward(m, &in_l, &in_r, &cfg).expect("fd fwd");
        (0..n)
            .map(|t| out.out_l[t] * adj_l[t] + out.out_r[t] * adj_r[t])
            .sum()
    };
    let eps = 1.0e-5_f64;
    let check_fd = |name: &str, ana: f64, mutate: &dyn Fn(&mut SonaV5ModelF64, f64)| {
        let mut mp = model.clone();
        mutate(&mut mp, eps);
        let mut mm = model.clone();
        mutate(&mut mm, -eps);
        let fd = (eval_obj(&mp) - eval_obj(&mm)) / (2.0 * eps);
        let scale = ana.abs().max(fd.abs()).max(1.0e-3);
        let rel = (ana - fd).abs() / scale;
        assert!(
            ana.abs() > LIVE_GRAD_FLOOR,
            "{name}: analytic gradient {ana:.3e} is not live (fd={fd:.3e})"
        );
        assert!(
            rel < 1.0e-6,
            "central-FD failed for {name}: ana={ana:.12e} fd={fd:.12e} rel={rel:.3e}"
        );
    };

    let q = VT_EXPORT_QUAD;
    check_fd("s2.w_vt_mid[0]", g.strips[2].w_vt_mid[0], &|m, d| {
        m.strips[2].w_vt_mid[0] += d
    });
    check_fd("s3.w_vt_side[1]", g.strips[3].w_vt_side[1], &|m, d| {
        m.strips[3].w_vt_side[1] += d
    });
    check_fd(
        "q2.m_series[q0]",
        g.transport_quads[q].d_m_series[M_SERIES_Q2_FROM_Q0],
        &|m, d| m.transport_quads[q].m_series[M_SERIES_Q2_FROM_Q0] += d,
    );
    check_fd(
        "q2.m_series[q1]",
        g.transport_quads[q].d_m_series[M_SERIES_Q2_FROM_Q1],
        &|m, d| m.transport_quads[q].m_series[M_SERIES_Q2_FROM_Q1] += d,
    );
    check_fd(
        "q2.alpha_sum_fb",
        g.transport_quads[q].d_alpha_sum_fb,
        &|m, d| m.transport_quads[q].alpha_sum_fb += d,
    );
    check_fd("op_t_crossbar_gain", g.d_op_t_gain, &|m, d| {
        m.pooled_p.crossbar_op_gains[1] += d
    });
    check_fd("opt_to_lr[q2.0][0]", g.d_opt_to_lr[q * 4][0], &|m, d| {
        m.temporal_route.opt_to_lr[q * 4][0] += d
    });
    check_fd(
        "opt_to_lr[q2.1][1]",
        g.d_opt_to_lr[q * 4 + 1][1],
        &|m, d| m.temporal_route.opt_to_lr[q * 4 + 1][1] += d,
    );
}
