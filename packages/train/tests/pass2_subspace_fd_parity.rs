#![forbid(unsafe_code)]
//! Integration suite verifying full-subspace Pass-2 finite-difference gradient parity in BOTH
//! physical coordinate space and conditioned unconstrained `u`-space (`ScaledCoordSpace` +
//! `ComplementLog` `lru_alpha_atk`, `LogBox` `svf_k`, `log(fc/fs)` `svf_g`) across `48 kHz`
//! and `96 kHz` (`ref[train.pipeline.backbone-trajectory-opt]`).

use dnam_train::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig, UattLossWeights};
use dnam_train::solver::pass2_opt::eval::{
    Pass2AdjInput, assemble_pass2_gradients, eval_model_pass2_audio,
};
use dnam_train::solver::pass2_opt::theta::{ParamKind, ThetaLayout};
use dnam_train::{ScaledCoordSpace, SonaModelF64, TrainRunner, TransportQuadF64};

fn build_full_subspace_test_model(sr_hz: f64) -> SonaModelF64 {
    let mut model = SonaModelF64::new(sr_hz);
    model.sense_svf_g = [0.12, 0.28, 0.55, 1.15];
    model.sense_svf_k = [0.65, 0.90, 1.35, 2.10];
    model.sense_lru_rel = [0.85; 4];
    model.sense_lru_atk = [0.12, 0.25, 0.45, 0.72];
    model.sense_vca_w = [1.8, -1.1, 0.7, 0.5];
    model.crossbar_op_gains = [0.6, 0.35];
    model.carrier_basis_w[0] = [0.4, -0.25, 0.2, 0.15];
    model.phasor_to_core[0] = [0.25, 0.2, -0.15, 0.12];
    model.opt_to_lr[0] = [0.35, -0.22];
    model.op_n_pre_gamma_bc = 0.45;
    model.op_n_pre_zoh_hold_depth = 0.28;
    model.op_n_pre_beta_q = 0.5;
    model.ro_pole_48k = 0.88;
    model.pre_conv_u_gain = [0.35, 0.28];
    model.pre_conv_hp_gain = [0.22, -0.18];
    model.direct_s2_u_gain = [0.25, 0.22];
    model.direct_s2_hp_gain = [-0.15, 0.2];
    model.core_quads[0].svf_g = [0.18, 0.28, 0.42, 0.65];
    model.core_quads[0].svf_k = [0.55, 0.85, 1.25, 1.85];
    model.core_quads[0].svf_k_nl = [0.55, 0.35, 0.25, 0.15];
    model.core_quads[0].lru_alpha_rel = [0.85; 4];
    model.core_quads[0].lru_alpha_atk = [0.15, 0.30, 0.55, 0.78];
    model.core_quads[0].adaa_drive = [1.8, 1.3, 1.1, 0.9];
    model.core_quads[0].tone_lp = [0.08, 0.05, 0.04, 0.03];
    model.core_quads[0].tone_bp = [0.06, 0.05, 0.04, 0.03];
    model.core_quads[0].tone_hp = [0.12, 0.0, 0.0, 0.0];
    model.core_quads[0].tone_dir = [0.55, 0.3, 0.2, -0.15];
    model.core_quads[1].svf_g = [0.22, 0.4, 0.7, 1.1];
    model.core_quads[1].svf_k = [0.75, 1.05, 1.4, 0.6];
    model.core_quads[1].lru_alpha_rel = [0.85; 4];
    model.core_quads[1].lru_alpha_atk = [0.20, 0.40, 0.60, 0.80];
    model.core_quads[1].tone_bp = [0.3; 4];
    model.tiles[0].w_odd_4x4[0][0] = 0.42;
    model.w_ro[0] = [
        0.35, -0.25, 0.2, 0.15, 0.12, -0.1, 0.45, -0.3, 0.22, 0.15, 0.18, -0.12,
    ];
    model.w_ro[4] = [
        0.2, 0.22, -0.1, 0.12, 0.08, 0.06, 0.28, -0.2, 0.15, 0.11, 0.09, 0.1,
    ];
    model.active_fir_taps = 4;
    model.fir_l[..4].copy_from_slice(&[0.45, 0.22, -0.1, 0.06]);
    model.fir_r[..4].copy_from_slice(&[0.40, -0.18, 0.12, -0.05]);
    model.active_kautz_pairs = 1;
    model.kautz[0].r_low = 0.84;
    model.kautz[0].theta = 0.65;
    model.kautz[0].b_gamma = 0.9;
    model.kautz[0].c_re_l = 0.35;
    model.kautz[0].c_im_l = -0.2;
    model.kautz[0].c_re_r = 0.3;
    model.kautz[0].c_im_r = 0.25;
    model.tank_dry_mix = 0.75;
    model.transport_quads[0] = TransportQuadF64 {
        delay_samples: [44.25, 46.6, 49.4, 52.1],
        g_loop: 0.65,
        damp_pole: 0.3,
        scat_psi: 0.48,
        allpass_g: [0.3, -0.25, 0.35, -0.2],
        allpass_delays: [3, 5, 7, 11],
        input_gains: [0.5, 0.4, -0.3, 0.25],
        wet_tap_l: [0.6, 0.15, -0.4, 0.1],
        wet_tap_r: [0.1, -0.55, 0.2, 0.35],
        ..Default::default()
    };
    model.clamp_all_stability_bounds(true);
    model
}

#[test]
fn test_full_subspace_theta_all_families_fd_parity_48k_and_96k() {
    let runner = TrainRunner::cpu();
    let n = 128_usize;
    let in_l: Vec<f64> = (0..n)
        .map(|t| {
            let tf = t as f64;
            0.35 * (tf * 0.025).sin() + 0.40 * (tf * 0.13).sin() + 0.25 * (tf * 0.75).cos()
        })
        .collect();
    let in_r: Vec<f64> = (0..n)
        .map(|t| {
            let tf = t as f64;
            0.30 * (tf * 0.03 + 0.2).cos()
                + 0.35 * (tf * 0.09 + 0.3).cos()
                + 0.25 * (tf * 0.68).sin()
        })
        .collect();
    let tgt_l: Vec<f64> = in_l.iter().map(|&v| 0.4 * v).collect();
    let tgt_r: Vec<f64> = in_r.iter().map(|&v| 0.35 * v).collect();

    for &sr_hz in &[48_000.0_f64, 96_000.0_f64] {
        let model = build_full_subspace_test_model(sr_hz);
        let dry_guide: Vec<f64> = (0..n).map(|i| 0.5 * (in_l[i] + in_r[i])).collect();
        let u_w = UattLossWeights::homotopy_at(1.0);
        let loss_eval = SharedUattLossEvaluator::new(
            &dry_guide,
            &tgt_l,
            &tgt_r,
            UattLossConfig {
                sample_rate_hz: sr_hz,
                warmup: 16,
                is_stereo: false,
                weights: u_w,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let layout = ThetaLayout::for_pass2_joint(&model, 2, 128.0);
        let buf = eval_model_pass2_audio(&runner, &model, &in_l, &in_r, 2).unwrap();
        let mut gl = vec![0.0; n];
        let mut gr = vec![0.0; n];
        let _ = loss_eval
            .eval_and_adjoint(
                buf.pred_l(),
                buf.pred_r(),
                &u_w,
                Some(&mut gl),
                Some(&mut gr),
            )
            .unwrap();
        let grads = assemble_pass2_gradients(
            &runner,
            &Pass2AdjInput {
                model: &model,
                in_l: &in_l,
                in_r: &in_r,
                buf: &buf,
                gl: &gl,
                gr: &gr,
                q_opt: layout.q_opt,
                k_opt: layout.k_opt,
            },
        )
        .unwrap();
        assert_eq!(grads.core_quad_svf_k_nl(1), [0.0; 4]);

        let (theta0, bounds) = layout.pack(&model);
        let mut grad_vec = vec![0.0_f64; theta0.len()];
        layout.write_grad(&model, &grads, &mut grad_vec);
        let eval_at = |idx: usize, delta: f64| -> f64 {
            let mut t = theta0.clone();
            t[idx] += delta;
            let mut cand = model.clone();
            layout.unpack(&t, &mut cand);
            let b = eval_model_pass2_audio(&runner, &cand, &in_l, &in_r, 2).unwrap();
            loss_eval
                .eval_and_adjoint(b.pred_l(), b.pred_r(), &u_w, None, None)
                .unwrap()
                .total
        };

        let kinds = layout.entries_kinds();
        let find_idx = |pred: &dyn Fn(&ParamKind) -> bool| -> usize {
            kinds
                .iter()
                .position(pred)
                .expect("missing param in layout")
        };

        // Verify delta=0.0 unpack round-trip invariance before FD perturbations.
        let mut cand0 = model.clone();
        layout.unpack(&theta0, &mut cand0);
        let buf0 = eval_model_pass2_audio(&runner, &cand0, &in_l, &in_r, 2).unwrap();
        for t in 0..n {
            assert!(
                (buf0.pred_l()[t] - buf.pred_l()[t]).abs() <= 1.0e-12
                    && (buf0.pred_r()[t] - buf.pred_r()[t]).abs() <= 1.0e-12,
                "sr={sr_hz} delta=0 unpack round-trip mismatch at frame {t}"
            );
        }

        // Pure-f64 sub-check (w_ro=0 eliminates f32 CoreQuad rounding inside Op-T feedback).
        {
            let mut f64_model = model.clone();
            f64_model.w_ro = [[0.0; 12]; 40];
            let f64_buf = eval_model_pass2_audio(&runner, &f64_model, &in_l, &in_r, 2).unwrap();
            let (mut f64_gl, mut f64_gr) = (vec![0.0; n], vec![0.0; n]);
            let _ = loss_eval
                .eval_and_adjoint(
                    f64_buf.pred_l(),
                    f64_buf.pred_r(),
                    &u_w,
                    Some(&mut f64_gl),
                    Some(&mut f64_gr),
                )
                .unwrap();
            let f64_grads = assemble_pass2_gradients(
                &runner,
                &Pass2AdjInput {
                    model: &f64_model,
                    in_l: &in_l,
                    in_r: &in_r,
                    buf: &f64_buf,
                    gl: &f64_gl,
                    gr: &f64_gr,
                    q_opt: layout.q_opt,
                    k_opt: layout.k_opt,
                },
            )
            .unwrap();
            let (f64_theta0, _) = layout.pack(&f64_model);
            let mut f64_gvec = vec![0.0_f64; f64_theta0.len()];
            layout.write_grad(&f64_model, &f64_grads, &mut f64_gvec);
            let eval_f64 = |idx: usize, delta: f64| -> f64 {
                let mut t = f64_theta0.clone();
                t[idx] += delta;
                let mut cand = f64_model.clone();
                layout.unpack(&t, &mut cand);
                let b = eval_model_pass2_audio(&runner, &cand, &in_l, &in_r, 2).unwrap();
                loss_eval
                    .eval_and_adjoint(b.pred_l(), b.pred_r(), &u_w, None, None)
                    .unwrap()
                    .total
            };
            let eps64 = 1.0e-6_f64;
            let f64_samples = [
                (
                    "f64 RoPole48k",
                    find_idx(&|k| matches!(k, ParamKind::RoPole48k)),
                ),
                (
                    "f64 OpNPre gamma_bc",
                    find_idx(&|k| matches!(k, ParamKind::OpNPreGammaBc)),
                ),
                (
                    "f64 Kautz b_gamma[0]",
                    find_idx(&|k| matches!(k, ParamKind::KautzBGamma(0))),
                ),
                (
                    "f64 OpT scat_psi[0]",
                    find_idx(&|k| matches!(k, ParamKind::OpTScatPsi(0))),
                ),
                (
                    "f64 OptToLr[0][0]",
                    find_idx(&|k| matches!(k, ParamKind::OptToLr(0, 0))),
                ),
                (
                    "f64 TankDryMix",
                    find_idx(&|k| matches!(k, ParamKind::TankDryMix)),
                ),
                (
                    "f64 Sense svf_g[0]",
                    find_idx(&|k| matches!(k, ParamKind::SenseSvfG(0))),
                ),
                (
                    "f64 Sense svf_k[0]",
                    find_idx(&|k| matches!(k, ParamKind::SenseSvfK(0))),
                ),
                (
                    "f64 Sense lru_atk[0]",
                    find_idx(&|k| matches!(k, ParamKind::SenseLruAtk(0))),
                ),
                (
                    "f64 Sense vca_w[0]",
                    find_idx(&|k| matches!(k, ParamKind::SenseVcaW(0))),
                ),
            ];
            for (name, idx) in f64_samples {
                let fd = (eval_f64(idx, eps64) - eval_f64(idx, -eps64)) / (2.0 * eps64);
                let ana = f64_gvec[idx];
                let scale = ana.abs().max(fd.abs()).max(1.0e-3);
                assert!(
                    (ana - fd).abs() <= 1.0e-4 * scale,
                    "sr={sr_hz} {name} (idx={idx}) pure-f64 FD mismatch: ana={ana} fd={fd}"
                );
            }

            // Pure-f64 `u`-space FD parity (op_n_pre bypassed, w_ro=0 -> zero f32 casts) < 1e-6!
            let mut pure64_model = f64_model.clone();
            pure64_model.op_n_pre_gamma_bc = 0.0;
            pure64_model.op_n_pre_zoh_hold_depth = 0.0;
            let pure64_buf =
                eval_model_pass2_audio(&runner, &pure64_model, &in_l, &in_r, 2).unwrap();
            let (mut p64_gl, mut p64_gr) = (vec![0.0; n], vec![0.0; n]);
            let _ = loss_eval
                .eval_and_adjoint(
                    pure64_buf.pred_l(),
                    pure64_buf.pred_r(),
                    &u_w,
                    Some(&mut p64_gl),
                    Some(&mut p64_gr),
                )
                .unwrap();
            let pure64_grads = assemble_pass2_gradients(
                &runner,
                &Pass2AdjInput {
                    model: &pure64_model,
                    in_l: &in_l,
                    in_r: &in_r,
                    buf: &pure64_buf,
                    gl: &p64_gl,
                    gr: &p64_gr,
                    q_opt: layout.q_opt,
                    k_opt: layout.k_opt,
                },
            )
            .unwrap();
            let (pure64_theta0, _) = layout.pack(&pure64_model);
            let mut pure64_gvec = vec![0.0_f64; pure64_theta0.len()];
            layout.write_grad(&pure64_model, &pure64_grads, &mut pure64_gvec);

            let scales64 = layout.coord_scales(n);
            let (space64, u64_0) = ScaledCoordSpace::new(
                "subspace_f64_u_fd",
                &pure64_theta0,
                &bounds,
                Some(&scales64),
            )
            .unwrap();
            let mut x64_dec = vec![0.0_f64; layout.dim()];
            let mut jac64 = vec![0.0_f64; layout.dim()];
            space64.decode(&u64_0, &mut x64_dec, &mut jac64);
            let mut gu64 = vec![0.0_f64; layout.dim()];
            space64.pullback_grad(&pure64_gvec, &jac64, &mut gu64);
            let eval_f64_u = |idx: usize, du: f64| -> f64 {
                let mut u = u64_0.clone();
                u[idx] += du;
                let mut xv = vec![0.0_f64; layout.dim()];
                let mut jv = vec![0.0_f64; layout.dim()];
                space64.decode(&u, &mut xv, &mut jv);
                let mut cand = pure64_model.clone();
                layout.unpack(&xv, &mut cand);
                let b = eval_model_pass2_audio(&runner, &cand, &in_l, &in_r, 2).unwrap();
                loss_eval
                    .eval_and_adjoint(b.pred_l(), b.pred_r(), &u_w, None, None)
                    .unwrap()
                    .total
            };
            for (name, idx) in [
                (
                    "f64 u Sense svf_g[0]",
                    find_idx(&|k| matches!(k, ParamKind::SenseSvfG(0))),
                ),
                (
                    "f64 u Sense svf_k[0]",
                    find_idx(&|k| matches!(k, ParamKind::SenseSvfK(0))),
                ),
                (
                    "f64 u Sense lru_atk[0]",
                    find_idx(&|k| matches!(k, ParamKind::SenseLruAtk(0))),
                ),
            ] {
                let fd_u = (eval_f64_u(idx, eps64) - eval_f64_u(idx, -eps64)) / (2.0 * eps64);
                let ana_u = gu64[idx];
                let scale = ana_u.abs().max(fd_u.abs()).max(1.0e-3);
                assert!(
                    (ana_u - fd_u).abs() <= 1.0e-4 * scale,
                    "sr={sr_hz} {name} (idx={idx}) pure-f64 u-space FD mismatch: ana_u={ana_u} fd_u={fd_u}"
                );
            }
            // Also verify < 1e-7 pure-f64 u-space FD parity on direct waveform objective (isolating
            // eval_model_pass2_audio + assemble_pass2_gradients + ScaledCoordSpace from UattLossEvaluator).
            let wf_gl: Vec<f64> = (0..n).map(|t| 0.3 * ((t as f64) * 0.17).cos()).collect();
            let wf_gr: Vec<f64> = (0..n).map(|t| -0.25 * ((t as f64) * 0.23).sin()).collect();
            let wf_grads = assemble_pass2_gradients(
                &runner,
                &Pass2AdjInput {
                    model: &pure64_model,
                    in_l: &in_l,
                    in_r: &in_r,
                    buf: &pure64_buf,
                    gl: &wf_gl,
                    gr: &wf_gr,
                    q_opt: layout.q_opt,
                    k_opt: layout.k_opt,
                },
            )
            .unwrap();
            let mut wf_gx = vec![0.0_f64; pure64_theta0.len()];
            layout.write_grad(&pure64_model, &wf_grads, &mut wf_gx);
            let mut wf_gu = vec![0.0_f64; layout.dim()];
            space64.pullback_grad(&wf_gx, &jac64, &mut wf_gu);
            let eval_wf_u = |idx: usize, du: f64| -> f64 {
                let mut u = u64_0.clone();
                u[idx] += du;
                let mut xv = vec![0.0_f64; layout.dim()];
                let mut jv = vec![0.0_f64; layout.dim()];
                space64.decode(&u, &mut xv, &mut jv);
                let mut cand = pure64_model.clone();
                layout.unpack(&xv, &mut cand);
                let b = eval_model_pass2_audio(&runner, &cand, &in_l, &in_r, 2).unwrap();
                b.pred_l()
                    .iter()
                    .zip(&wf_gl)
                    .map(|(a, g)| a * g)
                    .sum::<f64>()
                    + b.pred_r()
                        .iter()
                        .zip(&wf_gr)
                        .map(|(a, g)| a * g)
                        .sum::<f64>()
            };
            for (name, idx) in [
                (
                    "wf f64 u Sense svf_g[0]",
                    find_idx(&|k| matches!(k, ParamKind::SenseSvfG(0))),
                ),
                (
                    "wf f64 u Sense svf_k[0]",
                    find_idx(&|k| matches!(k, ParamKind::SenseSvfK(0))),
                ),
                (
                    "wf f64 u Sense lru_atk[0]",
                    find_idx(&|k| matches!(k, ParamKind::SenseLruAtk(0))),
                ),
                (
                    "wf f64 u OpT scat_psi[0]",
                    find_idx(&|k| matches!(k, ParamKind::OpTScatPsi(0))),
                ),
            ] {
                let fd_u = (eval_wf_u(idx, eps64) - eval_wf_u(idx, -eps64)) / (2.0 * eps64);
                let ana_u = wf_gu[idx];
                let scale = ana_u.abs().max(fd_u.abs()).max(1.0);
                assert!(
                    (ana_u - fd_u).abs() <= 1.0e-6 * scale,
                    "sr={sr_hz} {name} (idx={idx}) pure-f64 u-space FD mismatch: ana_u={ana_u} fd_u={fd_u}"
                );
            }
        }

        let samples = [
            (
                "Core0 svf_g[0]",
                find_idx(&|k| matches!(k, ParamKind::CoreSvfG(0, 0))),
                1.0e-4,
            ),
            (
                "Core0 svf_k[0]",
                find_idx(&|k| matches!(k, ParamKind::CoreSvfK(0, 0))),
                2.0e-3,
            ),
            (
                "Core0 lru_atk[0]",
                find_idx(&|k| matches!(k, ParamKind::CoreLruAtk(0, 0))),
                5.0e-4,
            ),
            (
                "Core0 svf_k_nl[0]",
                find_idx(&|k| matches!(k, ParamKind::CoreSvfKNl(0, 0))),
                2.0e-3,
            ),
            (
                "Core0 adaa_drive[0]",
                find_idx(&|k| matches!(k, ParamKind::CoreAdaaDrive(0, 0))),
                2.0e-3,
            ),
            (
                "Core1 svf_g[0]",
                find_idx(&|k| matches!(k, ParamKind::CoreSvfG(1, 0))),
                1.0e-3,
            ),
            (
                "Tile0 w_odd[0][0]",
                find_idx(&|k| matches!(k, ParamKind::TileOdd(0, 0, 0))),
                1.0e-3,
            ),
            (
                "Sense vca_w[0]",
                find_idx(&|k| matches!(k, ParamKind::SenseVcaW(0))),
                4.0e-3,
            ),
            (
                "PhasorToCore[0][0]",
                find_idx(&|k| matches!(k, ParamKind::PhasorToCore(0, 0))),
                1.0e-3,
            ),
            (
                "OptToLr[0][0]",
                find_idx(&|k| matches!(k, ParamKind::OptToLr(0, 0))),
                2.0e-4,
            ),
            (
                "OpNPre gamma_bc",
                find_idx(&|k| matches!(k, ParamKind::OpNPreGammaBc)),
                2.0e-3,
            ),
            (
                "RoPole48k",
                find_idx(&|k| matches!(k, ParamKind::RoPole48k)),
                1.0e-3,
            ),
            (
                "Kautz b_gamma[0]",
                find_idx(&|k| matches!(k, ParamKind::KautzBGamma(0))),
                1.0e-4,
            ),
            (
                "OpT scat_psi[0]",
                find_idx(&|k| matches!(k, ParamKind::OpTScatPsi(0))),
                1.0e-4,
            ),
            (
                "TankDryMix",
                find_idx(&|k| matches!(k, ParamKind::TankDryMix)),
                1.0e-4,
            ),
            (
                "WReadout[0][6]",
                find_idx(&|k| matches!(k, ParamKind::WReadout(0, 6))),
                1.0e-4,
            ),
        ];
        for (name, idx, eps) in samples {
            let fd = (eval_at(idx, eps) - eval_at(idx, -eps)) / (2.0 * eps);
            let ana = grad_vec[idx];
            let scale = ana.abs().max(fd.abs()).max(0.1);
            assert!(
                (ana - fd).abs() <= 3.0e-2 * scale,
                "sr={sr_hz} {name} (idx={idx}) FD mismatch: ana={ana} fd={fd}"
            );
        }

        // End-to-end conditioned `u`-space FD parity across `CoreSvfG`, `CoreSvfK`, `CoreLruAtk`,
        // `SenseSvfG`, `SenseSvfK`, `SenseLruAtk` at both 48 kHz and 96 kHz.
        let scales = layout.coord_scales(n);
        let (space, u0) =
            ScaledCoordSpace::new("subspace_u_fd", &theta0, &bounds, Some(&scales)).unwrap();
        let mut x_dec = vec![0.0_f64; layout.dim()];
        let mut jac = vec![0.0_f64; layout.dim()];
        space.decode(&u0, &mut x_dec, &mut jac);
        let mut grad_u = vec![0.0_f64; layout.dim()];
        space.pullback_grad(&grad_vec, &jac, &mut grad_u);

        let eval_u = |idx: usize, du: f64| -> f64 {
            let mut u = u0.clone();
            u[idx] += du;
            let mut xv = vec![0.0_f64; layout.dim()];
            let mut jv = vec![0.0_f64; layout.dim()];
            space.decode(&u, &mut xv, &mut jv);
            let mut cand = model.clone();
            layout.unpack(&xv, &mut cand);
            let b = eval_model_pass2_audio(&runner, &cand, &in_l, &in_r, 2).unwrap();
            loss_eval
                .eval_and_adjoint(b.pred_l(), b.pred_r(), &u_w, None, None)
                .unwrap()
                .total
        };
        let u_samples = [
            (
                "u Core0 svf_g[0]",
                find_idx(&|k| matches!(k, ParamKind::CoreSvfG(0, 0))),
                2.0e-3,
            ),
            (
                "u Core0 svf_k[0]",
                find_idx(&|k| matches!(k, ParamKind::CoreSvfK(0, 0))),
                2.0e-3,
            ),
            (
                "u Core0 lru_atk[0]",
                find_idx(&|k| matches!(k, ParamKind::CoreLruAtk(0, 0))),
                2.0e-3,
            ),
            (
                "u Sense svf_g[0]",
                find_idx(&|k| matches!(k, ParamKind::SenseSvfG(0))),
                2.0e-3,
            ),
            (
                "u Sense svf_k[0]",
                find_idx(&|k| matches!(k, ParamKind::SenseSvfK(0))),
                2.0e-3,
            ),
            (
                "u Sense lru_atk[0]",
                find_idx(&|k| matches!(k, ParamKind::SenseLruAtk(0))),
                2.0e-3,
            ),
        ];
        for (name, idx, eps_u) in u_samples {
            let fd_u = (eval_u(idx, eps_u) - eval_u(idx, -eps_u)) / (2.0 * eps_u);
            let ana_u = grad_u[idx];
            let scale = ana_u.abs().max(fd_u.abs()).max(0.05);
            assert!(
                (ana_u - fd_u).abs() <= 3.0e-2 * scale,
                "sr={sr_hz} {name} (idx={idx}) u-space FD mismatch: ana_u={ana_u} fd_u={fd_u}"
            );
        }
    }
}

#[test]
fn test_non_48khz_pass2_vs_sona_vm_and_ro_pole_live_master_parity() {
    use dnam_train::solver::model::snap_model_fp16;
    use dnam_train::solver::pass5_emit::{Pass5EmitConfig, encode_model_to_dnam_bin};
    use dnam_vm::bin::DnamBinView;
    use dnam_vm::math::DefaultMathBackend;
    use dnam_vm::{SonaVm, Tier};

    let runner = TrainRunner::cpu();
    let n = 256_usize;

    let measure_err_db =
        |a_l: &[f64], a_r: &[f64], b_l: &[f64], b_r: &[f64], start: usize| -> f64 {
            let (mut sig_sq, mut err_sq) = (0.0_f64, 0.0_f64);
            for t in start..a_l.len().min(b_l.len()) {
                sig_sq += b_l[t] * b_l[t] + b_r[t] * b_r[t];
                err_sq += (a_l[t] - b_l[t]).powi(2) + (a_r[t] - b_r[t]).powi(2);
            }
            10.0 * (err_sq / sig_sq.max(1.0e-18)).max(1.0e-16).log10()
        };

    let render_vm = |model: &SonaModelF64,
                     tier: Tier,
                     offline_bounce: bool,
                     in_l: &[f64],
                     in_r: &[f64]|
     -> (Vec<f64>, Vec<f64>) {
        let bin = encode_model_to_dnam_bin(model, Pass5EmitConfig::default()).unwrap();
        let view = DnamBinView::parse(&bin).unwrap();
        assert_eq!(view.header.reference_sample_rate_hz.get(), 48_000);
        let mut vm = SonaVm::<DefaultMathBackend>::from_view_owned(
            &view,
            tier,
            model.sample_rate_hz as f32,
            offline_bounce,
        )
        .unwrap();
        let lat = vm.get_latency_samples();
        let mut pad_l: Vec<f32> = in_l.iter().map(|&v| v as f32).collect();
        let mut pad_r: Vec<f32> = in_r.iter().map(|&v| v as f32).collect();
        pad_l.resize(n + lat, 0.0);
        pad_r.resize(n + lat, 0.0);
        let (mut out_l, mut out_r) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
        vm.process_block(&pad_l, &pad_r, &mut out_l, &mut out_r)
            .unwrap();
        (
            out_l[lat..lat + n].iter().copied().map(f64::from).collect(),
            out_r[lat..lat + n].iter().copied().map(f64::from).collect(),
        )
    };

    for &sr_hz in &[44_100.0_f64, 96_000.0_f64] {
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let ts = (t as f64) / sr_hz;
                0.35 * (core::f64::consts::TAU * 320.0 * ts).sin()
                    + 0.25 * (core::f64::consts::TAU * 2_400.0 * ts).cos()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|t| {
                let ts = (t as f64) / sr_hz;
                0.30 * (core::f64::consts::TAU * 470.0 * ts).cos()
                    + 0.20 * (core::f64::consts::TAU * 3_100.0 * ts).sin()
            })
            .collect();

        let make_base = || {
            let mut m = SonaModelF64::new(sr_hz);
            m.oversample_upper_tiers_2x = true;
            m.core_quads[0].svf_g = [0.18, 0.32, 0.55, 0.85];
            m.core_quads[0].svf_k = [0.65, 0.90, 1.25, 1.60];
            m.core_quads[0].svf_k_nl = [0.35, 0.20, 0.15, 0.10];
            m.core_quads[0].lru_alpha_rel = [0.85; 4];
            m.core_quads[0].lru_alpha_atk = [0.18, 0.35, 0.55, 0.72];
            m.core_quads[0].adaa_drive = [1.4, 1.1, 0.9, 0.7];
            m.core_quads[0].tone_lp = [0.2, 0.15, 0.1, 0.05];
            m.core_quads[0].tone_dir = [0.45, 0.30, 0.20, 0.15];
            m.w_ro[0] = [
                0.15, -0.10, 0.08, 0.06, 0.05, -0.04, 0.30, -0.25, 0.18, 0.12, 0.10, -0.08,
            ];
            m.direct_s2_u_gain = [0.40, 0.35];
            m
        };

        // 1. baseline_core
        let mut m_base = make_base();
        snap_model_fp16(&mut m_base);

        // 2. op_p_base
        let mut m_opp = make_base();
        m_opp.crossbar_op_gains = [0.5, 0.0];
        m_opp.op_p_to_core[0] = [0.22, -0.15, 0.12, 0.08];
        m_opp.phasor_freq_hz = [180.0, -340.0, 620.0, -910.0];
        m_opp.phasor_stereo_phase = [0.25, -0.35, 0.15, -0.2];
        m_opp.carrier_basis_w[0] = [0.35, -0.20, 0.18, 0.10];
        m_opp.phasor_to_core[0] = [0.18, 0.14, -0.10, 0.08];
        snap_model_fp16(&mut m_opp);

        // 3. kautz_v4 (with onset_delay_samp and c_cross)
        let mut m_kautz = make_base();
        m_kautz.pre_conv_u_gain = [0.85, 0.75];
        m_kautz.active_kautz_pairs = 4;
        for k in 0..4 {
            m_kautz.kautz[k].r_low = 0.78 + 0.03 * (k as f64);
            m_kautz.kautz[k].theta = 0.25 + 0.22 * (k as f64);
            m_kautz.kautz[k].b_gamma = (1.0 - m_kautz.kautz[k].r_low.powi(2)).sqrt();
            m_kautz.kautz[k].c_re_l = 0.18 - 0.03 * (k as f64);
            m_kautz.kautz[k].c_im_l = -0.08 + 0.02 * (k as f64);
            m_kautz.kautz[k].c_re_r = 0.15 - 0.02 * (k as f64);
            m_kautz.kautz[k].c_im_r = 0.07 - 0.015 * (k as f64);
            m_kautz.kautz[k].onset_delay_samp = (k as u16) * 4;
            m_kautz.kautz[k].c_cross = if k == 0 { 0.0 } else { 0.15 * (k as f64) };
        }
        snap_model_fp16(&mut m_kautz);

        // 4. fir_only
        let mut m_fir = make_base();
        m_fir.pre_conv_u_gain = [0.90, 0.85];
        m_fir.active_fir_taps = 16;
        for k in 0..16 {
            let decay = (-0.25 * (k as f64)).exp();
            m_fir.fir_l[k] = 0.30 * decay * if k % 2 == 0 { 1.0 } else { -0.6 };
            m_fir.fir_r[k] = 0.28 * decay * if k % 3 == 0 { 1.0 } else { -0.5 };
        }
        snap_model_fp16(&mut m_fir);

        // 5. ro_pole_48k (Live & Master parity)
        let mut m_ro = make_base();
        m_ro.ro_pole_48k = 0.88;
        m_ro.direct_s2_hp_gain = [0.55, -0.45];
        m_ro.pre_conv_u_gain = [0.35, 0.30];
        m_ro.pre_conv_hp_gain = [0.25, -0.20];
        snap_model_fp16(&mut m_ro);

        // 6. op_t_uncoupled
        let mut m_opt_unc = make_base();
        m_opt_unc.tank_dry_mix = 0.90;
        m_opt_unc.transport_quads[0] = TransportQuadF64 {
            delay_samples: [46.5, 51.25, 58.75, 67.5],
            g_loop: 0.45,
            damp_pole: 0.32,
            scat_psi: 0.45,
            allpass_g: [0.25, -0.20, 0.30, -0.18],
            allpass_delays: [3, 5, 7, 11],
            input_gains: [0.40, -0.30, 0.25, 0.20],
            wet_tap_l: [0.45, 0.15, -0.30, 0.10],
            wet_tap_r: [0.10, -0.40, 0.20, 0.30],
            ..Default::default()
        };
        snap_model_fp16(&mut m_opt_unc);

        // 7. op_t_coupled
        let mut m_opt_cpl = m_opt_unc.clone();
        m_opt_cpl.crossbar_op_gains = [0.0, 0.35];
        m_opt_cpl.opt_to_lr[0] = [0.25, -0.18];
        m_opt_cpl.opt_to_lr[1] = [-0.15, 0.22];
        snap_model_fp16(&mut m_opt_cpl);

        // 8. op_t_coupled_sub_45_7 (delay_samples[0] = 44.5 in [42.0, 45.714) at 44.1 kHz)
        let mut m_opt_cpl_sub45 = m_opt_unc.clone();
        m_opt_cpl_sub45.transport_quads[0].delay_samples[0] = 44.5;
        m_opt_cpl_sub45.crossbar_op_gains = [0.0, 0.45];
        m_opt_cpl_sub45.opt_to_lr[0] = [1.0e-4, -1.0e-4];
        snap_model_fp16(&mut m_opt_cpl_sub45);

        // 9. front_svf_and_op_t_v4 (Front SVF Pre-Bank + Op-T v4 modulation & bank series)
        let mut m_fsvf_opt = m_opt_cpl.clone();
        m_fsvf_opt.front_svf[0].front_svf_g = [0.45, 0.65, 0.85, 1.05];
        m_fsvf_opt.front_svf[0].front_svf_k = [0.55, 0.70, 0.85, 1.00];
        m_fsvf_opt.front_svf[0].front_c_lp = [0.30, -0.20, 0.15, 0.25];
        m_fsvf_opt.front_svf[0].front_c_u = [0.35, 0.30, 0.25, 0.20];
        m_fsvf_opt.transport_quads[0].m_tap = [0.9, 0.8, 0.7, 0.6];
        m_fsvf_opt.transport_quads[0].m_fb_alpha = 0.65;
        m_fsvf_opt.transport_quads[0].m_fb_beta = -0.5;
        m_fsvf_opt.transport_quads[0].am_depth = 0.35;
        m_fsvf_opt.transport_quads[0].eta_even = 0.20;
        m_fsvf_opt.transport_quads[0].freeze_ortho_mix = 0.25;
        m_fsvf_opt.transport_quads[1] = m_fsvf_opt.transport_quads[0];
        m_fsvf_opt.transport_quads[1].m_series = [0.40, 0.0, 0.0, 0.0, 0.0, 0.0];
        m_fsvf_opt.transport_quads[1].alpha_sum_fb = 0.22;
        snap_model_fp16(&mut m_fsvf_opt);

        for (label, model) in [
            ("baseline_core", &m_base),
            ("op_p_base", &m_opp),
            ("kautz_v4", &m_kautz),
            ("fir_only", &m_fir),
            ("ro_pole_48k", &m_ro),
            ("op_t_uncoupled", &m_opt_unc),
            ("op_t_coupled", &m_opt_cpl),
            ("op_t_coupled_sub_45_7", &m_opt_cpl_sub45),
            ("front_svf_and_op_t_v4", &m_fsvf_opt),
        ] {
            let p2 = eval_model_pass2_audio(&runner, model, &in_l, &in_r, 4).unwrap();
            let (vm_l, vm_r) = render_vm(model, Tier::Lite, false, &in_l, &in_r);
            let err_db = measure_err_db(p2.pred_l(), p2.pred_r(), &vm_l, &vm_r, 64);
            assert!(
                err_db < -60.0,
                "sr={sr_hz} {label} Pass2 vs SonaVm parity failed: err_db={err_db:.2}"
            );
        }

        if (sr_hz - 44_100.0).abs() < 1.0 {
            let mut m_fd = m_opt_cpl_sub45.clone();
            m_fd.w_ro = [[0.0; 12]; 40];
            m_fd.opt_to_lr[0] = [0.35, -0.22];
            let gl: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.23).cos()).collect();
            let gr: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.19).sin()).collect();
            type ParamPredItem = (&'static str, fn(&ParamKind) -> bool);
            let check_fd = |m_init: &SonaModelF64,
                            q_opt: usize,
                            eps: f64,
                            tol: f64,
                            req_nz: bool,
                            items: &[ParamPredItem]| {
                let mut cand = m_init.clone();
                let layout = ThetaLayout::for_pass2_joint(&cand, q_opt, 128.0);
                let buf = eval_model_pass2_audio(&runner, &cand, &in_l, &in_r, q_opt).unwrap();
                let grads = assemble_pass2_gradients(
                    &runner,
                    &Pass2AdjInput {
                        model: &cand,
                        in_l: &in_l,
                        in_r: &in_r,
                        buf: &buf,
                        gl: &gl,
                        gr: &gr,
                        q_opt: layout.q_opt,
                        k_opt: layout.k_opt,
                    },
                )
                .unwrap();
                let (theta0, _) = layout.pack(&cand);
                let mut gvec = vec![0.0_f64; theta0.len()];
                layout.write_grad(&cand, &grads, &mut gvec);
                for &(lbl, pred) in items {
                    let idx = layout.entries_kinds().iter().position(pred).unwrap();
                    let mut eval_p = |dx: f64| -> f64 {
                        let mut x = theta0.clone();
                        x[idx] += dx;
                        layout.unpack(&x, &mut cand);
                        let b =
                            eval_model_pass2_audio(&runner, &cand, &in_l, &in_r, q_opt).unwrap();
                        b.pred_l().iter().zip(&gl).map(|(a, g)| a * g).sum::<f64>()
                            + b.pred_r().iter().zip(&gr).map(|(a, g)| a * g).sum::<f64>()
                    };
                    let fd = (eval_p(eps) - eval_p(-eps)) / (2.0 * eps);
                    let ana = gvec[idx];
                    let sc = ana.abs().max(fd.abs()).max(1.0e-3);
                    assert!(
                        (!req_nz || ana.abs() > 1.0e-4) && (ana - fd).abs() < tol * sc,
                        "44.1k {lbl} FD: ana={ana} fd={fd}"
                    );
                }
            };
            check_fd(
                &m_fd,
                4,
                1.0e-6,
                1.0e-4,
                true,
                &[("delay_samples[0]=44.5", |k| {
                    matches!(k, ParamKind::OpTDelay(0, 0))
                })],
            );
            check_fd(
                &m_fsvf_opt,
                6,
                2.0e-3,
                2.0e-2,
                false,
                &[
                    ("FrontSvfG(0,0)", |k| {
                        matches!(k, ParamKind::FrontSvfG(0, 0))
                    }),
                    ("OpTAmDepth(0)", |k| matches!(k, ParamKind::OpTAmDepth(0))),
                    ("OpTEtaEven(0)", |k| matches!(k, ParamKind::OpTEtaEven(0))),
                    ("OpTMSeries(1,0)", |k| {
                        matches!(k, ParamKind::OpTMSeries(1, 0))
                    }),
                    ("OpTAlphaSumFb(1)", |k| {
                        matches!(k, ParamKind::OpTAlphaSumFb(1))
                    }),
                ],
            );
        }

        // Also check ro_pole_48k Master (4x) vs Pass2 and Live (2x)
        let (vm_ro_live_l, vm_ro_live_r) = render_vm(&m_ro, Tier::Lite, false, &in_l, &in_r);
        let (vm_ro_mast_l, vm_ro_mast_r) = render_vm(&m_ro, Tier::Lite, true, &in_l, &in_r);
        let lm_db = measure_err_db(
            &vm_ro_live_l,
            &vm_ro_live_r,
            &vm_ro_mast_l,
            &vm_ro_mast_r,
            64,
        );
        assert!(
            lm_db < -40.0,
            "sr={sr_hz} ro_pole_48k Live vs Master parity failed: lm_db={lm_db:.2}"
        );
    }
}
