//! Differentiable `8-Domain UATT` perceptual objective + `#1 2D-RBA` + `#3 EnvOT / TF-Sinkhorn`
//! reverse-mode adjoint evaluator (`ref[qual.uatt.eight-domains]`, `ref[train.pipeline.offline-attention]`).

pub mod bispectrum;
pub mod cache;
pub mod config;
pub mod dual_weights;
pub mod evaluator;
pub mod repeatability_excess;
pub mod terms_spectral;
pub mod terms_temporal;

pub use config::{
    SharedUattLossEvaluator, UattDomainRawLoss, UattLossBreakdown, UattLossConfig, UattLossWeights,
    build_dry_guide_signal,
};
pub use dual_weights::{
    AdaptiveDualWeights, EPS_UATT, ETA_DUAL, MAX_ULTRA_UATT_SCORE_REGRESSION_DB, N_DUAL_DOMAINS,
    PHI_EX_EPS_FRAC, PI_MAX, PI_MIN, ULTRA_DOMAIN_NON_REGRESSION_RATIO_CAP, ULTRA_PHI_EX_EPS_SQ,
    ULTRA_TAU_SQ, UattDualDomain, domain_ratios, project_capped_simplex, tier_budget_variances,
    uatt_max_ratio, uatt_score_db,
};
pub use evaluator::UattLossEvaluator;
pub use repeatability_excess::{RepeatabilityDomainFloors, phi_ex, phi_ex_and_deriv};

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use crate::TrainError;
    use crate::perceptual::env_ot::TfSinkhornConfig;

    use super::evaluator::{make_asym_stereo_clip, verify_weights_fd};
    use super::*;

    #[test]
    fn test_uatt_all_individual_terms_and_combined_fd_asym_quiet_and_short() {
        let n = 2_048_usize;
        let sr = 48_000.0_f64;
        let (dry, tl, tr) = make_asym_stereo_clip(n, sr, 0.8, 0.18);
        let mut ml = tl.clone();
        let mut mr = tr.clone();
        for i in 0..n {
            let t = (i as f64) / sr;
            let env_shift = 0.65 + 0.70 * ((i as f64) / (n as f64));
            ml[i] = env_shift * ml[i]
                + 0.08 * (2.0 * PI * 2_450.0 * t + 0.3).sin()
                + 0.015 * ml[i] * ml[i];
            mr[i] = 0.85 * env_shift * mr[i] + 0.06 * (2.0 * PI * 680.0 * t + 0.8).cos();
        }
        let cfg = UattLossConfig {
            sample_rate_hz: sr,
            warmup: 64,
            is_stereo: true,
            weights: UattLossWeights::default(),
            tf_sinkhorn: TfSinkhornConfig::default(),
            ..UattLossConfig::default()
        };
        let mut eval = UattLossEvaluator::new(&dry, &tl, &tr, cfg.clone()).expect("eval");
        let idx = [80, 220, 777, 1_511, 1_940];

        type WeightSetter = fn(&mut UattLossWeights);
        let individual_cases: [(&str, WeightSetter); 13] = [
            ("phase_lock", |w| w.w_phase_lock = 1.0),
            ("ltas_erb", |w| w.w_ltas_erb = 1.0),
            ("harm_fine", |w| w.w_harm_fine = 1.0),
            ("skew_5view", |w| w.w_skew_5view = 1.0),
            ("dyn_env", |w| w.w_dyn_env = 1.0),
            ("mod_am", |w| w.w_mod_am = 1.0),
            ("fm_spin", |w| w.w_fm_spin = 1.0),
            ("stereo", |w| w.w_stereo = 1.0),
            ("env_ot", |w| w.w_env_ot = 1.0),
            ("oob", |w| w.w_oob = 1.0),
            ("rba", |w| w.w_rba = 1.0),
            ("tf_sinkhorn", |w| w.w_tf_sinkhorn = 1.0),
            ("mse", |w| w.w_mse = 1.0),
        ];
        for (name, set_w) in individual_cases {
            let mut w = UattLossWeights::zero();
            set_w(&mut w);
            verify_weights_fd(&mut eval, &ml, &mr, &w, &idx, name);
        }

        // At n = 2_048 (0.0413 s < 0.3413 s), Bispectrum is duration-gated off; test it on sig_len = 16_384.
        let w_bisp = UattLossWeights {
            w_bispectrum: 1.0,
            ..UattLossWeights::zero()
        };
        let mut gl_short_b = vec![1.0_f64; n];
        let mut gr_short_b = vec![1.0_f64; n];
        let bd_short_b = eval
            .eval_and_adjoint(
                &ml,
                &mr,
                &w_bisp,
                Some(&mut gl_short_b),
                Some(&mut gr_short_b),
            )
            .expect("short bisp");
        assert_eq!(bd_short_b.raw.bispectrum, 0.0);
        assert!(gl_short_b.iter().all(|&g| g == 0.0) && gr_short_b.iter().all(|&g| g == 0.0));

        let n_long = 16_448_usize;
        let (dry_long, tl_long, tr_long) = make_asym_stereo_clip(n_long, sr, 0.8, 0.18);
        let mut ml_long = tl_long.clone();
        let mut mr_long = tr_long.clone();
        for i in 0..n_long {
            let t = (i as f64) / sr;
            let env_shift = 0.65 + 0.70 * ((i as f64) / (n_long as f64));
            ml_long[i] = env_shift * ml_long[i]
                + 0.08 * (2.0 * PI * 2_450.0 * t + 0.3).sin()
                + 0.015 * ml_long[i] * ml_long[i];
            mr_long[i] = 0.85 * env_shift * mr_long[i] + 0.06 * (2.0 * PI * 680.0 * t + 0.8).cos();
        }
        let mut eval_long =
            UattLossEvaluator::new(&dry_long, &tl_long, &tr_long, cfg).expect("long eval");
        verify_weights_fd(
            &mut eval_long,
            &ml_long,
            &mr_long,
            &w_bisp,
            &[120, 4_200, 9_800, 15_100],
            "bispectrum",
        );

        let mut w_all = UattLossWeights::homotopy_at(1.0);
        w_all.w_tf_sinkhorn = 0.25;
        w_all.w_mse = 0.2;
        verify_weights_fd(&mut eval, &ml, &mr, &w_all, &idx, "combined_all");
        let mut gl = vec![1.0; n];
        let mut gr = vec![1.0; n];
        let _ = eval
            .eval_and_adjoint(&ml, &mr, &w_all, Some(&mut gl), Some(&mut gr))
            .expect("warmup");
        assert!(gl[..64].iter().all(|&g| g == 0.0));
        assert!(gr[..64].iter().all(|&g| g == 0.0));

        // 2. Quiet (-30 dBFS) stereo clip FD check.
        let (dry_q, tl_q, tr_q) = make_asym_stereo_clip(n, sr, 0.0316, 0.22);
        let ml_q: Vec<f64> = tl_q
            .iter()
            .enumerate()
            .map(|(i, &v)| v * 0.92 + 0.002 * ((i as f64) * 0.17).sin())
            .collect();
        let mr_q: Vec<f64> = tr_q
            .iter()
            .enumerate()
            .map(|(i, &v)| v * 1.06 + 0.0015 * ((i as f64) * 0.29).cos())
            .collect();
        let mut eval_q = UattLossEvaluator::new(
            &dry_q,
            &tl_q,
            &tr_q,
            UattLossConfig {
                warmup: 32,
                ..UattLossConfig::default()
            },
        )
        .expect("quiet eval");
        verify_weights_fd(
            &mut eval_q,
            &ml_q,
            &mr_q,
            &w_all,
            &[40, 412, 1_300],
            "quiet_30dbfs",
        );

        // 3. Short 128-sample / 192-sample clips.
        for (len, wu) in [(128_usize, 16_usize), (192, 24)] {
            let (dry_s, tl_s, _tr_s) = make_asym_stereo_clip(len, sr, 0.6, 0.0);
            let ml_s: Vec<f64> = tl_s
                .iter()
                .enumerate()
                .map(|(i, &v)| v * 0.88 + 0.03 * ((i as f64) * 0.45).sin())
                .collect();
            let mut eval_s = UattLossEvaluator::new_mono(
                &dry_s,
                &tl_s,
                UattLossConfig {
                    sample_rate_hz: sr,
                    warmup: wu,
                    ..UattLossConfig::default()
                },
            )
            .expect("short mono");
            let mut g_m = vec![0.0_f64; len];
            let bd = eval_s
                .eval_mono_and_adjoint(&ml_s, &w_all, Some(&mut g_m))
                .expect("short eval");
            assert!(bd.total.is_finite() && bd.total > 0.0);
            assert!(g_m[..wu].iter().all(|&g| g == 0.0));
            let mut g_l_only = vec![0.0_f64; len];
            let mut g_r_only = vec![0.0_f64; len];
            let bd_lr = eval_s
                .eval_and_adjoint(
                    &ml_s,
                    &ml_s,
                    &w_all,
                    Some(&mut g_l_only),
                    Some(&mut g_r_only),
                )
                .expect("lr eval");
            assert!((bd.total - bd_lr.total).abs() <= 1.0e-12);
            for i in 0..len {
                assert!((g_m[i] - (g_l_only[i] + g_r_only[i])).abs() <= 1.0e-12);
            }
            verify_weights_fd(
                &mut eval_s,
                &ml_s,
                &ml_s,
                &w_all,
                &[wu + 2, len / 2, len - 3],
                if len == 128 { "short_128" } else { "short_192" },
            );
        }
    }

    #[test]
    fn test_uatt_global_only_and_dimension_guards() {
        let n = 512_usize;
        let sr = 48_000.0_f64;
        let (dry, tl, tr) = make_asym_stereo_clip(n, sr, 0.7, 0.15);
        let ml: Vec<f64> = tl.iter().map(|&v| 0.9 * v + 0.02).collect();
        let mr: Vec<f64> = tr.iter().map(|&v| 1.05 * v - 0.01).collect();

        let mut gl = vec![0.0_f64; n];
        let mut gr = vec![0.0_f64; n];
        let mut eval = UattLossEvaluator::new(
            &dry,
            &tl,
            &tr,
            UattLossConfig {
                warmup: 16,
                ..UattLossConfig::default()
            },
        )
        .expect("eval");
        let w_glob = UattLossWeights {
            w_phase_lock: 1.0,
            w_oob: 0.25,
            ..UattLossWeights::zero()
        };
        assert!(!w_glob.is_mse_only() && !w_glob.needs_bands());
        let bd_val_only = eval
            .eval_and_adjoint(&ml, &mr, &w_glob, None, None)
            .expect("global val only");
        let bd_grad = eval
            .eval_and_adjoint(&ml, &mr, &w_glob, Some(&mut gl), Some(&mut gr))
            .expect("global grad");
        assert!((bd_val_only.phase_lock - bd_grad.phase_lock).abs() < 1e-12);
        assert!((bd_val_only.oob - bd_grad.oob).abs() < 1e-12);
        verify_weights_fd(&mut eval, &ml, &mr, &w_glob, &[24, 200, 480], "global_only");

        assert!(matches!(
            eval.eval_and_adjoint(&ml[..n - 1], &mr, &w_glob, None, None),
            Err(TrainError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            eval.eval_and_adjoint(&ml, &mr, &w_glob, Some(&mut gl[..n - 1]), None),
            Err(TrainError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            eval.eval_and_adjoint(&ml, &mr, &w_glob, None, Some(&mut gr[..n - 1])),
            Err(TrainError::InvalidDimensions { .. })
        ));
    }
}
