//! `< 1 ms` `DryGuide` Zone-0..3 + `36`-ERB (`2D-RBA`) perceptually weighted Strip-Highway
//! `VarPro` solver (`ADR-0030`, `ref[train.pipeline.nested-varpro-schur]`).
//!
//! Contracts strip `28`-feature readout basis columns $\Phi$ (`[30, 58, 114, 226 <= 256]`) through
//! the unified `1x` `T` reflection bank ($\Psi = (1 + g_{\text{refl}} T_{\text{refl}}) * \Phi$),
//! solves weighted `f64` `uplo='U'` normal equations $\Psi^\top \Omega_{\text{zone,ERB}} \Psi$ with
//! 2 cyclic Gauss–Seidel conditioning sweeps, and alternates closed-form updates across
//! `[W_ro,t, G_di] <-> T_reflections`.

mod alternating;
mod basis;
mod basis_master4x;
mod weights;

pub use alternating::{
    GNVPRO_MAX_JE_BYTES, GNVPRO_MAX_STEPS, GNVPRO_SYMMETRY_BREAK_GAMMA_MAX, GnVproConfig,
    GnVproResult, MAX_MULTI_RHS_AUX_STEMS, MULTI_RHS_AUX_TOTAL_WEIGHT, MULTI_RHS_PIVOT_WEIGHT,
    MultiRhsAuxStem, MultiRhsProjectedEval, MultiRhsVarProContext, PreweightedVarProContext,
    ProjectedVarProEval, VarProConfig, VarProReadoutSolution, WeightedUnlockedVarPro,
    apply_zone_and_erb_weighting, apply_zone_and_erb_weighting_unlocked,
    babai_nearest_plane_uplo_u_f32, babai_nearest_plane_uplo_u_fp16,
    babai_nearest_plane_uplo_u_fp16_pinned, gram_quantization_loss_uplo_u,
    project_readout_perceptual_gn_vpro, quantize_wire_f32, quantize_wire_fp16,
    solve_alternating_monic_varpro, solve_preweighted_varpro_uplo_u,
};
pub use basis::{
    SONA_V5_AUX_COL, SONA_V5_G_DI_COL, SONA_V5_TIER_BLOCK_DIMS, SONA_V5_TIER_CUMULATIVE_DIMS,
    SonaV5BasisMatrix, extract_v5_basis_matrix_1x, filter_basis_by_t_reflections,
    pack_model_readout_weights, strip_basis_col_offset, tier_basis_dim,
    unpack_readout_weights_into_model,
};
pub use basis_master4x::extract_v5_basis_matrix_master4x;
pub use weights::{
    DryGuideZoneWeights, Erb36WhiteningFilter, VARPRO_COHERENCE_GATE, VARPRO_ERB_NOTCH_FLOOR_RATIO,
    VARPRO_FLUX_BOOST_GAIN, VARPRO_FLUX_FAST_TAU_SEC, VARPRO_FLUX_SILENCE_FLOOR_RATIO,
    VARPRO_FLUX_SLOW_TAU_SEC, VARPRO_MAX_ZONE_WEIGHT, VARPRO_MIN_ZONE_WEIGHT,
};

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;

    use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_forward};
    use crate::solver::model::{SonaV5ModelF64, SparseErTapF64, StereoTrainingPairs};

    use super::*;

    #[test]
    fn test_zone_erb_varpro_recovers_exact_readout_and_g_di_across_dynamic_zones() {
        let sr = 48_000.0;
        let n = 4_096;
        let mut target_model = SonaV5ModelF64::new(sr);
        target_model.oversample_factor = 1;
        target_model.g_di_lr = [0.16, -0.12];
        target_model.strips[0].w_in_mid = [0.7, 0.5, 0.35, 0.25];
        target_model.strips[0].w_in_side = [0.25, -0.2, 0.15, 0.1];
        for c in 0..4 {
            target_model.strips[0].stages_s[c].drive = [1.6, 1.1, 0.8, 1.3];
            target_model.strips[0].stages_s[c].lin_mix = [0.3, 0.5, 0.4, 0.2];
        }
        target_model.strips[0].stages_l[4].log2_fc_hz = [
            320.0_f64.log2(),
            920.0_f64.log2(),
            2_100.0_f64.log2(),
            4_600.0_f64.log2(),
        ];
        target_model.strips[0].stages_l[4].k = [0.22, 0.35, 0.48, 0.60];
        target_model.strips[0].w_ro_lr[0][0] = 0.32;
        target_model.strips[0].w_ro_lr[0][8] = 0.24;
        target_model.strips[0].w_ro_lr[0][16] = 0.65;
        target_model.strips[0].w_ro_lr[0][24] = -0.24;
        target_model.strips[0].w_ro_lr[1][4] = -0.28;
        target_model.strips[0].w_ro_lr[1][12] = -0.18;
        target_model.strips[0].w_ro_lr[1][16] = 0.58;
        target_model.strips[0].w_ro_lr[1][25] = 0.19;
        target_model.t_reflections[0] = SparseErTapF64 {
            delay_samples_48k: 52.25,
            gain_l: 0.14,
            gain_r: -0.09,
            damp_log2_fc_hz: 12.0,
        };

        // Multi-zone stereo broadband excitation spanning Zone-3 peaks and Zone-0 quiet tail.
        let mut dry_l = vec![0.0_f64; n];
        let mut dry_r = vec![0.0_f64; n];
        for i in 0..n {
            let t = (i as f64) / sr;
            let env = if i < n / 2 { 0.85 } else { 0.025 };
            dry_l[i] = env
                * (0.45 * (TAU * 190.0 * t).sin()
                    + 0.30 * (TAU * 610.0 * t).cos()
                    + 0.25 * (TAU * 1_940.0 * t).sin());
            dry_r[i] = env
                * (0.40 * (TAU * 230.0 * t).cos() - 0.32 * (TAU * 770.0 * t).sin()
                    + 0.22 * (TAU * 2_480.0 * t).cos());
        }
        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let fwd_ref = eval_v5_model_forward(&target_model, &dry_l, &dry_r, &eval_cfg).unwrap();

        // Zero out readout + G_di and recover them via Zone+ERB VarPro.
        let mut fit_model = target_model.clone();
        fit_model.g_di_lr = [0.0, 0.0];
        fit_model.strips[0].w_ro_lr = [[0.0; 28]; 2];
        let phi = extract_v5_basis_matrix_1x(&fit_model, &dry_l, &dry_r, &eval_cfg).unwrap();
        let vp_cfg = VarProConfig {
            warmup_frames: 64,
            ridge_rel: 1.0e-10,
            mean_gamma_phase_sq: 0.95,
            alternating_rounds: 1,
            gauss_seidel_polish: true,
            unlock_from_col: 0,
            lock_g_di_zero: false,
        };
        let sol = solve_alternating_monic_varpro(
            &mut fit_model,
            &phi,
            StereoTrainingPairs {
                in_l: &dry_l,
                in_r: &dry_r,
                target_l: &fwd_ref.out_l,
                target_r: &fwd_ref.out_r,
            },
            &eval_cfg,
            &vp_cfg,
            false,
        )
        .unwrap();
        assert!(sol.erb_whitening_active);
        assert!(
            sol.weighted_err_db <= -60.0,
            "expected <= -60 dB Zone+ERB VarPro recovery, got {:.2} dB",
            sol.weighted_err_db
        );

        let fwd_fit = eval_v5_model_forward(&fit_model, &dry_l, &dry_r, &eval_cfg).unwrap();
        let mut err_quiet = 0.0_f64;
        let mut ref_quiet = 0.0_f64;
        for i in (3 * n / 4)..n {
            err_quiet += (fwd_fit.out_l[i] - fwd_ref.out_l[i]).powi(2)
                + (fwd_fit.out_r[i] - fwd_ref.out_r[i]).powi(2);
            ref_quiet += fwd_ref.out_l[i].powi(2) + fwd_ref.out_r[i].powi(2);
        }
        let quiet_db = 10.0 * (err_quiet / ref_quiet.max(1e-24)).max(1e-18).log10();
        assert!(
            quiet_db <= -55.0,
            "Zone-0 quiet decay expected <= -55 dB, got {quiet_db:.2} dB"
        );
    }
}
