//! Pass-3 joint 4-tier causally nested `VarPro` + Schur-complement readout re-balancing,
//! `2×` `CoreOversampler` adaptation, `G_ERB` WLS whitening, coherence gating,
//! stereo `ro_pole_48k` sweep, and 36-ERB `LTAS` KKT refinement
//! (`ref[train.pipeline.nested-varpro-schur]`).

pub mod cond_metric;
mod erb_whitening;
pub(crate) mod features;
mod gram_snap;
mod linear_gate;
mod pipeline;
mod pre_conv_proj;
mod residual;
mod ro_sweep;
mod spectral_refine;
mod stat_and_patch;
mod tier_gate;
mod tier_opt_sol;

pub use cond_metric::{
    PASS3_MAX_TIER_REGRESS_DB, PASS3_WARM_START_SLACK_DB, eval_nested_uatt_scores_db,
    gram_cholesky_cond_est_uplo_u, should_commit_pass3_warm_start,
    should_commit_pass3_warm_start_per_tier,
};
pub use features::fir_basis::HostFirLinearBasis;
pub use stat_and_patch::{
    PatchReadoutOptions, WeightedReadoutStem, extract_stat_256d_gram,
    patch_model_readouts_weighted_cholesky, patch_model_readouts_weighted_cholesky_with_options,
};

/// Optional Pass-3 `VarPro` feature-selection & coherence controls (`ref[train.pipeline.nested-varpro-schur]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pass3VarProOptions {
    /// Omit direct-bypass linear columns (`direct_s2_u_gain` and `direct_s2_hp_gain` / `ro_pole_48k`).
    pub suppress_direct_s2_linear: bool,
    /// Bitmask over core lanes `0..40` whose post-convolver `w_ro[l][6..12]` columns are omitted.
    pub suppress_post_core_lane_mask: u64,
    /// Skip multi-iteration ERB-36 SQP-KKT spectral polishing (fast-mode plumbing tests).
    pub skip_spectral_refine: bool,
    /// Target repeatability phase coherence (`gamma_phase^2`); `<= 0.15` preserves Pass-2 readouts.
    pub phase_coherence: f64,
    /// Per-macro-region coherence flags `[LF, MF, HF]` masking `G_ERB` and Domain 7 `PhaseLock`.
    pub reg_coherent: [bool; 3],
    /// External capture noise floor variance added to `G_ERB` whitening denominators.
    pub external_noise_sq: f64,
}

impl Default for Pass3VarProOptions {
    fn default() -> Self {
        Self {
            suppress_direct_s2_linear: false,
            suppress_post_core_lane_mask: 0,
            skip_spectral_refine: false,
            phase_coherence: 1.0,
            reg_coherent: [true; 3],
            external_noise_sq: 0.0,
        }
    }
}

use crate::error::TrainError;
use crate::perceptual::is_phase_coherent;
use crate::runner::TrainRunner;

use super::model::{SonaModelF64, StereoTrainingPairs};
#[cfg(test)]
use crate::control::stability::MAX_RO_POLE_48K_F64;
#[cfg(test)]
use features::{apply_op_t_series_channel_bank, build_pass3_feature_sets, eval_highpass_pole};
use pipeline::{Pass3InnerOutcome, eval_hp_post_for_ro, run_pass3_varpro_readout_inner};

/// Result returned by Pass-3 nested 4-tier `VarPro` readout identification.
#[derive(Clone, Debug, PartialEq)]
pub struct Pass3VarProReport {
    /// Selected `48 kHz` `LinearReadout` leak pole `ro_pole_48k` in `[0.0, MAX_RO_POLE_48K_F64]`.
    pub ro_pole_48k: f64,
    /// Per-tier normalized stereo readout MSE `[Lite, Full, Pro, Ultra]` over fitted feature subspace.
    pub tier_mse: [f64; 4],
    /// Flags indicating which upper tiers (`1..=3`) triggered prefix overrides.
    pub prefix_overrides: [bool; 4],
    /// Canonical `STAT` digest computed over row-major `total_dim` post-warmup feature matrix.
    pub stat_gram_digest: [u8; 32],
    /// Ultra unwhitened readout feature Gram condition number at `Pass 3` entry (`1.0` on no-op).
    pub pre_readout_cond_number: f64,
    /// Selected post-`Pass 3` Ultra readout Gram condition number with applied ridge (`1.0` on no-op).
    pub post_readout_cond_number: f64,
}

#[derive(Clone, Copy)]
pub(super) struct StereoVarProPairs<'a> {
    pub in_l: &'a [f64],
    pub in_r: &'a [f64],
    pub target_l: &'a [f64],
    pub target_r: &'a [f64],
}

/// Variant of [`run_pass3_varpro_readout`] parameterized by [`Pass3VarProOptions`].
pub fn run_pass3_varpro_readout_with_options(
    runner: &TrainRunner,
    model: &mut SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    warmup: usize,
    options: Pass3VarProOptions,
) -> Result<Pass3VarProReport, TrainError> {
    let n = pairs
        .in_l
        .len()
        .min(pairs.in_r.len())
        .min(pairs.target_l.len())
        .min(pairs.target_r.len());
    let w = warmup.min(n / 4);
    let m = n - w;
    if m < 32 {
        return Err(TrainError::InvalidDimensions {
            context: "run_pass3_varpro_readout",
            expected: 32,
            actual: m,
        });
    }

    let pairs_n = StereoTrainingPairs {
        in_l: &pairs.in_l[..n],
        in_r: &pairs.in_r[..n],
        target_l: &pairs.target_l[..n],
        target_r: &pairs.target_r[..n],
    };
    if !is_phase_coherent(options.phase_coherence) {
        let (report, _) = run_pass3_varpro_readout_inner(runner, model, &pairs_n, w, options)?;
        return Ok(report);
    }
    let exact_w_ro_pre_zero = model.w_ro.iter().all(|r| r[0..6].iter().all(|&v| v == 0.0));
    if options.suppress_post_core_lane_mask == 0
        && !options.suppress_direct_s2_linear
        && exact_w_ro_pre_zero
        && linear_gate::has_zero_core_nonlinear_drives(model)
        && model
            .w_ro
            .iter()
            .all(|r| r[6..12].iter().all(|&v| v == 0.0))
    {
        let lin_opts = Pass3VarProOptions {
            suppress_direct_s2_linear: false,
            suppress_post_core_lane_mask: u64::MAX,
            ..options
        };
        let (report, _) = run_pass3_varpro_readout_inner(runner, model, &pairs_n, w, lin_opts)?;
        return Ok(report);
    }

    let active_nl_drives = !linear_gate::has_zero_core_nonlinear_drives(model);
    let has_active_dir = active_nl_drives
        && model
            .w_ro
            .iter()
            .any(|r| r[6..12].iter().any(|&v| v.abs() > 1.0e-9));
    let has_active_pre = active_nl_drives
        && model
            .w_ro
            .iter()
            .any(|r| r[0..6].iter().any(|&v| v.abs() > 1.0e-9));
    let preserve_pre_conv_only = options.suppress_post_core_lane_mask == 0
        && !options.suppress_direct_s2_linear
        && has_active_pre
        && !has_active_dir;
    let effective_options = if preserve_pre_conv_only {
        Pass3VarProOptions {
            suppress_direct_s2_linear: false,
            suppress_post_core_lane_mask: u64::MAX,
            ..options
        }
    } else {
        options
    };
    let pre_nl_snapshot = (options.suppress_post_core_lane_mask == 0
        && !options.suppress_direct_s2_linear
        && (has_active_dir || has_active_pre))
        .then(|| model.clone());
    let pre_pass3_snapshot = (options.suppress_post_core_lane_mask == 0
        && !options.suppress_direct_s2_linear
        && exact_w_ro_pre_zero)
        .then(|| model.clone());
    let (mut report, outcome) =
        run_pass3_varpro_readout_inner(runner, model, &pairs_n, w, effective_options)?;
    let mut pure_linear_selected = false;
    if let Some(base_snapshot) = pre_pass3_snapshot
        && let Some((lin_rep, _)) = linear_gate::maybe_select_pure_linear_pass3(
            runner,
            model,
            &base_snapshot,
            &pairs_n,
            w,
            &outcome,
            options,
        )?
    {
        report = lin_rep;
        pure_linear_selected = true;
    }
    if pure_linear_selected
        || options.suppress_direct_s2_linear
        || options.suppress_post_core_lane_mask != 0
    {
        return Ok(report);
    }
    let refined_rep = pre_conv_proj::maybe_refine_with_pre_conv_projection(
        runner,
        model,
        StereoVarProPairs {
            in_l: pairs_n.in_l,
            in_r: pairs_n.in_r,
            target_l: pairs_n.target_l,
            target_r: pairs_n.target_r,
        },
        w,
        report,
        &outcome,
        options,
    )?;
    if let Some(pre_nl) = pre_nl_snapshot
        && residual::should_preserve_pass2_uatt_over_pass3(
            runner, &pre_nl, model, &pairs_n, w, options,
        )?
    {
        if has_active_dir
            && let Some((res_model, res_report)) =
                residual::try_pass3_linear_residual_preserving_core_wro(
                    runner, &pre_nl, &pairs_n, w, options,
                )?
        {
            *model = res_model;
            return Ok(res_report);
        }
        *model = pre_nl;
        return Ok(Pass3VarProReport {
            ro_pole_48k: model.ro_pole_48k,
            tier_mse: refined_rep.tier_mse,
            prefix_overrides: model.prefix_override_needed,
            stat_gram_digest: refined_rep.stat_gram_digest,
            pre_readout_cond_number: 1.0,
            post_readout_cond_number: 1.0,
        });
    }
    Ok(refined_rep)
}

/// Runs Pass-3 joint 4-tier causally nested `VarPro` readout identification across `Lite..Ultra`
/// including stereo `ro_pole_48k` 1-D sweep, automatic `1×` fallback when `2×` fails to improve
/// `Full`/`Ultra` over `1×` Lite, EMR `MM-Cholesky`, and 33-band stereo `LTAS` KKT refinement.
pub fn run_pass3_varpro_readout(
    runner: &TrainRunner,
    model: &mut SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    warmup: usize,
) -> Result<Pass3VarProReport, TrainError> {
    run_pass3_varpro_readout_with_options(
        runner,
        model,
        &StereoTrainingPairs {
            in_l,
            in_r,
            target_l,
            target_r,
        },
        warmup,
        Pass3VarProOptions::default(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pass3_varpro_joint_4tier_monotone_mse_and_ro_pole_sweep() {
        let runner = TrainRunner::cpu();
        let n = 1_024_usize;
        let sr = 48_000.0_f64;
        let (mut s_l, mut s_r) = (0x1234_5678_9ABC_DEF0_u64, 0xFEDC_BA98_7654_3210_u64);
        let raw_l: Vec<f64> = (0..n)
            .map(|_| {
                s_l = s_l.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                ((s_l >> 33) as f64) / ((1_u64 << 31) as f64) - 0.5
            })
            .collect();
        let raw_r: Vec<f64> = (0..n)
            .map(|_| {
                s_r = s_r.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                0.8 * (((s_r >> 33) as f64) / ((1_u64 << 31) as f64) - 0.5)
            })
            .collect();
        let lp_band = |x: &[f64]| -> Vec<f64> {
            (0..n)
                .map(|t| {
                    let x1 = if t >= 1 { x[t - 1] } else { 0.0 };
                    let x2 = if t >= 2 { x[t - 2] } else { 0.0 };
                    0.25 * x[t] + 0.5 * x1 + 0.25 * x2
                })
                .collect()
        };
        let in_l = lp_band(&raw_l);
        let in_r = lp_band(&raw_r);

        // Distinct L/R targets with direct, 0.97 HP shelf, and FIR taps across Lite/Full/Pro.
        let mut ref_model = SonaModelF64::new(sr);
        ref_model.ro_pole_48k = 0.97;
        ref_model.direct_s2_u_gain = [0.70, 0.45];
        ref_model.direct_s2_hp_gain = [0.45, 0.30];
        ref_model.pre_conv_u_gain = [1.0, 1.0];
        ref_model.active_fir_taps = 64;
        ref_model.fir_l[5] = 0.35;
        ref_model.fir_l[35] = 0.20;
        ref_model.fir_l[55] = 0.12;
        ref_model.fir_r[7] = -0.28;
        ref_model.fir_r[40] = 0.18;
        let ref_buf = crate::solver::pass2_opt::eval::eval_model_pass2_audio(
            &runner, &ref_model, &in_l, &in_r, 10,
        )
        .unwrap();
        let (tgt_l, tgt_r) = (ref_buf.pred_l, ref_buf.pred_r);
        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 64;
        let rep = run_pass3_varpro_readout(&runner, &mut model, &in_l, &in_r, &tgt_l, &tgt_r, 64)
            .unwrap();
        assert!(
            rep.ro_pole_48k > 0.8 && rep.ro_pole_48k <= MAX_RO_POLE_48K_F64,
            "ro={}",
            rep.ro_pole_48k
        );
        assert!(rep.tier_mse[1] < rep.tier_mse[0], "mse={:?}", rep.tier_mse);
        assert!(rep.tier_mse[2] < rep.tier_mse[1], "mse={:?}", rep.tier_mse);
        assert!(
            rep.tier_mse[3] <= rep.tier_mse[2] + 1.0e-6,
            "mse={:?}",
            rep.tier_mse
        );
        assert!(rep.tier_mse[3] < 1.0e-3, "mse={:?}", rep.tier_mse);
        assert!((model.fir_l[5] - model.fir_r[5]).abs() > 0.15);
        assert!((model.fir_r[7] - (-0.28)).abs() < 0.05);
        assert!(model.tier_overrides.iter().all(|o| o.is_some()));
        assert_ne!(rep.stat_gram_digest, [0_u8; 32]);

        // Verify 2x oversampled upper tiers mode also populates 1x Lite + 2x Full/Pro/Ultra prefixes
        // cleanly on full audio-bandwidth excitation (<= 10 kHz).
        let audio_in_l: Vec<f64> = (0..n)
            .map(|t| {
                let ts = (t as f64) / sr;
                0.30 * (core::f64::consts::TAU * 180.0 * ts).sin()
                    + 0.25 * (core::f64::consts::TAU * 1_150.0 * ts).cos()
                    + 0.20 * (core::f64::consts::TAU * 4_200.0 * ts).sin()
                    + 0.15 * (core::f64::consts::TAU * 8_500.0 * ts).cos()
            })
            .collect();
        let audio_in_r: Vec<f64> = (0..n)
            .map(|t| {
                let ts = (t as f64) / sr;
                0.28 * (core::f64::consts::TAU * 260.0 * ts).cos()
                    + 0.22 * (core::f64::consts::TAU * 1_900.0 * ts).sin()
                    + 0.18 * (core::f64::consts::TAU * 6_300.0 * ts).sin()
            })
            .collect();
        let hp_al = eval_highpass_pole(&audio_in_l, 0.92);
        let hp_ar = eval_highpass_pole(&audio_in_r, 0.92);
        let (mut at_l, mut at_r) = (vec![0.0_f64; n], vec![0.0_f64; n]);
        for t in 0..n {
            let f5 = if t >= 5 {
                0.35 * audio_in_l[t - 5]
            } else {
                0.0
            };
            let f35 = if t >= 35 {
                0.20 * audio_in_l[t - 35]
            } else {
                0.0
            };
            at_l[t] = 0.70 * audio_in_l[t] + 0.45 * hp_al[t] + f5 + f35;
            let f7 = if t >= 7 {
                -0.28 * audio_in_r[t - 7]
            } else {
                0.0
            };
            at_r[t] = 0.45 * audio_in_r[t] + 0.30 * hp_ar[t] + f7;
        }
        let mut model_2x = SonaModelF64::new(sr);
        model_2x.active_fir_taps = 64;
        let rep_2x = run_pass3_varpro_readout(
            &runner,
            &mut model_2x,
            &audio_in_l,
            &audio_in_r,
            &at_l,
            &at_r,
            64,
        )
        .unwrap();
        assert!(
            rep_2x.tier_mse[3] < 1.0e-3,
            "2x tier_mse={:?}",
            rep_2x.tier_mse
        );
        assert!(rep_2x.prefix_overrides[1] && rep_2x.prefix_overrides[2]);
        assert!(model_2x.tier_overrides.iter().all(|o| o.is_some()));
    }

    #[test]
    fn test_pass3_multi_quad_wet_op_t_per_tier_parity_with_vm() {
        use crate::solver::pass5_emit::{Pass5EmitConfig, encode_model_to_dnam_bin};
        use dnam_vm::math::DefaultMathBackend;
        use dnam_vm::{SonaVm, Tier};

        let runner = TrainRunner::cpu();
        let n = 1_024_usize;
        let sr = 48_000.0_f64;
        let in_l: Vec<f64> = (0..n)
            .map(|t| 0.35 * (core::f64::consts::TAU * 330.0 * (t as f64) / sr).sin())
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|t| 0.30 * (core::f64::consts::TAU * 490.0 * (t as f64) / sr).cos())
            .collect();

        let mut teacher = SonaModelF64::new(sr);
        teacher.active_fir_taps = 32;
        teacher.direct_s2_u_gain = [0.65, -0.45];
        teacher.transport_quads[0].delay_samples = [19.0, 29.0, 37.0, 43.0];
        teacher.transport_quads[0].input_gains = [0.4, -0.25, 0.2, 0.15];
        teacher.transport_quads[0].wet_tap_l = [0.35, 0.0, 0.2, 0.0];
        teacher.transport_quads[0].wet_tap_r = [0.0, -0.3, 0.0, 0.25];
        teacher.transport_quads[1].delay_samples = [53.0, 61.0, 71.0, 79.0];
        teacher.transport_quads[1].input_gains = [0.3, 0.3, -0.2, 0.2];
        teacher.transport_quads[1].wet_tap_l = [0.3, 0.0, -0.15, 0.0];
        teacher.transport_quads[1].wet_tap_r = [0.0, 0.2, 0.0, 0.35];
        teacher.tank_dry_mix = 1.0;

        // Synthesize teacher target via Lite (1 quad) -> notice Ultra differs due to quad[1]!
        let teacher_bin = encode_model_to_dnam_bin(&teacher, Pass5EmitConfig::default()).unwrap();
        let mut vm_lite =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&teacher_bin, Tier::Lite, sr as f32)
                .unwrap();
        let lat = vm_lite.get_latency_samples();
        let mut x32_l: Vec<f32> = in_l.iter().map(|&v| v as f32).collect();
        let mut x32_r: Vec<f32> = in_r.iter().map(|&v| v as f32).collect();
        x32_l.resize(n + lat, 0.0);
        x32_r.resize(n + lat, 0.0);
        let (mut lite_l, mut lite_r) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
        vm_lite
            .process_block(&x32_l, &x32_r, &mut lite_l, &mut lite_r)
            .unwrap();

        let tgt_l: Vec<f64> = lite_l[lat..lat + n].iter().map(|&v| f64::from(v)).collect();
        let tgt_r: Vec<f64> = lite_r[lat..lat + n].iter().map(|&v| f64::from(v)).collect();

        let mut student = teacher.clone();
        student.direct_s2_u_gain = [0.0; 2];
        let rep = run_pass3_varpro_readout(&runner, &mut student, &in_l, &in_r, &tgt_l, &tgt_r, 64)
            .unwrap();
        assert!(rep.tier_mse[0] < 1.0e-5, "lite mse={}", rep.tier_mse[0]);
        assert!(rep.prefix_overrides[1]);

        let student_bin = encode_model_to_dnam_bin(&student, Pass5EmitConfig::default()).unwrap();
        let mut vm_stu_lite =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&student_bin, Tier::Lite, sr as f32)
                .unwrap();
        let (mut sl, mut sr_out) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
        vm_stu_lite
            .process_block(&x32_l, &x32_r, &mut sl, &mut sr_out)
            .unwrap();
        let err: f64 = (128..n)
            .map(|t| {
                (f64::from(lite_l[lat + t] - sl[lat + t])).powi(2)
                    + (f64::from(lite_r[lat + t] - sr_out[lat + t])).powi(2)
            })
            .sum::<f64>();
        let sig: f64 = (128..n)
            .map(|t| f64::from(lite_l[lat + t]).powi(2) + f64::from(lite_r[lat + t]).powi(2))
            .sum::<f64>();
        assert!(err / sig.max(1.0e-12) < 1.0e-5, "nesr={}", err / sig);
    }

    #[test]
    fn test_pass3_lti_op_t_shift_invariance_matches_direct_per_column_eval() {
        let sr = 48_000.0_f64;
        let n = 1_024_usize;
        let w = 64_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| 0.35 * ((t as f64) * 0.07).sin() + 0.15 * ((t as f64) * 0.41).cos())
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|t| 0.30 * ((t as f64) * 0.11).cos() - 0.10 * ((t as f64) * 0.29).sin())
            .collect();

        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 64;
        model.pre_conv_u_gain = [1.0, 1.0];
        model.tank_dry_mix = 1.0;
        model.transport_quads[0].delay_samples = [45.0, 57.0, 73.0, 91.0];
        model.transport_quads[0].input_gains = [1.0, 1.0, 1.0, 1.0];
        model.transport_quads[0].wet_tap_l = [0.24, 0.0, -0.14, 0.0];
        model.transport_quads[0].wet_tap_r = [0.0, 0.22, 0.0, 0.12];
        model.transport_quads[0].g_loop = 0.0;

        let fset_lti = build_pass3_feature_sets(
            &TrainRunner::cpu(),
            &mut model,
            &StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &in_l,
                target_r: &in_r,
            },
            w,
            Pass3VarProOptions::default(),
        )
        .unwrap();

        let m = n - w;
        let n_eff = fset_lti.raw_l_col0.len();
        let w_eff = w + (n_eff - n);
        let pre_filt_l = apply_op_t_series_channel_bank(&model, &fset_lti.raw_l_col0, false, 4);
        let col0_off = 2 + 16 * 3;
        for k in 0..32 {
            let mut tap_col = vec![0.0_f64; n_eff];
            tap_col[k..n_eff].copy_from_slice(&fset_lti.raw_l_col0[..(n_eff - k)]);
            let direct = apply_op_t_series_channel_bank(&model, &tap_col, false, 4);
            for t in 0..m {
                let got = fset_lti.feats_l_post[(col0_off + k) * m + t];
                assert_eq!(got, direct[w_eff + t] as f32);
                assert_eq!(
                    got,
                    if w_eff + t >= k {
                        pre_filt_l[w_eff + t - k] as f32
                    } else {
                        0.0
                    }
                );
            }
        }
    }

    #[test]
    fn test_pass3_linear_residual_preserves_low_drive_core_wro_and_polishes_ltas() {
        use crate::losses::canonical_ltas_33_centers_hz;

        let runner = TrainRunner::cpu();
        let n = 4_096_usize;
        let w = 64_usize;
        let sr = 48_000.0_f64;
        let centers = canonical_ltas_33_centers_hz();
        let make_sig = |phase: f64| -> Vec<f64> {
            (0..n)
                .map(|t| {
                    let sec = (t as f64) / sr;
                    let env =
                        0.25 + 0.75 * (0.5 - 0.5 * (core::f64::consts::TAU * 3.0 * sec).cos());
                    let tones: f64 = centers
                        .iter()
                        .enumerate()
                        .map(|(b, &fc)| {
                            0.045
                                * (core::f64::consts::TAU * fc * sec + phase + 0.37 * (b as f64))
                                    .sin()
                        })
                        .sum();
                    env * tones
                })
                .collect()
        };
        let in_l = make_sig(0.0);
        let in_r = make_sig(0.7);

        let mut oracle = SonaModelF64::new(sr);
        oracle.active_fir_taps = 64;
        oracle.pre_conv_u_gain = [1.0, 1.0];
        oracle.direct_s2_u_gain = [0.75, 0.75];
        oracle.fir_l[2] = 0.14;
        oracle.fir_l[6] = -0.05;
        oracle.fir_r[2] = 0.14;
        oracle.fir_r[6] = -0.05;
        oracle.core_quads[0].tone_dir = [1.0, 0.0, 0.0, 0.0];
        oracle.core_quads[0].adaa_drive = [0.35, 0.5, 1.0, 2.0];
        oracle.w_ro[0][6] = 0.35;
        oracle.w_ro[0][7] = 0.35;

        let ref_buf = crate::solver::pass2_opt::eval::eval_model_pass2_audio(
            &runner, &oracle, &in_l, &in_r, 4,
        )
        .unwrap();
        let mut student = oracle.clone();
        student.direct_s2_u_gain = [0.20, 0.20];
        student.fir_l.fill(0.0);
        student.fir_r.fill(0.0);

        let _rep = run_pass3_varpro_readout(
            &runner,
            &mut student,
            &in_l,
            &in_r,
            &ref_buf.pred_l,
            &ref_buf.pred_r,
            w,
        )
        .unwrap();

        let post_nl: f64 = student.w_ro[0][6].abs() + student.w_ro[0][7].abs();
        assert!(
            post_nl > 0.25,
            "expected Pass 3 to preserve CoreQuad[0] w_ro against linear FIR ridge, got L={} R={}",
            student.w_ro[0][6],
            student.w_ro[0][7]
        );
        let mut cache = crate::perceptual::uatt::UattCertTargetCache::new(
            &in_l[w..n],
            &ref_buf.pred_l[w..n],
            &ref_buf.pred_r[w..n],
            sr,
            0.0,
        )
        .unwrap();
        let (_, dyn_db, ltas_db) = residual::eval_tier_cert_pl_dyn_ltas(
            &runner,
            &student,
            &StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &ref_buf.pred_l,
                target_r: &ref_buf.pred_r,
            },
            w,
            3,
            &mut cache,
            Pass3VarProOptions::default(),
        )
        .unwrap();
        assert!(ltas_db <= 0.10, "expected ltas_db <= 0.10, got {ltas_db}");
        assert!(dyn_db <= 0.35, "expected dyn_db <= 0.35, got {dyn_db}");
    }
}
