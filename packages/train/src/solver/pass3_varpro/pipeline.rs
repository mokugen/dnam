//! Inner Pass-3 nested `VarPro` stereo readout solver pipeline (`ro_pole_48k` 1-D sweep,
//! per-tier `Op-T` / `EMR` / `LTAS KKT` refinement, inheritance gating, and `2× -> 1×` fallback).

use crate::control::stability::MAX_RO_POLE_48K_F64;
use crate::error::TrainError;
use crate::linalg::varpro::assemble_ozaki_normal_equations;
use crate::runner::{ActiveComputeBackend, TrainRunner};
use crate::wide_gram::hash_gram_input_v3_f32;

use super::super::model::cascade::downsample_lane_2x_f64;
use super::super::model::{SonaModelF64, StereoTrainingPairs};
use super::super::pass2_opt::op_t_quad::has_wet_op_t_output;
use super::features::{
    TIER_KAUTZ_CAPS, apply_op_t_series_channel_bank, build_pass3_feature_sets, eval_highpass_pole,
    has_higher_tier_wet_op_t,
};
use super::ro_sweep::{build_per_tier_rhs, sweep_ro_pole_48k_joint_stereo};
use super::spectral_refine::{
    ChannelSpectralCtx, eval_total_pred_erb36_tilt_db, eval_total_pred_welch33_tilt_db,
    reconstruct_total_pred, refine_channel_tier_emr_and_ltas_kkt, solve_bounded_uplo_u,
};
use super::tier_gate;
use super::tier_opt_sol::{TierOptChannelSol, TierOptSolveInputs, solve_tier_opt_channel_sol};
use super::{Pass3VarProOptions, Pass3VarProReport};

pub(super) fn eval_hp_post_for_ro(
    model: &SonaModelF64,
    raw_1x: &[f64],
    raw_2x: Option<&[f64]>,
    ro_48k: f64,
    w: usize,
    is_right: bool,
    active_opt: usize,
) -> Vec<f32> {
    let n = raw_1x.len();
    let w_eff = w + if raw_2x.is_some() {
        dnam_kernels::CORE_OS_LIVE_LATENCY_1X
    } else {
        0
    };
    let m = n.saturating_sub(w_eff);
    if ro_48k <= 0.0 {
        return vec![0.0_f32; m];
    }
    let rho_base = 48_000.0 / model.sample_rate_hz.max(8_000.0);
    let rho_core = if raw_2x.is_some() {
        0.5 * rho_base
    } else {
        rho_base
    };
    let ro_core = ro_48k.powf(rho_core).clamp(0.0, MAX_RO_POLE_48K_F64);
    let hp_sig = if let Some(r2x) = raw_2x {
        let hp_2x = eval_highpass_pole(r2x, ro_core);
        downsample_lane_2x_f64(&hp_2x)
    } else {
        eval_highpass_pole(raw_1x, ro_core)
    };
    let eff = apply_op_t_series_channel_bank(model, &hp_sig, is_right, active_opt);
    eff[w_eff..n].iter().map(|&v| v as f32).collect()
}

#[derive(Clone, Copy)]
pub(super) struct Pass3InnerOutcome {
    pub report_lite_1x: bool,
    pub lite_mse: f64,
    pub full_mse: f64,
    pub ultra_mse: f64,
    pub lite_hf_mse: f64,
    pub full_hf_mse: f64,
}

pub(super) fn run_pass3_varpro_readout_inner(
    runner: &TrainRunner,
    model: &mut SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    w: usize,
    options: Pass3VarProOptions,
) -> Result<(Pass3VarProReport, Pass3InnerOutcome), TrainError> {
    let (in_l, in_r, target_l, target_r) = (pairs.in_l, pairs.in_r, pairs.target_l, pairs.target_r);
    let n = in_l
        .len()
        .min(in_r.len())
        .min(target_l.len())
        .min(target_r.len());
    let m = n - w;

    model.ro_pole_48k = 0.0;
    model.pre_conv_hp_gain = [0.0, 0.0];
    let pairs_n = StereoTrainingPairs {
        in_l: &in_l[..n],
        in_r: &in_r[..n],
        target_l: &target_l[..n],
        target_r: &target_r[..n],
    };
    let mut fset = build_pass3_feature_sets(runner, model, &pairs_n, w, options)?;
    let total_dim = fset.dims[3];
    let force_wide192 = matches!(
        runner.active_backend(),
        ActiveComputeBackend::CpuSimd { .. }
    );

    let (base_gl, base_rl_v) = assemble_ozaki_normal_equations(
        runner,
        &fset.feats_l_post,
        &fset.tgts_l_post,
        m,
        total_dim,
        1,
        force_wide192,
    )?;
    let (base_gr, base_rr_v) = assemble_ozaki_normal_equations(
        runner,
        &fset.feats_r_post,
        &fset.tgts_r_post,
        m,
        total_dim,
        1,
        force_wide192,
    )?;
    let base_rl: Vec<f64> = base_rl_v.into_iter().map(|v| v[0]).collect();
    let base_rr: Vec<f64> = base_rr_v.into_iter().map(|v| v[0]).collect();

    let (best_gram_l, best_rhs_l, best_gram_r, best_rhs_r) = if options.suppress_direct_s2_linear {
        model.ro_pole_48k = 0.0;
        (base_gl, base_rl, base_gr, base_rr)
    } else {
        let sweep =
            sweep_ro_pole_48k_joint_stereo(model, &fset, &base_gl, &base_rl, &base_gr, &base_rr, w);
        model.ro_pole_48k = sweep.best_ro.clamp(0.0, MAX_RO_POLE_48K_F64);
        fset.feats_l_post[m..(2 * m)].copy_from_slice(&sweep.best_hp_l);
        fset.feats_r_post[m..(2 * m)].copy_from_slice(&sweep.best_hp_r);
        (
            sweep.best_gram_l,
            sweep.best_rhs_l,
            sweep.best_gram_r,
            sweep.best_rhs_r,
        )
    };

    let active_k = model.active_kautz_pairs.min(model.kautz.len());
    let rhs_l_tiers = build_per_tier_rhs(
        model,
        &fset.feats_l_post,
        &fset,
        &best_rhs_l,
        active_k,
        false,
    );
    let rhs_r_tiers = build_per_tier_rhs(
        model,
        &fset.feats_r_post,
        &fset,
        &best_rhs_r,
        active_k,
        true,
    );

    // Solve `1x` Lite independently whenever `oversample_upper_tiers_2x` is enabled.
    let lite_1x_sol = if let (Some(fl), Some(fr), Some(tl), Some(tr)) = (
        fset.lite_1x_l_post.as_mut(),
        fset.lite_1x_r_post.as_mut(),
        fset.lite_1x_tgts_l_post.as_ref(),
        fset.lite_1x_tgts_r_post.as_ref(),
    ) {
        Some(solve_tier_opt_channel_sol(
            runner,
            model,
            TierOptSolveInputs {
                fl,
                fr,
                tl,
                tr,
                raw_l: &fset.lite_1x_raw_l,
                raw_r: &fset.lite_1x_raw_r,
                raw_l_2x: None,
                raw_r_2x: None,
                dim_t: fset.dims[0],
                active_opt: 1,
                w,
                force_wide192,
            },
        )?)
    } else {
        None
    };

    // Solve lower tiers `[Lite, Full, Pro]` with their exact `active_opt = ti + 1` features
    // whenever any higher transport quad has wet `Op-T` output.
    let mut tier_opt_sol: [Option<TierOptChannelSol>; 3] = [None, None, None];
    for (ti, slot) in tier_opt_sol.iter_mut().enumerate() {
        if let Some((fl_t, fr_t)) = fset.tier_opt_feats_post[ti].as_mut() {
            let tl = &fset.tier_tgts_l_prefix[ti][..];
            let tr = &fset.tier_tgts_r_prefix[ti][..];
            *slot = Some(solve_tier_opt_channel_sol(
                runner,
                model,
                TierOptSolveInputs {
                    fl: fl_t,
                    fr: fr_t,
                    tl,
                    tr,
                    raw_l: &fset.raw_l_col0,
                    raw_r: &fset.raw_r_col0,
                    raw_l_2x: fset.raw_l_2x.as_deref(),
                    raw_r_2x: fset.raw_r_2x.as_deref(),
                    dim_t: fset.dims[ti],
                    active_opt: ti + 1,
                    w,
                    force_wide192,
                },
            )?);
        }
    }

    let mut wl_tiers = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut wr_tiers = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut rel_l_tiers = [1.0e-5_f64; 4];
    let mut rel_r_tiers = [1.0e-5_f64; 4];
    for (ti, &dim_t) in fset.dims.iter().enumerate() {
        if ti < 3
            && let Some(ref ts) = tier_opt_sol[ti]
        {
            wl_tiers[ti] = ts.wl.clone();
            wr_tiers[ti] = ts.wr.clone();
            rel_l_tiers[ti] = ts.rl_ridge;
            rel_r_tiers[ti] = ts.rr_ridge;
        } else {
            let (wl, rdl) = solve_bounded_uplo_u(
                &best_gram_l,
                &rhs_l_tiers[ti],
                dim_t,
                model.ro_pole_48k,
                model.sample_rate_hz,
            )?;
            let (wr, rdr) = solve_bounded_uplo_u(
                &best_gram_r,
                &rhs_r_tiers[ti],
                dim_t,
                model.ro_pole_48k,
                model.sample_rate_hz,
            )?;
            wl_tiers[ti] = wl;
            wr_tiers[ti] = wr;
            rel_l_tiers[ti] = rdl;
            rel_r_tiers[ti] = rdr;
        }
    }

    for ti in 0..4 {
        if ti == 0 {
            model.prefix_override_needed[0] = false;
            continue;
        }
        let dim_t = fset.dims[ti];
        let diff_l = (0..dim_t)
            .map(|c| (wl_tiers[ti][c] - wl_tiers[3][c]).abs())
            .fold(0.0_f64, f64::max);
        let diff_r = (0..dim_t)
            .map(|c| (wr_tiers[ti][c] - wr_tiers[3][c]).abs())
            .fold(0.0_f64, f64::max);
        let norm_t = wl_tiers[ti]
            .iter()
            .chain(&wr_tiers[ti])
            .map(|&v| v.abs())
            .fold(1.0_f64, f64::max);
        model.prefix_override_needed[ti] = active_k > TIER_KAUTZ_CAPS[ti - 1]
            || has_higher_tier_wet_op_t(model, ti)
            || has_wet_op_t_output(&model.transport_quads[ti])
            || diff_l.max(diff_r) > 1.0e-3 * norm_t;
    }
    let emit_prefix_overrides = model.prefix_override_needed[1..].iter().any(|&v| v);

    let welch_l =
        crate::losses::Welch33TargetCache::new(&pairs_n.target_l[w..n], 0, model.sample_rate_hz)?;
    let welch_r =
        crate::losses::Welch33TargetCache::new(&pairs_n.target_r[w..n], 0, model.sample_rate_hz)?;
    let erb_l = crate::perceptual::uatt::UattCertTargetCache::new(
        &pairs_n.in_l[w..n],
        &pairs_n.target_l[w..n],
        &pairs_n.target_l[w..n],
        model.sample_rate_hz,
        0.0,
    )
    .ok()
    .map(core::cell::RefCell::new);
    let erb_r = crate::perceptual::uatt::UattCertTargetCache::new(
        &pairs_n.in_r[w..n],
        &pairs_n.target_r[w..n],
        &pairs_n.target_r[w..n],
        model.sample_rate_hz,
        0.0,
    )
    .ok()
    .map(core::cell::RefCell::new);
    let mut erb_stereo = crate::perceptual::uatt::UattCertTargetCache::new(
        &pairs_n.in_l[w..n],
        &pairs_n.target_l[w..n],
        &pairs_n.target_r[w..n],
        model.sample_rate_hz,
        0.0,
    )
    .ok();
    let raw_l_post: Vec<f32> = pairs_n.target_l[w..n].iter().map(|&v| v as f32).collect();
    let raw_r_post: Vec<f32> = pairs_n.target_r[w..n].iter().map(|&v| v as f32).collect();
    let mut tier_mse = [0.0_f64; 4];
    let mut tier_hf_mse = [0.0_f64; 2];
    let mut prev_tier_sol: Option<tier_gate::PrevTierSol> = None;
    for (ti, &dim_t) in fset.dims.iter().enumerate() {
        let (
            wl_init,
            gl_ref,
            rl_ref,
            rl_rel,
            fl_ref,
            tl_ref,
            wr_init,
            gr_ref,
            rr_ref,
            rr_rel,
            fr_ref,
            tr_ref,
        ) = if ti == 0
            && let Some(ref s1x) = lite_1x_sol
            && let (Some(fl), Some(fr), Some(tl), Some(tr)) = (
                fset.lite_1x_l_post.as_deref(),
                fset.lite_1x_r_post.as_deref(),
                fset.lite_1x_tgts_l_post.as_deref(),
                fset.lite_1x_tgts_r_post.as_deref(),
            ) {
            (
                &s1x.wl[..],
                &s1x.gl[..],
                &s1x.rl[..],
                s1x.rl_ridge,
                fl,
                tl,
                &s1x.wr[..],
                &s1x.gr[..],
                &s1x.rr[..],
                s1x.rr_ridge,
                fr,
                tr,
            )
        } else if ti < 3
            && let Some(ref ts) = tier_opt_sol[ti]
            && let Some((ref fl_t, ref fr_t)) = fset.tier_opt_feats_post[ti]
        {
            (
                &ts.wl[..],
                &ts.gl[..],
                &ts.rl[..],
                ts.rl_ridge,
                &fl_t[..],
                fset.tier_tgts_l(ti),
                &ts.wr[..],
                &ts.gr[..],
                &ts.rr[..],
                ts.rr_ridge,
                &fr_t[..],
                fset.tier_tgts_r(ti),
            )
        } else {
            (
                &wl_tiers[ti][..],
                &best_gram_l[..],
                &rhs_l_tiers[ti][..],
                rel_l_tiers[ti],
                &fset.feats_l_post[..],
                fset.tier_tgts_l(ti),
                &wr_tiers[ti][..],
                &best_gram_r[..],
                &rhs_r_tiers[ti][..],
                rel_r_tiers[ti],
                &fset.feats_r_post[..],
                fset.tier_tgts_r(ti),
            )
        };
        let l_match = tl_ref.len() == raw_l_post.len();
        let wl_refined = refine_channel_tier_emr_and_ltas_kkt(
            wl_init,
            dim_t,
            ti,
            &ChannelSpectralCtx {
                gram: gl_ref,
                rhs: rl_ref,
                feats_post: fl_ref,
                tgts_post: tl_ref,
                raw_target_post: l_match.then_some(&raw_l_post[..]),
                welch_cache: l_match.then_some(&welch_l),
                erb_cache: erb_l.as_ref().filter(|_| l_match),
                sr_hz: model.sample_rate_hz,
                ro_pole_48k: model.ro_pole_48k,
                active_fir_taps: fset.active_fir_taps,
                emit_prefix_overrides,
                used_rel: rl_rel,
            },
        );
        let r_match = tr_ref.len() == raw_r_post.len();
        let wr_refined = refine_channel_tier_emr_and_ltas_kkt(
            wr_init,
            dim_t,
            ti,
            &ChannelSpectralCtx {
                gram: gr_ref,
                rhs: rr_ref,
                feats_post: fr_ref,
                tgts_post: tr_ref,
                raw_target_post: r_match.then_some(&raw_r_post[..]),
                welch_cache: r_match.then_some(&welch_r),
                erb_cache: erb_r.as_ref().filter(|_| r_match),
                sr_hz: model.sample_rate_hz,
                ro_pole_48k: model.ro_pole_48k,
                active_fir_taps: fset.active_fir_taps,
                emit_prefix_overrides,
                used_rel: rr_rel,
            },
        );
        let same_basis = ti >= 1
            && (ti >= 2 || lite_1x_sol.is_none())
            && tier_opt_sol[ti - 1].is_none()
            && (ti == 3 || tier_opt_sol[ti].is_none())
            && active_k <= TIER_KAUTZ_CAPS[ti - 1];
        let cur_ltas_l = if l_match {
            let wt = eval_total_pred_welch33_tilt_db(
                &welch_l,
                &raw_l_post,
                tl_ref,
                fl_ref,
                &wl_refined,
                false,
            )
            .0;
            let erb_t = erb_l.as_ref().map_or(0.0, |cell| {
                eval_total_pred_erb36_tilt_db(
                    &mut cell.borrow_mut(),
                    &raw_l_post,
                    tl_ref,
                    fl_ref,
                    &wl_refined,
                )
                .0
            });
            wt.max(erb_t)
        } else {
            0.0
        };
        let cur_ltas_r = if r_match {
            let wt = eval_total_pred_welch33_tilt_db(
                &welch_r,
                &raw_r_post,
                tr_ref,
                fr_ref,
                &wr_refined,
                false,
            )
            .0;
            let erb_t = erb_r.as_ref().map_or(0.0, |cell| {
                eval_total_pred_erb36_tilt_db(
                    &mut cell.borrow_mut(),
                    &raw_r_post,
                    tr_ref,
                    fr_ref,
                    &wr_refined,
                )
                .0
            });
            wt.max(erb_t)
        } else {
            0.0
        };
        let cur_uatt = if l_match
            && r_match
            && let Some(ref mut stereo_cache) = erb_stereo
        {
            let m_post = raw_l_post.len();
            let pred_l = reconstruct_total_pred(&raw_l_post, tl_ref, fl_ref, &wl_refined, m_post);
            let pred_r = reconstruct_total_pred(&raw_r_post, tr_ref, fr_ref, &wr_refined, m_post);
            stereo_cache.eval_fast_cert_cached(&pred_l, &pred_r).ok()
        } else {
            None
        };
        tier_gate::commit_tier_with_inheritance(
            model,
            tier_gate::TierCommitCtx {
                ti,
                dim_t,
                active_fir_taps: fset.active_fir_taps,
                pc_gain: fset.pc_gain,
                emit_prefix_overrides,
                same_basis,
                cur_ltas_db: cur_ltas_l.max(cur_ltas_r),
                cur_uatt,
                fl_ref,
                tl_ref,
                fr_ref,
                tr_ref,
            },
            wl_refined,
            wr_refined,
            tier_gate::TierCommitState {
                prev_sol: &mut prev_tier_sol,
                tier_mse: &mut tier_mse[ti],
                tier_hf_mse: &mut tier_hf_mse,
            },
        );
    }

    let mut feats_row_major = vec![0.0_f32; m * total_dim];
    for t in 0..m {
        for c in 0..total_dim {
            feats_row_major[t * total_dim + c] = fset.feats_l_post[c * m + t];
        }
    }
    let ones = vec![1.0_f64; m];
    let stat_gram_digest = hash_gram_input_v3_f32(total_dim, &feats_row_major, &ones, 1);

    let outcome = Pass3InnerOutcome {
        report_lite_1x: lite_1x_sol.is_some(),
        lite_mse: tier_mse[0],
        full_mse: tier_mse[1],
        ultra_mse: tier_mse[3],
        lite_hf_mse: tier_hf_mse[0],
        full_hf_mse: tier_hf_mse[1],
    };
    Ok((
        Pass3VarProReport {
            ro_pole_48k: model.ro_pole_48k,
            tier_mse,
            prefix_overrides: model.prefix_override_needed,
            stat_gram_digest,
        },
        outcome,
    ))
}

pub(super) fn run_pass3_varpro_readout_with_os2x_fallback(
    runner: &TrainRunner,
    model: &mut SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    w: usize,
    options: Pass3VarProOptions,
) -> Result<(Pass3VarProReport, Pass3InnerOutcome), TrainError> {
    let n = pairs
        .in_l
        .len()
        .min(pairs.in_r.len())
        .min(pairs.target_l.len())
        .min(pairs.target_r.len());
    let m = n - w;
    let (report_2x, outcome_2x) = run_pass3_varpro_readout_inner(runner, model, pairs, w, options)?;
    let inv_cnt = 1.0 / (m as f64);
    let tgt_var = 0.5
        * (pairs.target_l[w..n].iter().map(|&v| v * v).sum::<f64>()
            + pairs.target_r[w..n].iter().map(|&v| v * v).sum::<f64>())
        * inv_cnt;
    let eps_floor = (1.0e-7 * tgt_var).max(1.0e-12);
    if model.oversample_upper_tiers_2x
        && outcome_2x.report_lite_1x
        && (outcome_2x.full_mse > outcome_2x.lite_mse * 1.05 + eps_floor
            || outcome_2x.ultra_mse > outcome_2x.lite_mse * 1.05 + eps_floor
            || outcome_2x.full_hf_mse > outcome_2x.lite_hf_mse * 1.10 + eps_floor)
    {
        model.oversample_upper_tiers_2x = false;
        model.tier_overrides = [None, None, None, None];
        return run_pass3_varpro_readout_inner(runner, model, pairs, w, options);
    }
    Ok((report_2x, outcome_2x))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::perceptual::UattEvaluator;
    use crate::runner::TrainRunner;
    use crate::solver::pass1_probe::{Pass1ProbeConfig, run_pass1_probe_with_hint};
    use crate::solver::pass3_varpro::run_pass3_varpro_readout;
    use crate::solver::pass5_emit::{Pass5EmitConfig, run_pass5_emit_and_certify};

    #[test]
    fn test_pass3_lti_4tap_erb36_ltas_below_010() {
        let sr = 48_000.0_f64;
        let n = 8_192_usize;
        let w = 128_usize;
        let mut in_l = vec![0.0_f64; n];
        let mut rng = 0x5A17_C0DE_1234_5678_u64;
        for (i, dst) in in_l.iter_mut().enumerate() {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let white = ((rng >> 33) as f64) / ((1_u64 << 31) as f64) - 1.0;
            let t = (i as f64) / sr;
            *dst = 0.20 * white
                + 0.12 * (TAU * 110.0 * t).sin()
                + 0.10 * (TAU * 1_200.0 * t).sin()
                + 0.10 * (TAU * 16_500.0 * t).sin()
                + 0.08 * (TAU * 18_500.0 * t).sin();
        }
        let in_r = in_l.clone();
        let mut tgt_l = vec![0.0_f64; n];
        let mut tgt_r = vec![0.0_f64; n];
        for t in 0..n {
            tgt_l[t] = 0.72 * in_l[t] + if t >= 2 { 0.14 * in_l[t - 2] } else { 0.0 };
            tgt_r[t] = (if t >= 1 { 0.68 * in_l[t - 1] } else { 0.0 })
                - (if t >= 3 { 0.11 * in_l[t - 3] } else { 0.0 });
        }

        let runner = TrainRunner::cpu();
        let mut model = run_pass1_probe_with_hint(
            &in_l,
            &in_r,
            &tgt_l,
            &tgt_r,
            Pass1ProbeConfig {
                sample_rate_hz: sr,
                max_fir_taps: 128,
                max_kautz_pairs: 32,
                hint: None,
            },
        )
        .unwrap()
        .model;
        let p2_cfg = crate::solver::pass2_opt::Pass2OptConfig {
            num_prescreen_seeds: 16,
            top_k_seeds: 1,
            max_epochs: 2,
            sample_rate_hz: sr,
            warmup_frames: w,
            active_quads: 10,
            use_progressive_matryoshka: true,
            adamw_steps: 4,
            ssbroyden_block_iters: 2,
            diminishing_patience: 2,
            qat_polish_steps: 1,
            ..crate::solver::pass2_opt::Pass2OptConfig::browser_webgpu(sr, w)
        };
        let p2_pairs = crate::solver::model::StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let mut p2_clone = model.clone();
        let p2_out = crate::solver::pass2_opt::run_pass2_optimize(
            &runner,
            &mut p2_clone,
            &p2_pairs,
            p2_cfg,
            None,
        )
        .unwrap();
        assert!(
            p2_clone
                .core_quads
                .iter()
                .all(|q| q.adaa_drive.iter().all(|&d| d.abs() <= 1.0e-12)),
            "Pass 2 must keep LTI 4-tap linear-only (best_besr={:.2})",
            p2_out.best_besr_db
        );
        model.oversample_upper_tiers_2x = false;
        let rep =
            run_pass3_varpro_readout(&runner, &mut model, &in_l, &in_r, &tgt_l, &tgt_r, w).unwrap();
        let p5 = run_pass5_emit_and_certify(
            &mut model,
            &in_l,
            &in_r,
            &tgt_l,
            &tgt_r,
            w,
            Pass5EmitConfig::default(),
        )
        .unwrap();

        let eval_l =
            UattEvaluator::new(&in_l[w..n], &tgt_l[w..n], &tgt_l[w..n], sr, 0.0, false).unwrap();
        let mut ws_l = eval_l.new_workspace();
        let mut ltas_l = [0.0_f64; 4];
        let mut pl_l = [0.0_f64; 4];
        for (ti, tier) in [
            dnam_vm::Tier::Lite,
            dnam_vm::Tier::Full,
            dnam_vm::Tier::Pro,
            dnam_vm::Tier::Ultra,
        ]
        .into_iter()
        .enumerate()
        {
            let pred = &p5.vm_renders[ti].0[w..n];
            let sum = eval_l
                .evaluate_with_workspace(tier, pred, pred, false, &mut ws_l)
                .unwrap();
            ltas_l[ti] = sum.domains.tone_ltas_db;
            pl_l[ti] = sum.domains.phase_lock_db;
        }
        assert!(
            ltas_l[3] <= 0.10,
            "Ultra ch0 tone_ltas_db={:.4} > 0.10 (active_fir_taps={}, active_k={}, ltas={ltas_l:?}, pl={pl_l:?}, rep_mse={:?}, ov={:?})",
            ltas_l[3],
            model.active_fir_taps,
            model.active_kautz_pairs,
            rep.tier_mse,
            model.prefix_override_needed,
        );
    }
}
