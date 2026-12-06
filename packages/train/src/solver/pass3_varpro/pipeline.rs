//! Inner Pass-3 nested `VarPro` stereo readout solver pipeline (`ro_pole_48k` 1-D sweep,
//! `G_ERB` 36-band whitening, coherence gating, per-tier `Op-T` / `EMR` / `ERB-36 KKT`
//! refinement, inheritance gating, and unwhitened narrowband fallback).

use crate::control::stability::MAX_RO_POLE_48K_F64;
use crate::error::TrainError;
use crate::perceptual::is_phase_coherent;
use crate::perceptual::uatt::{UattCertTargetCache, UattFastCertMetrics};
use crate::runner::{ActiveComputeBackend, TrainRunner};

use super::super::model::cascade::downsample_lane_2x_f64;
use super::super::model::{SonaModelF64, StereoTrainingPairs};
use super::super::pass2_opt::op_t_quad::has_wet_op_t_output;
use super::cond_metric::gram_cholesky_cond_est_uplo_u;
use super::erb_whitening::ErbWhiteningFilter;
use super::features::fir_basis::ensure_weights_fir_vm_dc_safe;
use super::features::{
    StereoFeatureSet, TIER_KAUTZ_CAPS, apply_op_t_series_channel_bank, build_pass3_feature_sets,
    eval_highpass_pole, has_higher_tier_wet_op_t,
};
use super::ro_sweep::{RoSweepInputs, build_per_tier_rhs, sweep_ro_pole_48k_joint_stereo};
use super::spectral_refine::{
    ChannelSpectralCtx, LinearFirCheck, eval_total_pred_erb36_tilt_db, reconstruct_total_pred,
    refine_channel_tier_emr_and_ltas_kkt, solve_bounded_uplo_u_with_fir,
};
use super::tier_gate;
use super::tier_opt_sol::{TierOptChannelSol, TierOptSolveInputs, solve_tier_opt_channel_sol};
use super::{Pass3VarProOptions, Pass3VarProReport};

mod unwhitened_and_incoherent;

use unwhitened_and_incoherent::{
    assemble_with_cpu_fallback, compute_pre_readout_cond_number, compute_stat_gram_digest,
    post_readout_cond_with_ridge, raw_target_variance, reset_fset_ro_hp_cols,
    run_incoherent_preserve_pass2, should_prefer_unwhitened_pass3, should_try_unwhitened_fallback,
};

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

#[derive(Clone)]
pub(super) struct Pass3InnerOutcome {
    pub tier_uatt: [Option<UattFastCertMetrics>; 4],
}

struct WhitenedPass3State {
    w_l: Option<ErbWhiteningFilter>,
    w_r: Option<ErbWhiteningFilter>,
    feats_w_l: Vec<f32>,
    feats_w_r: Vec<f32>,
    tgts_w_l: Vec<f32>,
    tgts_w_r: Vec<f32>,
    tier_tgts_w_l: [Vec<f32>; 4],
    tier_tgts_w_r: [Vec<f32>; 4],
    tier_opt_feats_w: [Option<(Vec<f32>, Vec<f32>)>; 3],
}

fn prepare_whitened_matrices(
    fset: &StereoFeatureSet,
    erb_l: Option<&core::cell::RefCell<UattCertTargetCache>>,
    erb_r: Option<&core::cell::RefCell<UattCertTargetCache>>,
    options: Pass3VarProOptions,
) -> Result<WhitenedPass3State, TrainError> {
    let total_dim = fset.dims[3];
    let (w_l, w_r) = if let Some(el_cell) = erb_l {
        let wl = ErbWhiteningFilter::from_uatt_cache(
            &el_cell.borrow(),
            &fset.tgts_l_post,
            options.external_noise_sq,
            options.reg_coherent,
        )?;
        let wr = match erb_r {
            Some(er_cell) => ErbWhiteningFilter::from_uatt_cache(
                &er_cell.borrow(),
                &fset.tgts_r_post,
                options.external_noise_sq,
                options.reg_coherent,
            )?,
            None if fset.tgts_l_post == fset.tgts_r_post => wl.clone(),
            None => ErbWhiteningFilter::from_uatt_cache(
                &el_cell.borrow(),
                &fset.tgts_r_post,
                options.external_noise_sq,
                options.reg_coherent,
            )?,
        };
        (Some(wl), Some(wr))
    } else {
        (None, None)
    };

    let mut feats_w_l = fset.feats_l_post.clone();
    let mut feats_w_r = fset.feats_r_post.clone();
    let mut tgts_w_l = fset.tgts_l_post.clone();
    let mut tgts_w_r = fset.tgts_r_post.clone();
    if let (Some(wl), Some(wr)) = (w_l.as_ref(), w_r.as_ref()) {
        wl.filter_col_major_matrix_and_target(&mut feats_w_l, &mut tgts_w_l, total_dim)?;
        wr.filter_col_major_matrix_and_target(&mut feats_w_r, &mut tgts_w_r, total_dim)?;
    }

    let tier_tgts_w_l: [Vec<f32>; 4] = [
        w_l.as_ref().map_or_else(
            || fset.tier_tgts_l(0).to_vec(),
            |w| {
                w.filter_col_f32(fset.tier_tgts_l(0))
                    .unwrap_or_else(|_| fset.tier_tgts_l(0).to_vec())
            },
        ),
        w_l.as_ref().map_or_else(
            || fset.tier_tgts_l(1).to_vec(),
            |w| {
                w.filter_col_f32(fset.tier_tgts_l(1))
                    .unwrap_or_else(|_| fset.tier_tgts_l(1).to_vec())
            },
        ),
        w_l.as_ref().map_or_else(
            || fset.tier_tgts_l(2).to_vec(),
            |w| {
                w.filter_col_f32(fset.tier_tgts_l(2))
                    .unwrap_or_else(|_| fset.tier_tgts_l(2).to_vec())
            },
        ),
        tgts_w_l.clone(),
    ];
    let tier_tgts_w_r: [Vec<f32>; 4] = [
        w_r.as_ref().map_or_else(
            || fset.tier_tgts_r(0).to_vec(),
            |w| {
                w.filter_col_f32(fset.tier_tgts_r(0))
                    .unwrap_or_else(|_| fset.tier_tgts_r(0).to_vec())
            },
        ),
        w_r.as_ref().map_or_else(
            || fset.tier_tgts_r(1).to_vec(),
            |w| {
                w.filter_col_f32(fset.tier_tgts_r(1))
                    .unwrap_or_else(|_| fset.tier_tgts_r(1).to_vec())
            },
        ),
        w_r.as_ref().map_or_else(
            || fset.tier_tgts_r(2).to_vec(),
            |w| {
                w.filter_col_f32(fset.tier_tgts_r(2))
                    .unwrap_or_else(|_| fset.tier_tgts_r(2).to_vec())
            },
        ),
        tgts_w_r.clone(),
    ];

    let mut tier_opt_feats_w: [Option<(Vec<f32>, Vec<f32>)>; 3] = [None, None, None];
    for (ti, slot) in tier_opt_feats_w.iter_mut().enumerate() {
        if let Some((ref fl_u, ref fr_u)) = fset.tier_opt_feats_post[ti] {
            let mut fl = fl_u.clone();
            let mut fr = fr_u.clone();
            let mut tl_d = tier_tgts_w_l[ti].clone();
            let mut tr_d = tier_tgts_w_r[ti].clone();
            if let (Some(wl), Some(wr)) = (w_l.as_ref(), w_r.as_ref()) {
                wl.filter_col_major_matrix_and_target(&mut fl, &mut tl_d, fset.dims[ti])?;
                wr.filter_col_major_matrix_and_target(&mut fr, &mut tr_d, fset.dims[ti])?;
            }
            *slot = Some((fl, fr));
        }
    }

    Ok(WhitenedPass3State {
        w_l,
        w_r,
        feats_w_l,
        feats_w_r,
        tgts_w_l,
        tgts_w_r,
        tier_tgts_w_l,
        tier_tgts_w_r,
        tier_opt_feats_w,
    })
}

struct Pass3FsetSolveCtx<'a> {
    runner: &'a TrainRunner,
    raw_l_post: &'a [f32],
    raw_r_post: &'a [f32],
    erb_l: Option<&'a core::cell::RefCell<UattCertTargetCache>>,
    erb_r: Option<&'a core::cell::RefCell<UattCertTargetCache>>,
    erb_stereo: &'a mut Option<UattCertTargetCache>,
    w: usize,
    options: Pass3VarProOptions,
    force_wide192: bool,
    pre_readout_cond_number: f64,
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
    let pairs_n = StereoTrainingPairs {
        in_l: &in_l[..n],
        in_r: &in_r[..n],
        target_l: &target_l[..n],
        target_r: &target_r[..n],
    };

    if !is_phase_coherent(options.phase_coherence) {
        return run_incoherent_preserve_pass2(runner, model, &pairs_n, w, options);
    }

    let entry_ro_pole_48k = model.ro_pole_48k;
    model.ro_pole_48k = 0.0;
    model.pre_conv_hp_gain = [0.0, 0.0];
    let mut fset = build_pass3_feature_sets(runner, model, &pairs_n, w, options)?;
    let force_wide192 = matches!(
        runner.active_backend(),
        ActiveComputeBackend::CpuSimd { .. }
    );
    let pre_readout_cond_number =
        compute_pre_readout_cond_number(runner, model, &fset, entry_ro_pole_48k, w, force_wide192)?;

    let (erb_l, erb_r, mut erb_stereo) = if m >= 256 {
        let el = UattCertTargetCache::new(
            &pairs_n.in_l[w..n],
            &pairs_n.target_l[w..n],
            &pairs_n.target_l[w..n],
            model.sample_rate_hz,
            options.external_noise_sq,
        )
        .ok()
        .map(core::cell::RefCell::new);
        let er = if pairs_n.in_l[w..n] == pairs_n.in_r[w..n]
            && pairs_n.target_l[w..n] == pairs_n.target_r[w..n]
        {
            None
        } else {
            UattCertTargetCache::new(
                &pairs_n.in_r[w..n],
                &pairs_n.target_r[w..n],
                &pairs_n.target_r[w..n],
                model.sample_rate_hz,
                options.external_noise_sq,
            )
            .ok()
            .map(core::cell::RefCell::new)
        };
        let es = UattCertTargetCache::new(
            &pairs_n.in_l[w..n],
            &pairs_n.target_l[w..n],
            &pairs_n.target_r[w..n],
            model.sample_rate_hz,
            options.external_noise_sq,
        )
        .ok();
        (el, er, es)
    } else {
        (None, None, None)
    };

    let raw_l_post: Vec<f32> = pairs_n.target_l[w..n].iter().map(|&v| v as f32).collect();
    let raw_r_post: Vec<f32> = pairs_n.target_r[w..n].iter().map(|&v| v as f32).collect();
    let model_after_fset = model.clone();
    let mut ctx = Pass3FsetSolveCtx {
        runner,
        raw_l_post: &raw_l_post,
        raw_r_post: &raw_r_post,
        erb_l: erb_l.as_ref(),
        erb_r: erb_r.as_ref(),
        erb_stereo: &mut erb_stereo,
        w,
        options,
        force_wide192,
        pre_readout_cond_number,
    };
    let (rep, out, wh_applied) = solve_pass3_core_from_fset(&mut ctx, model, &mut fset, true)?;
    let raw_tgt_var = raw_target_variance(&raw_l_post, &raw_r_post);
    if wh_applied && should_try_unwhitened_fallback(&rep.tier_mse, raw_tgt_var) {
        reset_fset_ro_hp_cols(&mut fset, m);
        let mut raw_model = model_after_fset;
        let (raw_rep, raw_out, _) =
            solve_pass3_core_from_fset(&mut ctx, &mut raw_model, &mut fset, false)?;
        if should_prefer_unwhitened_pass3(
            rep.tier_mse,
            &out.tier_uatt,
            raw_rep.tier_mse,
            &raw_out.tier_uatt,
            raw_tgt_var,
            options.phase_coherence,
        ) {
            *model = raw_model;
            return Ok((raw_rep, raw_out));
        }
    }
    Ok((rep, out))
}

fn solve_pass3_core_from_fset(
    ctx: &mut Pass3FsetSolveCtx<'_>,
    model: &mut SonaModelF64,
    fset: &mut StereoFeatureSet,
    use_erb_whitening: bool,
) -> Result<(Pass3VarProReport, Pass3InnerOutcome, bool), TrainError> {
    let (runner, w, options, force_wide192) = (ctx.runner, ctx.w, ctx.options, ctx.force_wide192);
    let m = ctx.raw_l_post.len();
    let total_dim = fset.dims[3];
    let mut wh = prepare_whitened_matrices(
        fset,
        ctx.erb_l.filter(|_| use_erb_whitening),
        ctx.erb_r.filter(|_| use_erb_whitening),
        options,
    )?;
    let wh_applied = wh.w_l.is_some();
    let (base_gl, base_rl_v) = assemble_with_cpu_fallback(
        runner,
        &wh.feats_w_l,
        &wh.tgts_w_l,
        m,
        total_dim,
        force_wide192,
    )?;
    let (base_gr, base_rr_v) = assemble_with_cpu_fallback(
        runner,
        &wh.feats_w_r,
        &wh.tgts_w_r,
        m,
        total_dim,
        force_wide192,
    )?;
    let base_rl: Vec<f64> = base_rl_v.into_iter().map(|v| v[0]).collect();
    let base_rr: Vec<f64> = base_rr_v.into_iter().map(|v| v[0]).collect();

    let (best_gram_l, best_rhs_l, best_gram_r, best_rhs_r) = if options.suppress_direct_s2_linear {
        model.ro_pole_48k = 0.0;
        (base_gl, base_rl, base_gr, base_rr)
    } else {
        let sweep = sweep_ro_pole_48k_joint_stereo(&RoSweepInputs {
            model,
            fset,
            feats_w_l: &wh.feats_w_l,
            feats_w_r: &wh.feats_w_r,
            tgts_w_l: &wh.tgts_w_l,
            tgts_w_r: &wh.tgts_w_r,
            w_l: wh.w_l.as_ref(),
            w_r: wh.w_r.as_ref(),
            base_gram_l: &base_gl,
            base_rhs_l: &base_rl,
            base_gram_r: &base_gr,
            base_rhs_r: &base_rr,
            warmup: w,
        });
        model.ro_pole_48k = sweep.best_ro.clamp(0.0, MAX_RO_POLE_48K_F64);
        fset.feats_l_post[m..(2 * m)].copy_from_slice(&sweep.best_hp_l);
        fset.feats_r_post[m..(2 * m)].copy_from_slice(&sweep.best_hp_r);
        wh.feats_w_l[m..(2 * m)].copy_from_slice(&sweep.best_hp_w_l);
        wh.feats_w_r[m..(2 * m)].copy_from_slice(&sweep.best_hp_w_r);
        (
            sweep.best_gram_l,
            sweep.best_rhs_l,
            sweep.best_gram_r,
            sweep.best_rhs_r,
        )
    };

    let active_k = model.active_kautz_pairs.min(model.kautz.len());
    let tw_l_refs: [&[f32]; 4] = [
        &wh.tier_tgts_w_l[0],
        &wh.tier_tgts_w_l[1],
        &wh.tier_tgts_w_l[2],
        &wh.tier_tgts_w_l[3],
    ];
    let tw_r_refs: [&[f32]; 4] = [
        &wh.tier_tgts_w_r[0],
        &wh.tier_tgts_w_r[1],
        &wh.tier_tgts_w_r[2],
        &wh.tier_tgts_w_r[3],
    ];
    let rhs_l_tiers = build_per_tier_rhs(
        model,
        &wh.feats_w_l,
        fset,
        &tw_l_refs,
        &best_rhs_l,
        active_k,
    );
    let rhs_r_tiers = build_per_tier_rhs(
        model,
        &wh.feats_w_r,
        fset,
        &tw_r_refs,
        &best_rhs_r,
        active_k,
    );

    // Solve lower tiers `[Lite, Full, Pro]` with their exact `active_opt = ti + 1` whitened
    // features whenever any higher transport quad has wet `Op-T` output.
    let mut tier_opt_sol: [Option<TierOptChannelSol>; 3] = [None, None, None];
    for (ti, slot) in tier_opt_sol.iter_mut().enumerate() {
        if let (Some((fl_u, fr_u)), Some((fl_w, fr_w))) = (
            fset.tier_opt_feats_post[ti].as_mut(),
            wh.tier_opt_feats_w[ti].as_mut(),
        ) {
            let hp_tl = eval_hp_post_for_ro(
                model,
                &fset.raw_l_col0,
                fset.raw_l_2x.as_deref(),
                model.ro_pole_48k,
                w,
                false,
                ti + 1,
            );
            let hp_tr = eval_hp_post_for_ro(
                model,
                &fset.raw_r_col0,
                fset.raw_r_2x.as_deref(),
                model.ro_pole_48k,
                w,
                true,
                ti + 1,
            );
            fl_u[m..(2 * m)].copy_from_slice(&hp_tl);
            fr_u[m..(2 * m)].copy_from_slice(&hp_tr);
            *slot = Some(solve_tier_opt_channel_sol(
                runner,
                model,
                TierOptSolveInputs {
                    fl: fl_w,
                    fr: fr_w,
                    tl: &wh.tier_tgts_w_l[ti],
                    tr: &wh.tier_tgts_w_r[ti],
                    raw_l: &fset.raw_l_col0,
                    raw_r: &fset.raw_r_col0,
                    raw_l_2x: fset.raw_l_2x.as_deref(),
                    raw_r_2x: fset.raw_r_2x.as_deref(),
                    w_l: wh.w_l.as_ref(),
                    w_r: wh.w_r.as_ref(),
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
            let (wl, rdl) = solve_bounded_uplo_u_with_fir(
                &best_gram_l,
                &rhs_l_tiers[ti],
                dim_t,
                model.ro_pole_48k,
                model.sample_rate_hz,
                Some(LinearFirCheck {
                    tier_idx: ti,
                    active_fir_taps: fset.active_fir_taps,
                    pre_conv_u_gain: fset.pc_gain[0],
                }),
            )?;
            let (wr, rdr) = solve_bounded_uplo_u_with_fir(
                &best_gram_r,
                &rhs_r_tiers[ti],
                dim_t,
                model.ro_pole_48k,
                model.sample_rate_hz,
                Some(LinearFirCheck {
                    tier_idx: ti,
                    active_fir_taps: fset.active_fir_taps,
                    pre_conv_u_gain: fset.pc_gain[1],
                }),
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

    let raw_l_post = ctx.raw_l_post;
    let raw_r_post = ctx.raw_r_post;
    let mut tier_mse = [0.0_f64; 4];
    let mut tier_uatt: [Option<UattFastCertMetrics>; 4] = [None, None, None, None];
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
        ) = if ti < 3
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
        let r_match = tr_ref.len() == raw_r_post.len();
        let erb_r_ref = ctx.erb_r.or(ctx.erb_l);
        let erb_l_refine = ctx
            .erb_l
            .filter(|_| l_match && !options.skip_spectral_refine);
        let erb_r_refine = erb_r_ref.filter(|_| r_match && !options.skip_spectral_refine);

        let mut wl_refined = refine_channel_tier_emr_and_ltas_kkt(
            wl_init,
            dim_t,
            ti,
            &ChannelSpectralCtx {
                gram: gl_ref,
                rhs: rl_ref,
                feats_post: fl_ref,
                tgts_post: tl_ref,
                raw_target_post: l_match.then_some(raw_l_post),
                erb_cache: erb_l_refine,
                phase_coherence: options.phase_coherence,
                reg_coherent: options.reg_coherent,
                sr_hz: model.sample_rate_hz,
                ro_pole_48k: model.ro_pole_48k,
                active_fir_taps: fset.active_fir_taps,
                pre_conv_u_gain: fset.pc_gain[0],
                emit_prefix_overrides,
                used_rel: rl_rel,
            },
        );
        let mut wr_refined = refine_channel_tier_emr_and_ltas_kkt(
            wr_init,
            dim_t,
            ti,
            &ChannelSpectralCtx {
                gram: gr_ref,
                rhs: rr_ref,
                feats_post: fr_ref,
                tgts_post: tr_ref,
                raw_target_post: r_match.then_some(raw_r_post),
                erb_cache: erb_r_refine,
                phase_coherence: options.phase_coherence,
                reg_coherent: options.reg_coherent,
                sr_hz: model.sample_rate_hz,
                ro_pole_48k: model.ro_pole_48k,
                active_fir_taps: fset.active_fir_taps,
                pre_conv_u_gain: fset.pc_gain[1],
                emit_prefix_overrides,
                used_rel: rr_rel,
            },
        );
        ensure_weights_fir_vm_dc_safe(
            model.sample_rate_hz,
            ti,
            fset.active_fir_taps,
            &mut wl_refined,
            gl_ref,
            dim_t,
        );
        ensure_weights_fir_vm_dc_safe(
            model.sample_rate_hz,
            ti,
            fset.active_fir_taps,
            &mut wr_refined,
            gr_ref,
            dim_t,
        );

        let same_basis = ti >= 1
            && tier_opt_sol[ti - 1].is_none()
            && (ti == 3 || tier_opt_sol[ti].is_none())
            && (active_k <= TIER_KAUTZ_CAPS[ti - 1] || emit_prefix_overrides);
        let cur_ltas_l = if l_match && let Some(el_cell) = ctx.erb_l {
            eval_total_pred_erb36_tilt_db(
                &mut el_cell.borrow_mut(),
                raw_l_post,
                tl_ref,
                fl_ref,
                &wl_refined,
            )
            .0
        } else {
            0.0
        };
        let cur_ltas_r = if r_match && let Some(er_cell) = erb_r_ref {
            eval_total_pred_erb36_tilt_db(
                &mut er_cell.borrow_mut(),
                raw_r_post,
                tr_ref,
                fr_ref,
                &wr_refined,
            )
            .0
        } else {
            0.0
        };
        let cur_uatt = if l_match
            && r_match
            && let Some(stereo_cache) = ctx.erb_stereo.as_mut()
        {
            let m_post = raw_l_post.len();
            let pred_l = reconstruct_total_pred(raw_l_post, tl_ref, fl_ref, &wl_refined, m_post);
            let pred_r = reconstruct_total_pred(raw_r_post, tr_ref, fr_ref, &wr_refined, m_post);
            stereo_cache
                .eval_fast_cert_with_coherence(
                    &pred_l,
                    &pred_r,
                    options.phase_coherence,
                    options.reg_coherent,
                )
                .ok()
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
                phase_coherence: options.phase_coherence,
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
                tier_uatt: &mut tier_uatt[ti],
            },
        );
    }

    let lite_differs_from_top = model.tier_overrides[0].as_deref().is_some_and(|ov0| {
        let fir_cap = fset.active_fir_taps.min(32);
        let kz_cap = active_k.min(8);
        let fir_diff = ov0.fir_l[..fir_cap]
            .iter()
            .zip(&model.fir_l[..fir_cap])
            .chain(ov0.fir_r[..fir_cap].iter().zip(&model.fir_r[..fir_cap]))
            .any(|(&a, &b)| (a - b).abs() > 1.0e-5);
        let kz_diff = (0..kz_cap).any(|k| {
            (ov0.kautz_b_gamma[k] - model.kautz[k].b_gamma).abs() > 1.0e-5
                || (ov0.kautz_c_re_l[k] - model.kautz[k].c_re_l).abs() > 1.0e-5
                || (ov0.kautz_c_im_l[k] - model.kautz[k].c_im_l).abs() > 1.0e-5
                || (ov0.kautz_c_re_r[k] - model.kautz[k].c_re_r).abs() > 1.0e-5
                || (ov0.kautz_c_im_r[k] - model.kautz[k].c_im_r).abs() > 1.0e-5
        });
        fir_diff || kz_diff
    });
    if lite_differs_from_top {
        model.prefix_override_needed[1] = true;
    }
    for ti in 1..=2_usize {
        if let Some(ov) = model.tier_overrides[ti].as_deref() {
            let fir_cap = fset
                .active_fir_taps
                .min(dnam_vm::Tier::ALL[ti].early_fir_taps());
            let kz_cap = active_k.min(TIER_KAUTZ_CAPS[ti]);
            let fir_diff = ov.fir_l[..fir_cap]
                .iter()
                .zip(&model.fir_l[..fir_cap])
                .chain(ov.fir_r[..fir_cap].iter().zip(&model.fir_r[..fir_cap]))
                .any(|(&a, &b)| (a - b).abs() > 1.0e-5);
            let kz_diff = (0..kz_cap).any(|k| {
                (ov.kautz_b_gamma[k] - model.kautz[k].b_gamma).abs() > 1.0e-5
                    || (ov.kautz_c_re_l[k] - model.kautz[k].c_re_l).abs() > 1.0e-5
                    || (ov.kautz_c_im_l[k] - model.kautz[k].c_im_l).abs() > 1.0e-5
                    || (ov.kautz_c_re_r[k] - model.kautz[k].c_re_r).abs() > 1.0e-5
                    || (ov.kautz_c_im_r[k] - model.kautz[k].c_im_r).abs() > 1.0e-5
            });
            if fir_diff || kz_diff {
                model.prefix_override_needed[ti] = true;
            }
        }
    }

    // STAT uplo='U' digest is computed strictly over unwhitened fset.feats_l_post (REQ-5.3).
    let stat_gram_digest = compute_stat_gram_digest(&fset.feats_l_post, m, total_dim);
    let post_readout_cond_number = post_readout_cond_with_ridge(
        &best_gram_l,
        &best_gram_r,
        total_dim,
        rel_l_tiers[3],
        rel_r_tiers[3],
        gram_cholesky_cond_est_uplo_u,
    );
    let outcome = Pass3InnerOutcome { tier_uatt };
    Ok((
        Pass3VarProReport {
            ro_pole_48k: model.ro_pole_48k,
            tier_mse,
            prefix_overrides: model.prefix_override_needed,
            stat_gram_digest,
            pre_readout_cond_number: ctx.pre_readout_cond_number,
            post_readout_cond_number,
        },
        outcome,
        wh_applied,
    ))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::runner::TrainRunner;
    use crate::solver::pass3_varpro::{
        Pass3VarProOptions, run_pass3_varpro_readout, run_pass3_varpro_readout_with_options,
    };

    #[test]
    fn test_pass3_os2x_incoherent_preserve_and_stat_parity() {
        let sr = 48_000.0_f64;
        let n = 1_024_usize;
        let w = 64_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.28 * (TAU * 210.0 * t).sin()
                    + 0.22 * (TAU * 1_150.0 * t + 0.5).sin()
                    + 0.14 * (TAU * 5_400.0 * t + 1.1).sin()
            })
            .collect();
        let in_r = in_l.clone();
        let mut tgt_l = vec![0.0_f64; n];
        let mut tgt_r = vec![0.0_f64; n];
        for t in 0..n {
            let x = in_l[t];
            let x1 = if t >= 1 { in_l[t - 1] } else { 0.0 };
            tgt_l[t] = 0.65 * x + 0.18 * x1 - 0.10 * x * x * x;
            tgt_r[t] = 0.60 * x - 0.14 * x1 - 0.08 * x * x * x;
        }
        let runner = TrainRunner::cpu();
        let mut model = crate::solver::model::SonaModelF64::new(sr);
        model.active_fir_taps = 4;
        model.core_quads[0].tone_dir = [1.0, 0.0, 0.0, 0.0];
        model.core_quads[0].adaa_drive = [0.5; 4];
        model.core_quads[4].tone_dir = [1.0, 0.0, 0.0, 0.0];
        model.core_quads[4].adaa_drive = [0.4; 4];
        let rep =
            run_pass3_varpro_readout(&runner, &mut model, &in_l, &in_r, &tgt_l, &tgt_r, w).unwrap();
        assert!(rep.tier_mse.iter().all(|v| v.is_finite()));
        assert!(rep.pre_readout_cond_number >= 1.0 && rep.pre_readout_cond_number.is_finite());
        assert!(rep.post_readout_cond_number >= 1.0 && rep.post_readout_cond_number.is_finite());

        // Incoherent phase gate (`phase_coherence <= 0.15`) preserves Pass-2 weights and produces a
        // valid unwhitened STAT digest without overwriting readouts.
        let mut model_incoh = crate::solver::model::SonaModelF64::new(sr);
        model_incoh.direct_s2_u_gain = [0.42, -0.37];
        model_incoh.ro_pole_48k = 0.5;
        let snapshot_dir = model_incoh.direct_s2_u_gain;
        let rep_incoh = run_pass3_varpro_readout_with_options(
            &runner,
            &mut model_incoh,
            &crate::solver::model::StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt_l,
                target_r: &tgt_r,
            },
            w,
            Pass3VarProOptions {
                phase_coherence: 0.10,
                ..Pass3VarProOptions::default()
            },
        )
        .unwrap();
        assert_eq!(model_incoh.direct_s2_u_gain, snapshot_dir);
        assert_eq!(model_incoh.ro_pole_48k, 0.5);
        assert_ne!(rep_incoh.stat_gram_digest, [0_u8; 32]);
        assert_eq!(rep_incoh.pre_readout_cond_number, 1.0);
        assert_eq!(rep_incoh.post_readout_cond_number, 1.0);
    }
}
