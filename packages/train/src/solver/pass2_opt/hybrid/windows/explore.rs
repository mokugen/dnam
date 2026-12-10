//! Tier-override synchronization and short candidate exploration helpers for [`super`].

use crate::error::TrainError;
use crate::linalg::adamw::{AdamWConfig, AdamWState, cosine_lr_with_warmup};
use crate::linalg::coords::ScaledCoordSpace;
use crate::perceptual::loss::UattLossWeights;
use crate::perceptual::loss::dual_weights::AdaptiveDualWeights;

use super::super::super::super::model::SonaModelF64;
use super::super::super::theta::{TIER_KAUTZ, TIER_QUADS, ThetaLayout, has_active_op_t};
use super::{
    HybridCtx, WindowEval, eval_single_tier_with_grad, eval_tier_prefix_metrics,
    refresh_active_tiers_varpro, tier_for_index,
};

pub(in super::super) fn sync_tier_override_from_top_level(
    model: &mut SonaModelF64,
    tier_idx: usize,
) {
    let ti = tier_idx.min(3);
    let Some(ref mut ovr) = model.tier_overrides[ti] else {
        return;
    };
    ovr.pre_conv_u_gain = model.pre_conv_u_gain;
    ovr.pre_conv_hp_gain = model.pre_conv_hp_gain;
    ovr.direct_s2_u_gain = model.direct_s2_u_gain;
    ovr.direct_s2_hp_gain = model.direct_s2_hp_gain;
    ovr.w_ro = model.w_ro;
    ovr.fir_l = model.fir_l;
    ovr.fir_r = model.fir_r;
    for (k, kp) in model.kautz.iter().enumerate() {
        ovr.kautz_b_gamma[k] = kp.b_gamma;
        ovr.kautz_c_re_l[k] = kp.c_re_l;
        ovr.kautz_c_im_l[k] = kp.c_im_l;
        ovr.kautz_c_re_r[k] = kp.c_re_r;
        ovr.kautz_c_im_r[k] = kp.c_im_r;
    }
}

pub(in super::super) fn sync_single_tier_override_readouts_from_model(
    model: &mut SonaModelF64,
    tier_idx: usize,
) {
    let ti = tier_idx.min(3);
    let Some(ref mut ovr) = model.tier_overrides[ti] else {
        return;
    };
    let rows = (TIER_QUADS[ti] * 4).min(ovr.w_ro.len());
    for row in 0..rows {
        ovr.w_ro[row][0..12].copy_from_slice(&model.w_ro[row][0..12]);
    }
    ovr.pre_conv_u_gain = model.pre_conv_u_gain;
    ovr.pre_conv_hp_gain = model.pre_conv_hp_gain;
    ovr.direct_s2_u_gain = model.direct_s2_u_gain;
    ovr.direct_s2_hp_gain = model.direct_s2_hp_gain;
    let k_cap = TIER_KAUTZ[ti]
        .min(ovr.kautz_b_gamma.len())
        .min(model.kautz.len());
    for (k, kp) in model.kautz.iter().enumerate().take(k_cap) {
        ovr.kautz_b_gamma[k] = kp.b_gamma;
        ovr.kautz_c_re_l[k] = kp.c_re_l;
        ovr.kautz_c_im_l[k] = kp.c_im_l;
        ovr.kautz_c_re_r[k] = kp.c_re_r;
        ovr.kautz_c_im_r[k] = kp.c_im_r;
    }
}

pub(in super::super) fn sync_tier_overrides_readouts_from_model(
    model: &mut SonaModelF64,
    highest_ti: usize,
) {
    let mt = highest_ti.min(3);
    for ti in 0..=mt {
        let Some(ref mut ovr) = model.tier_overrides[ti] else {
            continue;
        };
        let rows = (TIER_QUADS[ti] * 4).min(ovr.w_ro.len());
        for row in 0..rows {
            ovr.w_ro[row][6..12].copy_from_slice(&model.w_ro[row][6..12]);
        }
        let shared_rows = rows.min(16);
        for row in 0..shared_rows {
            ovr.w_ro[row][0..6].copy_from_slice(&model.w_ro[row][0..6]);
        }
        ovr.pre_conv_u_gain = model.pre_conv_u_gain;
        ovr.direct_s2_u_gain = model.direct_s2_u_gain;
        ovr.direct_s2_hp_gain = model.direct_s2_hp_gain;
        let k_cap = TIER_KAUTZ[ti]
            .min(ovr.kautz_b_gamma.len())
            .min(model.kautz.len());
        for (k, kp) in model.kautz.iter().enumerate().take(k_cap) {
            ovr.kautz_b_gamma[k] = kp.b_gamma;
        }
        if ti == mt {
            ovr.pre_conv_hp_gain = model.pre_conv_hp_gain;
            for row in shared_rows..rows {
                ovr.w_ro[row][0..6].copy_from_slice(&model.w_ro[row][0..6]);
            }
            for (k, kp) in model.kautz.iter().enumerate() {
                ovr.kautz_c_re_l[k] = kp.c_re_l;
                ovr.kautz_c_im_l[k] = kp.c_im_l;
                ovr.kautz_c_re_r[k] = kp.c_re_r;
                ovr.kautz_c_im_r[k] = kp.c_im_r;
            }
        }
    }
}

/// Syncs only shared pre-convolver / Kautz-pole fields from `model` into lower
/// `tier_overrides[0..highest_ti]` (preserving their per-tier `w_ro[..][6..12]`,
/// `direct_s2_*`, and `fir_*`), while performing a full readout sync on `highest_ti` if `Some`.
pub(in super::super) fn sync_tier_overrides_shared_preconv_from_model(
    model: &mut SonaModelF64,
    highest_ti: usize,
) {
    let mt = highest_ti.min(3);
    for ti in 0..=mt {
        let Some(ref mut ovr) = model.tier_overrides[ti] else {
            continue;
        };
        let rows = (TIER_QUADS[ti] * 4).min(ovr.w_ro.len());
        let shared_rows = rows.min(16);
        for row in 0..shared_rows {
            ovr.w_ro[row][0..6].copy_from_slice(&model.w_ro[row][0..6]);
        }
        ovr.pre_conv_u_gain = model.pre_conv_u_gain;
        let k_cap = TIER_KAUTZ[ti]
            .min(ovr.kautz_b_gamma.len())
            .min(model.kautz.len());
        for (k, kp) in model.kautz.iter().enumerate().take(k_cap) {
            ovr.kautz_b_gamma[k] = kp.b_gamma;
        }
        if ti == mt {
            for row in 0..rows {
                ovr.w_ro[row][6..12].copy_from_slice(&model.w_ro[row][6..12]);
            }
            ovr.direct_s2_u_gain = model.direct_s2_u_gain;
            ovr.direct_s2_hp_gain = model.direct_s2_hp_gain;
            ovr.pre_conv_hp_gain = model.pre_conv_hp_gain;
            for row in shared_rows..rows {
                ovr.w_ro[row][0..6].copy_from_slice(&model.w_ro[row][0..6]);
            }
            for (k, kp) in model.kautz.iter().enumerate() {
                ovr.kautz_c_re_l[k] = kp.c_re_l;
                ovr.kautz_c_im_l[k] = kp.c_im_l;
                ovr.kautz_c_re_r[k] = kp.c_re_r;
                ovr.kautz_c_im_r[k] = kp.c_im_r;
            }
        }
    }
}

pub(in super::super) fn explore_candidate_short(
    ctx: &HybridCtx<'_>,
    cand: &mut SonaModelF64,
    wins: &[WindowEval],
    stage_ti: usize,
    steps: usize,
) -> Result<f64, TrainError> {
    if wins.is_empty() {
        return Ok(f64::INFINITY);
    }
    if cand.tier_overrides[stage_ti.min(3)].is_some() {
        super::sync_top_level_from_tier_override(cand, stage_ti);
    }
    let is_mono_tied = ctx.config.single_input && !ctx.config.is_stereo;
    if is_mono_tied {
        super::super::phase2b::symmetrize_mono_model_in_pass2(cand);
    }
    let has_op_t = has_active_op_t(cand, TIER_QUADS[stage_ti]);
    let include_extras = has_op_t || cand.active_kautz_pairs > 0;
    let is_contrastive = ctx.has_contrastive();
    let include_readouts = has_op_t || !is_contrastive;
    let layout = ThetaLayout::for_tier_from_model_pass2(
        cand,
        stage_ti,
        include_extras,
        include_readouts,
        ctx.max_tau,
        ctx.kautz_r_max,
    );
    let (init_phys, bounds) = layout.pack(cand);
    let scales = layout.coord_scales(wins[0].len());
    let (space, mut u) = ScaledCoordSpace::new(
        "explore_candidate_short",
        &init_phys,
        &bounds,
        Some(&scales),
    )?;
    let mut x = vec![0.0_f64; layout.dim()];
    let mut jac = vec![0.0_f64; layout.dim()];
    let mut gx_acc = vec![0.0_f64; layout.dim()];
    let mut gu = vec![0.0_f64; layout.dim()];
    let mut adamw = AdamWState::new(layout.dim());
    let cfg = AdamWConfig {
        lr_max: if is_contrastive { 2.5e-3 } else { 1.5e-2 },
        lr_min: if is_contrastive { 5.0e-4 } else { 2.5e-3 },
        warmup_steps: 1,
        weight_decay: 0.0,
        grad_clip_norm: 10.0,
        ..AdamWConfig::default()
    };
    let mut w_expl = UattLossWeights::homotopy_at(if is_contrastive { 0.25 } else { 1.0 });
    if !is_contrastive && wins.len() > 1 {
        let mut dual =
            AdaptiveDualWeights::new(tier_for_index(stage_ti), ctx.full_loss.active_domain_mask());
        if let Ok(init_m) = eval_tier_prefix_metrics(ctx, cand, stage_ti, false, [w_expl; 4]) {
            dual.step_outer(&init_m.top_tier_raw);
            w_expl = dual.to_uatt_weights();
        }
    }
    let inv_w = 1.0 / (wins.len() as f64);

    let mut work = cand.clone();
    let mut best_model = cand.clone();
    let mut best_loss = f64::INFINITY;
    for step in 0..steps {
        space.decode(&u, &mut x, &mut jac);
        layout.unpack(&x, &mut work);
        if is_mono_tied {
            super::super::phase2b::symmetrize_mono_model_in_pass2(&mut work);
        }
        sync_tier_overrides_readouts_from_model(&mut work, stage_ti);
        let mut l_sum = 0.0_f64;
        gx_acc.fill(0.0);
        for win in wins {
            let (l_val, gx) =
                eval_single_tier_with_grad(ctx, win, &work, w_expl, Some(&layout), stage_ti)?;
            l_sum += l_val;
            for (dst, &src) in gx_acc.iter_mut().zip(&gx) {
                *dst += src;
            }
        }
        let l_avg = l_sum * inv_w;
        for v in &mut gx_acc {
            *v *= inv_w;
        }
        if l_avg.is_finite() && l_avg < best_loss {
            best_loss = l_avg;
            best_model = work.clone();
        }
        space.pullback_grad(&gx_acc, &jac, &mut gu);
        let lr = cosine_lr_with_warmup(step, steps, &cfg);
        adamw.step_u(&mut u, &mut gu, lr, &cfg, Some(space.scales()));
    }
    if steps > 0 {
        space.decode(&u, &mut x, &mut jac);
        layout.unpack(&x, &mut work);
        if is_mono_tied {
            super::super::phase2b::symmetrize_mono_model_in_pass2(&mut work);
        }
        sync_tier_overrides_readouts_from_model(&mut work, stage_ti);
        let mut l_sum = 0.0_f64;
        for win in wins {
            let (l_val, _) = eval_single_tier_with_grad(ctx, win, &work, w_expl, None, stage_ti)?;
            l_sum += l_val;
        }
        let l_avg = l_sum * inv_w;
        if l_avg.is_finite() && l_avg < best_loss {
            best_loss = l_avg;
            best_model = work.clone();
        }
    }
    if wins.len() == 1 || is_contrastive {
        let _ = refresh_active_tiers_varpro(
            ctx,
            Some(&wins[0]),
            w_expl,
            &mut best_model,
            stage_ti,
            false,
        );
    } else {
        let mut vp_model = Box::new(best_model.clone());
        let _ = refresh_active_tiers_varpro(ctx, None, w_expl, &mut vp_model, stage_ti, false);
        if is_mono_tied {
            super::super::phase2b::symmetrize_mono_model_in_pass2(&mut vp_model);
        }
        let score_w = [UattLossWeights::homotopy_at(1.0); 4];
        let pre_m = eval_tier_prefix_metrics(ctx, &best_model, stage_ti, false, score_w)?;
        let vp_m = eval_tier_prefix_metrics(ctx, &vp_model, stage_ti, false, score_w)?;
        if vp_m.accept_obj.is_finite()
            && (!pre_m.accept_obj.is_finite() || vp_m.accept_obj < pre_m.accept_obj)
        {
            best_model = *vp_model;
        }
    }
    if is_mono_tied {
        super::super::phase2b::symmetrize_mono_model_in_pass2(&mut best_model);
    }
    let mut fin_sum = 0.0_f64;
    for win in wins {
        let (fin_w, _) = eval_single_tier_with_grad(ctx, win, &best_model, w_expl, None, stage_ti)?;
        fin_sum += fin_w;
    }
    let fin_l = fin_sum * inv_w;
    *cand = best_model;
    Ok(if fin_l.is_finite() {
        fin_l.min(best_loss)
    } else {
        best_loss
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::model::TierReadoutPrefixF64;
    use crate::solver::pass2_opt::varpro_sync::materialize_tier_view;

    #[test]
    fn test_tier_overrides_sync_and_materialize_roundtrip_parity() {
        let mut model = SonaModelF64::new(48_000.0);
        model.active_fir_taps = 128;
        model.active_kautz_pairs = 16;
        for k in 0..16 {
            model.kautz[k].r_low = 0.88;
            model.kautz[k].b_gamma = 0.75 + 0.05 * (k as f64);
            model.kautz[k].c_re_l = 0.1 + 0.01 * (k as f64);
            model.kautz[k].c_im_l = -0.2 - 0.01 * (k as f64);
            model.kautz[k].c_re_r = 0.15 + 0.01 * (k as f64);
            model.kautz[k].c_im_r = -0.25 - 0.01 * (k as f64);
        }
        model.pre_conv_u_gain = [0.35, -0.45];
        model.pre_conv_hp_gain = [0.12, -0.18];
        model.direct_s2_u_gain = [0.65, 0.72];
        model.direct_s2_hp_gain = [-0.08, 0.09];
        for row in 0..40 {
            for col in 0..12 {
                model.w_ro[row][col] = 0.01 * ((row + 1) as f64) + 0.001 * ((col + 1) as f64);
            }
        }

        let mut lite_ovr = TierReadoutPrefixF64::default();
        lite_ovr.w_ro[20][0] = 9.25;
        lite_ovr.pre_conv_hp_gain = [0.99, -0.99];
        lite_ovr.kautz_b_gamma[10] = 2.5;
        model.tier_overrides[0] = Some(Box::new(lite_ovr));
        model.tier_overrides[3] = Some(Box::new(TierReadoutPrefixF64::default()));

        sync_tier_overrides_readouts_from_model(&mut model, 3);

        // Lower-tier unshared pre_conv rows (>= 16) and tier-local pre_conv_hp_gain remain untouched.
        let lite_ref = model.tier_overrides[0].as_deref().unwrap();
        assert_eq!(lite_ref.w_ro[20][0], 9.25);
        assert_eq!(lite_ref.pre_conv_hp_gain, [0.99, -0.99]);
        assert_eq!(lite_ref.kautz_b_gamma[10], 2.5);
        assert_eq!(lite_ref.kautz_b_gamma[0], model.kautz[0].b_gamma);
        assert_eq!(lite_ref.w_ro[5][0..6], model.w_ro[5][0..6]);
        assert_eq!(lite_ref.pre_conv_u_gain, model.pre_conv_u_gain);

        // Top tier (mt = 3) hydrates all rows 0..40, pre_conv scalars, and Kautz b_gamma + residues.
        let ultra_view = materialize_tier_view(&model, 3);
        assert_eq!(ultra_view.pre_conv_u_gain, model.pre_conv_u_gain);
        assert_eq!(ultra_view.pre_conv_hp_gain, model.pre_conv_hp_gain);
        assert_eq!(ultra_view.direct_s2_u_gain, model.direct_s2_u_gain);
        assert_eq!(ultra_view.direct_s2_hp_gain, model.direct_s2_hp_gain);
        assert_eq!(ultra_view.w_ro, model.w_ro);
        for k in 0..16 {
            assert_eq!(ultra_view.kautz[k].b_gamma, model.kautz[k].b_gamma);
            assert_eq!(ultra_view.kautz[k].c_re_l, model.kautz[k].c_re_l);
            assert_eq!(ultra_view.kautz[k].c_im_l, model.kautz[k].c_im_l);
            assert_eq!(ultra_view.kautz[k].c_re_r, model.kautz[k].c_re_r);
            assert_eq!(ultra_view.kautz[k].c_im_r, model.kautz[k].c_im_r);
        }

        let lite_view = materialize_tier_view(&model, 0);
        assert_eq!(lite_view.pre_conv_hp_gain, [0.99, -0.99]);
        assert_eq!(lite_view.w_ro[5][0..6], model.w_ro[5][0..6]);
    }

    #[test]
    fn test_kautz_b_gamma_matryoshka_fd_parity_with_tier_overrides() {
        use core::f64::consts::PI;

        use crate::TrainRunner;
        use crate::losses::ltas::canonical_ltas_33_centers_hz;
        use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig, UattLossWeights};
        use crate::solver::pass2_opt::StereoTrainingPairs;
        use crate::solver::pass2_opt::matryoshka::{
            MatryoshkaEvalCtx, eval_joint_matryoshka_and_grad,
        };
        use crate::solver::pass2_opt::theta::ParamKind;

        let runner = TrainRunner::cpu();
        let n = 512_usize;
        let sr = 48_000.0_f64;
        let centers = canonical_ltas_33_centers_hz();
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let sec = (t as f64) / sr;
                centers
                    .iter()
                    .enumerate()
                    .map(|(b, &fc)| 0.02 * (2.0 * PI * fc * sec + 0.3 * (b as f64)).sin())
                    .sum()
            })
            .collect();
        let in_r = in_l.clone();
        let tgt_l: Vec<f64> = in_l.iter().map(|&v| 0.5 * v).collect();
        let tgt_r = tgt_l.clone();

        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 64;
        model.active_kautz_pairs = 16;
        model.pre_conv_u_gain = [1.0, 1.0];
        model.direct_s2_u_gain = [0.5, 0.5];
        for k in 0..16 {
            model.kautz[k].r_low = 0.85;
            model.kautz[k].theta = 0.1 + 0.08 * (k as f64);
            model.kautz[k].b_gamma = 0.75;
            model.kautz[k].c_re_l = 0.12;
            model.kautz[k].c_re_r = 0.12;
        }
        // Populate tier_overrides[0..4] (with earlier b_gamma), then bump model.kautz[0].b_gamma via ThetaLayout.
        for ti in 0..4 {
            let mut ovr = TierReadoutPrefixF64 {
                pre_conv_u_gain: model.pre_conv_u_gain,
                direct_s2_u_gain: model.direct_s2_u_gain,
                ..TierReadoutPrefixF64::default()
            };
            for (k, kp) in model.kautz.iter().enumerate() {
                ovr.kautz_b_gamma[k] = kp.b_gamma;
                ovr.kautz_c_re_l[k] = kp.c_re_l;
                ovr.kautz_c_re_r[k] = kp.c_re_r;
            }
            model.tier_overrides[ti] = Some(Box::new(ovr));
        }

        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let loss_eval = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs,
            None,
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup: 32,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let layout = ThetaLayout::for_tier_from_model_pass2(&model, 3, true, false, 128.0, 0.9992);
        let (theta0, _) = layout.pack(&model);
        let b_idx = layout
            .entries_kinds()
            .iter()
            .position(|k| matches!(k, ParamKind::KautzBGamma(0)))
            .expect("KautzBGamma(0)");

        let ctx = MatryoshkaEvalCtx {
            runner: &runner,
            pairs,
            loss_eval: &loss_eval,
            tier_weights: [UattLossWeights::homotopy_at(0.5); 4],
            layout: &layout,
            space_jac: None,
            max_tier: 3,
            use_pcgrad: false,
        };
        let mut work = model.clone();
        sync_tier_overrides_readouts_from_model(&mut work, 3);
        let res = eval_joint_matryoshka_and_grad(&ctx, &work, true).unwrap();
        let eval_at = |delta: f64| -> f64 {
            let mut t = theta0.clone();
            t[b_idx] += delta;
            let mut mv = model.clone();
            layout.unpack(&t, &mut mv);
            sync_tier_overrides_readouts_from_model(&mut mv, 3);
            eval_joint_matryoshka_and_grad(&ctx, &mv, false)
                .unwrap()
                .joint_loss
        };
        let eps = 1.0e-4_f64;
        let fd = (eval_at(eps) - eval_at(-eps)) / (2.0 * eps);
        let ana = res.grad_out[b_idx];
        let rel = (ana - fd).abs() / ana.abs().max(fd.abs()).max(1.0e-6);
        assert!(
            rel < 1.0e-3,
            "KautzBGamma(0) Matryoshka FD mismatch after sync_tier_overrides_readouts_from_model: ana={ana} fd={fd} rel={rel:.3e}"
        );
    }

    #[test]
    fn test_explore_candidate_short_preserves_tier_override_readouts_when_top_level_zeroed() {
        use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig};
        use crate::runner::TrainRunner;
        use crate::solver::model::StereoTrainingPairs;
        use crate::solver::pass2_opt::Pass2OptConfig;
        use crate::solver::pass2_opt::varpro_sync::{VarProSyncCtx, refresh_tier_readouts_varpro};
        use core::f64::consts::PI;

        let runner = TrainRunner::cpu();
        let n = 1_024_usize;
        let sr = 48_000.0_f64;
        let warmup = 32_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| 0.35 * (2.0 * PI * 320.0 * (t as f64) / sr).sin())
            .collect();
        let in_r = in_l.clone();
        let mut lp = 0.0_f64;
        let tgt_l: Vec<f64> = in_l
            .iter()
            .map(|&x| {
                let sat = (2.5 * x).tanh() * 0.5;
                lp = 0.7 * lp + 0.3 * sat;
                lp
            })
            .collect();
        let tgt_r = tgt_l.clone();
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let loss_eval = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs,
            None,
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                single_input: true,
                is_stereo: false,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let vp_ctx = VarProSyncCtx {
            runner: &runner,
            pairs,
            loss_eval: &loss_eval,
            weights: UattLossWeights::homotopy_at(1.0),
            warmup,
        };
        let mut cand = SonaModelF64::new(sr);
        cand.active_fir_taps = 32;
        cand.pre_conv_u_gain = [1.0, 1.0];
        cand.core_quads[0].adaa_drive = [2.0; 4];
        cand.core_quads[0].tone_dir = [1.0; 4];
        let _ = refresh_tier_readouts_varpro(&vp_ctx, &mut cand, 0, false).unwrap();
        let ovr0_fir_l1: f64 = cand.tier_overrides[0].as_ref().expect("ovr0").fir_l[..32]
            .iter()
            .map(|v| v.abs())
            .sum();
        assert!(ovr0_fir_l1 > 1.0e-3);
        // Zero out top-level readouts to simulate prescreen sync_top=false handoff.
        cand.w_ro = [[0.0; 12]; 40];
        cand.pre_conv_u_gain = [0.0; 2];
        cand.direct_s2_u_gain = [0.0; 2];
        cand.fir_l = [0.0; 128];
        cand.fir_r = [0.0; 128];

        let cfg = Pass2OptConfig {
            sample_rate_hz: sr,
            warmup_frames: warmup,
            single_input: true,
            is_stereo: false,
            ..Pass2OptConfig::default()
        };
        let ctx = HybridCtx {
            runner: &runner,
            pairs,
            noise_pair: None,
            repeatability: None,
            contrastive: None,
            full_loss: &loss_eval,
            config: cfg,
            warmup,
            max_tau: 256.0,
            kautz_r_max: 0.999,
            max_tier: 3,
            fast_mode: true,
            progress: None,
        };
        let win = super::super::build_representative_window(&ctx, n).unwrap();
        let sc = explore_candidate_short(&ctx, &mut cand, &[win], 0, 2).unwrap();
        assert!(sc.is_finite());
        let ovr0_after = cand.tier_overrides[0].as_ref().expect("ovr0 after");
        let after_l1: f64 = ovr0_after.fir_l[..32].iter().map(|v| v.abs()).sum::<f64>()
            + ovr0_after.direct_s2_u_gain[0].abs();
        assert!(
            after_l1 > 1.0e-3,
            "explore_candidate_short must preserve prescreen tier_overrides[0] readouts: {after_l1}"
        );
    }
}
