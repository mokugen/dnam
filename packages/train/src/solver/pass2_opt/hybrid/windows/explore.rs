//! Tier-override synchronization and short candidate exploration helpers for [`super`].

use crate::error::TrainError;
use crate::linalg::adamw::{AdamWConfig, AdamWState, cosine_lr_with_warmup};
use crate::linalg::coords::ScaledCoordSpace;
use crate::perceptual::loss::UattLossWeights;

use super::super::super::super::model::SonaModelF64;
use super::super::super::theta::{TIER_QUADS, ThetaLayout, has_active_op_t};
use super::{HybridCtx, WindowEval, eval_single_tier_with_grad, refresh_active_tiers_varpro};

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
        if ti == mt || !model.oversample_upper_tiers_2x || ti > 0 {
            ovr.direct_s2_u_gain = model.direct_s2_u_gain;
            ovr.direct_s2_hp_gain = model.direct_s2_hp_gain;
        }
        if ti == mt {
            ovr.pre_conv_hp_gain = model.pre_conv_hp_gain;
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
    let w_expl = UattLossWeights::homotopy_at(if is_contrastive { 0.25 } else { 1.0 });
    let inv_w = 1.0 / (wins.len() as f64);

    let mut work = cand.clone();
    let mut best_model = cand.clone();
    let mut best_loss = f64::INFINITY;
    for step in 0..steps {
        space.decode(&u, &mut x, &mut jac);
        layout.unpack(&x, &mut work);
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
        let _ = refresh_active_tiers_varpro(ctx, None, w_expl, &mut best_model, stage_ti, true);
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
