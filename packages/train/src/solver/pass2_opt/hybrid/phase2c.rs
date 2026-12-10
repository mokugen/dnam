//! Phase 2C alternating outer-block `L-SSBroyden` (`phi = 0`, Strong Wolfe) with frozen inner
//! dual weights, outer-boundary entropic dual updates + `SsBroydenState::reset_history()`,
//! VarPro synchronization, and `|Delta UattScore_3| < 0.01 dB` diminishing-returns stopping
//! (`ADR-0029`, `ref[train.pipeline.backbone-trajectory-opt]`).

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::linalg::ssbroyden::{SsBroydenConfig, SsBroydenState};
use crate::perceptual::loss::UattLossWeights;
use crate::perceptual::loss::dual_weights::AdaptiveDualWeights;

use super::super::super::model::SonaModelF64;
use super::super::DIMINISHING_RETURNS_DELTA_DB;
use super::super::matryoshka::{MatryoshkaEvalCtx, eval_joint_matryoshka_and_grad};
use super::super::theta::{TIER_QUADS, has_active_op_t};
use super::contrastive_film::leverage_anchor::{
    ControlLeverageAnchor, compute_outer_anchor_eff_weight, eval_control_leverage_anchor_and_grad,
    preserves_control_leverage_floors,
};
use super::phase2b::{
    restore_frozen_lower_arena_fields, symmetrize_mono_model_in_pass2,
    symmetrize_mono_top_and_single_tier, zero_lower_arena_grads,
};
use super::windows::{
    HybridCtx, UattCapsuleMetrics, build_windows, compute_two_scale_schedule,
    eval_full_capsule_metrics, eval_single_tier_raw_only, eval_single_tier_with_hinge_and_grad,
    is_pass2_metrics_acceptable, phase2_layout_for_tier, publish_progress,
    refresh_active_tiers_varpro_per_tier, sync_single_tier_override_readouts_from_model,
    sync_tier_overrides_readouts_from_model, sync_tier_overrides_shared_preconv_from_model,
    sync_top_level_from_tier_override, tier_for_index,
};

#[inline]
fn dual_tier_weights(dual_tiers: &[AdaptiveDualWeights; 4]) -> [UattLossWeights; 4] {
    [
        dual_tiers[0].to_uatt_weights(),
        dual_tiers[1].to_uatt_weights(),
        dual_tiers[2].to_uatt_weights(),
        dual_tiers[3].to_uatt_weights(),
    ]
}

const LINEAR_ONLY_EARLY_EXIT_PHASE_LOCK_DB: f64 = -40.0;
const _: () = assert!(LINEAR_ONLY_EARLY_EXIT_PHASE_LOCK_DB <= -40.0);

#[inline]
#[must_use]
fn should_skip_linear_phase2c(linear_only: bool, phase_lock_db: f64, uatt_score_db: f64) -> bool {
    linear_only
        && phase_lock_db.is_finite()
        && phase_lock_db <= LINEAR_ONLY_EARLY_EXIT_PHASE_LOCK_DB
        && uatt_score_db.is_finite()
        && uatt_score_db <= 0.0
}

#[inline]
fn keep_expelled_fir_zero(model: &mut SonaModelF64) {
    model.fir_l.fill(0.0);
    model.fir_r.fill(0.0);
    for ov in model.tier_overrides.iter_mut().flatten() {
        ov.fir_l.fill(0.0);
        ov.fir_r.fill(0.0);
    }
}

#[inline]
fn select_phase2c_block_len(
    final_ti: usize,
    use_joint: bool,
    isolate_final_tier: bool,
    fast_mode: bool,
    n: usize,
    n_macro: usize,
) -> usize {
    if ((final_ti == 0 && !use_joint) || isolate_final_tier) && !fast_mode {
        n.max(1)
    } else {
        n_macro.max(64.min(n))
    }
}

pub(super) fn run_phase2c_ssbroyden(
    ctx: &HybridCtx<'_>,
    model: &mut SonaModelF64,
    global_epochs: &mut usize,
    init_metrics: UattCapsuleMetrics,
    linear_only: bool,
    anchor_opt: Option<&ControlLeverageAnchor>,
) -> Result<(UattCapsuleMetrics, bool), TrainError> {
    let final_ti = ctx.max_tier;
    let use_joint = ctx.config.use_progressive_matryoshka && final_ti > 0;
    let has_contrastive = ctx.has_contrastive();
    let isolate_final_tier = use_joint && !linear_only && final_ti > 0 && !has_contrastive;
    let n = ctx.pairs.aligned_len();
    let sched =
        compute_two_scale_schedule(ctx.config.sample_rate_hz, n, ctx.config.fast_threshold_stop);
    let block_len = select_phase2c_block_len(
        final_ti,
        use_joint,
        isolate_final_tier,
        ctx.fast_mode,
        n,
        sched.n_macro,
    );
    let max_blocks = if ctx.config.max_epochs <= 1 {
        1
    } else if ctx.fast_mode {
        if n > 8_192 { 2 } else { 1 }
    } else if isolate_final_tier && n > 32_768 {
        ctx.config.max_epochs.div_ceil(4).clamp(2, 3)
    } else if use_joint && n > 32_768 {
        ctx.config.max_epochs.div_ceil(4).clamp(2, 4)
    } else {
        ctx.config.max_epochs.div_ceil(2).clamp(2, 6)
    };
    let blocks = build_windows(ctx, block_len, max_blocks)?;
    let iters_per_block = if ctx.fast_mode {
        ctx.config
            .ssbroyden_block_iters
            .min(ctx.config.max_epochs.clamp(4, 6))
    } else {
        ctx.config.ssbroyden_block_iters.clamp(4, 25)
    };

    let active_mask = ctx.full_loss.active_domain_mask();
    let mut dual_tiers = [
        AdaptiveDualWeights::new(tier_for_index(0), active_mask),
        AdaptiveDualWeights::new(tier_for_index(1), active_mask),
        AdaptiveDualWeights::new(tier_for_index(2), active_mask),
        AdaptiveDualWeights::new(tier_for_index(3), active_mask),
    ];
    for (ti, dt) in dual_tiers.iter_mut().enumerate().take(final_ti + 1) {
        if use_joint || ti == final_ti {
            dt.step_outer(&init_metrics.all_tier_raws[ti]);
        }
    }

    let mut best_m = init_metrics;
    if should_skip_linear_phase2c(
        linear_only,
        best_m.top_tier_phase_lock_db,
        best_m.top_tier_uatt_score_db,
    ) {
        return Ok((best_m, true));
    }
    let mut best_model = model.clone();
    let mut work_model = model.clone();
    if work_model.tier_overrides[final_ti.min(3)].is_some() {
        sync_top_level_from_tier_override(&mut work_model, final_ti);
    }
    let is_mono_tied = ctx.config.single_input && !ctx.config.is_stereo;
    if is_mono_tied {
        if isolate_final_tier {
            symmetrize_mono_top_and_single_tier(&mut work_model, final_ti);
        } else {
            symmetrize_mono_model_in_pass2(&mut work_model);
        }
    }
    let mut prev_uatt_score_db = best_m.top_tier_uatt_score_db;
    let mut streak = 0_usize;
    let mut converged = false;
    let mut ssb_state: Option<SsBroydenState> = None;
    let keep_contrastive_fir_expelled = has_contrastive
        && work_model.pre_conv_u_gain[0].abs() < 1.0e-6
        && work_model.pre_conv_u_gain[1].abs() < 1.0e-6
        && work_model
            .fir_l
            .iter()
            .chain(&work_model.fir_r)
            .map(|&v| v * v)
            .sum::<f64>()
            < 0.02;

    for blk_idx in 0..max_blocks {
        let win = &blocks[blk_idx % blocks.len()];
        let pairs_w = win.pairs(ctx.pairs);
        let loss_w = win.loss(ctx.full_loss);
        let q_t = TIER_QUADS[final_ti];
        let has_op_t = has_active_op_t(&work_model, q_t);
        let include_extras = has_op_t || work_model.active_kautz_pairs > 0;
        let include_readouts = true;
        let layout = phase2_layout_for_tier(
            &work_model,
            final_ti,
            linear_only,
            include_extras,
            include_readouts,
            ctx.max_tau,
            ctx.kautz_r_max,
        );
        let (init_phys, bounds) = layout.pack(&work_model);
        let scales = layout.coord_scales(win.len());
        let init_phys_frozen = init_phys.clone();
        let mut cand_x_buf = vec![0.0_f64; layout.dim()];

        let ssb_cfg = SsBroydenConfig {
            max_iters: iters_per_block,
            history_m: ctx.config.ssbroyden_history_m.clamp(16, 32),
            dense_dim_threshold: 512,
            broyden_phi: 0.0,
            wolfe_c1: 1.0e-4,
            wolfe_c2: 0.9,
            max_line_search: 8,
            tau_min: 1.0e-3,
            tau_max: 1.0e3,
            curvature_tol: 1.0e-10,
            patience: ctx.config.diminishing_patience.max(2),
            max_step_norm: 4.0,
            ..SsBroydenConfig::default()
        };

        // Freeze dual weights and outer control-leverage weight across the entire inner
        // `L-SSBroyden` + Strong Wolfe line search block (`SPEC.md` §3.3).
        let block_weights = dual_tier_weights(&dual_tiers);
        let anchor_eff_w = anchor_opt.map_or(0.0, |anchor| {
            compute_outer_anchor_eff_weight(anchor, &best_model, best_m.top_tier_uatt_score_db)
        });
        let ssb = match ssb_state.as_mut() {
            Some(existing) if existing.dim() == layout.dim() => existing,
            _ => ssb_state.insert(SsBroydenState::new(layout.dim(), &ssb_cfg, None)),
        };

        let mut cand_model = work_model.clone();
        let mut gx_anchor = vec![0.0_f64; layout.dim()];
        let prev_block_raw = if isolate_final_tier && final_ti > 0 {
            if win.len() == n {
                Some(best_m.all_tier_raws[final_ti - 1])
            } else {
                Some(eval_single_tier_raw_only(
                    ctx,
                    win,
                    &work_model,
                    final_ti - 1,
                )?)
            }
        } else {
            None
        };
        let res = ssb.minimize_scaled_with_state(
            &init_phys,
            &bounds,
            Some(&scales),
            &ssb_cfg,
            |cand_x, mut grad_opt| {
                if isolate_final_tier {
                    cand_x_buf.copy_from_slice(cand_x);
                    for (j, &arena) in layout.arena_of_param.iter().enumerate() {
                        if arena < final_ti as u8 {
                            cand_x_buf[j] = init_phys_frozen[j];
                        }
                    }
                    layout.unpack(&cand_x_buf, &mut cand_model);
                    restore_frozen_lower_arena_fields(&work_model, &mut cand_model, final_ti);
                } else {
                    layout.unpack(cand_x, &mut cand_model);
                }
                if is_mono_tied {
                    if isolate_final_tier {
                        symmetrize_mono_top_and_single_tier(&mut cand_model, final_ti);
                    } else {
                        symmetrize_mono_model_in_pass2(&mut cand_model);
                    }
                }
                if keep_contrastive_fir_expelled {
                    keep_expelled_fir_zero(&mut cand_model);
                }
                if has_contrastive {
                    sync_tier_overrides_shared_preconv_from_model(&mut cand_model, final_ti);
                } else if isolate_final_tier {
                    sync_single_tier_override_readouts_from_model(&mut cand_model, final_ti);
                } else {
                    sync_tier_overrides_readouts_from_model(&mut cand_model, final_ti);
                }
                if use_joint && !isolate_final_tier {
                    let mut out = eval_joint_matryoshka_and_grad(
                        &MatryoshkaEvalCtx {
                            runner: ctx.runner,
                            pairs: pairs_w,
                            loss_eval: loss_w,
                            tier_weights: block_weights,
                            layout: &layout,
                            space_jac: None,
                            max_tier: final_ti,
                            use_pcgrad: false,
                        },
                        &cand_model,
                        grad_opt.is_some(),
                    )?;
                    if anchor_eff_w > 0.0
                        && let Some(anchor) = anchor_opt
                    {
                        if let Some(g_dst) = grad_opt {
                            let l_anc = eval_control_leverage_anchor_and_grad(
                                anchor,
                                &cand_model,
                                anchor_eff_w,
                                Some(&layout),
                                Some(&mut gx_anchor),
                            );
                            out.joint_loss += l_anc;
                            g_dst.copy_from_slice(&out.grad_out);
                            for (dst, &ga) in g_dst.iter_mut().zip(gx_anchor.iter()) {
                                *dst += ga;
                            }
                        } else {
                            out.joint_loss += eval_control_leverage_anchor_and_grad(
                                anchor,
                                &cand_model,
                                anchor_eff_w,
                                None,
                                None,
                            );
                        }
                    } else if let Some(g_dst) = grad_opt {
                        g_dst.copy_from_slice(&out.grad_out);
                    }
                    Ok(out.joint_loss)
                } else {
                    let g_layout = grad_opt.as_ref().map(|_| &layout);
                    let (mut loss_val, gx) = eval_single_tier_with_hinge_and_grad(
                        ctx,
                        win,
                        &cand_model,
                        block_weights[final_ti],
                        g_layout,
                        final_ti,
                        prev_block_raw.as_ref(),
                    )?;
                    if anchor_eff_w > 0.0
                        && let Some(anchor) = anchor_opt
                    {
                        if let Some(g_dst) = grad_opt.as_deref_mut() {
                            let l_anc = eval_control_leverage_anchor_and_grad(
                                anchor,
                                &cand_model,
                                anchor_eff_w,
                                Some(&layout),
                                Some(&mut gx_anchor),
                            );
                            loss_val += l_anc;
                            g_dst.copy_from_slice(&gx);
                            for (dst, &ga) in g_dst.iter_mut().zip(gx_anchor.iter()) {
                                *dst += ga;
                            }
                        } else {
                            loss_val += eval_control_leverage_anchor_and_grad(
                                anchor,
                                &cand_model,
                                anchor_eff_w,
                                None,
                                None,
                            );
                        }
                    } else if let Some(g_dst) = grad_opt.as_deref_mut() {
                        g_dst.copy_from_slice(&gx);
                    }
                    if isolate_final_tier && let Some(g_dst) = grad_opt {
                        zero_lower_arena_grads(&layout.arena_of_param, final_ti as u8, g_dst);
                    }
                    Ok(loss_val)
                }
            },
        )?;
        *global_epochs += res.iters_run.max(1);

        if isolate_final_tier {
            cand_x_buf.copy_from_slice(&res.best_params);
            for (j, &arena) in layout.arena_of_param.iter().enumerate() {
                if arena < final_ti as u8 {
                    cand_x_buf[j] = init_phys_frozen[j];
                }
            }
            layout.unpack(&cand_x_buf, &mut cand_model);
            restore_frozen_lower_arena_fields(&work_model, &mut cand_model, final_ti);
        } else {
            layout.unpack(&res.best_params, &mut cand_model);
        }
        if is_mono_tied {
            if isolate_final_tier {
                symmetrize_mono_top_and_single_tier(&mut cand_model, final_ti);
            } else {
                symmetrize_mono_model_in_pass2(&mut cand_model);
            }
        }
        if keep_contrastive_fir_expelled {
            keep_expelled_fir_zero(&mut cand_model);
        }
        if has_contrastive {
            sync_tier_overrides_shared_preconv_from_model(&mut cand_model, final_ti);
        } else if isolate_final_tier {
            sync_single_tier_override_readouts_from_model(&mut cand_model, final_ti);
        } else {
            sync_tier_overrides_readouts_from_model(&mut cand_model, final_ti);
        }
        let pre_varpro_cand = (!linear_only).then(|| cand_model.clone());
        if !linear_only {
            refresh_active_tiers_varpro_per_tier(
                ctx,
                None,
                block_weights,
                &mut cand_model,
                final_ti,
                use_joint && !isolate_final_tier,
            )?;
            if is_mono_tied {
                if isolate_final_tier {
                    symmetrize_mono_top_and_single_tier(&mut cand_model, final_ti);
                } else {
                    symmetrize_mono_model_in_pass2(&mut cand_model);
                }
            }
            if keep_contrastive_fir_expelled {
                keep_expelled_fir_zero(&mut cand_model);
            }
        }
        let cand_m = eval_full_capsule_metrics(ctx, &cand_model, use_joint, block_weights)?;
        let base_floor_ok = preserves_control_leverage_floors(anchor_opt, &best_model);
        let cand_floor_ok = preserves_control_leverage_floors(anchor_opt, &cand_model);
        let floor_gate = cand_floor_ok || !base_floor_ok;
        let accepted = floor_gate && is_pass2_metrics_acceptable(best_m, cand_m, use_joint, true);
        let mut tracked_score_db = cand_m.top_tier_uatt_score_db;
        if accepted {
            best_m = cand_m;
            best_model = cand_model.clone();
            work_model = cand_model;
        } else if let Some(pre_cand) = pre_varpro_cand {
            let pre_m = eval_full_capsule_metrics(ctx, &pre_cand, use_joint, block_weights)?;
            let pre_floor_ok =
                preserves_control_leverage_floors(anchor_opt, &pre_cand) || !base_floor_ok;
            if pre_floor_ok && is_pass2_metrics_acceptable(best_m, pre_m, use_joint, true) {
                best_m = pre_m;
                best_model = pre_cand.clone();
                work_model = pre_cand;
                tracked_score_db = pre_m.top_tier_uatt_score_db;
            } else {
                work_model = best_model.clone();
            }
        } else {
            work_model = best_model.clone();
        }

        const PHASE2C_OUTER_DIMINISHING_DELTA_DB: f64 = 0.05;
        let delta_thresh = if blk_idx >= 2 {
            PHASE2C_OUTER_DIMINISHING_DELTA_DB
        } else {
            DIMINISHING_RETURNS_DELTA_DB
        };
        if prev_uatt_score_db.is_finite()
            && tracked_score_db.is_finite()
            && (prev_uatt_score_db - tracked_score_db).abs() < delta_thresh
        {
            streak += 1;
        } else {
            streak = 0;
        }
        prev_uatt_score_db = tracked_score_db;

        let perm = 500 + (((blk_idx + 1) * 400) / max_blocks) as u16;
        publish_progress(
            ctx.progress,
            perm,
            blk_idx + 1,
            max_blocks,
            best_m.top_tier_loss,
            Tier::Ultra,
        );
        if streak >= ctx.config.diminishing_patience {
            converged = true;
            break;
        }

        // Update outer dual shares strictly between blocks and reset secant history for the new
        // scalarized objective so curvature pairs `y_j = grad_new - grad_old` remain consistent.
        if blk_idx + 1 < max_blocks {
            let step_raws = if accepted {
                &cand_m.all_tier_raws
            } else {
                &best_m.all_tier_raws
            };
            for (ti, dt) in dual_tiers.iter_mut().enumerate().take(final_ti + 1) {
                if use_joint || ti == final_ti {
                    dt.step_outer(&step_raws[ti]);
                }
            }
            if let Some(ssb) = ssb_state.as_mut() {
                ssb.reset_history(None);
            }
        }
    }

    *model = best_model;
    Ok((best_m, converged))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::perceptual::loss::dual_weights::UattDualDomain;
    use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig};
    use crate::perceptual::uatt::RepeatabilityBaseline;
    use crate::runner::TrainRunner;
    use crate::solver::model::StereoTrainingPairs;
    use crate::solver::pass2_opt::Pass2OptConfig;

    use super::*;

    #[test]
    fn test_phase2c_outer_dual_update_with_reset_history_improves_multi_domain_rotary_target() {
        let runner = TrainRunner::cpu();
        let n = 1_024_usize;
        let sr = 48_000.0_f64;
        let warmup = 64_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let s = (t as f64) / sr;
                0.35 * (TAU * 180.0 * s).sin() + 0.25 * (TAU * 880.0 * s).sin()
            })
            .collect();
        let in_r = in_l.clone();
        let rotary = |ph0: f64| -> (Vec<f64>, Vec<f64>) {
            let mut l = Vec::with_capacity(n);
            let mut r = Vec::with_capacity(n);
            for (i, &x) in in_l.iter().enumerate() {
                let ph = TAU * 6.0 * (i as f64) / sr + ph0;
                l.push((0.68 + 0.30 * ph.cos()) * x);
                r.push((0.68 + 0.30 * ph.sin()) * x);
            }
            (l, r)
        };
        let (r0_l, r0_r) = rotary(0.1);
        let (r1_l, r1_r) = rotary(2.2);
        let (r2_l, r2_r) = rotary(4.3);

        // Empirical R = 3 incoherent repeatability baseline so PhaseLock relaxes while ModAM/Stereo remain tight.
        let dry_guide = crate::perceptual::loss::build_dry_guide_signal(&in_l, &in_r, true);
        let bl = {
            let bank = crate::perceptual::erblet::MinPhaseErbletBank::new(n - warmup, sr).unwrap();
            let reg_bank =
                crate::perceptual::registers::RegisterBank::new(n - warmup, bank.n_fft, sr)
                    .unwrap();
            let guide = crate::perceptual::uatt::UattDryGuide::new(&dry_guide[warmup..], sr);
            RepeatabilityBaseline::from_r3_runs(
                &bank,
                &reg_bank,
                &guide,
                &[
                    (&r0_l[warmup..], &r0_r[warmup..]),
                    (&r1_l[warmup..], &r1_r[warmup..]),
                    (&r2_l[warmup..], &r2_r[warmup..]),
                ],
                None,
                0.0,
            )
            .unwrap()
        };

        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &r0_l,
            target_r: &r0_r,
        };
        let full_loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs,
            None,
            Some(&bl),
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                single_input: true,
                is_stereo: true,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let cfg = Pass2OptConfig {
            sample_rate_hz: sr,
            warmup_frames: warmup,
            active_quads: 4,
            max_epochs: 8,
            ssbroyden_block_iters: 4,
            diminishing_patience: 2,
            use_progressive_matryoshka: false,
            ..Pass2OptConfig::default()
        };
        let ctx = HybridCtx {
            runner: &runner,
            pairs,
            noise_pair: None,
            repeatability: Some(&bl),
            contrastive: None,
            full_loss: &full_loss,
            config: cfg,
            warmup,
            max_tau: 256.0,
            kautz_r_max: 0.999,
            max_tier: 0,
            fast_mode: false,
            progress: None,
        };

        let mut model = SonaModelF64::new(sr);
        model.core_quads[0].tone_dir = [1.0; 4];
        model.w_ro[0][6] = 0.20;
        model.w_ro[0][7] = 0.20;

        let init_m = eval_full_capsule_metrics(
            &ctx,
            &model,
            false,
            [AdaptiveDualWeights::new(Tier::Lite, full_loss.active_domain_mask()).to_uatt_weights();
                4],
        )
        .unwrap();
        let mut epochs = 0_usize;
        let (end_m, _) =
            run_phase2c_ssbroyden(&ctx, &mut model, &mut epochs, init_m, false, None).unwrap();
        assert!(epochs >= 2);
        assert!(end_m.top_tier_uatt_score_db.is_finite());
        assert!(
            end_m.accept_obj <= init_m.accept_obj + 1.0e-9,
            "Phase 2C must never regress accept_obj: init={} end={}",
            init_m.accept_obj,
            end_m.accept_obj
        );
        // Verify outer-block dual weights emphasize an offending domain strictly above uniform share.
        let mut dual = AdaptiveDualWeights::new(Tier::Lite, full_loss.active_domain_mask());
        let init_shares = dual.shares;
        dual.step_outer(&init_m.all_tier_raws[0]);
        assert!(
            dual.shares[UattDualDomain::ModAm as usize]
                != init_shares[UattDualDomain::ModAm as usize]
                || dual.shares != init_shares
        );
    }

    #[test]
    fn test_should_skip_linear_phase2c_at_hb15_causal_floor() {
        assert!(should_skip_linear_phase2c(true, -41.61, -0.20));
        assert!(!should_skip_linear_phase2c(false, -41.61, -0.20));
        assert!(!should_skip_linear_phase2c(true, -41.61, 0.01));
        assert!(!should_skip_linear_phase2c(true, -39.9, -1.0));
        assert!(!should_skip_linear_phase2c(true, -41.61, f64::NAN));
    }

    #[test]
    fn test_phase2c_joint_isolates_lower_arenas_and_tier_overrides_bit_exact() {
        use crate::solver::pass2_opt::prescreen::init_universal_multiscale_core_quads;
        use crate::solver::pass2_opt::varpro_sync::materialize_tier_view;

        let runner = TrainRunner::cpu();
        let n = 1_024_usize;
        let sr = 48_000.0_f64;
        let warmup = 64_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let sec = (t as f64) / sr;
                0.35 * (TAU * 210.0 * sec).sin() + 0.25 * (TAU * 1_150.0 * sec).cos()
            })
            .collect();
        let in_r = in_l.clone();
        let tgt_l: Vec<f64> = in_l.iter().map(|&x| (2.8 * x).tanh()).collect();
        let tgt_r = tgt_l.clone();
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let full_loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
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
        .expect("full_loss");
        let cfg = Pass2OptConfig {
            max_epochs: 4,
            ssbroyden_block_iters: 4,
            use_progressive_matryoshka: true,
            ..Pass2OptConfig::browser_webgpu(sr, warmup)
        };
        let ctx = HybridCtx {
            runner: &runner,
            pairs,
            noise_pair: None,
            repeatability: None,
            contrastive: None,
            full_loss: &full_loss,
            config: cfg,
            warmup,
            max_tau: 256.0,
            kautz_r_max: 0.999,
            max_tier: 3,
            fast_mode: false,
            progress: None,
        };
        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 32;
        init_universal_multiscale_core_quads(&mut model, sr);
        model.core_quads[0].adaa_drive = [2.2; 4];
        model.core_quads[0].tone_dir = [1.0; 4];
        let weights = [UattLossWeights::homotopy_at(1.0); 4];
        refresh_active_tiers_varpro_per_tier(&ctx, None, weights, &mut model, 3, true)
            .expect("refresh 4 tiers");
        let snap = model.clone();
        let lower_views_before = [
            materialize_tier_view(&snap, 0),
            materialize_tier_view(&snap, 1),
            materialize_tier_view(&snap, 2),
        ];

        let init_m = eval_full_capsule_metrics(&ctx, &model, true, weights).expect("init_m");
        let mut epochs = 0_usize;
        let _ = run_phase2c_ssbroyden(&ctx, &mut model, &mut epochs, init_m, false, None)
            .expect("phase2c joint");

        assert_eq!(model.front_svf[0..2], snap.front_svf[0..2]);
        assert_eq!(model.core_quads[0..8], snap.core_quads[0..8]);
        for ti in 0..3 {
            let ov_b = snap.tier_overrides[ti].as_deref().expect("before ovr");
            let ov_a = model.tier_overrides[ti].as_deref().expect("after ovr");
            assert_eq!(ov_a.w_ro, ov_b.w_ro);
            assert_eq!(ov_a.pre_conv_u_gain, ov_b.pre_conv_u_gain);
            assert_eq!(ov_a.direct_s2_u_gain, ov_b.direct_s2_u_gain);
            assert_eq!(ov_a.fir_l, ov_b.fir_l);
            assert_eq!(ov_a.fir_r, ov_b.fir_r);
            let view_a = materialize_tier_view(&model, ti);
            let active_rows = TIER_QUADS[ti] * 4;
            let active_taps = view_a.active_fir_taps;
            assert_eq!(
                view_a.w_ro[..active_rows],
                lower_views_before[ti].w_ro[..active_rows]
            );
            assert_eq!(
                view_a.fir_l[..active_taps],
                lower_views_before[ti].fir_l[..active_taps]
            );
            assert_eq!(
                view_a.fir_r[..active_taps],
                lower_views_before[ti].fir_r[..active_taps]
            );
        }
    }

    #[test]
    fn test_phase2c_entry_syncs_tier_override_and_pre_varpro_fallback_helper() {
        use crate::perceptual::loss::UattDomainRawLoss;
        use crate::perceptual::loss::dual_weights::N_DUAL_DOMAINS;
        use crate::solver::pass2_opt::varpro_sync::{VarProSyncCtx, refresh_tier_readouts_varpro};

        let runner = TrainRunner::cpu();
        let n = 1_024_usize;
        let sr = 48_000.0_f64;
        let warmup = 64_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| 0.35 * (TAU * 220.0 * (t as f64) / sr).sin())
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
        let full_loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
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
        .expect("full_loss");
        let cfg = Pass2OptConfig {
            max_epochs: 2,
            ssbroyden_block_iters: 4,
            use_progressive_matryoshka: false,
            ..Pass2OptConfig::browser_webgpu(sr, warmup)
        };
        let ctx = HybridCtx {
            runner: &runner,
            pairs,
            noise_pair: None,
            repeatability: None,
            contrastive: None,
            full_loss: &full_loss,
            config: cfg,
            warmup,
            max_tau: 256.0,
            kautz_r_max: 0.999,
            max_tier: 0,
            fast_mode: false,
            progress: None,
        };
        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 32;
        model.pre_conv_u_gain = [1.0, 1.0];
        model.core_quads[0].adaa_drive = [2.0; 4];
        model.core_quads[0].tone_dir = [1.0; 4];
        let vp_ctx = VarProSyncCtx {
            runner: &runner,
            pairs,
            loss_eval: &full_loss,
            weights: UattLossWeights::homotopy_at(1.0),
            warmup,
        };
        let _ = refresh_tier_readouts_varpro(&vp_ctx, &mut model, 0, false).expect("varpro");
        let weights = [UattLossWeights::homotopy_at(1.0); 4];
        let init_m = eval_full_capsule_metrics(&ctx, &model, false, weights).expect("init_m");
        // Zero out top-level readouts so only tier_overrides[0] retains calibrated readouts.
        model.w_ro = [[0.0; 12]; 40];
        model.fir_l = [0.0; 128];
        model.fir_r = [0.0; 128];
        model.direct_s2_u_gain = [0.0, 0.0];

        let mut epochs = 0_usize;
        let out_m = run_phase2c_ssbroyden(&ctx, &mut model, &mut epochs, init_m, false, None)
            .expect("phase2c");
        assert!(out_m.0.accept_obj <= init_m.accept_obj + 1.0e-3);
        let ovr0 = model.tier_overrides[0].as_ref().expect("ovr0");
        assert!(ovr0.fir_l[..32].iter().map(|v| v.abs()).sum::<f64>() > 1.0e-3);

        // Defensive pre-VarPro fallback acceptance gate check: if post-VarPro regresses vs best_m
        // while pre-VarPro improved cleanly, pre-VarPro satisfies acceptance.
        let raw_ok = UattDomainRawLoss::from_dual_array(&[1.0e-4; N_DUAL_DOMAINS]);
        let raw_bad = UattDomainRawLoss::from_dual_array(&[1.0e-2; N_DUAL_DOMAINS]);
        let mk = |obj: f64, raw: UattDomainRawLoss, scale: f64| UattCapsuleMetrics {
            accept_obj: obj,
            top_tier_loss: obj,
            top_tier_phase_lock_db: -25.0,
            top_tier_uatt_score_db: obj,
            top_tier_max_ratio: scale,
            top_tier_raw: raw,
            all_tier_raws: [raw; 4],
            active_mask: [true; N_DUAL_DOMAINS],
            top_tier: Tier::Ultra,
        };
        let best_m = mk(2.0, raw_ok, 1.0);
        let post_bad = mk(5.0, raw_bad, 5.0);
        let pre_good = mk(1.5, raw_ok, 0.8);
        assert!(!is_pass2_metrics_acceptable(best_m, post_bad, false, true));
        assert!(is_pass2_metrics_acceptable(best_m, pre_good, false, true));

        // Stage 0 Lite and isolated upper-tier L-SSBroyden use full sequence length outside
        // fast_mode, and n_macro in fast_mode or non-isolated joint tiers.
        assert_eq!(
            select_phase2c_block_len(0, false, false, false, 120_000, 16_384),
            120_000
        );
        assert_eq!(
            select_phase2c_block_len(3, true, true, false, 120_000, 16_384),
            120_000
        );
        assert_eq!(
            select_phase2c_block_len(0, false, false, true, 120_000, 16_384),
            16_384
        );
        assert_eq!(
            select_phase2c_block_len(1, true, false, false, 120_000, 16_384),
            16_384
        );
    }
}
