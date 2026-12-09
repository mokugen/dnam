//! Phase 2B progressive `4 -> 6 -> 8 -> 10` core-quad growth, chunked `AdamW` optimization with
//! repeatability-budget-normalized dual shares, periodic `uplo='U'` VarPro refresh, and `PCGrad`
//! (`ADR-0029`, `ref[train.pipeline.backbone-trajectory-opt]`).

mod stage_eval;

use stage_eval::restore_frozen_lower_arena_phys;
pub(super) use stage_eval::{
    restore_frozen_lower_arena_fields, symmetrize_mono_model_in_pass2,
    symmetrize_mono_top_and_single_tier, zero_lower_arena_grads,
};

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::linalg::adamw::{AdamWConfig, AdamWState, cosine_lr_with_warmup};
use crate::linalg::coords::ScaledCoordSpace;
use crate::perceptual::loss::UattLossWeights;
use crate::perceptual::loss::dual_weights::AdaptiveDualWeights;

use super::super::super::model::SonaModelF64;
use super::super::prescreen::init_universal_multiscale_core_quads;
use super::super::theta::{TIER_QUADS, has_active_op_t};
use super::windows::{
    HybridCtx, UattCapsuleMetrics, WindowEval, allocate_stage_steps, build_dry_stratified_windows,
    compute_two_scale_schedule, eval_full_capsule_metrics, eval_tier_prefix_metrics,
    is_pass2_metrics_acceptable, phase2_layout_for_tier, publish_progress,
    refresh_active_tiers_varpro_per_tier, refresh_lower_tiers_varpro_full,
    sync_single_tier_override_readouts_from_model, sync_tier_overrides_readouts_from_model,
    sync_top_level_from_tier_override, tier_for_index,
};
use stage_eval::{
    AdamwChunkStepArgs, dual_tier_weights, eval_adamw_chunks_step, eval_post_refresh_chunk_loss,
    expand_stage_with_guarded_varpro, expand_with_guarded_varpro_full,
    guard_post_stage_varpro_refresh, maybe_update_stage_best, polish_stage0_lite_with_ssbroyden,
    refresh_final_varpro_guarded, select_preferred_full_stage_model, shield_lower_arena_steps,
    should_accept_phase2b_stage, should_skip_linear_phase2b, track_full_stage_best,
};

pub(super) fn run_phase2b_progressive_adamw(
    ctx: &HybridCtx<'_>,
    model: &mut SonaModelF64,
    global_epochs: &mut usize,
    linear_only: bool,
    keep_clean_quad0: bool,
) -> Result<UattCapsuleMetrics, TrainError> {
    run_phase2b_progressive_adamw_from_stage(
        ctx,
        model,
        global_epochs,
        linear_only,
        keep_clean_quad0,
        0,
    )
}

fn run_phase2b_progressive_adamw_from_stage(
    ctx: &HybridCtx<'_>,
    model: &mut SonaModelF64,
    global_epochs: &mut usize,
    linear_only: bool,
    keep_clean_quad0: bool,
    start_stage: usize,
) -> Result<UattCapsuleMetrics, TrainError> {
    let is_mono_tied = ctx.config.single_input && !ctx.config.is_stereo;
    if is_mono_tied && start_stage == 0 {
        symmetrize_mono_model_in_pass2(model);
    }
    let use_joint = ctx.config.use_progressive_matryoshka && ctx.max_tier > 0;
    let stages: Vec<usize> = if linear_only || !use_joint {
        vec![ctx.max_tier]
    } else {
        (start_stage.min(ctx.max_tier)..=ctx.max_tier).collect()
    };
    let mut total_steps = if ctx.fast_mode {
        ctx.config
            .adamw_steps
            .min(ctx.config.max_epochs.max(2) * 4)
            .max(stages.len() * 3)
    } else if !linear_only && use_joint && ctx.config.adamw_steps >= 24 {
        (ctx.config.adamw_steps * 3).max(112)
    } else if !linear_only && ctx.config.adamw_steps >= 24 {
        (ctx.config.adamw_steps * 2).max(stages.len() * 14)
    } else {
        ctx.config.adamw_steps.max(stages.len() * 4)
    };
    if linear_only {
        total_steps = total_steps.min(16);
    }
    let stage_plan = allocate_stage_steps(&stages, total_steps);
    let sched = compute_two_scale_schedule(
        ctx.config.sample_rate_hz,
        ctx.pairs.aligned_len(),
        ctx.config.fast_threshold_stop,
    );
    let chunks = build_dry_stratified_windows(ctx, sched.n_fast, sched.k_fast_windows)?;
    let stage0_chunks = if !linear_only && use_joint && ctx.pairs.aligned_len() > 32_768 {
        build_dry_stratified_windows(ctx, sched.n_fast, sched.k_fast_windows.max(5))?
    } else {
        Vec::new()
    };
    let refresh_every = ctx.config.varpro_refresh_interval.max(1);

    let active_mask = ctx.full_loss.active_domain_mask();
    let mut dual_tiers = [
        AdaptiveDualWeights::new(tier_for_index(0), active_mask),
        AdaptiveDualWeights::new(tier_for_index(1), active_mask),
        AdaptiveDualWeights::new(tier_for_index(2), active_mask),
        AdaptiveDualWeights::new(tier_for_index(3), active_mask),
    ];
    let init_weights = dual_tier_weights(&dual_tiers);
    let init_m = eval_full_capsule_metrics(ctx, model, use_joint, init_weights)?;
    if should_skip_linear_phase2b(
        linear_only,
        init_m.top_tier_phase_lock_db,
        init_m.top_tier_uatt_score_db,
    ) {
        return Ok(init_m);
    }
    let initial_snapshot = model.clone();

    let adamw_cfg = AdamWConfig {
        lr_max: if use_joint { 1.6e-2 } else { 1.25e-2 },
        lr_min: if use_joint { 1.0e-3 } else { 3.0e-4 },
        warmup_steps: (total_steps / 10).min(4),
        beta1: 0.9,
        beta2: 0.999,
        eps: 1.0e-8,
        weight_decay: 0.0,
        grad_clip_norm: 10.0,
    };

    if !linear_only
        && use_joint
        && model.core_quads[1..]
            .iter()
            .all(|q| q.adaa_drive.iter().all(|&d| d.abs() < 1.0e-9))
    {
        init_universal_multiscale_core_quads(model, ctx.config.sample_rate_hz);
    }

    let mut global_step = 0_usize;
    let mut prev_stage: Option<usize> = (start_stage > 0).then(|| start_stage - 1);
    let mut best_acceptable_stage: Option<(UattCapsuleMetrics, SonaModelF64)> = None;
    let mut last_accepted_stage: Option<(usize, SonaModelF64)> = None;
    for (stage_ti, stage_steps) in stage_plan {
        let freeze_lower = use_joint && !linear_only && stage_ti > 0;
        let active_chunks: &[WindowEval] = if stage_ti == 0 && !stage0_chunks.is_empty() {
            &stage0_chunks
        } else {
            &chunks
        };
        let single_chunk = active_chunks.len() == 1;
        if let Some(pt) = prev_stage {
            let expand_weights = dual_tier_weights(&dual_tiers);
            expand_stage_with_guarded_varpro(
                ctx,
                model,
                pt,
                stage_ti,
                use_joint,
                expand_weights,
                is_mono_tied,
            )?;
        }
        prev_stage = Some(stage_ti);

        let stage_entry_model = model.clone();
        let entry_weights = dual_tier_weights(&dual_tiers);
        let stage_entry_m =
            eval_tier_prefix_metrics(ctx, model, stage_ti, use_joint, entry_weights)?;
        for (ti, dt) in dual_tiers.iter_mut().enumerate().take(stage_ti + 1) {
            if use_joint || ti == stage_ti {
                dt.step_outer(&stage_entry_m.all_tier_raws[ti]);
            }
        }

        let q_t = TIER_QUADS[stage_ti];
        let has_op_t = has_active_op_t(model, q_t);
        let include_extras = has_op_t || model.active_kautz_pairs > 0;
        let include_readouts = keep_clean_quad0;
        let layout = phase2_layout_for_tier(
            model,
            stage_ti,
            linear_only,
            include_extras,
            include_readouts,
            ctx.max_tau,
            ctx.kautz_r_max,
        );
        let (init_phys, bounds) = layout.pack(model);
        let scales = layout.coord_scales(active_chunks.first().map_or(0, |c| c.len()));
        let (space, mut u) = ScaledCoordSpace::new(
            "run_phase2b_progressive_adamw",
            &init_phys,
            &bounds,
            Some(&scales),
        )?;
        let ro_mask = layout.readout_coupled_mask();
        let dim = layout.dim();
        let mut x = vec![0.0_f64; dim];
        let mut jac = vec![0.0_f64; dim];
        let mut gu = vec![0.0_f64; dim];
        let mut gu_acc = vec![0.0_f64; dim];
        let mut gu_tmp = vec![0.0_f64; dim];
        let mut u_prev = vec![0.0_f64; dim];
        let mut adamw = AdamWState::new(dim);

        let mut work_model = model.clone();
        let mut best_stage_model = model.clone();
        let mut best_stage_loss = f64::INFINITY;
        let mut best_full_stage: Option<(UattCapsuleMetrics, SonaModelF64)> = None;
        let tier_weights = dual_tier_weights(&dual_tiers);

        for local_step in 0..stage_steps {
            space.decode(&u, &mut x, &mut jac);
            if freeze_lower {
                restore_frozen_lower_arena_phys(
                    &layout.arena_of_param,
                    stage_ti as u8,
                    &init_phys,
                    &mut x,
                );
            }
            layout.unpack(&x, &mut work_model);
            if freeze_lower {
                restore_frozen_lower_arena_fields(&stage_entry_model, &mut work_model, stage_ti);
                if is_mono_tied {
                    symmetrize_mono_top_and_single_tier(&mut work_model, stage_ti);
                }
                sync_single_tier_override_readouts_from_model(&mut work_model, stage_ti);
            } else {
                if is_mono_tied {
                    symmetrize_mono_model_in_pass2(&mut work_model);
                }
                sync_tier_overrides_readouts_from_model(&mut work_model, stage_ti);
            }
            let step_loss = eval_adamw_chunks_step(
                &AdamwChunkStepArgs {
                    ctx,
                    chunks: active_chunks,
                    layout: &layout,
                    space: &space,
                    jac: &jac,
                    work_model: &work_model,
                    stage_ti,
                    use_joint_inner: use_joint && !freeze_lower,
                    tier_weights,
                },
                &mut gu,
                &mut gu_acc,
                &mut gu_tmp,
            )?;

            maybe_update_stage_best(
                step_loss,
                &work_model,
                &mut best_stage_loss,
                &mut best_stage_model,
            );

            let local_warm = (((local_step + 1) as f64) / 3.0).min(1.0);
            let lr = cosine_lr_with_warmup(global_step, total_steps, &adamw_cfg) * local_warm;
            if freeze_lower {
                u_prev.copy_from_slice(&u);
                zero_lower_arena_grads(&layout.arena_of_param, stage_ti as u8, &mut gu);
            }
            adamw.step_u(&mut u, &mut gu, lr, &adamw_cfg, Some(space.scales()));
            if freeze_lower {
                shield_lower_arena_steps(&layout.arena_of_param, stage_ti as u8, &u_prev, &mut u);
            }
            *global_epochs += 1;
            global_step += 1;

            if (local_step + 1) % refresh_every == 0 || local_step + 1 == stage_steps {
                space.decode(&u, &mut x, &mut jac);
                if freeze_lower {
                    restore_frozen_lower_arena_phys(
                        &layout.arena_of_param,
                        stage_ti as u8,
                        &init_phys,
                        &mut x,
                    );
                }
                layout.unpack(&x, &mut work_model);
                if freeze_lower {
                    restore_frozen_lower_arena_fields(
                        &stage_entry_model,
                        &mut work_model,
                        stage_ti,
                    );
                    sync_single_tier_override_readouts_from_model(&mut work_model, stage_ti);
                } else {
                    if is_mono_tied {
                        symmetrize_mono_model_in_pass2(&mut work_model);
                    }
                    sync_tier_overrides_readouts_from_model(&mut work_model, stage_ti);
                }
                let first_win = active_chunks.first();
                let first_win_len = first_win.map_or(0, |c| c.len());
                let win_covers_signal = first_win_len * 2 >= ctx.pairs.aligned_len();
                let refresh_win = if single_chunk && win_covers_signal {
                    first_win
                } else {
                    None
                };
                if win_covers_signal || !single_chunk {
                    refresh_active_tiers_varpro_per_tier(
                        ctx,
                        refresh_win,
                        tier_weights,
                        &mut work_model,
                        stage_ti,
                        use_joint && !freeze_lower,
                    )?;
                    sync_top_level_from_tier_override(&mut work_model, stage_ti);
                    if is_mono_tied {
                        if freeze_lower {
                            symmetrize_mono_top_and_single_tier(&mut work_model, stage_ti);
                        } else {
                            symmetrize_mono_model_in_pass2(&mut work_model);
                        }
                    }
                    adamw.reset_moments_mask(&ro_mask);
                    if include_readouts {
                        let (re_x, _) = layout.pack(&work_model);
                        space.encode(&re_x, &mut u);
                    }
                }
                let post_loss = eval_post_refresh_chunk_loss(
                    ctx,
                    active_chunks,
                    &layout,
                    &work_model,
                    stage_ti,
                    use_joint && !freeze_lower,
                    tier_weights,
                )?;
                maybe_update_stage_best(
                    post_loss,
                    &work_model,
                    &mut best_stage_loss,
                    &mut best_stage_model,
                );
                if !single_chunk {
                    track_full_stage_best(
                        ctx,
                        &work_model,
                        stage_ti,
                        use_joint,
                        tier_weights,
                        stage_entry_m,
                        &mut best_full_stage,
                    )?;
                }
            }

            let perm = ((global_step * 500) / total_steps.max(1)).clamp(50, 500) as u16;
            publish_progress(
                ctx.progress,
                perm,
                global_step,
                total_steps,
                best_stage_loss,
                Tier::Ultra,
            );
        }

        let first_win_len = active_chunks.first().map_or(0, |c| c.len());
        if !single_chunk && first_win_len * 2 < ctx.pairs.aligned_len() {
            guard_post_stage_varpro_refresh(
                ctx,
                &mut best_stage_model,
                stage_ti,
                use_joint,
                freeze_lower,
                is_mono_tied,
                tier_weights,
            )?;
        }
        let stage_end_m =
            eval_tier_prefix_metrics(ctx, &best_stage_model, stage_ti, use_joint, tier_weights)?;
        let (stage_end_m, best_stage_model) = select_preferred_full_stage_model(
            stage_entry_m,
            stage_end_m,
            best_stage_model,
            best_full_stage,
            use_joint,
        );
        if should_accept_phase2b_stage(stage_entry_m, stage_end_m, use_joint) {
            *model = best_stage_model;
            last_accepted_stage = Some((stage_ti, model.clone()));
        } else {
            *model = stage_entry_model;
        }
        if stage_ti == 0
            && !linear_only
            && !ctx.fast_mode
            && use_joint
            && ctx.config.ssbroyden_block_iters >= 8
            && polish_stage0_lite_with_ssbroyden(ctx, model, global_epochs, tier_weights)?
        {
            last_accepted_stage = Some((0, model.clone()));
        }
        if use_joint && stage_ti < ctx.max_tier {
            let (cand_m, stage_full_cand) =
                expand_with_guarded_varpro_full(ctx, model, stage_ti, use_joint, tier_weights)?;
            if is_pass2_metrics_acceptable(init_m, cand_m, use_joint, false)
                && best_acceptable_stage
                    .as_ref()
                    .is_none_or(|(prev_m, _)| cand_m.accept_obj < prev_m.accept_obj)
            {
                best_acceptable_stage = Some((cand_m, stage_full_cand));
            }
        }
    }

    let final_weights = dual_tier_weights(&dual_tiers);
    let varpro_weights = UattLossWeights::homotopy_at(1.0);
    let final_m = refresh_final_varpro_guarded(
        ctx,
        model,
        use_joint,
        linear_only,
        is_mono_tied,
        final_weights,
    )?;
    if !is_pass2_metrics_acceptable(init_m, final_m, use_joint, false) {
        if let Some((best_m, best_model)) = best_acceptable_stage {
            *model = best_model;
            return Ok(best_m);
        }
        if let Some((acc_ti, acc_model)) = last_accepted_stage {
            let (acc_m, acc_full) =
                expand_with_guarded_varpro_full(ctx, &acc_model, acc_ti, use_joint, final_weights)?;
            *model = acc_full;
            return Ok(acc_m);
        }
        *model = initial_snapshot;
        if use_joint {
            refresh_lower_tiers_varpro_full(ctx, varpro_weights, model)?;
            return eval_full_capsule_metrics(ctx, model, use_joint, final_weights);
        }
        Ok(init_m)
    } else {
        Ok(final_m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::pass2_opt::matryoshka::expand_model_to_tier;

    #[test]
    fn test_should_skip_linear_phase2b_at_hb15_causal_floor() {
        assert!(should_skip_linear_phase2b(true, -41.61, -1.25));
        assert!(!should_skip_linear_phase2b(false, -41.61, -1.25));
        assert!(!should_skip_linear_phase2b(true, -41.61, 0.05));
        assert!(!should_skip_linear_phase2b(true, -39.5, -0.5));
        assert!(!should_skip_linear_phase2b(true, f64::NAN, -0.5));
    }

    #[test]
    fn test_orthoseed_activates_multiscale_quads_and_preserves_tier_expansion_varpro_readouts() {
        use crate::losses::canonical_ltas_33_centers_hz;
        use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig};
        use crate::runner::TrainRunner;
        use crate::solver::model::StereoTrainingPairs;
        use crate::solver::pass2_opt::Pass2OptConfig;
        use crate::solver::pass2_opt::prescreen::build_clean_broadband_polyadaa_candidate;

        let sr = 48_000.0_f64;
        let n = 1_024_usize;
        let warmup = 32_usize;
        let centers = canonical_ltas_33_centers_hz();
        let make_sig = |phase: f64| -> Vec<f64> {
            (0..n)
                .map(|t| {
                    let sec = (t as f64) / sr;
                    centers
                        .iter()
                        .enumerate()
                        .map(|(b, &fc)| {
                            0.025
                                * (core::f64::consts::TAU * fc * sec + phase + 0.29 * (b as f64))
                                    .sin()
                        })
                        .sum()
                })
                .collect()
        };
        let in_l = make_sig(0.0);
        let in_r = make_sig(0.4);
        // 720 Hz HPF -> tanh saturation so Quad 4 (720 Hz HPF) + multiscale quads carry signal.
        let run_hpf_tanh = |xs: &[f64]| -> Vec<f64> {
            let alpha = (-core::f64::consts::TAU * 720.0 / sr).exp();
            let mut lp = 0.0_f64;
            xs.iter()
                .map(|&x| {
                    lp = alpha * lp + (1.0 - alpha) * x;
                    let hp = x - lp;
                    0.55 * (3.2 * hp).tanh() + 0.15 * x
                })
                .collect()
        };
        let tgt_l = run_hpf_tanh(&in_l);
        let tgt_r = run_hpf_tanh(&in_r);
        let noise = vec![1.0e-5_f64; n];
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let full_loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs,
            Some((&noise, &noise)),
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let runner = TrainRunner::cpu();
        let cfg = Pass2OptConfig {
            sample_rate_hz: sr,
            warmup_frames: warmup,
            active_quads: 6,
            use_progressive_matryoshka: true,
            adamw_steps: 8,
            max_epochs: 2,
            ..Pass2OptConfig::default()
        };
        let ctx = HybridCtx {
            runner: &runner,
            pairs,
            noise_pair: Some((&noise, &noise)),
            repeatability: None,
            contrastive: None,
            full_loss: &full_loss,
            config: cfg,
            warmup,
            max_tau: 512.0,
            kautz_r_max: 0.9992,
            max_tier: 1,
            fast_mode: true,
            progress: None,
        };

        // 1. Direct tier expansion 0 -> 1 preserves VarPro-solved Full readouts across sync.
        let mut base = build_clean_broadband_polyadaa_candidate(&SonaModelF64::new(sr), sr);
        init_universal_multiscale_core_quads(&mut base, sr);
        let w = UattLossWeights::homotopy_at(1.0);
        refresh_active_tiers_varpro_per_tier(&ctx, None, [w; 4], &mut base, 0, false).unwrap();
        sync_top_level_from_tier_override(&mut base, 0);
        expand_model_to_tier(&mut base, 0, 1);
        refresh_active_tiers_varpro_per_tier(&ctx, None, [w; 4], &mut base, 1, false).unwrap();
        sync_top_level_from_tier_override(&mut base, 1);
        let full_ro_before: f64 = (16..24)
            .map(|r| base.w_ro[r][6..12].iter().map(|v| v.abs()).sum::<f64>())
            .sum();
        assert!(
            full_ro_before > 1.0e-4,
            "tier 0->1 VarPro expansion must solve non-zero Full readouts in top-level w_ro: {full_ro_before}"
        );
        sync_tier_overrides_readouts_from_model(&mut base, 1);
        let ovr1 = base.tier_overrides[1]
            .as_ref()
            .expect("tier_overrides[1] populated");
        for row in 16..24 {
            assert_eq!(ovr1.w_ro[row][6..12], base.w_ro[row][6..12]);
        }

        // 2. Full OrthoSeed entry in run_phase2b_progressive_adamw activates core_quads[1..=9]
        // without clobbering core_quads[0] or wiping expanded tier readouts.
        let mut ortho = build_clean_broadband_polyadaa_candidate(&SonaModelF64::new(sr), sr);
        assert!(
            ortho.core_quads[1..]
                .iter()
                .all(|q| q.adaa_drive.iter().all(|&d| d == 0.0))
        );
        let mut global_epochs = 0_usize;
        let _metrics =
            run_phase2b_progressive_adamw(&ctx, &mut ortho, &mut global_epochs, false, true)
                .unwrap();
        assert!(global_epochs > 0);
        assert!(
            ortho.core_quads[1..=9]
                .iter()
                .all(|q| q.adaa_drive.iter().any(|&d| d > 0.1)),
            "OrthoSeed entry must activate multiscale core_quads[1..=9] out of zero-gradient saddle"
        );
        assert!(
            ortho.core_quads[0].tone_dir.iter().all(|&v| v > 0.5),
            "keep_clean_quad0 must preserve OrthoSeed Quad 0 direct path: {:?}",
            ortho.core_quads[0].tone_dir
        );
        let ovr1_after = ortho.tier_overrides[1]
            .as_ref()
            .expect("tier_overrides[1] must remain present");
        let ovr1_l1: f64 = (16..24)
            .map(|r| {
                ovr1_after.w_ro[r][6..12]
                    .iter()
                    .map(|v| v.abs())
                    .sum::<f64>()
            })
            .sum();
        assert!(
            ovr1_l1 > 1.0e-4,
            "tier_overrides[1] Full readouts must survive Phase 2B AdamW steps: {ovr1_l1}"
        );
    }

    #[test]
    fn test_phase2b_4tier_chain01_lpf_od_and_chain03_clean_blend_no_stage3_oob_revert() {
        use crate::losses::canonical_ltas_33_centers_hz;
        use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig};
        use crate::runner::TrainRunner;
        use crate::solver::model::StereoTrainingPairs;
        use crate::solver::pass2_opt::Pass2OptConfig;
        use crate::solver::pass2_opt::prescreen::build_clean_broadband_polyadaa_candidate;

        let sr = 48_000.0_f64;
        let n = 4_096_usize;
        let warmup = 64_usize;
        let centers = canonical_ltas_33_centers_hz();
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let sec = (t as f64) / sr;
                centers
                    .iter()
                    .enumerate()
                    .map(|(b, &fc)| {
                        0.03 * (core::f64::consts::TAU * fc * sec + 0.29 * (b as f64)).sin()
                    })
                    .sum()
            })
            .collect();
        let in_r = in_l.clone();
        // Chain-01-like: 720 Hz 1st-order HPF -> tanh(3.98 * hp) -> 2263 Hz 1st-order LPF * 0.35.
        let a_hp = (-core::f64::consts::TAU * 720.0 / sr).exp();
        let a_lp = (-core::f64::consts::TAU * 2_263.0 / sr).exp();
        let (mut lp_h, mut lp_o) = (0.0_f64, 0.0_f64);
        let c1_tgt: Vec<f64> = in_l
            .iter()
            .map(|&x| {
                lp_h = a_hp * lp_h + (1.0 - a_hp) * x;
                let hp = x - lp_h;
                let sat = (3.98 * hp).tanh();
                lp_o = a_lp * lp_o + (1.0 - a_lp) * sat;
                0.35 * lp_o
            })
            .collect();
        let noise = vec![1.0e-5_f64; n];
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &c1_tgt,
            target_r: &c1_tgt,
        };
        let full_loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs,
            Some((&noise, &noise)),
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                is_stereo: false,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let runner = TrainRunner::cpu();
        let cfg = Pass2OptConfig {
            sample_rate_hz: sr,
            warmup_frames: warmup,
            active_quads: 10,
            use_progressive_matryoshka: true,
            adamw_steps: 16,
            max_epochs: 8,
            is_stereo: false,
            ..Pass2OptConfig::default()
        };
        let ctx = HybridCtx {
            runner: &runner,
            pairs,
            noise_pair: Some((&noise, &noise)),
            repeatability: None,
            contrastive: None,
            full_loss: &full_loss,
            config: cfg,
            warmup,
            max_tau: 512.0,
            kautz_r_max: 0.9992,
            max_tier: 3,
            fast_mode: false,
            progress: None,
        };
        let mut model = build_clean_broadband_polyadaa_candidate(&SonaModelF64::new(sr), sr);
        let mut global_epochs = 0_usize;
        let m = run_phase2b_progressive_adamw(&ctx, &mut model, &mut global_epochs, false, true)
            .unwrap();
        assert!(
            m.top_tier_phase_lock_db < -18.0,
            "4-tier Chain-01-like Phase 2B must clear -18 dB, got PL={:.2} dB uatt={:.2} dB max_ratio={:.3}",
            m.top_tier_phase_lock_db,
            m.top_tier_uatt_score_db,
            m.top_tier_max_ratio
        );

        // Also test Chain-03-like parallel clean blend (mid LPF + 458 Hz HPF -> tanh(4.72 * hp)).
        let a_mid = (-core::f64::consts::TAU * 764.0 / sr).exp();
        let a_drv = (-core::f64::consts::TAU * 458.0 / sr).exp();
        let (mut st_mid, mut st_drv) = (0.0_f64, 0.0_f64);
        let c3_tgt: Vec<f64> = in_l
            .iter()
            .map(|&x| {
                st_mid += (1.0 - a_mid) * (x - st_mid);
                let clean = 0.575 * (0.65 * x + 0.35 * st_mid);
                st_drv += (1.0 - a_drv) * (x - st_drv);
                let hp = x - st_drv;
                let clipped = ((8.5 * hp).clamp(-1.8, 1.8) / 1.8).tanh();
                0.45 * (clean + 0.575 * clipped)
            })
            .collect();
        let c3_pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &c3_tgt,
            target_r: &c3_tgt,
        };
        let c3_loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            c3_pairs,
            Some((&noise, &noise)),
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                is_stereo: true,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let c3_cfg = Pass2OptConfig {
            is_stereo: true,
            ..cfg
        };
        let c3_ctx = HybridCtx {
            pairs: c3_pairs,
            full_loss: &c3_loss,
            config: c3_cfg,
            ..ctx
        };
        let mut c3_model = build_clean_broadband_polyadaa_candidate(&SonaModelF64::new(sr), sr);
        let mut c3_epochs = 0_usize;
        let c3_m =
            run_phase2b_progressive_adamw(&c3_ctx, &mut c3_model, &mut c3_epochs, false, true)
                .unwrap();
        assert!(
            c3_m.top_tier_phase_lock_db < -18.0,
            "4-tier Chain-03-like Phase 2B must clear -18 dB, got PL={:.2} dB uatt={:.2} dB max_ratio={:.3}",
            c3_m.top_tier_phase_lock_db,
            c3_m.top_tier_uatt_score_db,
            c3_m.top_tier_max_ratio
        );
    }

    #[test]
    fn test_phase2b_4tier_chain01_with_silent_gap_no_initial_snapshot_revert() {
        use crate::losses::canonical_ltas_33_centers_hz;
        use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig};
        use crate::runner::TrainRunner;
        use crate::solver::model::StereoTrainingPairs;
        use crate::solver::pass2_opt::Pass2OptConfig;
        use crate::solver::pass2_opt::prescreen::build_clean_broadband_polyadaa_candidate;

        let sr = 48_000.0_f64;
        let n = 4_800_usize;
        let warmup = 64_usize;
        let centers = canonical_ltas_33_centers_hz();
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                if (3_000..4_200).contains(&t) {
                    return 0.0;
                }
                let sec = (t as f64) / sr;
                centers
                    .iter()
                    .enumerate()
                    .map(|(b, &fc)| {
                        0.03 * (core::f64::consts::TAU * fc * sec + 0.29 * (b as f64)).sin()
                    })
                    .sum()
            })
            .collect();
        let in_r = in_l.clone();
        let a_hp = (-core::f64::consts::TAU * 720.0 / sr).exp();
        let a_lp = (-core::f64::consts::TAU * 2_263.0 / sr).exp();
        let (mut lp_h, mut lp_o) = (0.0_f64, 0.0_f64);
        let c1_tgt: Vec<f64> = in_l
            .iter()
            .map(|&x| {
                lp_h = a_hp * lp_h + (1.0 - a_hp) * x;
                let hp = x - lp_h;
                let sat = (3.98 * hp).tanh();
                lp_o = a_lp * lp_o + (1.0 - a_lp) * sat;
                0.35 * lp_o
            })
            .collect();
        let noise = vec![1.0e-5_f64; n];
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &c1_tgt,
            target_r: &c1_tgt,
        };
        let full_loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs,
            Some((&noise, &noise)),
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                is_stereo: false,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let runner = TrainRunner::cpu();
        let cfg = Pass2OptConfig {
            sample_rate_hz: sr,
            warmup_frames: warmup,
            active_quads: 10,
            use_progressive_matryoshka: true,
            adamw_steps: 16,
            max_epochs: 8,
            is_stereo: false,
            ..Pass2OptConfig::default()
        };
        let ctx = HybridCtx {
            runner: &runner,
            pairs,
            noise_pair: Some((&noise, &noise)),
            repeatability: None,
            contrastive: None,
            full_loss: &full_loss,
            config: cfg,
            warmup,
            max_tau: 512.0,
            kautz_r_max: 0.9992,
            max_tier: 3,
            fast_mode: false,
            progress: None,
        };
        let mut model = build_clean_broadband_polyadaa_candidate(&SonaModelF64::new(sr), sr);
        let mut global_epochs = 0_usize;
        let m = run_phase2b_progressive_adamw(&ctx, &mut model, &mut global_epochs, false, true)
            .unwrap();
        assert!(
            model.core_quads[1..]
                .iter()
                .all(|q| q.adaa_drive.iter().any(|&d| d > 0.0)),
            "Phase 2B must retain activated multiscale core_quads[1..] without reverting to initial_snapshot"
        );
        assert!(
            m.top_tier_phase_lock_db < -24.0,
            "4-tier Chain-01-like silent-gap Phase 2B must clear -24 dB, got PL={:.2} dB uatt={:.2} dB max_ratio={:.3}",
            m.top_tier_phase_lock_db,
            m.top_tier_uatt_score_db,
            m.top_tier_max_ratio
        );
    }
}
