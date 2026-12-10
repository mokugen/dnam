//! Single-stage `AdamW` + VarPro refresh loop for [`super`] (`ADR-0029`).

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::linalg::adamw::{AdamWConfig, AdamWState, cosine_lr_with_warmup};
use crate::linalg::coords::ScaledCoordSpace;
use crate::perceptual::loss::dual_weights::AdaptiveDualWeights;

use super::super::super::super::model::SonaModelF64;
use super::super::super::theta::{TIER_QUADS, has_active_op_t};
use super::super::windows::{
    HybridCtx, UattCapsuleMetrics, WindowEval, eval_single_tier_raw_only, eval_tier_prefix_metrics,
    is_pass2_metrics_acceptable, phase2_layout_for_tier, publish_progress,
    refresh_active_tiers_varpro_per_tier, sync_single_tier_override_readouts_from_model,
    sync_tier_overrides_readouts_from_model, sync_top_level_from_tier_override,
};
use super::stage_eval::{
    AdamwChunkStepArgs, dual_tier_weights, eval_adamw_chunks_step, eval_post_refresh_chunk_loss,
    expand_stage_with_guarded_varpro, expand_with_guarded_varpro_full,
    guard_post_stage_varpro_refresh, maybe_update_stage_best, polish_stage0_lite_with_ssbroyden,
    restore_frozen_lower_arena_fields, restore_frozen_lower_arena_phys,
    select_preferred_full_stage_model, shield_lower_arena_steps, should_accept_phase2b_stage,
    symmetrize_mono_model_in_pass2, symmetrize_mono_top_and_single_tier, track_full_stage_best,
    zero_lower_arena_grads,
};

pub(super) struct Phase2bStageConfig<'a> {
    pub ctx: &'a HybridCtx<'a>,
    pub adamw_cfg: &'a AdamWConfig,
    pub total_steps: usize,
    pub refresh_every: usize,
    pub use_joint: bool,
    pub linear_only: bool,
    pub keep_clean_quad0: bool,
    pub is_mono_tied: bool,
    pub init_m: UattCapsuleMetrics,
}

pub(super) struct Phase2bStageLoopState {
    pub global_step: usize,
    pub global_epochs: usize,
    pub prev_stage: Option<usize>,
    pub dual_tiers: [AdaptiveDualWeights; 4],
    pub best_acceptable_stage: Option<(UattCapsuleMetrics, SonaModelF64)>,
    pub last_accepted_stage: Option<(usize, SonaModelF64)>,
}

pub(super) fn run_phase2b_stage(
    cfg: &Phase2bStageConfig<'_>,
    model: &mut SonaModelF64,
    state: &mut Phase2bStageLoopState,
    active_chunks: &[WindowEval],
    stage_ti: usize,
    stage_steps: usize,
) -> Result<(), TrainError> {
    let ctx = cfg.ctx;
    let freeze_lower = cfg.use_joint && !cfg.linear_only && stage_ti > 0;
    let single_chunk = active_chunks.len() == 1;
    if let Some(pt) = state.prev_stage {
        let expand_weights = dual_tier_weights(&state.dual_tiers);
        expand_stage_with_guarded_varpro(
            ctx,
            model,
            pt,
            stage_ti,
            cfg.use_joint,
            expand_weights,
            cfg.is_mono_tied,
        )?;
    }
    state.prev_stage = Some(stage_ti);
    if model.tier_overrides[stage_ti.min(3)].is_some() {
        sync_top_level_from_tier_override(model, stage_ti);
    }

    let stage_entry_model = model.clone();
    let entry_weights = dual_tier_weights(&state.dual_tiers);
    let stage_entry_m =
        eval_tier_prefix_metrics(ctx, model, stage_ti, cfg.use_joint, entry_weights)?;
    for (ti, dt) in state.dual_tiers.iter_mut().enumerate().take(stage_ti + 1) {
        if cfg.use_joint || ti == stage_ti {
            dt.step_outer(&stage_entry_m.all_tier_raws[ti]);
        }
    }

    let q_t = TIER_QUADS[stage_ti];
    let has_op_t = has_active_op_t(model, q_t);
    let include_extras = has_op_t || model.active_kautz_pairs > 0;
    let include_readouts = cfg.keep_clean_quad0;
    let layout = phase2_layout_for_tier(
        model,
        stage_ti,
        cfg.linear_only,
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
    let repack_after_varpro = include_readouts || ro_mask.iter().any(|&m| m);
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
    let tier_weights = dual_tier_weights(&state.dual_tiers);
    let prev_chunk_raws = if freeze_lower && stage_ti > 0 {
        let mut raws = Vec::with_capacity(active_chunks.len());
        for win in active_chunks {
            raws.push(eval_single_tier_raw_only(
                ctx,
                win,
                &stage_entry_model,
                stage_ti - 1,
            )?);
        }
        Some(raws)
    } else {
        None
    };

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
            if cfg.is_mono_tied {
                symmetrize_mono_top_and_single_tier(&mut work_model, stage_ti);
            }
            sync_single_tier_override_readouts_from_model(&mut work_model, stage_ti);
        } else {
            if cfg.is_mono_tied {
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
                use_joint_inner: cfg.use_joint && !freeze_lower,
                tier_weights,
                prev_chunk_raws: prev_chunk_raws.as_deref(),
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
        let lr =
            cosine_lr_with_warmup(state.global_step, cfg.total_steps, cfg.adamw_cfg) * local_warm;
        if freeze_lower {
            u_prev.copy_from_slice(&u);
            zero_lower_arena_grads(&layout.arena_of_param, stage_ti as u8, &mut gu);
        }
        adamw.step_u(&mut u, &mut gu, lr, cfg.adamw_cfg, Some(space.scales()));
        if freeze_lower {
            shield_lower_arena_steps(&layout.arena_of_param, stage_ti as u8, &u_prev, &mut u);
        }
        state.global_epochs += 1;
        state.global_step += 1;

        if (local_step + 1) % cfg.refresh_every == 0 || local_step + 1 == stage_steps {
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
                sync_single_tier_override_readouts_from_model(&mut work_model, stage_ti);
            } else {
                if cfg.is_mono_tied {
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
                    cfg.use_joint && !freeze_lower,
                )?;
                sync_top_level_from_tier_override(&mut work_model, stage_ti);
                if cfg.is_mono_tied {
                    if freeze_lower {
                        symmetrize_mono_top_and_single_tier(&mut work_model, stage_ti);
                    } else {
                        symmetrize_mono_model_in_pass2(&mut work_model);
                    }
                }
                adamw.reset_moments_mask(&ro_mask);
                if repack_after_varpro {
                    if freeze_lower {
                        u_prev.copy_from_slice(&u);
                    }
                    let (re_x, _) = layout.pack(&work_model);
                    space.encode(&re_x, &mut u);
                    if freeze_lower {
                        shield_lower_arena_steps(
                            &layout.arena_of_param,
                            stage_ti as u8,
                            &u_prev,
                            &mut u,
                        );
                    }
                }
            }
            let post_loss = eval_post_refresh_chunk_loss(
                ctx,
                active_chunks,
                &layout,
                &work_model,
                stage_ti,
                cfg.use_joint && !freeze_lower,
                tier_weights,
                prev_chunk_raws.as_deref(),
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
                    cfg.use_joint,
                    tier_weights,
                    stage_entry_m,
                    &mut best_full_stage,
                )?;
            }
        }

        let perm = ((state.global_step * 500) / cfg.total_steps.max(1)).clamp(50, 500) as u16;
        publish_progress(
            ctx.progress,
            perm,
            state.global_step,
            cfg.total_steps,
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
            cfg.use_joint,
            freeze_lower,
            cfg.is_mono_tied,
            tier_weights,
        )?;
    }
    let stage_end_m = eval_tier_prefix_metrics(
        ctx,
        &best_stage_model,
        stage_ti,
        cfg.use_joint,
        tier_weights,
    )?;
    let (stage_end_m, best_stage_model) = select_preferred_full_stage_model(
        stage_entry_m,
        stage_end_m,
        best_stage_model,
        best_full_stage,
        stage_ti,
        cfg.use_joint,
    );
    if should_accept_phase2b_stage(stage_entry_m, stage_end_m, cfg.use_joint) {
        *model = best_stage_model;
        state.last_accepted_stage = Some((stage_ti, model.clone()));
    } else {
        *model = stage_entry_model;
    }
    if stage_ti == 0
        && !cfg.linear_only
        && !ctx.fast_mode
        && cfg.use_joint
        && ctx.config.ssbroyden_block_iters >= 8
        && polish_stage0_lite_with_ssbroyden(ctx, model, &mut state.global_epochs, tier_weights)?
    {
        state.last_accepted_stage = Some((0, model.clone()));
    }
    if cfg.use_joint && stage_ti < ctx.max_tier {
        let (cand_m, stage_full_cand) =
            expand_with_guarded_varpro_full(ctx, model, stage_ti, cfg.use_joint, tier_weights)?;
        if is_pass2_metrics_acceptable(cfg.init_m, cand_m, cfg.use_joint, false)
            && state
                .best_acceptable_stage
                .as_ref()
                .is_none_or(|(prev_m, _)| cand_m.accept_obj < prev_m.accept_obj)
        {
            state.best_acceptable_stage = Some((cand_m, stage_full_cand));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::perceptual::loss::dual_weights::AdaptiveDualWeights;
    use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig, UattLossWeights};
    use crate::runner::TrainRunner;
    use crate::solver::model::{SonaModelF64, StereoTrainingPairs};
    use crate::solver::pass2_opt::Pass2OptConfig;
    use crate::solver::pass2_opt::eval::eval_model_pass2_audio_pred_only;
    use crate::solver::pass2_opt::hybrid::windows::{
        HybridCtx, build_representative_window, eval_full_capsule_metrics,
        refresh_active_tiers_varpro_per_tier, tier_for_index,
    };
    use crate::solver::pass2_opt::varpro_sync::{VarProSyncCtx, refresh_tier_readouts_varpro};

    use super::*;

    #[test]
    fn test_stage0_syncs_lite_override_and_reencodes_ro_mask_without_reinjecting_pre_conv() {
        let runner = TrainRunner::cpu();
        let n = 1_024_usize;
        let sr = 48_000.0_f64;
        let warmup = 64_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let s = (t as f64) / sr;
                0.55 * (TAU * 220.0 * s).sin() + 0.40 * (TAU * 1_100.0 * s).cos()
            })
            .collect();
        let in_r = in_l.clone();
        let mut tgt_model = SonaModelF64::new(sr);
        tgt_model.active_fir_taps = 32;
        tgt_model.pre_conv_u_gain = [0.0, 0.0];
        tgt_model.core_quads[0].adaa_drive = [3.5; 4];
        tgt_model.core_quads[0].tone_dir = [1.0, 0.0, 0.0, 0.0];
        tgt_model.w_ro[0][0] = 0.8;
        tgt_model.w_ro[0][1] = 0.8;
        for tap in 0..16_usize {
            let h = 0.35 * (-(tap as f64) * 0.25).exp();
            tgt_model.fir_l[tap] = h;
            tgt_model.fir_r[tap] = h;
        }
        let (tgt_l, tgt_r) =
            eval_model_pass2_audio_pred_only(&runner, &tgt_model, &in_l, &in_r, 4).unwrap();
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
            sample_rate_hz: sr,
            warmup_frames: warmup,
            active_quads: 10,
            use_progressive_matryoshka: true,
            adamw_steps: 4,
            varpro_refresh_interval: 1,
            max_epochs: 2,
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
            full_loss: &full_loss,
            config: cfg,
            warmup,
            max_tau: 256.0,
            kautz_r_max: 0.999,
            max_tier: 3,
            fast_mode: true,
            progress: None,
        };
        let active_mask = full_loss.active_domain_mask();
        let dual_tiers = [
            AdaptiveDualWeights::new(tier_for_index(0), active_mask),
            AdaptiveDualWeights::new(tier_for_index(1), active_mask),
            AdaptiveDualWeights::new(tier_for_index(2), active_mask),
            AdaptiveDualWeights::new(tier_for_index(3), active_mask),
        ];
        let w = dual_tier_weights(&dual_tiers);

        // Bug B: tier_overrides[0] holds Lite readouts while top-level holds divergent Ultra readouts.
        let mut model = tgt_model.clone();
        model.pre_conv_u_gain = [1.0, 1.0];
        model.w_ro = [[0.0; 12]; 40];
        model.fir_l = [0.0; 128];
        model.fir_r = [0.0; 128];
        model.fir_l[0] = 0.4;
        model.fir_r[0] = 0.4;
        let vp_ctx = VarProSyncCtx {
            runner: &runner,
            pairs,
            loss_eval: &full_loss,
            weights: UattLossWeights::homotopy_at(1.0),
            warmup,
        };
        let _ = refresh_tier_readouts_varpro(&vp_ctx, &mut model, 0, false).expect("lite vp");
        let _ = refresh_active_tiers_varpro_per_tier(&ctx, None, w, &mut model, 3, true);
        let lite_fir0 = model.tier_overrides[0].as_ref().expect("ovr0").fir_l[0];
        model.fir_l[0] = -7.5;
        model.fir_r[0] = -7.5;
        model.direct_s2_u_gain = [-4.0, -4.0];
        // Bug D: pre_conv_u_gain starts at 1.0 with keep_clean_quad0 = false (include_readouts = false,
        // ro_mask active on PreConvUGain); bilinear_preconv drains it and re-encode must update u.
        model.pre_conv_u_gain = [1.0, 1.0];
        model.tier_overrides[0]
            .as_mut()
            .expect("ovr0")
            .pre_conv_u_gain = [1.0, 1.0];
        let init_m = eval_full_capsule_metrics(&ctx, &model, true, w).expect("init_m");
        let adamw_cfg = AdamWConfig {
            lr_max: 1.0e-3,
            lr_min: 1.0e-4,
            warmup_steps: 1,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1.0e-8,
            weight_decay: 0.0,
            grad_clip_norm: 10.0,
        };
        let stage_cfg = Phase2bStageConfig {
            ctx: &ctx,
            adamw_cfg: &adamw_cfg,
            total_steps: 4,
            refresh_every: 1,
            use_joint: true,
            linear_only: false,
            keep_clean_quad0: false,
            is_mono_tied: true,
            init_m,
        };
        let mut loop_state = Phase2bStageLoopState {
            global_step: 0,
            global_epochs: 0,
            prev_stage: None,
            dual_tiers,
            best_acceptable_stage: None,
            last_accepted_stage: None,
        };
        let win = build_representative_window(&ctx, n).expect("win");
        run_phase2b_stage(&stage_cfg, &mut model, &mut loop_state, &[win], 0, 2).expect("stage0");

        let ovr0_after = model.tier_overrides[0].as_ref().expect("ovr0 after");
        assert!(
            (ovr0_after.fir_l[0] - (-7.5)).abs() > 1.0
                && ovr0_after.fir_l[0].signum() == lite_fir0.signum(),
            "Stage 0 must sync top-level from tier_overrides[0] instead of clobbering with -7.5"
        );
        assert!(
            ovr0_after.pre_conv_u_gain[0].abs() < 0.25 && model.pre_conv_u_gain[0].abs() < 0.25,
            "Stage 0 must re-encode ro_mask params after VarPro drains pre_conv_u_gain, got {:?}",
            ovr0_after.pre_conv_u_gain
        );
    }
}
