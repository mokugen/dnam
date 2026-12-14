//! Progressive upper-tier Matryoshka solver (`t = 1` `Full` `+Strip 1` -> `t = 2` `Pro`
//! `+Strips 2..3` -> `t = 3` `Ultra` `+Strips 4..7`) over cached lower-tier trajectories
//! `(y_strips_<t, s_core_<t)` and row-partitioned `ControlBusV5Wire` unlocking (`ADR-0030`,
//! `REQ-5.4`, `REQ-5.5`, `REQ-5.6`, `ref[train.pipeline.isomorphism-parity]`,
//! `ref[train.pipeline.nested-varpro-schur]`, `ref[train.pipeline.control-projection-fit]`).

use dnam_vm::Tier;
use dnam_vm::bin::ControlBusV5Wire;

use crate::control::gra_bibo::GraBiboProjectionReport;
use crate::error::TrainError;
use crate::perceptual::loss::build_dry_guide_signal;
use crate::perceptual::uatt::{UattEvaluator, UattTierSummary, is_uatt_pair_monotone};
use crate::runner::parallel::deterministic_map_ordered;
use crate::solver::booster::seeding::{eval_master4x_aligned_uatt, seed_strip_at_erb_peak};
use crate::solver::booster::tier_stage::{TierCandidateCtx, run_incremental_tier_stage};
use crate::solver::booster::{
    enforce_lower_tier_lock, find_top_erb_residual_peaks, prepare_unfrozen_additive_t_reflections,
    snap_tier_to_exact_wire, tier_new_strip_range, zero_init_additive_tier,
};
use crate::solver::eval::{CORE_PDC_LIVE_2X, SonaV5EvalConfig, eval_v5_model_forward_cached};
use crate::solver::gra::{
    GraControlStem, GraParamsF64, LowerTierTrajectoryCache,
    build_stationary_lower_tier_strip_cache, eval_gra_static_forward_f64,
    seed_strip_ctrl_modulation_basis,
};
use crate::solver::model::{SonaV5ModelF64, SparseErTapF64};
use crate::solver::varpro::{VarProConfig, tier_basis_dim};

use super::MatryoshkaSolverConfig;
use super::multiscale::PreparedMultiScaleStem;
use super::tier_joint_step::{
    DualHorizonStemCache, TierBilevelOptInput, TierJointCodec, run_tier_multiscale_bilevel_adamw,
};

/// Input state for one incremental tier `t in {Full, Pro, Ultra}`.
pub(super) struct UpperTierStageInput<'a> {
    pub(super) prev_tier: Tier,
    pub(super) tier: Tier,
    pub(super) locked_prev_model: &'a SonaV5ModelF64,
    pub(super) frozen_prev_gra: &'a GraParamsF64,
    pub(super) frozen_prev_wire: ControlBusV5Wire,
    pub(super) prev_star_summary: &'a UattTierSummary,
    pub(super) prev_star_master_summary: Option<&'a UattTierSummary>,
    pub(super) er_pool: &'a [SparseErTapF64],
    pub(super) pass1_modal_valid: bool,
    pub(super) has_active_op_t: bool,
    pub(super) stems: &'a [GraControlStem<'a>],
    pub(super) prepared: &'a [PreparedMultiScaleStem],
    pub(super) star_idx: usize,
    pub(super) cfg: &'a MatryoshkaSolverConfig,
}

/// Output of one locked incremental tier `t in {Full, Pro, Ultra}`.
pub(super) struct UpperTierStageOutput {
    pub(super) model: SonaV5ModelF64,
    pub(super) gra: GraParamsF64,
    pub(super) control_bus_wire: ControlBusV5Wire,
    pub(super) bibo_report: Option<GraBiboProjectionReport>,
    pub(super) star_summary: UattTierSummary,
    pub(super) star_master_summary: Option<UattTierSummary>,
}

fn build_dual_horizon_caches_for_tier(
    locked_base: &SonaV5ModelF64,
    frozen_gra: &GraParamsF64,
    stems: &[GraControlStem<'_>],
    prepared: &[PreparedMultiScaleStem],
    eval_cfg: &SonaV5EvalConfig,
    cfg: &MatryoshkaSolverConfig,
) -> Result<Vec<DualHorizonStemCache>, TrainError> {
    deterministic_map_ordered(prepared.len(), cfg.parallel, |k| {
        let p = &prepared[k];
        let s = &stems[p.stem_idx];
        let m_rng = p.macro_range.clone();
        let t_rng = p.transient_range.clone();
        if p.is_sweep {
            let macro_traj = if let Some(ticks) = p.sweep_ticks_for(true) {
                LowerTierTrajectoryCache::build(
                    locked_base,
                    frozen_gra,
                    ticks,
                    &s.dry_l[m_rng.clone()],
                    &s.dry_r[m_rng],
                    eval_cfg,
                    true,
                )?
            } else {
                None
            };
            let transient_traj = if let Some(ticks) = p.sweep_ticks_for(false) {
                LowerTierTrajectoryCache::build(
                    locked_base,
                    frozen_gra,
                    ticks,
                    &s.dry_l[t_rng.clone()],
                    &s.dry_r[t_rng.clone()],
                    eval_cfg,
                    t_rng.start == 0,
                )?
            } else {
                None
            };
            Ok(DualHorizonStemCache {
                macro_stat: None,
                transient_stat: None,
                macro_traj,
                transient_traj,
            })
        } else {
            let macro_stat = build_stationary_lower_tier_strip_cache(
                locked_base,
                frozen_gra,
                &p.xi,
                &s.dry_l[m_rng.clone()],
                &s.dry_r[m_rng],
                eval_cfg,
            )?;
            let transient_stat = if t_rng == p.macro_range {
                macro_stat.clone()
            } else {
                build_stationary_lower_tier_strip_cache(
                    locked_base,
                    frozen_gra,
                    &p.xi,
                    &s.dry_l[t_rng.clone()],
                    &s.dry_r[t_rng],
                    eval_cfg,
                )?
            };
            Ok(DualHorizonStemCache {
                macro_stat,
                transient_stat,
                macro_traj: None,
                transient_traj: None,
            })
        }
    })
}

/// Seeds `tier_new_strip_range(tier)` from the largest off-center residual when `StarCenter` itself
/// already has near-zero residual (`W_ro = 0` preserved so `StarCenter` stays `0-ULP` exact while
/// `s_core_<t -> Strip t` highway coupling + `W_ro_head` refine off-center stems).
fn seed_off_center_highway_strips_if_dormant(
    model: &mut SonaV5ModelF64,
    inp: &UpperTierStageInput<'_>,
    stem_caches: &[DualHorizonStemCache],
    eval_tier_cfg: &SonaV5EvalConfig,
) -> Result<(), TrainError> {
    let new_strips = tier_new_strip_range(inp.tier);
    let any_active_w_in = new_strips.clone().any(|s| {
        model.strips[s]
            .stages_s
            .iter()
            .any(|st| st.lin_mix.iter().any(|&lm| lm < 0.99))
            || model.strips[s]
                .w_ro_lr
                .iter()
                .flatten()
                .any(|&w| w.abs() > 1.0e-8)
    });
    if any_active_w_in {
        for s in new_strips {
            if model.strips[s].w_hwy_mid.iter().all(|&v| v.abs() < 1.0e-6) {
                model.strips[s].w_hwy_mid = [0.25, -0.20, 0.20, -0.15];
            }
        }
        return Ok(());
    }

    // Find the off-center stationary stem with largest residual energy at `tier` step-0.
    let mut best_peaks = [240.0_f64, 780.0, 2_200.0, 5_600.0];
    let mut best_res_e = 0.0_f64;
    for (k, p) in inp.prepared.iter().enumerate() {
        if p.is_star_center || p.is_sweep {
            continue;
        }
        let s = &inp.stems[p.stem_idx];
        let rng = p.transient_range.clone();
        let dl = &s.dry_l[rng.clone()];
        let dr = &s.dry_r[rng.clone()];
        let tl = &s.target_l[rng.clone()];
        let tr = &s.target_r[rng];
        let out_l = {
            let (_, gra_81) = eval_gra_static_forward_f64(inp.frozen_prev_gra, &p.xi);
            let mut eff_m = model.clone();
            let mut eff_c = *eval_tier_cfg;
            crate::solver::gra::apply_gra_81_ctrl_latch_into(
                model,
                eval_tier_cfg,
                &gra_81,
                &mut eff_m,
                &mut eff_c,
            );
            eval_v5_model_forward_cached(&eff_m, dl, dr, &eff_c, stem_caches[k].stat_for(false))?
        };
        let res_l: Vec<f64> = (0..tl.len()).map(|i| tl[i] - out_l.out_l[i]).collect();
        let res_r: Vec<f64> = (0..tr.len()).map(|i| tr[i] - out_l.out_r[i]).collect();
        let res_e: f64 = res_l.iter().zip(&res_r).map(|(&a, &b)| a * a + b * b).sum();
        if res_e > best_res_e {
            best_res_e = res_e;
            best_peaks = find_top_erb_residual_peaks(
                &res_l,
                &res_r,
                inp.cfg.sample_rate_hz,
                inp.cfg.warmup_frames.min(dl.len() / 4),
            );
        }
    }

    for (local_i, s) in new_strips.enumerate() {
        let fc = best_peaks[local_i % best_peaks.len()];
        seed_strip_at_erb_peak(
            &mut model.strips[s],
            fc,
            local_i + 1,
            inp.cfg.sample_rate_hz,
            true,
        );
        // Enable causal serial Strip-Highway depth composition `s_core_<t -> Strip s` while
        // keeping base `w_ro_lr == 0` (`0-ULP` StarCenter parity at step 0!).
        model.strips[s].w_hwy_mid = [0.35, -0.25, 0.25, -0.20];
        if inp.cfg.is_stereo {
            model.strips[s].w_hwy_side = [0.15, -0.10, 0.10, -0.08];
        } else {
            model.strips[s].w_in_side = [0.0; 4];
            model.strips[s].w_hwy_side = [0.0; 4];
            model.strips[s].w_vt_side = [0.0; 4];
        }
        model.strips[s].w_ro_lr = [[0.0; dnam_kernels::SONA_V5_FEATURES_PER_STRIP]; 2];
    }
    let _ = eval_gra_static_forward_f64;
    Ok(())
}

/// Runs one progressive upper tier `t in {Full, Pro, Ultra}` over frozen cached lower-tier
/// trajectories `(y_strips_<t, s_core_<t)` and row-partitioned `ControlBusV5Wire` unlocking.
pub(super) fn run_progressive_upper_tier_stage(
    inp: &UpperTierStageInput<'_>,
) -> Result<UpperTierStageOutput, TrainError> {
    let tier = inp.tier;
    let prev_tier = inp.prev_tier;
    let star = &inp.stems[inp.star_idx];
    let star_prep_pos = inp
        .prepared
        .iter()
        .position(|p| p.stem_idx == inp.star_idx)
        .unwrap_or(0);
    let macro_rng = inp.prepared[star_prep_pos].macro_range.clone();
    let dl = &star.dry_l[macro_rng.clone()];
    let dr = &star.dry_r[macro_rng.clone()];
    let tl = &star.target_l[macro_rng.clone()];
    let tr = &star.target_r[macro_rng];
    let n = dl.len();

    let single_input = dl == dr;
    let dry_guide = build_dry_guide_signal(dl, dr, single_input);
    let uatt_eval = UattEvaluator::new(
        &dry_guide,
        tl,
        tr,
        inp.cfg.sample_rate_hz,
        0.0,
        inp.cfg.is_stereo,
    )?;
    let pdc_live = CORE_PDC_LIVE_2X;
    let pdc_master = dnam_kernels::SONA_V5_MASTER_4X_PDC;
    let uatt_master = if inp.cfg.oversample_factor >= 2
        && inp.cfg.sample_rate_hz <= 100_000.0
        && n > pdc_master + 256
    {
        let n_m4 = n - pdc_master;
        Some(UattEvaluator::new(
            &dry_guide[..n_m4],
            &tl[pdc_live..pdc_live + n_m4],
            &tr[pdc_live..pdc_live + n_m4],
            inp.cfg.sample_rate_hz,
            0.0,
            inp.cfg.is_stereo,
        )?)
    } else {
        None
    };

    let eval_tier_cfg = SonaV5EvalConfig {
        tier,
        sample_rate_hz: inp.cfg.sample_rate_hz,
        oversample_factor: inp.cfg.oversample_factor,
        allow_mono_4lane: !inp.cfg.is_stereo,
        ..SonaV5EvalConfig::default()
    };

    // 1. Precompute frozen lower-tier (`< t`) trajectory caches across ALL stems (`macro` + `transient`).
    let stem_caches = build_dual_horizon_caches_for_tier(
        inp.locked_prev_model,
        inp.frozen_prev_gra,
        inp.stems,
        inp.prepared,
        &eval_tier_cfg,
        inp.cfg,
    )?;
    let star_lower_cache = stem_caches[star_prep_pos].stat_for(true);

    // 2. Step-0 exact `W_ro,t^(0) = 0` additive zero-init baseline (`0-ULP` parity with `prev_tier`).
    let mut step0_zero = inp.locked_prev_model.clone();
    zero_init_additive_tier(&mut step0_zero, tier);
    snap_tier_to_exact_wire(&mut step0_zero, tier)?;
    *step0_zero.control_bus = inp.frozen_prev_wire;

    let fwd_step0_star =
        eval_v5_model_forward_cached(&step0_zero, dl, dr, &eval_tier_cfg, star_lower_cache)?;
    let res_star_l: Vec<f64> = (0..n).map(|i| tl[i] - fwd_step0_star.out_l[i]).collect();
    let res_star_r: Vec<f64> = (0..n).map(|i| tr[i] - fwd_step0_star.out_r[i]).collect();

    // 3. Cached StarCenter residual strip candidate warm-start on a bounded `<= 16,384`-frame
    //    prefix (`LowerTierStripCache::is_compatible` supports `ws_n <= cache.num_frames` at
    //    `0-ULP`!), before full `32,768+`-frame multi-scale bi-level optimization.
    let opt_acoustic = inp.cfg.run_erb_vector_fit
        && inp.pass1_modal_valid
        && !inp.has_active_op_t
        && !inp.er_pool.is_empty();
    let mut model = if inp.cfg.tier_lbfgs_steps > 0 {
        let ws_n = n.min(16_384);
        let (ws_uatt, ws_prev_sum) = if ws_n == n {
            (uatt_eval.clone(), inp.prev_star_summary.clone())
        } else {
            let wu = UattEvaluator::new(
                &dry_guide[..ws_n],
                &tl[..ws_n],
                &tr[..ws_n],
                inp.cfg.sample_rate_hz,
                0.0,
                inp.cfg.is_stereo,
            )?;
            let ps = wu.evaluate(
                prev_tier,
                &fwd_step0_star.out_l[..ws_n],
                &fwd_step0_star.out_r[..ws_n],
                false,
            )?;
            (wu, ps)
        };
        let tier_ctx = TierCandidateCtx {
            locked_base: inp.locked_prev_model,
            lower_cache: star_lower_cache,
            dry_guide: &dry_guide[..ws_n],
            dry_l: &dl[..ws_n],
            dry_r: &dr[..ws_n],
            target_l: &tl[..ws_n],
            target_r: &tr[..ws_n],
            eval_cfg: eval_tier_cfg,
            uatt_master: (ws_n == n).then_some(uatt_master.as_ref()).flatten(),
            er_pool: inp.er_pool,
            warmup: inp.cfg.warmup_frames.min(ws_n / 4),
            is_stereo: inp.cfg.is_stereo,
            opt_acoustic,
            lbfgs_steps: inp.cfg.tier_lbfgs_steps,
            ste_polish_steps: (inp.cfg.ste_polish_steps / 2).max(1),
            ridge_rel: inp.cfg.ridge_rel,
            mean_gamma_phase_sq: inp.cfg.mean_gamma_phase_sq,
        };
        let (warm_m, _) = run_incremental_tier_stage(
            &ws_prev_sum,
            (ws_n == n)
                .then_some(inp.prev_star_master_summary)
                .flatten(),
            &res_star_l[..ws_n],
            &res_star_r[..ws_n],
            &tier_ctx,
            &ws_uatt,
            inp.cfg.candidates_per_tier,
            inp.cfg.parallel,
        )?;
        warm_m
    } else {
        let mut m = step0_zero.clone();
        if opt_acoustic {
            prepare_unfrozen_additive_t_reflections(&mut m, tier, inp.er_pool);
        }
        m
    };
    *model.control_bus = inp.frozen_prev_wire;

    // 4. Wake serial `s_core_<t -> Strip t` highway coupling & local `ControlBus` modulation bases
    //    on `tier_new_strip_range(tier)`, then fit tier-exclusive `g_strip` + `op_t_q[4t..4t+4]`
    //    and tier-`t` strip parameters jointly across multi-scale minibatches (`0-ULP` `< t` lock).
    seed_off_center_highway_strips_if_dormant(&mut model, inp, &stem_caches, &eval_tier_cfg)?;
    for s in tier_new_strip_range(tier) {
        seed_strip_ctrl_modulation_basis(&mut model.strips[s]);
        if !inp.cfg.is_stereo {
            for k in 0..dnam_vm::control::gra::GRA_Z_HEAD_DIM {
                let sym = model.strips[s].w_ro_head[k][0];
                model.strips[s].w_ro_head[k][1] = sym;
            }
        }
    }
    enforce_lower_tier_lock(&mut model, inp.locked_prev_model, tier);

    let unlock_col = tier_basis_dim(prev_tier);
    let vp_cfg = VarProConfig {
        warmup_frames: inp.cfg.warmup_frames.min(n / 4),
        ridge_rel: inp.cfg.ridge_rel.max(1.0e-6),
        mean_gamma_phase_sq: inp.cfg.mean_gamma_phase_sq,
        alternating_rounds: 1,
        gauss_seidel_polish: true,
        unlock_from_col: unlock_col,
    };
    let codec = TierJointCodec::for_tier(&model, tier, inp.cfg.is_stereo, opt_acoustic, n);

    let joint_out = run_tier_multiscale_bilevel_adamw(
        model,
        inp.frozen_prev_gra.clone(),
        &TierBilevelOptInput {
            codec,
            locked_base: inp.locked_prev_model,
            frozen_base_gra: inp.frozen_prev_gra,
            frozen_wire_opt: Some(inp.frozen_prev_wire),
            stems: inp.stems,
            prepared: inp.prepared,
            stem_caches: &stem_caches,
            eval_cfg: eval_tier_cfg,
            win_cfg: inp.cfg.multiscale,
            vp_cfg,
            steps: inp.cfg.upper_tier_adamw_steps,
            ste_polish_steps: inp.cfg.ste_polish_steps,
            varpro_refresh_interval: inp.cfg.varpro_refresh_interval,
            lr: inp.cfg.upper_tier_lr,
            weight_decay: inp.cfg.weight_decay,
            star_center_weight: inp.cfg.star_center_weight,
            parallel: inp.cfg.parallel,
        },
    )?;

    // 5. JND-guarded StarCenter & Master 4x monotonicity check (`0-ULP` step-0 fallback if violated).
    let mut cand_model = joint_out.model;
    enforce_lower_tier_lock(&mut cand_model, inp.locked_prev_model, tier);
    *cand_model.control_bus = joint_out.control_bus_wire;

    let fwd_cand =
        eval_v5_model_forward_cached(&cand_model, dl, dr, &eval_tier_cfg, star_lower_cache)?;
    let sum_cand = uatt_eval.evaluate(tier, &fwd_cand.out_l, &fwd_cand.out_r, false)?;
    let m4_cand = eval_master4x_aligned_uatt(
        &cand_model,
        tier,
        dl,
        dr,
        inp.cfg.sample_rate_hz,
        inp.cfg.oversample_factor,
        uatt_master.as_ref(),
    );

    let star_monotone = is_uatt_pair_monotone(inp.prev_star_summary, &sum_cand);
    let m4_monotone = match (inp.prev_star_master_summary, m4_cand.as_ref()) {
        (Some(pm), Some(cm)) => is_uatt_pair_monotone(pm, cm),
        _ => true,
    };

    if star_monotone
        && m4_monotone
        && joint_out.final_macro_loss <= joint_out.initial_macro_loss + 1.0e-9
    {
        Ok(UpperTierStageOutput {
            model: cand_model,
            gra: joint_out.gra,
            control_bus_wire: joint_out.control_bus_wire,
            bibo_report: Some(joint_out.bibo_report),
            star_summary: sum_cand,
            star_master_summary: m4_cand,
        })
    } else {
        let sum_zero =
            uatt_eval.evaluate(tier, &fwd_step0_star.out_l, &fwd_step0_star.out_r, false)?;
        let m4_zero = eval_master4x_aligned_uatt(
            &step0_zero,
            tier,
            dl,
            dr,
            inp.cfg.sample_rate_hz,
            inp.cfg.oversample_factor,
            uatt_master.as_ref(),
        );
        Ok(UpperTierStageOutput {
            model: step0_zero,
            gra: inp.frozen_prev_gra.clone(),
            control_bus_wire: inp.frozen_prev_wire,
            bibo_report: None,
            star_summary: sum_zero,
            star_master_summary: m4_zero,
        })
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::bin::ControlClampDescriptorWire;
    use dnam_vm::control::descriptor::compute_scale_offset_norm;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::F32;

    use crate::runner::parallel::ParallelRunnerConfig;
    use crate::solver::matryoshka::{MatryoshkaSolverConfig, run_matryoshka_strip_highway_solver};

    use super::*;

    fn make_range_desc(min: f32, max: f32, def: f32) -> ControlClampDescriptorWire {
        let (scale, offset) = compute_scale_offset_norm(min, max);
        let mut w = ControlClampDescriptorWire::new_zeroed();
        w.ctrl_kind = 0;
        w.lobatto_degree = 3;
        w.default_val = F32::new(def);
        w.safe_min_base = F32::new(min);
        w.safe_max_base = F32::new(max);
        w.scale_norm = F32::new(scale);
        w.offset_norm = F32::new(offset);
        w.anchor_nodes_norm = [F32::new(0.0), F32::new(-1.0), F32::new(1.0)];
        w
    }

    #[test]
    fn test_progressive_serial_highway_and_quad0_echo_refinement_and_p0_lbfgs_dispatch() {
        let sr = 48_000.0;
        let n = 1_024_usize;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.45 * (TAU * 220.0 * t).sin() + 0.30 * (TAU * 810.0 * t).cos()
            })
            .collect();

        // 1. P == 0 single-snapshot target dispatches cleanly to full-window L-BFGS + VarPro.
        let tgt_p0: Vec<f64> = dry.iter().map(|&x| (2.3 * x).tanh() * 0.72).collect();
        let stems_p0 = [GraControlStem {
            stem_id: "p0_star",
            is_star_center: true,
            is_sweep: false,
            dry_l: &dry,
            dry_r: &dry,
            target_l: &tgt_p0,
            target_r: &tgt_p0,
            phys_controls: &[],
            sweep_phys_ticks: None,
            stem_weight: 1.0,
        }];
        let cfg_p0 = MatryoshkaSolverConfig {
            sample_rate_hz: sr,
            oversample_factor: 1,
            warmup_frames: 64,
            is_stereo: false,
            run_erb_vector_fit: false,
            candidates_per_tier: 2,
            lite_lbfgs_steps: 3,
            tier_lbfgs_steps: 2,
            ste_polish_steps: 1,
            ..MatryoshkaSolverConfig::default()
        };
        let res_p0 = run_matryoshka_strip_highway_solver(&stems_p0, &cfg_p0, None).unwrap();
        assert!(!res_p0.used_bilevel_multistem_adamw);
        assert!(res_p0.adjacent_monotone_ok);

        // 2. Two-stage cascaded distortion followed by post-strip Quad 0 slapback echo (`P = 1`):
        //    progressive upper tiers receive `s_core_<t` (`w_hwy_mid != 0`) and feed cumulative
        //    `y_strips_<=t` into post-strip Quad 0 echo repeats (`1`-thread == `2`-thread `0-ULP`).
        let mut seed_m = SonaV5ModelF64::new(sr);
        seed_m.transport_quads[0].delay_samples = [48.0, 72.0, 96.0, 120.0];
        seed_m.transport_quads[0].input_gains = [0.35, 0.20, 0.10, 0.05];
        seed_m.transport_quads[0].wet_tap_l = [0.35, 0.20, 0.10, 0.05];
        seed_m.transport_quads[0].wet_tap_r = [0.35, 0.20, 0.10, 0.05];
        seed_m.transport_quads[0].g_loop = 0.25;

        let synth_cascade_echo = |drv: f64| -> Vec<f64> {
            let mut out = vec![0.0_f64; n];
            let mut qbuf = vec![0.0_f64; n];
            for i in 3..n {
                let s1 = ((1.2 + 2.0 * drv) * dry[i - 3]).tanh();
                let s2 = ((1.0 + 1.8 * drv) * (s1 + 0.25 * s1 * s1)).tanh() * 0.70;
                let fb = if i >= 48 { 0.25 * qbuf[i - 48] } else { 0.0 };
                qbuf[i] = s2 + fb;
                let echo = if i >= 48 { 0.35 * qbuf[i - 48] } else { 0.0 };
                out[i] = s2 + echo;
            }
            out
        };
        let y_mid = synth_cascade_echo(0.5);
        let y_hi = synth_cascade_echo(1.0);
        let u_mid = [0.5];
        let u_hi = [1.0];
        let stems_p1 = [
            GraControlStem {
                stem_id: "star",
                is_star_center: true,
                is_sweep: false,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_mid,
                target_r: &y_mid,
                phys_controls: &u_mid,
                sweep_phys_ticks: None,
                stem_weight: 1.0,
            },
            GraControlStem {
                stem_id: "hi",
                is_star_center: false,
                is_sweep: false,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_hi,
                target_r: &y_hi,
                phys_controls: &u_hi,
                sweep_phys_ticks: None,
                stem_weight: 1.0,
            },
        ];
        let cfg_1t = MatryoshkaSolverConfig {
            sample_rate_hz: sr,
            oversample_factor: 1,
            warmup_frames: 64,
            is_stereo: false,
            run_erb_vector_fit: false,
            candidates_per_tier: 2,
            lite_lbfgs_steps: 3,
            tier_lbfgs_steps: 2,
            ste_polish_steps: 1,
            arena0_adamw_steps: 5,
            upper_tier_adamw_steps: 4,
            controls: vec![make_range_desc(0.0, 1.0, 0.5)],
            initial_physics_seed: Some(Box::new(seed_m)),
            parallel: ParallelRunnerConfig::with_threads(1),
            ..MatryoshkaSolverConfig::default()
        };
        let cfg_2t = MatryoshkaSolverConfig {
            parallel: ParallelRunnerConfig::with_threads(2),
            ..cfg_1t.clone()
        };
        let r1 = run_matryoshka_strip_highway_solver(&stems_p1, &cfg_1t, None).unwrap();
        let r2 = run_matryoshka_strip_highway_solver(&stems_p1, &cfg_2t, None).unwrap();
        assert_eq!(
            r1.dnam_bin, r2.dnam_bin,
            "0-ULP 1-thread == 2-thread parity"
        );
        assert!(r1.adjacent_monotone_ok);
    }
}
