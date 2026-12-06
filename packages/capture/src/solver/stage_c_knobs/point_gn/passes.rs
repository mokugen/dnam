#![forbid(unsafe_code)]
//! Pass 0 parsimony, Pass 1 full/screened adjoint optimization, and Pass 2 recovery for Stage C
//! point-wise stage-target fitting (`solver::stage_c_knobs::point_gn::passes`).

use dnam_engine::schema::DnamError;
use dnam_train::SsBroydenConfig;
use dnam_train::control::{
    StageTargetSolveConfig, StageTargetSolveInput,
    solve_point_stage_targets_adjoint_with_repeatability, solve_two_pass_four_band_wiener,
};
use dnam_train::perceptual::loss::dual_weights::{N_DUAL_DOMAINS, uatt_score_db};
use dnam_vm::control::STAGE_TARGET_SLOTS;
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

use super::super::map_stage_err;
use super::scoring::{
    WindowScoreCtx, eval_vm_window_uatt, mid_signal, render_vm_with_stage_targets,
    screen_sensitive_slots_and_warm_seed, stage_c_loss_weights,
};
use super::{AdjWindowSlices, AdjointStageState, PointSolveInputs, PointSolveVms};

const BROADBAND_GAIN_DRIVE_SLOTS: [usize; 2] = [22, 30];
const PASS0_PARSIMONY_PHASE_LOCK_DB: f64 = -26.0;
const PASS0_PARSIMONY_LTAS_DB: f64 = 0.35;
const PASS0_PARSIMONY_DYN_DB: f64 = 0.25;
const PASS1_PARSIMONY_REL_IMPROVE: f64 = 0.70;

const _: () = assert!(
    BROADBAND_GAIN_DRIVE_SLOTS[0] == 22
        && BROADBAND_GAIN_DRIVE_SLOTS[1] == 30
        && PASS0_PARSIMONY_PHASE_LOCK_DB < 0.0
        && PASS0_PARSIMONY_LTAS_DB > 0.0
        && PASS0_PARSIMONY_DYN_DB > 0.0
        && PASS1_PARSIMONY_REL_IMPROVE > 0.0
        && PASS1_PARSIMONY_REL_IMPROVE < 1.0
);

fn pass0_uatt_parsimonious(
    cur: &AdjointStageState,
    max_tier: Tier,
    active_mask: [bool; N_DUAL_DOMAINS],
    phase_coherent: bool,
) -> bool {
    let phase_thresh_lin = 10.0_f64.powf(PASS0_PARSIMONY_PHASE_LOCK_DB / 10.0);
    cur.raw.as_ref().is_some_and(|raw| {
        let phase_ok = !phase_coherent || !active_mask[0] || raw.phase_lock <= phase_thresh_lin;
        phase_ok
            && raw.ltas_erb.max(0.0).sqrt() <= PASS0_PARSIMONY_LTAS_DB
            && raw.dyn_env.max(0.0).sqrt() <= PASS0_PARSIMONY_DYN_DB
            && uatt_score_db(max_tier, raw, active_mask) <= 0.0
    })
}

pub(super) fn run_pass0_broadband_scale(
    inp: &PointSolveInputs<'_>,
    vm_ultra: &mut SonaVm<'_, DefaultMathBackend>,
    score_ctx: &WindowScoreCtx,
    adj: &AdjWindowSlices<'_>,
    z_stage: &[f64; 8],
    zero_state: AdjointStageState,
) -> Result<AdjointStageState, DnamError> {
    let pass0_cfg = StageTargetSolveConfig {
        active_slots: BROADBAND_GAIN_DRIVE_SLOTS.to_vec(),
        tier: inp.max_tier,
        warmup_frames: adj.warmup_adj,
        loss_weights: stage_c_loss_weights(inp),
        is_stereo: !inp.mono_out,
        single_input: !inp.dual_in,
        barrier_weight: 0.0,
        l2_reg: 1.0e-7,
        opt: SsBroydenConfig {
            max_iters: if inp.fast_mode { 4 } else { 8 },
            max_line_search: if inp.fast_mode { 3 } else { 4 },
            rel_tol: 1.0e-6,
            patience: if inp.fast_mode { 1 } else { 2 },
            ..SsBroydenConfig::default()
        },
        vm_micro_polish_iters: 0,
        ..StageTargetSolveConfig::default()
    };
    let Ok(rep0) = solve_point_stage_targets_adjoint_with_repeatability(
        &StageTargetSolveInput {
            runner: inp.runner,
            base: inp.base_ultra,
            in_l: adj.in_l,
            in_r: adj.in_r,
            target_l: adj.tgt_l,
            target_r: adj.tgt_r,
            init_targets: &zero_state.st,
            z_stage,
            bounds: inp.bounds,
        },
        &pass0_cfg,
        inp.repeatability,
        None,
    ) else {
        return Ok(zero_state);
    };
    let mut st0 = rep0.stage_targets;
    st0[STAGE_TARGET_SLOTS - 1] = 0.0;
    let (l0, r0) = render_vm_with_stage_targets(vm_ultra, adj.in_l32, adj.in_r32, &st0)?;
    let (score0, raw0) = eval_vm_window_uatt(score_ctx, &l0, &r0);
    if score0 < zero_state.score {
        Ok(AdjointStageState {
            st: st0,
            l: l0,
            r: r0,
            score: score0,
            raw: raw0,
        })
    } else {
        Ok(zero_state)
    }
}

pub(super) fn refine_full_slots_pass1_and_pass2(
    inp: &PointSolveInputs<'_>,
    vms: &mut PointSolveVms<'_, '_>,
    score_ctx: &WindowScoreCtx,
    adj: &AdjWindowSlices<'_>,
    z_stage: &[f64; 8],
    mut cur: AdjointStageState,
) -> Result<([f64; STAGE_TARGET_SLOTS], Option<[f64; STAGE_TARGET_SLOTS]>), DnamError> {
    let pass0_already_good = pass0_uatt_parsimonious(
        &cur,
        inp.max_tier,
        score_ctx.active_mask,
        inp.phase_coherent,
    );
    let clean_zero_seed = inp.dispatch_base16_only || (adj.broadband_adj && !pass0_already_good);
    let p1_weights = stage_c_loss_weights(inp);
    let p1_reg = if adj.broadband_adj { 1.0e-6 } else { 1.0e-5 };
    let active_slots = inp.active_slots().to_vec();
    let base_pass1_cfg = StageTargetSolveConfig {
        active_slots: active_slots.clone(),
        tier: inp.max_tier,
        warmup_frames: adj.warmup_adj,
        loss_weights: p1_weights,
        is_stereo: !inp.mono_out,
        single_input: !inp.dual_in,
        barrier_weight: 0.0,
        l2_reg: p1_reg,
        opt: SsBroydenConfig {
            max_iters: 32,
            max_line_search: 6,
            rel_tol: 1.0e-5,
            patience: 4,
            ..SsBroydenConfig::default()
        },
        vm_micro_polish_iters: 0,
        ..StageTargetSolveConfig::default()
    };
    let (screened_slots, fam_warm_st, grad_opt, fam_cand_opt) = if clean_zero_seed && !inp.fast_mode
    {
        let (slots, warm, grad, cand) = screen_sensitive_slots_and_warm_seed(
            inp,
            vms,
            score_ctx,
            adj,
            z_stage,
            &base_pass1_cfg,
        );
        (slots, warm, Some(grad), cand)
    } else {
        (active_slots, cur.st, None, None)
    };
    if let Some(fam_cand) = fam_cand_opt
        && fam_cand.score < cur.score
    {
        cur = fam_cand;
    }
    let (p1_max_iters, p1_max_ls, p1_patience, p1_init_st) = if inp.fast_mode {
        (4, 3, 1, cur.st)
    } else if clean_zero_seed {
        (32, 6, 4, fam_warm_st)
    } else {
        (
            if adj.broadband_adj { 20 } else { 14 },
            if adj.broadband_adj { 5 } else { 4 },
            if adj.broadband_adj { 3 } else { 2 },
            cur.st,
        )
    };
    let mut pass1_cfg = base_pass1_cfg;
    pass1_cfg.active_slots = screened_slots.clone();
    pass1_cfg.opt.max_iters = p1_max_iters;
    pass1_cfg.opt.max_line_search = p1_max_ls;
    pass1_cfg.opt.patience = p1_patience;

    let had_fam_warm = fam_warm_st.iter().any(|&v| v.abs() > 1.0e-12);
    let rep1 = solve_point_stage_targets_adjoint_with_repeatability(
        &StageTargetSolveInput {
            runner: inp.runner,
            base: inp.base_ultra,
            in_l: adj.in_l,
            in_r: adj.in_r,
            target_l: adj.tgt_l,
            target_r: adj.tgt_r,
            init_targets: &p1_init_st,
            z_stage,
            bounds: inp.bounds,
        },
        &pass1_cfg,
        inp.repeatability,
        None,
    )
    .map_err(map_stage_err)?;

    let req_factor = if pass0_already_good {
        PASS1_PARSIMONY_REL_IMPROVE
    } else {
        1.0
    };
    let mut st_pass1 = rep1.stage_targets;
    st_pass1[STAGE_TARGET_SLOTS - 1] = 0.0;
    let (p1_l, p1_r) =
        render_vm_with_stage_targets(vms.vm_ultra, adj.in_l32, adj.in_r32, &st_pass1)?;
    let (score1, raw1) = eval_vm_window_uatt(score_ctx, &p1_l, &p1_r);
    let accept_p1 = score1 < req_factor * cur.score;
    if accept_p1 {
        cur = AdjointStageState {
            st: st_pass1,
            l: p1_l,
            r: p1_r,
            score: score1,
            raw: raw1,
        };
    }
    if !inp.fast_mode
        && had_fam_warm
        && !pass0_uatt_parsimonious(
            &cur,
            inp.max_tier,
            score_ctx.active_mask,
            inp.phase_coherent,
        )
    {
        let cold_st = [0.0_f64; STAGE_TARGET_SLOTS];
        if let Ok(rep_cold) = solve_point_stage_targets_adjoint_with_repeatability(
            &StageTargetSolveInput {
                runner: inp.runner,
                base: inp.base_ultra,
                in_l: adj.in_l,
                in_r: adj.in_r,
                target_l: adj.tgt_l,
                target_r: adj.tgt_r,
                init_targets: &cold_st,
                z_stage,
                bounds: inp.bounds,
            },
            &pass1_cfg,
            inp.repeatability,
            None,
        ) {
            let mut st_cold = rep_cold.stage_targets;
            st_cold[STAGE_TARGET_SLOTS - 1] = 0.0;
            if let Ok((cl, cr)) =
                render_vm_with_stage_targets(vms.vm_ultra, adj.in_l32, adj.in_r32, &st_cold)
            {
                let (score_c, raw_c) = eval_vm_window_uatt(score_ctx, &cl, &cr);
                if score_c < req_factor * cur.score {
                    st_pass1 = st_cold;
                    cur = AdjointStageState {
                        st: st_cold,
                        l: cl,
                        r: cr,
                        score: score_c,
                        raw: raw_c,
                    };
                }
            }
        }
    }
    if !inp.fast_mode && !accept_p1 && !pass0_already_good && cur.score >= adj.score_ultra_zero {
        let mut polish_cfg = pass1_cfg;
        polish_cfg.opt.max_iters = 2;
        polish_cfg.opt.max_line_search = 2;
        polish_cfg.opt.rel_tol = 1.0e-4;
        polish_cfg.opt.patience = 1;
        polish_cfg.vm_micro_polish_iters = 1;
        if let Ok(pol) = solve_point_stage_targets_adjoint_with_repeatability(
            &StageTargetSolveInput {
                runner: inp.runner,
                base: inp.base_ultra,
                in_l: adj.in_l,
                in_r: adj.in_r,
                target_l: adj.tgt_l,
                target_r: adj.tgt_r,
                init_targets: &st_pass1,
                z_stage,
                bounds: inp.bounds,
            },
            &polish_cfg,
            inp.repeatability,
            Some(vms.vm_ultra),
        ) {
            let mut pol_st = pol.stage_targets;
            pol_st[STAGE_TARGET_SLOTS - 1] = 0.0;
            if let Ok((pl, pr)) =
                render_vm_with_stage_targets(vms.vm_ultra, adj.in_l32, adj.in_r32, &pol_st)
            {
                let (score_pol, raw_pol) = eval_vm_window_uatt(score_ctx, &pl, &pr);
                if score_pol < cur.score && score_pol < adj.score_ultra_zero {
                    cur = AdjointStageState {
                        st: pol_st,
                        l: pl,
                        r: pr,
                        score: score_pol,
                        raw: raw_pol,
                    };
                }
            }
        }
    }

    let y_mdl_u = mid_signal(&cur.l, &cur.r);
    let (ml, mr) = render_vm_with_stage_targets(vms.vm_lite, adj.in_l32, adj.in_r32, &cur.st)?;
    let y_mdl_l = mid_signal(&ml, &mr);
    let wr = solve_two_pass_four_band_wiener(
        inp.bank,
        adj.wet_m,
        adj.y_star_u,
        adj.y_star_l,
        &y_mdl_u,
        &y_mdl_l,
        adj.full_warmup,
    )
    .map_err(map_stage_err)?;

    let mut st_final = cur.st;
    if !inp.fast_mode && wr.pass2_triggered && (accept_p1 || !pass0_already_good) {
        let coherent_pass2 =
            inp.phase_coherent && wr.band_rho.iter().copied().fold(0.0_f64, f64::max) > 0.15;
        let mut p2_weights = inp.div_profile.weights;
        if !coherent_pass2 {
            p2_weights.w_phase_lock = 0.0;
        }
        let pass2_cfg = StageTargetSolveConfig {
            active_slots: screened_slots,
            tier: inp.max_tier,
            warmup_frames: adj.warmup_adj,
            loss_weights: p2_weights,
            is_stereo: !inp.mono_out,
            single_input: !inp.dual_in,
            barrier_weight: 0.0,
            l2_reg: p1_reg,
            opt: SsBroydenConfig {
                max_iters: 8,
                max_line_search: 4,
                rel_tol: 1.0e-4,
                patience: 2,
                ..SsBroydenConfig::default()
            },
            vm_micro_polish_iters: 0,
            ..StageTargetSolveConfig::default()
        };
        if let Ok(rep2) = solve_point_stage_targets_adjoint_with_repeatability(
            &StageTargetSolveInput {
                runner: inp.runner,
                base: inp.base_ultra,
                in_l: adj.in_l,
                in_r: adj.in_r,
                target_l: adj.tgt_l,
                target_r: adj.tgt_r,
                init_targets: &cur.st,
                z_stage,
                bounds: inp.bounds,
            },
            &pass2_cfg,
            inp.repeatability,
            None,
        ) {
            let mut rep2_st = rep2.stage_targets;
            rep2_st[STAGE_TARGET_SLOTS - 1] = 0.0;
            if let Ok((wl2, wr2)) =
                render_vm_with_stage_targets(vms.vm_ultra, adj.in_l32, adj.in_r32, &rep2_st)
            {
                let (score_w, _) = eval_vm_window_uatt(score_ctx, &wl2, &wr2);
                if score_w < cur.score {
                    st_final = rep2_st;
                }
            }
        }
    }
    Ok((st_final, grad_opt))
}
