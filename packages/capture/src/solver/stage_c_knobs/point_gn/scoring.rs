#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Window scoring, bandwidth classification, persistent-`SonaVm` rendering, and Lite guard
//! helpers for [`super`] (`solver::stage_c_knobs::point_gn::scoring`).

use dnam_engine::schema::DnamError;
use dnam_train::control::{
    ControlKindSpec, ControlSpec, StageTargetSolveConfig, StageTargetSolveInput,
    eval_point_stage_target_grad_with_repeatability,
    solve_point_stage_targets_adjoint_with_repeatability,
};
use dnam_train::perceptual::loss::dual_weights::N_DUAL_DOMAINS;
use dnam_train::perceptual::loss::{SharedUattLossEvaluator, UattDomainRawLoss};
use dnam_train::{SsBroydenConfig, UattLossWeights};
use dnam_vm::control::STAGE_TARGET_SLOTS;
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

use super::super::map_stage_err;
use super::{AdjWindowSlices, AdjointStageState, PointSolveInputs, PointSolveVms};

const BROADBAND_MIN_BAND_FRAC: f64 = 1.0e-3;
const STAGE_SENSITIVITY_MIN_GRAD: f64 = 1.0e-10;
const FAMILY_SLOT_GROUPS: [&[usize]; 4] = [
    &[10, 11],
    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    &[12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25],
    &[26, 27, 28, 29, 30],
];
const _: () = assert!(BROADBAND_MIN_BAND_FRAC > 0.0 && BROADBAND_MIN_BAND_FRAC < 0.1);

pub(super) fn render_vm_with_stage_targets(
    vm: &mut SonaVm<'_, DefaultMathBackend>,
    in_l: &[f32],
    in_r: &[f32],
    st32: &[f64; STAGE_TARGET_SLOTS],
) -> Result<(Vec<f64>, Vec<f64>), DnamError> {
    let mut st32_f32 = [0.0_f32; STAGE_TARGET_SLOTS];
    for (dst, &src) in st32_f32[..STAGE_TARGET_SLOTS - 1].iter_mut().zip(st32) {
        *dst = if src.is_finite() { src as f32 } else { 0.0 };
    }
    vm.reset_with_latched_stage_targets(&st32_f32, &[0.0_f32; 8]);
    let n = in_l.len().min(in_r.len());
    let lat = vm.get_latency_samples();
    let total = n + lat;
    let mut ext_l = Vec::with_capacity(total);
    ext_l.extend_from_slice(&in_l[..n]);
    ext_l.resize(total, 0.0);
    let mut ext_r = Vec::with_capacity(total);
    ext_r.extend_from_slice(&in_r[..n]);
    ext_r.resize(total, 0.0);
    let (mut out_l, mut out_r) = (vec![0.0_f32; total], vec![0.0_f32; total]);
    vm.process_block(&ext_l, &ext_r, &mut out_l, &mut out_r)
        .map_err(map_stage_err)?;
    Ok((
        out_l[lat..total].iter().copied().map(f64::from).collect(),
        out_r[lat..total].iter().copied().map(f64::from).collect(),
    ))
}

#[inline]
pub(super) fn window_mean_square_stereo(
    in_l: &[f64],
    in_r: &[f64],
    start: usize,
    len: usize,
) -> f64 {
    if len == 0 {
        return 0.0;
    }
    let end = start + len;
    let sq: f64 = in_l[start..end]
        .iter()
        .zip(&in_r[start..end])
        .map(|(&l, &r)| l * l + r * r)
        .sum();
    sq / (2.0 * (len as f64))
}

#[inline]
pub(super) fn select_adjoint_window(
    in_l: &[f64],
    in_r: &[f64],
    n: usize,
    max_frames: usize,
) -> (usize, usize) {
    let cap = max_frames.max(64);
    if n <= cap {
        return (0, n);
    }
    let head_energy = window_mean_square_stereo(in_l, in_r, 0, cap);
    let mid_off = (n - cap) / 2;
    let mid_energy = window_mean_square_stereo(in_l, in_r, mid_off, cap);
    let tail_off = n - cap;
    let tail_energy = window_mean_square_stereo(in_l, in_r, tail_off, cap);
    if mid_energy >= 0.5 * head_energy.max(tail_energy) && mid_energy > 1.0e-12 {
        (mid_off, cap)
    } else if tail_energy > head_energy {
        (tail_off, cap)
    } else {
        (0, cap)
    }
}

#[inline]
pub(super) fn extract_switch_options(specs: &[ControlSpec], phys_controls: &[f32]) -> Vec<u8> {
    specs
        .iter()
        .enumerate()
        .map(|(i, sp)| match sp.kind {
            ControlKindSpec::Switch { num_options, .. } => {
                let raw = phys_controls.get(i).copied().unwrap_or(0.0);
                (raw.round().max(0.0) as u8).min(num_options.saturating_sub(1))
            }
            ControlKindSpec::Range { .. } => 0,
        })
        .collect()
}

#[inline]
pub(super) fn mid_signal(l: &[f64], r: &[f64]) -> Vec<f64> {
    l.iter().zip(r).map(|(&lv, &rv)| 0.5 * (lv + rv)).collect()
}

#[inline]
pub(super) fn inv_tier_trim(model: &dnam_train::SonaModelF64, tier: Tier) -> f64 {
    let trim = model.tier_gain_trim[tier.index()];
    if trim.is_finite() && trim.abs() > 1.0e-6 {
        1.0 / trim
    } else {
        1.0
    }
}

pub(super) struct LiteGuardCtx<'a> {
    pub(super) inp: &'a PointSolveInputs<'a>,
    pub(super) in_l32: &'a [f32],
    pub(super) in_r32: &'a [f32],
    pub(super) in_l64: &'a [f64],
    pub(super) in_r64: &'a [f64],
    pub(super) wet_l64: &'a [f64],
    pub(super) wet_r64: &'a [f64],
    pub(super) adj_off: usize,
    pub(super) n_adj: usize,
    pub(super) warmup_adj: usize,
    /// Evaluates `Lite` vs `Ultra` base safety using cached `UATT` fast-cert scoring.
    pub(super) score_lite_zero: f64,
    pub(super) broadband_adj: bool,
}

pub(super) struct WindowScoreCtx {
    pub(super) score_eval: Option<SharedUattLossEvaluator>,
    pub(super) weights: UattLossWeights,
    pub(super) active_mask: [bool; N_DUAL_DOMAINS],
}

#[inline]
pub(super) fn stage_c_loss_weights(inp: &PointSolveInputs<'_>) -> UattLossWeights {
    let mut w = inp.div_profile.weights;
    if !inp.phase_coherent {
        w.w_phase_lock = 0.0;
    }
    w
}

/// Zero-allocation 3-band 2nd-order TPT-SVF crossover energy check classifying whether a dry
/// window carries sufficient LF (`< 250 Hz`), MF (`250..2500 Hz`), and HF (`>= 2500 Hz`) energy.
pub(super) fn is_broadband_dry_window(in_l: &[f64], warmup: usize, sample_rate_hz: f64) -> bool {
    if in_l.len() <= warmup + 8 {
        return false;
    }
    let sr = if sample_rate_hz.is_finite() && sample_rate_hz > 0.0 {
        sample_rate_hz
    } else {
        48_000.0
    };
    let g_lo = (core::f64::consts::PI * 250.0 / sr).tan();
    let r2 = core::f64::consts::SQRT_2;
    let a1_lo = 1.0 / (1.0 + g_lo * (g_lo + r2));
    let a2_lo = g_lo * a1_lo;
    let a3_lo = g_lo * a2_lo;

    let g_hi = (core::f64::consts::PI * 2_500.0 / sr).tan();
    let a1_hi = 1.0 / (1.0 + g_hi * (g_hi + r2));
    let a2_hi = g_hi * a1_hi;
    let a3_hi = g_hi * a2_hi;

    let (mut s1_lo, mut s2_lo) = (0.0_f64, 0.0_f64);
    let (mut s1_hi, mut s2_hi) = (0.0_f64, 0.0_f64);
    let (mut lf, mut mf, mut hf) = (0.0_f64, 0.0_f64, 0.0_f64);

    for (idx, &x) in in_l.iter().enumerate() {
        let v3_lo = x - s2_lo;
        let v1_lo = a1_lo * s1_lo + a2_lo * v3_lo;
        let v2_lo = s2_lo + a2_lo * s1_lo + a3_lo * v3_lo;
        s1_lo = 2.0 * v1_lo - s1_lo;
        s2_lo = 2.0 * v2_lo - s2_lo;
        let lp_lo = v2_lo;
        let rem_hi = x - r2 * v1_lo - lp_lo;

        let v3_hi = rem_hi - s2_hi;
        let v1_hi = a1_hi * s1_hi + a2_hi * v3_hi;
        let v2_hi = s2_hi + a2_hi * s1_hi + a3_hi * v3_hi;
        s1_hi = 2.0 * v1_hi - s1_hi;
        s2_hi = 2.0 * v2_hi - s2_hi;
        let mid_bp = v2_hi;
        let hi_out = rem_hi - r2 * v1_hi - mid_bp;

        if idx >= warmup {
            lf += lp_lo * lp_lo;
            mf += mid_bp * mid_bp;
            hf += hi_out * hi_out;
        }
    }
    let tot = lf + mf + hf;
    tot > 1.0e-12 && lf.min(mf).min(hf) >= BROADBAND_MIN_BAND_FRAC * tot
}

pub(super) fn eval_vm_window_uatt(
    ctx: &WindowScoreCtx,
    mdl_l: &[f64],
    mdl_r: &[f64],
) -> (f64, Option<UattDomainRawLoss>) {
    let Some(ref eval) = ctx.score_eval else {
        return (f64::INFINITY, None);
    };
    let n = eval.total_len();
    if mdl_l.len() < n || mdl_r.len() < n {
        return (f64::INFINITY, None);
    }
    let Ok(bd) = eval.eval_and_adjoint(&mdl_l[..n], &mdl_r[..n], &ctx.weights, None, None) else {
        return (f64::INFINITY, None);
    };
    if !bd.total.is_finite() {
        return (f64::INFINITY, Some(bd.raw));
    }
    (bd.total, Some(bd.raw))
}

pub(super) fn screen_sensitive_slots_and_warm_seed(
    inp: &PointSolveInputs<'_>,
    vms: &mut PointSolveVms<'_, '_>,
    score_ctx: &WindowScoreCtx,
    adj: &AdjWindowSlices<'_>,
    z_stage: &[f64; 8],
    base_cfg: &StageTargetSolveConfig,
) -> (
    Vec<usize>,
    [f64; STAGE_TARGET_SLOTS],
    [f64; STAGE_TARGET_SLOTS],
    Option<AdjointStageState>,
) {
    let init_st = [0.0_f64; STAGE_TARGET_SLOTS];
    let grad = eval_point_stage_target_grad_with_repeatability(
        &StageTargetSolveInput {
            runner: inp.runner,
            base: inp.base_ultra,
            in_l: adj.in_l,
            in_r: adj.in_r,
            target_l: adj.tgt_l,
            target_r: adj.tgt_r,
            init_targets: &init_st,
            z_stage,
            bounds: inp.bounds,
        },
        base_cfg,
        inp.repeatability,
    )
    .unwrap_or([1.0_f64; STAGE_TARGET_SLOTS]);
    let mut sens_slots: Vec<usize> = base_cfg
        .active_slots
        .iter()
        .copied()
        .filter(|&s| {
            grad.get(s)
                .copied()
                .is_some_and(|g| g.is_finite() && g.abs() > STAGE_SENSITIVITY_MIN_GRAD)
        })
        .collect();
    if sens_slots.is_empty() {
        sens_slots = base_cfg.active_slots.clone();
    }
    if inp.dispatch_base16_only || sens_slots.len() <= 2 {
        return (sens_slots, init_st, grad, None);
    }

    let active_families: Vec<Vec<usize>> = FAMILY_SLOT_GROUPS
        .iter()
        .filter_map(|group| {
            let slots: Vec<usize> = group
                .iter()
                .copied()
                .filter(|s| sens_slots.contains(s))
                .collect();
            (!slots.is_empty()).then_some(slots)
        })
        .collect();
    if active_families.len() < 2 {
        return (sens_slots, init_st, grad, None);
    }

    let mut fam_inits = vec![init_st; active_families.len()];
    for (idx, fam_slots) in active_families.iter().enumerate() {
        if fam_slots.contains(&10) {
            let mut best_probe_score = f64::INFINITY;
            if let Ok((zl, zr)) =
                render_vm_with_stage_targets(vms.vm_ultra, adj.in_l32, adj.in_r32, &init_st)
            {
                best_probe_score = eval_vm_window_uatt(score_ctx, &zl, &zr).0;
            }
            for &cand_k_oct in &[-0.45_f64, -0.24, -0.12, 0.12, 0.24, 0.45] {
                let clamped = cand_k_oct.clamp(inp.bounds.min[10], inp.bounds.max[10]);
                let mut cand_st = init_st;
                cand_st[10] = clamped;
                if let Ok((pl, pr)) =
                    render_vm_with_stage_targets(vms.vm_ultra, adj.in_l32, adj.in_r32, &cand_st)
                {
                    let (sc, _) = eval_vm_window_uatt(score_ctx, &pl, &pr);
                    if sc < best_probe_score {
                        best_probe_score = sc;
                        fam_inits[idx] = cand_st;
                    }
                }
            }
        }
    }

    let solve_fam = |(fam_slots, fam_init): (&Vec<usize>, &[f64; STAGE_TARGET_SLOTS])| {
        let mut fam_cfg = base_cfg.clone();
        fam_cfg.active_slots = fam_slots.clone();
        fam_cfg.opt.max_iters = 12;
        fam_cfg.opt.max_line_search = 4;
        fam_cfg.opt.patience = 2;
        solve_point_stage_targets_adjoint_with_repeatability(
            &StageTargetSolveInput {
                runner: inp.runner,
                base: inp.base_ultra,
                in_l: adj.in_l,
                in_r: adj.in_r,
                target_l: adj.tgt_l,
                target_r: adj.tgt_r,
                init_targets: fam_init,
                z_stage,
                bounds: inp.bounds,
            },
            &fam_cfg,
            inp.repeatability,
            None,
        )
        .ok()
    };

    let fam_solved: Vec<_> = {
        #[cfg(not(target_arch = "wasm32"))]
        if active_families.len() > 1 && super::super::inner_stage_c_threads_allowed() {
            std::thread::scope(|s| {
                let mut it = active_families.iter().zip(&fam_inits);
                let first = it.next().expect("non-empty families");
                let handles: Vec<_> = it.map(|pair| s.spawn(move || solve_fam(pair))).collect();
                let mut out = Vec::with_capacity(active_families.len());
                out.push(solve_fam(first));
                for h in handles {
                    out.push(h.join().ok().flatten());
                }
                out
            })
        } else {
            active_families
                .iter()
                .zip(&fam_inits)
                .map(solve_fam)
                .collect()
        }
        #[cfg(target_arch = "wasm32")]
        {
            active_families
                .iter()
                .zip(&fam_inits)
                .map(solve_fam)
                .collect()
        }
    };

    let mut best_state: Option<AdjointStageState> = None;
    for rep in fam_solved.into_iter().flatten() {
        let mut fam_st = rep.stage_targets;
        fam_st[STAGE_TARGET_SLOTS - 1] = 0.0;
        if let Ok((fl, fr)) =
            render_vm_with_stage_targets(vms.vm_ultra, adj.in_l32, adj.in_r32, &fam_st)
        {
            let (score_f, raw_f) = eval_vm_window_uatt(score_ctx, &fl, &fr);
            let improves = best_state.as_ref().is_none_or(|prev| score_f < prev.score);
            if improves {
                best_state = Some(AdjointStageState {
                    st: fam_st,
                    l: fl,
                    r: fr,
                    score: score_f,
                    raw: raw_f,
                });
            }
        }
    }
    let warm_st = best_state.as_ref().map_or(init_st, |s| s.st);
    (sens_slots, warm_st, grad, best_state)
}

#[inline]
fn grad_sq_finite(g: f64) -> f64 {
    if g.is_finite() { g * g } else { 0.0 }
}

pub(super) fn compute_stage_slot_sensitivities(
    inp: &PointSolveInputs<'_>,
    adj: &AdjWindowSlices<'_>,
    z_stage: &[f64; 8],
    grad_opt: Option<[f64; STAGE_TARGET_SLOTS]>,
    st_final: &[f64; STAGE_TARGET_SLOTS],
) -> [f64; STAGE_TARGET_SLOTS] {
    let reg = if adj.broadband_adj { 1.0e-6 } else { 1.0e-5 };
    let sens_cfg = StageTargetSolveConfig {
        active_slots: inp.active_slots().to_vec(),
        tier: inp.max_tier,
        warmup_frames: adj.warmup_adj,
        loss_weights: stage_c_loss_weights(inp),
        is_stereo: !inp.mono_out,
        single_input: !inp.dual_in,
        barrier_weight: 0.0,
        l2_reg: reg,
        ..StageTargetSolveConfig::default()
    };
    let eval_grad_at = |init_targets: &[f64; STAGE_TARGET_SLOTS]| -> [f64; STAGE_TARGET_SLOTS] {
        eval_point_stage_target_grad_with_repeatability(
            &StageTargetSolveInput {
                runner: inp.runner,
                base: inp.base_ultra,
                in_l: adj.in_l,
                in_r: adj.in_r,
                target_l: adj.tgt_l,
                target_r: adj.tgt_r,
                init_targets,
                z_stage,
                bounds: inp.bounds,
            },
            &sens_cfg,
            inp.repeatability,
        )
        .unwrap_or([0.0_f64; STAGE_TARGET_SLOTS])
    };
    let gf = eval_grad_at(st_final);
    let g0_opt = grad_opt.or_else(|| {
        (!inp.fast_mode).then(|| {
            let zero_st = [0.0_f64; STAGE_TARGET_SLOTS];
            eval_grad_at(&zero_st)
        })
    });

    let min_g2 = STAGE_SENSITIVITY_MIN_GRAD * STAGE_SENSITIVITY_MIN_GRAD;
    let mut raw = [0.0_f64; STAGE_TARGET_SLOTS];
    let mut active_sum = 0.0_f64;
    let mut active_cnt = 0_usize;
    for &s in inp.active_slots() {
        if s >= STAGE_TARGET_SLOTS - 1 {
            continue;
        }
        let g_sq = if let Some(ref g0) = g0_opt {
            0.5 * (grad_sq_finite(g0[s]) + grad_sq_finite(gf[s]))
        } else {
            grad_sq_finite(gf[s])
        };
        if g_sq > min_g2 {
            raw[s] = g_sq;
            active_sum += g_sq;
            active_cnt += 1;
        } else if st_final[s].abs() > 1.0e-12 {
            raw[s] = -1.0;
        }
    }
    let mut out = [0.0_f64; STAGE_TARGET_SLOTS];
    if active_cnt == 0 {
        for &s in inp.active_slots() {
            if s < STAGE_TARGET_SLOTS - 1 && st_final[s].abs() > 1.0e-12 {
                out[s] = 1.0;
            }
        }
        return out;
    }
    let mean_g2 = active_sum / (active_cnt as f64);
    for &s in inp.active_slots() {
        if s >= STAGE_TARGET_SLOTS - 1 {
            continue;
        }
        if raw[s] > 0.0 {
            out[s] = (raw[s] / mean_g2).clamp(0.05, 20.0);
        } else if raw[s] < 0.0 {
            out[s] = 0.05;
        }
    }
    out
}

pub(super) fn guard_lite_stage_base(
    vm_lite: &mut SonaVm<'_, DefaultMathBackend>,
    ctx: &LiteGuardCtx<'_>,
    score_ctx: &WindowScoreCtx,
    st_final: &[f64; STAGE_TARGET_SLOTS],
) -> Result<([f64; STAGE_TARGET_SLOTS], Option<[f64; STAGE_TARGET_SLOTS]>), DnamError> {
    if ctx.inp.max_tier != Tier::Ultra {
        return Ok((*st_final, None));
    }
    let (lf, rf) = render_vm_with_stage_targets(vm_lite, ctx.in_l32, ctx.in_r32, st_final)?;
    let (score_lite_final, _) = eval_vm_window_uatt(score_ctx, &lf, &rf);
    if score_lite_final <= ctx.score_lite_zero * 1.01 {
        return Ok((*st_final, None));
    }

    let mut best_st = [0.0_f64; STAGE_TARGET_SLOTS];
    let mut best_score = ctx.score_lite_zero;
    for alpha in [0.75_f64, 0.5, 0.25, 0.125, 0.0] {
        let mut cand = [0.0_f64; STAGE_TARGET_SLOTS];
        if alpha > 0.0 {
            for &s in ctx.inp.active_slots() {
                cand[s] = (alpha * st_final[s]).clamp(ctx.inp.bounds.min[s], ctx.inp.bounds.max[s]);
            }
        }
        let (cl, cr) = render_vm_with_stage_targets(vm_lite, ctx.in_l32, ctx.in_r32, &cand)?;
        let (score, _) = eval_vm_window_uatt(score_ctx, &cl, &cr);
        if score < best_score {
            best_score = score;
            best_st = cand;
        }
    }

    if !ctx.inp.fast_mode && best_score >= ctx.score_lite_zero * 0.995 {
        let inv_l = inv_tier_trim(ctx.inp.base_lite, Tier::Lite);
        let adj_end = ctx.adj_off + ctx.n_adj;
        let lite_tl: Vec<f64> = ctx.wet_l64[ctx.adj_off..adj_end]
            .iter()
            .map(|&v| v * inv_l)
            .collect();
        let lite_tr: Vec<f64> = ctx.wet_r64[ctx.adj_off..adj_end]
            .iter()
            .map(|&v| v * inv_l)
            .collect();
        let lite_weights = stage_c_loss_weights(ctx.inp);
        let lite_reg = if ctx.broadband_adj { 1.0e-6 } else { 1.0e-5 };
        let cfg = StageTargetSolveConfig {
            active_slots: ctx.inp.active_slots().to_vec(),
            tier: Tier::Lite,
            warmup_frames: ctx.warmup_adj,
            loss_weights: lite_weights,
            is_stereo: !ctx.inp.mono_out,
            single_input: !ctx.inp.dual_in,
            barrier_weight: 0.0,
            l2_reg: lite_reg,
            opt: SsBroydenConfig {
                max_iters: 8,
                max_line_search: 3,
                rel_tol: 1.0e-4,
                patience: 2,
                ..SsBroydenConfig::default()
            },
            vm_micro_polish_iters: 0,
            ..StageTargetSolveConfig::default()
        };
        if let Ok(rep) = solve_point_stage_targets_adjoint_with_repeatability(
            &StageTargetSolveInput {
                runner: ctx.inp.runner,
                base: ctx.inp.base_lite,
                in_l: &ctx.in_l64[ctx.adj_off..adj_end],
                in_r: &ctx.in_r64[ctx.adj_off..adj_end],
                target_l: &lite_tl,
                target_r: &lite_tr,
                init_targets: &best_st,
                z_stage: &[0.0; 8],
                bounds: ctx.inp.bounds,
            },
            &cfg,
            ctx.inp.repeatability,
            None,
        ) && let Ok((cl, cr)) =
            render_vm_with_stage_targets(vm_lite, ctx.in_l32, ctx.in_r32, &rep.stage_targets)
        {
            let (score, _) = eval_vm_window_uatt(score_ctx, &cl, &cr);
            if score < best_score && score < ctx.score_lite_zero {
                best_score = score;
                best_st = rep.stage_targets;
            }
        }
    }

    if best_score >= ctx.score_lite_zero {
        best_st = [0.0_f64; STAGE_TARGET_SLOTS];
    }
    let mut delta = [0.0_f64; STAGE_TARGET_SLOTS];
    for &s in ctx.inp.active_slots() {
        delta[s] = st_final[s] - best_st[s];
    }
    Ok((best_st, Some(delta)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_train::perceptual::erblet::layouts::ErbletLayoutPreset;
    use std::f64::consts::TAU;

    #[test]
    fn test_select_adjoint_window_prefers_energetic_interior_or_tail() {
        let n = 4_096;
        let mut head_silent_l = vec![0.0_f64; n];
        let mut head_silent_r = vec![0.0_f64; n];
        for i in 1_024..3_072 {
            head_silent_l[i] = 0.25;
            head_silent_r[i] = 0.25;
        }
        let (off_mid, len_mid) = select_adjoint_window(&head_silent_l, &head_silent_r, n, 2_048);
        assert_eq!((off_mid, len_mid), (1_024, 2_048));

        let mut tail_heavy_l = vec![0.0_f64; n];
        let mut tail_heavy_r = vec![0.0_f64; n];
        for i in 2_048..n {
            tail_heavy_l[i] = 0.4;
            tail_heavy_r[i] = 0.4;
        }
        let (off_tail, _) = select_adjoint_window(&tail_heavy_l, &tail_heavy_r, n, 2_048);
        assert_eq!(off_tail, 2_048);
        assert_eq!(
            select_adjoint_window(&tail_heavy_l[..512], &tail_heavy_r[..512], 512, 2_048),
            (0, 512)
        );
    }

    #[test]
    fn test_is_broadband_dry_window_and_eval_vm_window_uatt() {
        let n = 2_048_usize;
        let sr = 48_000.0_f64;
        let warmup = 256_usize;
        let centers = ErbletLayoutPreset::for_sample_rate(48_000, n)
            .unwrap()
            .centers_hz;
        let broad: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let mut s = 0.0_f64;
                for (k, &fc) in centers.iter().enumerate() {
                    s += (TAU * fc * t + 0.19 * (k as f64)).sin();
                }
                0.03 * s
            })
            .collect();
        let narrow: Vec<f64> = (0..n)
            .map(|i| 0.3 * (TAU * 440.0 * (i as f64) / sr).sin())
            .collect();

        assert!(is_broadband_dry_window(&broad, warmup, sr));
        assert!(!is_broadband_dry_window(&narrow, warmup, sr));

        let div_mono = super::super::super::divergence::uniform_fallback_divergence_profile(false);
        let eval_broad = SharedUattLossEvaluator::new_with_repeatability(
            &broad,
            &broad,
            &broad,
            None,
            dnam_train::perceptual::loss::UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                is_stereo: false,
                single_input: true,
                weights: div_mono.weights,
                ..Default::default()
            },
        )
        .unwrap();
        let active_broad = eval_broad.active_domain_mask();
        let ctx_broad = WindowScoreCtx {
            score_eval: Some(eval_broad),
            weights: div_mono.weights,
            active_mask: active_broad,
        };
        let wet_half: Vec<f64> = broad.iter().map(|&v| 0.5 * v).collect();
        let (sc_perf, _) = eval_vm_window_uatt(&ctx_broad, &broad, &broad);
        assert!(sc_perf < 1.0e-11);
        let (sc_half, _) = eval_vm_window_uatt(&ctx_broad, &wet_half, &wet_half);
        assert!(sc_half > sc_perf);

        // Incoherent RepeatabilityBaseline disables PhaseLock and absorbs 2*sig_e phase noise on polarity flip.
        let narrow_inv: Vec<f64> = narrow.iter().map(|&v| -v).collect();
        let mut rot_rep =
            dnam_train::perceptual::UattRepeatabilityBaseline::deterministic(0.25, sr, 0.0);
        rot_rep.reg_rep_sig_e = [1.0, 1.0, 1.0];
        rot_rep.reg_rep_diff_e = [2.0, 2.0, 2.0];
        rot_rep.mean_gamma_phase = 0.0;
        let eval_incoh = SharedUattLossEvaluator::new_with_repeatability(
            &narrow,
            &narrow,
            &narrow,
            Some(&rot_rep),
            dnam_train::perceptual::loss::UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                is_stereo: false,
                single_input: true,
                weights: div_mono.weights,
                ..Default::default()
            },
        )
        .unwrap();
        let active_incoh = eval_incoh.active_domain_mask();
        assert!(
            !active_incoh[0],
            "incoherent repeatability must disable PhaseLock"
        );
        let bd_incoh = eval_incoh
            .eval_and_adjoint(&narrow_inv, &narrow_inv, &div_mono.weights, None, None)
            .unwrap();
        assert_eq!(
            bd_incoh.phase_lock, 0.0,
            "incoherent polarity flip must omit phase_lock"
        );
        assert_eq!(div_mono.weights.w_mse, 0.0);
    }

    #[test]
    fn test_compute_stage_slot_sensitivities_prioritizes_active_slots_and_zeroes_slot31() {
        use dnam_train::control::gra::RowSensitivityWeights;
        use dnam_train::control::{FourBandTptBank, StageTargetBounds};
        use dnam_train::{SonaModelF64, TrainRunner};

        let (sr, n) = (48_000.0_f64, 512_usize);
        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 4;
        model.fir_l[0] = 0.5;
        model.fir_r[0] = 0.5;
        model.pre_conv_u_gain = [0.6, 0.6];
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.25 * (TAU * 220.0 * (i as f64) / sr).sin())
            .collect();
        let tgt_l: Vec<f64> = in_l.iter().map(|&x| 0.8 * x).collect();
        let (mut st_final, mut g0_seed) =
            ([0.0_f64; STAGE_TARGET_SLOTS], [0.0_f64; STAGE_TARGET_SLOTS]);
        (st_final[30], g0_seed[30]) = (0.4, 2.0);
        let zeros32 = vec![0.0_f32; n];
        let adj = AdjWindowSlices {
            in_l32: &zeros32,
            in_r32: &zeros32,
            in_l: &in_l,
            in_r: &in_l,
            tgt_l: &tgt_l,
            tgt_r: &tgt_l,
            wet_m: &tgt_l,
            y_star_u: &tgt_l,
            y_star_l: &tgt_l,
            full_warmup: 64,
            warmup_adj: 64,
            score_ultra_zero: 1.0,
            broadband_adj: false,
        };
        let bounds = StageTargetBounds::canonical(false, 16.0);
        let (bank, runner) = (FourBandTptBank::new(sr), TrainRunner::cpu());
        let inp = PointSolveInputs {
            runner: &runner,
            base_ultra: &model,
            base_lite: &model,
            bounds: &bounds,
            max_tier: Tier::Ultra,
            mono_out: true,
            dual_in: false,
            phase_coherent: true,
            sample_rate_hz: sr,
            repeatability: None,
            div_profile: super::super::super::divergence::uniform_fallback_divergence_profile(
                false,
            ),
            dispatch_base16_only: false,
            fast_mode: false,
            dry_win: &[],
            wet_win: &[],
            phys_controls: vec![1.0],
            specs: &[],
            bank: &bank,
        };
        let w_reused =
            compute_stage_slot_sensitivities(&inp, &adj, &[0.0; 8], Some(g0_seed), &st_final);
        let w_two_pass = compute_stage_slot_sensitivities(&inp, &adj, &[0.0; 8], None, &st_final);
        for w in [w_reused, w_two_pass] {
            assert_eq!(w[STAGE_TARGET_SLOTS - 1], 0.0);
            assert!(w[30] > 0.05 && w[15] == 0.0);
            let rw = RowSensitivityWeights::from_stage_slot_sensitivities(vec![
                [0.0; STAGE_TARGET_SLOTS],
                w,
            ]);
            assert_eq!(rw.per_sample_row[0][STAGE_TARGET_SLOTS - 1], 0.0);
        }
    }
}
