//! Tier-`t` full-coreset `AFARS` control-space solve, `< 1 ms` Block-Kronecker `z_head`
//! Functional-`VarPro` polish, `SO(7)` SpinQuant Cayley-Hadamard gauge + dual `fp16` Babai
//! wire-snap, upper-strip `w_ro_head[s]` regression, exclusive tier-`t` `AFARS` slice solving,
//! and cross-stem JND monotonicity gating (`ADR-0030`, `REQ-5.3`, `REQ-5.5`, `REQ-5.6`).

use dnam_kernels::{SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP, SONA_V5_MAX_STRIPS};
use dnam_vm::Tier;
use dnam_vm::bin::{AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId, ControlBusAfarsV5Wire};
use dnam_vm::control::afars::eval_afars_wire_point_f32;

use crate::error::TrainError;
use crate::runner::parallel::{ParallelRunnerConfig, deterministic_map_ordered};
use crate::solver::afars::assemble::{
    AfarsAssemblyConfig, KroneckerZHeadPolishConfig, KroneckerZHeadPolishReport,
    assemble_afars_from_solved_settings, assemble_afars_tier_slice_preserving_prefix,
    polish_afars_z_head_kronecker_from_stems, writeback_afars_z_head_to_settings,
};
use crate::solver::afars::board::{
    CircuitUnionBoardConfig, CircuitUnionBoardResult, build_simo_circuit_union_board,
};
use crate::solver::afars::ctrl_latch::apply_afars_targets_to_model_f64;
use crate::solver::afars::homotopy::sweep_rollout::SweepDynamicSummary;
use crate::solver::afars::homotopy::{
    AfarsHomotopyConfig, PerSettingSolveResult, SubspaceLmSolveOptions,
    solve_single_setting_with_options, solve_stems_two_wave_homotopy,
};
use crate::solver::afars::ro_head_svd::{
    SPINQUANT_SO7_DIM, SpinQuantGaugeConfig, SpinQuantGaugeReport,
    apply_so7_spinquant_gauge_and_dual_babai, compute_strip0_regularized_metric_gram,
};
use crate::solver::afars::router::{
    AfarsRoutingPlan, extend_routing_plan_for_tier, route_controls_from_audio_observables,
};
use crate::solver::afars::stem::{AfarsControlMeta, AfarsControlStem};
use crate::solver::afars::tier_boost::AfarsTierBoostConfig;
use crate::solver::afars::tier_boost::accept::{
    StemModeScores, all_stems_monotone_and_non_regressing, star_tier_boost_improves,
};
use crate::solver::afars::tier_boost::upper_ro_head::{
    ModulatedUpperStripContext, solve_modulated_upper_strip_candidate,
};
use crate::solver::booster::{
    enforce_lower_tier_lock, snap_tier_to_exact_wire, tier_new_strip_range, zero_init_additive_tier,
};
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::model::SonaV5ModelF64;

use super::prefix_cache::MatryoshkaPrefixCache;

/// State accumulated from locking `Arena 0` (`Lite`) `AFARS`, `Kronecker z_head`, and `SO(7)`
/// SpinQuant gauge, carried through upper tiers `Full -> Pro -> Ultra`.
pub(crate) struct LiteAfarsState {
    pub model: SonaV5ModelF64,
    pub routing: AfarsRoutingPlan,
    pub settings: Vec<PerSettingSolveResult>,
    pub absorbed_deltas: Vec<f64>,
    pub absorbed_z_head: [f64; AFARS_Z_HEAD_DIM],
    pub sweep_summaries: Vec<SweepDynamicSummary>,
    pub per_setting_diag_a: Vec<(u16, [f32; AFARS_Z_HEAD_DIM])>,
    pub kronecker_report: Option<KroneckerZHeadPolishReport>,
    pub spinquant_report: Option<SpinQuantGaugeReport>,
}

/// Output of one upper-tier (`Full`/`Pro`/`Ultra`) `AFARS` + JND monotonicity acceptance step.
pub(crate) struct UpperTierGateOutcome {
    pub model: SonaV5ModelF64,
    pub accepted_strips: bool,
    pub accepted_afars_slice: bool,
    pub added_afars_targets: usize,
    pub stems_checked: usize,
}

/// Preserves `ReferencePivot`'s `Lite` physical strip backbone while adopting Circuit-Union
/// off-center `w_ro_head[0..8]` on `Strip 0` and performing `0-ULP`-safe wakes for dormant
/// operators needed by off-center stems. Returns `(board_model, needs_star_origin_shift)`, where
/// `needs_star_origin_shift` is `true` strictly when waking dormant `Op-T Quad 0` alters the
/// default pose response (`REQ-5.3`, `REQ-5.6`).
fn prepare_pivot_preserving_board(
    pivot_model: &SonaV5ModelF64,
    board_res: &CircuitUnionBoardResult,
) -> (SonaV5ModelF64, bool) {
    let mut b = pivot_model.clone();
    // Keep `w_ro_head[0..8]` exclusively on Arena 0 (`Strip 0`) so broadcast `z_head[0..8]`
    // delivers identical `0-ULP` control response across `Lite ⊂ Full ⊂ Pro ⊂ Ultra` (`REQ-5.5`).
    b.strips[0].w_ro_head = board_res.board_model.strips[0].w_ro_head;
    for st in b.strips.iter_mut().skip(1) {
        st.w_ro_head = [[[0.0; SONA_V5_FEATURES_PER_STRIP]; 2]; AFARS_Z_HEAD_DIM];
    }

    // Wake S_c drive on pure-linear bypass lanes (`lin_mix >= 0.999` -> 0-ULP at ReferencePivot).
    if board_res.has_active_nonlinear {
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            for l in 0..4 {
                if b.strips[0].stages_s[c].drive[l] <= 1.0e-6
                    && b.strips[0].stages_s[c].lin_mix[l] >= 0.999
                {
                    b.strips[0].stages_s[c].drive[l] =
                        board_res.board_model.strips[0].stages_s[c].drive[l];
                }
            }
        }
    }

    // Wake D_c ballistics on dormant modulation lanes (0-ULP when all D_c gains are 0).
    if board_res.has_active_dynamics {
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            let ds = &mut b.strips[0].stages_d[c];
            let src = &board_res.board_model.strips[0].stages_d[c];
            for l in 0..4 {
                let gain_zero = ds.b_dyn[l] == 0.0
                    && ds.beta_signed[l] == 0.0
                    && ds.beta_rect[l] == 0.0
                    && ds.vca_slope[l] == 0.0
                    && ds.w_p[l] == 0.0;
                if gain_zero && ds.tau_atk_inv_hz[l] <= 0.0 && ds.tau_rel_inv_hz[l] <= 0.0 {
                    ds.tau_atk_inv_hz[l] = src.tau_atk_inv_hz[l];
                    ds.tau_rel_inv_hz[l] = src.tau_rel_inv_hz[l];
                }
            }
        }
    }

    // Wake Pooled Q routing at zero crush depth (0-ULP at ReferencePivot while gamma_bc == zoh == 0).
    if board_res.has_active_quantizer && b.pooled_q.pre_mix <= 0.0 && b.pooled_q.post_mix <= 0.0 {
        b.pooled_q.post_mix = board_res.board_model.pooled_q.post_mix;
        b.pooled_q.beta_q = board_res.board_model.pooled_q.beta_q;
    }

    // Wake Pooled P carrier phasor when completely dormant (0-ULP when carrier gains are 0).
    if board_res.has_active_pooled_p
        && b.pooled_p.phasor_freq_hz.iter().all(|&f| f.abs() <= 1.0e-6)
        && b.pooled_p
            .carrier_basis_w
            .iter()
            .flatten()
            .all(|&w| w.abs() <= 1.0e-6)
    {
        b.pooled_p.phasor_freq_hz = board_res.board_model.pooled_p.phasor_freq_hz;
        b.pooled_p.carrier_basis_w = board_res.board_model.pooled_p.carrier_basis_w;
    }

    // Wake dormant Op-T Quad 0 only when ReferencePivot was dry and off-center stems have transport.
    let mut needs_shift = false;
    if board_res.has_active_transport
        && !crate::solver::pooled::op_t_quad::is_op_t_quad_active(&b.transport_quads[0])
    {
        b.transport_quads[0] = board_res.board_model.transport_quads[0];
        b.pooled_p.crossbar_op_gains[1] = board_res.board_model.pooled_p.crossbar_op_gains[1];
        for k in 0..4 {
            b.temporal_route.opt_to_lr[k] = board_res.board_model.temporal_route.opt_to_lr[k];
        }
        needs_shift = true;
    }
    (b, needs_shift)
}

/// Rotates pre-SpinQuant diagonal precisions `diag_a[1..8]` under `Q* in SO(7)` via the exact
/// diagonal formula `(Q* diag(d) Q*^T)_{ii} = sum_j (Q*_{ij})^2 d_j`, preserving `Head 0` `0-ULP`.
fn rotate_diag_a_by_so7(
    per_setting_diag_a: &[(u16, [f32; AFARS_Z_HEAD_DIM])],
    q_so7: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
) -> Vec<(u16, [f32; AFARS_Z_HEAD_DIM])> {
    per_setting_diag_a
        .iter()
        .map(|&(id, d)| {
            let mut out = d;
            for i in 0..SPINQUANT_SO7_DIM {
                let mut acc = 0.0_f64;
                for j in 0..SPINQUANT_SO7_DIM {
                    let qij = q_so7[i][j];
                    acc += qij * qij * f64::from(d[1 + j]).max(1.0e-4);
                }
                out[1 + i] = (acc as f32).clamp(1.0e-4, 1.0e6);
            }
            (id, out)
        })
        .collect()
}

/// Context bundled for [`solve_lite_tier_afars_spinquant_kronecker`].
pub(crate) struct LiteAfarsSolveCtx<'a> {
    pub sample_rate_hz: f64,
    pub oversample_factor: u16,
    pub warmup_frames: usize,
    pub is_stereo: bool,
    pub target_pdc_samples: usize,
    pub homotopy_cfg: &'a AfarsHomotopyConfig,
    pub kronecker_cfg: &'a KroneckerZHeadPolishConfig,
    pub spinquant_cfg: &'a SpinQuantGaugeConfig,
    pub preserve_backbone_0ulp: bool,
}

/// Context bundled for [`solve_upper_tier_afars_and_gate`].
pub(crate) struct UpperTierAfarsCtx<'a> {
    pub prev_tier: Tier,
    pub tier: Tier,
    pub absorbed_deltas: &'a [f64],
    pub stems: &'a [AfarsControlStem<'a>],
    pub meta: &'a AfarsControlMeta,
    pub sample_rate_hz: f64,
    pub oversample_factor: u16,
    pub warmup_frames: usize,
    pub is_stereo: bool,
    pub fast_mode: bool,
    pub homotopy_cfg: &'a AfarsHomotopyConfig,
    pub parallel: ParallelRunnerConfig,
}

/// Stage `t = 0` (`Lite`) full-coreset `AFARS` solve: Circuit-Union board -> audio-observable
/// router -> Wave-1->2/3 nullspace ANOVA consensus homotopy -> closed-form De Boor/cliques/BGS
/// assembly -> `< 1 ms` Block-Kronecker `z_head` Functional-`VarPro` -> `SO(7)` SpinQuant + dual
/// `fp16` Babai -> settings writeback (`0-ULP` locking `Arena 0`).
pub(crate) fn solve_lite_tier_afars_spinquant_kronecker(
    lite_model: &SonaV5ModelF64,
    stems: &[AfarsControlStem<'_>],
    meta: &AfarsControlMeta,
    ctx: &LiteAfarsSolveCtx<'_>,
) -> Result<LiteAfarsState, TrainError> {
    let sample_rate_hz = ctx.sample_rate_hz;
    let oversample_factor = ctx.oversample_factor;
    let warmup_frames = ctx.warmup_frames;
    let is_stereo = ctx.is_stereo;
    let target_pdc_samples = ctx.target_pdc_samples;
    let homotopy_cfg = ctx.homotopy_cfg;
    let kronecker_cfg = ctx.kronecker_cfg;
    let spinquant_cfg = ctx.spinquant_cfg;
    let preserve_backbone_0ulp = ctx.preserve_backbone_0ulp;
    let mut board_res = build_simo_circuit_union_board(
        Some(lite_model),
        stems,
        meta,
        CircuitUnionBoardConfig {
            tier: Tier::Lite,
            sample_rate_hz,
            oversample_factor,
            warmup_frames,
            is_stereo,
            target_pdc_samples,
            ..CircuitUnionBoardConfig::default()
        },
    )?;

    let star_departs = stems
        .iter()
        .find(|s| s.is_reference_pivot)
        .is_some_and(|s| {
            !meta
                .moved_controls_from_default(&s.switch_opts, &s.u_norm)
                .is_empty()
        });
    let (board_for_homotopy, board_needs_shift) = if preserve_backbone_0ulp {
        let mut b = lite_model.clone();
        b.strips[0].w_ro_head = board_res.board_model.strips[0].w_ro_head;
        (b, false)
    } else {
        prepare_pivot_preserving_board(lite_model, &board_res)
    };
    let needs_origin_shift = !preserve_backbone_0ulp && (board_needs_shift || star_departs);
    board_res.board_model.g_di_lr = board_for_homotopy.g_di_lr;

    let routing =
        route_controls_from_audio_observables(&board_res, stems, meta, Tier::Lite, is_stereo);

    let mut hom_cfg = *homotopy_cfg;
    hom_cfg.tier = Tier::Lite;
    hom_cfg.sample_rate_hz = sample_rate_hz;
    hom_cfg.oversample_factor = oversample_factor;
    hom_cfg.warmup_frames = warmup_frames;
    hom_cfg.is_stereo = is_stereo;
    hom_cfg.num_controls_hint = meta.num_controls;

    let mut hom_res =
        solve_stems_two_wave_homotopy(&board_for_homotopy, stems, meta, &routing, &hom_cfg)?;
    if !board_needs_shift {
        for s in &mut hom_res.settings {
            if s.is_reference_pivot {
                s.theta_hat_delta.fill(0.0);
                s.z_head_hat_per_strip = [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
            }
        }
    }

    let asm = assemble_afars_from_solved_settings(
        &board_for_homotopy,
        &hom_res.settings,
        meta,
        &hom_res.sweep_summaries,
        &AfarsAssemblyConfig {
            tier: Tier::Lite,
            verify_board_digest: true,
            enable_cliques: true,
            enable_origin_shift: needs_origin_shift,
        },
    )?;

    let mut model = asm.model;
    let mut wire = asm.wire;
    let absorbed_deltas = asm.absorbed_deltas;
    let mut absorbed_z_head = asm.absorbed_z_head;

    // 1. `< 1 ms` Block-Kronecker `z_head` Functional-VarPro polish across full coreset blocks.
    let mut k_cfg = *kronecker_cfg;
    k_cfg.tier = Tier::Lite;
    k_cfg.sample_rate_hz = sample_rate_hz;
    k_cfg.oversample_factor = oversample_factor;
    k_cfg.warmup_frames = warmup_frames;
    k_cfg.is_stereo = is_stereo;
    let kronecker_report =
        polish_afars_z_head_kronecker_from_stems(&model, &mut wire, stems, meta, &k_cfg).ok();
    let mut per_setting_diag_a = kronecker_report
        .as_ref()
        .map_or_else(Vec::new, |r| r.per_setting_diag_a.clone());
    *model.control_bus = *wire;

    // 2. `SO(7)` SpinQuant Cayley-Hadamard incoherence rotation + dual-factor `fp16` Babai
    //    (`Head 0` pinned `0-ULP` at `1.0`).
    let spinquant_report = if let Some(star) = stems
        .iter()
        .find(|s| s.is_reference_pivot && s.enabled)
        .or_else(|| stems.first())
    {
        let eval_lite_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz,
            oversample_factor,
            ..SonaV5EvalConfig::default()
        };
        if let Ok((gram_l, gram_r)) = compute_strip0_regularized_metric_gram(
            &model,
            star,
            &eval_lite_cfg,
            warmup_frames,
            is_stereo,
        ) {
            let mut sq_cfg = *spinquant_cfg;
            sq_cfg.tier = Tier::Lite;
            sq_cfg.pin_head0 = true;
            let rep = apply_so7_spinquant_gauge_and_dual_babai(
                &mut model,
                &mut wire,
                &gram_l,
                gram_r.as_deref(),
                is_stereo,
                meta,
                &sq_cfg,
                Some(&mut hom_res.settings),
                Some(&mut absorbed_z_head),
            )
            .ok();
            if let Some(ref r) = rep
                && r.accepted
            {
                per_setting_diag_a = rotate_diag_a_by_so7(&per_setting_diag_a, &r.rotation.q);
            }
            *model.control_bus = *wire;
            rep
        } else {
            None
        }
    } else {
        None
    };

    // 3. Synchronize de-blurred wire `z_head` and `diag(A_w)` back into settings (`+0 B` CTLC).
    writeback_afars_z_head_to_settings(
        &wire,
        Tier::Lite,
        &absorbed_z_head,
        &per_setting_diag_a,
        &mut hom_res.settings,
    );
    snap_tier_to_exact_wire(&mut model, Tier::Lite)?;
    *model.control_bus = *wire;

    Ok(LiteAfarsState {
        model,
        routing,
        settings: hom_res.settings,
        absorbed_deltas,
        absorbed_z_head,
        sweep_summaries: hom_res.sweep_summaries,
        per_setting_diag_a,
        kronecker_report,
        spinquant_report,
    })
}

/// Latches `prev_wire`'s locked lower-tier (`< tier`) deltas and `z_head` readouts for one stem's
/// pose `(switch_opts, u_norm)` into a copy of `base_model` so tier-`t`'s exclusive `AFARS` slice
/// solves around that stem's exact lower-tier operating point.
fn latch_lower_tier_pose_into_model(
    base_model: &SonaV5ModelF64,
    prev_wire: &ControlBusAfarsV5Wire,
    prev_tier: Tier,
    switch_opts: &[u8; 16],
    u_norm: &[f32; 16],
    sample_rate_hz: f64,
    oversample_factor: u16,
) -> SonaV5ModelF64 {
    let zero_lfo = [0.0_f32; 8];
    let zero_env = [0.0_f32; 4];
    let (deltas_f32, z_f32) = eval_afars_wire_point_f32(
        prev_wire,
        prev_tier.index(),
        switch_opts,
        u_norm,
        &zero_lfo,
        &zero_env,
    );
    let n_prev = usize::from(prev_wire.hdr.tier_target_end[prev_tier.index()])
        .min(usize::from(prev_wire.hdr.num_targets))
        .min(AFARS_MAX_TARGETS);
    let mut kinds = Vec::with_capacity(n_prev);
    let mut vals = Vec::with_capacity(n_prev);
    for slot in 0..n_prev {
        if let Some(k) = AfarsTargetId(prev_wire.target_ids[slot].get()).decode() {
            kinds.push(k);
            vals.push(f64::from(deltas_f32[slot]));
        }
    }
    let mut z_head_f64 = [0.0_f64; AFARS_Z_HEAD_DIM];
    for (dst, &src) in z_head_f64.iter_mut().zip(&z_f32) {
        *dst = f64::from(src);
    }
    let base_cfg = SonaV5EvalConfig {
        tier: prev_tier,
        sample_rate_hz,
        oversample_factor,
        ..SonaV5EvalConfig::default()
    };
    let applied =
        apply_afars_targets_to_model_f64(base_model, &base_cfg, &kinds, &vals, &z_head_f64);
    let mut out = applied.model;
    // Also apply `z_head` onto upper strips (`s >= 1`) since `apply_afars_targets_to_model_f64`
    // latches `Strip 0` `z_head` directly.
    for s in 1..SONA_V5_MAX_STRIPS {
        for m in 0..AFARS_Z_HEAD_DIM {
            let zm = z_head_f64[m];
            if zm.abs() <= 1.0e-12 {
                continue;
            }
            for ch in 0..2 {
                for f in 0..SONA_V5_FEATURES_PER_STRIP {
                    out.strips[s].w_ro_lr[ch][f] += zm * out.strips[s].w_ro_head[m][ch][f];
                }
            }
        }
    }
    out
}

/// Solves exclusive tier-`t` (`Full`/`Pro`/`Ultra`) `AFARS` target deltas (`prev_end..new_end`)
/// per enabled non-pivot stationary stem in canonical `0-ULP` parallel order and merges them onto
/// a cloned settings vector (leaving slots `0..prev_end` and `z_head` `0-ULP` immutable).
fn solve_exclusive_tier_afars_slice(
    cand_model: &SonaV5ModelF64,
    prev_wire: &ControlBusAfarsV5Wire,
    extended_routing: &AfarsRoutingPlan,
    prev_settings: &[PerSettingSolveResult],
    ctx: &UpperTierAfarsCtx<'_>,
) -> Option<Vec<PerSettingSolveResult>> {
    let prev_end = usize::from(prev_wire.hdr.num_targets);
    let new_end = extended_routing.target_ids.len().min(AFARS_MAX_TARGETS);
    if new_end <= prev_end {
        return None;
    }
    let slice_ids = &extended_routing.target_ids[prev_end..new_end];
    let slice_kinds = &extended_routing.target_kinds[prev_end..new_end];
    let slice_len = slice_ids.len();

    let mut slice_cfg = *ctx.homotopy_cfg;
    slice_cfg.tier = ctx.tier;
    slice_cfg.max_iters_per_setting = slice_cfg.max_iters_per_setting.clamp(2, 6);
    slice_cfg.enable_multiple_shooting = false;
    slice_cfg.enable_macro_polish = false;
    slice_cfg.max_eval_frames = if slice_cfg.max_eval_frames > 0 {
        slice_cfg.max_eval_frames.min(16_384)
    } else {
        16_384
    };

    let solved_slices: Vec<Option<PerSettingSolveResult>> =
        deterministic_map_ordered(prev_settings.len(), ctx.parallel, |idx| {
            let prev_s = &prev_settings[idx];
            if !prev_s.enabled || prev_s.is_reference_pivot || prev_s.is_sweep {
                return Ok(None);
            }
            let Some(stem) = ctx
                .stems
                .iter()
                .find(|st| st.stem_index == prev_s.stem_index && st.enabled && !st.is_sweep)
            else {
                return Ok(None);
            };
            let latched = latch_lower_tier_pose_into_model(
                cand_model,
                prev_wire,
                ctx.prev_tier,
                &prev_s.switch_opts,
                &prev_s.u_norm,
                slice_cfg.sample_rate_hz,
                slice_cfg.oversample_factor,
            );
            let zeros = vec![0.0_f64; slice_len];
            let zero_z = [0.0_f64; AFARS_Z_HEAD_DIM];
            let opts = SubspaceLmSolveOptions::default();
            Ok(solve_single_setting_with_options(
                &latched,
                stem,
                slice_ids,
                slice_kinds,
                &zeros,
                &zero_z,
                None,
                prev_s.is_switch_flip,
                &slice_cfg,
                &opts,
            )
            .ok()
            .map(|(res, _)| res))
        })
        .ok()?;

    let mut merged = prev_settings.to_vec();
    for (dst, opt_res) in merged.iter_mut().zip(solved_slices) {
        dst.target_ids = extended_routing.target_ids[..new_end].to_vec();
        dst.theta_hat_delta.resize(new_end, 0.0);
        dst.hess_diag.resize(new_end, 1.0e-4);
        for row in &mut dst.pullback_b_rows {
            row.resize(new_end, 0.0);
        }
        if let Some(res) = opt_res {
            for local in 0..slice_len {
                let slot = prev_end + local;
                dst.theta_hat_delta[slot] = res.theta_hat_delta.get(local).copied().unwrap_or(0.0);
                dst.hess_diag[slot] = res.hess_diag.get(local).copied().unwrap_or(1.0e-4);
            }
            for (r, src_row) in res.pullback_b_rows.iter().enumerate() {
                if r < dst.pullback_b_rows.len() {
                    for local in 0..slice_len {
                        dst.pullback_b_rows[r][prev_end + local] =
                            src_row.get(local).copied().unwrap_or(0.0);
                    }
                }
            }
        }
    }
    Some(merged)
}

fn mean_composite_score(scores: &[StemModeScores], tier: Tier, is_stereo: bool) -> f64 {
    if scores.is_empty() {
        return f64::INFINITY;
    }
    let sum: f64 = scores
        .iter()
        .map(|s| match (tier, s.master.as_ref()) {
            (Tier::Pro | Tier::Ultra, Some(m)) => m.composite_score(is_stereo, false),
            _ => s.live.composite_score(is_stereo, false),
        })
        .sum();
    sum / (scores.len() as f64)
}

/// Evaluates upper-strip `w_ro_head[s]` regression + exclusive tier-`t` `AFARS` slice assembly on
/// top of `cand_strips_model`, then applies strict cross-stem JND monotonicity gating across
/// `ReferencePivot` AND all off-center stems (falling back cleanly to `0-ULP` `W_ro,t = 0` when
/// every upper candidate regresses any stem).
pub(crate) fn solve_upper_tier_afars_and_gate(
    locked_prev_model: &SonaV5ModelF64,
    cand_strips_model: &SonaV5ModelF64,
    prefix_cache: &MatryoshkaPrefixCache,
    routing: &mut AfarsRoutingPlan,
    settings: &mut Vec<PerSettingSolveResult>,
    ctx: &UpperTierAfarsCtx<'_>,
) -> Result<UpperTierGateOutcome, TrainError> {
    let prev_tier = ctx.prev_tier;
    let tier = ctx.tier;
    let absorbed_deltas = ctx.absorbed_deltas;
    let stems = ctx.stems;
    let meta = ctx.meta;
    let sample_rate_hz = ctx.sample_rate_hz;
    let oversample_factor = ctx.oversample_factor;
    let warmup_frames = ctx.warmup_frames;
    let is_stereo = ctx.is_stereo;
    let fast_mode = ctx.fast_mode;
    let parallel = ctx.parallel;
    let saved_cb = *locked_prev_model.control_bus;
    let prev_scores = prefix_cache.current_scores();
    let star_idx = prefix_cache.star_entry_idx;
    let stem_salience = prefix_cache.compute_entmax_stem_salience(is_stereo);
    let use_master4x = oversample_factor >= 2 && sample_rate_hz <= 100_000.0;

    // 1. Full-coreset upper-strip modulated `w_ro_head[s]` regression onto frozen Arena 0 `z_head`.
    let mut cand_ro_head = cand_strips_model.clone();
    *cand_ro_head.control_bus = saved_cb;
    let tb_cfg = AfarsTierBoostConfig {
        sample_rate_hz,
        oversample_factor,
        warmup_frames,
        is_stereo,
        max_eval_frames: if fast_mode { 4_096 } else { 32_768 },
        star_max_eval_frames: 0,
        ..AfarsTierBoostConfig::default()
    };
    let ro_head_ok = solve_modulated_upper_strip_candidate(
        &mut cand_ro_head,
        &ModulatedUpperStripContext {
            locked_snapshot: locked_prev_model,
            saved_cb: &saved_cb,
            tier,
            prev_tier,
            stems,
            meta,
            cfg: &tb_cfg,
            use_master4x,
            stem_salience: &stem_salience,
        },
    );
    if ro_head_ok {
        enforce_lower_tier_lock(&mut cand_ro_head, locked_prev_model, tier);
        *cand_ro_head.control_bus = saved_cb;
        let _ = snap_tier_to_exact_wire(&mut cand_ro_head, tier);
    }

    // 2. Exclusive tier-`t` `AFARS` target slice (`tier_target_end[t-1]..tier_target_end[t]`).
    let extended_routing = extend_routing_plan_for_tier(routing, &cand_ro_head, tier);
    let prev_end = usize::from(saved_cb.hdr.num_targets);
    let slice_added_targets = extended_routing.target_ids.len().saturating_sub(prev_end);
    let cand_with_slice: Option<(SonaV5ModelF64, Vec<PerSettingSolveResult>)> =
        if !fast_mode && slice_added_targets > 0 {
            let base_for_slice = if ro_head_ok {
                &cand_ro_head
            } else {
                cand_strips_model
            };
            if let Some(merged_settings) = solve_exclusive_tier_afars_slice(
                base_for_slice,
                &saved_cb,
                &extended_routing,
                settings,
                ctx,
            ) {
                let mut m_slice = base_for_slice.clone();
                if assemble_afars_tier_slice_preserving_prefix(
                    &mut m_slice,
                    &saved_cb,
                    tier,
                    &merged_settings,
                    meta,
                    absorbed_deltas,
                )
                .is_ok()
                {
                    enforce_lower_tier_lock(&mut m_slice, locked_prev_model, tier);
                    let _ = snap_tier_to_exact_wire(&mut m_slice, tier);
                    Some((m_slice, merged_settings))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

    // 3. Cross-stem JND monotonicity gate comparing slice, ro_head, strips-only, and 0-ULP fallback.
    let prev_mean = mean_composite_score(&prev_scores, tier, is_stereo);
    let mut best_model: Option<SonaV5ModelF64> = None;
    let mut best_mean = prev_mean;
    let mut best_used_slice = false;
    let mut best_merged_settings: Option<Vec<PerSettingSolveResult>> = None;

    let mut consider = |cand: &SonaV5ModelF64,
                        used_slice: bool,
                        merged_opt: Option<&Vec<PerSettingSolveResult>>| {
        let Some(sc) = prefix_cache.eval_candidate_scores(
            cand,
            tier,
            meta,
            sample_rate_hz,
            is_stereo,
            parallel,
        ) else {
            return;
        };
        if !all_stems_monotone_and_non_regressing(&prev_scores, &sc, tier, is_stereo) {
            return;
        }
        let m_sc = mean_composite_score(&sc, tier, is_stereo);
        let star_ok = star_idx < prev_scores.len()
            && star_tier_boost_improves(&prev_scores[star_idx], &sc[star_idx], tier, is_stereo);
        let improves = star_ok || m_sc < prev_mean - (0.01 * prev_mean.abs()).clamp(1.0e-4, 0.01);
        if improves && (best_model.is_none() || m_sc < best_mean) {
            best_mean = m_sc;
            best_model = Some(cand.clone());
            best_used_slice = used_slice;
            best_merged_settings = merged_opt.cloned();
        }
    };

    if let Some((ref m_sl, ref m_set)) = cand_with_slice {
        consider(m_sl, true, Some(m_set));
    }
    if ro_head_ok {
        consider(&cand_ro_head, false, None);
    }
    let mut strips_clean = cand_strips_model.clone();
    *strips_clean.control_bus = saved_cb;
    consider(&strips_clean, false, None);

    if let Some(winner) = best_model {
        if best_used_slice && let Some(merged) = best_merged_settings {
            *routing = extended_routing;
            *settings = merged;
        }
        return Ok(UpperTierGateOutcome {
            model: winner,
            accepted_strips: true,
            accepted_afars_slice: best_used_slice,
            added_afars_targets: if best_used_slice {
                slice_added_targets
            } else {
                0
            },
            stems_checked: prev_scores.len(),
        });
    }

    // Exact `0-ULP` `W_ro,t = 0` additive pass-through fallback preserving `saved_cb` untouched.
    let mut fallback = locked_prev_model.clone();
    zero_init_additive_tier(&mut fallback, tier);
    for s in tier_new_strip_range(tier) {
        if s < SONA_V5_MAX_STRIPS {
            fallback.strips[s].w_ro_head = [[[0.0; 28]; 2]; 8];
        }
    }
    enforce_lower_tier_lock(&mut fallback, locked_prev_model, tier);
    *fallback.control_bus = saved_cb;
    snap_tier_to_exact_wire(&mut fallback, tier)?;
    Ok(UpperTierGateOutcome {
        model: fallback,
        accepted_strips: false,
        accepted_afars_slice: false,
        added_afars_targets: 0,
        stems_checked: prev_scores.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::afars::ro_head_svd::RoHeadSvdSeedReport;
    use crate::solver::eval::eval_v5_model_forward;

    #[test]
    fn test_prepare_pivot_preserving_board_0ulp_dormant_wakes_and_no_false_gdi_shift() {
        let sr = 48_000.0;
        let mut pivot = SonaV5ModelF64::new(sr);
        pivot.oversample_factor = 1;
        pivot.g_di_lr = [0.0, 0.0];
        pivot.strips[0].w_in_mid = [0.8, 0.6, 0.4, 0.2];
        pivot.strips[0].w_ro_lr[0][16] = 0.7;
        pivot.strips[0].w_ro_lr[1][16] = 0.7;
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            pivot.strips[0].stages_s[c].drive = [0.0; 4];
            pivot.strips[0].stages_s[c].lin_mix = [1.0; 4];
        }

        let mut union_m = pivot.clone();
        union_m.strips[0].w_ro_head[0][0][16] = 0.5;
        union_m.strips[0].stages_s[0].drive = [0.75; 4];
        union_m.strips[0].stages_d[0].tau_atk_inv_hz = [12.0, 40.0, 0.0, 0.0];
        union_m.strips[0].stages_d[0].tau_rel_inv_hz = [0.0, 0.0, 8.0, 24.0];
        union_m.pooled_q.post_mix = 1.0;
        union_m.pooled_q.beta_q = 4.0;
        union_m.pooled_p.phasor_freq_hz[0] = 2.0;
        union_m.pooled_p.carrier_basis_w[0] = [0.5; 4];

        let mut board_res = CircuitUnionBoardResult {
            board_model: union_m.clone(),
            board_digest: [0; 32],
            stem_profiles: Vec::new(),
            star_idx: 0,
            needs_parallel_gdi: true,
            has_active_nonlinear: true,
            has_active_dynamics: true,
            has_active_transport: false,
            has_active_quantizer: true,
            has_active_pooled_p: true,
            ro_head_report: RoHeadSvdSeedReport::default(),
        };

        let (prepared, needs_shift) = prepare_pivot_preserving_board(&pivot, &board_res);
        assert!(
            !needs_shift,
            "needs_parallel_gdi and 0-ULP dormant wakes must not force ReferencePivot origin shift"
        );
        assert_eq!(prepared.strips[0].stages_s[0].drive, [0.75; 4]);
        assert_eq!(prepared.strips[0].stages_d[0].tau_atk_inv_hz[0], 12.0);
        assert_eq!(prepared.pooled_q.post_mix, 1.0);
        assert_eq!(prepared.pooled_p.phasor_freq_hz[0], 2.0);

        let dry: Vec<f64> = (0..256).map(|i| 0.3 * ((i as f64) * 0.1).sin()).collect();
        let cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let y0 = eval_v5_model_forward(&pivot, &dry, &dry, &cfg).unwrap();
        let y1 = eval_v5_model_forward(&prepared, &dry, &dry, &cfg).unwrap();
        for i in 0..dry.len() {
            assert_eq!(y0.out_l[i].to_bits(), y1.out_l[i].to_bits());
            assert_eq!(y0.out_r[i].to_bits(), y1.out_r[i].to_bits());
        }

        // Waking dormant Op-T Quad 0 MUST set needs_shift and preserve sense_vca_params.
        pivot.temporal_route.sense_vca_params[4] = 1.25;
        board_res.has_active_transport = true;
        board_res.board_model.transport_quads[0].delay_samples = [600.0; 4];
        board_res.board_model.transport_quads[0].input_gains = [0.25; 4];
        board_res.board_model.pooled_p.crossbar_op_gains[1] = 0.5;
        board_res.board_model.temporal_route.opt_to_lr[0] = [0.25, 0.25];
        board_res.board_model.temporal_route.sense_vca_params[4] = 0.0;
        let (prepared_t, needs_shift_t) = prepare_pivot_preserving_board(&pivot, &board_res);
        assert!(needs_shift_t);
        assert_eq!(prepared_t.temporal_route.sense_vca_params[4], 1.25);
        assert_eq!(prepared_t.pooled_p.crossbar_op_gains[1], 0.5);
    }
}
