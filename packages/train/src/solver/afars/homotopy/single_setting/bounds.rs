//! Target trust-region bounds, `PiSSA-DoRA` Head-`0` radial-lock detection, and Wave-2
//! tangent-seeded parallel batch execution for `Subspace-LM` single-setting solves (`ADR-0030`,
//! `REQ-4.3`).

use dnam_kernels::{
    MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_W_P, MAX_LTV_OCT_WEIGHT, MAX_LTV_TPT_K_BASE,
    MAX_LTV_TPT_W_K, MAX_SHAPE_S_G_EVEN, OP_N_PRE_MAX_BETA_Q, OP_N_PRE_V4_MAX_ZOH_HOLD_DEPTH,
    SONA_V5_FEATURES_PER_STRIP,
};
use dnam_vm::bin::{
    AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind, OpTQuadParam,
    PooledQParam, ReflTapParam, StripDParam, StripLParam, StripSParam,
};

use crate::error::TrainError;
use crate::perceptual::loss::{UattLossEvaluator, UattLossWeights};
use crate::runner::parallel::deterministic_map_ordered;
use crate::solver::eval::{
    SonaV5CarryState, SonaV5EvalConfig, SonaV5ForwardOutput, eval_v5_model_forward_carrying_state,
};
use crate::solver::model::SonaV5ModelF64;

use super::super::super::ctrl_latch::AppliedAfarsModelF64;
use super::super::mst::controls_differing_from_pose;
use super::super::pure_gain_gauge::{
    OneDimAxisCurve, add_slot31_offset_to_result, demodulate_targets_by_slot31, eval_pure_gain_sum,
    has_nonzero_pure_gain, strip_factored_pure_controls, subtract_slot31_offset_from_pred,
};
use super::super::subspace_lm::{
    ObservableSubspaceBasis, SubspaceLmSolveOptions, extract_wave1_curve_tangent,
};
use super::super::wave_dispatch::{HomotopyWaveCtx, StationaryConsensusJob};
use super::super::z_head_varpro::{RADIAL_GATE_LOCK_DB, polish_strip_l_log2_fc_for_master4x};
use super::super::{PerSettingSolveResult, expand_subset_result, routed_slots_for_moved};
use super::solve_single_setting_with_options;

/// Returns physical trust-region delta bounds `(min_delta, max_delta)` for one [`AfarsTargetKind`].
#[must_use]
pub fn afars_target_trust_bounds(kind: AfarsTargetKind) -> (f64, f64) {
    match kind {
        AfarsTargetKind::StripL { param, .. } => match param {
            StripLParam::Log2Fc => (-3.5, 3.5),
            StripLParam::K => (
                -f64::from(MAX_LTV_TPT_K_BASE),
                f64::from(MAX_LTV_TPT_K_BASE),
            ),
            StripLParam::CLp | StripLParam::CBp | StripLParam::CU => (-8.0, 8.0),
            StripLParam::EnvWG | StripLParam::PWG => (
                -f64::from(MAX_LTV_OCT_WEIGHT),
                f64::from(MAX_LTV_OCT_WEIGHT),
            ),
            StripLParam::EnvWK => (-f64::from(MAX_LTV_TPT_W_K), f64::from(MAX_LTV_TPT_W_K)),
        },
        AfarsTargetKind::StripS { param, .. } => match param {
            StripSParam::Log2Drive => (-3.0, 3.0),
            StripSParam::GEven => (
                -f64::from(MAX_SHAPE_S_G_EVEN),
                f64::from(MAX_SHAPE_S_G_EVEN),
            ),
            StripSParam::WfMix | StripSParam::LinMix => (-1.0, 1.0),
        },
        AfarsTargetKind::StripD { param, .. } => match param {
            StripDParam::Log2TauAtk | StripDParam::Log2TauRel => (-3.5, 3.5),
            StripDParam::VcaThreshold | StripDParam::VcaBMakeup => (-6.0, 6.0),
            StripDParam::VcaSlope => (-3.5, 3.5),
            StripDParam::BDyn => (-f64::from(MAX_DYN_D_B_DYN), f64::from(MAX_DYN_D_B_DYN)),
            StripDParam::WP => (-f64::from(MAX_DYN_D_W_P), f64::from(MAX_DYN_D_W_P)),
            StripDParam::BetaSigned | StripDParam::BetaRect => {
                (-f64::from(MAX_DYN_D_BETA), f64::from(MAX_DYN_D_BETA))
            }
            StripDParam::StereoLink => (-1.0, 1.0),
        },
        AfarsTargetKind::StripLog2Gain { .. }
        | AfarsTargetKind::GlobalReflGainMod
        | AfarsTargetKind::ReflBankGain { .. }
        | AfarsTargetKind::Slot31 { .. }
        | AfarsTargetKind::PooledPPhasorRateOct
        | AfarsTargetKind::D0SenseVcaLogBias => (-3.0, 3.0),
        AfarsTargetKind::OpTQuad { param, .. } => match param {
            OpTQuadParam::DelayOct | OpTQuadParam::InputGainOct | OpTQuadParam::LfoDepthOct => {
                (-2.5, 2.5)
            }
            OpTQuadParam::DelaySamp => (-512.0, 512.0),
            OpTQuadParam::GLoop | OpTQuadParam::FbPsi | OpTQuadParam::AllpassG => (-0.95, 0.95),
            OpTQuadParam::WetScale => (-2.0, 2.0),
            OpTQuadParam::DampPole => (-0.95, 0.95),
            OpTQuadParam::FreezeMix => (-1.0, 1.0),
            OpTQuadParam::LfoRateHz => (-8.0, 8.0),
            OpTQuadParam::WindowDepth => (-0.5, 0.5),
            OpTQuadParam::RampRateHz | OpTQuadParam::RampSpanOct => (-4.0, 4.0),
            OpTQuadParam::MTap(_) => (-2.0, 2.0),
        },
        AfarsTargetKind::PooledQ { param } => match param {
            PooledQParam::GammaBc => (-2.0, 2.0),
            PooledQParam::ZohHoldDepth => (
                -f64::from(OP_N_PRE_V4_MAX_ZOH_HOLD_DEPTH),
                f64::from(OP_N_PRE_V4_MAX_ZOH_HOLD_DEPTH),
            ),
            PooledQParam::BetaQ => (
                -f64::from(OP_N_PRE_MAX_BETA_Q),
                f64::from(OP_N_PRE_MAX_BETA_Q),
            ),
        },
        AfarsTargetKind::GDi { .. } => (-4.0, 4.0),
        AfarsTargetKind::ReflTap { param, .. } => match param {
            ReflTapParam::GainL | ReflTapParam::GainR => (-2.0, 2.0),
            ReflTapParam::DampLog2Fc => (-3.0, 3.0),
        },
        AfarsTargetKind::LfoRateDelta { .. } => (-8.0, 8.0),
        AfarsTargetKind::LfoSkewDelta { .. } => (-1.0, 1.0),
        AfarsTargetKind::DynGateCh { .. } => (-2.0, 2.0),
        AfarsTargetKind::GlobalHighwayIntertier
        | AfarsTargetKind::GlobalHighwayVtReturn
        | AfarsTargetKind::StripHighwayIntertier { .. }
        | AfarsTargetKind::StripHighwayVtReturn { .. } => (-2.5, 2.5),
    }
}

pub(super) fn stereo_rms(l: &[f64], r: &[f64], is_stereo: bool) -> f64 {
    let n = l.len().min(r.len());
    if n == 0 {
        return 0.0;
    }
    let e: f64 = l[..n]
        .iter()
        .zip(&r[..n])
        .map(|(&a, &b)| {
            if is_stereo {
                0.5 * (a * a + b * b)
            } else {
                a * a
            }
        })
        .sum();
    (e / (n as f64)).sqrt()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn should_lock_dora_head0(
    board_model: &SonaV5ModelF64,
    base_eval_cfg: &SonaV5EvalConfig,
    target_kinds: &[AfarsTargetKind],
    dry_l: &[f64],
    dry_r: &[f64],
    tgt_rms: f64,
    warmup: usize,
    is_stereo: bool,
) -> bool {
    let has_scalar_gain = target_kinds.iter().any(|k| {
        matches!(
            k,
            AfarsTargetKind::Slot31 { .. } | AfarsTargetKind::StripLog2Gain { strip: 0 }
        )
    });
    if !has_scalar_gain {
        return false;
    }
    let st0 = &board_model.strips[0];
    let (mut dot, mut nb, mut nh) = (0.0_f64, 0.0_f64, 0.0_f64);
    for ch in 0..2 {
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            let b = st0.w_ro_lr[ch][f];
            let h = st0.w_ro_head[0][ch][f];
            dot += b * h;
            nb += b * b;
            nh += h * h;
        }
    }
    if nb <= 1.0e-12 || nh <= 1.0e-12 || dot / (nb * nh).sqrt() < 0.99 {
        return false;
    }
    let n = dry_l.len().min(dry_r.len());
    let w = warmup.min(n.saturating_sub(64));
    let Ok((fp, _)) = eval_v5_model_forward_carrying_state(
        board_model,
        &dry_l[..n],
        &dry_r[..n],
        base_eval_cfg,
        None,
    ) else {
        return false;
    };
    let pivot_rms = stereo_rms(&fp.out_l[w..n], &fp.out_r[w..n], is_stereo);
    if !pivot_rms.is_finite() || pivot_rms <= 1.0e-9 || tgt_rms <= 1.0e-12 {
        return false;
    }
    20.0 * (tgt_rms / pivot_rms).log10() >= RADIAL_GATE_LOCK_DB
}

pub(super) fn pack_subspace_grad(
    basis: &ObservableSubspaceBasis,
    g_theta: &[f64],
    g_z: &[f64; AFARS_Z_HEAD_DIM],
    z_indices: &[usize],
) -> Vec<f64> {
    let mut out = Vec::with_capacity(basis.rank() + z_indices.len());
    out.extend(basis.project_vector(g_theta));
    for &zk in z_indices {
        out.push(g_z[zk]);
    }
    out
}

/// Executes Wave-2/3 multi-control stationary stems deterministically in parallel while seeding
/// each `Subspace-LM` basis `U_r` with solved Wave-1 1D sweep tangents and projecting each pose's
/// provisional Level-1/2 Helmert-ANOVA prior strictly onto `(I - U_r U_r^T)` (`ADR-0030`,
/// `REQ-4.3`).
pub(in super::super) fn solve_stationary_batch_with_wave1_tangents(
    wctx: &HomotopyWaveCtx<'_>,
    jobs: &[StationaryConsensusJob],
    wave1_axis_curves: &[OneDimAxisCurve],
) -> Result<Vec<(usize, PerSettingSolveResult)>, TrainError> {
    let n_coords = wctx.routing.target_ids.len().min(AFARS_MAX_TARGETS);
    let wave1_tangents: Vec<Vec<f64>> = wave1_axis_curves
        .iter()
        .filter_map(|c| extract_wave1_curve_tangent(&c.pts, n_coords))
        .collect();
    deterministic_map_ordered(jobs.len(), wctx.cfg.pool_cfg, |pos| {
        let job = &jobs[pos];
        let idx = job.stem_idx;
        let s = &wctx.stems[idx];
        let raw_moved = controls_differing_from_pose(
            &s.switch_opts,
            &s.u_norm,
            wctx.pivot_sw,
            wctx.pivot_u,
            wctx.meta,
        );
        let g_pure = eval_pure_gain_sum(wctx.pure_gain_curves, &s.u_norm, None);
        let use_demod = has_nonzero_pure_gain(g_pure);
        let moved = if use_demod {
            strip_factored_pure_controls(&raw_moved, wctx.pure_gain_curves, wctx.routing)
        } else {
            raw_moved
        };
        let mut adj_pred = job.pred_th.clone();
        let mut adj_prior = job.theta_prior.clone();
        if use_demod {
            subtract_slot31_offset_from_pred(
                &mut adj_pred,
                g_pure,
                &wctx.routing.target_kinds[..n_coords],
            );
            if let Some(ref mut pr) = adj_prior {
                subtract_slot31_offset_from_pred(
                    pr,
                    g_pure,
                    &wctx.routing.target_kinds[..n_coords],
                );
            }
        }
        let slots = routed_slots_for_moved(wctx.routing, &moved, &adj_pred, n_coords);
        let sub_ids: Vec<AfarsTargetId> =
            slots.iter().map(|&i| wctx.routing.target_ids[i]).collect();
        let sub_kinds: Vec<_> = slots
            .iter()
            .map(|&i| wctx.routing.target_kinds[i])
            .collect();
        let sub_pred: Vec<f64> = slots.iter().map(|&i| adj_pred[i]).collect();
        let sub_prior: Option<Vec<f64>> = adj_prior.as_ref().map(|pr| {
            slots
                .iter()
                .map(|&i| pr.get(i).copied().unwrap_or(0.0))
                .collect()
        });
        let sub_tangents: Vec<Vec<f64>> = wave1_tangents
            .iter()
            .map(|t| slots.iter().map(|&i| t[i]).collect())
            .collect();
        let lm_opts = SubspaceLmSolveOptions {
            sweep_tangents: &sub_tangents,
            theta_prior: sub_prior.as_deref(),
            lambda_nullspace: job.lambda_nullspace,
            num_controls_hint: Some(wctx.meta.num_controls),
            ..SubspaceLmSolveOptions::default()
        };
        let (res, _) = if use_demod {
            let (dl, dr) = demodulate_targets_by_slot31(s.target_l, s.target_r, g_pure);
            let mut demod_stem = *s;
            demod_stem.target_l = &dl;
            demod_stem.target_r = &dr;
            solve_single_setting_with_options(
                wctx.board_model,
                &demod_stem,
                &sub_ids,
                &sub_kinds,
                &sub_pred,
                &job.pred_z,
                None,
                job.is_sw,
                wctx.cfg,
                &lm_opts,
            )?
        } else {
            solve_single_setting_with_options(
                wctx.board_model,
                s,
                &sub_ids,
                &sub_kinds,
                &sub_pred,
                &job.pred_z,
                None,
                job.is_sw,
                wctx.cfg,
                &lm_opts,
            )?
        };
        let mut expanded = expand_subset_result(res, &slots, &wctx.routing.target_ids[..n_coords]);
        if use_demod {
            add_slot31_offset_to_result(
                &mut expanded,
                g_pure,
                &wctx.routing.target_kinds[..n_coords],
                true,
            );
        }
        Ok((idx, expanded))
    })
}

/// Computes the Euclidean norm of the orthogonal `(I - U_r U_r^T)` drift of `cand - anchor`.
#[must_use]
pub(super) fn nullspace_drift_norm(
    basis: &ObservableSubspaceBasis,
    anchor: &[f64],
    cand: &[f64],
) -> f64 {
    let d_anc: Vec<f64> = cand.iter().zip(anchor).map(|(&a, &b)| a - b).collect();
    basis
        .project_nullspace(&d_anc)
        .iter()
        .map(|&v| v * v)
        .sum::<f64>()
        .sqrt()
}

/// Applies analytical `Live 2x <-> Master 4x` cutoff pre-warp to `theta` on a single-window solve
/// while enforcing `nullspace_drift_norm <= null_tol`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_polish_dual_mode_single_setting(
    board_model: &SonaV5ModelF64,
    base_eval_cfg: &SonaV5EvalConfig,
    basis: &ObservableSubspaceBasis,
    anchor: &[f64],
    target_kinds: &[AfarsTargetKind],
    trust_bounds: &[(f64, f64)],
    dry_l: &[f64],
    dry_r: &[f64],
    carry_in: Option<&SonaV5CarryState>,
    uatt_eval: &mut UattLossEvaluator,
    uatt_weights: &UattLossWeights,
    null_tol: f64,
    theta: &mut Vec<f64>,
    z_head: &[f64; AFARS_Z_HEAD_DIM],
) -> Option<(
    AppliedAfarsModelF64,
    f64,
    SonaV5ForwardOutput,
    SonaV5CarryState,
)> {
    let mut pol_theta = theta.clone();
    let (pol_app, pol_live) = polish_strip_l_log2_fc_for_master4x(
        board_model,
        base_eval_cfg,
        target_kinds,
        trust_bounds,
        &mut pol_theta,
        z_head,
        dry_l,
        dry_r,
        carry_in,
        uatt_eval,
        uatt_weights,
    )?;
    if nullspace_drift_norm(basis, anchor, &pol_theta) > null_tol {
        return None;
    }
    let (pf, pc) = eval_v5_model_forward_carrying_state(
        &pol_app.model,
        dry_l,
        dry_r,
        &pol_app.eval_cfg,
        carry_in,
    )
    .ok()?;
    *theta = pol_theta;
    Some((pol_app, pol_live, pf, pc))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_afars_target_trust_bounds_all_variants_and_rms_guards() {
        let all_kinds = [
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: StripLParam::Log2Fc,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: StripLParam::K,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: StripLParam::CLp,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: StripLParam::EnvWG,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: StripLParam::EnvWK,
            },
            AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::Log2Drive,
            },
            AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::GEven,
            },
            AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::WfMix,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::Log2TauAtk,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::VcaThreshold,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::VcaSlope,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::BDyn,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::WP,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::BetaSigned,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::StereoLink,
            },
            AfarsTargetKind::Slot31 { ch: 0 },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DelayOct,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DelaySamp,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::GLoop,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::WetScale,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DampPole,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::FreezeMix,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::LfoRateHz,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::WindowDepth,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::RampRateHz,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::MTap(0),
            },
            AfarsTargetKind::PooledQ {
                param: PooledQParam::GammaBc,
            },
            AfarsTargetKind::PooledQ {
                param: PooledQParam::ZohHoldDepth,
            },
            AfarsTargetKind::PooledQ {
                param: PooledQParam::BetaQ,
            },
            AfarsTargetKind::GDi { ch: 0 },
            AfarsTargetKind::ReflTap {
                bank: 0,
                tap: 0,
                param: ReflTapParam::GainL,
            },
            AfarsTargetKind::ReflTap {
                bank: 0,
                tap: 0,
                param: ReflTapParam::DampLog2Fc,
            },
            AfarsTargetKind::LfoRateDelta { lfo: 0 },
            AfarsTargetKind::LfoSkewDelta { lfo: 0 },
            AfarsTargetKind::DynGateCh { ch: 0 },
            AfarsTargetKind::StripHighwayVtReturn { strip: 0 },
        ];
        for kind in all_kinds {
            let (lo, hi) = afars_target_trust_bounds(kind);
            assert!(lo < 0.0 && hi > 0.0 && lo.is_finite() && hi.is_finite());
        }
        assert_eq!(stereo_rms(&[], &[], false), 0.0);
        assert!(stereo_rms(&[1.0, -1.0], &[0.0, 0.0], true) > 0.0);
        let board = SonaV5ModelF64::new(48_000.0);
        assert!(!should_lock_dora_head0(
            &board,
            &SonaV5EvalConfig::default(),
            &[],
            &[0.1; 16],
            &[0.1; 16],
            0.0,
            0,
            false
        ));
    }
}
