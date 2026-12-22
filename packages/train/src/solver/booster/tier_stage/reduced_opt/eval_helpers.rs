//! Forward, `VarPro` projection, and wire-snapped `STE` / `UATT` pullback helpers for
//! single-tier reduced-manifold candidate optimization (`ADR-0030`,
//! `ref[train.pipeline.backbone-trajectory-opt]`, `ref[train.pipeline.joint-qat-monotone-and-stat]`).

use crate::error::TrainError;
use crate::perceptual::loss::{UattDomainRawLoss, UattLossEvaluator, UattLossWeights};
use crate::solver::eval::{
    eval_v5_model_chunked_bptt_cached, eval_v5_model_forward_cached,
    extract_v5_basis_matrix_1x_cached,
};
use crate::solver::model::{SonaV5ModelF64, StereoTrainingPairs};
use crate::solver::varpro::{
    GnVproConfig, GnVproResult, MultiRhsProjectedEval, MultiRhsVarProContext,
    PreweightedVarProContext, ProjectedVarProEval, VarProConfig, filter_basis_by_t_reflections,
    project_readout_perceptual_gn_vpro, solve_alternating_monic_varpro,
};

use super::super::super::params::{
    KaufmanSketch4, TierParamMask, pack_tier_grads, partition_4band_kaufman_adjoints,
    unpack_tier_params,
};
use super::super::super::wire_snap::{enforce_lower_tier_lock, snap_tier_to_exact_wire};
use super::super::TierCandidateCtx;

pub(in crate::solver::booster::tier_stage) fn refresh_closed_form_readouts_with_phi(
    cand: &mut SonaV5ModelF64,
    phi: &crate::solver::varpro::SonaV5BasisMatrix,
    ctx: &TierCandidateCtx<'_>,
    vp_ctx: &PreweightedVarProContext,
    vp_cfg: &VarProConfig,
) -> Result<(), TrainError> {
    let tier = ctx.eval_cfg.tier;
    let _ = solve_alternating_monic_varpro(
        cand,
        phi,
        StereoTrainingPairs {
            in_l: ctx.dry_l,
            in_r: ctx.dry_r,
            target_l: ctx.target_l,
            target_r: ctx.target_r,
        },
        &ctx.eval_cfg,
        vp_cfg,
        false,
    )?;
    if ctx.opt_acoustic && vp_ctx.project_active_er_gains_uplo_u(cand, phi, &ctx.eval_cfg)? {
        let _ = solve_alternating_monic_varpro(
            cand,
            phi,
            StereoTrainingPairs {
                in_l: ctx.dry_l,
                in_r: ctx.dry_r,
                target_l: ctx.target_l,
                target_r: ctx.target_r,
            },
            &ctx.eval_cfg,
            vp_cfg,
            false,
        )?;
    }
    enforce_lower_tier_lock(cand, ctx.locked_base, tier);
    Ok(())
}

pub(in crate::solver::booster::tier_stage) fn refresh_closed_form_readouts(
    cand: &mut SonaV5ModelF64,
    ctx: &TierCandidateCtx<'_>,
    vp_ctx: &PreweightedVarProContext,
    vp_cfg: &VarProConfig,
) -> Result<(), TrainError> {
    let phi = extract_v5_basis_matrix_1x_cached(
        cand,
        ctx.dry_l,
        ctx.dry_r,
        &ctx.eval_cfg,
        ctx.lower_cache,
    )?;
    refresh_closed_form_readouts_with_phi(cand, &phi, ctx, vp_ctx, vp_cfg)
}

/// Refreshes unlocked readouts directly under the active `UATT` composite objective via
/// matrix-free `< 0.8 ms` perceptual [`project_readout_perceptual_gn_vpro`] (`UattScore`-gated
/// when `ctx.uatt_live` is present), waking phase-incoherent targets and preventing Phase-2
/// L2-vs-`UATT` refresh clashes.
pub(super) fn refresh_perceptual_gn_vpro_readouts(
    cand: &mut SonaV5ModelF64,
    ctx: &TierCandidateCtx<'_>,
    vp_ctx: &PreweightedVarProContext,
    vp_cfg: &VarProConfig,
    loss_eval: &mut UattLossEvaluator,
    weights: &UattLossWeights,
) -> Result<GnVproResult, TrainError> {
    let tier = ctx.eval_cfg.tier;
    let phi = extract_v5_basis_matrix_1x_cached(
        cand,
        ctx.dry_l,
        ctx.dry_r,
        &ctx.eval_cfg,
        ctx.lower_cache,
    )?;
    let psi = filter_basis_by_t_reflections(&phi, cand, &ctx.eval_cfg);
    let gn_cfg = GnVproConfig {
        mean_gamma_phase_sq: ctx.mean_gamma_phase_sq,
        unlock_from_col: vp_cfg.unlock_from_col,
        lock_g_di_zero: vp_cfg.lock_g_di_zero,
        max_steps: crate::solver::varpro::GNVPRO_MAX_STEPS,
    };
    let res = project_readout_perceptual_gn_vpro(
        cand,
        &psi,
        vp_ctx,
        loss_eval,
        weights,
        &ctx.eval_cfg,
        &gn_cfg,
        ctx.uatt_live,
    )?;
    if ctx.opt_acoustic && ctx.mean_gamma_phase_sq > 0.15 {
        let _ = vp_ctx.project_active_er_gains_uplo_u(cand, &phi, &ctx.eval_cfg)?;
    }
    enforce_lower_tier_lock(cand, ctx.locked_base, tier);
    Ok(res)
}

pub(super) fn eval_multi_rhs_vp_trial(
    template: &SonaV5ModelF64,
    ctx: &TierCandidateCtx<'_>,
    vp_ctx: &PreweightedVarProContext,
    multi_rhs: &MultiRhsVarProContext,
    mask: TierParamMask,
    x_vec: &[f64],
) -> Result<(SonaV5ModelF64, MultiRhsProjectedEval), TrainError> {
    let mut m_tmp = template.clone();
    unpack_tier_params(&mut m_tmp, mask, x_vec);
    enforce_lower_tier_lock(&mut m_tmp, ctx.locked_base, ctx.eval_cfg.tier);
    let proj = multi_rhs.project_readout_multi_rhs_cached(
        vp_ctx,
        &mut m_tmp,
        ctx.dry_l,
        ctx.dry_r,
        &ctx.eval_cfg,
        ctx.lower_cache,
    )?;
    Ok((m_tmp, proj))
}

pub(super) fn eval_multi_rhs_vp_grad(
    m_tmp: &SonaV5ModelF64,
    proj: &MultiRhsProjectedEval,
    ctx: &TierCandidateCtx<'_>,
    vp_ctx: &PreweightedVarProContext,
    multi_rhs: &MultiRhsVarProContext,
    mask: TierParamMask,
) -> Result<Vec<f64>, TrainError> {
    let grads = multi_rhs.eval_multi_rhs_bptt_grads_cached(
        vp_ctx,
        m_tmp,
        proj,
        (ctx.dry_l, ctx.dry_r),
        &ctx.eval_cfg,
        ctx.lower_cache,
    )?;
    Ok(pack_tier_grads(m_tmp, &grads, mask))
}

pub(super) fn eval_vp_trial(
    template: &SonaV5ModelF64,
    ctx: &TierCandidateCtx<'_>,
    vp_ctx: &PreweightedVarProContext,
    mask: TierParamMask,
    x_vec: &[f64],
) -> Result<(SonaV5ModelF64, ProjectedVarProEval), TrainError> {
    let mut m_tmp = template.clone();
    unpack_tier_params(&mut m_tmp, mask, x_vec);
    enforce_lower_tier_lock(&mut m_tmp, ctx.locked_base, ctx.eval_cfg.tier);
    let proj = vp_ctx.project_readout_exact_cholesky_cached(
        &mut m_tmp,
        ctx.dry_l,
        ctx.dry_r,
        &ctx.eval_cfg,
        ctx.lower_cache,
    )?;
    Ok((m_tmp, proj))
}

pub(super) fn eval_vp_grad(
    m_tmp: &SonaV5ModelF64,
    proj: &ProjectedVarProEval,
    ctx: &TierCandidateCtx<'_>,
    vp_ctx: &PreweightedVarProContext,
    mask: TierParamMask,
    gl: &mut [f64],
    gr: &mut [f64],
) -> Result<Vec<f64>, TrainError> {
    vp_ctx.compute_vp_output_adjoints(&proj.out_l, &proj.out_r, gl, gr);
    let bptt = eval_v5_model_chunked_bptt_cached(
        m_tmp,
        ctx.dry_l,
        ctx.dry_r,
        gl,
        gr,
        &ctx.eval_cfg,
        ctx.lower_cache,
    )?;
    Ok(pack_tier_grads(m_tmp, &bptt.grads, mask))
}

pub(super) fn build_4band_kaufman_vp_sketch(
    m_tmp: &SonaV5ModelF64,
    proj: &ProjectedVarProEval,
    ctx: &TierCandidateCtx<'_>,
    vp_ctx: &PreweightedVarProContext,
    mask: TierParamMask,
    dim: usize,
) -> Result<KaufmanSketch4, TrainError> {
    let n = ctx.target_l.len();
    let mut gl = vec![0.0_f64; n];
    let mut gr = vec![0.0_f64; n];
    vp_ctx.compute_vp_output_adjoints(&proj.out_l, &proj.out_r, &mut gl, &mut gr);
    let bands = partition_4band_kaufman_adjoints(
        &gl,
        &gr,
        proj.vp_loss,
        ctx.warmup,
        ctx.eval_cfg.sample_rate_hz,
        ctx.is_stereo,
    );
    let mut rows = Vec::with_capacity(bands.len());
    for (bl, br) in bands {
        let bptt = eval_v5_model_chunked_bptt_cached(
            m_tmp,
            ctx.dry_l,
            ctx.dry_r,
            &bl,
            &br,
            &ctx.eval_cfg,
            ctx.lower_cache,
        )?;
        rows.push(pack_tier_grads(m_tmp, &bptt.grads, mask));
    }
    Ok(KaufmanSketch4::from_rows(dim, rows))
}

pub(super) fn eval_uatt_fwd(
    ro_template: &SonaV5ModelF64,
    ctx: &TierCandidateCtx<'_>,
    mask: TierParamMask,
    x_vec: &[f64],
    ste_snap: bool,
) -> Result<(SonaV5ModelF64, SonaV5ModelF64, Vec<f64>, Vec<f64>), TrainError> {
    let tier = ctx.eval_cfg.tier;
    let mut m_tmp = ro_template.clone();
    unpack_tier_params(&mut m_tmp, mask, x_vec);
    enforce_lower_tier_lock(&mut m_tmp, ctx.locked_base, tier);
    let eval_m = if ste_snap {
        let mut snapped = m_tmp.clone();
        snap_tier_to_exact_wire(&mut snapped, tier)?;
        snapped
    } else {
        m_tmp.clone()
    };
    let fwd = eval_v5_model_forward_cached(
        &eval_m,
        ctx.dry_l,
        ctx.dry_r,
        &ctx.eval_cfg,
        ctx.lower_cache,
    )?;
    Ok((m_tmp, eval_m, fwd.out_l, fwd.out_r))
}

pub(super) fn eval_uatt_bptt_from_adjoints(
    m_shadow: &SonaV5ModelF64,
    eval_m: &SonaV5ModelF64,
    ctx: &TierCandidateCtx<'_>,
    mask: TierParamMask,
    gl: &[f64],
    gr: &[f64],
) -> Result<Vec<f64>, TrainError> {
    // True STE(Theta_t): evaluate reverse-mode BPTT trajectory on the exact wire-snapped `eval_m`
    // (`0-ULP` aligned with `out_lr`) and pull gradients straight through (`I`) into `m_shadow`'s
    // continuous manifold coordinates.
    let bptt = eval_v5_model_chunked_bptt_cached(
        eval_m,
        ctx.dry_l,
        ctx.dry_r,
        gl,
        gr,
        &ctx.eval_cfg,
        ctx.lower_cache,
    )?;
    Ok(pack_tier_grads(m_shadow, &bptt.grads, mask))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_uatt_grad(
    m_shadow: &SonaV5ModelF64,
    eval_m: &SonaV5ModelF64,
    out_lr: (&[f64], &[f64]),
    w_cur: &UattLossWeights,
    ctx: &TierCandidateCtx<'_>,
    mask: TierParamMask,
    loss_ev: &mut UattLossEvaluator,
    g_lr: (&mut [f64], &mut [f64]),
) -> Result<(f64, Vec<f64>, UattDomainRawLoss), TrainError> {
    let (out_l, out_r) = out_lr;
    let (gl, gr) = g_lr;
    let bd = loss_ev.eval_and_adjoint(out_l, out_r, w_cur, Some(gl), Some(gr))?;
    let grad = eval_uatt_bptt_from_adjoints(m_shadow, eval_m, ctx, mask, gl, gr)?;
    Ok((bd.total, grad, bd.raw))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;
    use dnam_vm::bin::DNBN_FLAG_SINGLE_INPUT;

    use crate::perceptual::loss::{AdaptiveDualWeights, UattLossConfig, build_dry_guide_signal};
    use crate::solver::booster::params::pack_tier_params;
    use crate::solver::booster::seeding::seed_broadband_modulatable_strip;
    use crate::solver::eval::SonaV5EvalConfig;

    use super::super::build_uatt_dual_active_mask;
    use super::*;

    #[test]
    fn test_ste_uatt_grad_evaluates_bptt_on_wire_snapped_theta_t_with_straight_through_pullback() {
        let sr = 48_000.0;
        let n = 384;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.38 * (TAU * 210.0 * t).sin() + 0.22 * (TAU * 860.0 * t).cos()
            })
            .collect();
        let target: Vec<f64> = dry.iter().map(|&x| (2.1 * x).tanh() * 0.72).collect();
        let dry_guide = build_dry_guide_signal(&dry, &dry, true);

        let mut base = SonaV5ModelF64::new(sr);
        base.oversample_factor = 1;
        base.header_flags = DNBN_FLAG_SINGLE_INPUT;
        seed_broadband_modulatable_strip(&mut base.strips[0], sr);
        base.strips[0].w_ro_lr[0][16..20].copy_from_slice(&[0.24; 4]);
        base.strips[0].w_ro_lr[1][16..20].copy_from_slice(&[0.24; 4]);
        snap_tier_to_exact_wire(&mut base, Tier::Lite).unwrap();

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Full,
            sample_rate_hz: sr,
            oversample_factor: 1,
            allow_mono_4lane: true,
            ..SonaV5EvalConfig::default()
        };
        let lower_cache =
            crate::solver::eval::LowerTierStripCache::build(&base, &dry, &dry, &eval_cfg)
                .unwrap()
                .expect("Full tier lower cache");

        let mut cand = base.clone();
        seed_broadband_modulatable_strip(&mut cand.strips[1], sr);
        // Set non-fp16-exact values so `cand` and `snap_tier_to_exact_wire(cand)` differ strictly.
        cand.strips[1].stages_l[0].log2_fc_hz[0] = 9.123_456_789;
        cand.strips[1].stages_s[0].drive[0] = 1.987_654_321;
        cand.strips[1].w_ro_lr[0][16] = 0.133_333_333;
        cand.strips[1].w_ro_lr[1][16] = 0.133_333_333;

        let ctx = TierCandidateCtx {
            locked_base: &base,
            lower_cache: Some(&lower_cache),
            dry_guide: &dry_guide,
            dry_l: &dry,
            dry_r: &dry,
            target_l: &target,
            target_r: &target,
            eval_cfg,
            uatt_live: None,
            uatt_master: None,
            er_pool: &[],
            multi_rhs_stems: &[],
            multi_rhs_locked_lower: &[],
            warmup: 32,
            is_stereo: false,
            opt_acoustic: false,
            lock_g_di_zero: false,
            lock_dynamics_dormant: false,
            lock_post_clip_tail: false,
            min_svf_k: 0.05,
            lbfgs_steps: 2,
            ste_polish_steps: 2,
            ridge_rel: 1.0e-5,
            mean_gamma_phase_sq: 0.5,
        };
        let mask = TierParamMask {
            tier: Tier::Full,
            is_stereo: false,
            opt_acoustic: false,
            opt_dynamics: true,
            min_svf_k: 0.05,
            lock_post_clip_tail: false,
        };
        let (x, _, _) = pack_tier_params(&cand, mask);
        let (m_shadow, eval_m, ol, or) = eval_uatt_fwd(&cand, &ctx, mask, &x, true).unwrap();
        assert_ne!(
            m_shadow.strips[1].stages_s[0].drive[0].to_bits(),
            eval_m.strips[1].stages_s[0].drive[0].to_bits(),
        );

        let mut loss_ev = UattLossEvaluator::new(
            &dry_guide,
            &target,
            &target,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup: 32,
                is_stereo: false,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let w =
            AdaptiveDualWeights::new(Tier::Full, build_uatt_dual_active_mask(true, false, n - 32))
                .to_uatt_weights();
        let mut gl = vec![0.0_f64; n];
        let mut gr = vec![0.0_f64; n];
        let (loss_ste, grad_ste, _) = eval_uatt_grad(
            &m_shadow,
            &eval_m,
            (&ol, &or),
            &w,
            &ctx,
            mask,
            &mut loss_ev,
            (&mut gl, &mut gr),
        )
        .unwrap();

        let mut gl_ref = vec![0.0_f64; n];
        let mut gr_ref = vec![0.0_f64; n];
        let bd_ref = loss_ev
            .eval_and_adjoint(&ol, &or, &w, Some(&mut gl_ref), Some(&mut gr_ref))
            .unwrap();
        let bptt_snapped = eval_v5_model_chunked_bptt_cached(
            &eval_m,
            &dry,
            &dry,
            &gl_ref,
            &gr_ref,
            &eval_cfg,
            Some(&lower_cache),
        )
        .unwrap();
        let expected_grad = pack_tier_grads(&m_shadow, &bptt_snapped.grads, mask);
        assert_eq!(loss_ste.to_bits(), bd_ref.total.to_bits());
        for (g, ge) in grad_ste.iter().zip(expected_grad.iter()) {
            assert_eq!(g.to_bits(), ge.to_bits());
        }
    }
}
