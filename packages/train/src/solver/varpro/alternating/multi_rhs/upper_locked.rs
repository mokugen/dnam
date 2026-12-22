//! Upper-tier (`Full`/`Pro`/`Ultra`) per-stem locked-lower-output helpers for
//! [`MultiRhsVarProContext`], subtracting each auxiliary stem's own frozen wire-evaluated
//! lower-tier trajectory `y_hat_k^{(<t)}` (`ADR-0030`, `REQ-5.6`).

use crate::error::TrainError;
use crate::solver::eval::chunked::tier_strip_range_by_idx;
use crate::solver::eval::lower_cache::{
    MultiRhsBpttStem, eval_v5_model_chunked_bptt_multi_rhs_cached,
};
use crate::solver::eval::{LowerTierStripCache, SonaV5EvalConfig, SonaV5EvalGrads};
use crate::solver::model::SonaV5ModelF64;
use crate::solver::varpro::basis::SonaV5BasisMatrix;

use super::super::fast_proj::{PreweightedVarProContext, apply_unclamped_readout_weights};
use super::{
    MAX_MULTI_RHS_AUX_STEMS, MULTI_RHS_AUX_TOTAL_WEIGHT, MULTI_RHS_PIVOT_WEIGHT, MultiRhsAuxStem,
    MultiRhsProjectedEval, MultiRhsVarProContext, compute_vp_adjoints_for_target,
};

/// Pre-weighted auxiliary stem buffers returned by [`build_multi_rhs_aux_buffers`].
pub(super) struct BuiltAuxBuffers {
    pub aux_yw_l: Vec<Vec<f64>>,
    pub aux_yw_r: Vec<Vec<f64>>,
    pub aux_locked_out_lr: Vec<Option<(Vec<f64>, Vec<f64>)>>,
    pub aux_res_yw_lr: Vec<Option<(Vec<f64>, Vec<f64>)>>,
    pub aux_weights: Vec<f64>,
    pub pivot_weight: f64,
}

/// Pre-weights up to `MAX_MULTI_RHS_AUX_STEMS` (`3`) auxiliary stems (and optional per-stem
/// frozen lower-tier outputs `y_hat_k^{(<t)}`) using `base`'s `(erb_filter, sqrt_zone)`.
pub(super) fn build_multi_rhs_aux_buffers(
    base: &PreweightedVarProContext,
    aux_stems: &[MultiRhsAuxStem],
    locked_lower_out_lr: &[Option<(Vec<f64>, Vec<f64>)>],
) -> BuiltAuxBuffers {
    let n = base.num_frames;
    let w_start = base.warmup_frames.min(n);
    let pivot_e: f64 = (w_start..n)
        .map(|i| base.yw_l[i] * base.yw_l[i] + base.yw_r[i] * base.yw_r[i])
        .sum::<f64>()
        .max(1.0e-12);

    let mut aux_yw_l = Vec::new();
    let mut aux_yw_r = Vec::new();
    let mut aux_locked_out_lr = Vec::new();
    let mut aux_res_yw_lr = Vec::new();
    let mut raw_scales = Vec::new();

    for (idx, stem) in aux_stems.iter().take(MAX_MULTI_RHS_AUX_STEMS).enumerate() {
        if stem.target_l.len() < n || stem.target_r.len() < n {
            continue;
        }
        let mut ywl = vec![0.0_f64; n];
        let mut ywr = vec![0.0_f64; n];
        base.erb_filter
            .apply_pair(&stem.target_l[..n], &stem.target_r[..n], &mut ywl, &mut ywr);
        ywl[..w_start].fill(0.0);
        ywr[..w_start].fill(0.0);
        let mut e_k = 0.0_f64;
        for i in w_start..n {
            let sw = base.sqrt_zone[i];
            ywl[i] *= sw;
            ywr[i] *= sw;
            e_k += ywl[i] * ywl[i] + ywr[i] * ywr[i];
        }
        if !e_k.is_finite() || e_k <= 1.0e-12 * pivot_e {
            continue;
        }
        let energy_scale = (pivot_e / e_k).clamp(0.1, 10.0);
        let (locked_opt, res_opt) = match locked_lower_out_lr.get(idx).and_then(Option::as_ref) {
            Some((lo_l, lo_r)) if lo_l.len() >= n && lo_r.len() >= n => {
                let res_yw = preweight_residual_pair(
                    base,
                    &stem.target_l[..n],
                    &stem.target_r[..n],
                    &lo_l[..n],
                    &lo_r[..n],
                );
                (Some((lo_l[..n].to_vec(), lo_r[..n].to_vec())), Some(res_yw))
            }
            _ => (None, None),
        };
        aux_yw_l.push(ywl);
        aux_yw_r.push(ywr);
        aux_locked_out_lr.push(locked_opt);
        aux_res_yw_lr.push(res_opt);
        raw_scales.push(energy_scale);
    }

    let k_aux = aux_yw_l.len();
    let (pivot_weight, aux_weights) = if k_aux == 0 {
        (1.0, Vec::new())
    } else {
        let share = MULTI_RHS_AUX_TOTAL_WEIGHT / (k_aux as f64);
        let ws = raw_scales.into_iter().map(|s| share * s).collect();
        (MULTI_RHS_PIVOT_WEIGHT, ws)
    };

    BuiltAuxBuffers {
        aux_yw_l,
        aux_yw_r,
        aux_locked_out_lr,
        aux_res_yw_lr,
        aux_weights,
        pivot_weight,
    }
}

/// Pre-weights `(target_l - lo_l, target_r - lo_r)` using `base`'s `(erb_filter, sqrt_zone)` so
/// each upper-tier auxiliary stem fits `Delta y_t` against its own control-modulated lower-tier
/// residual rather than the pivot's.
pub(super) fn preweight_residual_pair(
    base: &PreweightedVarProContext,
    target_l: &[f64],
    target_r: &[f64],
    lo_l: &[f64],
    lo_r: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = base
        .num_frames
        .min(target_l.len())
        .min(target_r.len())
        .min(lo_l.len())
        .min(lo_r.len());
    let w_start = base.warmup_frames.min(n);
    let mut res_l = vec![0.0_f64; n];
    let mut res_r = vec![0.0_f64; n];
    for i in 0..n {
        res_l[i] = target_l[i] - lo_l[i];
        res_r[i] = target_r[i] - lo_r[i];
    }
    let mut ywl = vec![0.0_f64; n];
    let mut ywr = vec![0.0_f64; n];
    base.erb_filter
        .apply_pair(&res_l, &res_r, &mut ywl, &mut ywr);
    ywl[..w_start].fill(0.0);
    ywr[..w_start].fill(0.0);
    for i in w_start..n {
        let sw = base.sqrt_zone[i];
        ywl[i] *= sw;
        ywr[i] *= sw;
    }
    (ywl, ywr)
}

/// Reconstructs `lo + psi[:, start_col..dim] * w_free` for one upper-tier auxiliary stem with a
/// frozen lower-tier trajectory `lo = (lo_l, lo_r)`.
pub(super) fn reconstruct_locked_lower_plus_free(
    psi: &SonaV5BasisMatrix,
    start_col: usize,
    w_free_l: &[f64],
    w_free_r: &[f64],
    lo_l: &[f64],
    lo_r: &[f64],
    stereo_out: bool,
) -> (Vec<f64>, Vec<f64>) {
    let n = psi.num_frames.min(lo_l.len()).min(lo_r.len());
    let mut ol = lo_l[..n].to_vec();
    let mut or = lo_r[..n].to_vec();
    let free_dim = w_free_l.len().min(w_free_r.len());
    for (local, (&wl, &wr)) in w_free_l.iter().zip(w_free_r).enumerate().take(free_dim) {
        let c = start_col + local;
        if c >= psi.dim {
            break;
        }
        let cl = psi.col_l(c);
        let cr = psi.col_r(c);
        if stereo_out {
            for i in 0..n {
                ol[i] += wl * cl[i];
                or[i] += wr * cr[i];
            }
        } else {
            for i in 0..n {
                let d = 0.5 * (wl * cl[i] + wr * cr[i]);
                ol[i] += d;
                or[i] += d;
            }
        }
    }
    (ol, or)
}

/// Attempts the exact single-pass `K`-stem cached Multi-RHS BPTT path (`4x` fewer strip forward &
/// reverse passes on `Full..Ultra`), returning `Ok(None)` when a post-tank nonlinearity or active
/// `Op-T` quad requires the per-stem fallback loop.
pub(super) fn try_eval_multi_rhs_bptt_single_pass(
    ctx: &MultiRhsVarProContext,
    base: &PreweightedVarProContext,
    model_pivot: &SonaV5ModelF64,
    proj: &MultiRhsProjectedEval,
    dry_lr: (&[f64], &[f64]),
    eval_cfg: &SonaV5EvalConfig,
    cache: &LowerTierStripCache,
) -> Result<Option<SonaV5EvalGrads>, TrainError> {
    if proj.aux_w_lr.is_empty() {
        return Ok(None);
    }
    let (dry_l, dry_r) = dry_lr;
    let n = base.num_frames.min(dry_l.len()).min(dry_r.len());
    let start_col = base.unlock_from_col;
    let rng = tier_strip_range_by_idx(eval_cfg.tier.index());
    let mut adj_bufs: Vec<(Vec<f64>, Vec<f64>)> = Vec::with_capacity(1 + proj.aux_w_lr.len());
    let mut w_ro_all: Vec<Vec<[[f64; 28]; 2]>> = Vec::with_capacity(1 + proj.aux_w_lr.len());

    let (mut gl0, mut gr0) = (vec![0.0_f64; n], vec![0.0_f64; n]);
    compute_vp_adjoints_for_target(
        base,
        &proj.pivot.out_l,
        &proj.pivot.out_r,
        &base.yw_l,
        &base.yw_r,
        ctx.pivot_weight,
        &mut gl0,
        &mut gr0,
    );
    adj_bufs.push((gl0, gr0));
    w_ro_all.push(rng.clone().map(|s| model_pivot.strips[s].w_ro_lr).collect());

    for (k, ((wlk, wrk), (olk, ork))) in proj.aux_w_lr.iter().zip(&proj.aux_out_lr).enumerate() {
        let wk = ctx.aux_weights[k];
        if wk <= 0.0 {
            continue;
        }
        let (mut glk, mut grk) = (vec![0.0_f64; n], vec![0.0_f64; n]);
        compute_vp_adjoints_for_target(
            base,
            olk,
            ork,
            &ctx.aux_yw_l[k],
            &ctx.aux_yw_r[k],
            wk,
            &mut glk,
            &mut grk,
        );
        let mut m_k = model_pivot.clone();
        apply_unclamped_readout_weights(&mut m_k, eval_cfg.tier, wlk, wrk, start_col);
        adj_bufs.push((glk, grk));
        w_ro_all.push(rng.clone().map(|s| m_k.strips[s].w_ro_lr).collect());
    }

    let stems: Vec<MultiRhsBpttStem<'_>> = adj_bufs
        .iter()
        .zip(w_ro_all)
        .map(|((gl, gr), w_ro_per_strip)| MultiRhsBpttStem {
            w_ro_per_strip,
            adj_out_l: gl,
            adj_out_r: gr,
        })
        .collect();
    eval_v5_model_chunked_bptt_multi_rhs_cached(
        model_pivot,
        &dry_l[..n],
        &dry_r[..n],
        &stems,
        eval_cfg,
        cache,
    )
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;
    use dnam_vm::bin::DNBN_FLAG_SINGLE_INPUT;

    use super::super::{MultiRhsAuxStem, MultiRhsVarProContext};
    use crate::solver::booster::{set_strip_unity_passthrough, snap_tier_to_exact_wire};
    use crate::solver::eval::{LowerTierStripCache, SonaV5EvalConfig};
    use crate::solver::model::{SonaV5ModelF64, StereoTrainingPairs};
    use crate::solver::varpro::{PreweightedVarProContext, tier_basis_dim};

    #[test]
    fn test_upper_tier_multi_rhs_locked_lower_matches_central_fd_below_1e6() {
        let sr = 48_000.0;
        let n = 384;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.35 * (TAU * 220.0 * t).sin() + 0.25 * (TAU * 980.0 * t).cos()
            })
            .collect();
        let in_r = in_l.clone();

        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 1;
        model.header_flags = DNBN_FLAG_SINGLE_INPUT;
        set_strip_unity_passthrough(&mut model.strips[0]);
        model.strips[0].w_ro_lr[0][16] = 0.45;
        model.strips[0].w_ro_lr[1][16] = 0.45;
        snap_tier_to_exact_wire(&mut model, Tier::Lite).unwrap();

        set_strip_unity_passthrough(&mut model.strips[1]);
        model.strips[1].stages_l[0].log2_fc_hz = [9.2, 10.1, 11.0, 12.1];
        model.strips[1].stages_s[0].drive = [1.8, 2.2, 1.5, 2.6];
        model.strips[1].stages_s[0].lin_mix = [0.2; 4];

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Full,
            sample_rate_hz: sr,
            oversample_factor: 1,
            allow_mono_4lane: true,
            ..SonaV5EvalConfig::default()
        };
        let lower_cache = LowerTierStripCache::build(&model, &in_l, &in_r, &eval_cfg)
            .unwrap()
            .expect("Full lower cache");

        let tgt0: Vec<f64> = in_l.iter().map(|&x| (2.2 * x).tanh() * 0.65).collect();
        let tgt1: Vec<f64> = in_l.iter().map(|&x| (4.5 * x).tanh() * 0.55).collect();
        // Distinct stem-1 frozen lower-tier trajectory (e.g., modulated Arena 0 Lite output).
        let lo1: Vec<f64> = in_l.iter().map(|&x| (1.6 * x).tanh() * 0.40).collect();

        let unlock_col = tier_basis_dim(Tier::Lite);
        let mut vp_ctx = PreweightedVarProContext::build(
            StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt0,
                target_r: &tgt0,
            },
            sr,
            32,
            1.0e-5,
            0.95,
            unlock_col,
        )
        .unwrap();
        vp_ctx
            .freeze_equivariant_column_ridge_for_model(
                &model,
                &in_l,
                &in_r,
                &eval_cfg,
                Some(&lower_cache),
            )
            .unwrap();

        let aux = vec![MultiRhsAuxStem {
            target_l: tgt1,
            target_r: in_l.iter().map(|&x| (4.5 * x).tanh() * 0.55).collect(),
        }];
        let locked = vec![Some((lo1.clone(), lo1))];
        let mr = MultiRhsVarProContext::build_with_locked_lower(&vp_ctx, &aux, &locked);

        let mut m0 = model.clone();
        let proj = mr
            .project_readout_multi_rhs_cached(
                &vp_ctx,
                &mut m0,
                &in_l,
                &in_r,
                &eval_cfg,
                Some(&lower_cache),
            )
            .unwrap();
        let grads = mr
            .eval_multi_rhs_bptt_grads_cached(
                &vp_ctx,
                &m0,
                &proj,
                (&in_l, &in_r),
                &eval_cfg,
                Some(&lower_cache),
            )
            .unwrap();

        let eps = 3.0e-6_f64;
        for (name, ana, mutate) in [
            (
                "Strip1.L0.log2_fc[0]",
                grads.strips[1].stages_l[0].log2_fc_hz[0],
                (|m: &mut SonaV5ModelF64, d: f64| m.strips[1].stages_l[0].log2_fc_hz[0] += d)
                    as fn(&mut SonaV5ModelF64, f64),
            ),
            (
                "Strip1.S0.drive[0]",
                grads.strips[1].stages_s[0].drive[0],
                |m, d| m.strips[1].stages_s[0].drive[0] += d,
            ),
        ] {
            let mut mp = m0.clone();
            let mut mm = m0.clone();
            mutate(&mut mp, eps);
            mutate(&mut mm, -eps);
            let lp = mr
                .project_readout_multi_rhs_cached(
                    &vp_ctx,
                    &mut mp,
                    &in_l,
                    &in_r,
                    &eval_cfg,
                    Some(&lower_cache),
                )
                .unwrap()
                .joint_loss;
            let lm = mr
                .project_readout_multi_rhs_cached(
                    &vp_ctx,
                    &mut mm,
                    &in_l,
                    &in_r,
                    &eval_cfg,
                    Some(&lower_cache),
                )
                .unwrap()
                .joint_loss;
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (ana - fd).abs() / ana.abs().max(fd.abs()).max(1.0e-6);
            assert!(
                rel < 1.0e-6,
                "Upper-tier Multi-RHS locked-lower FD mismatch on {name}: ana={ana:.10e} fd={fd:.10e} rel={rel:.3e}"
            );
        }
    }
}
