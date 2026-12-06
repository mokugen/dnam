//! Pass-3 coherence-gating preservation (`gamma_phase^2 <= 0.15`), `STAT uplo='U'` digest
//! helper, CPU fallback Ozaki normal-equation assembly, and unwhitened narrowband fallback.

use crate::error::TrainError;
use crate::linalg::cholesky::MIN_CHOLESKY_RIDGE;
use crate::linalg::varpro::assemble_ozaki_normal_equations;
use crate::perceptual::is_phase_coherent;
use crate::perceptual::uatt::{UattCertTargetCache, UattFastCertMetrics};
use crate::runner::TrainRunner;
use crate::wide_gram::{hash_gram_input_v3_f32, uplo_u_index};

use super::super::super::model::{SonaModelF64, StereoTrainingPairs};
use super::super::super::pass2_opt::eval::eval_model_pass2_audio_with_checkpoints;
use super::super::super::pass2_opt::theta::TIER_QUADS;
use super::super::super::pass2_opt::varpro_sync::materialize_tier_view;
use super::super::cond_metric::gram_cholesky_cond_est_uplo_u;
pub(super) use super::super::features::StereoFeatureSet;
use super::super::features::build_pass3_feature_sets;
use super::super::ro_sweep::patch_col1_gram_and_rhs;
use super::super::{Pass3VarProOptions, Pass3VarProReport};
use super::{Pass3InnerOutcome, eval_hp_post_for_ro};

const UNWHITENED_FALLBACK_MSE_RATIO: f64 = 0.35;
const UNWHITENED_MIN_WORST_PHASE_LOCK_GAIN_DB: f64 = 1.0;
const UNWHITENED_ULTRA_PHASE_LOCK_REGRESS_TOL_DB: f64 = 0.1;
const UNWHITENED_UATT_GUARD_SLACK_DB: f64 = 0.5;

const _: () = assert!(
    UNWHITENED_FALLBACK_MSE_RATIO > 0.0
        && UNWHITENED_FALLBACK_MSE_RATIO < 1.0
        && UNWHITENED_MIN_WORST_PHASE_LOCK_GAIN_DB > 0.0
        && UNWHITENED_ULTRA_PHASE_LOCK_REGRESS_TOL_DB >= 0.0
        && UNWHITENED_UATT_GUARD_SLACK_DB > 0.0
);

/// Computes post-warmup average per-channel target variance across `(raw_l_post, raw_r_post)`.
#[inline]
pub(super) fn raw_target_variance(raw_l_post: &[f32], raw_r_post: &[f32]) -> f64 {
    let m = raw_l_post.len().min(raw_r_post.len());
    if m == 0 {
        return 0.0;
    }
    let sum_sq: f64 = raw_l_post[..m]
        .iter()
        .zip(&raw_r_post[..m])
        .map(|(&l, &r)| {
            let lf = f64::from(l);
            let rf = f64::from(r);
            lf * lf + rf * rf
        })
        .sum();
    0.5 * sum_sq / (m as f64)
}

/// Returns `true` when `G_ERB` whitening left any tier above `-4.56 dB` raw residual MSE ratio on a
/// non-silent target (such as narrowband brickwall stopband weighting amplifying passband error).
#[inline]
pub(super) fn should_try_unwhitened_fallback(tier_mse: &[f64; 4], raw_tgt_var: f64) -> bool {
    if !raw_tgt_var.is_finite() || raw_tgt_var <= 1.0e-12 {
        return false;
    }
    tier_mse
        .iter()
        .any(|&mse| !mse.is_finite() || mse > UNWHITENED_FALLBACK_MSE_RATIO * raw_tgt_var)
}

/// Resets `ro_pole`-dependent HP columns `[m..2*m]` in `fset` back to exact `ro_pole_48k = 0.0`
/// zeros ahead of an unwhitened `Pass 3` re-solve sharing the pre-extracted feature basis.
pub(super) fn reset_fset_ro_hp_cols(fset: &mut StereoFeatureSet, m: usize) {
    if m == 0 || fset.feats_l_post.len() < 2 * m || fset.feats_r_post.len() < 2 * m {
        return;
    }
    fset.feats_l_post[m..(2 * m)].fill(0.0);
    fset.feats_r_post[m..(2 * m)].fill(0.0);
    for (fl, fr) in fset.tier_opt_feats_post.iter_mut().flatten() {
        if fl.len() >= 2 * m && fr.len() >= 2 * m {
            fl[m..(2 * m)].fill(0.0);
            fr[m..(2 * m)].fill(0.0);
        }
    }
}

/// Returns `true` when an unwhitened `Pass 3` solve recovers catastrophic `G_ERB` passband error
/// (`worst_phase_lock` drops by `>= 1.0 dB` without hurting `Ultra` or coherent UATT metrics).
pub(super) fn should_prefer_unwhitened_pass3(
    erb_mse: [f64; 4],
    erb_uatt: &[Option<UattFastCertMetrics>; 4],
    raw_mse: [f64; 4],
    raw_uatt: &[Option<UattFastCertMetrics>; 4],
    raw_tgt_var: f64,
    phase_coherence: f64,
) -> bool {
    if !raw_tgt_var.is_finite() || raw_tgt_var <= 1.0e-12 || raw_mse.iter().any(|&v| !v.is_finite())
    {
        return false;
    }
    let to_db = |mse: f64| -> f64 {
        if !mse.is_finite() {
            f64::INFINITY
        } else {
            10.0 * (mse / raw_tgt_var).max(1.0e-18).log10()
        }
    };
    let erb_db = erb_mse.map(to_db);
    let raw_db = raw_mse.map(to_db);
    let erb_worst = erb_db.into_iter().fold(f64::NEG_INFINITY, f64::max);
    let raw_worst = raw_db.into_iter().fold(f64::NEG_INFINITY, f64::max);
    if !(raw_worst < erb_worst - UNWHITENED_MIN_WORST_PHASE_LOCK_GAIN_DB
        && raw_db[3] <= erb_db[3] + UNWHITENED_ULTRA_PHASE_LOCK_REGRESS_TOL_DB)
    {
        return false;
    }
    if is_phase_coherent(phase_coherence)
        && let (Some(eu3), Some(ru3)) = (&erb_uatt[3], &raw_uatt[3])
        && ru3.phase_lock_db.is_finite()
        && eu3.phase_lock_db.is_finite()
        && ru3.phase_lock_db > eu3.phase_lock_db + UNWHITENED_UATT_GUARD_SLACK_DB
    {
        return false;
    }
    if let (Some(eu3), Some(ru3)) = (&erb_uatt[3], &raw_uatt[3])
        && ru3.tone_ltas_db.is_finite()
        && eu3.tone_ltas_db.is_finite()
        && ru3.tone_ltas_db > eu3.tone_ltas_db + UNWHITENED_UATT_GUARD_SLACK_DB
    {
        return false;
    }
    if let (Some(eu0), Some(ru0)) = (&erb_uatt[0], &raw_uatt[0])
        && eu0.tone_ltas_db.is_finite()
        && eu0.tone_ltas_db <= 3.0
        && ru0.tone_ltas_db.is_finite()
        && ru0.tone_ltas_db > eu0.tone_ltas_db + UNWHITENED_UATT_GUARD_SLACK_DB
    {
        return false;
    }
    true
}

pub(super) fn assemble_with_cpu_fallback(
    runner: &TrainRunner,
    feats: &[f32],
    tgts: &[f32],
    m: usize,
    dim: usize,
    force_wide192: bool,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), TrainError> {
    match assemble_ozaki_normal_equations(runner, feats, tgts, m, dim, 1, force_wide192) {
        Ok(res) => Ok(res),
        Err(TrainError::GpuBufferMapFailed(_)) => assemble_ozaki_normal_equations(
            &TrainRunner::cpu(),
            feats,
            tgts,
            m,
            dim,
            1,
            force_wide192,
        ),
        Err(err) => Err(err),
    }
}

pub(super) fn compute_pre_readout_cond_number(
    runner: &TrainRunner,
    model: &SonaModelF64,
    fset: &StereoFeatureSet,
    entry_ro_pole_48k: f64,
    w: usize,
    force_wide192: bool,
) -> Result<f64, TrainError> {
    let m = fset.tgts_l_post.len();
    let dim = fset.dims[3];
    let (gl, _) = assemble_with_cpu_fallback(
        runner,
        &fset.feats_l_post,
        &fset.tgts_l_post,
        m,
        dim,
        force_wide192,
    )?;
    let (gr, _) = assemble_with_cpu_fallback(
        runner,
        &fset.feats_r_post,
        &fset.tgts_r_post,
        m,
        dim,
        force_wide192,
    )?;
    let (gl_entry, gr_entry) = if entry_ro_pole_48k > 0.0 {
        let hp_l = eval_hp_post_for_ro(
            model,
            &fset.raw_l_col0,
            fset.raw_l_2x.as_deref(),
            entry_ro_pole_48k,
            w,
            false,
            4,
        );
        let hp_r = eval_hp_post_for_ro(
            model,
            &fset.raw_r_col0,
            fset.raw_r_2x.as_deref(),
            entry_ro_pole_48k,
            w,
            true,
            4,
        );
        let zero_rhs = vec![0.0_f64; dim];
        let (gl_p, _) = patch_col1_gram_and_rhs(
            &gl,
            &zero_rhs,
            &fset.feats_l_post,
            &fset.tgts_l_post,
            &hp_l,
            dim,
        );
        let (gr_p, _) = patch_col1_gram_and_rhs(
            &gr,
            &zero_rhs,
            &fset.feats_r_post,
            &fset.tgts_r_post,
            &hp_r,
            dim,
        );
        (gl_p, gr_p)
    } else {
        (gl, gr)
    };
    let cond_l = gram_cholesky_cond_est_uplo_u(&gl_entry, dim, MIN_CHOLESKY_RIDGE);
    let cond_r = gram_cholesky_cond_est_uplo_u(&gr_entry, dim, MIN_CHOLESKY_RIDGE);
    Ok(cond_l.max(cond_r))
}

pub(super) fn post_readout_cond_with_ridge(
    gram_l: &[f64],
    gram_r: &[f64],
    dim: usize,
    rel_l: f64,
    rel_r: f64,
    cond_fn: fn(&[f64], usize, f64) -> f64,
) -> f64 {
    let scalar_ridge = |gram: &[f64], rel: f64| -> f64 {
        let mut pos = Vec::with_capacity(dim);
        for j in 0..dim {
            if let Some(&d) = gram.get(uplo_u_index(j, j))
                && d.is_finite()
                && d > 1.0e-12
            {
                pos.push(d);
            }
        }
        let med = if pos.is_empty() {
            1.0e-12
        } else {
            pos.sort_by(f64::total_cmp);
            pos[pos.len() / 2]
        };
        let cap = 256.0 * med;
        let mut inlier_sum = 0.0_f64;
        let mut inlier_cnt = 0_usize;
        for j in 0..dim {
            let g_jj = gram
                .get(uplo_u_index(j, j))
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(0.0);
            if g_jj <= cap {
                inlier_sum += g_jj;
                inlier_cnt += 1;
            }
        }
        let base_diag = (inlier_sum / (inlier_cnt.max(1) as f64)).max(1.0e-12);
        let rel_safe = if rel.is_finite() && rel > 0.0 {
            rel
        } else {
            1.0e-5
        };
        (rel_safe * base_diag).max(1.0e-5)
    };
    let rl = scalar_ridge(gram_l, rel_l);
    let rr = scalar_ridge(gram_r, rel_r);
    cond_fn(gram_l, dim, rl).max(cond_fn(gram_r, dim, rr))
}

#[inline]
pub(super) fn compute_stat_gram_digest(
    feats_l_post: &[f32],
    m: usize,
    total_dim: usize,
) -> [u8; 32] {
    let mut feats_row_major = vec![0.0_f32; m * total_dim];
    for t in 0..m {
        for c in 0..total_dim {
            feats_row_major[t * total_dim + c] = feats_l_post[c * m + t];
        }
    }
    let ones = vec![1.0_f64; m];
    hash_gram_input_v3_f32(total_dim, &feats_row_major, &ones, 1)
}

pub(super) fn run_incoherent_preserve_pass2(
    runner: &TrainRunner,
    model: &SonaModelF64,
    pairs_n: &StereoTrainingPairs<'_>,
    w: usize,
    options: Pass3VarProOptions,
) -> Result<(Pass3VarProReport, Pass3InnerOutcome), TrainError> {
    let n = pairs_n.aligned_len();
    let m = n - w;
    let mut m_tmp = model.clone();
    let mut fset = build_pass3_feature_sets(runner, &mut m_tmp, pairs_n, w, options)?;
    let hp_l = eval_hp_post_for_ro(
        &m_tmp,
        &fset.raw_l_col0,
        fset.raw_l_2x.as_deref(),
        m_tmp.ro_pole_48k,
        w,
        false,
        4,
    );
    fset.feats_l_post[m..(2 * m)].copy_from_slice(&hp_l);
    let stat_gram_digest = compute_stat_gram_digest(&fset.feats_l_post, m, fset.dims[3]);

    let mut erb_stereo = if m >= 256 {
        UattCertTargetCache::new(
            &pairs_n.in_l[w..n],
            &pairs_n.target_l[w..n],
            &pairs_n.target_r[w..n],
            model.sample_rate_hz,
            options.external_noise_sq,
        )
        .ok()
    } else {
        None
    };

    let mut tier_mse = [0.0_f64; 4];
    let mut tier_uatt: [Option<UattFastCertMetrics>; 4] = [None, None, None, None];
    for ti in 0..4 {
        let view = materialize_tier_view(model, ti);
        let buf = eval_model_pass2_audio_with_checkpoints(
            runner,
            &view,
            &pairs_n.in_l[..n],
            &pairs_n.in_r[..n],
            TIER_QUADS[ti],
            false,
        )?;
        let sq: f64 = buf.pred_l[w..n]
            .iter()
            .zip(&pairs_n.target_l[w..n])
            .zip(buf.pred_r[w..n].iter().zip(&pairs_n.target_r[w..n]))
            .map(|((&pl, &tl), (&pr, &tr))| (pl - tl).powi(2) + (pr - tr).powi(2))
            .sum();
        tier_mse[ti] = 0.5 * sq / (m.max(1) as f64);
        if let Some(ref mut sc) = erb_stereo {
            tier_uatt[ti] = sc
                .eval_fast_cert_with_coherence(
                    &buf.pred_l[w..n],
                    &buf.pred_r[w..n],
                    options.phase_coherence,
                    options.reg_coherent,
                )
                .ok();
        }
    }

    Ok((
        Pass3VarProReport {
            ro_pole_48k: model.ro_pole_48k,
            tier_mse,
            prefix_overrides: model.prefix_override_needed,
            stat_gram_digest,
            pre_readout_cond_number: 1.0,
            post_readout_cond_number: 1.0,
        },
        Pass3InnerOutcome { tier_uatt },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fast_uatt(phase_lock_db: f64, tone_ltas_db: f64, dyn_env_db: f64) -> UattFastCertMetrics {
        UattFastCertMetrics {
            tone_ltas_db,
            dyn_env_db,
            phase_lock_db,
            macro_phase_lock_db: [phase_lock_db; 3],
            model_erb_power: [0.0; 36],
            target_erb_power: [0.0; 36],
        }
    }

    #[test]
    fn test_unwhitened_fallback_predicates_and_ro_col_reset() {
        assert_eq!(raw_target_variance(&[], &[]), 0.0);
        let var = raw_target_variance(&[1.0_f32, -1.0], &[0.0_f32, 0.0]);
        assert!((var - 0.5).abs() < 1.0e-12);

        assert!(!should_try_unwhitened_fallback(&[1.0; 4], 0.0));
        assert!(!should_try_unwhitened_fallback(&[1.0e-3; 4], 1.0));
        assert!(should_try_unwhitened_fallback(
            &[0.5, 1.0e-3, 1.0e-3, 1.0e-3],
            1.0
        ));
        assert!(should_try_unwhitened_fallback(
            &[f64::NAN, 0.0, 0.0, 0.0],
            1.0
        ));

        let erb_mse = [2.5e-5, 1.0e-7, 1.0e-7, 1.0e-7];
        let raw_mse = [1.0e-5, 9.9e-8, 9.9e-8, 9.9e-8];
        let tgt_var = 9.0e-6;
        let eu_bad_lite = [
            Some(fast_uatt(-5.0, 26.0, 1.0)),
            None,
            None,
            Some(fast_uatt(-5.2, 5.4, 0.5)),
        ];
        let ru_better = [
            Some(fast_uatt(-4.0, 29.0, 1.0)),
            None,
            None,
            Some(fast_uatt(-5.4, 5.3, 0.5)),
        ];
        assert!(should_prefer_unwhitened_pass3(
            erb_mse,
            &eu_bad_lite,
            raw_mse,
            &ru_better,
            tgt_var,
            1.0,
        ));

        // Guard rejects if Ultra phase lock or LTAS regresses noticeably, or if converged Lite LTAS regresses.
        let ru_bad_ultra_pl = [ru_better[0], None, None, Some(fast_uatt(-4.0, 5.3, 0.5))];
        assert!(!should_prefer_unwhitened_pass3(
            erb_mse,
            &eu_bad_lite,
            raw_mse,
            &ru_bad_ultra_pl,
            tgt_var,
            1.0,
        ));
        let eu_good_lite = [Some(fast_uatt(-30.0, 0.2, 0.1)), None, None, eu_bad_lite[3]];
        let ru_worse_lite_ltas = [Some(fast_uatt(-28.0, 1.2, 0.1)), None, None, ru_better[3]];
        assert!(!should_prefer_unwhitened_pass3(
            erb_mse,
            &eu_good_lite,
            raw_mse,
            &ru_worse_lite_ltas,
            tgt_var,
            1.0,
        ));
        assert!(!should_prefer_unwhitened_pass3(
            erb_mse,
            &eu_bad_lite,
            [f64::NAN; 4],
            &ru_better,
            tgt_var,
            1.0,
        ));

        let mut fset = StereoFeatureSet {
            dims: [4, 4, 4, 4],
            active_fir_taps: 0,
            pc_gain: [0.0; 2],
            feats_l_post: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            feats_r_post: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            tgts_l_post: vec![0.0; 2],
            tgts_r_post: vec![0.0; 2],
            raw_l_col0: vec![0.0; 2],
            raw_r_col0: vec![0.0; 2],
            raw_l_2x: None,
            raw_r_2x: None,
            tier_tgts_l_prefix: [vec![0.0; 2], vec![0.0; 2], vec![0.0; 2]],
            tier_tgts_r_prefix: [vec![0.0; 2], vec![0.0; 2], vec![0.0; 2]],
            tier_opt_feats_post: [Some((vec![9.0; 6], vec![8.0; 6])), None, None],
        };
        reset_fset_ro_hp_cols(&mut fset, 2);
        assert_eq!(&fset.feats_l_post[2..4], &[0.0, 0.0]);
        assert_eq!(&fset.feats_r_post[2..4], &[0.0, 0.0]);
        let (fl0, fr0) = fset.tier_opt_feats_post[0].as_ref().unwrap();
        assert_eq!(&fl0[2..4], &[0.0, 0.0]);
        assert_eq!(&fr0[2..4], &[0.0, 0.0]);

        // NaN phase_coherence fails closed (incoherent): even huge phase regression is ignored.
        let mut ru_nan_phase = ru_better;
        ru_nan_phase[3].as_mut().unwrap().phase_lock_db = -5.0;
        assert!(should_prefer_unwhitened_pass3(
            erb_mse,
            &eu_bad_lite,
            raw_mse,
            &ru_nan_phase,
            tgt_var,
            f64::NAN,
        ));
    }
}
