//! Short Phase-2A candidate exploration loop over Sobol basins and clean broadband PolyADAA
//! (`ref[train.pipeline.backbone-trajectory-opt]`, `REQ-1.9`).

use crate::error::TrainError;
use crate::perceptual::loss::UattLossWeights;
use crate::perceptual::loss::dual_weights::domain_ratios;
use crate::solver::model::{SonaModelF64, snap_non_readout_fp16};
use crate::solver::pass2_opt::prescreen::PrescreenCandidate;

use super::super::windows::{
    HybridCtx, build_dry_stratified_windows, build_representative_window,
    compute_two_scale_schedule, eval_tier_prefix_metrics, explore_candidate_short,
    refresh_active_tiers_varpro,
};
use super::linear_gate::PURE_LINEAR_MAX_PHASE_LOCK_DB;
use super::ortho_seed::run_clean_polyadaa_ortho_seed;

/// Scores a Phase-2A initial basin across active UATT domains using log-compressed normalized
/// budget ratios `10 * mean_d(log10(1 + r_d))` (`>= 0`, strictly monotonic in every active domain).
/// Linear (`~ r_d`) for already-passing domains so deeply passing domains cannot dominate, and
/// logarithmic for un-adapted outliers so one initial `DynEnv` outlier cannot override large gains
/// across `PhaseLock`, `Harm`, `FM`, `OOB`, and `Rba`.
#[inline]
fn phase2a_basin_score(m: &super::super::windows::UattCapsuleMetrics) -> f64 {
    let ratios = domain_ratios(m.top_tier, &m.top_tier_raw, m.active_mask);
    let mut sum = 0.0_f64;
    let mut count = 0_usize;
    for (d, &active) in m.active_mask.iter().enumerate() {
        if active {
            if !ratios[d].is_finite() {
                return f64::INFINITY;
            }
            sum += (1.0 + ratios[d].max(0.0)).log10();
            count += 1;
        }
    }
    if count > 0 {
        10.0 * sum / (count as f64)
    } else if m.accept_obj.is_finite() {
        m.accept_obj
    } else {
        f64::INFINITY
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn explore_phase2a_candidates(
    ctx: &HybridCtx<'_>,
    cands: &mut [PrescreenCandidate],
    top_k: usize,
    use_joint: bool,
    weights_final: [UattLossWeights; 4],
    skip_random_seeds_near_linear: bool,
    skip_explore_in_fast: bool,
    pre_lin_phase_lock_db: Option<f64>,
) -> Result<(Box<SonaModelF64>, usize), TrainError> {
    let explore_cap = if skip_random_seeds_near_linear || skip_explore_in_fast {
        1
    } else if ctx.fast_mode
        || pre_lin_phase_lock_db
            .is_some_and(|db| db.is_finite() && db < PURE_LINEAR_MAX_PHASE_LOCK_DB)
    {
        2
    } else {
        5
    };
    let explore_n = cands.len().min(top_k.min(explore_cap));
    let sched = compute_two_scale_schedule(
        ctx.config.sample_rate_hz,
        ctx.pairs.aligned_len(),
        ctx.config.fast_threshold_stop,
    );
    let explore_wins = if ctx.pairs.aligned_len() >= 8_192 {
        build_dry_stratified_windows(ctx, sched.n_fast, sched.k_fast_windows)?
    } else {
        vec![build_representative_window(
            ctx,
            ctx.config.chunk_frames.min(2_048),
        )?]
    };
    let init_ti = if use_joint { 0 } else { ctx.max_tier };
    if cands.len() >= 2 && cands[1].seed_index == usize::MAX {
        cands.swap(0, 1);
    }
    let has_ortho = cands[..explore_n]
        .iter()
        .any(|cand| cand.seed_index == usize::MAX);
    let score_sobol_via_uatt = (!ctx.has_contrastive() && use_joint) || has_ortho;
    let mut picked = Box::new(cands[0].model.clone());
    let mut picked_seed = cands[0].seed_index;
    let mut best_score = f64::INFINITY;
    let mut clean_sense_best: Option<(f64, Box<SonaModelF64>, usize)> = None;
    for cand in cands.iter_mut().take(explore_n) {
        let sc = if cand.seed_index == usize::MAX {
            run_clean_polyadaa_ortho_seed(ctx, &mut cand.model, sched.n_macro)?;
            let mut scored = Box::new(cand.model.clone());
            snap_non_readout_fp16(&mut scored);
            let init_m = eval_tier_prefix_metrics(ctx, &scored, init_ti, false, weights_final)?;
            phase2a_basin_score(&init_m)
        } else {
            let steps = if !ctx.has_contrastive() { 8 } else { 4 };
            let mut cand_sc =
                explore_candidate_short(ctx, &mut cand.model, &explore_wins, init_ti, steps)?;
            if score_sobol_via_uatt {
                let mut scored = Box::new(cand.model.clone());
                snap_non_readout_fp16(&mut scored);
                let m_keep = eval_tier_prefix_metrics(ctx, &scored, init_ti, false, weights_final)?;
                let sc_keep = phase2a_basin_score(&m_keep);

                let mut vp_cand = Box::new(cand.model.clone());
                let _ = refresh_active_tiers_varpro(
                    ctx,
                    None,
                    weights_final[0],
                    &mut vp_cand,
                    init_ti,
                    false,
                );
                *scored = (*vp_cand).clone();
                snap_non_readout_fp16(&mut scored);
                let m_vp = eval_tier_prefix_metrics(ctx, &scored, init_ti, false, weights_final)?;
                let sc_vp = phase2a_basin_score(&m_vp);
                if sc_vp.is_finite() && (!sc_keep.is_finite() || sc_vp < sc_keep) {
                    cand.model = *vp_cand;
                    cand_sc = sc_vp;
                } else {
                    cand_sc = sc_keep;
                }
            }
            cand_sc
        };
        if cand.seed_index == usize::MAX - 1 && sc.is_finite() {
            clean_sense_best = Some((sc, Box::new(cand.model.clone()), cand.seed_index));
        }
        if sc.is_finite() && sc < best_score {
            best_score = sc;
            *picked = cand.model.clone();
            picked_seed = cand.seed_index;
        }
    }
    // Protect pure-SensoryQuad clean_sense against short-window CoreQuad[0] overfitting:
    // require a Sobol seed to meaningfully beat clean_sense to displace it.
    if picked_seed < usize::MAX - 1
        && let Some((cs_sc, cs_model, cs_seed)) = clean_sense_best
        && best_score >= cs_sc * 0.80
    {
        picked = cs_model;
        picked_seed = cs_seed;
    }
    if !ctx.has_contrastive() && use_joint && init_ti < ctx.max_tier {
        let _ = refresh_active_tiers_varpro(
            ctx,
            None,
            weights_final[0],
            &mut picked,
            ctx.max_tier,
            true,
        );
    }
    Ok((picked, picked_seed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig};
    use crate::runner::TrainRunner;
    use crate::solver::model::StereoTrainingPairs;
    use crate::solver::pass2_opt::Pass2OptConfig;

    #[test]
    fn test_explore_ranks_ortho_and_sobol_fairly_on_lite_and_refreshes_winner_tiers() {
        let runner = TrainRunner::cpu();
        let n = 1_024_usize;
        let sr = 48_000.0_f64;
        let warmup = 64_usize;
        let centers = crate::losses::canonical_ltas_33_centers_hz();
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let sec = (t as f64) / sr;
                centers
                    .iter()
                    .enumerate()
                    .map(|(b, &fc)| {
                        0.08 * (core::f64::consts::TAU * fc * sec + 0.23 * (b as f64)).sin()
                    })
                    .sum()
            })
            .collect();
        let in_r = in_l.clone();
        // Series HPF + tanh nonlinearity where an active CoreQuad Sobol basin outperforms
        // passive ORTHO(MAX) at Lite tier (init_ti = 0).
        let mut hp_state = 0.0_f64;
        let mut prev_x = 0.0_f64;
        let tgt_l: Vec<f64> = in_l
            .iter()
            .map(|&x| {
                hp_state = 0.92 * (hp_state + x - prev_x);
                prev_x = x;
                (2.5 * hp_state).tanh()
            })
            .collect();
        let tgt_r = tgt_l.clone();
        let base_model =
            crate::solver::pass1_probe::run_pass1_probe(&in_l, &in_r, &tgt_l, &tgt_r, sr, 64, 0)
                .expect("pass1 probe")
                .1;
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
                ..UattLossConfig::default()
            },
        )
        .expect("full_loss");
        let cfg = Pass2OptConfig {
            num_prescreen_seeds: 8,
            top_k_seeds: 4,
            max_epochs: 4,
            adamw_steps: 8,
            ssbroyden_block_iters: 4,
            qat_polish_steps: 0,
            ..Pass2OptConfig::browser_webgpu(sr, warmup)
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
            max_tau: 512.0,
            kautz_r_max: 0.9992,
            max_tier: 3,
            fast_mode: true,
            progress: None,
        };
        let mut seeded = crate::solver::pass2_opt::prescreen::prescreen_top_k_diverse_with_options(
            ctx.runner,
            &base_model,
            ctx.pairs,
            ctx.config,
            2,
            None,
            None,
        )
        .expect("prescreen");
        assert!(!seeded.is_empty());
        let ortho_model =
            crate::solver::pass2_opt::prescreen::build_clean_broadband_polyadaa_candidate(
                &base_model,
                sr,
            );
        seeded.insert(
            1,
            PrescreenCandidate {
                model: ortho_model,
                seed_index: usize::MAX,
                loss: f64::INFINITY,
            },
        );
        let weights_final = [UattLossWeights::homotopy_at(1.0); 4];
        let (picked, picked_seed) = explore_phase2a_candidates(
            &ctx,
            &mut seeded,
            4,
            true,
            weights_final,
            false,
            false,
            None,
        )
        .expect("explore");
        assert!(picked_seed < usize::MAX);
        assert!(picked.tier_overrides[0..=3].iter().all(Option::is_some));
    }

    #[test]
    fn test_phase2a_basin_score_is_monotonic_and_resists_single_domain_outlier() {
        use crate::perceptual::loss::UattDomainRawLoss;
        use crate::perceptual::loss::dual_weights::N_DUAL_DOMAINS;
        use crate::solver::pass2_opt::hybrid::windows::UattCapsuleMetrics;
        use dnam_vm::Tier;

        let make_m = |raw: UattDomainRawLoss, active: [bool; N_DUAL_DOMAINS]| UattCapsuleMetrics {
            accept_obj: 0.0,
            top_tier_loss: 0.0,
            top_tier_phase_lock_db: 0.0,
            top_tier_uatt_score_db: 0.0,
            top_tier_max_ratio: 0.0,
            top_tier_raw: raw,
            all_tier_raws: [raw; 4],
            active_mask: active,
            top_tier: Tier::Lite,
        };
        let mut active = [true; N_DUAL_DOMAINS];
        active[8] = false; // mono: stereo domain inactive

        let zero_m = make_m(UattDomainRawLoss::default(), active);
        assert_eq!(phase2a_basin_score(&zero_m), 0.0);

        // Broadband candidate: poor PhaseLock (-10.3 dB) & Harm/FM/OOB/Rba, moderate DynEnv.
        let ortho_raw = UattDomainRawLoss::from_dual_array(&[
            0.09281, 0.6253, 0.1405, 1.7e-6, 1.618, 0.1066, 0.00119, 0.3108, 0.0, 0.01178, 0.4758,
            0.09374,
        ]);
        // Driven filtered basin: +8.2 dB better PhaseLock (-18.6 dB) and 7x-66x lower
        // Harm/FM/OOB/Rba, with one un-adapted initial DynEnv outlier.
        let sobol_raw = UattDomainRawLoss::from_dual_array(&[
            0.01389, 0.9755, 0.00212, 1.5e-5, 4.796, 0.0751, 0.00053, 0.0314, 0.0, 0.00081, 0.2455,
            0.01352,
        ]);
        let ortho_sc = phase2a_basin_score(&make_m(ortho_raw, active));
        let sobol_sc = phase2a_basin_score(&make_m(sobol_raw, active));
        assert!(
            sobol_sc < ortho_sc,
            "expected stronger multi-domain basin ({sobol_sc:.3}) to beat broadband outlier ({ortho_sc:.3})"
        );
        // Strictly monotonic when any active domain worsens.
        let mut worse_arr = sobol_raw.as_dual_array();
        worse_arr[0] *= 2.0;
        let worse_sc = phase2a_basin_score(&make_m(
            UattDomainRawLoss::from_dual_array(&worse_arr),
            active,
        ));
        assert!(worse_sc > sobol_sc);
    }
}
