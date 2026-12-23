//! Multi-stem topological strip candidate generation and deterministic `0-ULP` parallel
//! optimization for upper tiers (`Full`, `Pro`, `Ultra`) of the unified progressive Matryoshka
//! circuit-board solver (`ADR-0030`, `REQ-5.5`, `REQ-5.6`).
//!
//! Evaluates up to `4` topologically diverse strip architectures on newly unlocked strips
//! (`s in tier_new_strip_range(tier)`):
//! 1. Parallel ERB residual strip (`w_in` direct ingress on attended multi-stem ERB peaks),
//! 2. Serial `w_hwy` preamp cascade reading frozen lower-tier `s_{core,<t}`,
//! 3. Hadamard/`PARAFAC` orthogonal `M_0` crossover splitting across 4 ERB sub-bands, and
//! 4. Tier-causal `v_T` regenerative feedback (when locked `Op-T` clears `MIN_DELAY_CROSSBAR_SAMP`)
//!    or orthogonal staggered nonlinear/dynamic secondary ERB residual.

use dnam_kernels::{SONA_V5_MAX_STRIPS, SONA_V5_STAGES_L};
use dnam_vm::Tier;

use crate::control::stability::MIN_DELAY_CROSSBAR_SAMP;
use crate::error::TrainError;
use crate::perceptual::uatt::{UattEvaluator, UattTierSummary, is_uatt_pair_monotone};
use crate::runner::parallel::deterministic_map_ordered;
use crate::solver::afars::attention::upper_strip_stagger_params;
use crate::solver::booster::cert_gate::{
    AcousticTierSelectionCtx, FullCoresetCertGate, select_monotone_acoustic_tier_candidate,
};
use crate::solver::booster::seeding::{dual_mode_score, eval_master4x_aligned_uatt};
use crate::solver::booster::tier_stage::{TierCandidateCtx, optimize_single_tier_candidate_scored};
use crate::solver::booster::{
    ConstructiveBoosterConfig, enforce_lower_tier_lock, prepare_unfrozen_additive_t_reflections,
    snap_tier_to_exact_wire, tier_new_strip_range, zero_init_additive_tier,
};
use crate::solver::eval::{LowerTierStripCache, SonaV5EvalConfig, eval_v5_model_forward_cached};
use crate::solver::model::{
    SonaV5ModelF64, SonaV5StripF64, SparseErTapF64, StereoTrainingPairs, StripMStageF64,
};
use crate::solver::pooled::op_t_quad::is_op_t_quad_active;
use crate::solver::varpro::MultiRhsAuxStem;
use crate::solver::vector_fit::ErbSpectrum2048;

/// Inputs bundled for [`optimize_matryoshka_tier_strips`].
pub(crate) struct TierStripsInput<'a> {
    pub cur_model: &'a SonaV5ModelF64,
    pub prev_tier: Tier,
    pub tier: Tier,
    pub prev_sum: &'a UattTierSummary,
    pub dry_guide: &'a [f64],
    pub dl: &'a [f64],
    pub dr: &'a [f64],
    pub tl: &'a [f64],
    pub tr: &'a [f64],
    pub attended_peaks: &'a [f64; 4],
    pub multi_rhs_stems: &'a [MultiRhsAuxStem],
    pub multi_rhs_locked_lower: &'a [Option<(Vec<f64>, Vec<f64>)>],
    pub er_pool: &'a [SparseErTapF64],
    pub acoustic_spec: Option<&'a ErbSpectrum2048>,
    pub pass1_modal_valid: bool,
    pub pass1_is_pure_lti: bool,
    pub lite_used_unity_g0: bool,
    pub has_active_op_t: bool,
    pub eff_lock_dynamics: bool,
    pub pss_period_frames: Option<usize>,
    pub uatt_eval: &'a UattEvaluator,
    pub uatt_master: Option<&'a UattEvaluator>,
    pub cert_gate: Option<&'a FullCoresetCertGate>,
    pub cfg: &'a ConstructiveBoosterConfig,
}

fn has_crossbar_safe_locked_op_t(model: &SonaV5ModelF64, prev_tier: Tier) -> bool {
    let n_quads = (prev_tier.index() + 1).min(model.transport_quads.len());
    let min_tau = MIN_DELAY_CROSSBAR_SAMP;
    (0..n_quads).any(|q| {
        let quad = &model.transport_quads[q];
        is_op_t_quad_active(quad)
            && quad
                .delay_samples
                .iter()
                .all(|&d| d.is_finite() && d >= min_tau)
    })
}

fn seed_strip_with_peak_and_stagger(
    strip: &mut SonaV5StripF64,
    peak_hz: f64,
    stagger_idx: usize,
    sample_rate_hz: f64,
    is_stereo: bool,
) {
    let (drive_scale, k_base) = upper_strip_stagger_params(stagger_idx);
    let spread_oct = 0.65 + 0.12 * ((stagger_idx % 4) as f64);
    let nyq = (0.45 * sample_rate_hz).clamp(2_000.0, 22_000.0);
    let base_log2 = peak_hz.clamp(60.0, nyq).log2();
    let lane_offsets = [
        -1.5 * spread_oct,
        -0.5 * spread_oct,
        0.5 * spread_oct,
        1.5 * spread_oct,
    ];
    *strip = SonaV5StripF64::identity();
    strip.w_in_mid = [0.60, 0.55, 0.50, 0.45];
    strip.w_in_side = if is_stereo {
        [0.25, -0.25, 0.20, -0.20]
    } else {
        [0.0; 4]
    };
    strip.w_hwy_mid = [0.0; 4];
    strip.w_hwy_side = [0.0; 4];
    strip.w_vt_mid = [0.0; 4];
    strip.w_vt_side = [0.0; 4];

    for st in 0..SONA_V5_STAGES_L {
        let shift = match st {
            0 | 1 => 0.0,
            2 | 3 => 0.25,
            _ => -0.15,
        };
        for l in 0..4 {
            strip.stages_l[st].log2_fc_hz[l] =
                (base_log2 + lane_offsets[l] + shift).clamp(5.0, nyq.log2());
            strip.stages_l[st].k[l] = (k_base + 0.08 * (l as f64)).clamp(0.25, 1.80);
            strip.stages_l[st].c_lp[l] = 0.45;
            strip.stages_l[st].c_bp[l] = if (l & 1) == 0 { 0.30 } else { -0.25 };
            strip.stages_l[st].c_u[l] = 0.35;
        }
    }
    for c in 0..4 {
        let cell_drive = (1.15 * drive_scale * (1.0 + 0.18 * (c as f64))).clamp(0.4, 8.0);
        strip.stages_s[c].drive = [
            cell_drive * 0.75,
            cell_drive,
            cell_drive * 1.25,
            cell_drive * 1.5,
        ];
        strip.stages_s[c].lin_mix = [0.35, 0.20, 0.10, 0.05];
        strip.stages_s[c].g_even = if (stagger_idx + c).is_multiple_of(2) {
            [0.08, -0.06, 0.10, -0.08]
        } else {
            [-0.08, 0.06, -0.10, 0.08]
        };
    }
    strip.w_ro_lr = [[0.0; 28]; 2];
}

fn seed_topological_candidate(
    inp: &TierStripsInput<'_>,
    topo_idx: usize,
    opt_acoustic: bool,
) -> SonaV5ModelF64 {
    let mut cand = inp.cur_model.clone();
    zero_init_additive_tier(&mut cand, inp.tier);
    if opt_acoustic {
        prepare_unfrozen_additive_t_reflections(&mut cand, inp.tier, inp.er_pool);
    }

    let new_strips: Vec<usize> = tier_new_strip_range(inp.tier)
        .filter(|&s| s < SONA_V5_MAX_STRIPS)
        .collect();
    let can_use_vt = has_crossbar_safe_locked_op_t(inp.cur_model, inp.prev_tier);
    let sample_rate_hz = inp.cfg.sample_rate_hz;
    let is_stereo = inp.cfg.is_stereo;

    for (local_i, &s_idx) in new_strips.iter().enumerate() {
        let peak_hz = inp.attended_peaks[(local_i + topo_idx) % inp.attended_peaks.len()];
        seed_strip_with_peak_and_stagger(
            &mut cand.strips[s_idx],
            peak_hz,
            s_idx + topo_idx,
            sample_rate_hz,
            is_stereo,
        );

        match topo_idx % 4 {
            // Topology 0: Parallel ERB residual strip (`w_in` direct ingress).
            0 => {}
            // Topology 1: Serial `w_hwy` preamp cascade reading frozen lower-tier `s_{core,<t}`.
            1 => {
                cand.strips[s_idx].w_in_mid = [0.25, 0.20, 0.15, 0.10];
                cand.strips[s_idx].w_hwy_mid = [0.55, 0.42, 0.30, 0.22];
                cand.strips[s_idx].w_hwy_side = if is_stereo {
                    [0.25, -0.20, 0.15, -0.10]
                } else {
                    [0.0; 4]
                };
            }
            // Topology 2: Hadamard / `PARAFAC` orthogonal `M_0` crossover split across 4 ERB bands.
            2 => {
                let nyq = (0.45 * sample_rate_hz).clamp(2_000.0, 22_000.0);
                let crossover_hz = [240.0_f64, 760.0, 2_100.0, 5_600.0];
                for l in 0..4 {
                    let fc = crossover_hz[l].min(nyq);
                    cand.strips[s_idx].stages_l[0].log2_fc_hz[l] = fc.log2();
                    cand.strips[s_idx].stages_l[0].k[l] = 0.72;
                }
                let h = 0.39_f64; // 0.78 * 0.5 contractive Hadamard interior rotation
                cand.strips[s_idx].stages_m[0] = StripMStageF64 {
                    cols: [[h, h, h, h], [h, -h, h, -h], [h, h, -h, -h], [h, -h, -h, h]],
                    ms_couple: if is_stereo { 0.12 } else { 0.0 },
                };
                cand.strips[s_idx].w_hwy_mid = [0.20, 0.15, 0.10, 0.05];
            }
            // Topology 3: Tier-causal `v_T` regenerative feedback (when crossbar-safe) or
            // orthogonal staggered secondary ERB residual with blended highway ingress.
            _ => {
                if can_use_vt {
                    cand.strips[s_idx].w_in_mid = [0.32, 0.26, 0.20, 0.14];
                    cand.strips[s_idx].w_vt_mid = [0.36, 0.26, 0.18, 0.12];
                    cand.strips[s_idx].w_vt_side = if is_stereo {
                        [0.18, -0.14, 0.10, -0.08]
                    } else {
                        [0.0; 4]
                    };
                } else {
                    cand.strips[s_idx].w_in_mid = [0.42, 0.38, 0.34, 0.30];
                    cand.strips[s_idx].w_hwy_mid = [0.28, -0.22, 0.18, -0.14];
                }
            }
        }
    }
    cand
}

/// Runs deterministic `0-ULP` parallel multi-stem topological strip optimization on `tier`
/// (`Full`, `Pro`, `Ultra`) using `LowerTierStripCache`, `MultiRhsVarProContext` (`K_rep <= 4`
/// with per-stem locked lower-tier residuals), `GNvpro` + `Poincaré H^2` + `H_diff`, and acoustic
/// additive reflection/modal selection.
pub(crate) fn optimize_matryoshka_tier_strips(
    inp: &TierStripsInput<'_>,
) -> Result<(SonaV5ModelF64, UattTierSummary), TrainError> {
    let eval_tier_cfg = SonaV5EvalConfig {
        tier: inp.tier,
        sample_rate_hz: inp.cfg.sample_rate_hz,
        oversample_factor: inp.cfg.oversample_factor,
        pss_period_frames: inp.pss_period_frames,
        ..SonaV5EvalConfig::default()
    };
    let lower_cache = if inp.pass1_is_pure_lti {
        None
    } else {
        LowerTierStripCache::build(inp.cur_model, inp.dl, inp.dr, &eval_tier_cfg)?
    };
    let prev_master_sum = eval_master4x_aligned_uatt(
        inp.cur_model,
        inp.prev_tier,
        inp.dl,
        inp.dr,
        inp.cfg.sample_rate_hz,
        inp.cfg.oversample_factor,
        inp.uatt_master,
    );

    let (mut best_model, mut best_sum) = if inp.pass1_is_pure_lti {
        let mut z = inp.cur_model.clone();
        zero_init_additive_tier(&mut z, inp.tier);
        snap_tier_to_exact_wire(&mut z, inp.tier)?;
        let fwd_z =
            eval_v5_model_forward_cached(&z, inp.dl, inp.dr, &eval_tier_cfg, lower_cache.as_ref())?;
        let sum_z = inp
            .uatt_eval
            .evaluate(inp.tier, &fwd_z.out_l, &fwd_z.out_r, false)?;
        (z, sum_z)
    } else {
        let opt_acoustic = inp.cfg.run_erb_vector_fit
            && inp.pass1_modal_valid
            && !inp.has_active_op_t
            && !inp.er_pool.is_empty();
        let mut zero_fallback = inp.cur_model.clone();
        zero_init_additive_tier(&mut zero_fallback, inp.tier);
        snap_tier_to_exact_wire(&mut zero_fallback, inp.tier)?;
        let fwd_zero = eval_v5_model_forward_cached(
            &zero_fallback,
            inp.dl,
            inp.dr,
            &eval_tier_cfg,
            lower_cache.as_ref(),
        )?;
        let sum_zero = inp
            .uatt_eval
            .evaluate(inp.tier, &fwd_zero.out_l, &fwd_zero.out_r, false)?;
        let m4_zero = eval_master4x_aligned_uatt(
            &zero_fallback,
            inp.tier,
            inp.dl,
            inp.dr,
            inp.cfg.sample_rate_hz,
            inp.cfg.oversample_factor,
            inp.uatt_master,
        );

        let tier_ctx = TierCandidateCtx {
            locked_base: inp.cur_model,
            lower_cache: lower_cache.as_ref(),
            dry_guide: inp.dry_guide,
            dry_l: inp.dl,
            dry_r: inp.dr,
            target_l: inp.tl,
            target_r: inp.tr,
            eval_cfg: eval_tier_cfg,
            uatt_live: Some(inp.uatt_eval),
            uatt_master: inp.uatt_master,
            er_pool: inp.er_pool,
            multi_rhs_stems: inp.multi_rhs_stems,
            multi_rhs_locked_lower: inp.multi_rhs_locked_lower,
            warmup: inp.cfg.warmup_frames,
            is_stereo: inp.cfg.is_stereo,
            opt_acoustic,
            lock_g_di_zero: inp.cfg.lock_g_di_zero,
            lock_dynamics_dormant: inp.eff_lock_dynamics,
            lock_post_clip_tail: false,
            min_svf_k: 0.05,
            lbfgs_steps: inp.cfg.tier_lbfgs_steps,
            ste_polish_steps: inp.cfg.ste_polish_steps,
            ridge_rel: inp.cfg.ridge_rel,
            mean_gamma_phase_sq: inp.cfg.mean_gamma_phase_sq,
        };
        let k_cands = inp.cfg.candidates_per_tier.clamp(1, 4);
        let evaluated = deterministic_map_ordered(k_cands, inp.cfg.parallel, |topo_idx| {
            let cand = seed_topological_candidate(inp, topo_idx, opt_acoustic);
            optimize_single_tier_candidate_scored(
                cand,
                &tier_ctx,
                inp.uatt_eval,
                Some(inp.prev_sum),
                prev_master_sum.as_ref(),
            )
        })?;
        let mut best_model = zero_fallback;
        let mut best_sum = sum_zero;
        let mut best_score = dual_mode_score(&best_sum, m4_zero.as_ref(), inp.cfg.is_stereo);
        let zero_live_score = best_sum.composite_score(inp.cfg.is_stereo, false);
        let single_stem = inp.multi_rhs_stems.is_empty();
        for (m, s, _) in evaluated {
            if !is_uatt_pair_monotone(inp.prev_sum, &s) {
                continue;
            }
            if single_stem && s.composite_score(inp.cfg.is_stereo, false) + 5.0e-4 > zero_live_score
            {
                continue;
            }
            let m4 = eval_master4x_aligned_uatt(
                &m,
                inp.tier,
                inp.dl,
                inp.dr,
                inp.cfg.sample_rate_hz,
                inp.cfg.oversample_factor,
                inp.uatt_master,
            );
            let m4_ok = match (prev_master_sum.as_ref(), m4.as_ref()) {
                (Some(pm), Some(cm)) => {
                    is_uatt_pair_monotone(pm, cm)
                        && (!single_stem
                            || cm.composite_score(inp.cfg.is_stereo, false)
                                <= pm.composite_score(inp.cfg.is_stereo, false) * 0.995)
                }
                _ => true,
            };
            let sc = dual_mode_score(&s, m4.as_ref(), inp.cfg.is_stereo);
            if m4_ok && sc + 1.0e-6 < best_score {
                best_model = m;
                best_sum = s;
                best_score = sc;
            }
        }
        (best_model, best_sum)
    };

    if inp.pass1_modal_valid
        && inp.lite_used_unity_g0
        && let Some(spec) = inp.acoustic_spec
    {
        select_monotone_acoustic_tier_candidate(
            &mut best_model,
            &mut best_sum,
            &AcousticTierSelectionCtx {
                cur_model: inp.cur_model,
                prev_tier: inp.prev_tier,
                prev_sum: inp.prev_sum,
                prev_master_sum: prev_master_sum.as_ref(),
                tier: inp.tier,
                spec,
                er_pool: inp.er_pool,
                pass1_is_pure_lti: inp.pass1_is_pure_lti,
                train_pairs: StereoTrainingPairs {
                    in_l: inp.dl,
                    in_r: inp.dr,
                    target_l: inp.tl,
                    target_r: inp.tr,
                },
                eval_tier_cfg,
                uatt_eval: inp.uatt_eval,
                uatt_master: inp.uatt_master,
                cfg: inp.cfg,
            },
            inp.cert_gate,
        )?;
    }

    enforce_lower_tier_lock(&mut best_model, inp.cur_model, inp.tier);
    snap_tier_to_exact_wire(&mut best_model, inp.tier)?;
    Ok((best_model, best_sum))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perceptual::build_dry_guide_signal;

    #[test]
    fn test_topological_strip_seeding_and_optimize_tier_strips_pure_lti_and_nonlinear() {
        let sr = 48_000.0;
        let n = 512;
        let dl: Vec<f64> = (0..n)
            .map(|i| 0.35 * (0.07 * i as f64).sin() + 0.20 * (0.19 * i as f64).cos())
            .collect();
        let dr: Vec<f64> = (0..n)
            .map(|i| 0.30 * (0.09 * i as f64).sin() - 0.15 * (0.17 * i as f64).cos())
            .collect();
        let tl: Vec<f64> = dl.iter().map(|&x| (1.6 * x).tanh() * 0.7).collect();
        let tr: Vec<f64> = dr.iter().map(|&x| (1.4 * x).tanh() * 0.7).collect();
        let guide = build_dry_guide_signal(&dl, &dr, true);
        let uatt = UattEvaluator::new(&guide, &tl, &tr, sr, 0.5, true).unwrap();

        let mut base = SonaV5ModelF64::new(sr);
        snap_tier_to_exact_wire(&mut base, Tier::Lite).unwrap();
        let fwd0 = crate::solver::eval::eval_v5_model_forward(
            &base,
            &dl,
            &dr,
            &SonaV5EvalConfig {
                tier: Tier::Lite,
                sample_rate_hz: sr,
                oversample_factor: 2,
                ..SonaV5EvalConfig::default()
            },
        )
        .unwrap();
        let prev_sum = uatt
            .evaluate(Tier::Lite, &fwd0.out_l, &fwd0.out_r, false)
            .unwrap();

        assert!(!has_crossbar_safe_locked_op_t(&base, Tier::Lite));
        base.transport_quads[0].g_loop = 0.25;
        base.transport_quads[0].input_gains = [0.3; 4];
        base.transport_quads[0].delay_samples = [64.0; 4];
        assert!(has_crossbar_safe_locked_op_t(&base, Tier::Lite));

        let cfg = ConstructiveBoosterConfig {
            sample_rate_hz: sr,
            oversample_factor: 2,
            warmup_frames: 32,
            is_stereo: true,
            tier_lbfgs_steps: 1,
            ste_polish_steps: 0,
            candidates_per_tier: 4,
            ..ConstructiveBoosterConfig::default()
        };
        let peaks = [220.0, 680.0, 1_900.0, 5_200.0];
        let er_pool = [SparseErTapF64 {
            delay_samples_48k: 24.0,
            gain_l: 0.08,
            gain_r: -0.06,
            damp_log2_fc_hz: 11.5,
        }];

        let inp_lti = TierStripsInput {
            cur_model: &base,
            prev_tier: Tier::Lite,
            tier: Tier::Full,
            prev_sum: &prev_sum,
            dry_guide: &guide,
            dl: &dl,
            dr: &dr,
            tl: &tl,
            tr: &tr,
            attended_peaks: &peaks,
            multi_rhs_stems: &[],
            multi_rhs_locked_lower: &[],
            er_pool: &er_pool,
            acoustic_spec: None,
            pass1_modal_valid: true,
            pass1_is_pure_lti: true,
            lite_used_unity_g0: false,
            has_active_op_t: false,
            eff_lock_dynamics: false,
            pss_period_frames: None,
            uatt_eval: &uatt,
            uatt_master: None,
            cert_gate: None,
            cfg: &cfg,
        };
        for topo in 0..4 {
            let c = seed_topological_candidate(&inp_lti, topo, true);
            assert!(c.strips[1].w_in_mid.iter().any(|&w| w != 0.0));
        }
        let (lti_m, _) = optimize_matryoshka_tier_strips(&inp_lti).unwrap();
        assert_eq!(lti_m.strips[1].w_ro_lr, [[0.0; 28]; 2]);

        let inp_nl = TierStripsInput {
            pass1_is_pure_lti: false,
            ..inp_lti
        };
        let (nl_m, nl_sum) = optimize_matryoshka_tier_strips(&inp_nl).unwrap();
        assert!(nl_sum.domains.phase_lock_db.is_finite());
        assert_eq!(nl_m.strips[0].w_ro_lr, base.strips[0].w_ro_lr);
    }
}
