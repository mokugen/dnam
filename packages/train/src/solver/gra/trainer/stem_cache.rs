//! Per-stem frozen lower-tier (`< t`) cache construction, cached gradient dispatch, and terminal
//! wire-quantized stem summary evaluation for [`super::train_gra_hypernetwork_end_to_end`]
//! (`ADR-0030`, `REQ-5.6`, `ref[train.pipeline.control-projection-fit]`).

use dnam_vm::Tier;
use dnam_vm::control::gra::{GRA_MAX_XI, GRA_OUT_DELTA_DIM};

use crate::error::TrainError;
use crate::perceptual::loss::{
    UattLossConfig, UattLossEvaluator, UattLossWeights, build_dry_guide_signal,
};
use crate::perceptual::uatt::{UattEvaluator, UattTierSummary};
use crate::runner::parallel::deterministic_map_ordered;
use crate::solver::eval::{LowerTierStripCache, SonaV5EvalConfig};
use crate::solver::model::SonaV5ModelF64;

use super::super::GraParamsF64;
use super::super::anchor::GraControlStem;
use super::super::forward_bwd::{eval_gra_static_forward_f64, fill_xi_from_controls_f64};
use super::super::trajectory::{
    LowerTierTrajectoryCache, build_stationary_lower_tier_strip_cache,
    eval_v5_gra_3khz_trajectory_forward_cached, eval_v5_gra_stationary_uatt_and_grads,
};
use super::GraTrainConfig;

pub(super) type StemLowerCachePair = (
    Option<LowerTierStripCache>,
    Option<LowerTierTrajectoryCache>,
);

pub(super) struct ActiveStemCacheBuildInput<'a> {
    pub(super) model: &'a SonaV5ModelF64,
    pub(super) frozen_base_gra: &'a GraParamsF64,
    pub(super) stems: &'a [GraControlStem<'a>],
    pub(super) active_indices: &'a [usize],
    pub(super) active_xis: &'a [[f64; GRA_MAX_XI]],
    pub(super) active_sweeps: &'a [Option<Vec<[f64; GRA_MAX_XI]>>],
    pub(super) eval_cfg: &'a SonaV5EvalConfig,
    pub(super) cfg: &'a GraTrainConfig,
}

pub(super) struct PostFitStemSummaries {
    pub(super) per_stem_gra_81: Vec<[f64; GRA_OUT_DELTA_DIM]>,
    pub(super) per_stem_adj_81: Vec<[f64; GRA_OUT_DELTA_DIM]>,
    pub(super) per_stem_uatt: Vec<UattTierSummary>,
}

pub(super) fn build_active_stem_lower_caches(
    inp: &ActiveStemCacheBuildInput<'_>,
) -> Result<Vec<StemLowerCachePair>, TrainError> {
    let use_lower_cache = inp
        .cfg
        .row_mask
        .is_some_and(|m| m.freeze_shared_trunk && inp.cfg.tier != Tier::Lite);
    if !use_lower_cache {
        return Ok(vec![(None, None); inp.active_indices.len()]);
    }
    deterministic_map_ordered(inp.active_indices.len(), inp.cfg.parallel, |k| {
        let s = &inp.stems[inp.active_indices[k]];
        let n = s
            .dry_l
            .len()
            .min(s.dry_r.len())
            .min(s.target_l.len())
            .min(s.target_r.len());
        let dl = &s.dry_l[..n];
        let dr = &s.dry_r[..n];
        if s.is_sweep
            && let Some(ref xi_ticks) = inp.active_sweeps[k]
        {
            let tc = LowerTierTrajectoryCache::build(
                inp.model,
                inp.frozen_base_gra,
                xi_ticks,
                dl,
                dr,
                inp.eval_cfg,
                true,
            )?;
            Ok((None, tc))
        } else {
            let sc = build_stationary_lower_tier_strip_cache(
                inp.model,
                inp.frozen_base_gra,
                &inp.active_xis[k],
                dl,
                dr,
                inp.eval_cfg,
            )?;
            Ok((sc, None))
        }
    })
}

pub(super) fn collect_post_fit_stem_summaries(
    model: &SonaV5ModelF64,
    gra: &GraParamsF64,
    stems: &[GraControlStem<'_>],
    xi_dim: usize,
    eval_cfg: &SonaV5EvalConfig,
    cfg: &GraTrainConfig,
) -> Result<PostFitStemSummaries, TrainError> {
    let eval_results = deterministic_map_ordered(stems.len(), cfg.parallel, |idx| {
        let s = &stems[idx];
        let n = s
            .dry_l
            .len()
            .min(s.dry_r.len())
            .min(s.target_l.len())
            .min(s.target_r.len());
        let dl = &s.dry_l[..n];
        let dr = &s.dry_r[..n];
        let tl = &s.target_l[..n];
        let tr = &s.target_r[..n];
        let dry_guide = build_dry_guide_signal(dl, dr, dl == dr);
        let uatt_eval =
            UattEvaluator::new(&dry_guide, tl, tr, cfg.sample_rate_hz, 0.0, cfg.is_stereo)?;

        if s.is_sweep
            && let Some(ticks) = s.sweep_phys_ticks
        {
            let xi_ticks: Vec<[f64; GRA_MAX_XI]> = ticks
                .iter()
                .map(|u_t| fill_xi_from_controls_f64(&model.controls, u_t).0)
                .collect();
            let mid_xi = xi_ticks
                .get(xi_ticks.len() / 2)
                .copied()
                .unwrap_or([0.0; GRA_MAX_XI]);
            let (_, g81_mid) = eval_gra_static_forward_f64(gra, &mid_xi);
            let (ol, or) = eval_v5_gra_3khz_trajectory_forward_cached(
                model, gra, &xi_ticks, dl, dr, eval_cfg, true, None,
            )?;
            let summary = uatt_eval.evaluate(cfg.tier, &ol, &or, false)?;
            Ok((g81_mid, [0.0; GRA_OUT_DELTA_DIM], summary))
        } else {
            let (xi, _) = if s.is_star_center {
                ([0.0; GRA_MAX_XI], xi_dim)
            } else {
                fill_xi_from_controls_f64(&model.controls, s.phys_controls)
            };
            let mut uatt_loss = UattLossEvaluator::new(
                &dry_guide,
                tl,
                tr,
                UattLossConfig {
                    sample_rate_hz: cfg.sample_rate_hz,
                    is_stereo: cfg.is_stereo,
                    ..UattLossConfig::default()
                },
            )?;
            let out = eval_v5_gra_stationary_uatt_and_grads(
                model,
                gra,
                &xi,
                dl,
                dr,
                eval_cfg,
                &mut uatt_loss,
                &UattLossWeights::default(),
            )?;
            let summary = uatt_eval.evaluate(cfg.tier, &out.out_l, &out.out_r, false)?;
            Ok((out.gra_81, out.adj_gra_81, summary))
        }
    })?;

    let mut per_stem_gra_81 = Vec::with_capacity(stems.len());
    let mut per_stem_adj_81 = Vec::with_capacity(stems.len());
    let mut per_stem_uatt = Vec::with_capacity(stems.len());
    for (g81, a81, sum) in eval_results {
        per_stem_gra_81.push(g81);
        per_stem_adj_81.push(a81);
        per_stem_uatt.push(sum);
    }
    Ok(PostFitStemSummaries {
        per_stem_gra_81,
        per_stem_adj_81,
        per_stem_uatt,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::bin::ControlClampDescriptorWire;
    use dnam_vm::control::descriptor::compute_scale_offset_norm;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::F32;

    use crate::runner::parallel::ParallelRunnerConfig;
    use crate::solver::gra::ctrl_latch::apply_gra_81_ctrl_latch_into;
    use crate::solver::gra::row_mask::GraRowPartitionMask;
    use crate::solver::gra::trainer::train_gra_hypernetwork_end_to_end;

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
    fn test_row_masked_upper_tier_gra_training_preserves_0ulp_lite_invariance() {
        let sr = 48_000.0;
        let n = 512_usize;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.38 * (TAU * 220.0 * t).sin() + 0.24 * (TAU * 890.0 * t).cos()
            })
            .collect();
        let synth = |u0: f64, u1: f64| -> Vec<f64> {
            let drv = 1.0 + 1.8 * u0;
            let gain = 0.45 + 0.45 * u1;
            dry.iter().map(|&x| (drv * x).tanh() * gain).collect()
        };
        let t_star = synth(0.5, 0.5);
        let t_hi = synth(0.9, 0.85);
        let sweep_ticks: Vec<Vec<f64>> = (0..n / 16)
            .map(|k| {
                let frac = (k as f64) / ((n / 16).max(1) as f64);
                vec![0.15 + 0.75 * frac, 0.85 - 0.65 * frac]
            })
            .collect();
        let t_sweep = synth(0.65, 0.45);
        let u_star = [0.5, 0.5];
        let u_hi = [0.9, 0.85];
        let stems = [
            GraControlStem {
                stem_id: "star",
                is_star_center: true,
                is_sweep: false,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &t_star,
                target_r: &t_star,
                phys_controls: &u_star,
                sweep_phys_ticks: None,
                stem_weight: 1.0,
            },
            GraControlStem {
                stem_id: "hi",
                is_star_center: false,
                is_sweep: false,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &t_hi,
                target_r: &t_hi,
                phys_controls: &u_hi,
                sweep_phys_ticks: None,
                stem_weight: 1.0,
            },
            GraControlStem {
                stem_id: "sweep",
                is_star_center: false,
                is_sweep: true,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &t_sweep,
                target_r: &t_sweep,
                phys_controls: &u_star,
                sweep_phys_ticks: Some(&sweep_ticks),
                stem_weight: 1.0,
            },
        ];

        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 1;
        model.controls = vec![
            make_range_desc(0.0, 1.0, 0.5),
            make_range_desc(0.0, 1.0, 0.5),
        ];
        for s in 0..4 {
            model.strips[s].w_in_mid = [0.55, 0.40, 0.30, 0.20];
            model.strips[s].stages_s[0].drive = [1.3 + 0.1 * (s as f64); 4];
            model.strips[s].w_ro_lr[0][16] = 0.35 / ((s + 1) as f64);
            model.strips[s].w_ro_lr[1][16] = 0.35 / ((s + 1) as f64);
        }

        let lite_res = train_gra_hypernetwork_end_to_end(
            &mut model,
            &stems,
            &GraTrainConfig {
                tier: Tier::Lite,
                sample_rate_hz: sr,
                oversample_factor: 1,
                is_stereo: false,
                steps: 4,
                lr: 3.0e-2,
                row_mask: Some(GraRowPartitionMask::for_tier(Tier::Lite)),
                parallel: ParallelRunnerConfig::with_threads(2),
                ..GraTrainConfig::default()
            },
        )
        .unwrap();
        let lite_eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            allow_mono_4lane: true,
            ..SonaV5EvalConfig::default()
        };
        let (xi_hi, _) = fill_xi_from_controls_f64(&model.controls, &u_hi);
        let (_, gra81_lite_before) = eval_gra_static_forward_f64(&lite_res.gra, &xi_hi);
        let mut eff_m_before = model.clone();
        let mut eff_c_before = lite_eval_cfg;
        apply_gra_81_ctrl_latch_into(
            &model,
            &lite_eval_cfg,
            &gra81_lite_before,
            &mut eff_m_before,
            &mut eff_c_before,
        );
        let lite_out_before =
            crate::solver::eval::eval_v5_model_forward(&eff_m_before, &dry, &dry, &eff_c_before)
                .unwrap();

        for tier in [Tier::Full, Tier::Pro] {
            let mut m_1t = model.clone();
            let mut m_2t = model.clone();
            let r_1t = train_gra_hypernetwork_end_to_end(
                &mut m_1t,
                &stems,
                &GraTrainConfig {
                    tier,
                    sample_rate_hz: sr,
                    oversample_factor: 1,
                    is_stereo: false,
                    steps: 4,
                    lr: 3.0e-2,
                    row_mask: Some(GraRowPartitionMask::for_tier(tier)),
                    parallel: ParallelRunnerConfig::with_threads(1),
                    ..GraTrainConfig::default()
                },
            )
            .unwrap();
            let r_2t = train_gra_hypernetwork_end_to_end(
                &mut m_2t,
                &stems,
                &GraTrainConfig {
                    tier,
                    sample_rate_hz: sr,
                    oversample_factor: 1,
                    is_stereo: false,
                    steps: 4,
                    lr: 3.0e-2,
                    row_mask: Some(GraRowPartitionMask::for_tier(tier)),
                    parallel: ParallelRunnerConfig::with_threads(2),
                    ..GraTrainConfig::default()
                },
            )
            .unwrap();
            assert_eq!(r_1t.control_bus_wire, r_2t.control_bus_wire);
            assert!(r_1t.bibo_report.vm_audit_safe);
            model = m_1t;
        }

        let gra_after = GraParamsF64::from_wire(&model.control_bus).unwrap();
        let (_, gra81_lite_after) = eval_gra_static_forward_f64(&gra_after, &xi_hi);
        let mut eff_m_after = model.clone();
        let mut eff_c_after = lite_eval_cfg;
        apply_gra_81_ctrl_latch_into(
            &model,
            &lite_eval_cfg,
            &gra81_lite_after,
            &mut eff_m_after,
            &mut eff_c_after,
        );
        let lite_out_after =
            crate::solver::eval::eval_v5_model_forward(&eff_m_after, &dry, &dry, &eff_c_after)
                .unwrap();
        for i in 0..n {
            assert_eq!(
                lite_out_after.out_l[i].to_bits(),
                lite_out_before.out_l[i].to_bits()
            );
            assert_eq!(
                lite_out_after.out_r[i].to_bits(),
                lite_out_before.out_r[i].to_bits()
            );
        }
    }
}
