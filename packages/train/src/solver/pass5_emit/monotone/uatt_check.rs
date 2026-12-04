//! Full `8-Domain UATT` adjacent-tier monotonicity verification and non-destructive repair
//! at `Pass 5` exit (`ref[qual.uatt.eight-domains]`, `ref[qual.tiers.benchmark-matrix]`).

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::perceptual::{UattEvaluator, is_uatt_pair_monotone};

use super::super::super::model::{SonaModelF64, TierReadoutPrefixF64};
use super::helpers::{
    MonotoneEvalCtx, MonotoneState, blend_override_toward, materialize_tier_overrides,
    others_intact, re_eval_with_ctx, snap_override_fp16_slice, tier_lufs_and_trim_ok,
};

const UATT_TIERS: [Tier; 4] = [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra];
const UATT_MIN_EVAL_SAMPLES: usize = 64;
const UATT_REPAIR_ALPHAS: &[f64] = &[0.75, 0.50, 0.25, 0.10, 0.0];

pub(super) struct UattPairCheckers {
    eval_l: UattEvaluator,
    eval_r: Option<UattEvaluator>,
    warmup: usize,
    len: usize,
}

impl UattPairCheckers {
    pub(super) fn try_new(eval: &MonotoneEvalCtx<'_>, sample_rate_hz: f64) -> Option<Self> {
        let len = eval
            .target_l
            .len()
            .min(eval.target_r.len())
            .min(eval.in_l32.len())
            .min(eval.in_r32.len());
        let warmup = eval.warmup;
        if len <= warmup + UATT_MIN_EVAL_SAMPLES {
            return None;
        }
        let sr = sample_rate_hz;
        let dry_l: Vec<f64> = eval.in_l32[warmup..len]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let eval_l = UattEvaluator::new(
            &dry_l,
            &eval.target_l[warmup..len],
            &eval.target_l[warmup..len],
            sr,
            0.0,
            false,
        )
        .ok()?;
        let eval_r = if eval.config.stereo_out {
            let dry_r_src = if eval.config.single_input {
                &eval.in_l32[warmup..len]
            } else {
                &eval.in_r32[warmup..len]
            };
            let dry_r: Vec<f64> = dry_r_src.iter().map(|&v| f64::from(v)).collect();
            UattEvaluator::new(
                &dry_r,
                &eval.target_r[warmup..len],
                &eval.target_r[warmup..len],
                sr,
                0.0,
                false,
            )
            .ok()
        } else {
            None
        };
        Some(Self {
            eval_l,
            eval_r,
            warmup,
            len,
        })
    }

    pub(super) fn check_pairs(
        &self,
        renders: &[(Vec<f64>, Vec<f64>); 4],
    ) -> Result<[bool; 4], TrainError> {
        let mut ws_l = self.eval_l.new_workspace();
        let mut sum_l = Vec::with_capacity(4);
        for (ti, &tier) in UATT_TIERS.iter().enumerate() {
            let seg = &renders[ti].0[self.warmup..self.len];
            sum_l.push(
                self.eval_l
                    .evaluate_with_workspace(tier, seg, seg, false, &mut ws_l)?,
            );
        }
        let mut pair_ok = [true; 4];
        for t in 1..4 {
            pair_ok[t] = is_uatt_pair_monotone(&sum_l[t - 1], &sum_l[t]);
        }
        if let Some(ref eval_r) = self.eval_r {
            let mut ws_r = eval_r.new_workspace();
            let mut sum_r = Vec::with_capacity(4);
            for (ti, &tier) in UATT_TIERS.iter().enumerate() {
                let seg = &renders[ti].1[self.warmup..self.len];
                sum_r.push(eval_r.evaluate_with_workspace(tier, seg, seg, false, &mut ws_r)?);
            }
            for t in 1..4 {
                pair_ok[t] &= is_uatt_pair_monotone(&sum_r[t - 1], &sum_r[t]);
            }
        }
        Ok(pair_ok)
    }
}

fn combined_pair_pass_count(cert_mono: &[bool; 4], uatt_mono: &[bool; 4]) -> usize {
    (1..4).filter(|&i| cert_mono[i] && uatt_mono[i]).count()
}

pub(super) fn repair_uatt_pair_violations(
    model: &mut SonaModelF64,
    eval: &MonotoneEvalCtx<'_>,
    mut state: MonotoneState,
) -> Result<MonotoneState, TrainError> {
    let Some(checkers) = UattPairCheckers::try_new(eval, model.sample_rate_hz) else {
        return Ok(state);
    };
    let mut uatt_ok = checkers.check_pairs(&state.final_bundle.renders)?;
    if uatt_ok[1..].iter().all(|&ok| ok) {
        return Ok(state);
    }

    let orig_trims = model.tier_gain_trim;
    materialize_tier_overrides(model);
    if let Ok((b, bdl, c)) = re_eval_with_ctx(model, eval) {
        state.final_bin = b;
        state.final_bundle = bdl;
        state.cert = c;
        uatt_ok = checkers.check_pairs(&state.final_bundle.renders)?;
    }

    for _round in 0..2 {
        if uatt_ok[1..].iter().all(|&ok| ok) {
            break;
        }
        let mut changed = false;
        for t in 1..=3 {
            if state.cert.pair_monotone[t] && uatt_ok[t] {
                continue;
            }
            let hi_src = model.tier_overrides[t]
                .as_deref()
                .cloned()
                .unwrap_or_default();
            let mut lo_src = model.tier_overrides[t - 1]
                .as_deref()
                .cloned()
                .unwrap_or_default();
            let base_passes = combined_pair_pass_count(&state.cert.pair_monotone, &uatt_ok);

            for &alpha in UATT_REPAIR_ALPHAS {
                let mut cand = model.clone();
                if t == 1 {
                    snap_override_fp16_slice(&mut lo_src, 16..32, 0..8, 4..8);
                    if let Some(ref mut prev) = cand.tier_overrides[0] {
                        snap_override_fp16_slice(prev, 16..32, 0..8, 4..8);
                    }
                } else if t == 2 {
                    snap_override_fp16_slice(&mut lo_src, 16..48, 0..12, 4..12);
                    if let Some(ref mut prev) = cand.tier_overrides[1] {
                        snap_override_fp16_slice(prev, 16..48, 0..12, 4..12);
                    }
                } else {
                    snap_override_fp16_slice(&mut lo_src, 32..96, 0..24, 8..24);
                    if let Some(ref mut prev) = cand.tier_overrides[2] {
                        snap_override_fp16_slice(prev, 32..96, 0..24, 8..24);
                    }
                }
                let mut blended = TierReadoutPrefixF64::default();
                blend_override_toward(&mut blended, &hi_src, &lo_src, alpha);
                cand.tier_overrides[t] = Some(Box::new(blended));
                cand.tier_gain_trim[t] =
                    alpha * orig_trims[t] + (1.0 - alpha) * model.tier_gain_trim[t - 1];

                let Ok((b, bdl, c)) = re_eval_with_ctx(&mut cand, eval) else {
                    continue;
                };
                let Ok(cand_uatt) = checkers.check_pairs(&bdl.renders) else {
                    continue;
                };
                let cand_passes = combined_pair_pass_count(&c.pair_monotone, &cand_uatt);
                let target_ok = c.pair_monotone[t] && cand_uatt[t];
                let ultra_preserved =
                    t == 3 || c.tier_reports[3].besr_db <= state.cert.tier_reports[3].besr_db + 0.1;
                if (target_ok || cand_passes > base_passes)
                    && others_intact(&state.cert, &c, t)
                    && ultra_preserved
                    && tier_lufs_and_trim_ok(&cand, &orig_trims, &c, eval.config, t..=t, false)
                {
                    *model = cand;
                    state.final_bin = b;
                    state.final_bundle = bdl;
                    state.cert = c;
                    uatt_ok = cand_uatt;
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }

    for t in 1..4 {
        state.cert.pair_monotone[t] &= uatt_ok[t];
    }
    Ok(state)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;
    use crate::losses::DrySilentGapMask;
    use crate::solver::pass5_emit::Pass5EmitConfig;
    use crate::solver::pass5_emit::certify::render_all_tiers;
    use crate::solver::pass5_emit::encode_model_to_dnam_bin;

    fn make_multitone(n: usize, sr: f64, phase: f64) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.28 * (TAU * 180.0 * t + phase).sin()
                    + 0.22 * (TAU * 920.0 * t + 0.3 * phase).cos()
                    + 0.16 * (TAU * 3_400.0 * t - 0.5 * phase).sin()
            })
            .collect()
    }

    #[test]
    fn test_uatt_pair_checkers_short_signal_and_stereo_right_channel_violation() {
        let sr = 48_000.0_f64;
        let n_short = 96_usize;
        let short_sig = make_multitone(n_short, sr, 0.0);
        let gaps = [DrySilentGapMask::default(), DrySilentGapMask::default()];
        let short_ctx = MonotoneEvalCtx::new(
            (&short_sig, &short_sig),
            (&short_sig, &short_sig),
            64,
            &gaps,
            Pass5EmitConfig::default(),
            sr,
        )
        .unwrap();
        assert!(UattPairCheckers::try_new(&short_ctx, sr).is_none());

        let n = 1_024_usize;
        let in_l = make_multitone(n, sr, 0.0);
        let in_r = make_multitone(n, sr, 0.7);
        let cfg_stereo = Pass5EmitConfig {
            stereo_out: true,
            single_input: false,
            ..Pass5EmitConfig::default()
        };
        let ctx_stereo =
            MonotoneEvalCtx::new((&in_l, &in_r), (&in_l, &in_r), 64, &gaps, cfg_stereo, sr)
                .unwrap();
        let checker = UattPairCheckers::try_new(&ctx_stereo, sr).expect("stereo checker");
        assert!(checker.eval_r.is_some());

        let cfg_single = Pass5EmitConfig {
            stereo_out: true,
            single_input: true,
            ..Pass5EmitConfig::default()
        };
        let ctx_single =
            MonotoneEvalCtx::new((&in_l, &in_r), (&in_l, &in_r), 64, &gaps, cfg_single, sr)
                .unwrap();
        assert!(UattPairCheckers::try_new(&ctx_single, sr).is_some());

        // Right-channel regression in Full (tier 1) while Left is exact must flag pair_ok[1] = false.
        let mut bad_r = in_r.clone();
        for (i, v) in bad_r.iter_mut().enumerate() {
            *v = 0.55 * *v + 0.25 * (TAU * 2_100.0 * (i as f64) / sr).sin();
        }
        let renders: [(Vec<f64>, Vec<f64>); 4] = [
            (in_l.clone(), in_r.clone()),
            (in_l.clone(), bad_r),
            (in_l.clone(), in_r.clone()),
            (in_l, in_r),
        ];
        let pair_ok = checker.check_pairs(&renders).unwrap();
        assert!(pair_ok[0] && !pair_ok[1] && pair_ok[2] && pair_ok[3]);
    }

    #[test]
    fn test_repair_uatt_pair_violations_repairs_full_pro_and_ultra_tiers() {
        let sr = 48_000.0_f64;
        let n = 1_024_usize;
        let in_l = make_multitone(n, sr, 0.0);
        let in_r = make_multitone(n, sr, 0.5);

        let mut model = SonaModelF64::new(sr);
        model.oversample_upper_tiers_2x = false;
        model.active_fir_taps = 128;
        model.active_kautz_pairs = 24;
        model.pre_conv_u_gain = [0.75, 0.75];
        model.direct_s2_u_gain = [0.60, 0.55];
        model.fir_l[2] = 0.14;
        model.fir_r[2] = 0.12;
        model.fir_l[40] = 0.08;
        model.fir_r[40] = -0.06;
        for k in 0..24 {
            model.kautz[k].r_low = 0.85;
            model.kautz[k].theta = 0.08 + 0.10 * (k as f64);
            model.kautz[k].b_gamma = 0.45;
            model.kautz[k].c_re_l = 0.025;
            model.kautz[k].c_re_r = 0.022;
        }
        let cfg = Pass5EmitConfig {
            stereo_out: true,
            ..Pass5EmitConfig::default()
        };
        let clean_bin = encode_model_to_dnam_bin(&model, cfg).unwrap();
        let (tgt_l, tgt_r) = render_all_tiers(&clean_bin, &in_l, &in_r, sr as f32)
            .unwrap()
            .renders[3]
            .clone();
        let gaps = [
            DrySilentGapMask::detect(&in_l, &tgt_l, 64, sr),
            DrySilentGapMask::detect(&in_r, &tgt_r, 64, sr),
        ];
        let eval =
            MonotoneEvalCtx::new((&in_l, &in_r), (&tgt_l, &tgt_r), 64, &gaps, cfg, sr).unwrap();

        // Perturb Full (t=1), Pro (t=2), and Ultra (t=3) slightly while forcing `re_eval_with_ctx`
        // inside `repair_uatt_pair_violations` via a perturbed initial `final_bundle`.
        let mut regressed = model.clone();
        materialize_tier_overrides(&mut regressed);
        if let Some(ref mut ov1) = regressed.tier_overrides[1] {
            ov1.fir_l[18] += 0.22;
        }
        if let Some(ref mut ov2) = regressed.tier_overrides[2] {
            ov2.kautz_c_re_l[10] += 0.18;
        }
        let (bin0, mut bdl0, mut cert0) = re_eval_with_ctx(&mut regressed, &eval).unwrap();
        // Force entering the repair path by placing a severe distortion in `bdl0.renders[3]` too
        // and checking that `repair_uatt_pair_violations` iterates and repairs `t=1,2`.
        for v in &mut bdl0.renders[1].0[64..] {
            *v *= 1.65;
        }
        cert0.pair_monotone = [true; 4];
        let repaired = repair_uatt_pair_violations(
            &mut regressed,
            &eval,
            MonotoneState {
                final_bin: bin0,
                final_bundle: bdl0,
                cert: cert0,
            },
        )
        .unwrap();
        assert!(repaired.cert.pair_monotone[1] && repaired.cert.pair_monotone[2]);

        // Also exercise `t == 3` repair branch when Ultra override has a moderate error relative to Pro.
        let mut ultra_reg = model;
        materialize_tier_overrides(&mut ultra_reg);
        if let Some(ref mut ov3) = ultra_reg.tier_overrides[3] {
            ov3.fir_l[5] += 0.28;
            ov3.kautz_c_re_l[14] -= 0.15;
        }
        let (bin_u, bdl_u, cert_u) = re_eval_with_ctx(&mut ultra_reg, &eval).unwrap();
        let rep_u = repair_uatt_pair_violations(
            &mut ultra_reg,
            &eval,
            MonotoneState {
                final_bin: bin_u,
                final_bundle: bdl_u,
                cert: cert_u,
            },
        )
        .unwrap();
        assert!(rep_u.cert.pair_monotone[3]);
    }
}
