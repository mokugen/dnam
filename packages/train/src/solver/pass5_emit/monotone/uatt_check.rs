//! Repeatability-aware `8-Domain UATT` adjacent-tier monotonicity verification at `Pass 5` exit
//! (`SPEC.md` §3.5, `ref[qual.uatt.eight-domains]`, `ref[qual.tiers.benchmark-matrix]`).

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::perceptual::loss::build_dry_guide_signal;
use crate::perceptual::uatt::RepeatabilityBaseline;
use crate::perceptual::{UattEvaluator, UattTierSummary, is_uatt_pair_monotone};

use super::helpers::MonotoneEvalCtx;

const UATT_TIERS: [Tier; 4] = [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra];
const UATT_MIN_EVAL_SAMPLES: usize = 64;

pub(super) type TierUattSummaries = [UattTierSummary; 4];

pub(super) struct UattPairCheckers {
    eval: UattEvaluator,
    is_stereo: bool,
    warmup: usize,
    len: usize,
}

impl UattPairCheckers {
    pub(super) fn try_new(
        eval: &MonotoneEvalCtx<'_>,
        sample_rate_hz: f64,
        repeatability: Option<&RepeatabilityBaseline>,
    ) -> Option<Self> {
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
        let is_stereo = eval.config.stereo_out;
        let in_l64: Vec<f64> = eval.in_l32[warmup..len]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let in_r64: Vec<f64> = eval.in_r32[warmup..len]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let dry = build_dry_guide_signal(&in_l64, &in_r64, eval.config.single_input);
        let tgt_l = &eval.target_l[warmup..len];
        let tgt_r = if is_stereo {
            &eval.target_r[warmup..len]
        } else {
            tgt_l
        };
        let uatt = match repeatability {
            Some(rep) => UattEvaluator::with_baseline(
                &dry,
                tgt_l,
                tgt_r,
                sample_rate_hz,
                rep.clone(),
                is_stereo,
            )
            .ok()?,
            None => UattEvaluator::new(&dry, tgt_l, tgt_r, sample_rate_hz, 0.0, is_stereo).ok()?,
        };
        Some(Self {
            eval: uatt,
            is_stereo,
            warmup,
            len,
        })
    }

    pub(super) fn evaluate_tier(
        &self,
        tier_idx: usize,
        render: &(Vec<f64>, Vec<f64>),
    ) -> Result<UattTierSummary, TrainError> {
        let tier = UATT_TIERS[tier_idx];
        let mut ws = self.eval.new_workspace();
        let ml = &render.0[self.warmup..self.len];
        let mr = if self.is_stereo {
            &render.1[self.warmup..self.len]
        } else {
            ml
        };
        self.eval
            .evaluate_with_workspace(tier, ml, mr, false, &mut ws)
    }

    pub(super) fn evaluate_all_tiers(
        &self,
        renders: &[(Vec<f64>, Vec<f64>); 4],
    ) -> Result<TierUattSummaries, TrainError> {
        let mut ws = self.eval.new_workspace();
        let mut sums = Vec::with_capacity(4);
        for (ti, &tier) in UATT_TIERS.iter().enumerate() {
            let ml = &renders[ti].0[self.warmup..self.len];
            let mr = if self.is_stereo {
                &renders[ti].1[self.warmup..self.len]
            } else {
                ml
            };
            sums.push(
                self.eval
                    .evaluate_with_workspace(tier, ml, mr, false, &mut ws)?,
            );
        }
        let mut iter = sums.into_iter();
        Ok(core::array::from_fn(|_| iter.next().expect("4 tiers")))
    }

    #[cfg(test)]
    pub(super) fn check_pairs(
        &self,
        renders: &[(Vec<f64>, Vec<f64>); 4],
    ) -> Result<[bool; 4], TrainError> {
        let sums = self.evaluate_all_tiers(renders)?;
        Ok(pair_monotone_from_summaries(&sums))
    }
}

pub(super) fn pair_monotone_from_summaries(sums: &TierUattSummaries) -> [bool; 4] {
    let mut pair_ok = [true; 4];
    for t in 1..4 {
        pair_ok[t] = is_uatt_pair_monotone(&sums[t - 1], &sums[t]);
    }
    pair_ok
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;
    use crate::losses::DrySilentGapMask;
    use crate::solver::pass5_emit::Pass5EmitConfig;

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
        assert!(UattPairCheckers::try_new(&short_ctx, sr, None).is_none());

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
        let checker = UattPairCheckers::try_new(&ctx_stereo, sr, None).expect("stereo checker");
        assert!(checker.is_stereo);

        let cfg_single = Pass5EmitConfig {
            stereo_out: true,
            single_input: true,
            ..Pass5EmitConfig::default()
        };
        let ctx_single =
            MonotoneEvalCtx::new((&in_l, &in_r), (&in_l, &in_r), 64, &gaps, cfg_single, sr)
                .unwrap();
        assert!(UattPairCheckers::try_new(&ctx_single, sr, None).is_some());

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
    fn test_uatt_pair_checkers_propagates_repeatability_baseline_and_single_input_dry_guide() {
        let sr = 48_000.0_f64;
        let n = 1_024_usize;
        let in_l = make_multitone(n, sr, 0.0);
        let in_r = vec![0.0_f64; n];
        let tgt_l = in_l.clone();
        let tgt_r = in_l.clone();
        let gaps = [DrySilentGapMask::default(), DrySilentGapMask::default()];

        let mut rep = RepeatabilityBaseline::deterministic(0.25, sr, 1.0e-5);
        rep.mean_gamma_phase = 0.08;
        rep.reg_rep_diff_e = [0.25; 3];
        let cfg = Pass5EmitConfig {
            stereo_out: true,
            single_input: true,
            ..Pass5EmitConfig::default()
        };
        let ctx = MonotoneEvalCtx::with_repeatability(
            (&in_l, &in_r),
            (&tgt_l, &tgt_r),
            64,
            &gaps,
            cfg,
            sr,
            Some(&rep),
        )
        .unwrap();
        let checker =
            UattPairCheckers::try_new(&ctx, sr, ctx.repeatability).expect("repeatability checker");
        assert!((checker.eval.baseline().mean_gamma_phase - 0.08).abs() < 1.0e-12);
        assert_eq!(checker.eval.baseline().reg_rep_diff_e, [0.25; 3]);

        let sum = checker
            .evaluate_tier(0, &(tgt_l.clone(), tgt_r.clone()))
            .unwrap();
        assert!((sum.phase_coherence - 0.08).abs() < 1.0e-12);
        let pair_ok = checker
            .check_pairs(&[
                (tgt_l.clone(), tgt_r.clone()),
                (tgt_l.clone(), tgt_r.clone()),
                (tgt_l.clone(), tgt_r.clone()),
                (tgt_l, tgt_r),
            ])
            .unwrap();
        assert_eq!(pair_ok, [true; 4]);
    }
}
