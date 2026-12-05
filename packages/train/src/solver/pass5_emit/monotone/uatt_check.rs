//! Full `8-Domain UATT` adjacent-tier monotonicity verification and non-destructive repair
//! at `Pass 5` exit (`ref[qual.uatt.eight-domains]`, `ref[qual.tiers.benchmark-matrix]`).

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::perceptual::{UattEvaluator, UattTierSummary, is_uatt_pair_monotone};

use super::super::super::model::{SonaModelF64, TierReadoutPrefixF64};
use super::helpers::{
    MonotoneEvalCtx, MonotoneState, TIER_FIRS, TIER_KAUTZ, TIER_LANES, blend_override_toward,
    commit_dirty_eval, materialize_tier_overrides, others_intact, re_eval_dirty, re_eval_with_ctx,
    snap_override_fp16_slice, tier_lufs_and_trim_ok,
};

const UATT_TIERS: [Tier; 4] = [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra];
const UATT_MIN_EVAL_SAMPLES: usize = 64;
const UATT_REPAIR_ALPHAS: &[f64] = &[0.75, 0.50, 0.25, 0.10, 0.0];

type TierUattSummaries = [UattTierSummary; 4];

pub(super) struct UattPairCheckers {
    eval: UattEvaluator,
    is_stereo: bool,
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
        let is_stereo = eval.config.stereo_out;
        let dry: Vec<f64> = if is_stereo && !eval.config.single_input {
            eval.in_l32[warmup..len]
                .iter()
                .zip(&eval.in_r32[warmup..len])
                .map(|(&l, &r)| 0.5 * (f64::from(l) + f64::from(r)))
                .collect()
        } else {
            eval.in_l32[warmup..len]
                .iter()
                .map(|&v| f64::from(v))
                .collect()
        };
        let tgt_r = if is_stereo {
            &eval.target_r[warmup..len]
        } else {
            &eval.target_l[warmup..len]
        };
        let uatt = UattEvaluator::new(&dry, &eval.target_l[warmup..len], tgt_r, sr, 0.0, is_stereo)
            .ok()?;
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
        let mr = if self.is_stereo {
            &render.1[self.warmup..self.len]
        } else {
            &render.0[self.warmup..self.len]
        };
        self.eval.evaluate_with_workspace(
            tier,
            &render.0[self.warmup..self.len],
            mr,
            false,
            &mut ws,
        )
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

    pub(super) fn evaluate_dirty_tiers(
        &self,
        prev: &TierUattSummaries,
        dirty: &[Option<(Vec<f64>, Vec<f64>)>; 4],
    ) -> Result<TierUattSummaries, TrainError> {
        let mut next = prev.clone();
        for (ti, slot) in dirty.iter().enumerate() {
            if let Some(render) = slot.as_ref() {
                next[ti] = self.evaluate_tier(ti, render)?;
            }
        }
        Ok(next)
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

fn pair_monotone_from_summaries(sums: &TierUattSummaries) -> [bool; 4] {
    let mut pair_ok = [true; 4];
    for t in 1..4 {
        pair_ok[t] = is_uatt_pair_monotone(&sums[t - 1], &sums[t]);
    }
    pair_ok
}

fn combined_pair_pass_count(cert_mono: &[bool; 4], uatt_mono: &[bool; 4]) -> usize {
    (1..4).filter(|&i| cert_mono[i] && uatt_mono[i]).count()
}

fn mask_override_to_parent_tier(ov: &mut TierReadoutPrefixF64, parent_tier_idx: usize) {
    for lane in &mut ov.w_ro[TIER_LANES[parent_tier_idx]..40] {
        *lane = [0.0; 12];
    }
    ov.fir_l[TIER_FIRS[parent_tier_idx]..].fill(0.0);
    ov.fir_r[TIER_FIRS[parent_tier_idx]..].fill(0.0);
    for k in TIER_KAUTZ[parent_tier_idx]..ov.kautz_c_re_l.len() {
        ov.kautz_c_re_l[k] = 0.0;
        ov.kautz_c_im_l[k] = 0.0;
        ov.kautz_c_re_r[k] = 0.0;
        ov.kautz_c_im_r[k] = 0.0;
    }
}

fn blend_tier_toward_parent(
    cand: &mut SonaModelF64,
    tier_idx: usize,
    hi_src: &TierReadoutPrefixF64,
    orig_trim_t: f64,
    alpha: f64,
) {
    let mut lo_src = cand.tier_overrides[tier_idx - 1]
        .as_deref()
        .cloned()
        .unwrap_or_default();
    mask_override_to_parent_tier(&mut lo_src, tier_idx - 1);
    if tier_idx == 1 {
        snap_override_fp16_slice(&mut lo_src, 16..32, 0..8, 4..8);
        if alpha == 0.0
            && let Some(ref mut prev) = cand.tier_overrides[0]
        {
            snap_override_fp16_slice(prev, 16..32, 0..8, 4..8);
        }
    } else if tier_idx == 2 {
        snap_override_fp16_slice(&mut lo_src, 16..48, 0..12, 4..12);
        if alpha == 0.0
            && let Some(ref mut prev) = cand.tier_overrides[1]
        {
            snap_override_fp16_slice(prev, 16..48, 0..12, 4..12);
        }
    } else {
        let fir_range = if alpha == 0.0 { 32..96 } else { 48..96 };
        let k_range = if alpha == 0.0 { 8..24 } else { 12..24 };
        snap_override_fp16_slice(&mut lo_src, fir_range.clone(), 0..24, k_range.clone());
        if alpha == 0.0
            && let Some(ref mut prev) = cand.tier_overrides[2]
        {
            snap_override_fp16_slice(prev, fir_range, 0..24, k_range);
        }
    }
    let mut blended = TierReadoutPrefixF64::default();
    blend_override_toward(&mut blended, hi_src, &lo_src, alpha);
    cand.tier_overrides[tier_idx] = Some(Box::new(blended));
    cand.tier_gain_trim[tier_idx] =
        alpha * orig_trim_t + (1.0 - alpha) * cand.tier_gain_trim[tier_idx - 1];
}

struct UattRepairEnv<'a> {
    eval: &'a MonotoneEvalCtx<'a>,
    checkers: &'a UattPairCheckers,
    orig_trims: &'a [f64; 4],
}

fn repair_tier_pair_dirty(
    model: &mut SonaModelF64,
    env: &UattRepairEnv<'_>,
    t: usize,
    require_others_intact: bool,
    state: &mut MonotoneState,
    uatt_sums: &mut TierUattSummaries,
    uatt_ok: &mut [bool; 4],
) -> bool {
    let hi_src = model.tier_overrides[t]
        .as_deref()
        .cloned()
        .unwrap_or_default();
    let base_passes = combined_pair_pass_count(&state.cert.pair_monotone, uatt_ok);
    for &alpha in UATT_REPAIR_ALPHAS {
        let mut cand = model.clone();
        blend_tier_toward_parent(&mut cand, t, &hi_src, env.orig_trims[t], alpha);
        let dirty_mask = (1_u8 << t) | (1_u8 << (t - 1));
        let Ok(res) = re_eval_dirty(&mut cand, env.eval, state, dirty_mask) else {
            continue;
        };
        let ultra_preserved = (t == 3 && !state.cert.tier_reports[3].meets_floor)
            || res.cert.tier_reports[3].besr_db
                <= state.cert.tier_reports[3].besr_db + if t == 3 { 0.5 } else { 0.1 };
        let others_ok = !require_others_intact || others_intact(&state.cert, &res.cert, t);
        let trim_range = if t == 3 { 1..=3 } else { t..=t };
        let composite_floor_ok =
            !state.cert.tier_reports[t].meets_floor || res.cert.tier_reports[t].meets_floor;
        if !others_ok
            || !ultra_preserved
            || !composite_floor_ok
            || !tier_lufs_and_trim_ok(
                &cand,
                env.orig_trims,
                &res.cert,
                env.eval.config,
                trim_range,
                false,
            )
        {
            continue;
        }
        let Ok(cand_sums) = env
            .checkers
            .evaluate_dirty_tiers(uatt_sums, &res.dirty_renders)
        else {
            continue;
        };
        let cand_uatt = pair_monotone_from_summaries(&cand_sums);
        let cand_passes = combined_pair_pass_count(&res.cert.pair_monotone, &cand_uatt);
        let target_ok = res.cert.pair_monotone[t] && cand_uatt[t];
        if (target_ok || cand_passes > base_passes) && commit_dirty_eval(state, res).is_ok() {
            *model = cand;
            *uatt_sums = cand_sums;
            *uatt_ok = cand_uatt;
            return true;
        }
    }
    false
}

pub(super) fn repair_uatt_pair_violations(
    model: &mut SonaModelF64,
    eval: &MonotoneEvalCtx<'_>,
    mut state: MonotoneState,
) -> Result<MonotoneState, TrainError> {
    let Some(checkers) = UattPairCheckers::try_new(eval, model.sample_rate_hz) else {
        return Ok(state);
    };
    let mut uatt_sums = checkers.evaluate_all_tiers(&state.final_bundle.renders)?;
    let mut uatt_ok = pair_monotone_from_summaries(&uatt_sums);
    if state.cert.pair_monotone[1..].iter().all(|&m| m) && uatt_ok[1..].iter().all(|&ok| ok) {
        return Ok(state);
    }

    let orig_trims = model.tier_gain_trim;
    materialize_tier_overrides(model);
    if let Ok((b, bdl, c)) = re_eval_with_ctx(model, eval) {
        state.final_bin = b;
        state.final_bundle = bdl;
        state.cert = c;
        uatt_sums = checkers.evaluate_all_tiers(&state.final_bundle.renders)?;
        uatt_ok = pair_monotone_from_summaries(&uatt_sums);
    }

    let env = UattRepairEnv {
        eval,
        checkers: &checkers,
        orig_trims: &orig_trims,
    };
    for _round in 0..2 {
        if uatt_ok[1..].iter().all(|&ok| ok) {
            break;
        }
        let mut changed = false;
        for t in 1..=3 {
            if state.cert.pair_monotone[t] && uatt_ok[t] {
                continue;
            }
            changed |= repair_tier_pair_dirty(
                model,
                &env,
                t,
                true,
                &mut state,
                &mut uatt_sums,
                &mut uatt_ok,
            );
        }
        if !changed {
            break;
        }
    }

    // When `t == 3` (`Ultra`) shifts `lufs_ultra`, recalibrating lower tier LUFS trims can
    // invalidate `Lite <= Full`; run one bounded top-down then bottom-up dirty sweep.
    if !state.cert.pair_monotone[1..].iter().all(|&ok| ok) || !uatt_ok[1..].iter().all(|&ok| ok) {
        for t in (1..=3).rev() {
            if state.cert.pair_monotone[t] && uatt_ok[t] {
                continue;
            }
            let _ = repair_tier_pair_dirty(
                model,
                &env,
                t,
                false,
                &mut state,
                &mut uatt_sums,
                &mut uatt_ok,
            );
        }
        for t in 1..=3 {
            if state.cert.pair_monotone[t] && uatt_ok[t] {
                continue;
            }
            let _ = repair_tier_pair_dirty(
                model,
                &env,
                t,
                false,
                &mut state,
                &mut uatt_sums,
                &mut uatt_ok,
            );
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
        assert!(checker.is_stereo);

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
