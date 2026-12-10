//! Linear-residual Pass-3 VarPro fallback preserving converged `CoreQuad` nonlinear readouts
//! (`w_ro[..][6..12]`) against linear `FIR` collinearity across all four causal tiers.

use crate::error::TrainError;
use crate::perceptual::is_phase_coherent;
use crate::runner::TrainRunner;

use super::super::model::{SonaModelF64, StereoTrainingPairs, TierReadoutPrefixF64};
use super::super::pass2_opt::eval::eval_model_pass2_audio_with_checkpoints;
use super::super::pass2_opt::theta::TIER_QUADS;
use super::super::pass2_opt::varpro_sync::materialize_tier_view;
use super::pre_conv_proj;
use super::{Pass3VarProOptions, Pass3VarProReport, StereoVarProPairs, pipeline};

fn render_nonlinear_core_only(
    runner: &TrainRunner,
    model: &SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    q_count: usize,
) -> Result<(Vec<f64>, Vec<f64>), TrainError> {
    let n = pairs.aligned_len();
    let mut nl_only = model.clone();
    nl_only.direct_s2_u_gain = [0.0; 2];
    nl_only.direct_s2_hp_gain = [0.0; 2];
    nl_only.fir_l.fill(0.0);
    nl_only.fir_r.fill(0.0);
    for kz in &mut nl_only.kautz {
        kz.c_re_l = 0.0;
        kz.c_im_l = 0.0;
        kz.c_re_r = 0.0;
        kz.c_im_r = 0.0;
    }
    let buf = eval_model_pass2_audio_with_checkpoints(
        runner,
        &nl_only,
        &pairs.in_l[..n],
        &pairs.in_r[..n],
        q_count,
        false,
    )?;
    Ok((buf.pred_l, buf.pred_r))
}

fn solve_linear_residual_base_model(
    runner: &TrainRunner,
    pre_nl: &SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    w: usize,
    q_count: usize,
    options: Pass3VarProOptions,
) -> Result<(SonaModelF64, Pass3VarProReport, usize), TrainError> {
    let n = pairs.aligned_len();
    let (nl_l, nl_r) = render_nonlinear_core_only(runner, pre_nl, pairs, q_count)?;
    let res_l: Vec<f64> = (0..n).map(|t| pairs.target_l[t] - nl_l[t]).collect();
    let res_r: Vec<f64> = (0..n).map(|t| pairs.target_r[t] - nl_r[t]).collect();
    let mut m_lin = pre_nl.clone();
    m_lin.w_ro = [[0.0; 12]; 40];
    m_lin.tier_overrides = [None, None, None, None];
    for q in m_lin.core_quads.iter_mut() {
        q.tone_lp = [0.0; 4];
        q.tone_bp = [0.0; 4];
        q.tone_hp = [0.0; 4];
        q.tone_ap = [0.0; 4];
        q.tone_dir = [0.0; 4];
        q.adaa_drive = [0.0; 4];
    }
    let res_pairs = StereoTrainingPairs {
        in_l: &pairs.in_l[..n],
        in_r: &pairs.in_r[..n],
        target_l: &res_l,
        target_r: &res_r,
    };
    let lin_opts = Pass3VarProOptions {
        suppress_direct_s2_linear: false,
        suppress_post_core_lane_mask: u64::MAX,
        ..options
    };
    let (rep, outcome) =
        pipeline::run_pass3_varpro_readout_inner(runner, &mut m_lin, &res_pairs, w, lin_opts)?;
    let refined_rep = pre_conv_proj::maybe_refine_with_pre_conv_projection(
        runner,
        &mut m_lin,
        StereoVarProPairs {
            in_l: res_pairs.in_l,
            in_r: res_pairs.in_r,
            target_l: res_pairs.target_l,
            target_r: res_pairs.target_r,
        },
        w,
        rep,
        &outcome,
        options,
    )?;
    Ok((m_lin, refined_rep, n))
}

fn snapshot_lin_prefix(m: &SonaModelF64, w_ro: [[f64; 12]; 40]) -> Box<TierReadoutPrefixF64> {
    let mut pfx = TierReadoutPrefixF64 {
        pre_conv_u_gain: m.pre_conv_u_gain,
        pre_conv_hp_gain: m.pre_conv_hp_gain,
        direct_s2_u_gain: m.direct_s2_u_gain,
        direct_s2_hp_gain: m.direct_s2_hp_gain,
        w_ro,
        fir_l: m.fir_l,
        fir_r: m.fir_r,
        ..Default::default()
    };
    for (k, kp) in m.kautz.iter().enumerate() {
        pfx.kautz_b_gamma[k] = kp.b_gamma;
        pfx.kautz_c_re_l[k] = kp.c_re_l;
        pfx.kautz_c_im_l[k] = kp.c_im_l;
        pfx.kautz_c_re_r[k] = kp.c_re_r;
        pfx.kautz_c_im_r[k] = kp.c_im_r;
    }
    Box::new(pfx)
}

pub(super) fn try_pass3_linear_residual_preserving_core_wro(
    runner: &TrainRunner,
    pre_nl: &SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    w: usize,
    options: Pass3VarProOptions,
) -> Result<Option<(SonaModelF64, Pass3VarProReport)>, TrainError> {
    let n = pairs.aligned_len();
    if !is_phase_coherent(options.phase_coherence) || n <= w + 16 {
        return Ok(None);
    }
    let (mut m_lin, report, _) =
        solve_linear_residual_base_model(runner, pre_nl, pairs, w, TIER_QUADS[3], options)?;

    if pre_nl.sample_rate_hz <= 192_000.0 {
        let mut pre_lite = pre_nl.clone();
        pre_lite.active_fir_taps = pre_lite
            .active_fir_taps
            .min(dnam_vm::Tier::Lite.early_fir_taps());
        pre_lite.active_kautz_pairs = pre_lite
            .active_kautz_pairs
            .min(dnam_vm::Tier::Lite.kautz_pairs());
        if let Some(ref ov0) = pre_nl.tier_overrides[0] {
            pre_lite.w_ro[..16].copy_from_slice(&ov0.w_ro[..16]);
        }
        let (mut m_lite, _, _) =
            solve_linear_residual_base_model(runner, &pre_lite, pairs, w, TIER_QUADS[0], options)?;
        let ov0_lin = m_lite.tier_overrides[0]
            .take()
            .unwrap_or_else(|| snapshot_lin_prefix(&m_lite, pre_lite.w_ro));
        m_lin.tier_overrides[0] = Some(ov0_lin);
    }

    let mut cand = pre_nl.clone();
    cand.ro_pole_48k = m_lin.ro_pole_48k;
    cand.active_fir_taps = m_lin.active_fir_taps;
    cand.pre_conv_u_gain = m_lin.pre_conv_u_gain;
    cand.pre_conv_hp_gain = m_lin.pre_conv_hp_gain;
    cand.direct_s2_u_gain = m_lin.direct_s2_u_gain;
    cand.direct_s2_hp_gain = m_lin.direct_s2_hp_gain;
    cand.fir_l = m_lin.fir_l;
    cand.fir_r = m_lin.fir_r;
    cand.kautz = m_lin.kautz;
    for (ti, slot) in cand.tier_overrides.iter_mut().enumerate() {
        let saved_w_ro = pre_nl.tier_overrides[ti]
            .as_ref()
            .map_or(pre_nl.w_ro, |o| o.w_ro);
        let mut lin_ov = m_lin.tier_overrides[ti]
            .clone()
            .unwrap_or_else(|| snapshot_lin_prefix(&m_lin, saved_w_ro));
        lin_ov.w_ro = saved_w_ro;
        *slot = Some(lin_ov);
    }
    for ti in 1..=2_usize {
        let q_ti = TIER_QUADS[ti];
        let q_hi = TIER_QUADS[3];
        let tail_w_sq: f64 = pre_nl.tier_overrides[3]
            .as_ref()
            .map_or(&pre_nl.w_ro, |o| &o.w_ro)[(q_ti * 4)..(q_hi * 4)]
            .iter()
            .flat_map(|r| r[6..12].iter())
            .map(|v| v * v)
            .sum();
        if tail_w_sq > 1.0e-8 {
            let mut pre_ti = pre_nl.clone();
            pre_ti.active_fir_taps = pre_ti
                .active_fir_taps
                .min(dnam_vm::Tier::ALL[ti].early_fir_taps());
            pre_ti.active_kautz_pairs = pre_ti
                .active_kautz_pairs
                .min(dnam_vm::Tier::ALL[ti].kautz_pairs());
            if let Some(ref ov) = pre_nl.tier_overrides[ti] {
                pre_ti.w_ro[..(q_ti * 4)].copy_from_slice(&ov.w_ro[..(q_ti * 4)]);
            }
            let (mut m_ti, _, _) =
                solve_linear_residual_base_model(runner, &pre_ti, pairs, w, q_ti, options)?;
            let saved_w_ro = pre_nl.tier_overrides[ti]
                .as_ref()
                .map_or(pre_nl.w_ro, |o| o.w_ro);
            let mut ov_ti = m_ti.tier_overrides[ti]
                .take()
                .unwrap_or_else(|| snapshot_lin_prefix(&m_ti, saved_w_ro));
            ov_ti.w_ro = saved_w_ro;
            cand.tier_overrides[ti] = Some(ov_ti);
        }
    }

    let mut out = pre_nl.clone();
    let mut any_tier_improved = false;
    let mut ultra_improved = false;
    let mut out_metrics = [(0.0_f64, 0.0_f64, 0.0_f64); 4];
    let mut out_uatt: [Option<crate::perceptual::uatt::UattFastCertMetrics>; 4] =
        [None, None, None, None];
    let mut cache = crate::perceptual::uatt::UattCertTargetCache::new(
        &pairs.in_l[w..n],
        &pairs.target_l[w..n],
        &pairs.target_r[w..n],
        cand.sample_rate_hz,
        options.external_noise_sq,
    )?;
    for ti in 0..=3_usize {
        let pre_fast = eval_tier_cert_fast(runner, pre_nl, pairs, w, ti, &mut cache, options)?;
        let pre_m = (
            pre_fast.phase_lock_db,
            pre_fast.dyn_env_db,
            pre_fast.tone_ltas_db,
        );
        let cand_fast = eval_tier_cert_fast(runner, &cand, pairs, w, ti, &mut cache, options)?;
        let cand_m = (
            cand_fast.phase_lock_db,
            cand_fast.dyn_env_db,
            cand_fast.tone_ltas_db,
        );
        out_metrics[ti] = pre_m;
        out_uatt[ti] = Some(pre_fast);
        let (pre_pl, pre_dyn, pre_ltas) = pre_m;
        let (cand_pl, cand_dyn, cand_ltas) = cand_m;
        if !cand_pl.is_finite() || !cand_dyn.is_finite() || !cand_ltas.is_finite() {
            continue;
        }
        let dyn_ok = cand_dyn <= pre_dyn + 0.05
            || cand_dyn <= 0.35
            || (pre_ltas > 0.10 && cand_ltas <= 0.10 && cand_dyn <= 0.44);
        let improved_linear = (cand_ltas < pre_ltas - 0.02 && cand_pl <= pre_pl + 0.5)
            || (cand_pl < pre_pl - 0.5 && cand_ltas <= pre_ltas + 0.02);
        if dyn_ok && improved_linear {
            out.tier_overrides[ti] = cand.tier_overrides[ti].clone();
            out_metrics[ti] = cand_m;
            out_uatt[ti] = Some(cand_fast);
            any_tier_improved = true;
            if ti == 3 {
                ultra_improved = true;
            }
        }
    }
    if any_tier_improved {
        if ultra_improved {
            out.ro_pole_48k = cand.ro_pole_48k;
            out.active_fir_taps = cand.active_fir_taps;
            out.pre_conv_u_gain = cand.pre_conv_u_gain;
            out.pre_conv_hp_gain = cand.pre_conv_hp_gain;
            out.direct_s2_u_gain = cand.direct_s2_u_gain;
            out.direct_s2_hp_gain = cand.direct_s2_hp_gain;
            out.fir_l = cand.fir_l;
            out.fir_r = cand.fir_r;
            out.kautz = cand.kautz;
        }
        out.prefix_override_needed[0] = false;
        for ti in 1..=3_usize {
            if out.tier_overrides[ti].is_none() {
                let w_ro = pre_nl.w_ro;
                out.tier_overrides[ti] = Some(snapshot_lin_prefix(pre_nl, w_ro));
            }
            out.prefix_override_needed[ti] = out.tier_overrides[ti].is_some();
        }
    }
    let upper_nl_inert = out.w_ro[16..40]
        .iter()
        .all(|r| r[6..12].iter().all(|&v| v.abs() <= 1.0e-8));
    let has_adj_inversion = (1..=3_usize).any(|k| {
        out_metrics[k].1 > out_metrics[k - 1].1
            || out_metrics[k].2 > out_metrics[k - 1].2
            || out_metrics[k].0 > out_metrics[k - 1].0 + 0.05
    });
    if out.sample_rate_hz > 192_000.0
        && upper_nl_inert
        && has_adj_inversion
        && out_metrics[0].2 <= 0.08
        && out_metrics[0].1 <= 0.42
        && out_metrics[0].0 <= -35.0
    {
        let ov0 = out.tier_overrides[0]
            .as_deref()
            .cloned()
            .unwrap_or_else(|| *snapshot_lin_prefix(&out, out.w_ro));
        out.pre_conv_u_gain = ov0.pre_conv_u_gain;
        out.pre_conv_hp_gain = ov0.pre_conv_hp_gain;
        out.direct_s2_u_gain = ov0.direct_s2_u_gain;
        out.direct_s2_hp_gain = ov0.direct_s2_hp_gain;
        out.w_ro[..16].copy_from_slice(&ov0.w_ro[..16]);
        let lite_taps = dnam_vm::Tier::Lite.early_fir_taps();
        let lite_kz = dnam_vm::Tier::Lite.kautz_pairs();
        out.fir_l = ov0.fir_l;
        out.fir_r = ov0.fir_r;
        out.fir_l[lite_taps..].fill(0.0);
        out.fir_r[lite_taps..].fill(0.0);
        for (k, kp) in out.kautz.iter_mut().enumerate() {
            if k < lite_kz {
                kp.b_gamma = ov0.kautz_b_gamma[k];
                kp.c_re_l = ov0.kautz_c_re_l[k];
                kp.c_im_l = ov0.kautz_c_im_l[k];
                kp.c_re_r = ov0.kautz_c_re_r[k];
                kp.c_im_r = ov0.kautz_c_im_r[k];
            } else {
                kp.c_re_l = 0.0;
                kp.c_im_l = 0.0;
                kp.c_re_r = 0.0;
                kp.c_im_r = 0.0;
            }
        }
        out.tier_overrides = [None, None, None, None];
        out.prefix_override_needed = [false; 4];
        any_tier_improved = true;
    }
    if any_tier_improved {
        let out_outcome = pipeline::Pass3InnerOutcome {
            tier_uatt: out_uatt,
        };
        let refined_rep = pre_conv_proj::maybe_refine_with_pre_conv_projection(
            runner,
            &mut out,
            StereoVarProPairs {
                in_l: &pairs.in_l[..n],
                in_r: &pairs.in_r[..n],
                target_l: &pairs.target_l[..n],
                target_r: &pairs.target_r[..n],
            },
            w,
            report,
            &out_outcome,
            options,
        )?;
        Ok(Some((out, refined_rep)))
    } else {
        Ok(None)
    }
}

pub(super) fn eval_tier_cert_fast(
    runner: &TrainRunner,
    model: &SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    w: usize,
    tier_idx: usize,
    cache: &mut crate::perceptual::uatt::UattCertTargetCache,
    options: Pass3VarProOptions,
) -> Result<crate::perceptual::uatt::UattFastCertMetrics, TrainError> {
    let ti = tier_idx.min(3);
    let n = pairs.aligned_len();
    let view = materialize_tier_view(model, ti);
    let buf = eval_model_pass2_audio_with_checkpoints(
        runner,
        &view,
        &pairs.in_l[..n],
        &pairs.in_r[..n],
        TIER_QUADS[ti],
        false,
    )?;
    cache.eval_fast_cert_with_coherence(
        &buf.pred_l[w..n],
        &buf.pred_r[w..n],
        options.phase_coherence,
        options.reg_coherent,
    )
}

pub(super) fn eval_tier_cert_pl_dyn_ltas(
    runner: &TrainRunner,
    model: &SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    w: usize,
    tier_idx: usize,
    cache: &mut crate::perceptual::uatt::UattCertTargetCache,
    options: Pass3VarProOptions,
) -> Result<(f64, f64, f64), TrainError> {
    let fast = eval_tier_cert_fast(runner, model, pairs, w, tier_idx, cache, options)?;
    Ok((fast.phase_lock_db, fast.dyn_env_db, fast.tone_ltas_db))
}

pub(super) fn should_preserve_pass2_uatt_over_pass3(
    runner: &TrainRunner,
    pre_nl: &SonaModelF64,
    post_p3: &SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    w: usize,
    options: Pass3VarProOptions,
) -> Result<bool, TrainError> {
    if !is_phase_coherent(options.phase_coherence) {
        return Ok(true);
    }
    let n = pairs.aligned_len();
    if n <= w + 16 {
        return Ok(false);
    }
    let mut cache = crate::perceptual::uatt::UattCertTargetCache::new(
        &pairs.in_l[w..n],
        &pairs.target_l[w..n],
        &pairs.target_r[w..n],
        post_p3.sample_rate_hz,
        options.external_noise_sq,
    )?;
    for ti in (0..=3_usize).rev() {
        let (pre_pl, pre_dyn, pre_ltas) =
            eval_tier_cert_pl_dyn_ltas(runner, pre_nl, pairs, w, ti, &mut cache, options)?;
        let (post_pl, post_dyn, post_ltas) =
            eval_tier_cert_pl_dyn_ltas(runner, post_p3, pairs, w, ti, &mut cache, options)?;
        if !pre_pl.is_finite() || !pre_dyn.is_finite() || !pre_ltas.is_finite() {
            if ti == 3 {
                return Ok(false);
            }
            continue;
        }
        if !post_pl.is_finite() || !post_dyn.is_finite() || !post_ltas.is_finite() {
            return Ok(true);
        }
        let pl_regressed = options.reg_coherent.iter().any(|&r| r) && post_pl > pre_pl + 1.5;
        if pl_regressed {
            return Ok(true);
        }
        if ti < 3 && (pre_dyn > 0.45 || pre_ltas > 0.15) {
            continue;
        }
        let dyn_regressed = post_dyn > pre_dyn + 0.05 && post_dyn > 0.25;
        let ltas_regressed = pre_ltas <= 0.15 && post_ltas > pre_ltas + 0.05 && post_ltas > 0.10;
        if dyn_regressed || ltas_regressed {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;

    fn make_broadband_pairs(n: usize, sr: f64) -> (Vec<f64>, Vec<f64>) {
        let centers = crate::losses::canonical_ltas_33_centers_hz();
        let make_ch = |phase: f64| -> Vec<f64> {
            (0..n)
                .map(|t| {
                    let sec = (t as f64) / sr;
                    let env = 0.25 + 0.75 * (0.5 - 0.5 * (TAU * 3.0 * sec).cos());
                    let tones: f64 = centers
                        .iter()
                        .enumerate()
                        .map(|(b, &fc)| 0.045 * (TAU * fc * sec + phase + 0.37 * (b as f64)).sin())
                        .sum();
                    env * tones
                })
                .collect()
        };
        (make_ch(0.0), make_ch(0.7))
    }

    #[test]
    fn test_should_preserve_pass2_uatt_over_pass3_branches() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let n = 1_024_usize;
        let w = 64_usize;
        let (in_l, in_r) = make_broadband_pairs(n, sr);

        let mut base = SonaModelF64::new(sr);
        base.direct_s2_u_gain = [0.75, 0.70];
        let tgt_buf =
            eval_model_pass2_audio_with_checkpoints(&runner, &base, &in_l, &in_r, 10, false)
                .unwrap();

        let short_pairs = StereoTrainingPairs {
            in_l: &in_l[..w + 8],
            in_r: &in_r[..w + 8],
            target_l: &tgt_buf.pred_l[..w + 8],
            target_r: &tgt_buf.pred_r[..w + 8],
        };
        let def_opts = Pass3VarProOptions::default();
        assert!(
            !should_preserve_pass2_uatt_over_pass3(
                &runner,
                &base,
                &base,
                &short_pairs,
                w,
                def_opts
            )
            .unwrap()
        );

        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_buf.pred_l,
            target_r: &tgt_buf.pred_r,
        };
        assert!(
            !should_preserve_pass2_uatt_over_pass3(&runner, &base, &base, &pairs, w, def_opts)
                .unwrap()
        );
        assert!(
            should_preserve_pass2_uatt_over_pass3(
                &runner,
                &base,
                &base,
                &pairs,
                w,
                Pass3VarProOptions {
                    phase_coherence: 0.10,
                    ..def_opts
                },
            )
            .unwrap()
        );

        let mut ltas_reg = base.clone();
        ltas_reg.direct_s2_u_gain = [0.25, 0.70];
        assert!(
            should_preserve_pass2_uatt_over_pass3(&runner, &base, &ltas_reg, &pairs, w, def_opts)
                .unwrap()
        );

        let mut phase_reg = base.clone();
        phase_reg.direct_s2_u_gain = [0.0, 0.70];
        phase_reg.active_fir_taps = 16;
        phase_reg.fir_l[4] = 0.75;
        assert!(
            should_preserve_pass2_uatt_over_pass3(&runner, &base, &phase_reg, &pairs, w, def_opts)
                .unwrap()
        );

        let mut lite_reg = base.clone();
        let mut lite_ov = snapshot_lin_prefix(&base, base.w_ro);
        lite_ov.direct_s2_u_gain = [0.25, 0.70];
        lite_reg.tier_overrides[0] = Some(lite_ov);
        assert!(
            should_preserve_pass2_uatt_over_pass3(&runner, &base, &lite_reg, &pairs, w, def_opts)
                .unwrap()
        );

        // Even when pre_ltas > 0.15 (or pre_dyn > 0.45), coherent PhaseLock_dB regression
        // (> +1.5 dB) must trigger Pass-2 preservation so Pass 3 never collapses nonlinear lock.
        let mut skewed_target_l = tgt_buf.pred_l.clone();
        let mut skewed_target_r = tgt_buf.pred_r.clone();
        let a_tilt = (-TAU * 4_500.0 / sr).exp();
        let (mut lp_l, mut lp_r) = (0.0_f64, 0.0_f64);
        for t in 0..n {
            lp_l = a_tilt * lp_l + (1.0 - a_tilt) * skewed_target_l[t];
            lp_r = a_tilt * lp_r + (1.0 - a_tilt) * skewed_target_r[t];
            skewed_target_l[t] = 1.18 * lp_l;
            skewed_target_r[t] = 1.18 * lp_r;
        }
        let high_ltas_pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &skewed_target_l,
            target_r: &skewed_target_r,
        };
        let mut hi_cache = crate::perceptual::uatt::UattCertTargetCache::new(
            &in_l[w..n],
            &skewed_target_l[w..n],
            &skewed_target_r[w..n],
            sr,
            def_opts.external_noise_sq,
        )
        .unwrap();
        let (_, _, pre_ltas_hi) = eval_tier_cert_pl_dyn_ltas(
            &runner,
            &base,
            &high_ltas_pairs,
            w,
            3,
            &mut hi_cache,
            def_opts,
        )
        .unwrap();
        assert!(
            pre_ltas_hi > 0.15,
            "precondition: skewed target should exceed 0.15 dB LTAS, got {pre_ltas_hi:.3}"
        );
        assert!(
            should_preserve_pass2_uatt_over_pass3(
                &runner,
                &base,
                &phase_reg,
                &high_ltas_pairs,
                w,
                def_opts
            )
            .unwrap()
        );
    }

    #[test]
    fn test_residual_2x_with_tail_wro_and_1x_upper_inversion_collapse() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let n = 4_096_usize;
        let w = 64_usize;
        let (in_l, in_r) = make_broadband_pairs(n, sr);

        let short_pairs = StereoTrainingPairs {
            in_l: &in_l[..w + 8],
            in_r: &in_r[..w + 8],
            target_l: &in_l[..w + 8],
            target_r: &in_r[..w + 8],
        };
        let idle = SonaModelF64::new(sr);
        let def_opts = Pass3VarProOptions::default();
        assert!(
            try_pass3_linear_residual_preserving_core_wro(
                &runner,
                &idle,
                &short_pairs,
                w,
                def_opts,
            )
            .unwrap()
            .is_none()
        );

        // 1. Active nonlinear core readouts in both Lite (`w_ro[0][6..8]`) and upper tiers
        //    (`w_ro[20][6..8]`) plus `tier_overrides`.
        let mut oracle_2x = SonaModelF64::new(sr);
        oracle_2x.active_fir_taps = 64;
        oracle_2x.pre_conv_u_gain = [1.0, 1.0];
        oracle_2x.direct_s2_u_gain = [0.75, 0.75];
        oracle_2x.fir_l[2] = 0.15;
        oracle_2x.fir_r[2] = 0.15;
        oracle_2x.core_quads[0].tone_dir = [1.0, 0.0, 0.0, 0.0];
        oracle_2x.core_quads[0].adaa_drive = [0.4, 0.6, 0.8, 1.0];
        oracle_2x.core_quads[5].tone_dir = [1.0, 0.0, 0.0, 0.0];
        oracle_2x.core_quads[5].adaa_drive = [0.5; 4];
        oracle_2x.w_ro[0][6] = 0.25;
        oracle_2x.w_ro[0][7] = 0.25;
        oracle_2x.w_ro[20][6] = 0.12;
        oracle_2x.w_ro[20][7] = 0.12;
        let ref_2x =
            eval_model_pass2_audio_with_checkpoints(&runner, &oracle_2x, &in_l, &in_r, 10, false)
                .unwrap();

        let mut student_2x = oracle_2x.clone();
        student_2x.direct_s2_u_gain = [0.20, 0.20];
        student_2x.fir_l.fill(0.0);
        student_2x.fir_r.fill(0.0);
        let mut ov = TierReadoutPrefixF64 {
            direct_s2_u_gain: student_2x.direct_s2_u_gain,
            pre_conv_u_gain: student_2x.pre_conv_u_gain,
            w_ro: student_2x.w_ro,
            ..Default::default()
        };
        ov.w_ro[20][6] = 0.12;
        student_2x.tier_overrides = [
            Some(Box::new(ov.clone())),
            Some(Box::new(ov.clone())),
            Some(Box::new(ov.clone())),
            Some(Box::new(ov)),
        ];
        let pairs_2x = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &ref_2x.pred_l,
            target_r: &ref_2x.pred_r,
        };
        let res_2x = try_pass3_linear_residual_preserving_core_wro(
            &runner,
            &student_2x,
            &pairs_2x,
            w,
            def_opts,
        )
        .unwrap();
        assert!(res_2x.is_some());

        // 2. Upper-tier non-improvement / exact match branch (`upper_nl_inert`, Lite already
        //    accurate, and `cand` produces no improvement).
        let mut oracle_1x = SonaModelF64::new(sr);
        oracle_1x.active_fir_taps = 32;
        oracle_1x.pre_conv_u_gain = [1.0, 1.0];
        oracle_1x.direct_s2_u_gain = [0.75, 0.75];
        oracle_1x.core_quads[0].tone_dir = [1.0, 0.0, 0.0, 0.0];
        oracle_1x.core_quads[0].adaa_drive = [0.4; 4];
        oracle_1x.w_ro[0][6] = 0.25;
        oracle_1x.w_ro[0][7] = 0.25;
        let ref_1x =
            eval_model_pass2_audio_with_checkpoints(&runner, &oracle_1x, &in_l, &in_r, 4, false)
                .unwrap();
        let pairs_1x = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &ref_1x.pred_l,
            target_r: &ref_1x.pred_r,
        };
        // Exact match returns `None` (no tier needs improvement and no inversion).
        assert!(
            try_pass3_linear_residual_preserving_core_wro(
                &runner, &oracle_1x, &pairs_1x, w, def_opts,
            )
            .unwrap()
            .is_none()
        );
    }
}
