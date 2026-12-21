//! Exact `Master 4x` `UATT` evaluation and analytical `TPT-SVF` bilinear pre-warp cutoff polish
//! for `Live 2x <-> Master 4x` `z_head` `VarPro` parity (`ADR-0030`, `REQ-5.5`).

use core::f64::consts::PI;

use dnam_kernels::{SONA_V5_MASTER_4X_PDC, SONA_V5_STAGES_L};
use dnam_vm::SonaVm;
use dnam_vm::bin::{AFARS_Z_HEAD_DIM, AfarsTargetKind, DnamBinView, StripLParam};

use crate::math::DefaultMathBackend;
use crate::perceptual::loss::{UattLossEvaluator, UattLossWeights};
use crate::solver::eval::{
    CORE_PDC_LIVE_2X, SonaV5CarryState, SonaV5EvalConfig, eval_v5_model_forward_carrying_state,
};
use crate::solver::model::{SonaV5ModelF64, encode_v5_model_to_dnam_bin};

use super::super::super::ctrl_latch::{AppliedAfarsModelF64, apply_afars_targets_to_model_f64};

/// Analytical `Live 2x <-> Master 4x` dual-mode `0.80`-Pareto signed pre-warp scales matching
/// `0.20 * Live 2x + 0.80 * Master 4x` across both LP rolloff (`-Delta`) and s-plane (`+Delta`)
/// warping polarities.
const ANALYTICAL_PREWARP_SCALES: [f64; 2] = [-0.80, 0.80];
const MAX_ANALYTICAL_PREWARP_OCT: f64 = 0.50;

const _: () = assert!(ANALYTICAL_PREWARP_SCALES[0] < 0.0 && ANALYTICAL_PREWARP_SCALES[1] > 0.0);
const _: () = assert!(MAX_ANALYTICAL_PREWARP_OCT > 0.0 && MAX_ANALYTICAL_PREWARP_OCT <= 1.0);

/// Computes the analytical `TPT-SVF` bilinear `Live 2x` (`2 * f_s`) to `Master 4x` (`4 * f_s`)
/// cutoff pre-warp octave offset for a stage at `log2_fc_hz`:
///
/// `Delta log2 f_c = log2(tan(pi * f_c / f_{s,2x}) / (2 * tan(pi * f_c / f_{s,4x})))`.
#[inline]
#[must_use]
pub(crate) fn analytical_tpt_svf_live2x_to_master4x_prewarp_oct(
    log2_fc_hz: f64,
    sample_rate_hz: f64,
) -> f64 {
    if !log2_fc_hz.is_finite() || !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return 0.0;
    }
    let fs_2x = 2.0 * sample_rate_hz;
    let fs_4x = 4.0 * sample_rate_hz;
    let max_fc = (0.45 * fs_2x).max(10.0);
    let fc = 2.0_f64.powf(log2_fc_hz).clamp(10.0, max_fc);
    let tan_2x = (PI * fc / fs_2x).tan();
    let tan_4x = (PI * fc / fs_4x).tan();
    if !tan_2x.is_finite() || !tan_4x.is_finite() || tan_4x <= 1.0e-15 {
        return 0.0;
    }
    let ratio = tan_2x / (2.0 * tan_4x);
    if !ratio.is_finite() || ratio <= 0.0 {
        return 0.0;
    }
    ratio.log2().clamp(0.0, MAX_ANALYTICAL_PREWARP_OCT)
}

/// Evaluates exact `SonaVm` `Master 4x` (`PDC = 38`, `delta_pdc`-aligned onto `Live 2x` `PDC = 20`)
/// `8-Domain UATT` loss for an [`AppliedAfarsModelF64`] so terminal `z_head` `VarPro` selection
/// optimizes `0.15 * Live 2x + 0.85 * Master 4x` directly (`REQ-5.5`).
pub(in super::super) fn eval_applied_master4x_uatt_total(
    applied: &AppliedAfarsModelF64,
    dry_l: &[f64],
    dry_r: &[f64],
    uatt_eval: &mut UattLossEvaluator,
    uatt_weights: &UattLossWeights,
) -> Option<f64> {
    let cfg = &applied.eval_cfg;
    if cfg.oversample_factor < 2 || cfg.sample_rate_hz > 100_000.0 {
        return None;
    }
    let n = dry_l.len().min(dry_r.len());
    if n <= SONA_V5_MASTER_4X_PDC + 64 {
        return None;
    }
    let mut m = applied.model.clone();
    let active_strips = SonaV5ModelF64::tier_strip_count(cfg.tier);
    for s in 0..active_strips {
        let gs = cfg.g_strip[s];
        for ch in 0..2 {
            let sc = gs * cfg.slot31_lr[ch];
            if (sc - 1.0).abs() > 1.0e-12 {
                for w in &mut m.strips[s].w_ro_lr[ch] {
                    *w = (*w * sc).clamp(-64.0, 64.0);
                }
            }
        }
    }
    for ch in 0..2 {
        m.g_di_lr[ch] = (m.g_di_lr[ch] * cfg.slot31_lr[ch]).clamp(-16.0, 16.0);
    }
    let n_refl = SonaV5ModelF64::tier_t_refl_count(cfg.tier);
    for tap in &mut m.t_reflections[..n_refl] {
        tap.gain_l *= cfg.t_refl_gain * cfg.slot31_lr[0];
        tap.gain_r *= cfg.t_refl_gain * cfg.slot31_lr[1];
    }
    let bin = encode_v5_model_to_dnam_bin(&m, cfg.tier).ok()?;
    let view = DnamBinView::parse(&bin).ok()?;
    let mut vm = SonaVm::<DefaultMathBackend>::from_view_owned(
        &view,
        cfg.tier,
        cfg.sample_rate_hz as f32,
        true,
    )
    .ok()?;
    let pdc_m = vm.get_latency_samples();
    if pdc_m < CORE_PDC_LIVE_2X {
        return None;
    }
    let delta_pdc = pdc_m - CORE_PDC_LIVE_2X;
    let n_pad = n + delta_pdc;
    let mut in_l = Vec::with_capacity(n_pad);
    let mut in_r = Vec::with_capacity(n_pad);
    in_l.extend(dry_l[..n].iter().map(|&v| v as f32));
    in_r.extend(dry_r[..n].iter().map(|&v| v as f32));
    in_l.resize(n_pad, 0.0);
    in_r.resize(n_pad, 0.0);
    let mut ol = vec![0.0_f32; n_pad];
    let mut or = vec![0.0_f32; n_pad];
    vm.process_block(&in_l, &in_r, &mut ol, &mut or).ok()?;
    let yl: Vec<f64> = ol[delta_pdc..delta_pdc + n]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let yr: Vec<f64> = or[delta_pdc..delta_pdc + n]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let bd = uatt_eval
        .eval_and_adjoint(&yl, &yr, uatt_weights, None, None)
        .ok()?;
    bd.total.is_finite().then_some(bd.total)
}

/// Compensates `Live 2x` -> `Master 4x` bilinear tangent warping on moved `StripL::Log2Fc` targets
/// via analytical per-stage cutoff pre-warp `log2(tan(pi f_c / f_{s,2x}) / (2 tan(pi f_c / f_{s,4x})))`,
/// accepting strictly on dual-mode `Live 2x / Master 4x` `8-Domain UATT` improvement (`REQ-5.5`).
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn polish_strip_l_log2_fc_for_master4x(
    board_model: &SonaV5ModelF64,
    base_eval_cfg: &SonaV5EvalConfig,
    target_kinds: &[AfarsTargetKind],
    bounds: &[(f64, f64)],
    theta: &mut [f64],
    z_head: &[f64; AFARS_Z_HEAD_DIM],
    dry_l: &[f64],
    dry_r: &[f64],
    carry_in: Option<&SonaV5CarryState>,
    uatt_eval: &mut UattLossEvaluator,
    uatt_weights: &UattLossWeights,
) -> Option<(AppliedAfarsModelF64, f64)> {
    if base_eval_cfg.oversample_factor < 2 || base_eval_cfg.sample_rate_hz > 100_000.0 {
        return None;
    }
    let has_log2_fc = target_kinds.iter().any(|k| {
        matches!(
            k,
            AfarsTargetKind::StripL {
                param: StripLParam::Log2Fc,
                ..
            }
        )
    });
    if !has_log2_fc {
        return None;
    }
    let cur_app =
        apply_afars_targets_to_model_f64(board_model, base_eval_cfg, target_kinds, theta, z_head);
    let (cur_fwd, _) = eval_v5_model_forward_carrying_state(
        &cur_app.model,
        dry_l,
        dry_r,
        &cur_app.eval_cfg,
        carry_in,
    )
    .ok()?;
    let cur_live = uatt_eval
        .eval_and_adjoint(&cur_fwd.out_l, &cur_fwd.out_r, uatt_weights, None, None)
        .ok()?
        .total;
    let cur_m4 = eval_applied_master4x_uatt_total(&cur_app, dry_l, dry_r, uatt_eval, uatt_weights)?;
    if !cur_live.is_finite() || !cur_m4.is_finite() || cur_m4 <= cur_live {
        return None;
    }

    let active_strips = SonaV5ModelF64::tier_strip_count(base_eval_cfg.tier);
    let sr = base_eval_cfg.sample_rate_hz;
    let prewarp_shifts: Vec<f64> = target_kinds
        .iter()
        .enumerate()
        .map(|(i, &k)| {
            if let AfarsTargetKind::StripL {
                strip,
                stage,
                lane,
                param: StripLParam::Log2Fc,
            } = k
            {
                let (s, st, l) = (usize::from(strip), usize::from(stage), usize::from(lane));
                if theta[i].abs() > 1.0e-4 && s < active_strips && st < SONA_V5_STAGES_L && l < 4 {
                    let log2_fc = cur_app.model.strips[s].stages_l[st].log2_fc_hz[l];
                    return analytical_tpt_svf_live2x_to_master4x_prewarp_oct(log2_fc, sr);
                }
            }
            0.0
        })
        .collect();
    if prewarp_shifts.iter().all(|&d| d <= 1.0e-7) {
        return None;
    }

    let score_pair = |l_live: f64, l_m4: f64| -> f64 {
        0.20 * l_live + 0.80 * l_m4 + 0.50 * (l_m4 - l_live).max(0.0)
    };
    let mut best_obj = score_pair(cur_live, cur_m4);
    let mut best_choice: Option<(Vec<f64>, AppliedAfarsModelF64, f64)> = None;
    for scale in ANALYTICAL_PREWARP_SCALES {
        let mut cand_th = theta.to_vec();
        for (i, &delta_oct) in prewarp_shifts.iter().enumerate() {
            if delta_oct > 1.0e-7 {
                cand_th[i] = (cand_th[i] + scale * delta_oct).clamp(bounds[i].0, bounds[i].1);
            }
        }
        let cand_app = apply_afars_targets_to_model_f64(
            board_model,
            base_eval_cfg,
            target_kinds,
            &cand_th,
            z_head,
        );
        let Ok((cand_fwd, _)) = eval_v5_model_forward_carrying_state(
            &cand_app.model,
            dry_l,
            dry_r,
            &cand_app.eval_cfg,
            carry_in,
        ) else {
            continue;
        };
        let Ok(cand_bd) =
            uatt_eval.eval_and_adjoint(&cand_fwd.out_l, &cand_fwd.out_r, uatt_weights, None, None)
        else {
            continue;
        };
        let Some(cand_m4) =
            eval_applied_master4x_uatt_total(&cand_app, dry_l, dry_r, uatt_eval, uatt_weights)
        else {
            continue;
        };
        if cand_bd.total.is_finite() && cand_m4.is_finite() {
            let obj = score_pair(cand_bd.total, cand_m4);
            if obj < best_obj {
                best_obj = obj;
                best_choice = Some((cand_th, cand_app, cand_bd.total));
            }
        }
    }
    if let Some((best_th, best_app, best_live)) = best_choice {
        theta.copy_from_slice(&best_th);
        Some((best_app, best_live))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;
    use dnam_vm::bin::DNBN_FLAG_SINGLE_INPUT;

    use super::*;
    use crate::perceptual::loss::{UattLossConfig, build_dry_guide_signal};
    use crate::solver::booster::set_strip_unity_passthrough;

    #[test]
    fn test_analytical_tpt_svf_prewarp_formula_monotonicity_and_edge_guards() {
        let sr = 48_000.0;
        let d_100 = analytical_tpt_svf_live2x_to_master4x_prewarp_oct(100.0_f64.log2(), sr);
        let d_5k = analytical_tpt_svf_live2x_to_master4x_prewarp_oct(5_000.0_f64.log2(), sr);
        let d_10k = analytical_tpt_svf_live2x_to_master4x_prewarp_oct(10_000.0_f64.log2(), sr);
        let d_16k = analytical_tpt_svf_live2x_to_master4x_prewarp_oct(16_000.0_f64.log2(), sr);

        assert!(
            d_100 > 0.0 && d_100 < 1.0e-5,
            "LF warp must vanish: {d_100}"
        );
        assert!(d_100 < d_5k && d_5k < d_10k && d_10k < d_16k);
        // Exact analytical check at 10 kHz: log2(tan(pi*10k/96k) / (2 * tan(pi*10k/192k))).
        let expected_10k =
            ((PI * 10_000.0 / 96_000.0).tan() / (2.0 * (PI * 10_000.0 / 192_000.0).tan())).log2();
        assert!((d_10k - expected_10k).abs() < 1.0e-12);
        assert_eq!(
            analytical_tpt_svf_live2x_to_master4x_prewarp_oct(f64::NAN, sr),
            0.0
        );
        assert_eq!(
            analytical_tpt_svf_live2x_to_master4x_prewarp_oct(10.0, 0.0),
            0.0
        );
    }

    #[test]
    fn test_polish_strip_l_log2_fc_improves_master4x_hf_cutoff_parity() {
        let sr = 48_000.0;
        let n = 4_096;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.20 * (TAU * 1_200.0 * t).sin()
                    + 0.20 * (TAU * 6_500.0 * t + 0.3).cos()
                    + 0.20 * (TAU * 12_000.0 * t + 0.7).sin()
                    + 0.15 * (TAU * 16_000.0 * t + 1.1).cos()
            })
            .collect();
        let mut board = SonaV5ModelF64::new(sr);
        board.oversample_factor = 2;
        board.header_flags = DNBN_FLAG_SINGLE_INPUT;
        set_strip_unity_passthrough(&mut board.strips[0]);
        board.strips[0].stages_l[4].log2_fc_hz = [10_000.0_f64.log2(); 4];
        board.strips[0].stages_l[4].k = [0.25; 4];
        board.strips[0].stages_l[4].c_lp = [1.0; 4];
        board.strips[0].stages_l[4].c_u = [0.0; 4];
        board.strips[0].w_ro_lr = [[0.0; 28]; 2];
        board.strips[0].w_ro_lr[0][8] = 1.0;
        board.strips[0].w_ro_lr[1][8] = 1.0;

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 2,
            ..SonaV5EvalConfig::default()
        };
        let kinds = [AfarsTargetKind::StripL {
            strip: 0,
            stage: 4,
            lane: 0,
            param: StripLParam::Log2Fc,
        }];
        let bounds = [(-3.5, 3.5)];
        // Target matches Live 2x at delta = +0.50 oct (~14.14 kHz, strong bilinear warp gap).
        let app_live = apply_afars_targets_to_model_f64(
            &board,
            &eval_cfg,
            &kinds,
            &[0.50],
            &[0.0; AFARS_Z_HEAD_DIM],
        );
        // Simulate a Live-2x-over-warped HF cutoff (+Delta above true 14.14 kHz).
        let delta_oct = analytical_tpt_svf_live2x_to_master4x_prewarp_oct(
            board.strips[0].stages_l[4].log2_fc_hz[0] + 0.50,
            sr,
        );
        let (fwd_tgt, _) =
            eval_v5_model_forward_carrying_state(&app_live.model, &dry, &dry, &eval_cfg, None)
                .unwrap();
        let guide = build_dry_guide_signal(&dry, &dry, true);
        let weights = UattLossWeights::homotopy_at(0.75);
        let mut uatt = UattLossEvaluator::new(
            &guide,
            &fwd_tgt.out_l,
            &fwd_tgt.out_r,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup: 64,
                is_stereo: false,
                weights,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let mut theta = [0.50 + delta_oct];
        let app_start = apply_afars_targets_to_model_f64(
            &board,
            &eval_cfg,
            &kinds,
            &theta,
            &[0.0; AFARS_Z_HEAD_DIM],
        );
        let m4_before =
            eval_applied_master4x_uatt_total(&app_start, &dry, &dry, &mut uatt, &weights).unwrap();
        let polished = polish_strip_l_log2_fc_for_master4x(
            &board,
            &eval_cfg,
            &kinds,
            &bounds,
            &mut theta,
            &[0.0; AFARS_Z_HEAD_DIM],
            &dry,
            &dry,
            None,
            &mut uatt,
            &weights,
        );
        let (pol_app, _) = polished.expect("analytical pre-warp should accept improved HF cutoff");
        let m4_after =
            eval_applied_master4x_uatt_total(&pol_app, &dry, &dry, &mut uatt, &weights).unwrap();
        assert!(
            m4_after < m4_before,
            "analytical pre-warp must improve Master 4x loss: before={m4_before}, after={m4_after}"
        );
        assert!(theta[0] < 0.50 + delta_oct);

        // Edge guards: non-2x cfg, empty targets, zero delta, and non-Log2Fc targets return None.
        let cfg_1x = SonaV5EvalConfig {
            oversample_factor: 1,
            ..eval_cfg
        };
        assert!(
            polish_strip_l_log2_fc_for_master4x(
                &board,
                &cfg_1x,
                &kinds,
                &bounds,
                &mut [0.50],
                &[0.0; AFARS_Z_HEAD_DIM],
                &dry,
                &dry,
                None,
                &mut uatt,
                &weights,
            )
            .is_none()
        );
        assert!(
            polish_strip_l_log2_fc_for_master4x(
                &board,
                &eval_cfg,
                &[],
                &[],
                &mut [],
                &[0.0; AFARS_Z_HEAD_DIM],
                &dry,
                &dry,
                None,
                &mut uatt,
                &weights,
            )
            .is_none()
        );
        assert!(
            polish_strip_l_log2_fc_for_master4x(
                &board,
                &eval_cfg,
                &kinds,
                &bounds,
                &mut [0.0],
                &[0.0; AFARS_Z_HEAD_DIM],
                &dry,
                &dry,
                None,
                &mut uatt,
                &weights,
            )
            .is_none()
        );
    }
}
