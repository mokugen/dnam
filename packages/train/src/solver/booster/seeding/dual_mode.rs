//! Mode-matched `Master 4x` (`HB63 + z^-1@2x + HB23 + Box2`, `PDC = 38`) and joint dual-mode
//! (`Live 2x` + `Master 4x`) `VarPro` readout projection & aligned UATT evaluation helpers
//! (`ADR-0030`, `REQ-5.5`, `REQ-5.6`, `ref[train.pipeline.nested-varpro-schur]`).
//!
//! When `24` per-strip readout taps (`12` at `L_2` + `12` at `L_4`) are projected on `Live 2x` or
//! `Master 4x` alone at small relative ridge (`1e-6`), collinear `L_2 - L_4` cancellation vectors
//! can overfit the inter-mode `Box2` / half-band phase difference and degrade the opposite mode.
//! [`solve_dual_mode_varpro_readout`] stacks the pre-weighted `Live 2x` and `Master 4x` operators
//! into one `f64` `uplo='U'` Cholesky solve so a single locked `[W_ro, G_di]` vector remains
//! accurate across both `Live 2x` (`Lite`/`Full`) and `Master 4x` (`Pro`/`Ultra`).

use dnam_kernels::SONA_V5_MASTER_4X_PDC;
use dnam_vm::bin::DnamBinView;
use dnam_vm::{SonaVm, Tier};

use crate::error::TrainError;
use crate::math::DefaultMathBackend;
use crate::perceptual::uatt::{UattEvaluator, UattTierSummary};
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::eval::hb31::CORE_PDC_LIVE_2X;
use crate::solver::model::{SonaV5ModelF64, StereoTrainingPairs, encode_v5_model_to_dnam_bin};
use crate::solver::varpro::{
    DryGuideZoneWeights, Erb36WhiteningFilter, SonaV5BasisMatrix, VarProConfig,
    apply_zone_and_erb_weighting, extract_v5_basis_matrix_1x, extract_v5_basis_matrix_master4x,
    filter_basis_by_t_reflections, pack_model_readout_weights, solve_alternating_monic_varpro,
    solve_preweighted_varpro_uplo_u, unpack_readout_weights_into_model,
};

use super::super::wire_snap::{enforce_lower_tier_lock, snap_tier_to_exact_wire};

/// Equal energy weight (`0.5`) assigned to `Live 2x` and `Master 4x` normal equations in
/// [`solve_dual_mode_varpro_readout`].
const DUAL_MODE_LIVE_VARPRO_WEIGHT: f64 = 0.5;
const DUAL_MODE_MASTER_VARPRO_WEIGHT: f64 = 1.0 - DUAL_MODE_LIVE_VARPRO_WEIGHT;

const _: () = assert!(DUAL_MODE_LIVE_VARPRO_WEIGHT > 0.0 && DUAL_MODE_MASTER_VARPRO_WEIGHT > 0.0);
const _: () = assert!((DUAL_MODE_LIVE_VARPRO_WEIGHT + DUAL_MODE_MASTER_VARPRO_WEIGHT) == 1.0);

/// Evaluates a wire-snapped `SonaV5ModelF64` at `tier` through `SonaVm` in `Master 4x`
/// (`offline_bounce = true`, `REQ-5.5`), returning both its `delta_pdc`-aligned `UattTierSummary`
/// and post-PDC RMS loudness in dB for `REQ-5.5` `< 0.06 dB` parity gating.
pub(in crate::solver::booster) fn eval_master4x_aligned_uatt_and_rms(
    model: &SonaV5ModelF64,
    tier: Tier,
    dry_lr: (&[f64], &[f64]),
    sample_rate_hz: f64,
    oversample_factor: u16,
    uatt_master: Option<&UattEvaluator>,
    is_stereo: bool,
) -> Option<(UattTierSummary, f64)> {
    let (dry_l, dry_r) = dry_lr;
    if oversample_factor < 2 {
        return None;
    }
    let uatt = uatt_master?;
    let bin = encode_v5_model_to_dnam_bin(model, tier).ok()?;
    let view = DnamBinView::parse(&bin).ok()?;
    let mut vm =
        SonaVm::<DefaultMathBackend>::from_view_owned(&view, tier, sample_rate_hz as f32, true)
            .ok()?;
    let pdc_master = vm.get_latency_samples();
    let n = dry_l.len().min(dry_r.len());
    if pdc_master < CORE_PDC_LIVE_2X || n <= pdc_master {
        return None;
    }
    let delta_pdc = pdc_master - CORE_PDC_LIVE_2X;
    let n_pad = n + delta_pdc;
    let mut in_l = Vec::with_capacity(n_pad);
    let mut in_r = Vec::with_capacity(n_pad);
    in_l.extend(dry_l[..n].iter().map(|&v| v as f32));
    in_r.extend(dry_r[..n].iter().map(|&v| v as f32));
    in_l.resize(n_pad, 0.0);
    in_r.resize(n_pad, 0.0);
    let mut out_l = vec![0.0_f32; n_pad];
    let mut out_r = vec![0.0_f32; n_pad];
    vm.process_block(&in_l, &in_r, &mut out_l, &mut out_r)
        .ok()?;
    let yl: Vec<f64> = out_l[delta_pdc..delta_pdc + n]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let yr: Vec<f64> = out_r[delta_pdc..delta_pdc + n]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let sum = uatt.evaluate(tier, &yl, &yr, false).ok()?;
    let rms_db = signal_rms_db_slice(&yl[CORE_PDC_LIVE_2X..], &yr[CORE_PDC_LIVE_2X..], is_stereo);
    Some((sum, rms_db))
}

/// Evaluates a wire-snapped `SonaV5ModelF64` at `tier` through `SonaVm` in `Master 4x`
/// (`offline_bounce = true`, `REQ-5.5`), aligned via `delta_pdc` trailing zero-padding onto the
/// full `n`-sample `uatt_master` window (`[delta_pdc..delta_pdc + n]`).
pub(in crate::solver::booster) fn eval_master4x_aligned_uatt(
    model: &SonaV5ModelF64,
    tier: Tier,
    dry_l: &[f64],
    dry_r: &[f64],
    sample_rate_hz: f64,
    oversample_factor: u16,
    uatt_master: Option<&UattEvaluator>,
) -> Option<UattTierSummary> {
    eval_master4x_aligned_uatt_and_rms(
        model,
        tier,
        (dry_l, dry_r),
        sample_rate_hz,
        oversample_factor,
        uatt_master,
        true,
    )
    .map(|(s, _)| s)
}

/// Computes post-alignment RMS level in dB across `(l, r)` for `REQ-5.5` mode-parity comparison.
#[inline]
pub(in crate::solver::booster) fn signal_rms_db_slice(
    l: &[f64],
    r: &[f64],
    is_stereo: bool,
) -> f64 {
    let n = l.len().min(r.len());
    if n == 0 {
        return -120.0;
    }
    let mut e = 0.0_f64;
    for i in 0..n {
        e += l[i] * l[i];
        if is_stereo {
            e += r[i] * r[i];
        }
    }
    let denom = if is_stereo {
        2.0 * (n as f64)
    } else {
        n as f64
    };
    let rms = (e / denom).sqrt();
    if rms > 1.0e-12 {
        20.0 * rms.log10()
    } else {
        -120.0
    }
}

/// Projects `src`'s newly unlocked linear readouts (`unlock_from_col..`) onto the exact
/// `Master 4x` (`DECIM63_MASTER + z^-1@2x + HB23 + Box2`, `PDC = 38`) basis via `VarPro`,
/// time-aligned to `Live 2x`-PDC training targets (`delta_pdc = 38 - 20 = 18`), then enforces
/// lower-tier lock and exact wire-snapping (`REQ-5.5`, `REQ-5.6`).
pub(in crate::solver::booster) fn solve_master4x_varpro_readout(
    src: &SonaV5ModelF64,
    locked_base: &SonaV5ModelF64,
    audio: StereoTrainingPairs<'_>,
    eval_cfg: &SonaV5EvalConfig,
    vp_cfg: &VarProConfig,
) -> Result<Option<SonaV5ModelF64>, TrainError> {
    if eval_cfg.oversample_factor < 2 || eval_cfg.sample_rate_hz > 100_000.0 {
        return Ok(None);
    }
    let delta_pdc = SONA_V5_MASTER_4X_PDC.saturating_sub(CORE_PDC_LIVE_2X);
    let n = audio.aligned_len();
    if n <= delta_pdc + vp_cfg.warmup_frames + 64 {
        return Ok(None);
    }
    let mut tl_shift = vec![0.0_f64; n];
    let mut tr_shift = vec![0.0_f64; n];
    tl_shift[delta_pdc..n].copy_from_slice(&audio.target_l[..n - delta_pdc]);
    tr_shift[delta_pdc..n].copy_from_slice(&audio.target_r[..n - delta_pdc]);

    let mut out = src.clone();
    enforce_lower_tier_lock(&mut out, locked_base, eval_cfg.tier);
    snap_tier_to_exact_wire(&mut out, eval_cfg.tier)?;
    let phi_m4 =
        extract_v5_basis_matrix_master4x(&out, &audio.in_l[..n], &audio.in_r[..n], eval_cfg)?;
    let mut vp_m4 = *vp_cfg;
    vp_m4.warmup_frames = vp_cfg.warmup_frames + delta_pdc;
    let _ = solve_alternating_monic_varpro(
        &mut out,
        &phi_m4,
        StereoTrainingPairs {
            in_l: &audio.in_l[..n],
            in_r: &audio.in_r[..n],
            target_l: &tl_shift,
            target_r: &tr_shift,
        },
        eval_cfg,
        &vp_m4,
        false,
    )?;
    enforce_lower_tier_lock(&mut out, locked_base, eval_cfg.tier);
    snap_tier_to_exact_wire(&mut out, eval_cfg.tier)?;
    Ok(Some(out))
}

/// Projects `src`'s newly unlocked linear readouts (`unlock_from_col..`) jointly across the
/// stacked `Live 2x` (`PDC = 20`) and `Master 4x` (`PDC = 38`) pre-weighted Zone+ERB bases via a
/// single `f64` `uplo='U'` Cholesky solve (`0.5 * G_live + 0.5 * G_m4`), preventing collinear
/// `L_2 - L_4` cancellation vectors from diverging across oversampling modes (`REQ-5.5`, `REQ-5.6`).
pub(in crate::solver::booster) fn solve_dual_mode_varpro_readout(
    src: &SonaV5ModelF64,
    locked_base: &SonaV5ModelF64,
    audio: StereoTrainingPairs<'_>,
    eval_cfg: &SonaV5EvalConfig,
    vp_cfg: &VarProConfig,
) -> Result<Option<SonaV5ModelF64>, TrainError> {
    if eval_cfg.oversample_factor < 2 || eval_cfg.sample_rate_hz > 100_000.0 {
        return Ok(None);
    }
    let delta_pdc = SONA_V5_MASTER_4X_PDC.saturating_sub(CORE_PDC_LIVE_2X);
    let n = audio.aligned_len();
    let warmup_m4 = vp_cfg.warmup_frames + delta_pdc;
    if n <= warmup_m4 + 64 {
        return Ok(None);
    }

    let mut out = src.clone();
    enforce_lower_tier_lock(&mut out, locked_base, eval_cfg.tier);
    snap_tier_to_exact_wire(&mut out, eval_cfg.tier)?;

    let phi_live = extract_v5_basis_matrix_1x(&out, &audio.in_l[..n], &audio.in_r[..n], eval_cfg)?;
    let phi_m4 =
        extract_v5_basis_matrix_master4x(&out, &audio.in_l[..n], &audio.in_r[..n], eval_cfg)?;
    let psi_live = filter_basis_by_t_reflections(&phi_live, &out, eval_cfg);
    let psi_m4 = filter_basis_by_t_reflections(&phi_m4, &out, eval_cfg);

    let zone_live = DryGuideZoneWeights::build(
        &audio.in_l[..n],
        &audio.in_r[..n],
        &audio.target_l[..n],
        &audio.target_r[..n],
        vp_cfg.warmup_frames,
        eval_cfg.sample_rate_hz,
    );
    let erb_live = Erb36WhiteningFilter::build(
        &audio.target_l[..n],
        &audio.target_r[..n],
        None,
        vp_cfg.mean_gamma_phase_sq,
        eval_cfg.sample_rate_hz,
    )?;
    let (pw_live, ywl_live, ywr_live) = apply_zone_and_erb_weighting(
        &psi_live,
        &audio.target_l[..n],
        &audio.target_r[..n],
        &zone_live,
        &erb_live,
        vp_cfg.warmup_frames,
    );

    let mut tl_shift = vec![0.0_f64; n];
    let mut tr_shift = vec![0.0_f64; n];
    tl_shift[delta_pdc..n].copy_from_slice(&audio.target_l[..n - delta_pdc]);
    tr_shift[delta_pdc..n].copy_from_slice(&audio.target_r[..n - delta_pdc]);
    let zone_m4 = DryGuideZoneWeights::build(
        &audio.in_l[..n],
        &audio.in_r[..n],
        &tl_shift,
        &tr_shift,
        warmup_m4,
        eval_cfg.sample_rate_hz,
    );
    let erb_m4 = Erb36WhiteningFilter::build(
        &tl_shift,
        &tr_shift,
        None,
        vp_cfg.mean_gamma_phase_sq,
        eval_cfg.sample_rate_hz,
    )?;
    let (pw_m4, ywl_m4, ywr_m4) =
        apply_zone_and_erb_weighting(&psi_m4, &tl_shift, &tr_shift, &zone_m4, &erb_m4, warmup_m4);

    let dim = pw_live.dim;
    let n_dual = 2 * n;
    let sw_live = DUAL_MODE_LIVE_VARPRO_WEIGHT.sqrt();
    let sw_m4 = DUAL_MODE_MASTER_VARPRO_WEIGHT.sqrt();
    let mut cols_l = vec![0.0_f64; dim * n_dual];
    let mut cols_r = vec![0.0_f64; dim * n_dual];
    for c in 0..dim {
        let cl_live = pw_live.col_l(c);
        let cr_live = pw_live.col_r(c);
        let cl_m4 = pw_m4.col_l(c);
        let cr_m4 = pw_m4.col_r(c);
        let dst_l = &mut cols_l[c * n_dual..(c + 1) * n_dual];
        let dst_r = &mut cols_r[c * n_dual..(c + 1) * n_dual];
        for i in 0..n {
            dst_l[i] = sw_live * cl_live[i];
            dst_r[i] = sw_live * cr_live[i];
            dst_l[n + i] = sw_m4 * cl_m4[i];
            dst_r[n + i] = sw_m4 * cr_m4[i];
        }
    }
    let mut yw_l = vec![0.0_f64; n_dual];
    let mut yw_r = vec![0.0_f64; n_dual];
    for i in 0..n {
        yw_l[i] = sw_live * ywl_live[i];
        yw_r[i] = sw_live * ywr_live[i];
        yw_l[n + i] = sw_m4 * ywl_m4[i];
        yw_r[n + i] = sw_m4 * ywr_m4[i];
    }

    let psi_dual = SonaV5BasisMatrix {
        dim,
        num_frames: n_dual,
        tier: eval_cfg.tier,
        mono_4lane: pw_live.mono_4lane && pw_m4.mono_4lane,
        cols_l,
        cols_r,
    };
    let vp_dual = VarProConfig {
        warmup_frames: 0,
        ..*vp_cfg
    };
    let (cur_wl, cur_wr) = pack_model_readout_weights(&out, eval_cfg.tier);
    let sol = solve_preweighted_varpro_uplo_u(
        &psi_dual,
        &yw_l,
        &yw_r,
        &vp_dual,
        (vp_cfg.unlock_from_col > 0).then_some(cur_wl.as_slice()),
        (vp_cfg.unlock_from_col > 0).then_some(cur_wr.as_slice()),
    )?;
    unpack_readout_weights_into_model(
        &mut out,
        eval_cfg.tier,
        &sol.w_l,
        &sol.w_r,
        vp_cfg.unlock_from_col,
    );
    enforce_lower_tier_lock(&mut out, locked_base, eval_cfg.tier);
    snap_tier_to_exact_wire(&mut out, eval_cfg.tier)?;
    Ok(Some(out))
}

/// Combined dual-mode (`Live 2x` + `Master 4x`, `REQ-5.5`) UATT composite score preventing
/// upper tiers from overfitting `Live 2x` half-band/ADAA1 droop at the expense of `Master 4x`.
#[inline]
pub(in crate::solver::booster) fn dual_mode_score(
    live: &UattTierSummary,
    master: Option<&UattTierSummary>,
    is_stereo: bool,
) -> f64 {
    let s_live = live.composite_score(is_stereo, false);
    if let Some(m) = master {
        let s_master = m.composite_score(is_stereo, false);
        0.25 * s_live + 0.75 * s_master
    } else {
        s_live
    }
}

/// Dual-mode score augmented with a soft `REQ-5.5` loudness-parity guard (`<= 0.04 dB` free
/// band, steep penalty above `0.04 dB`) and cross-mode `Live 2x -> Master 4x` monotonicity
/// preference so `Lite` candidate pools prefer `Master 4x`-monotone readouts over `Live 2x`-only
/// overfits.
#[inline]
pub(in crate::solver::booster) fn dual_mode_score_with_rms_guard(
    live: &UattTierSummary,
    live_rms_db: f64,
    master: Option<&(UattTierSummary, f64)>,
    is_stereo: bool,
) -> f64 {
    let base = dual_mode_score(live, master.map(|(m, _)| m), is_stereo);
    if let Some((m_sum, m_rms_db)) = master {
        let excess = ((live_rms_db - *m_rms_db).abs() - 0.04).max(0.0);
        let mono_pen = if crate::perceptual::uatt::is_uatt_pair_monotone(live, m_sum) {
            0.0
        } else {
            let s_live = live.composite_score(is_stereo, false);
            let s_master = m_sum.composite_score(is_stereo, false);
            0.15 * base + 4.0 * (s_master - s_live).max(0.0)
        };
        base + 12.0 * excess + mono_pen
    } else {
        base
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::bin::DNBN_FLAG_SINGLE_INPUT;

    use crate::perceptual::loss::build_dry_guide_signal;
    use crate::solver::booster::seeding::seed_strip_at_erb_peak;
    use crate::solver::eval::eval_v5_model_forward;

    use super::*;

    #[test]
    fn test_dual_mode_varpro_readout_bounds_both_live2x_and_master4x_simultaneously() {
        let sr = 48_000.0;
        let n = 2_048;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.45 * (TAU * 230.0 * t).sin()
                    + 0.30 * (TAU * 1_150.0 * t).cos()
                    + 0.20 * (TAU * 4_400.0 * t).sin()
            })
            .collect();

        let mut truth = SonaV5ModelF64::new(sr);
        truth.oversample_factor = 2;
        truth.header_flags = DNBN_FLAG_SINGLE_INPUT;
        seed_strip_at_erb_peak(&mut truth.strips[0], 950.0, 1, sr, false);
        truth.strips[0].w_in_side = [0.0; 4];
        truth.strips[0].stages_s[0].drive = [2.4; 4];
        truth.strips[0].stages_s[0].lin_mix = [0.15; 4];
        truth.strips[0].w_ro_lr[0][16] = 0.65;
        truth.strips[0].w_ro_lr[1][16] = 0.65;
        truth.strips[0].w_ro_lr[0][2] = -0.20;
        truth.strips[0].w_ro_lr[1][2] = -0.20;
        snap_tier_to_exact_wire(&mut truth, Tier::Lite).unwrap();

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 2,
            ..SonaV5EvalConfig::default()
        };
        let y_truth = eval_v5_model_forward(&truth, &dry, &dry, &eval_cfg).unwrap();

        let mut probe = truth.clone();
        probe.strips[0].w_ro_lr = [[0.0; 28]; 2];
        probe.g_di_lr = [0.0; 2];
        let vp_cfg = VarProConfig {
            warmup_frames: 64,
            ridge_rel: 1.0e-6,
            mean_gamma_phase_sq: 0.95,
            alternating_rounds: 1,
            gauss_seidel_polish: true,
            unlock_from_col: 0,
            lock_g_di_zero: false,
        };
        let dual = solve_dual_mode_varpro_readout(
            &probe,
            &probe,
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &y_truth.out_l,
                target_r: &y_truth.out_r,
            },
            &eval_cfg,
            &vp_cfg,
        )
        .unwrap()
        .expect("dual-mode solution");

        assert!(dual.is_mono_4lane_eligible(Tier::Lite));
        let dry_guide = build_dry_guide_signal(&dry, &dry, true);
        let uatt_live =
            UattEvaluator::new(&dry_guide, &y_truth.out_l, &y_truth.out_r, sr, 0.0, false).unwrap();

        let fwd_dual = eval_v5_model_forward(&dual, &dry, &dry, &eval_cfg).unwrap();
        let sum_live = uatt_live
            .evaluate(Tier::Lite, &fwd_dual.out_l, &fwd_dual.out_r, false)
            .unwrap();
        let sum_m4 =
            eval_master4x_aligned_uatt(&dual, Tier::Lite, &dry, &dry, sr, 2, Some(&uatt_live))
                .expect("master4x summary");
        assert!(
            sum_live.domains.phase_lock_db < -24.0 && sum_m4.domains.phase_lock_db < -24.0,
            "dual-mode VarPro must keep both Live 2x ({:.2} dB) and Master 4x ({:.2} dB) phase-locked",
            sum_live.domains.phase_lock_db,
            sum_m4.domains.phase_lock_db
        );
    }
}
