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

mod h_diff;
mod small_signal;

pub use h_diff::{
    H_DIFF_DEFAULT_REL_WEIGHT, H_DIFF_NUM_BINS, build_analytical_h_diff_gram_uplo_u,
    solve_h_diff_regularized_varpro_readout,
};
use small_signal::build_deterministic_small_signal_1e6_probe;
pub(in crate::solver::booster) use small_signal::eval_small_signal_live_master_parity_db;

use dnam_kernels::SONA_V5_MASTER_4X_PDC;
use dnam_vm::bin::DnamBinView;
use dnam_vm::{SonaVm, Tier};

use crate::error::TrainError;
use crate::math::DefaultMathBackend;
use crate::perceptual::uatt::{UattEvaluator, UattTierSummary};
use crate::solver::eval::hb31::CORE_PDC_LIVE_2X;
use crate::solver::eval::{
    LowerTierStripCache, SonaV5EvalConfig, extract_v5_basis_matrix_1x_cached,
};
use crate::solver::model::{SonaV5ModelF64, StereoTrainingPairs, encode_v5_model_to_dnam_bin};
#[cfg(test)]
use crate::solver::varpro::solve_alternating_monic_varpro;
use crate::solver::varpro::{
    DryGuideZoneWeights, Erb36WhiteningFilter, SonaV5BasisMatrix, VarProConfig,
    apply_zone_and_erb_weighting_unlocked, extract_v5_basis_matrix_1x,
    extract_v5_basis_matrix_master4x, filter_basis_by_t_reflections, pack_model_readout_weights,
    solve_preweighted_varpro_uplo_u, unpack_readout_weights_into_model,
};

use super::super::wire_snap::{enforce_lower_tier_lock, snap_tier_to_exact_wire};

/// `Master 4x`-prioritized energy weights (`0.30 / 0.70`) assigned to `Live 2x` and `Master 4x`
/// normal equations in [`solve_dual_mode_varpro_readout`] so `Pro@Master4x` stays strictly
/// monotone against `Full@Live2x` (`REQ-5.5`).
const DUAL_MODE_LIVE_VARPRO_WEIGHT: f64 = 0.30;
const DUAL_MODE_MASTER_VARPRO_WEIGHT: f64 = 1.0 - DUAL_MODE_LIVE_VARPRO_WEIGHT;
/// Relative quadratic penalty on `40 Hz..19.5 kHz` band-limited small-signal (`1e-6`) `Live 2x -
/// Master 4x` basis difference suppressing passband warp divergence below `0.06 dB` (`REQ-5.5`)
/// without penalizing `20..24 kHz` `HB31` stopband roll-off.
const DUAL_MODE_SMALL_SIGNAL_PARITY_WEIGHT: f64 = 0.35;
const SMALL_SIGNAL_PROBE_LEN: usize = 1_024;
const SMALL_SIGNAL_PROBE_WARMUP: usize = 64;

const _: () = assert!(DUAL_MODE_LIVE_VARPRO_WEIGHT > 0.0 && DUAL_MODE_MASTER_VARPRO_WEIGHT > 0.0);
const _: () = assert!((DUAL_MODE_LIVE_VARPRO_WEIGHT + DUAL_MODE_MASTER_VARPRO_WEIGHT) == 1.0);
const _: () = assert!(DUAL_MODE_SMALL_SIGNAL_PARITY_WEIGHT > 0.0);
const _: () = assert!(SMALL_SIGNAL_PROBE_LEN > SMALL_SIGNAL_PROBE_WARMUP + 256);

/// Builds a zero-latency aligned `Master 4x` [`UattEvaluator`] on `(dry_guide[..n - pdc_live],
/// target_l[pdc_live..n], target_r[pdc_live..n])` when `oversample_factor >= 2` and `n` exceeds
/// `SONA_V5_MASTER_4X_PDC + 256`, matching external `Master 4x` `PDC = 38` certification windows.
pub(crate) fn build_aligned_master4x_uatt_evaluator(
    dry_guide: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    sample_rate_hz: f64,
    oversample_factor: u16,
    is_stereo: bool,
) -> Result<Option<UattEvaluator>, TrainError> {
    let n = dry_guide.len().min(target_l.len()).min(target_r.len());
    let pdc_live = CORE_PDC_LIVE_2X;
    if oversample_factor < 2
        || sample_rate_hz > 100_000.0
        || n <= SONA_V5_MASTER_4X_PDC + 256
        || n <= pdc_live + 64
    {
        return Ok(None);
    }
    Ok(Some(UattEvaluator::new(
        &dry_guide[..n - pdc_live],
        &target_l[pdc_live..n],
        &target_r[pdc_live..n],
        sample_rate_hz,
        0.0,
        is_stereo,
    )?))
}

/// Evaluates a wire-snapped `SonaV5ModelF64` at `tier` through `SonaVm` in `Master 4x`
/// (`offline_bounce = true`, `REQ-5.5`), returning both its `Master 4x` aligned `UattTierSummary`
/// and post-PDC RMS loudness in dB for `REQ-5.5` `< 0.06 dB` parity gating. Supports both
/// zero-latency `(n - CORE_PDC_LIVE_2X)` evaluators (sliced at `[pdc_master..pdc_master + m]`)
/// and full `n`-frame evaluators (sliced at `[delta_pdc..delta_pdc + n]`).
pub(crate) fn eval_master4x_aligned_uatt_and_rms(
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
    let pdc_live = CORE_PDC_LIVE_2X;
    if pdc_master < pdc_live || n <= pdc_master {
        return None;
    }
    let delta_pdc = pdc_master - pdc_live;
    let uatt_len = uatt.num_frames();
    let (start_off, rms_skip) = if uatt_len == n - pdc_live {
        (pdc_master, 0_usize)
    } else if uatt_len == n {
        (delta_pdc, pdc_live)
    } else {
        return None;
    };
    let n_pad = start_off + uatt_len;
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
    let yl: Vec<f64> = out_l[start_off..start_off + uatt_len]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let yr: Vec<f64> = out_r[start_off..start_off + uatt_len]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let sum = uatt.evaluate(tier, &yl, &yr, false).ok()?;
    let rms_db = signal_rms_db_slice(&yl[rms_skip..], &yr[rms_skip..], is_stereo);
    Some((sum, rms_db))
}

/// Evaluates a wire-snapped `SonaV5ModelF64` at `tier` through `SonaVm` in `Master 4x`
/// (`offline_bounce = true`, `REQ-5.5`), aligned via `delta_pdc` trailing zero-padding onto the
/// full `n`-sample `uatt_master` window (`[delta_pdc..delta_pdc + n]`).
pub(crate) fn eval_master4x_aligned_uatt(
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

/// Joint dual-mode (`0.30 * Live 2x + 0.70 * Master 4x`), optional parity-regularized dual-mode,
/// and pure `Master 4x` `VarPro` readout candidates solved from a single `Live 2x` + `Master 4x`
/// basis extraction pair (`REQ-5.5`, `REQ-5.6`).
pub(in crate::solver::booster) struct DualModeVarProBundle {
    pub dual_unreg: Option<SonaV5ModelF64>,
    pub dual_ss: Option<SonaV5ModelF64>,
    pub master4x: Option<SonaV5ModelF64>,
    pub phi_live: Option<SonaV5BasisMatrix>,
}

/// Projects `src`'s newly unlocked linear readouts (`unlock_from_col..`) onto the exact
/// `Master 4x` (`DECIM63_MASTER + z^-1@2x + HB23 + Box2`, `PDC = 38`) basis via `VarPro`,
/// time-aligned to `Live 2x`-PDC training targets (`delta_pdc = 38 - 20 = 18`), then enforces
/// lower-tier lock and exact wire-snapping (`REQ-5.5`, `REQ-5.6`).
#[cfg(test)]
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
/// single `f64` `uplo='U'` Cholesky solve (`0.30 * Live 2x + 0.70 * Master 4x`), returning
/// `DualModeVarProBundle` (`dual_unreg`, optional `dual_ss`, pure `master4x` solved from the exact
/// same `Master 4x` basis without duplicate extraction, and reusable `Live 2x` `phi_live`;
/// `REQ-5.5`, `REQ-5.6`).
pub(in crate::solver::booster) fn solve_dual_mode_varpro_readout_bundle(
    src: &SonaV5ModelF64,
    locked_base: &SonaV5ModelF64,
    audio: StereoTrainingPairs<'_>,
    eval_cfg: &SonaV5EvalConfig,
    vp_cfg: &VarProConfig,
    lower_cache: Option<&LowerTierStripCache>,
) -> Result<DualModeVarProBundle, TrainError> {
    if eval_cfg.oversample_factor < 2 || eval_cfg.sample_rate_hz > 100_000.0 {
        return Ok(DualModeVarProBundle {
            dual_unreg: None,
            dual_ss: None,
            master4x: None,
            phi_live: None,
        });
    }
    let delta_pdc = SONA_V5_MASTER_4X_PDC.saturating_sub(CORE_PDC_LIVE_2X);
    let n = audio.aligned_len();
    let warmup_m4 = vp_cfg.warmup_frames + delta_pdc;
    if n <= warmup_m4 + 64 {
        return Ok(DualModeVarProBundle {
            dual_unreg: None,
            dual_ss: None,
            master4x: None,
            phi_live: None,
        });
    }

    let mut out = src.clone();
    enforce_lower_tier_lock(&mut out, locked_base, eval_cfg.tier);
    snap_tier_to_exact_wire(&mut out, eval_cfg.tier)?;

    let mut live_cfg = *eval_cfg;
    live_cfg.pss_period_frames = None;
    let phi_live = extract_v5_basis_matrix_1x_cached(
        &out,
        &audio.in_l[..n],
        &audio.in_r[..n],
        &live_cfg,
        lower_cache,
    )?;
    let phi_m4 =
        extract_v5_basis_matrix_master4x(&out, &audio.in_l[..n], &audio.in_r[..n], &live_cfg)?;
    let psi_live = filter_basis_by_t_reflections(&phi_live, &out, &live_cfg);
    let psi_m4 = filter_basis_by_t_reflections(&phi_m4, &out, &live_cfg);

    let (cur_wl, cur_wr) = pack_model_readout_weights(&out, eval_cfg.tier);
    let locked_prefix = (vp_cfg.unlock_from_col > 0).then_some((
        vp_cfg.unlock_from_col,
        cur_wl.as_slice(),
        cur_wr.as_slice(),
    ));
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
    let w_live = apply_zone_and_erb_weighting_unlocked(
        &psi_live,
        (&audio.target_l[..n], &audio.target_r[..n]),
        &zone_live,
        &erb_live,
        vp_cfg.warmup_frames,
        locked_prefix,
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
    let w_m4 = apply_zone_and_erb_weighting_unlocked(
        &psi_m4,
        (&tl_shift, &tr_shift),
        &zone_m4,
        &erb_m4,
        warmup_m4,
        locked_prefix,
    );
    let (pw_live, ywl_live, ywr_live) = (&w_live.psi_w, &w_live.res_w_l, &w_live.res_w_r);
    let (pw_m4, ywl_m4, ywr_m4) = (&w_m4.psi_w, &w_m4.res_w_l, &w_m4.res_w_r);

    // Solve unregularized `0.30 * Live 2x + 0.70 * Master 4x` VarPro first so steep-LPF cabinets
    // and already-compliant strips incur zero passband-parity bias; only append the `40 Hz..19.5 kHz`
    // band-limited `1e-6` parity block when unregularized small-signal parity exceeds `0.055 dB`
    // (`REQ-5.5` `< 0.06 dB`).
    let is_stereo_ss = audio.in_l != audio.in_r || audio.target_l != audio.target_r;
    let dim = pw_live.dim;
    let start_col = vp_cfg.unlock_from_col.min(dim);
    let sw_live = DUAL_MODE_LIVE_VARPRO_WEIGHT.sqrt();
    let sw_m4 = DUAL_MODE_MASTER_VARPRO_WEIGHT.sqrt();
    let target_e_l_dual = DUAL_MODE_LIVE_VARPRO_WEIGHT * w_live.target_e_l
        + DUAL_MODE_MASTER_VARPRO_WEIGHT * w_m4.target_e_l;
    let target_e_r_dual = DUAL_MODE_LIVE_VARPRO_WEIGHT * w_live.target_e_r
        + DUAL_MODE_MASTER_VARPRO_WEIGHT * w_m4.target_e_r;
    let target_e_dual = target_e_l_dual + target_e_r_dual;
    let vp_dual = VarProConfig {
        warmup_frames: 0,
        ..*vp_cfg
    };

    let build_stacked =
        |ss_opt: Option<(&SonaV5BasisMatrix, &SonaV5BasisMatrix, f64, usize)>| -> (SonaV5BasisMatrix, Vec<f64>, Vec<f64>) {
            let n_ss_act = ss_opt.map_or(0, |(_, _, _, na)| na);
            let n_dual = 2 * n + n_ss_act;
            let mut yw_l = vec![0.0_f64; n_dual];
            let mut yw_r = vec![0.0_f64; n_dual];
            for i in 0..n {
                yw_l[i] = sw_live * ywl_live[i];
                yw_r[i] = sw_live * ywr_live[i];
                yw_l[n + i] = sw_m4 * ywl_m4[i];
                yw_r[n + i] = sw_m4 * ywr_m4[i];
            }
            let sw_ss = ss_opt.map_or(0.0, |(_, _, ss_in_e, na)| {
                if na > 0 && ss_in_e > 1.0e-24 && target_e_dual > 1.0e-18 {
                    (DUAL_MODE_SMALL_SIGNAL_PARITY_WEIGHT * target_e_dual / ss_in_e).sqrt()
                } else {
                    0.0
                }
            });
            let mut cols_l = vec![0.0_f64; dim * n_dual];
            let mut cols_r = vec![0.0_f64; dim * n_dual];
            for c in start_col..dim {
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
            if let Some((sl, sm, _, na)) = ss_opt
                && sw_ss > 0.0
            {
                for c in 0..dim {
                    let dst_l = &mut cols_l[c * n_dual..(c + 1) * n_dual];
                    let dst_r = &mut cols_r[c * n_dual..(c + 1) * n_dual];
                    let ssl_l = sl.col_l(c);
                    let ssl_r = sl.col_r(c);
                    let ssm_l = sm.col_l(c);
                    let ssm_r = sm.col_r(c);
                    for k in 0..na {
                        let idx_l = SMALL_SIGNAL_PROBE_WARMUP + k;
                        let idx_m = idx_l + delta_pdc;
                        dst_l[2 * n + k] = sw_ss * (ssl_l[idx_l] - ssm_l[idx_m]);
                        dst_r[2 * n + k] = sw_ss * (ssl_r[idx_l] - ssm_r[idx_m]);
                    }
                }
            }
            let psi_dual = SonaV5BasisMatrix {
                dim,
                num_frames: n_dual,
                tier: eval_cfg.tier,
                mono_4lane: pw_live.mono_4lane && pw_m4.mono_4lane,
                pss_period_frames: None,
                cols_l,
                cols_r,
            };
            (psi_dual, yw_l, yw_r)
        };
    let solve_from_dual = |psi_dual: &SonaV5BasisMatrix,
                           yw_l: &[f64],
                           yw_r: &[f64]|
     -> Result<SonaV5ModelF64, TrainError> {
        let sol = solve_preweighted_varpro_uplo_u(
            psi_dual,
            yw_l,
            yw_r,
            &vp_dual,
            (vp_cfg.unlock_from_col > 0).then_some(cur_wl.as_slice()),
            (vp_cfg.unlock_from_col > 0).then_some(cur_wr.as_slice()),
        )?;
        let mut cand = out.clone();
        unpack_readout_weights_into_model(
            &mut cand,
            eval_cfg.tier,
            &sol.w_l,
            &sol.w_r,
            vp_cfg.unlock_from_col,
        );
        enforce_lower_tier_lock(&mut cand, locked_base, eval_cfg.tier);
        snap_tier_to_exact_wire(&mut cand, eval_cfg.tier)?;
        Ok(cand)
    };

    let master4x = Some(solve_from_dual(pw_m4, ywl_m4, ywr_m4)?);
    let (psi_dual_base, yw_l_base, yw_r_base) = build_stacked(None);
    let unreg = solve_from_dual(&psi_dual_base, &yw_l_base, &yw_r_base)?;
    let unreg_ss = eval_small_signal_live_master_parity_db(
        &unreg,
        eval_cfg.tier,
        eval_cfg.sample_rate_hz,
        eval_cfg.oversample_factor,
        is_stereo_ss,
    )
    .unwrap_or(0.0);
    if unreg_ss <= 0.055 {
        return Ok(DualModeVarProBundle {
            dual_unreg: Some(unreg),
            dual_ss: None,
            master4x,
            phi_live: Some(phi_live),
        });
    }

    // Try fast `~15 us` analytical `64`-bin `H_diff` regularization directly on the dual-rate
    // `0.30 * Live 2x + 0.70 * Master 4x` basis first (`REQ-5.5 < 0.06 dB`), falling back to
    // empirical small-signal `Master 4x` basis stacking only if needed.
    if let Some(hdiff_reg) = h_diff::try_h_diff_fast_parity_candidate(
        &out,
        locked_base,
        &psi_dual_base,
        &yw_l_base,
        &yw_r_base,
        Some((target_e_l_dual, target_e_r_dual)),
        eval_cfg,
        vp_cfg,
        is_stereo_ss,
        unreg_ss,
    ) {
        return Ok(DualModeVarProBundle {
            dual_unreg: Some(unreg),
            dual_ss: Some(hdiff_reg),
            master4x,
            phi_live: Some(phi_live),
        });
    }

    let (ss_l, ss_r) = build_deterministic_small_signal_1e6_probe(
        SMALL_SIGNAL_PROBE_LEN,
        eval_cfg.sample_rate_hz,
        is_stereo_ss,
    );
    let mut ss_l_pad = ss_l.clone();
    let mut ss_r_pad = ss_r.clone();
    ss_l_pad.resize(SMALL_SIGNAL_PROBE_LEN + delta_pdc, 0.0);
    ss_r_pad.resize(SMALL_SIGNAL_PROBE_LEN + delta_pdc, 0.0);
    let ss_pair = extract_v5_basis_matrix_1x(&out, &ss_l, &ss_r, eval_cfg)
        .ok()
        .zip(extract_v5_basis_matrix_master4x(&out, &ss_l_pad, &ss_r_pad, eval_cfg).ok())
        .map(|(fl, fm)| {
            (
                filter_basis_by_t_reflections(&fl, &out, eval_cfg),
                filter_basis_by_t_reflections(&fm, &out, eval_cfg),
            )
        });
    let ss_reg = if let Some((sl, sm)) = ss_pair {
        let ss_in_e: f64 = ss_l[SMALL_SIGNAL_PROBE_WARMUP..]
            .iter()
            .zip(&ss_r[SMALL_SIGNAL_PROBE_WARMUP..])
            .map(|(&l, &r)| l * l + r * r)
            .sum();
        let n_ss_act = SMALL_SIGNAL_PROBE_LEN - SMALL_SIGNAL_PROBE_WARMUP;
        let (psi_ss, yw_l_ss, yw_r_ss) = build_stacked(Some((&sl, &sm, ss_in_e, n_ss_act)));
        let reg = solve_from_dual(&psi_ss, &yw_l_ss, &yw_r_ss)?;
        let reg_ss = eval_small_signal_live_master_parity_db(
            &reg,
            eval_cfg.tier,
            eval_cfg.sample_rate_hz,
            eval_cfg.oversample_factor,
            is_stereo_ss,
        )
        .unwrap_or(unreg_ss);
        (reg_ss < unreg_ss).then_some(reg)
    } else {
        None
    };
    Ok(DualModeVarProBundle {
        dual_unreg: Some(unreg),
        dual_ss: ss_reg,
        master4x,
        phi_live: Some(phi_live),
    })
}

/// Solves a single locked `[W_ro, G_di]` readout across both `Live 2x` (`PDC = 20`) and
/// `Master 4x` (`PDC = 38`, `REQ-5.5`), preferring the conditional small-signal parity-regularized
/// candidate when unregularized parity exceeds `0.055 dB`.
#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::solver::booster) fn solve_dual_mode_varpro_readout(
    src: &SonaV5ModelF64,
    locked_base: &SonaV5ModelF64,
    audio: StereoTrainingPairs<'_>,
    eval_cfg: &SonaV5EvalConfig,
    vp_cfg: &VarProConfig,
) -> Result<Option<SonaV5ModelF64>, TrainError> {
    let bundle =
        solve_dual_mode_varpro_readout_bundle(src, locked_base, audio, eval_cfg, vp_cfg, None)?;
    Ok(bundle.dual_ss.or(bundle.dual_unreg))
}

/// Combined dual-mode (`Live 2x` + `Master 4x`, `REQ-5.5`) UATT composite score preventing
/// upper tiers from overfitting `Live 2x` half-band/ADAA1 droop at the expense of `Master 4x`.
#[inline]
pub(crate) fn dual_mode_score(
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
/// band), small-signal `40 Hz..20 kHz` passband parity guard (`<= 0.045 dB` free band), and
/// cross-mode `Live 2x -> Master 4x` monotonicity preference so `Lite` candidate pools select
/// `REQ-5.5`-compliant, `Master 4x`-monotone readouts over `Live 2x`-only overfits.
#[inline]
pub(in crate::solver::booster) fn dual_mode_score_with_rms_guard(
    live: &UattTierSummary,
    live_rms_db: f64,
    master: Option<&(UattTierSummary, f64)>,
    ss_parity_db: Option<f64>,
    is_stereo: bool,
) -> f64 {
    let base = dual_mode_score(live, master.map(|(m, _)| m), is_stereo);
    let ss_pen = ss_parity_db.map_or(0.0, |db| {
        if !db.is_finite() {
            10.0
        } else {
            (1.5 * (db - 0.045).max(0.0) + 12.0 * (db - 0.058).max(0.0)).min(0.14)
        }
    });
    if let Some((m_sum, m_rms_db)) = master {
        let excess = ((live_rms_db - *m_rms_db).abs() - 0.04).max(0.0);
        let phase_lag = (m_sum.domains.phase_lock_db - live.domains.phase_lock_db).max(0.0);
        let mono_pen = if crate::perceptual::uatt::is_uatt_pair_monotone(live, m_sum) {
            0.05 * phase_lag
        } else {
            let s_live = live.composite_score(is_stereo, false);
            let s_master = m_sum.composite_score(is_stereo, false);
            0.15 * base + 4.0 * (s_master - s_live).max(0.0) + 0.20 * phase_lag
        };
        base + 12.0 * excess + ss_pen + mono_pen
    } else {
        base + ss_pen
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
                .expect("master4x summary (n-frame)");
        let uatt_m4_zero = build_aligned_master4x_uatt_evaluator(
            &dry_guide,
            &y_truth.out_l,
            &y_truth.out_r,
            sr,
            2,
            false,
        )
        .unwrap()
        .expect("zero-latency master4x evaluator");
        let (sum_m4_zero, rms_m4_zero) = eval_master4x_aligned_uatt_and_rms(
            &dual,
            Tier::Lite,
            (&dry, &dry),
            sr,
            2,
            Some(&uatt_m4_zero),
            false,
        )
        .expect("master4x summary (zero-latency n-20)");
        assert!(
            rms_m4_zero.is_finite() && sum_m4_zero.domains.phase_lock_db < -24.0,
            "zero-latency aligned master4x summary must be valid and phase-locked: {:.2} dB",
            sum_m4_zero.domains.phase_lock_db
        );
        assert!(
            sum_live.domains.phase_lock_db < -24.0 && sum_m4.domains.phase_lock_db < -24.0,
            "dual-mode VarPro must keep both Live 2x ({:.2} dB) and Master 4x ({:.2} dB) phase-locked",
            sum_live.domains.phase_lock_db,
            sum_m4.domains.phase_lock_db
        );
        let ss_truth = eval_small_signal_live_master_parity_db(&truth, Tier::Lite, sr, 2, false)
            .expect("truth small-signal parity");
        let ss_dual = eval_small_signal_live_master_parity_db(&dual, Tier::Lite, sr, 2, false)
            .expect("dual small-signal parity");
        assert!(
            ss_dual <= ss_truth + 0.02,
            "dual-mode VarPro must not degrade small-signal parity vs truth (dual={ss_dual:.4} dB, truth={ss_truth:.4} dB)"
        );

        // Verify critically-damped strip with high-frequency SVF cutoffs clears REQ-5.5 < 0.06 dB.
        let mut damped = SonaV5ModelF64::new(sr);
        damped.oversample_factor = 2;
        damped.header_flags = DNBN_FLAG_SINGLE_INPUT;
        crate::solver::booster::set_strip_unity_passthrough(&mut damped.strips[0]);
        damped.strips[0].stages_l[0].log2_fc_hz = [13.8; 4];
        damped.strips[0].stages_l[0].k = [1.8; 4];
        damped.strips[0].stages_l[0].c_lp = [-0.2; 4];
        damped.strips[0].stages_l[0].c_u = [0.75; 4];
        damped.strips[0].stages_s[0].drive = [1.1, 2.0, 3.2, 5.0];
        damped.strips[0].stages_s[0].lin_mix = [0.02, 0.0, 0.0, 0.0];
        damped.strips[0].w_ro_lr[0][16] = 0.55;
        damped.strips[0].w_ro_lr[1][16] = 0.55;
        snap_tier_to_exact_wire(&mut damped, Tier::Lite).unwrap();
        let y_damp = eval_v5_model_forward(&damped, &dry, &dry, &eval_cfg).unwrap();
        let mut damp_probe = damped.clone();
        damp_probe.strips[0].w_ro_lr = [[0.0; 28]; 2];
        damp_probe.g_di_lr = [0.0; 2];
        let damp_dual = solve_dual_mode_varpro_readout(
            &damp_probe,
            &damp_probe,
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &y_damp.out_l,
                target_r: &y_damp.out_r,
            },
            &eval_cfg,
            &VarProConfig {
                lock_g_di_zero: true,
                ..vp_cfg
            },
        )
        .unwrap()
        .expect("damped dual-mode solution");
        let ss_damp = eval_small_signal_live_master_parity_db(&damp_dual, Tier::Lite, sr, 2, false)
            .expect("damped small-signal parity");
        assert!(
            ss_damp < 0.055,
            "damped dual-mode VarPro must clear REQ-5.5 < 0.06 dB (got {ss_damp:.4} dB)"
        );
        let damp_pairs = StereoTrainingPairs {
            in_l: &dry,
            in_r: &dry,
            target_l: &y_damp.out_l,
            target_r: &y_damp.out_r,
        };
        let damp_vp = VarProConfig {
            lock_g_di_zero: true,
            ..vp_cfg
        };
        let m4_ref = solve_master4x_varpro_readout(
            &damp_probe,
            &damp_probe,
            damp_pairs,
            &eval_cfg,
            &damp_vp,
        )
        .unwrap()
        .expect("ref master4x");
        let bundle = solve_dual_mode_varpro_readout_bundle(
            &damp_probe,
            &damp_probe,
            damp_pairs,
            &eval_cfg,
            &damp_vp,
            None,
        )
        .unwrap();
        let m4_bundle = bundle.master4x.expect("bundle master4x");
        assert_eq!(m4_bundle.strips[0].w_ro_lr, m4_ref.strips[0].w_ro_lr);
        assert_eq!(m4_bundle.g_di_lr, m4_ref.g_di_lr);

        // Verify `dual_mode_score_with_rms_guard` is strictly monotonic in base UATT score
        // (so a poor unconverged candidate can never outscore a converged candidate via a
        // discontinuous penalty cliff) while still preferring REQ-5.5-compliant readouts.
        let mk_sum = |pl_db: f64, ltas: f64| {
            let d = crate::perceptual::uatt::UattDomainMetrics {
                phase_lock_db: pl_db,
                tone_ltas_db: ltas,
                ..Default::default()
            };
            UattTierSummary::from_domains(Tier::Lite, d, 0.99, 0.0, false, false)
        };
        let good = mk_sum(-42.0, 0.05);
        let good_reg = mk_sum(-40.0, 0.06);
        let bad = mk_sum(-12.0, 6.0);
        let sc_good_unreg = dual_mode_score_with_rms_guard(
            &good,
            -14.0,
            Some(&(good.clone(), -14.0)),
            Some(0.12),
            false,
        );
        let sc_good_reg = dual_mode_score_with_rms_guard(
            &good_reg,
            -14.0,
            Some(&(good_reg.clone(), -14.0)),
            Some(0.02),
            false,
        );
        let sc_bad = dual_mode_score_with_rms_guard(
            &bad,
            -14.0,
            Some(&(bad.clone(), -14.0)),
            Some(0.50),
            false,
        );
        assert!(sc_good_reg < sc_good_unreg && sc_good_unreg < sc_bad);
    }
}
