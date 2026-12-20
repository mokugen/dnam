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
use crate::losses::fft::{Radix2FftPlan, build_hann_window, compute_welch_seg_starts};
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
const SMALL_SIGNAL_EVAL_LEN: usize = 2_048;
const SMALL_SIGNAL_EVAL_WARMUP: usize = 256;

const _: () = assert!(DUAL_MODE_LIVE_VARPRO_WEIGHT > 0.0 && DUAL_MODE_MASTER_VARPRO_WEIGHT > 0.0);
const _: () = assert!((DUAL_MODE_LIVE_VARPRO_WEIGHT + DUAL_MODE_MASTER_VARPRO_WEIGHT) == 1.0);
const _: () = assert!(DUAL_MODE_SMALL_SIGNAL_PARITY_WEIGHT > 0.0);
const _: () = assert!(SMALL_SIGNAL_PROBE_LEN > SMALL_SIGNAL_PROBE_WARMUP + 256);

fn build_deterministic_small_signal_1e6_probe(
    len: usize,
    sample_rate_hz: f64,
    is_stereo: bool,
) -> (Vec<f64>, Vec<f64>) {
    let make_ch = |mut prng: u64| -> Vec<f64> {
        let mut next_angle = || -> f64 {
            prng = prng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (((prng >> 33) as f64) / ((1_u64 << 31) as f64)) * core::f64::consts::TAU
        };
        if len.is_power_of_two()
            && let Ok(plan) = Radix2FftPlan::new(len)
        {
            let sr = sample_rate_hz.max(8_000.0);
            let df = sr / (len as f64);
            let k_lo = ((40.0 / df).ceil() as usize).max(1);
            let k_hi = ((19_500.0_f64.min(0.45 * sr) / df).floor() as usize).min(len / 2 - 1);
            let mut re = vec![0.0_f64; len];
            let mut im = vec![0.0_f64; len];
            for k in k_lo..=k_hi {
                let ph = next_angle();
                let (s, c) = ph.sin_cos();
                re[k] = c;
                im[k] = s;
                re[len - k] = c;
                im[len - k] = -s;
            }
            plan.ifft_in_place(&mut re, &mut im);
            let rms = (re.iter().map(|&v| v * v).sum::<f64>() / (len as f64)).sqrt();
            let scale = if rms > 1.0e-18 {
                (1.0e-6 / 3.0_f64.sqrt()) / rms
            } else {
                0.0
            };
            for v in &mut re {
                *v *= scale;
            }
            return re;
        }
        (0..len)
            .map(|_| {
                prng = prng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (((prng >> 33) as f64) / ((1_u64 << 31) as f64) - 1.0) * 1.0e-6
            })
            .collect()
    };
    let l = make_ch(0x55AA_1234_9E37_79B9_u64);
    let r = if is_stereo {
        make_ch(0x9E37_79B9_55AA_1234_u64)
    } else {
        l.clone()
    };
    (l, r)
}

/// Measures fast (`< 0.5 ms`) single-weight `REQ-5.5` `40 Hz..20 kHz` small-signal (`1e-6`)
/// broadband Welch passband magnitude parity in dB between `Live 2x` and `Master 4x` on `model`.
pub(in crate::solver::booster) fn eval_small_signal_live_master_parity_db(
    model: &SonaV5ModelF64,
    tier: Tier,
    sample_rate_hz: f64,
    oversample_factor: u16,
    is_stereo: bool,
) -> Option<f64> {
    if oversample_factor < 2 || sample_rate_hz > 100_000.0 {
        return None;
    }
    let bin = encode_v5_model_to_dnam_bin(model, tier).ok()?;
    let view = DnamBinView::parse(&bin).ok()?;
    let (pl, pr) = build_deterministic_small_signal_1e6_probe(
        SMALL_SIGNAL_EVAL_LEN,
        sample_rate_hz,
        is_stereo,
    );
    let render_mode = |offline: bool| -> Option<(Vec<f64>, Vec<f64>)> {
        let mut vm = SonaVm::<DefaultMathBackend>::from_view_owned(
            &view,
            tier,
            sample_rate_hz as f32,
            offline,
        )
        .ok()?;
        let lat = vm.get_latency_samples();
        let n_pad = SMALL_SIGNAL_EVAL_LEN + lat;
        let mut in_l = Vec::with_capacity(n_pad);
        let mut in_r = Vec::with_capacity(n_pad);
        in_l.extend(pl.iter().map(|&v| v as f32));
        in_r.extend(pr.iter().map(|&v| v as f32));
        in_l.resize(n_pad, 0.0);
        in_r.resize(n_pad, 0.0);
        let mut ol = vec![0.0_f32; n_pad];
        let mut or = vec![0.0_f32; n_pad];
        vm.process_block(&in_l, &in_r, &mut ol, &mut or).ok()?;
        Some((
            ol[lat + SMALL_SIGNAL_EVAL_WARMUP..lat + SMALL_SIGNAL_EVAL_LEN]
                .iter()
                .map(|&v| f64::from(v))
                .collect(),
            or[lat + SMALL_SIGNAL_EVAL_WARMUP..lat + SMALL_SIGNAL_EVAL_LEN]
                .iter()
                .map(|&v| f64::from(v))
                .collect(),
        ))
    };
    let (ll, lr) = render_mode(false)?;
    let (ml, mr) = render_mode(true)?;
    let n_act = ll.len().min(ml.len());
    if n_act < 256 {
        return Some(0.0);
    }
    let n_fft = 1_024_usize.min(n_act.next_power_of_two());
    let plan = Radix2FftPlan::new(n_fft).ok()?;
    let (win, _) = build_hann_window(n_fft);
    let starts = if n_act <= n_fft {
        vec![0_usize]
    } else {
        compute_welch_seg_starts(n_act, n_fft).1
    };
    let half = n_fft / 2;
    let mut p_live = vec![0.0_f64; half + 1];
    let mut p_mast = vec![0.0_f64; half + 1];
    let (mut l_re, mut l_im) = (vec![0.0_f64; n_fft], vec![0.0_f64; n_fft]);
    let (mut m_re, mut m_im) = (vec![0.0_f64; n_fft], vec![0.0_f64; n_fft]);
    for &st in &starts {
        l_re.fill(0.0);
        l_im.fill(0.0);
        m_re.fill(0.0);
        m_im.fill(0.0);
        let lim = (st + n_fft).min(n_act) - st;
        for i in 0..lim {
            let w = win[i];
            let idx = st + i;
            l_re[i] = ll[idx] * w;
            l_im[i] = if is_stereo { lr[idx] } else { ll[idx] } * w;
            m_re[i] = ml[idx] * w;
            m_im[i] = if is_stereo { mr[idx] } else { ml[idx] } * w;
        }
        plan.fft_in_place(&mut l_re, &mut l_im);
        plan.fft_in_place(&mut m_re, &mut m_im);
        for k in 0..=half {
            let km = if k == 0 || k == half { k } else { n_fft - k };
            let ll_re = 0.5 * (l_re[k] + l_re[km]);
            let ll_im = 0.5 * (l_im[k] - l_im[km]);
            let lr_re = 0.5 * (l_im[k] + l_im[km]);
            let lr_im = 0.5 * (l_re[km] - l_re[k]);
            p_live[k] += ll_re * ll_re + ll_im * ll_im + lr_re * lr_re + lr_im * lr_im;

            let ml_re = 0.5 * (m_re[k] + m_re[km]);
            let ml_im = 0.5 * (m_im[k] - m_im[km]);
            let mr_re = 0.5 * (m_im[k] + m_im[km]);
            let mr_im = 0.5 * (m_re[km] - m_re[k]);
            p_mast[k] += ml_re * ml_re + ml_im * ml_im + mr_re * mr_re + mr_im * mr_im;
        }
    }
    let df = sample_rate_hz / (n_fft as f64);
    let k_lo = ((40.0 / df).ceil() as usize).max(1);
    let k_hi = ((20_000.0 / df).floor() as usize).min(half);
    let peak_p = p_mast[k_lo..=k_hi].iter().copied().fold(0.0_f64, f64::max);
    if peak_p <= 1.0e-24 {
        return Some(0.0);
    }
    let floor = peak_p * 1.0e-3;
    let mut sum_w = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for k in k_lo..=k_hi {
        if p_mast[k] >= floor && p_live[k] > 1.0e-30 {
            let db = 10.0 * (p_live[k] / p_mast[k]).log10();
            sum_w += p_mast[k];
            sum_sq += p_mast[k] * db * db;
        }
    }
    Some(if sum_w <= 1.0e-30 {
        0.0
    } else {
        (sum_sq / sum_w).sqrt()
    })
}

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
/// single `f64` `uplo='U'` Cholesky solve (`0.30 * G_live + 0.70 * G_m4`), returning
/// `(unregularized, optional_ss_regularized)` so `tier_stage` evaluates the `40 Hz..19.5 kHz`
/// small-signal (`1e-6`) parity-regularized candidate strictly when unregularized parity exceeds
/// `0.055 dB` (`REQ-5.5`, `REQ-5.6`).
pub(in crate::solver::booster) fn solve_dual_mode_varpro_readout_pair(
    src: &SonaV5ModelF64,
    locked_base: &SonaV5ModelF64,
    audio: StereoTrainingPairs<'_>,
    eval_cfg: &SonaV5EvalConfig,
    vp_cfg: &VarProConfig,
) -> Result<(Option<SonaV5ModelF64>, Option<SonaV5ModelF64>), TrainError> {
    if eval_cfg.oversample_factor < 2 || eval_cfg.sample_rate_hz > 100_000.0 {
        return Ok((None, None));
    }
    let delta_pdc = SONA_V5_MASTER_4X_PDC.saturating_sub(CORE_PDC_LIVE_2X);
    let n = audio.aligned_len();
    let warmup_m4 = vp_cfg.warmup_frames + delta_pdc;
    if n <= warmup_m4 + 64 {
        return Ok((None, None));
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

    // Solve unregularized `0.30 * Live 2x + 0.70 * Master 4x` VarPro first so steep-LPF cabinets
    // and already-compliant strips incur zero passband-parity bias; only append the `40 Hz..19.5 kHz`
    // band-limited `1e-6` parity block when unregularized small-signal parity exceeds `0.055 dB`
    // (`REQ-5.5` `< 0.06 dB`).
    let is_stereo_ss = audio.in_l != audio.in_r || audio.target_l != audio.target_r;
    let dim = pw_live.dim;
    let sw_live = DUAL_MODE_LIVE_VARPRO_WEIGHT.sqrt();
    let sw_m4 = DUAL_MODE_MASTER_VARPRO_WEIGHT.sqrt();
    let (cur_wl, cur_wr) = pack_model_readout_weights(&out, eval_cfg.tier);
    let vp_dual = VarProConfig {
        warmup_frames: 0,
        ..*vp_cfg
    };

    let solve_stacked =
        |ss_opt: Option<(&SonaV5BasisMatrix, &SonaV5BasisMatrix, f64, usize)>| -> Result<SonaV5ModelF64, TrainError> {
            let n_ss_act = ss_opt.map_or(0, |(_, _, _, na)| na);
            let n_dual = 2 * n + n_ss_act;
            let mut yw_l = vec![0.0_f64; n_dual];
            let mut yw_r = vec![0.0_f64; n_dual];
            let mut target_e_dual = 0.0_f64;
            for i in 0..n {
                let yl0 = sw_live * ywl_live[i];
                let yr0 = sw_live * ywr_live[i];
                let yl1 = sw_m4 * ywl_m4[i];
                let yr1 = sw_m4 * ywr_m4[i];
                yw_l[i] = yl0;
                yw_r[i] = yr0;
                yw_l[n + i] = yl1;
                yw_r[n + i] = yr1;
                target_e_dual += yl0 * yl0 + yr0 * yr0 + yl1 * yl1 + yr1 * yr1;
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
                if let Some((sl, sm, _, na)) = ss_opt
                    && sw_ss > 0.0
                {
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
                cols_l,
                cols_r,
            };
            let sol = solve_preweighted_varpro_uplo_u(
                &psi_dual,
                &yw_l,
                &yw_r,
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

    let unreg = solve_stacked(None)?;
    let unreg_ss = eval_small_signal_live_master_parity_db(
        &unreg,
        eval_cfg.tier,
        eval_cfg.sample_rate_hz,
        eval_cfg.oversample_factor,
        is_stereo_ss,
    )
    .unwrap_or(0.0);
    if unreg_ss <= 0.055 {
        return Ok((Some(unreg), None));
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
        let reg = solve_stacked(Some((&sl, &sm, ss_in_e, n_ss_act)))?;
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
    Ok((Some(unreg), ss_reg))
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
    let (unreg, ss_reg) =
        solve_dual_mode_varpro_readout_pair(src, locked_base, audio, eval_cfg, vp_cfg)?;
    Ok(ss_reg.or(unreg))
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
                .expect("master4x summary");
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
