//! Dual-mode (`Live 2x` + `Master 4x`) `28`-feature `ReferencePivot` metric Gram construction
//! and off-pivot stationary + settled outer V-fold sweep window ridge displacement extraction
//! (`ADR-0030`, `REQ-1.6`, `REQ-1.9`, `ref[train.pipeline.backbone-trajectory-opt]`,
//! `ref[train.pipeline.control-projection-fit]`).

use dnam_kernels::{SONA_V5_FEATURES_PER_STRIP, SONA_V5_MASTER_4X_PDC};
use dnam_vm::bin::DNBN_FLAG_STEREO_OUT;

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::losses::fft::{Radix2FftPlan, build_hann_window};
use crate::solver::eval::{CORE_PDC_LIVE_2X, SonaV5EvalConfig, eval_v5_model_forward};
use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::is_op_t_quad_active;
use crate::solver::varpro::{
    DryGuideZoneWeights, Erb36WhiteningFilter, SonaV5BasisMatrix, apply_zone_and_erb_weighting,
    extract_v5_basis_matrix_1x, extract_v5_basis_matrix_master4x, filter_basis_by_t_reflections,
};
use crate::solver::vector_fit::hz_to_erb;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::stem::AfarsControlStem;
use super::{SVD_MIN_EXPLAINED_R2, SVD_PROBE_MAX_FRAMES, SVD_RIDGE_REL_FLOOR};

/// Minimum window frame span accepted for outer V-fold sweep window displacement extraction (`512`).
pub(super) const SWEEP_OUTER_WIN_MIN_FRAMES: usize = 512;

/// Minimum control-space L-infinity offset from `ReferencePivot` required for an outer V-fold
/// sweep window (`||u_win - u_pivot||_inf >= 0.45`).
pub(super) const SWEEP_OUTER_WIN_MIN_CTRL_DIST: f64 = 0.45;

/// Maximum settled outer V-fold windows sampled per sweep stem (`2` most extreme).
const SWEEP_MAX_OUTER_WINDOWS_PER_STEM: usize = 2;
const BROADBAND_ERB_BANDS: usize = 36;
const BROADBAND_FFT_LEN: usize = 512;

const _: () = assert!(SWEEP_OUTER_WIN_MIN_FRAMES >= 256 && SWEEP_OUTER_WIN_MIN_FRAMES <= 4_096);
const _: () = assert!(SWEEP_OUTER_WIN_MIN_CTRL_DIST > 0.1 && SWEEP_OUTER_WIN_MIN_CTRL_DIST < 0.9);

/// Counts how many of `36` ERB bands in `[20 Hz, min(20 kHz, 0.49 * sr)]` carry `>= 1e-3` of peak
/// band energy in `sig`, guarding `28`-feature sweep-window ridge solves against narrowband tones.
fn count_active_erb_bands(sig: &[f64], sr_hz: f64) -> usize {
    if sig.len() < BROADBAND_FFT_LEN {
        return 0;
    }
    let Ok(plan) = Radix2FftPlan::new(BROADBAND_FFT_LEN) else {
        return 0;
    };
    let (hann, _) = build_hann_window(BROADBAND_FFT_LEN);
    let f_lo = 20.0_f64;
    let f_hi = 20_000.0_f64.min(0.49 * sr_hz.max(8_000.0));
    if f_hi <= f_lo {
        return 0;
    }
    let e_lo = hz_to_erb(f_lo);
    let e_span = (hz_to_erb(f_hi) - e_lo).max(1.0e-6);
    let half = BROADBAND_FFT_LEN / 2;
    let mut bin_band = [None; BROADBAND_FFT_LEN / 2 + 1];
    for (bin, slot) in bin_band.iter_mut().enumerate().take(half + 1) {
        let f = (bin as f64) * sr_hz / (BROADBAND_FFT_LEN as f64);
        if f >= f_lo && f <= f_hi {
            let t = ((hz_to_erb(f) - e_lo) / e_span).clamp(0.0, 0.999_999);
            *slot = Some((t * (BROADBAND_ERB_BANDS as f64)) as usize);
        }
    }
    let mut psd = [0.0_f64; BROADBAND_ERB_BANDS];
    let mut re = vec![0.0_f64; BROADBAND_FFT_LEN];
    let mut im = vec![0.0_f64; BROADBAND_FFT_LEN];
    let hop = BROADBAND_FFT_LEN / 2;
    let mut pos = 0_usize;
    while pos + BROADBAND_FFT_LEN <= sig.len() {
        for k in 0..BROADBAND_FFT_LEN {
            re[k] = sig[pos + k] * hann[k];
            im[k] = 0.0;
        }
        plan.fft_in_place(&mut re, &mut im);
        for (bin, &band_opt) in bin_band.iter().enumerate() {
            if let Some(b) = band_opt {
                psd[b] += re[bin] * re[bin] + im[bin] * im[bin];
            }
        }
        pos += hop;
    }
    let max_p = psd.iter().copied().fold(0.0_f64, f64::max);
    if max_p <= 1.0e-18 {
        return 0;
    }
    let floor = 1.0e-3 * max_p;
    psd.iter().filter(|&&p| p >= floor).count()
}

/// One solved off-pivot stationary stem or settled outer V-fold window displacement observation.
pub(super) struct RidgeDisplacementObs {
    pub dw_l: [f64; SONA_V5_FEATURES_PER_STRIP],
    pub dw_r: [f64; SONA_V5_FEATURES_PER_STRIP],
    pub explained_r2: f64,
    pub audibility: f64,
}

#[inline]
pub(super) fn can_stack_master4x_svd(
    model: &SonaV5ModelF64,
    cfg: &SonaV5EvalConfig,
    n: usize,
    w: usize,
) -> bool {
    let delta_pdc = SONA_V5_MASTER_4X_PDC.saturating_sub(CORE_PDC_LIVE_2X);
    if cfg.oversample_factor < 2
        || cfg.sample_rate_hz > 100_000.0
        || n <= w + delta_pdc + 64
        || model.pooled_q.post_mix > 0.0
        || model.pooled_p.crossbar_op_gains[1].abs() > 1.0e-12
    {
        return false;
    }
    if cfg.wet_scale != 0.0 {
        let n_q = SonaV5ModelF64::tier_transport_quad_count(cfg.tier);
        if (0..n_q).any(|q| is_op_t_quad_active(&model.transport_quads[q])) {
            return false;
        }
    }
    true
}

pub(super) fn contract_m4_base(
    psi_m4: &SonaV5BasisMatrix,
    model: &SonaV5ModelF64,
) -> (Vec<f64>, Vec<f64>) {
    let (mut bl, mut br) = psi_m4.contract_model_readout(model);
    if (model.header_flags & DNBN_FLAG_STEREO_OUT) == 0 {
        for i in 0..bl.len().min(br.len()) {
            let m = 0.5 * (bl[i] + br[i]);
            bl[i] = m;
            br[i] = m;
        }
    }
    (bl, br)
}

/// Builds an unregularized dual-mode (`Live 2x` + optional `Master 4x`) `28 x 28` `uplo='U'`
/// channel Gram matrix for `Strip 0` over `[w_start..n_end)` (`w_m4..n_end` for `Master 4x`).
pub(super) fn build_strip0_gram_28_dual_raw(
    cols_live: &[f64],
    cols_m4: Option<&[f64]>,
    num_frames: usize,
    w_start: usize,
    w_m4: usize,
    n_end: usize,
) -> (Vec<f64>, f64) {
    let mut gram = vec![0.0_f64; uplo_u_packed_len(SONA_V5_FEATURES_PER_STRIP)];
    let (wl, wm) = if cols_m4.is_some() {
        (0.5, 0.5)
    } else {
        (1.0, 0.0)
    };
    let mut max_diag = 0.0_f64;
    for c in 0..SONA_V5_FEATURES_PER_STRIP {
        let col_c = &cols_live[c * num_frames + w_start..c * num_frames + n_end];
        let col_off = uplo_u_index(0, c);
        for r in 0..=c {
            let col_r = &cols_live[r * num_frames + w_start..r * num_frames + n_end];
            let mut dot = wl * col_r.iter().zip(col_c).map(|(&a, &b)| a * b).sum::<f64>();
            if let Some(cm4) = cols_m4 {
                let mc = &cm4[c * num_frames + w_m4..c * num_frames + n_end];
                let mr = &cm4[r * num_frames + w_m4..r * num_frames + n_end];
                dot += wm * mr.iter().zip(mc).map(|(&a, &b)| a * b).sum::<f64>();
            }
            gram[col_off + r] = dot;
            if r == c {
                max_diag = max_diag.max(dot);
            }
        }
    }
    (gram, max_diag)
}

fn build_strip0_gram_28_dual(
    cols_live: &[f64],
    cols_m4: Option<&[f64]>,
    num_frames: usize,
    w_start: usize,
    w_m4: usize,
    n_end: usize,
    ridge_rel: f64,
) -> Vec<f64> {
    let (mut gram, max_diag) =
        build_strip0_gram_28_dual_raw(cols_live, cols_m4, num_frames, w_start, w_m4, n_end);
    let ridge = (max_diag * ridge_rel.max(SVD_RIDGE_REL_FLOOR)).max(1.0e-12);
    for c in 0..SONA_V5_FEATURES_PER_STRIP {
        gram[uplo_u_index(c, c)] += ridge;
    }
    gram
}

#[allow(clippy::too_many_arguments)]
fn solve_channel_ridge_delta_28_dual(
    cols_live: &[f64],
    cols_m4: Option<&[f64]>,
    gram_reg: &[f64],
    num_frames: usize,
    res_live: &[f64],
    res_m4: Option<&[f64]>,
    w_start: usize,
    w_m4: usize,
    n_end: usize,
) -> Option<([f64; SONA_V5_FEATURES_PER_STRIP], f64, f64)> {
    let (wl, wm) = if cols_m4.is_some() && res_m4.is_some() {
        (0.5, 0.5)
    } else {
        (1.0, 0.0)
    };
    let mut rhs = [0.0_f64; SONA_V5_FEATURES_PER_STRIP];
    for (c, slot) in rhs.iter_mut().enumerate() {
        let col_c = &cols_live[c * num_frames + w_start..c * num_frames + n_end];
        let mut r_val = wl
            * col_c
                .iter()
                .zip(res_live)
                .map(|(&p, &r)| p * r)
                .sum::<f64>();
        if let (Some(cm4), Some(rm4)) = (cols_m4, res_m4) {
            let mc = &cm4[c * num_frames + w_m4..c * num_frames + n_end];
            r_val += wm * mc.iter().zip(rm4).map(|(&p, &r)| p * r).sum::<f64>();
        }
        *slot = r_val;
    }
    let sol = solve_uplo_u_cholesky(gram_reg, &rhs, 1.0e-12).ok()?;
    let mut dw = [0.0_f64; SONA_V5_FEATURES_PER_STRIP];
    for (f, &v) in sol.iter().take(SONA_V5_FEATURES_PER_STRIP).enumerate() {
        if !v.is_finite() {
            return None;
        }
        dw[f] = v;
    }
    let m = n_end - w_start;
    let mut pred = vec![0.0_f64; m];
    for (f, &w) in dw.iter().enumerate() {
        if w == 0.0 {
            continue;
        }
        let col_f = &cols_live[f * num_frames + w_start..f * num_frames + n_end];
        for (p, &phi) in pred.iter_mut().zip(col_f) {
            *p += w * phi;
        }
    }
    let e_res: f64 = res_live.iter().map(|&r| r * r).sum();
    let e_after: f64 = res_live
        .iter()
        .zip(&pred)
        .map(|(&r, &p)| (r - p) * (r - p))
        .sum();
    Some((dw, e_res, e_after))
}

/// Slices the first `28` (`Strip 0`) basis columns from `psi` over `[st..en)` without re-running
/// the Strip-0 forward pass (`0` extra basis extractions when `same_dry`).
fn slice_strip0_basis(psi: &SonaV5BasisMatrix, st: usize, en: usize) -> SonaV5BasisMatrix {
    let seg_len = en.saturating_sub(st);
    let dim = psi.dim.min(SONA_V5_FEATURES_PER_STRIP);
    let mut cols_l = vec![0.0_f64; dim * seg_len];
    let mut cols_r = if psi.mono_4lane {
        Vec::new()
    } else {
        vec![0.0_f64; dim * seg_len]
    };
    for c in 0..dim {
        let src_off = c * psi.num_frames + st;
        let dst_off = c * seg_len;
        cols_l[dst_off..dst_off + seg_len].copy_from_slice(&psi.cols_l[src_off..src_off + seg_len]);
        if !psi.mono_4lane {
            cols_r[dst_off..dst_off + seg_len]
                .copy_from_slice(&psi.cols_r[src_off..src_off + seg_len]);
        }
    }
    SonaV5BasisMatrix {
        tier: psi.tier,
        dim,
        num_frames: seg_len,
        mono_4lane: psi.mono_4lane,
        pss_period_frames: None,
        cols_l,
        cols_r,
    }
}

/// Evaluates a single aligned segment (`dry`, `target`, `base`, `psi_live`, optional `m4`) and
/// returns `(RidgeDisplacementObs, r2)` if it clears `SVD_MIN_EXPLAINED_R2`.
#[allow(clippy::too_many_arguments)]
fn solve_segment_ridge_displacement(
    dry_l: &[f64],
    dry_r: &[f64],
    tgt_l: &[f64],
    tgt_r: &[f64],
    base_l: &[f64],
    base_r: &[f64],
    psi_live: &SonaV5BasisMatrix,
    m4_ref: Option<(&SonaV5BasisMatrix, &[f64], &[f64])>,
    w_start: usize,
    sr: f64,
    is_stereo: bool,
    ridge_rel: f64,
    star_e_target: f64,
    stem_weight: f64,
) -> (Option<RidgeDisplacementObs>, f64) {
    let ns = dry_l
        .len()
        .min(dry_r.len())
        .min(tgt_l.len())
        .min(tgt_r.len())
        .min(base_l.len())
        .min(base_r.len())
        .min(psi_live.num_frames);
    if ns <= w_start + 64 {
        return (None, 0.0);
    }
    let delta_pdc = SONA_V5_MASTER_4X_PDC.saturating_sub(CORE_PDC_LIVE_2X);
    let w_m4 = w_start + delta_pdc;

    let mut res_full_l = vec![0.0_f64; ns];
    let mut res_full_r = vec![0.0_f64; ns];
    let mut e_res_raw = 0.0_f64;
    for i in 0..ns {
        res_full_l[i] = tgt_l[i] - base_l[i];
        res_full_r[i] = if is_stereo {
            tgt_r[i] - base_r[i]
        } else {
            res_full_l[i]
        };
        if i >= w_start {
            e_res_raw += res_full_l[i] * res_full_l[i];
            if is_stereo {
                e_res_raw += res_full_r[i] * res_full_r[i];
            }
        }
    }
    let tgt_r_slice = if is_stereo {
        &tgt_r[..ns]
    } else {
        &tgt_l[..ns]
    };
    let zone_live = DryGuideZoneWeights::build(
        &dry_l[..ns],
        &dry_r[..ns],
        &tgt_l[..ns],
        tgt_r_slice,
        w_start,
        sr,
    );
    let Ok(erb_live) = Erb36WhiteningFilter::build(&tgt_l[..ns], tgt_r_slice, None, 0.95, sr)
    else {
        return (None, 0.0);
    };
    let (pw_live, rwl_live, rwr_live) = apply_zone_and_erb_weighting(
        psi_live,
        &res_full_l,
        &res_full_r,
        &zone_live,
        &erb_live,
        w_start,
    );
    let mut tw_l = vec![0.0_f64; ns];
    let mut tw_r = vec![0.0_f64; ns];
    erb_live.apply_pair(&tgt_l[..ns], tgt_r_slice, &mut tw_l, &mut tw_r);
    let mut e_tgt_l = 0.0_f64;
    let mut e_tgt_r = 0.0_f64;
    for i in w_start..ns {
        let w_z = zone_live.frame_weights[i].max(0.0);
        e_tgt_l += w_z * tw_l[i] * tw_l[i];
        if is_stereo {
            e_tgt_r += w_z * tw_r[i] * tw_r[i];
        }
    }

    let pw_m4_bundle = m4_ref.and_then(|(psi_m4, bl_m4, br_m4)| {
        if ns <= w_m4 + 64 || psi_m4.num_frames < ns || bl_m4.len() < ns || br_m4.len() < ns {
            return None;
        }
        let mut tl_sh = vec![0.0_f64; ns];
        let mut tr_sh = vec![0.0_f64; ns];
        tl_sh[delta_pdc..ns].copy_from_slice(&tgt_l[..ns - delta_pdc]);
        tr_sh[delta_pdc..ns].copy_from_slice(&tgt_r_slice[..ns - delta_pdc]);
        let mut rm4_l = vec![0.0_f64; ns];
        let mut rm4_r = vec![0.0_f64; ns];
        for i in delta_pdc..ns {
            rm4_l[i] = tl_sh[i] - bl_m4[i];
            rm4_r[i] = if is_stereo {
                tr_sh[i] - br_m4[i]
            } else {
                rm4_l[i]
            };
        }
        let mut dl_sh = vec![0.0_f64; ns];
        let mut dr_sh = vec![0.0_f64; ns];
        dl_sh[delta_pdc..ns].copy_from_slice(&dry_l[..ns - delta_pdc]);
        dr_sh[delta_pdc..ns].copy_from_slice(&dry_r[..ns - delta_pdc]);
        let zone_m4 = DryGuideZoneWeights::build(&dl_sh, &dr_sh, &tl_sh, &tr_sh, w_m4, sr);
        let erb_m4 = Erb36WhiteningFilter::build(&tl_sh, &tr_sh, None, 0.95, sr).ok()?;
        Some(apply_zone_and_erb_weighting(
            psi_m4, &rm4_l, &rm4_r, &zone_m4, &erb_m4, w_m4,
        ))
    });

    let gl_w = build_strip0_gram_28_dual(
        &pw_live.cols_l,
        pw_m4_bundle.as_ref().map(|(p, _, _)| p.cols_l.as_slice()),
        ns,
        w_start,
        w_m4,
        ns,
        ridge_rel,
    );
    let Some((dw_l, el_res, el_after)) = solve_channel_ridge_delta_28_dual(
        &pw_live.cols_l,
        pw_m4_bundle.as_ref().map(|(p, _, _)| p.cols_l.as_slice()),
        &gl_w,
        ns,
        &rwl_live[w_start..ns],
        pw_m4_bundle.as_ref().map(|(_, rl, _)| &rl[w_m4..ns]),
        w_start,
        w_m4,
        ns,
    ) else {
        return (None, 0.0);
    };

    let (dw_r, e_res_tot, e_after_tot, e_tgt_tot) = if is_stereo {
        let cols_r = if pw_live.mono_4lane {
            &pw_live.cols_l
        } else {
            &pw_live.cols_r
        };
        let cols_m4_r = pw_m4_bundle.as_ref().map(|(p, _, _)| {
            if p.mono_4lane {
                p.cols_l.as_slice()
            } else {
                p.cols_r.as_slice()
            }
        });
        let gr_w = if pw_live.mono_4lane {
            None
        } else {
            Some(build_strip0_gram_28_dual(
                cols_r, cols_m4_r, ns, w_start, w_m4, ns, ridge_rel,
            ))
        };
        let Some((dwr, er_res, er_after)) = solve_channel_ridge_delta_28_dual(
            cols_r,
            cols_m4_r,
            gr_w.as_deref().unwrap_or(&gl_w),
            ns,
            &rwr_live[w_start..ns],
            pw_m4_bundle.as_ref().map(|(_, _, rr)| &rr[w_m4..ns]),
            w_start,
            w_m4,
            ns,
        ) else {
            return (None, 0.0);
        };
        (dwr, el_res + er_res, el_after + er_after, e_tgt_l + e_tgt_r)
    } else {
        (dw_l, el_res, el_after, e_tgt_l)
    };

    if e_res_tot <= 1.0e-12 || e_tgt_tot <= 1.0e-12 {
        return (None, 0.0);
    }
    let r2_res = (1.0 - e_after_tot / e_res_tot).clamp(0.0, 1.0);
    let r2_tgt = (1.0 - e_after_tot / e_tgt_tot).clamp(0.0, 1.0);
    let r2 = r2_res.min(r2_tgt);
    if r2 <= SVD_MIN_EXPLAINED_R2 {
        return (None, r2);
    }

    let audibility = (e_res_raw / (e_res_raw + 1.0e-4 * star_e_target.max(1.0e-9)))
        .sqrt()
        .clamp(0.0, 1.0)
        * stem_weight.sqrt().clamp(0.25, 1.0);
    (
        Some(RidgeDisplacementObs {
            dw_l,
            dw_r,
            explained_r2: r2,
            audibility: audibility.clamp(1.0e-6, 1.0),
        }),
        r2,
    )
}

/// Extracts `ReferencePivot`'s weighted dual-mode unregularized `28 x 28` channel Gram matrices
/// `(G_{0,L}, Option<G_{0,R}>)` on `star[..n_probe]`.
pub(super) fn build_reference_pivot_gram_28_dual(
    star: &AfarsControlStem<'_>,
    psi_star: &SonaV5BasisMatrix,
    psi_star_m4: Option<&SonaV5BasisMatrix>,
    n_probe: usize,
    w_start: usize,
    sr: f64,
    is_stereo: bool,
) -> (Vec<f64>, Option<Vec<f64>>) {
    let delta_pdc = SONA_V5_MASTER_4X_PDC.saturating_sub(CORE_PDC_LIVE_2X);
    let w_m4 = w_start + delta_pdc;
    let tgt_r = if is_stereo {
        &star.target_r[..n_probe]
    } else {
        &star.target_l[..n_probe]
    };
    let zone_live = DryGuideZoneWeights::build(
        &star.dry_l[..n_probe],
        &star.dry_r[..n_probe],
        &star.target_l[..n_probe],
        tgt_r,
        w_start,
        sr,
    );
    let zeros = vec![0.0_f64; n_probe];
    let pw_live =
        match Erb36WhiteningFilter::build(&star.target_l[..n_probe], tgt_r, None, 0.95, sr) {
            Ok(erb) => {
                apply_zone_and_erb_weighting(psi_star, &zeros, &zeros, &zone_live, &erb, w_start).0
            }
            Err(_) => psi_star.clone(),
        };
    let pw_m4 = psi_star_m4.and_then(|pm4| {
        if n_probe <= w_m4 + 64 {
            return None;
        }
        let mut tl_sh = vec![0.0_f64; n_probe];
        let mut tr_sh = vec![0.0_f64; n_probe];
        tl_sh[delta_pdc..n_probe].copy_from_slice(&star.target_l[..n_probe - delta_pdc]);
        tr_sh[delta_pdc..n_probe].copy_from_slice(&tgt_r[..n_probe - delta_pdc]);
        let mut dl_sh = vec![0.0_f64; n_probe];
        let mut dr_sh = vec![0.0_f64; n_probe];
        dl_sh[delta_pdc..n_probe].copy_from_slice(&star.dry_l[..n_probe - delta_pdc]);
        dr_sh[delta_pdc..n_probe].copy_from_slice(&star.dry_r[..n_probe - delta_pdc]);
        let zm4 = DryGuideZoneWeights::build(&dl_sh, &dr_sh, &tl_sh, &tr_sh, w_m4, sr);
        let erb = Erb36WhiteningFilter::build(&tl_sh, &tr_sh, None, 0.95, sr).ok()?;
        Some(apply_zone_and_erb_weighting(pm4, &zeros, &zeros, &zm4, &erb, w_m4).0)
    });

    let (gl, _) = build_strip0_gram_28_dual_raw(
        &pw_live.cols_l,
        pw_m4.as_ref().map(|p| p.cols_l.as_slice()),
        n_probe,
        w_start,
        w_m4,
        n_probe,
    );
    let gr = if is_stereo && !pw_live.mono_4lane {
        let m4_r = pw_m4.as_ref().map(|p| {
            if p.mono_4lane {
                p.cols_l.as_slice()
            } else {
                p.cols_r.as_slice()
            }
        });
        Some(
            build_strip0_gram_28_dual_raw(&pw_live.cols_r, m4_r, n_probe, w_start, w_m4, n_probe).0,
        )
    } else {
        None
    };
    (gl, gr)
}

/// Collects ridge displacements across all enabled off-pivot stationary stems AND settled outer
/// V-fold sweep windows (`||u_win - u_pivot||_inf >= 0.45`, reusing `psi_star` slices on matching
/// dry segments). Returns `(observations, max_r2)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn collect_off_pivot_ridge_displacements(
    model: &SonaV5ModelF64,
    stems: &[AfarsControlStem<'_>],
    star_idx: usize,
    psi_star: &SonaV5BasisMatrix,
    psi_star_m4: Option<&(SonaV5BasisMatrix, Vec<f64>, Vec<f64>)>,
    fwd_star_lr: (&[f64], &[f64]),
    eval_lite_cfg: &SonaV5EvalConfig,
    n_probe: usize,
    w_start: usize,
    is_stereo: bool,
    ridge_rel: f64,
    star_e_target: f64,
) -> Result<(Vec<RidgeDisplacementObs>, f64), TrainError> {
    let star = &stems[star_idx];
    let sr = eval_lite_cfg.sample_rate_hz.max(44_100.0);
    let ref_active_bands = count_active_erb_bands(&star.dry_l[w_start..n_probe], sr);
    let min_sweep_erb_bands = (ref_active_bands / 2).max(6).min(ref_active_bands);
    let mut obs = Vec::new();
    let mut max_r2 = 0.0_f64;

    for (idx, s) in stems.iter().enumerate() {
        if idx == star_idx || !s.enabled || s.stem_weight <= 0.0 {
            continue;
        }
        if s.is_sweep {
            let n_full = s.aligned_len();
            let mut ranked_wins: Vec<(f64, usize, usize)> = Vec::new();
            for win in s.sweep_windows {
                let st = win.start_frame.min(n_full);
                let en = win.end_frame.min(n_full);
                if en.saturating_sub(st) < SWEEP_OUTER_WIN_MIN_FRAMES {
                    continue;
                }
                let max_du = (0..16)
                    .map(|c| f64::from((win.u_norm[c] - star.u_norm[c]).abs()))
                    .fold(0.0_f64, f64::max);
                let sw_diff = win.switch_opts != star.switch_opts;
                if max_du >= SWEEP_OUTER_WIN_MIN_CTRL_DIST || sw_diff {
                    let seg_st = st.max(en.saturating_sub(SVD_PROBE_MAX_FRAMES));
                    let seg_len = en.saturating_sub(seg_st);
                    let w_seg = ((seg_len * 35) / 100).min(seg_len.saturating_sub(128));
                    let bw_slice = if en.saturating_sub(seg_st + w_seg) >= BROADBAND_FFT_LEN {
                        &s.dry_l[seg_st + w_seg..en]
                    } else {
                        &s.dry_l[seg_st..en]
                    };
                    if ref_active_bands > 0
                        && count_active_erb_bands(bw_slice, sr) < min_sweep_erb_bands
                    {
                        continue;
                    }
                    let score = max_du + if sw_diff { 1.0 } else { 0.0 };
                    ranked_wins.push((score, st, en));
                }
            }
            ranked_wins.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, st, en) in ranked_wins.iter().take(SWEEP_MAX_OUTER_WINDOWS_PER_STEM) {
                let seg_st = st.max(en.saturating_sub(SVD_PROBE_MAX_FRAMES));
                let seg_len = en.saturating_sub(seg_st);
                if seg_len < SWEEP_OUTER_WIN_MIN_FRAMES {
                    continue;
                }
                let w_seg = ((seg_len * 35) / 100).min(seg_len.saturating_sub(128));
                let same_dry_slice = en <= n_probe
                    && s.dry_l[seg_st..en] == star.dry_l[seg_st..en]
                    && (!is_stereo || s.dry_r[seg_st..en] == star.dry_r[seg_st..en]);
                let (psi_seg, m4_seg, bl_seg, br_seg) = if same_dry_slice {
                    let ps = slice_strip0_basis(psi_star, seg_st, en);
                    let m4 = psi_star_m4.map(|(pm4, bl, br)| {
                        (
                            slice_strip0_basis(pm4, seg_st, en),
                            bl[seg_st..en].to_vec(),
                            br[seg_st..en].to_vec(),
                        )
                    });
                    (
                        ps,
                        m4,
                        fwd_star_lr.0[seg_st..en].to_vec(),
                        fwd_star_lr.1[seg_st..en].to_vec(),
                    )
                } else {
                    let phi_w = extract_v5_basis_matrix_1x(
                        model,
                        &s.dry_l[seg_st..en],
                        &s.dry_r[seg_st..en],
                        eval_lite_cfg,
                    )?;
                    let psi_w = filter_basis_by_t_reflections(&phi_w, model, eval_lite_cfg);
                    let fwd_w = eval_v5_model_forward(
                        model,
                        &s.dry_l[seg_st..en],
                        &s.dry_r[seg_st..en],
                        eval_lite_cfg,
                    )?;
                    let m4 = if can_stack_master4x_svd(model, eval_lite_cfg, seg_len, w_seg) {
                        extract_v5_basis_matrix_master4x(
                            model,
                            &s.dry_l[seg_st..en],
                            &s.dry_r[seg_st..en],
                            eval_lite_cfg,
                        )
                        .ok()
                        .map(|pm4| {
                            let ps = filter_basis_by_t_reflections(&pm4, model, eval_lite_cfg);
                            let (bl, br) = contract_m4_base(&ps, model);
                            (ps, bl, br)
                        })
                    } else {
                        None
                    };
                    (psi_w, m4, fwd_w.out_l, fwd_w.out_r)
                };
                let win_star_e = star_e_target * ((seg_len - w_seg) as f64)
                    / (n_probe.saturating_sub(w_start).max(1) as f64);
                let (res_opt, r2) = solve_segment_ridge_displacement(
                    &s.dry_l[seg_st..en],
                    &s.dry_r[seg_st..en],
                    &s.target_l[seg_st..en],
                    &s.target_r[seg_st..en],
                    &bl_seg,
                    &br_seg,
                    &psi_seg,
                    m4_seg
                        .as_ref()
                        .map(|(p, l, r)| (p, l.as_slice(), r.as_slice())),
                    w_seg,
                    sr,
                    is_stereo,
                    ridge_rel,
                    win_star_e,
                    s.stem_weight,
                );
                max_r2 = max_r2.max(r2);
                if let Some(o) = res_opt {
                    obs.push(o);
                }
            }
            continue;
        }

        let ns = s.aligned_len().min(n_probe);
        if ns <= w_start + 64 {
            continue;
        }
        let same_dry =
            ns == n_probe && s.dry_l[..ns] == star.dry_l[..ns] && s.dry_r[..ns] == star.dry_r[..ns];
        let (own_psi, own_m4, own_fwd);
        let (psi_ref, m4_ref, base_l, base_r) = if same_dry {
            (
                psi_star,
                psi_star_m4.map(|(p, l, r)| (p, l.as_slice(), r.as_slice())),
                &fwd_star_lr.0[..ns],
                &fwd_star_lr.1[..ns],
            )
        } else {
            let phi_s =
                extract_v5_basis_matrix_1x(model, &s.dry_l[..ns], &s.dry_r[..ns], eval_lite_cfg)?;
            own_psi = filter_basis_by_t_reflections(&phi_s, model, eval_lite_cfg);
            own_fwd = eval_v5_model_forward(model, &s.dry_l[..ns], &s.dry_r[..ns], eval_lite_cfg)?;
            own_m4 = if can_stack_master4x_svd(model, eval_lite_cfg, ns, w_start) {
                extract_v5_basis_matrix_master4x(
                    model,
                    &s.dry_l[..ns],
                    &s.dry_r[..ns],
                    eval_lite_cfg,
                )
                .ok()
                .map(|pm4| {
                    let ps = filter_basis_by_t_reflections(&pm4, model, eval_lite_cfg);
                    let (bl, br) = contract_m4_base(&ps, model);
                    (ps, bl, br)
                })
            } else {
                None
            };
            (
                &own_psi,
                own_m4
                    .as_ref()
                    .map(|(p, l, r)| (p, l.as_slice(), r.as_slice())),
                &own_fwd.out_l[..ns],
                &own_fwd.out_r[..ns],
            )
        };
        let (res_opt, r2) = solve_segment_ridge_displacement(
            &s.dry_l[..ns],
            &s.dry_r[..ns],
            &s.target_l[..ns],
            &s.target_r[..ns],
            base_l,
            base_r,
            psi_ref,
            m4_ref,
            w_start,
            sr,
            is_stereo,
            ridge_rel,
            star_e_target,
            s.stem_weight,
        );
        max_r2 = max_r2.max(r2);
        if let Some(o) = res_opt {
            obs.push(o);
        }
    }

    Ok((obs, max_r2))
}
