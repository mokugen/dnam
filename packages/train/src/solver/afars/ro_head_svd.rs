//! `< 5 ms` off-center `28`-feature ridge `\Delta W_ro^{(s)}` `R_s^2`-weighted SVD seeding and
//! tap-mode-orthogonal `SO(8)` basis completion for `W_ro_head[0..8]` (`ADR-0030`, `REQ-1.6`,
//! `REQ-1.9`, `ref[train.pipeline.backbone-trajectory-opt]`,
//! `ref[train.pipeline.control-projection-fit]`).

use dnam_kernels::{SONA_V5_FEATURES_PER_STRIP, SONA_V5_MASTER_4X_PDC};
use dnam_vm::bin::{AFARS_Z_HEAD_DIM, DNBN_FLAG_STEREO_OUT};

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::solver::eval::{CORE_PDC_LIVE_2X, SonaV5EvalConfig, eval_v5_model_forward};
use crate::solver::model::{SonaV5ModelF64, SonaV5StripF64};
use crate::solver::pooled::is_op_t_quad_active;
use crate::solver::varpro::{
    DryGuideZoneWeights, Erb36WhiteningFilter, SonaV5BasisMatrix, apply_zone_and_erb_weighting,
    extract_v5_basis_matrix_1x, extract_v5_basis_matrix_master4x, filter_basis_by_t_reflections,
};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::assemble::origin_shift::ensure_strip_linear_mute_head_span;
use super::stem::AfarsControlStem;

const SVD_PROBE_MAX_FRAMES: usize = 8_192;
/// Minimum explained residual variance `R_s^2` required for an off-center stem's ridge direction
/// to enter empirical `W_ro_head` SVD seeding (`R_s^2 <= 0.15` skips purely nonlinear/delayed stems).
pub const SVD_MIN_EXPLAINED_R2: f64 = 0.15;
const SVD_MAX_EMPIRICAL_HEADS: usize = 4;
const SVD_MIN_REL_SINGULAR_POWER: f64 = 1.0e-3;
const SVD_RIDGE_REL_FLOOR: f64 = 1.0e-6;
const HEAD_VEC_LEN: usize = 2 * SONA_V5_FEATURES_PER_STRIP;

const _: () = assert!(SVD_PROBE_MAX_FRAMES >= 1_024 && SVD_PROBE_MAX_FRAMES <= 16_384);
const _: () = assert!(SVD_MIN_EXPLAINED_R2 > 0.05 && SVD_MIN_EXPLAINED_R2 < 0.50);
const _: () = assert!(SVD_MAX_EMPIRICAL_HEADS <= AFARS_Z_HEAD_DIM / 2);

/// Diagnostic summary returned by [`seed_strip0_w_ro_head_from_off_center_svd`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RoHeadSvdSeedReport {
    /// Number of off-center stationary stems clearing `R_s^2 > 0.15`.
    pub accepted_stems: usize,
    /// Number of empirical SVD singular directions placed into `w_ro_head[0..empirical_heads]`.
    pub empirical_heads: usize,
    /// Peak `R_s^2` observed across off-center stationary stems.
    pub max_r2: f64,
}

/// Canonical `8`-mode tap-mode-orthogonal pattern over `28` strip readout features:
/// `L_2.{LP, BP}`, `L_4.{LP, BP}`, `L_5.{LP, LP_tilt, BP, HP}` (`rank == 8`).
#[must_use]
pub fn canonical_tap_mode_head_pattern_28(head_idx: usize) -> [f64; SONA_V5_FEATURES_PER_STRIP] {
    let mut pat = [0.0_f64; SONA_V5_FEATURES_PER_STRIP];
    match head_idx % AFARS_Z_HEAD_DIM {
        0 => pat[0..4].fill(1.0),
        1 => pat[4..8].fill(1.0),
        2 => pat[8..12].fill(1.0),
        3 => pat[12..16].fill(1.0),
        4 => pat[16..20].fill(1.0),
        5 => {
            pat[16] = -1.0;
            pat[17] = -1.0 / 3.0;
            pat[18] = 1.0 / 3.0;
            pat[19] = 1.0;
        }
        6 => pat[20..24].fill(1.0),
        _ => pat[24..28].fill(1.0),
    }
    pat
}

/// Seeds `strip.w_ro_head[0..8]` with deterministic orthonormal tap-mode-orthogonal patterns scaled
/// to `head_scale` (`rank == 8`, zero collinearity).
pub fn seed_strip_w_ro_head_orthogonal_fallback(strip: &mut SonaV5StripF64) {
    let max_base_ro = strip
        .w_ro_lr
        .iter()
        .flatten()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let head_seed = if max_base_ro > 1.0e-6 {
        (1.5 * max_base_ro).clamp(0.15, 0.40)
    } else {
        0.25
    };
    let target_norm_56 = (8.0_f64).sqrt() * head_seed;
    let inv_s2 = core::f64::consts::FRAC_1_SQRT_2;

    let mut ortho_unit = [[0.0_f64; HEAD_VEC_LEN]; AFARS_Z_HEAD_DIM];
    for k in 0..AFARS_Z_HEAD_DIM {
        let p28 = canonical_tap_mode_head_pattern_28(k);
        let mut cand = [0.0_f64; HEAD_VEC_LEN];
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            cand[f] = p28[f] * inv_s2;
            cand[SONA_V5_FEATURES_PER_STRIP + f] = p28[f] * inv_s2;
        }
        for prev in ortho_unit.iter().take(k) {
            let dot: f64 = cand.iter().zip(prev.iter()).map(|(&a, &b)| a * b).sum();
            for (cv, &pv) in cand.iter_mut().zip(prev.iter()) {
                *cv -= dot * pv;
            }
        }
        let nrm = cand.iter().map(|&x| x * x).sum::<f64>().sqrt().max(1.0e-12);
        for v in &mut cand {
            *v /= nrm;
        }
        ortho_unit[k] = cand;
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            strip.w_ro_head[k][0][f] = cand[f] * target_norm_56;
            strip.w_ro_head[k][1][f] = cand[SONA_V5_FEATURES_PER_STRIP + f] * target_norm_56;
        }
    }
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

#[inline]
fn can_stack_master4x_svd(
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

fn contract_m4_base(psi_m4: &SonaV5BasisMatrix, model: &SonaV5ModelF64) -> (Vec<f64>, Vec<f64>) {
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

fn symmetric_jacobi_eigen_sorted(mat_in: &[f64], dim: usize) -> Vec<(f64, Vec<f64>)> {
    let mut a = mat_in.to_vec();
    let mut v = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        v[i * dim + i] = 1.0;
    }
    for _sweep in 0..14 {
        let mut max_off = 0.0_f64;
        for p in 0..dim {
            for q in (p + 1)..dim {
                max_off = max_off.max(a[p * dim + q].abs());
            }
        }
        if max_off < 1.0e-14 {
            break;
        }
        for p in 0..dim {
            for q in (p + 1)..dim {
                let apq = a[p * dim + q];
                if apq.abs() < 1.0e-15 {
                    continue;
                }
                let app = a[p * dim + p];
                let aqq = a[q * dim + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * dim + p] = app - t * apq;
                a[q * dim + q] = aqq + t * apq;
                a[p * dim + q] = 0.0;
                a[q * dim + p] = 0.0;
                for r in 0..dim {
                    if r != p && r != q {
                        let arp = a[r * dim + p];
                        let arq = a[r * dim + q];
                        a[r * dim + p] = c * arp - s * arq;
                        a[p * dim + r] = a[r * dim + p];
                        a[r * dim + q] = s * arp + c * arq;
                        a[q * dim + r] = a[r * dim + q];
                    }
                    let vrp = v[r * dim + p];
                    let vrq = v[r * dim + q];
                    v[r * dim + p] = c * vrp - s * vrq;
                    v[r * dim + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let mut pairs: Vec<(f64, Vec<f64>)> = (0..dim)
        .map(|col| {
            let ev = a[col * dim + col].max(0.0);
            let mut vec_c: Vec<f64> = (0..dim).map(|r| v[r * dim + col]).collect();
            let norm = vec_c.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if norm > 1.0e-15 {
                let mut best_i = 0_usize;
                let mut best_abs = -1.0_f64;
                for (i, &x) in vec_c.iter().enumerate() {
                    if x.abs() > best_abs + 1.0e-14 {
                        best_abs = x.abs();
                        best_i = i;
                    }
                }
                let sign = if vec_c[best_i] < 0.0 { -1.0 } else { 1.0 };
                let scale = sign / norm;
                for x in &mut vec_c {
                    *x *= scale;
                }
            }
            (ev, vec_c)
        })
        .collect();
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    pairs
}

/// Seeds `model.strips[0].w_ro_head[0..8]` from `< 5 ms` `R_s^2`-weighted off-center `28`-feature
/// ridge `\Delta W_ro^{(s)}` right singular vectors (`<= 4`, skipping `R_s^2 <= 0.15`) padded to
/// full rank `8` via greedy tap-mode-orthogonal complement selection.
pub fn seed_strip0_w_ro_head_from_off_center_svd(
    model: &mut SonaV5ModelF64,
    stems: &[AfarsControlStem<'_>],
    star_idx: usize,
    eval_lite_cfg: &SonaV5EvalConfig,
    warmup: usize,
    is_stereo: bool,
    ridge_rel: f64,
) -> Result<RoHeadSvdSeedReport, TrainError> {
    seed_strip_w_ro_head_orthogonal_fallback(&mut model.strips[0]);
    let mut report = RoHeadSvdSeedReport::default();
    if stems.len() <= 1 || star_idx >= stems.len() {
        return Ok(report);
    }

    let star = &stems[star_idx];
    let n_probe = star.aligned_len().min(SVD_PROBE_MAX_FRAMES);
    let w_start = warmup.min(n_probe / 4);
    if n_probe <= w_start + 64 {
        return Ok(report);
    }

    let phi_star = extract_v5_basis_matrix_1x(
        model,
        &star.dry_l[..n_probe],
        &star.dry_r[..n_probe],
        eval_lite_cfg,
    )?;
    let psi_star = filter_basis_by_t_reflections(&phi_star, model, eval_lite_cfg);
    let fwd_star = eval_v5_model_forward(
        model,
        &star.dry_l[..n_probe],
        &star.dry_r[..n_probe],
        eval_lite_cfg,
    )?;
    let delta_pdc = SONA_V5_MASTER_4X_PDC.saturating_sub(CORE_PDC_LIVE_2X);
    let w_m4 = w_start + delta_pdc;
    let psi_star_m4: Option<(SonaV5BasisMatrix, Vec<f64>, Vec<f64>)> =
        if can_stack_master4x_svd(model, eval_lite_cfg, n_probe, w_start) {
            extract_v5_basis_matrix_master4x(
                model,
                &star.dry_l[..n_probe],
                &star.dry_r[..n_probe],
                eval_lite_cfg,
            )
            .ok()
            .map(|phi_m4| {
                let psi_m4 = filter_basis_by_t_reflections(&phi_m4, model, eval_lite_cfg);
                let (bl, br) = contract_m4_base(&psi_m4, model);
                (psi_m4, bl, br)
            })
        } else {
            None
        };
    let sr = eval_lite_cfg.sample_rate_hz.max(44_100.0);
    let star_e_target: f64 = star.target_l[w_start..n_probe]
        .iter()
        .map(|&y| y * y)
        .sum::<f64>()
        + if is_stereo {
            star.target_r[w_start..n_probe]
                .iter()
                .map(|&y| y * y)
                .sum::<f64>()
        } else {
            0.0
        };

    let svd_dim = if is_stereo {
        HEAD_VEC_LEN
    } else {
        SONA_V5_FEATURES_PER_STRIP
    };
    let mut cov = vec![0.0_f64; svd_dim * svd_dim];

    let mut has_deeply_attenuated = false;
    let star_mean_e = star_e_target / (n_probe.saturating_sub(w_start).max(1) as f64);
    for (idx, s) in stems.iter().enumerate() {
        if idx == star_idx || !s.enabled || s.stem_weight <= 0.0 {
            continue;
        }
        let ns = s.aligned_len().min(n_probe);
        if s.is_sweep {
            for win in s.sweep_windows {
                let st = win.start_frame.min(ns);
                let en = win.end_frame.min(ns);
                if en > st + 256 {
                    let e_w: f64 =
                        s.target_l[st..en].iter().map(|&v| v * v).sum::<f64>() / ((en - st) as f64);
                    if e_w < 0.015625 * star_mean_e {
                        has_deeply_attenuated = true;
                        break;
                    }
                }
            }
            continue;
        }
        if ns <= w_start + 64 {
            continue;
        }
        let e_s: f64 =
            s.target_l[w_start..ns].iter().map(|&v| v * v).sum::<f64>() / ((ns - w_start) as f64);
        if e_s < 0.015625 * star_mean_e {
            has_deeply_attenuated = true;
        }
        let same_dry =
            ns == n_probe && s.dry_l[..ns] == star.dry_l[..ns] && s.dry_r[..ns] == star.dry_r[..ns];

        let own_psi: Option<SonaV5BasisMatrix>;
        let own_psi_m4: Option<(SonaV5BasisMatrix, Vec<f64>, Vec<f64>)>;
        let own_fwd;
        let (psi_ref, m4_ref, base_l, base_r) = if same_dry {
            (
                &psi_star,
                psi_star_m4.as_ref(),
                &fwd_star.out_l[..ns],
                &fwd_star.out_r[..ns],
            )
        } else {
            let phi_s =
                extract_v5_basis_matrix_1x(model, &s.dry_l[..ns], &s.dry_r[..ns], eval_lite_cfg)?;
            let psi_s = filter_basis_by_t_reflections(&phi_s, model, eval_lite_cfg);
            own_fwd = eval_v5_model_forward(model, &s.dry_l[..ns], &s.dry_r[..ns], eval_lite_cfg)?;
            own_psi_m4 = if can_stack_master4x_svd(model, eval_lite_cfg, ns, w_start) {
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
            own_psi = Some(psi_s);
            let pr = own_psi.as_ref().expect("just initialized");
            (
                pr,
                own_psi_m4.as_ref(),
                &own_fwd.out_l[..ns],
                &own_fwd.out_r[..ns],
            )
        };

        let mut res_full_l = vec![0.0_f64; ns];
        let mut res_full_r = vec![0.0_f64; ns];
        let mut e_res_raw = 0.0_f64;
        for i in 0..ns {
            res_full_l[i] = s.target_l[i] - base_l[i];
            res_full_r[i] = if is_stereo {
                s.target_r[i] - base_r[i]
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
            &s.target_r[..ns]
        } else {
            &s.target_l[..ns]
        };
        let zone_live = DryGuideZoneWeights::build(
            &s.dry_l[..ns],
            &s.dry_r[..ns],
            &s.target_l[..ns],
            tgt_r_slice,
            w_start,
            sr,
        );
        let Ok(erb_live) =
            Erb36WhiteningFilter::build(&s.target_l[..ns], tgt_r_slice, None, 0.95, sr)
        else {
            continue;
        };
        let (pw_live, rwl_live, rwr_live) = apply_zone_and_erb_weighting(
            psi_ref,
            &res_full_l,
            &res_full_r,
            &zone_live,
            &erb_live,
            w_start,
        );
        let mut tw_l = vec![0.0_f64; ns];
        let mut tw_r = vec![0.0_f64; ns];
        erb_live.apply_pair(&s.target_l[..ns], tgt_r_slice, &mut tw_l, &mut tw_r);
        let mut e_tgt_l = 0.0_f64;
        let mut e_tgt_r = 0.0_f64;
        for i in w_start..ns {
            let w_z = zone_live.frame_weights[i].max(0.0);
            e_tgt_l += w_z * tw_l[i] * tw_l[i];
            if is_stereo {
                e_tgt_r += w_z * tw_r[i] * tw_r[i];
            }
        }

        let pw_m4_bundle: Option<(SonaV5BasisMatrix, Vec<f64>, Vec<f64>)> =
            m4_ref.and_then(|(psi_m4, bl_m4, br_m4)| {
                let mut tl_sh = vec![0.0_f64; ns];
                let mut tr_sh = vec![0.0_f64; ns];
                tl_sh[delta_pdc..ns].copy_from_slice(&s.target_l[..ns - delta_pdc]);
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
                dl_sh[delta_pdc..ns].copy_from_slice(&s.dry_l[..ns - delta_pdc]);
                dr_sh[delta_pdc..ns].copy_from_slice(&s.dry_r[..ns - delta_pdc]);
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
            continue;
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
                continue;
            };
            (dwr, el_res + er_res, el_after + er_after, e_tgt_l + e_tgt_r)
        } else {
            (dw_l, el_res, el_after, e_tgt_l)
        };

        if e_res_tot <= 1.0e-12 || e_tgt_tot <= 1.0e-12 {
            continue;
        }
        let r2_res = (1.0 - e_after_tot / e_res_tot).clamp(0.0, 1.0);
        let r2_tgt = (1.0 - e_after_tot / e_tgt_tot).clamp(0.0, 1.0);
        let r2 = r2_res.min(r2_tgt);
        report.max_r2 = report.max_r2.max(r2);
        if r2 <= SVD_MIN_EXPLAINED_R2 {
            continue;
        }

        let mut dir = vec![0.0_f64; svd_dim];
        dir[..SONA_V5_FEATURES_PER_STRIP].copy_from_slice(&dw_l);
        if is_stereo {
            dir[SONA_V5_FEATURES_PER_STRIP..].copy_from_slice(&dw_r);
        }
        let dir_norm = dir.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if dir_norm <= 1.0e-9 {
            continue;
        }
        let audibility = (e_res_raw / (e_res_raw + 1.0e-4 * star_e_target.max(1.0e-9))).sqrt();
        let row_weight = r2 * audibility * s.stem_weight.sqrt().clamp(0.25, 4.0);
        let scale = row_weight / dir_norm;
        for v in &mut dir {
            *v *= scale;
        }
        for r in 0..svd_dim {
            let dr = dir[r];
            for c in 0..svd_dim {
                cov[r * svd_dim + c] += dr * dir[c];
            }
        }
        report.accepted_stems += 1;
    }

    if report.accepted_stems == 0 {
        if has_deeply_attenuated {
            ensure_strip_linear_mute_head_span(&mut model.strips[0]);
        }
        return Ok(report);
    }

    let eig = symmetric_jacobi_eigen_sorted(&cov, svd_dim);
    let top_ev = eig.first().map_or(0.0, |p| p.0);
    if top_ev <= 1.0e-12 {
        if has_deeply_attenuated {
            ensure_strip_linear_mute_head_span(&mut model.strips[0]);
        }
        return Ok(report);
    }

    let max_base_ro = model.strips[0]
        .w_ro_lr
        .iter()
        .flatten()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let head_seed = if max_base_ro > 1.0e-6 {
        (1.5 * max_base_ro).clamp(0.15, 0.40)
    } else {
        0.25
    };
    let target_norm_56 = (8.0_f64).sqrt() * head_seed;
    let inv_s2 = core::f64::consts::FRAC_1_SQRT_2;

    let mut ortho_unit = [[0.0_f64; HEAD_VEC_LEN]; AFARS_Z_HEAD_DIM];
    let mut filled = 0_usize;
    for &(ev, ref vec_d) in eig.iter().take(SVD_MAX_EMPIRICAL_HEADS) {
        if ev < top_ev * SVD_MIN_REL_SINGULAR_POWER || ev <= 1.0e-12 {
            break;
        }
        let mut cand = [0.0_f64; HEAD_VEC_LEN];
        if is_stereo {
            cand.copy_from_slice(&vec_d[..HEAD_VEC_LEN]);
        } else {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                cand[f] = vec_d[f] * inv_s2;
                cand[SONA_V5_FEATURES_PER_STRIP + f] = vec_d[f] * inv_s2;
            }
        }
        for prev in ortho_unit.iter().take(filled) {
            let dot: f64 = cand.iter().zip(prev.iter()).map(|(&a, &b)| a * b).sum();
            for (cv, &pv) in cand.iter_mut().zip(prev.iter()) {
                *cv -= dot * pv;
            }
        }
        let nrm = cand.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if nrm <= 1.0e-6 {
            continue;
        }
        for v in &mut cand {
            *v /= nrm;
        }
        ortho_unit[filled] = cand;
        filled += 1;
    }
    report.empirical_heads = filled;

    // Pad remaining slots up to full rank 8 via greedy tap-mode-orthogonal complement.
    let mut used_pat = [false; AFARS_Z_HEAD_DIM];
    while filled < AFARS_Z_HEAD_DIM {
        let mut best_idx = None;
        let mut best_norm = -1.0_f64;
        let mut best_vec = [0.0_f64; HEAD_VEC_LEN];
        for (p_idx, used) in used_pat.iter().enumerate() {
            if *used {
                continue;
            }
            let p28 = canonical_tap_mode_head_pattern_28(p_idx);
            let mut cand = [0.0_f64; HEAD_VEC_LEN];
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                cand[f] = p28[f] * inv_s2;
                cand[SONA_V5_FEATURES_PER_STRIP + f] = p28[f] * inv_s2;
            }
            for prev in ortho_unit.iter().take(filled) {
                let dot: f64 = cand.iter().zip(prev.iter()).map(|(&a, &b)| a * b).sum();
                for (cv, &pv) in cand.iter_mut().zip(prev.iter()) {
                    *cv -= dot * pv;
                }
            }
            let nrm = cand.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if nrm > best_norm {
                best_norm = nrm;
                best_idx = Some(p_idx);
                best_vec = cand;
            }
        }
        if let Some(p_idx) = best_idx
            && best_norm > 1.0e-6
        {
            used_pat[p_idx] = true;
            for v in &mut best_vec {
                *v /= best_norm;
            }
            ortho_unit[filled] = best_vec;
            filled += 1;
        } else {
            break;
        }
    }

    for (k, unit) in ortho_unit.iter().enumerate().take(filled) {
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            model.strips[0].w_ro_head[k][0][f] = unit[f] * target_norm_56;
            model.strips[0].w_ro_head[k][1][f] =
                unit[SONA_V5_FEATURES_PER_STRIP + f] * target_norm_56;
        }
    }
    if has_deeply_attenuated {
        ensure_strip_linear_mute_head_span(&mut model.strips[0]);
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tap_mode_head_fallback_is_full_rank_orthonormal() {
        let mut strip = SonaV5StripF64::identity();
        strip.w_ro_lr[0][16] = 0.2;
        seed_strip_w_ro_head_orthogonal_fallback(&mut strip);

        for i in 0..AFARS_Z_HEAD_DIM {
            let mut ni = 0.0;
            for ch in 0..2 {
                for f in 0..SONA_V5_FEATURES_PER_STRIP {
                    ni += strip.w_ro_head[i][ch][f] * strip.w_ro_head[i][ch][f];
                }
            }
            assert!(ni > 1.0e-3, "head {i} must be non-degenerate");
            for j in (i + 1)..AFARS_Z_HEAD_DIM {
                let mut dot = 0.0;
                for ch in 0..2 {
                    for f in 0..SONA_V5_FEATURES_PER_STRIP {
                        dot += strip.w_ro_head[i][ch][f] * strip.w_ro_head[j][ch][f];
                    }
                }
                assert!(
                    dot.abs() < 1.0e-12,
                    "heads {i},{j} must be orthogonal: {dot}"
                );
            }
        }

        // Exercise empirical R^2-weighted SVD seeding across stereo dual-mode off-center stems.
        let sr = 48_000.0;
        let n = 1_536;
        let dry_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.35 * (core::f64::consts::TAU * 220.0 * t).sin()
                    + 0.25 * (core::f64::consts::TAU * 1_100.0 * t).cos()
            })
            .collect();
        let dry_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.35 * (core::f64::consts::TAU * 310.0 * t).cos()
                    + 0.25 * (core::f64::consts::TAU * 1_650.0 * t).sin()
            })
            .collect();
        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 2;
        model.header_flags = DNBN_FLAG_STEREO_OUT;
        crate::solver::booster::set_strip_unity_passthrough(&mut model.strips[0]);
        model.strips[0].w_ro_lr[0][16] = 0.5;
        model.strips[0].w_ro_lr[1][16] = 0.5;
        let mut off_m = model.clone();
        off_m.strips[0].w_ro_lr[0][16] = 0.9;
        off_m.strips[0].w_ro_lr[1][16] = 0.2;
        let cfg = SonaV5EvalConfig {
            tier: dnam_vm::Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 2,
            ..SonaV5EvalConfig::default()
        };
        let y_star = eval_v5_model_forward(&model, &dry_l, &dry_r, &cfg).unwrap();
        let y_off = eval_v5_model_forward(&off_m, &dry_l, &dry_r, &cfg).unwrap();
        let stems = [
            AfarsControlStem {
                stem_index: 0,
                is_reference_pivot: true,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry_l,
                dry_r: &dry_r,
                target_l: &y_star.out_l,
                target_r: &y_star.out_r,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 1,
                is_reference_pivot: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [
                    1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
                dry_l: &dry_l,
                dry_r: &dry_r,
                target_l: &y_off.out_l,
                target_r: &y_off.out_r,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
        ];
        let rep = seed_strip0_w_ro_head_from_off_center_svd(
            &mut model, &stems, 0, &cfg, 64, true, 1.0e-6,
        )
        .unwrap();
        assert_eq!(rep.accepted_stems, 1);
        assert!(rep.empirical_heads >= 1 && rep.max_r2 > 0.5);
    }
}
