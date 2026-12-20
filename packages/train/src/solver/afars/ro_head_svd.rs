//! `< 5 ms` off-center `28`-feature ridge `\Delta W_ro^{(s)}` `R_s^2`-weighted SVD seeding and
//! tap-mode-orthogonal `SO(8)` basis completion for `W_ro_head[0..8]` (`ADR-0030`, `REQ-1.6`,
//! `REQ-1.9`, `ref[train.pipeline.backbone-trajectory-opt]`,
//! `ref[train.pipeline.control-projection-fit]`).

use dnam_kernels::SONA_V5_FEATURES_PER_STRIP;
use dnam_vm::bin::AFARS_Z_HEAD_DIM;

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_forward};
use crate::solver::model::{SonaV5ModelF64, SonaV5StripF64};
use crate::solver::varpro::{
    SonaV5BasisMatrix, extract_v5_basis_matrix_1x, filter_basis_by_t_reflections,
};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::stem::AfarsControlStem;

const SVD_PROBE_MAX_FRAMES: usize = 8_192;
/// Minimum explained residual variance `R_s^2` required for an off-center stem's ridge direction
/// to enter empirical `W_ro_head` SVD seeding (`R_s^2 <= 0.15` skips purely nonlinear/delayed stems).
pub const SVD_MIN_EXPLAINED_R2: f64 = 0.15;
const SVD_MAX_EMPIRICAL_HEADS: usize = 4;
const SVD_MIN_REL_SINGULAR_POWER: f64 = 1.0e-3;
const SVD_RIDGE_REL_FLOOR: f64 = 1.0e-3;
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
        (1.5 * max_base_ro).clamp(5.0e-2, 0.25)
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

fn build_strip0_gram_28(
    cols: &[f64],
    num_frames: usize,
    w_start: usize,
    n_end: usize,
    ridge_rel: f64,
) -> Vec<f64> {
    let mut gram = vec![0.0_f64; uplo_u_packed_len(SONA_V5_FEATURES_PER_STRIP)];
    let mut max_diag = 0.0_f64;
    for c in 0..SONA_V5_FEATURES_PER_STRIP {
        let col_c = &cols[c * num_frames + w_start..c * num_frames + n_end];
        let col_off = uplo_u_index(0, c);
        for r in 0..=c {
            let col_r = &cols[r * num_frames + w_start..r * num_frames + n_end];
            let dot: f64 = col_r.iter().zip(col_c).map(|(&a, &b)| a * b).sum();
            gram[col_off + r] = dot;
            if r == c {
                max_diag = max_diag.max(dot);
            }
        }
    }
    let ridge = (max_diag * ridge_rel.max(SVD_RIDGE_REL_FLOOR)).max(1.0e-10);
    for c in 0..SONA_V5_FEATURES_PER_STRIP {
        gram[uplo_u_index(c, c)] += ridge;
    }
    gram
}

fn solve_channel_ridge_delta_28(
    cols: &[f64],
    gram_reg: &[f64],
    num_frames: usize,
    res: &[f64],
    w_start: usize,
    n_end: usize,
) -> Option<([f64; SONA_V5_FEATURES_PER_STRIP], f64, f64)> {
    let mut rhs = [0.0_f64; SONA_V5_FEATURES_PER_STRIP];
    for (c, slot) in rhs.iter_mut().enumerate() {
        let col_c = &cols[c * num_frames + w_start..c * num_frames + n_end];
        *slot = col_c.iter().zip(res).map(|(&p, &r)| p * r).sum();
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
        let col_f = &cols[f * num_frames + w_start..f * num_frames + n_end];
        for (p, &phi) in pred.iter_mut().zip(col_f) {
            *p += w * phi;
        }
    }
    let e_res: f64 = res.iter().map(|&r| r * r).sum();
    let e_after: f64 = res
        .iter()
        .zip(&pred)
        .map(|(&r, &p)| (r - p) * (r - p))
        .sum();
    Some((dw, e_res, e_after))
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
    let gram_star_l = build_strip0_gram_28(&psi_star.cols_l, n_probe, w_start, n_probe, ridge_rel);
    let gram_star_r = if is_stereo && !psi_star.mono_4lane {
        build_strip0_gram_28(&psi_star.cols_r, n_probe, w_start, n_probe, ridge_rel)
    } else {
        Vec::new()
    };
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

    for (idx, s) in stems.iter().enumerate() {
        if idx == star_idx || s.is_sweep || !s.enabled || s.stem_weight <= 0.0 {
            continue;
        }
        let ns = s.aligned_len().min(n_probe);
        if ns <= w_start + 64 {
            continue;
        }
        let same_dry =
            ns == n_probe && s.dry_l[..ns] == star.dry_l[..ns] && s.dry_r[..ns] == star.dry_r[..ns];

        let own_psi: Option<SonaV5BasisMatrix>;
        let own_fwd;
        let own_gl: Vec<f64>;
        let own_gr: Vec<f64>;
        let (psi_ref, base_l, base_r, gl_ref, gr_ref) = if same_dry {
            (
                &psi_star,
                &fwd_star.out_l[..ns],
                &fwd_star.out_r[..ns],
                gram_star_l.as_slice(),
                if is_stereo && !psi_star.mono_4lane {
                    gram_star_r.as_slice()
                } else {
                    gram_star_l.as_slice()
                },
            )
        } else {
            let phi_s =
                extract_v5_basis_matrix_1x(model, &s.dry_l[..ns], &s.dry_r[..ns], eval_lite_cfg)?;
            let psi_s = filter_basis_by_t_reflections(&phi_s, model, eval_lite_cfg);
            own_fwd = eval_v5_model_forward(model, &s.dry_l[..ns], &s.dry_r[..ns], eval_lite_cfg)?;
            own_gl = build_strip0_gram_28(&psi_s.cols_l, ns, w_start, ns, ridge_rel);
            own_gr = if is_stereo && !psi_s.mono_4lane {
                build_strip0_gram_28(&psi_s.cols_r, ns, w_start, ns, ridge_rel)
            } else {
                Vec::new()
            };
            own_psi = Some(psi_s);
            let pr = own_psi.as_ref().expect("just initialized");
            let gr_s = if is_stereo && !pr.mono_4lane {
                own_gr.as_slice()
            } else {
                own_gl.as_slice()
            };
            (
                pr,
                &own_fwd.out_l[..ns],
                &own_fwd.out_r[..ns],
                own_gl.as_slice(),
                gr_s,
            )
        };

        let res_l: Vec<f64> = s.target_l[w_start..ns]
            .iter()
            .zip(&base_l[w_start..ns])
            .map(|(&t, &y)| t - y)
            .collect();
        let Some((dw_l, el_res, el_after)) =
            solve_channel_ridge_delta_28(&psi_ref.cols_l, gl_ref, ns, &res_l, w_start, ns)
        else {
            continue;
        };
        let e_tgt_l: f64 = s.target_l[w_start..ns].iter().map(|&t| t * t).sum();
        let (dw_r, e_res_tot, e_after_tot, e_tgt_tot) = if is_stereo {
            let res_r: Vec<f64> = s.target_r[w_start..ns]
                .iter()
                .zip(&base_r[w_start..ns])
                .map(|(&t, &y)| t - y)
                .collect();
            let e_tgt_r: f64 = s.target_r[w_start..ns].iter().map(|&t| t * t).sum();
            let cols_r = if psi_ref.mono_4lane {
                &psi_ref.cols_l
            } else {
                &psi_ref.cols_r
            };
            let Some((dwr, er_res, er_after)) =
                solve_channel_ridge_delta_28(cols_r, gr_ref, ns, &res_r, w_start, ns)
            else {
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
        let audibility = (e_res_tot / (e_res_tot + 1.0e-4 * star_e_target.max(1.0e-9))).sqrt();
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
        return Ok(report);
    }

    let eig = symmetric_jacobi_eigen_sorted(&cov, svd_dim);
    let top_ev = eig.first().map_or(0.0, |p| p.0);
    if top_ev <= 1.0e-12 {
        return Ok(report);
    }

    let max_base_ro = model.strips[0]
        .w_ro_lr
        .iter()
        .flatten()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let head_seed = if max_base_ro > 1.0e-6 {
        (1.5 * max_base_ro).clamp(5.0e-2, 0.25)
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
    }
}
