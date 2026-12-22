//! Dual-mode (`Live 2x` + `Master 4x`) upper-strip Gram/RHS accumulation and Cholesky readout
//! solver for [`super`] (`ADR-0030`, `REQ-5.3`, `REQ-5.5`, `REQ-5.6`).

use dnam_vm::Tier;

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::solver::varpro::SonaV5BasisMatrix;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

/// Dual-mode normal-equation weights `(w_live, w_master)` for `Full` (`0.50 / 0.50`) and
/// `Pro` / `Ultra` (`0.15 / 0.85`, matching `Kronecker` dual-mode stacking) so upper-strip
/// readouts improve both `Live 2x` and `Master 4x` jointly while preserving strict `Pro@Master4x`
/// LTAS dominance (`REQ-5.5`).
#[inline]
pub(super) const fn upper_tier_dual_mode_weights(tier: Tier) -> (f64, f64) {
    match tier {
        Tier::Pro | Tier::Ultra => (0.15, 0.85),
        Tier::Lite | Tier::Full => (0.50, 0.50),
    }
}

const _: () = assert!(
    upper_tier_dual_mode_weights(Tier::Full).0 + upper_tier_dual_mode_weights(Tier::Full).1 == 1.0
);
const _: () = assert!(
    upper_tier_dual_mode_weights(Tier::Pro).0 + upper_tier_dual_mode_weights(Tier::Pro).1 == 1.0
);

/// Optional `Master 4x` companion basis paired with `Live 2x` for joint dual-mode readout stacking.
pub(super) struct Master4xCompanion<'a> {
    pub(super) phi_m4: &'a SonaV5BasisMatrix,
    pub(super) delta_pdc: usize,
    pub(super) w_live: f64,
    pub(super) w_m4: f64,
}

/// Precomputed full-span dual-mode (or `1x`-only) upper-strip readout basis and regularized Grams.
pub(super) struct UpperStripDualBasis<'a> {
    pub(super) phi_live: &'a SonaV5BasisMatrix,
    pub(super) m4: Option<Master4xCompanion<'a>>,
    pub(super) col_indices: &'a [usize],
    pub(super) t_start: usize,
    pub(super) t_end: usize,
    pub(super) ridge_rel: f64,
    pub(super) gram_l: Vec<f64>,
    pub(super) gram_r: Option<Vec<f64>>,
}

impl<'a> UpperStripDualBasis<'a> {
    /// Builds the regularized full-span Gram matrix (stacking `w_live * G_live + w_m4 * G_m4`
    /// when `m4` is active) over `[t_start..t_end)`.
    pub(super) fn build(
        phi_live: &'a SonaV5BasisMatrix,
        m4: Option<Master4xCompanion<'a>>,
        col_indices: &'a [usize],
        t_start: usize,
        t_end: usize,
        ridge_rel: f64,
        is_stereo: bool,
    ) -> Option<Self> {
        let gram_l = build_blended_regularized_gram(
            phi_live,
            m4.as_ref(),
            col_indices,
            t_start,
            t_end,
            ridge_rel,
            false,
        )?;
        let need_r = is_stereo
            && (!phi_live.mono_4lane || m4.as_ref().is_some_and(|c| !c.phi_m4.mono_4lane));
        let gram_r = if need_r {
            build_blended_regularized_gram(
                phi_live,
                m4.as_ref(),
                col_indices,
                t_start,
                t_end,
                ridge_rel,
                true,
            )
        } else {
            None
        };
        Some(Self {
            phi_live,
            m4,
            col_indices,
            t_start,
            t_end,
            ridge_rel,
            gram_l,
            gram_r,
        })
    }

    #[inline]
    pub(super) fn delta_pdc(&self) -> usize {
        self.m4.as_ref().map_or(0, |c| c.delta_pdc)
    }

    #[inline]
    pub(super) fn num_frames(&self) -> usize {
        match &self.m4 {
            Some(c) => self.phi_live.num_frames.min(c.phi_m4.num_frames),
            None => self.phi_live.num_frames,
        }
    }
}

fn build_raw_slice_gram(
    phi: &SonaV5BasisMatrix,
    col_indices: &[usize],
    seg_st: usize,
    seg_end: usize,
    use_r: bool,
) -> Option<Vec<f64>> {
    let d_new = col_indices.len();
    if d_new == 0 || seg_end <= seg_st + 64 || seg_end > phi.num_frames {
        return None;
    }
    let mut g = vec![0.0_f64; uplo_u_packed_len(d_new)];
    for c in 0..d_new {
        let col_c = if use_r {
            &phi.col_r(col_indices[c])[seg_st..seg_end]
        } else {
            &phi.col_l(col_indices[c])[seg_st..seg_end]
        };
        for r in 0..=c {
            let col_r = if use_r {
                &phi.col_r(col_indices[r])[seg_st..seg_end]
            } else {
                &phi.col_l(col_indices[r])[seg_st..seg_end]
            };
            let dot: f64 = col_r.iter().zip(col_c).map(|(&a, &b)| a * b).sum();
            g[uplo_u_index(r, c)] = dot;
        }
    }
    Some(g)
}

fn build_blended_regularized_gram(
    phi_live: &SonaV5BasisMatrix,
    m4: Option<&Master4xCompanion<'_>>,
    col_indices: &[usize],
    seg_st: usize,
    seg_end: usize,
    ridge_rel: f64,
    use_r: bool,
) -> Option<Vec<f64>> {
    let mut g = build_raw_slice_gram(phi_live, col_indices, seg_st, seg_end, use_r)?;
    if let Some(comp) = m4 {
        let m4_st = seg_st.max(comp.delta_pdc);
        if let Some(g_m4) = build_raw_slice_gram(comp.phi_m4, col_indices, m4_st, seg_end, use_r) {
            for (dst, &src) in g.iter_mut().zip(&g_m4) {
                *dst = comp.w_live * *dst + comp.w_m4 * src;
            }
        }
    }
    let d_new = col_indices.len();
    let mut max_diag = 0.0_f64;
    for j in 0..d_new {
        max_diag = max_diag.max(g[uplo_u_index(j, j)]);
    }
    if max_diag <= 1.0e-12 {
        return None;
    }
    let ridge_phi = (max_diag * ridge_rel.max(1.0e-5)).max(1.0e-8);
    for j in 0..d_new {
        g[uplo_u_index(j, j)] += ridge_phi;
    }
    Some(g)
}

/// Solves one observation's upper-strip readout `(w_hat_l, w_hat_r)` by stacking `Live 2x` and
/// (when active) `Master 4x` residuals onto `basis`.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_obs_dual_readout(
    basis: &UpperStripDualBasis<'_>,
    seg_st: usize,
    seg_end: usize,
    tl: &[f64],
    tr: &[f64],
    yp_live: (&[f64], &[f64]),
    yp_m4: Option<(&[f64], &[f64])>,
    g_lr: [f64; 2],
    is_stereo: bool,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let d_new = basis.col_indices.len();
    let inv_gl = 1.0 / g_lr[0].max(0.0625);
    let inv_gr = 1.0 / g_lr[1].max(0.0625);
    let mut rhs_l = vec![0.0_f64; d_new];
    let mut rhs_r = vec![0.0_f64; d_new];

    let (w_live, m4_pair) = match (&basis.m4, yp_m4) {
        (Some(comp), Some(ym)) => (comp.w_live, Some((comp, ym))),
        _ => (1.0, None),
    };

    for (j, &col_idx) in basis.col_indices.iter().enumerate() {
        let col_l = basis.phi_live.col_l(col_idx);
        let col_r = basis.phi_live.col_r(col_idx);
        let mut sum_l = 0.0_f64;
        let mut sum_r = 0.0_f64;
        for t in seg_st..seg_end {
            sum_l += col_l[t] * (tl[t] - yp_live.0[t]) * inv_gl;
            if is_stereo {
                sum_r += col_r[t] * (tr[t] - yp_live.1[t]) * inv_gr;
            }
        }
        let mut blended_l = w_live * sum_l;
        let mut blended_r = w_live * sum_r;

        if let Some((comp, (ym_l, ym_r))) = m4_pair {
            let m4_st = seg_st.max(comp.delta_pdc);
            let mcol_l = comp.phi_m4.col_l(col_idx);
            let mcol_r = comp.phi_m4.col_r(col_idx);
            let mut msum_l = 0.0_f64;
            let mut msum_r = 0.0_f64;
            for t in m4_st..seg_end {
                let src = t - comp.delta_pdc;
                msum_l += mcol_l[t] * (tl[src] - ym_l[src]) * inv_gl;
                if is_stereo {
                    msum_r += mcol_r[t] * (tr[src] - ym_r[src]) * inv_gr;
                }
            }
            blended_l += comp.w_m4 * msum_l;
            blended_r += comp.w_m4 * msum_r;
        }

        rhs_l[j] = blended_l;
        rhs_r[j] = if is_stereo { blended_r } else { blended_l };
    }

    let use_shared_gram = seg_st == basis.t_start
        && seg_end == basis.t_end
        && m4_pair.is_some() == basis.m4.is_some();
    let local_gl;
    let g_l_ref: &[f64] = if use_shared_gram {
        &basis.gram_l
    } else {
        let m4_ref = m4_pair.map(|(c, _)| c);
        local_gl = build_blended_regularized_gram(
            basis.phi_live,
            m4_ref,
            basis.col_indices,
            seg_st,
            seg_end,
            basis.ridge_rel,
            false,
        )?;
        &local_gl
    };
    let w_hat_l = solve_uplo_u_cholesky(g_l_ref, &rhs_l, 0.0).ok()?;
    let w_hat_r = if is_stereo {
        let local_gr;
        let g_r_ref: &[f64] = if use_shared_gram {
            basis.gram_r.as_deref().unwrap_or(&basis.gram_l)
        } else if !basis.phi_live.mono_4lane || m4_pair.is_some_and(|(c, _)| !c.phi_m4.mono_4lane) {
            let m4_ref = m4_pair.map(|(c, _)| c);
            local_gr = build_blended_regularized_gram(
                basis.phi_live,
                m4_ref,
                basis.col_indices,
                seg_st,
                seg_end,
                basis.ridge_rel,
                true,
            )?;
            &local_gr
        } else {
            g_l_ref
        };
        solve_uplo_u_cholesky(g_r_ref, &rhs_r, 0.0).ok()?
    } else {
        w_hat_l.clone()
    };
    Some((w_hat_l, w_hat_r))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_kernels::{SONA_V5_FEATURES_PER_STRIP, SONA_V5_MASTER_4X_PDC};
    use dnam_vm::Tier;
    use dnam_vm::bin::DNBN_FLAG_STEREO_OUT;

    use crate::solver::booster::{seed_strip_staggered_m_and_d, set_strip_unity_passthrough};
    use crate::solver::eval::{CORE_PDC_LIVE_2X, SonaV5EvalConfig};
    use crate::solver::model::SonaV5ModelF64;
    use crate::solver::varpro::{
        extract_v5_basis_matrix_1x, extract_v5_basis_matrix_master4x, strip_basis_col_offset,
    };

    use super::*;

    #[test]
    fn test_upper_strip_dual_basis_stacks_live_and_master4x_readouts_cleanly() {
        let sr = 48_000.0;
        let n = 1_024;
        let dry_l: Vec<f64> = (0..n)
            .map(|i| 0.30 * (TAU * 240.0 * (i as f64) / sr).sin())
            .collect();
        let dry_r: Vec<f64> = (0..n)
            .map(|i| 0.25 * (TAU * 390.0 * (i as f64) / sr).cos())
            .collect();

        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 2;
        model.header_flags = DNBN_FLAG_STEREO_OUT;
        set_strip_unity_passthrough(&mut model.strips[0]);
        set_strip_unity_passthrough(&mut model.strips[1]);
        seed_strip_staggered_m_and_d(&mut model.strips[1]);
        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Full,
            sample_rate_hz: sr,
            oversample_factor: 2,
            ..SonaV5EvalConfig::default()
        };
        let phi_l = extract_v5_basis_matrix_1x(&model, &dry_l, &dry_r, &eval_cfg).unwrap();
        let phi_m = extract_v5_basis_matrix_master4x(&model, &dry_l, &dry_r, &eval_cfg).unwrap();
        let off = strip_basis_col_offset(1);
        let cols: Vec<usize> = (off..off + SONA_V5_FEATURES_PER_STRIP).collect();
        let delta_pdc = SONA_V5_MASTER_4X_PDC.saturating_sub(CORE_PDC_LIVE_2X);
        let (w_l, w_m) = upper_tier_dual_mode_weights(Tier::Full);
        let basis = UpperStripDualBasis::build(
            &phi_l,
            Some(Master4xCompanion {
                phi_m4: &phi_m,
                delta_pdc,
                w_live: w_l,
                w_m4: w_m,
            }),
            &cols,
            64 + delta_pdc,
            n,
            1.0e-5,
            true,
        )
        .expect("dual basis");
        assert_eq!(basis.delta_pdc(), delta_pdc);
        assert_eq!(basis.num_frames(), n);
        assert!(basis.gram_r.is_some());

        // Synthesize target from known Strip 1 feature column `off + 16` and verify dual-mode
        // reconstruction error is tiny on BOTH Live 2x and Master 4x simultaneously.
        let tl: Vec<f64> = (0..n).map(|t| 0.4 * phi_l.col_l(off + 16)[t]).collect();
        let tr: Vec<f64> = (0..n).map(|t| -0.3 * phi_l.col_r(off + 16)[t]).collect();
        let zero = vec![0.0_f64; n];
        let eval_rel_err = |wl: &[f64], wr: &[f64], st: usize, en: usize| -> (f64, f64) {
            let (mut el, mut nl, mut er, mut nr) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for t in st..en {
                let mut pl = 0.0;
                let mut pr = 0.0;
                for (j, &c) in cols.iter().enumerate() {
                    pl += wl[j] * phi_l.col_l(c)[t];
                    pr += wr[j] * phi_l.col_r(c)[t];
                }
                el += (pl - tl[t]).powi(2);
                nl += tl[t].powi(2);
                er += (pr - tr[t]).powi(2);
                nr += tr[t].powi(2);
            }
            ((el / nl.max(1.0e-12)).sqrt(), (er / nr.max(1.0e-12)).sqrt())
        };
        let (wl, wr) = solve_obs_dual_readout(
            &basis,
            64 + delta_pdc,
            n,
            &tl,
            &tr,
            (&zero, &zero),
            Some((&zero, &zero)),
            [1.0, 1.0],
            true,
        )
        .expect("full-span dual solve");
        let (rl, rr) = eval_rel_err(&wl, &wr, 64 + delta_pdc, n);
        assert!(rl < 0.05 && rr < 0.05, "full-span rel err: L={rl}, R={rr}");

        // Local sub-slice solve exercises non-shared Gram path cleanly too.
        let (wl_sub, wr_sub) = solve_obs_dual_readout(
            &basis,
            256,
            768,
            &tl,
            &tr,
            (&zero, &zero),
            Some((&zero, &zero)),
            [1.0, 1.0],
            true,
        )
        .expect("sub-slice dual solve");
        let (rls, rrs) = eval_rel_err(&wl_sub, &wr_sub, 256, 768);
        assert!(
            rls < 0.05 && rrs < 0.05,
            "sub-slice rel err: L={rls}, R={rrs}"
        );
    }
}
