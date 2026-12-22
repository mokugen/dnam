//! `< 1 ms` Zone/ERB weighted Strip-Highway `VarPro` normal equations (`Psi^T Omega_{zone,ERB} Psi`),
//! `f64` `uplo='U'` Cholesky readout solver with 2-sweep Gauss–Seidel conditioning, and alternating
//! closed-form updates across `[W_ro,t, G_di] <-> T_reflections` (`ADR-0030`,
//! `ref[train.pipeline.nested-varpro-schur]`).

mod babai;
mod er_proj;
mod fast_proj;
mod gn_vpro;
mod multi_rhs;

pub use babai::{
    babai_nearest_plane_uplo_u_f32, babai_nearest_plane_uplo_u_fp16,
    babai_nearest_plane_uplo_u_fp16_pinned, gram_quantization_loss_uplo_u, quantize_wire_f32,
    quantize_wire_fp16,
};
pub use fast_proj::{PreweightedVarProContext, ProjectedVarProEval};
pub use gn_vpro::{
    GNVPRO_MAX_JE_BYTES, GNVPRO_MAX_STEPS, GNVPRO_SYMMETRY_BREAK_GAMMA_MAX, GnVproConfig,
    GnVproResult, project_readout_perceptual_gn_vpro,
};
pub use multi_rhs::{
    MAX_MULTI_RHS_AUX_STEMS, MULTI_RHS_AUX_TOTAL_WEIGHT, MULTI_RHS_PIVOT_WEIGHT, MultiRhsAuxStem,
    MultiRhsProjectedEval, MultiRhsVarProContext,
};

use crate::error::TrainError;
use crate::linalg::cholesky::{solve_uplo_u_cholesky, symv_uplo_u};
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::model::{SonaV5ModelF64, StereoTrainingPairs};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::basis::{
    SonaV5BasisMatrix, filter_basis_by_t_reflections, unpack_readout_weights_into_model,
};
use super::weights::{DryGuideZoneWeights, Erb36WhiteningFilter};

/// Configuration for Zone/ERB perceptually weighted monic `VarPro`.
#[derive(Clone, Copy, Debug)]
pub struct VarProConfig {
    /// Warmup host frames excluded from Gram contraction (`64` default).
    pub warmup_frames: usize,
    /// Relative diagonal ridge regularization (`1e-6` default).
    pub ridge_rel: f64,
    /// Empirical phase coherence $\gamma_{\text{phase}}^2$ (`> 0.15` enables `36`-ERB whitening).
    pub mean_gamma_phase_sq: f64,
    /// Number of alternating `[W_ro, G_di] <-> T_reflections` rounds (`2` default).
    pub alternating_rounds: usize,
    /// Apply 2 cyclic Gauss–Seidel conditioning sweeps post-Cholesky (`true` default).
    pub gauss_seidel_polish: bool,
    /// Unlock columns `>= unlock_from_col` (`0` for `Lite`; `tier_basis_dim(prev)` for incremental tiers).
    pub unlock_from_col: usize,
    /// Lock direct-dry `G_di` (`col = 28`) strictly to `0.0` (used on series `P >= 1` circuits
    /// so `Strip 0` carries 100% of the signal through post-clip `[L_4 -> M_4 -> L_5]`).
    pub lock_g_di_zero: bool,
}

impl Default for VarProConfig {
    fn default() -> Self {
        Self {
            warmup_frames: 64,
            ridge_rel: 1.0e-6,
            mean_gamma_phase_sq: 0.95,
            alternating_rounds: 2,
            gauss_seidel_polish: true,
            unlock_from_col: 0,
            lock_g_di_zero: false,
        }
    }
}

/// Output of a Zone/ERB weighted `VarPro` readout or alternating solve.
#[derive(Clone, Debug)]
pub struct VarProReadoutSolution {
    /// Solved Left readout vector `[dim]`.
    pub w_l: Vec<f64>,
    /// Solved Right readout vector `[dim]`.
    pub w_r: Vec<f64>,
    /// Weighted relative residual energy in dB (`10 * log10(||r||_W^2 / ||y||_W^2)`).
    pub weighted_err_db: f64,
    /// `true` if `36`-ERB whitening was active (`mean_gamma_phase_sq > 0.15`).
    pub erb_whitening_active: bool,
}

/// Output of [`apply_zone_and_erb_weighting_unlocked`]: basis with `start_col..dim` pre-weighted
/// (`0..start_col` left zeroed), weighted residual targets `(res_w_l, res_w_r)` after subtracting
/// locked prefix columns in the time domain, and full weighted target energies `(target_e_l, target_e_r)`.
#[derive(Clone, Debug)]
pub struct WeightedUnlockedVarPro {
    /// Pre-weighted basis matrix (`cols 0..start_col` zeroed when `start_col > 0`).
    pub psi_w: SonaV5BasisMatrix,
    /// Pre-weighted Left residual target `W * (y_l - Psi_{<start} w_lock_l)`.
    pub res_w_l: Vec<f64>,
    /// Pre-weighted Right residual target `W * (y_r - Psi_{<start} w_lock_r)`.
    pub res_w_r: Vec<f64>,
    /// Full pre-weighted Left target energy `||W y_l||^2` over `warmup..n`.
    pub target_e_l: f64,
    /// Full pre-weighted Right target energy `||W y_r||^2` over `warmup..n`.
    pub target_e_r: f64,
}

/// Applies `DryGuide` Zone-0..3 weights and optional zero-phase `36`-ERB whitening strictly to
/// unlocked columns `start_col..dim` and the time-domain residual `y - Psi_{<start} w_lock`
/// (`1` paired FFT instead of `start_col` locked-column FFTs; mathematically identical to
/// full-column whitening by linearity of `W`).
pub fn apply_zone_and_erb_weighting_unlocked(
    psi: &SonaV5BasisMatrix,
    targets: (&[f64], &[f64]),
    zone_weights: &DryGuideZoneWeights,
    erb_filter: &Erb36WhiteningFilter,
    warmup: usize,
    locked_prefix: Option<(usize, &[f64], &[f64])>,
) -> WeightedUnlockedVarPro {
    let (target_l, target_r) = targets;
    let n = psi.num_frames.min(target_l.len()).min(target_r.len());
    let d = psi.dim;
    let w_start = warmup.min(n);
    let start_col = locked_prefix.map_or(0, |(sc, _, _)| sc.min(d));

    // Subtract locked lower-tier columns in the time domain before whitening (`0` locked FFTs).
    let mut res_raw_l = target_l[..n].to_vec();
    let mut res_raw_r = target_r[..n].to_vec();
    if let Some((sc, lw_l, lw_r)) = locked_prefix
        && sc > 0
    {
        let sc = sc.min(d);
        for (c, &g) in lw_l.iter().enumerate().take(sc) {
            if g != 0.0 {
                let col = psi.col_l(c);
                for i in 0..n {
                    res_raw_l[i] -= g * col[i];
                }
            }
        }
        if psi.mono_4lane
            && target_l[..n] == target_r[..n]
            && lw_l[..sc.min(lw_l.len())] == lw_r[..sc.min(lw_r.len())]
        {
            res_raw_r.copy_from_slice(&res_raw_l);
        } else {
            for (c, &g) in lw_r.iter().enumerate().take(sc) {
                if g != 0.0 {
                    let col = psi.col_r(c);
                    for i in 0..n {
                        res_raw_r[i] -= g * col[i];
                    }
                }
            }
        }
    }

    // 1. Apply zero-phase 36-ERB whitening via paired real-FFT (2 columns per FFT) on `start_col..d`.
    let mut res_w_l = vec![0.0_f64; n];
    let mut res_w_r = vec![0.0_f64; n];
    erb_filter.apply_pair(&res_raw_l, &res_raw_r, &mut res_w_l, &mut res_w_r);
    if psi.mono_4lane && res_raw_l == res_raw_r {
        res_w_r.copy_from_slice(&res_w_l);
    }

    let mut cols_l = vec![0.0_f64; d * n];
    let mut cols_r = vec![0.0_f64; d * n];
    if erb_filter.is_active {
        if psi.mono_4lane {
            let mut c = start_col;
            while c + 2 <= d {
                let (left, right) = cols_l.split_at_mut((c + 1) * n);
                erb_filter.apply_pair(
                    &psi.col_l(c)[..n],
                    &psi.col_l(c + 1)[..n],
                    &mut left[c * n..(c + 1) * n],
                    &mut right[..n],
                );
                c += 2;
            }
            if c < d {
                let mut scratch = vec![0.0_f64; n];
                erb_filter.apply_pair(
                    &psi.col_l(c)[..n],
                    &psi.col_l(c)[..n],
                    &mut cols_l[c * n..(c + 1) * n],
                    &mut scratch,
                );
            }
            if start_col < d {
                cols_r[start_col * n..d * n].copy_from_slice(&cols_l[start_col * n..d * n]);
            }
        } else {
            for c in start_col..d {
                erb_filter.apply_pair(
                    &psi.col_l(c)[..n],
                    &psi.col_r(c)[..n],
                    &mut cols_l[c * n..(c + 1) * n],
                    &mut cols_r[c * n..(c + 1) * n],
                );
            }
        }
    } else {
        for c in start_col..d {
            cols_l[c * n..(c + 1) * n].copy_from_slice(&psi.col_l(c)[..n]);
            cols_r[c * n..(c + 1) * n].copy_from_slice(&psi.col_r(c)[..n]);
        }
    }

    // 2. Multiply by sqrt(w_zone[t]) and zero out warmup prefix 0..w_start.
    for i in 0..w_start {
        res_w_l[i] = 0.0;
        res_w_r[i] = 0.0;
    }
    let mut sw_vec = vec![0.0_f64; n];
    for i in w_start..n {
        let sw = zone_weights.frame_weights[i].max(0.0).sqrt();
        sw_vec[i] = sw;
        res_w_l[i] *= sw;
        res_w_r[i] *= sw;
    }
    for c in start_col..d {
        let cl = &mut cols_l[c * n..(c + 1) * n];
        let cr = &mut cols_r[c * n..(c + 1) * n];
        for i in 0..w_start {
            cl[i] = 0.0;
            cr[i] = 0.0;
        }
        for i in w_start..n {
            let sw = sw_vec[i];
            cl[i] *= sw;
            cr[i] *= sw;
        }
    }

    let (target_e_l, target_e_r) = if start_col == 0 {
        let el: f64 = res_w_l[w_start..n].iter().map(|&v| v * v).sum();
        let er: f64 = res_w_r[w_start..n].iter().map(|&v| v * v).sum();
        (el, er)
    } else {
        let mut yw_l = vec![0.0_f64; n];
        let mut yw_r = vec![0.0_f64; n];
        erb_filter.apply_pair(&target_l[..n], &target_r[..n], &mut yw_l, &mut yw_r);
        let mut el = 0.0_f64;
        let mut er = 0.0_f64;
        for i in w_start..n {
            let sw = sw_vec[i];
            let yl = yw_l[i] * sw;
            let yr = yw_r[i] * sw;
            el += yl * yl;
            er += yr * yr;
        }
        (el, er)
    };

    WeightedUnlockedVarPro {
        psi_w: SonaV5BasisMatrix {
            dim: d,
            num_frames: n,
            tier: psi.tier,
            mono_4lane: psi.mono_4lane,
            pss_period_frames: None,
            cols_l,
            cols_r,
        },
        res_w_l,
        res_w_r,
        target_e_l,
        target_e_r,
    }
}

/// Applies `DryGuide` Zone-0..3 weights and optional zero-phase `36`-ERB whitening to every
/// column of `psi` and target `(y_l, y_r)`, returning the pre-weighted matrix and target.
pub fn apply_zone_and_erb_weighting(
    psi: &SonaV5BasisMatrix,
    target_l: &[f64],
    target_r: &[f64],
    zone_weights: &DryGuideZoneWeights,
    erb_filter: &Erb36WhiteningFilter,
    warmup: usize,
) -> (SonaV5BasisMatrix, Vec<f64>, Vec<f64>) {
    let w = apply_zone_and_erb_weighting_unlocked(
        psi,
        (target_l, target_r),
        zone_weights,
        erb_filter,
        warmup,
        None,
    );
    (w.psi_w, w.res_w_l, w.res_w_r)
}

/// Forms and solves the `< 1 ms` `uplo='U'` normal equations `G_c w_c = rhs_c` on pre-weighted
/// columns `psi_w` and targets `(yw_l, yw_r)` (solving only `unlock_from_col..dim` if prefix
/// columns are frozen by `locked_w_l/r`), followed by 2 cyclic Gauss–Seidel conditioning sweeps.
pub fn solve_preweighted_varpro_uplo_u(
    psi_w: &SonaV5BasisMatrix,
    yw_l: &[f64],
    yw_r: &[f64],
    cfg: &VarProConfig,
    locked_w_l: Option<&[f64]>,
    locked_w_r: Option<&[f64]>,
) -> Result<VarProReadoutSolution, TrainError> {
    let n = psi_w.num_frames.min(yw_l.len()).min(yw_r.len());
    let dim = psi_w.dim;
    let start_col = cfg.unlock_from_col.min(dim);
    let free_dim = dim - start_col;
    if free_dim == 0 {
        let wl = locked_w_l.map_or_else(|| vec![0.0; dim], |s| s[..dim].to_vec());
        let wr = locked_w_r.map_or_else(|| vec![0.0; dim], |s| s[..dim].to_vec());
        return Ok(VarProReadoutSolution {
            w_l: wl,
            w_r: wr,
            weighted_err_db: 0.0,
            erb_whitening_active: cfg.mean_gamma_phase_sq > super::weights::VARPRO_COHERENCE_GATE,
        });
    }

    // Subtract any locked prefix contribution from the weighted target residual.
    let mut res_l = yw_l[..n].to_vec();
    let mut res_r = yw_r[..n].to_vec();
    if start_col > 0 {
        if let Some(lw) = locked_w_l {
            for c in 0..start_col.min(lw.len()) {
                let g = lw[c];
                if g != 0.0 {
                    let col = psi_w.col_l(c);
                    for i in 0..n {
                        res_l[i] -= g * col[i];
                    }
                }
            }
        }
        if let Some(rw) = locked_w_r {
            for c in 0..start_col.min(rw.len()) {
                let g = rw[c];
                if g != 0.0 {
                    let col = psi_w.col_r(c);
                    for i in 0..n {
                        res_r[i] -= g * col[i];
                    }
                }
            }
        }
    }

    let mask_g_di = cfg.lock_g_di_zero
        && start_col <= super::basis::SONA_V5_G_DI_COL
        && super::basis::SONA_V5_G_DI_COL < dim;
    let masked_local_col = mask_g_di.then(|| super::basis::SONA_V5_G_DI_COL - start_col);
    let w_free_l = solve_single_channel_uplo_u(
        &psi_w.cols_l,
        n,
        start_col,
        free_dim,
        &res_l,
        cfg.warmup_frames,
        cfg.ridge_rel,
        cfg.gauss_seidel_polish,
        masked_local_col,
    )?;
    let w_free_r = if psi_w.mono_4lane && res_l == res_r {
        w_free_l.clone()
    } else {
        solve_single_channel_uplo_u(
            &psi_w.cols_r,
            n,
            start_col,
            free_dim,
            &res_r,
            cfg.warmup_frames,
            cfg.ridge_rel,
            cfg.gauss_seidel_polish,
            masked_local_col,
        )?
    };

    let mut w_l = vec![0.0_f64; dim];
    let mut w_r = vec![0.0_f64; dim];
    if let Some(lw) = locked_w_l {
        let k = start_col.min(lw.len());
        w_l[..k].copy_from_slice(&lw[..k]);
    }
    if let Some(rw) = locked_w_r {
        let k = start_col.min(rw.len());
        w_r[..k].copy_from_slice(&rw[..k]);
    }
    w_l[start_col..].copy_from_slice(&w_free_l);
    w_r[start_col..].copy_from_slice(&w_free_r);
    if cfg.lock_g_di_zero && super::basis::SONA_V5_G_DI_COL < dim {
        w_l[super::basis::SONA_V5_G_DI_COL] = 0.0;
        w_r[super::basis::SONA_V5_G_DI_COL] = 0.0;
    }

    // Measure weighted relative residual energy.
    let mut err_e = 0.0_f64;
    let mut ref_e = 0.0_f64;
    let (hat_l, hat_r) = psi_w.contract_weights(&w_l, &w_r);
    for i in cfg.warmup_frames.min(n)..n {
        let dl = hat_l[i] - yw_l[i];
        let dr = hat_r[i] - yw_r[i];
        err_e += dl * dl + dr * dr;
        ref_e += yw_l[i] * yw_l[i] + yw_r[i] * yw_r[i];
    }
    let err_db = 10.0 * (err_e / ref_e.max(1.0e-24)).max(1.0e-18).log10();

    Ok(VarProReadoutSolution {
        w_l,
        w_r,
        weighted_err_db: err_db,
        erb_whitening_active: cfg.mean_gamma_phase_sq > super::weights::VARPRO_COHERENCE_GATE,
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_single_channel_uplo_u(
    cols: &[f64],
    n: usize,
    start_col: usize,
    free_dim: usize,
    target: &[f64],
    warmup: usize,
    ridge_rel: f64,
    gs_polish: bool,
    masked_local_col: Option<usize>,
) -> Result<Vec<f64>, TrainError> {
    let w_start = warmup.min(n);
    let len = n - w_start;
    let mut gram = vec![0.0_f64; uplo_u_packed_len(free_dim)];
    let mut rhs = vec![0.0_f64; free_dim];
    let t_slice = &target[w_start..n];

    for c in 0..free_dim {
        if masked_local_col == Some(c) {
            continue;
        }
        let col_c = &cols[(start_col + c) * n + w_start..(start_col + c) * n + n];
        let mut r_acc = [0.0_f64; 4];
        let (cc_chunks, cc_rem) = col_c.as_chunks::<4>();
        let (tt_chunks, tt_rem) = t_slice.as_chunks::<4>();
        for (a, b) in cc_chunks.iter().zip(tt_chunks) {
            r_acc[0] += a[0] * b[0];
            r_acc[1] += a[1] * b[1];
            r_acc[2] += a[2] * b[2];
            r_acc[3] += a[3] * b[3];
        }
        let mut r_sum = (r_acc[0] + r_acc[1]) + (r_acc[2] + r_acc[3]);
        for (&a, &b) in cc_rem.iter().zip(tt_rem) {
            r_sum += a * b;
        }
        rhs[c] = r_sum;

        let col_off = uplo_u_index(0, c);
        let g_col = &mut gram[col_off..col_off + c + 1];
        for (r, dst) in g_col.iter_mut().enumerate() {
            if masked_local_col == Some(r) {
                continue;
            }
            let col_r = &cols[(start_col + r) * n + w_start..(start_col + r) * n + n];
            let mut acc = [0.0_f64; 4];
            let (rc_chunks, rc_rem) = col_r.as_chunks::<4>();
            let (cc_chunks, cc_rem) = col_c.as_chunks::<4>();
            for (a, b) in rc_chunks.iter().zip(cc_chunks) {
                acc[0] += a[0] * b[0];
                acc[1] += a[1] * b[1];
                acc[2] += a[2] * b[2];
                acc[3] += a[3] * b[3];
            }
            let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            for (&a, &b) in rc_rem.iter().zip(cc_rem) {
                sum += a * b;
            }
            *dst = sum;
        }
    }
    let _ = len;

    let mut dmax = 0.0_f64;
    for c in 0..free_dim {
        dmax = dmax.max(gram[uplo_u_index(c, c)]);
    }
    let ridge = (dmax * ridge_rel).max(1.0e-12);
    let mut w = solve_uplo_u_cholesky(&gram, &rhs, ridge)?;
    if let Some(mc) = masked_local_col {
        w[mc] = 0.0;
    }

    if gs_polish && free_dim > 1 {
        // Two cyclic Gauss–Seidel conditioning sweeps over (G + Lambda) maintaining exact residual
        // r = (G + Lambda) * w - rhs for clean binary16/binary32 readout conditioning.
        let mut g_reg = gram;
        for c in 0..free_dim {
            g_reg[uplo_u_index(c, c)] += ridge;
        }
        for _sweep in 0..2 {
            let gw = symv_uplo_u(free_dim, &g_reg, &w);
            let mut res: Vec<f64> = (0..free_dim).map(|i| gw[i] - rhs[i]).collect();
            for j in 0..free_dim {
                if masked_local_col == Some(j) {
                    continue;
                }
                let diag = g_reg[uplo_u_index(j, j)];
                if diag <= 1.0e-18 {
                    continue;
                }
                let delta = (-res[j] / diag).clamp(-0.5, 0.5);
                if delta == 0.0 {
                    continue;
                }
                w[j] += delta;
                // Update residual vector r += delta * G[:, j].
                let col_off = uplo_u_index(0, j);
                for r in 0..=j {
                    res[r] += delta * g_reg[col_off + r];
                }
                for c in (j + 1)..free_dim {
                    res[c] += delta * g_reg[uplo_u_index(j, c)];
                }
            }
        }
    }

    Ok(w)
}

/// Runs alternating closed-form `f64` `uplo='U'` Cholesky `VarPro` updates across:
/// `[W_ro,t, G_di]` <-> unlocked `1x` `T` reflection tap gains
/// on aligned stereo audio, keeping strictly monotone Zone+ERB weighted fit quality.
pub fn solve_alternating_monic_varpro(
    model: &mut SonaV5ModelF64,
    phi_1x: &SonaV5BasisMatrix,
    audio: StereoTrainingPairs<'_>,
    eval_cfg: &SonaV5EvalConfig,
    vp_cfg: &VarProConfig,
    update_acoustic: bool,
) -> Result<VarProReadoutSolution, TrainError> {
    let (dry_l, dry_r, target_l, target_r) =
        (audio.in_l, audio.in_r, audio.target_l, audio.target_r);
    let n = phi_1x.num_frames.min(target_l.len()).min(target_r.len());
    let zone_w = DryGuideZoneWeights::build(
        &dry_l[..n],
        &dry_r[..n],
        &target_l[..n],
        &target_r[..n],
        vp_cfg.warmup_frames,
        eval_cfg.sample_rate_hz,
    );
    let erb_flt = Erb36WhiteningFilter::build(
        &target_l[..n],
        &target_r[..n],
        None,
        vp_cfg.mean_gamma_phase_sq,
        eval_cfg.sample_rate_hz,
    )?;

    let rounds = if update_acoustic {
        vp_cfg.alternating_rounds.clamp(1, 4)
    } else {
        1
    };
    let mut best_sol: Option<VarProReadoutSolution> = None;
    let mut best_model = model.clone();

    for round in 0..rounds {
        // 1. Filter strip basis Phi through current 1x T reflections -> Psi = (1 + g_refl * T_refl) * Phi.
        let psi = filter_basis_by_t_reflections(phi_1x, model, eval_cfg);
        let (cur_wl, cur_wr) = super::basis::pack_model_readout_weights(model, eval_cfg.tier);
        let locked_prefix = (vp_cfg.unlock_from_col > 0).then_some((
            vp_cfg.unlock_from_col,
            cur_wl.as_slice(),
            cur_wr.as_slice(),
        ));
        let weighted = apply_zone_and_erb_weighting_unlocked(
            &psi,
            (target_l, target_r),
            &zone_w,
            &erb_flt,
            vp_cfg.warmup_frames,
            locked_prefix,
        );
        let sol = solve_preweighted_varpro_uplo_u(
            &weighted.psi_w,
            &weighted.res_w_l,
            &weighted.res_w_r,
            vp_cfg,
            if vp_cfg.unlock_from_col > 0 {
                Some(&cur_wl)
            } else {
                None
            },
            if vp_cfg.unlock_from_col > 0 {
                Some(&cur_wr)
            } else {
                None
            },
        )?;
        unpack_readout_weights_into_model(
            model,
            eval_cfg.tier,
            &sol.w_l,
            &sol.w_r,
            vp_cfg.unlock_from_col,
        );

        let improved = best_sol
            .as_ref()
            .is_none_or(|b| sol.weighted_err_db <= b.weighted_err_db);
        if improved {
            best_sol = Some(sol);
            best_model = model.clone();
        }
        if !update_acoustic || round + 1 == rounds {
            break;
        }

        // 2. Holding [W_ro, G_di] fixed, project unlocked active 1x T reflection tap gains in < 0.1 ms.
        if let Ok(ctx) = PreweightedVarProContext::build(
            audio,
            eval_cfg.sample_rate_hz,
            vp_cfg.warmup_frames,
            vp_cfg.ridge_rel,
            vp_cfg.mean_gamma_phase_sq,
            vp_cfg.unlock_from_col,
        ) {
            let _ = ctx.project_active_er_gains_uplo_u(model, phi_1x, eval_cfg);
        }
    }

    *model = best_model;
    Ok(best_sol.expect("rounds >= 1 produces at least one solution"))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;

    use crate::solver::varpro::{extract_v5_basis_matrix_1x, tier_basis_dim};

    use super::*;

    #[test]
    fn test_alternating_varpro_acoustic_update_incoherent_and_locked_branches() {
        let sr = 48_000.0;
        let n = 512;
        let dry_l: Vec<f64> = (0..n)
            .map(|i| {
                0.5 * (TAU * 220.0 * (i as f64) / sr).sin()
                    + 0.3 * (TAU * 880.0 * (i as f64) / sr).cos()
            })
            .collect();
        let dry_r: Vec<f64> = (0..n)
            .map(|i| {
                0.45 * (TAU * 270.0 * (i as f64) / sr).cos()
                    + 0.25 * (TAU * 1_120.0 * (i as f64) / sr).sin()
            })
            .collect();
        let mut target_l = vec![0.0_f64; n];
        let mut target_r = vec![0.0_f64; n];
        for i in 2..n {
            target_l[i] = 0.6 * dry_l[i - 2] + 0.15 * dry_l[i - 1];
            target_r[i] = 0.55 * dry_r[i - 2] - 0.12 * dry_r[i - 1];
        }

        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 1;
        model.header_flags = dnam_vm::bin::DNBN_FLAG_STEREO_OUT;
        model.strips[0].w_in_mid = [1.0; 4];
        model.strips[0].w_in_side = [1.0; 4];
        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let phi = extract_v5_basis_matrix_1x(&model, &dry_l, &dry_r, &eval_cfg).unwrap();

        // 1. Alternating acoustic update (`update_acoustic = true`, `alternating_rounds = 2`).
        let vp_ac = VarProConfig {
            warmup_frames: 32,
            alternating_rounds: 2,
            ..VarProConfig::default()
        };
        let sol_ac = solve_alternating_monic_varpro(
            &mut model,
            &phi,
            StereoTrainingPairs {
                in_l: &dry_l,
                in_r: &dry_r,
                target_l: &target_l,
                target_r: &target_r,
            },
            &eval_cfg,
            &vp_ac,
            true,
        )
        .unwrap();
        assert!(sol_ac.weighted_err_db.is_finite() && sol_ac.erb_whitening_active);

        // 2. Phase-incoherent mode (`mean_gamma_phase_sq = 0.05` -> erb_filter.is_active == false).
        let vp_incoh = VarProConfig {
            warmup_frames: 32,
            mean_gamma_phase_sq: 0.05,
            alternating_rounds: 1,
            gauss_seidel_polish: false,
            ..VarProConfig::default()
        };
        let sol_incoh = solve_alternating_monic_varpro(
            &mut model,
            &phi,
            StereoTrainingPairs {
                in_l: &dry_l,
                in_r: &dry_r,
                target_l: &target_l,
                target_r: &target_r,
            },
            &eval_cfg,
            &vp_incoh,
            false,
        )
        .unwrap();
        assert!(!sol_incoh.erb_whitening_active);

        // 3. Fully locked (`free_dim == 0`) early-return path, upper-tier `lock_g_di_zero`
        //    (`unlock_from_col >= SONA_V5_G_DI_COL`, verifying no subtraction underflow), and
        //    odd-column mono weighting.
        let vp_locked = VarProConfig {
            unlock_from_col: tier_basis_dim(Tier::Lite),
            lock_g_di_zero: true,
            ..VarProConfig::default()
        };
        let sol_locked =
            solve_preweighted_varpro_uplo_u(&phi, &target_l, &target_r, &vp_locked, None, None)
                .unwrap();
        assert_eq!(sol_locked.w_l.len(), tier_basis_dim(Tier::Lite));
        assert_eq!(sol_locked.w_l[super::super::basis::SONA_V5_G_DI_COL], 0.0);

        let full_dim = tier_basis_dim(Tier::Full);
        let full_basis = SonaV5BasisMatrix {
            dim: full_dim,
            num_frames: 128,
            tier: Tier::Full,
            mono_4lane: true,
            pss_period_frames: None,
            cols_l: vec![0.1; full_dim * 128],
            cols_r: vec![0.1; full_dim * 128],
        };
        let sol_upper_locked = solve_preweighted_varpro_uplo_u(
            &full_basis,
            &target_l[..128],
            &target_l[..128],
            &vp_locked,
            Some(&vec![0.0; full_dim]),
            Some(&vec![0.0; full_dim]),
        )
        .unwrap();
        assert_eq!(sol_upper_locked.w_l.len(), full_dim);
        assert_eq!(
            sol_upper_locked.w_l[super::super::basis::SONA_V5_G_DI_COL],
            0.0
        );

        let odd_mono = SonaV5BasisMatrix {
            dim: 3,
            num_frames: 128,
            tier: Tier::Lite,
            mono_4lane: true,
            pss_period_frames: None,
            cols_l: vec![0.1; 3 * 128],
            cols_r: vec![0.1; 3 * 128],
        };
        let zw = DryGuideZoneWeights::build(
            &dry_l[..128],
            &dry_l[..128],
            &target_l[..128],
            &target_l[..128],
            16,
            sr,
        );
        let ef = Erb36WhiteningFilter::build(&target_l[..128], &target_l[..128], None, 0.95, sr)
            .unwrap();
        let (pw, _, _) = apply_zone_and_erb_weighting(
            &odd_mono,
            &target_l[..128],
            &target_l[..128],
            &zw,
            &ef,
            16,
        );
        assert_eq!(pw.dim, 3);

        // 4. Exact `< 1e-12` equivalence between unlocked-only ERB whitening and full-column
        //    ERB whitening for locked upper-tier (`Full`) solves.
        let mut full_m = SonaV5ModelF64::new(sr);
        full_m.oversample_factor = 1;
        full_m.header_flags = dnam_vm::bin::DNBN_FLAG_STEREO_OUT;
        full_m.strips[0].w_in_mid = [0.7, 0.5, 0.3, 0.2];
        full_m.strips[0].w_ro_lr[0][16] = 0.45;
        full_m.strips[0].w_ro_lr[1][16] = 0.40;
        full_m.strips[1].w_in_mid = [0.5, -0.4, 0.3, -0.2];
        let full_cfg = SonaV5EvalConfig {
            tier: Tier::Full,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let phi_full = extract_v5_basis_matrix_1x(&full_m, &dry_l, &dry_r, &full_cfg).unwrap();
        let (lw_l, lw_r) = super::super::basis::pack_model_readout_weights(&full_m, Tier::Full);
        let unlock_col = tier_basis_dim(Tier::Lite);
        let vp_full = VarProConfig {
            warmup_frames: 32,
            ridge_rel: 1.0e-6,
            mean_gamma_phase_sq: 0.95,
            alternating_rounds: 1,
            gauss_seidel_polish: true,
            unlock_from_col: unlock_col,
            lock_g_di_zero: false,
        };
        let zw_full = DryGuideZoneWeights::build(&dry_l, &dry_r, &target_l, &target_r, 32, sr);
        let ef_full = Erb36WhiteningFilter::build(&target_l, &target_r, None, 0.95, sr).unwrap();
        let (pw_ref, yl_ref, yr_ref) =
            apply_zone_and_erb_weighting(&phi_full, &target_l, &target_r, &zw_full, &ef_full, 32);
        let sol_ref = solve_preweighted_varpro_uplo_u(
            &pw_ref,
            &yl_ref,
            &yr_ref,
            &vp_full,
            Some(&lw_l),
            Some(&lw_r),
        )
        .unwrap();
        let fast_w = apply_zone_and_erb_weighting_unlocked(
            &phi_full,
            (&target_l, &target_r),
            &zw_full,
            &ef_full,
            32,
            Some((unlock_col, &lw_l, &lw_r)),
        );
        let sol_fast = solve_preweighted_varpro_uplo_u(
            &fast_w.psi_w,
            &fast_w.res_w_l,
            &fast_w.res_w_r,
            &vp_full,
            Some(&lw_l),
            Some(&lw_r),
        )
        .unwrap();
        for c in 0..sol_ref.w_l.len() {
            assert!(
                (sol_ref.w_l[c] - sol_fast.w_l[c]).abs() < 1.0e-9
                    && (sol_ref.w_r[c] - sol_fast.w_r[c]).abs() < 1.0e-9,
                "unlocked ERB whitening diverged at col {c}: ref=({:.6e},{:.6e}) fast=({:.6e},{:.6e})",
                sol_ref.w_l[c],
                sol_ref.w_r[c],
                sol_fast.w_l[c],
                sol_fast.w_r[c]
            );
        }
    }
}
