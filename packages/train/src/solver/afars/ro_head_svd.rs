//! Audio-Gram-whitened `PiSSA-DoRA` magnitude-direction readout seeding and sequential
//! unexplained residual-subspace novelty `1.5-Entmax` head extraction over off-pivot stationary
//! stems and settled outer V-fold sweep windows (`ADR-0030`, `REQ-1.6`, `REQ-1.9`,
//! `ref[train.pipeline.backbone-trajectory-opt]`, `ref[train.pipeline.control-projection-fit]`).

mod obs_ridge;
mod pissa_dora;
pub mod spinquant;

use dnam_kernels::SONA_V5_FEATURES_PER_STRIP;
use dnam_vm::bin::AFARS_Z_HEAD_DIM;

use crate::error::TrainError;
use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_forward};
use crate::solver::model::{SonaV5ModelF64, SonaV5StripF64};
use crate::solver::varpro::{
    SonaV5BasisMatrix, extract_v5_basis_matrix_1x, extract_v5_basis_matrix_master4x,
    filter_basis_by_t_reflections,
};

use super::stem::AfarsControlStem;
use obs_ridge::{
    build_reference_pivot_gram_28_dual, can_stack_master4x_svd,
    collect_off_pivot_ridge_displacements, contract_m4_base,
};
use pissa_dora::{MetricWhitener, assemble_pissa_dora_heads, regularize_metric_gram_28};

pub use pissa_dora::{
    METRIC_GRAM_REL_RIDGE, PISSA_DORA_MAX_HEAD_ABS, quantize_strip_w_ro_head_babai_fp16,
};
pub use spinquant::{
    DEFAULT_SPINQUANT_CAYLEY_ITERS, SPINQUANT_CAYLEY_PARAMS, SPINQUANT_SO7_DIM,
    SpinQuantGaugeConfig, SpinQuantGaugeReport, SpinQuantRotationResult,
    apply_so7_spinquant_gauge_and_dual_babai, build_so7_hadamard_init, cayley_so7_from_params,
    cayley_so7_from_skew, eval_directional_readout_product_snr_db, optimize_so7_spinquant_rotation,
    so7_determinant, so7_identity, so7_orthogonality_error,
};

pub(super) const SVD_PROBE_MAX_FRAMES: usize = 8_192;
/// Minimum explained residual variance `R_s^2` required for an off-pivot stem or settled V-fold
/// window's ridge direction to enter empirical `W_ro_head` novelty seeding.
pub const SVD_MIN_EXPLAINED_R2: f64 = 0.15;
const SVD_MAX_EMPIRICAL_HEADS: usize = 4;
pub(super) const SVD_RIDGE_REL_FLOOR: f64 = 1.0e-6;
const HEAD_VEC_LEN: usize = 2 * SONA_V5_FEATURES_PER_STRIP;

const _: () = assert!(SVD_PROBE_MAX_FRAMES >= 1_024 && SVD_PROBE_MAX_FRAMES <= 16_384);
const _: () = assert!(SVD_MIN_EXPLAINED_R2 > 0.05 && SVD_MIN_EXPLAINED_R2 < 0.50);
const _: () = assert!(SVD_MAX_EMPIRICAL_HEADS <= AFARS_Z_HEAD_DIM / 2);

/// Diagnostic summary returned by [`seed_strip0_w_ro_head_from_off_center_svd`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RoHeadSvdSeedReport {
    /// Number of off-pivot stationary stems and settled outer V-fold windows clearing `R_s^2 > 0.15`.
    pub accepted_stems: usize,
    /// Number of empirical subspace-novelty directions placed into directional `w_ro_head` slots.
    pub empirical_heads: usize,
    /// Peak `R_s^2` observed across off-pivot stationary stems and settled outer V-fold windows.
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

/// Computes `ReferencePivot`'s regularized `28 x 28` `uplo='U'` audio metric Gram matrices
/// `\tilde{G}_{0,c} = G_{0,c} + 1e-2 * max_i G_{0,c,ii} * I_{28}` (`c in {L, R}`) matching the
/// exact metric used by [`seed_strip0_w_ro_head_from_off_center_svd`].
pub fn compute_strip0_regularized_metric_gram(
    model: &SonaV5ModelF64,
    star: &AfarsControlStem<'_>,
    eval_lite_cfg: &SonaV5EvalConfig,
    warmup: usize,
    is_stereo: bool,
) -> Result<(Vec<f64>, Option<Vec<f64>>), TrainError> {
    let n_probe = star.aligned_len().min(SVD_PROBE_MAX_FRAMES);
    let w_start = warmup.min(n_probe / 4);
    if n_probe <= w_start + 64 {
        let (gl, _) = regularize_metric_gram_28(&[]);
        return Ok((gl.clone(), is_stereo.then_some(gl)));
    }
    let phi_star = extract_v5_basis_matrix_1x(
        model,
        &star.dry_l[..n_probe],
        &star.dry_r[..n_probe],
        eval_lite_cfg,
    )?;
    let psi_star = filter_basis_by_t_reflections(&phi_star, model, eval_lite_cfg);
    let psi_star_m4 = if can_stack_master4x_svd(model, eval_lite_cfg, n_probe, w_start) {
        extract_v5_basis_matrix_master4x(
            model,
            &star.dry_l[..n_probe],
            &star.dry_r[..n_probe],
            eval_lite_cfg,
        )
        .ok()
        .map(|pm4| filter_basis_by_t_reflections(&pm4, model, eval_lite_cfg))
    } else {
        None
    };
    let sr = eval_lite_cfg.sample_rate_hz.max(44_100.0);
    let (gl_raw, gr_raw) = build_reference_pivot_gram_28_dual(
        star,
        &psi_star,
        psi_star_m4.as_ref(),
        n_probe,
        w_start,
        sr,
        is_stereo,
    );
    let (gl, _) = regularize_metric_gram_28(&gl_raw);
    let gr = gr_raw.map(|g| regularize_metric_gram_28(&g).0);
    Ok((gl, gr))
}

/// Seeds `model.strips[0].w_ro_head[0..8]` via `\tilde{G}_0`-whitened `PiSSA-DoRA` magnitude-direction
/// partitioning and sequential unexplained residual-subspace novelty `1.5-Entmax` across off-pivot
/// stationary stems and settled outer V-fold sweep windows (`ADR-0030`, `REQ-1.6`).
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

    // Build ReferencePivot's regularized audio metric Gram `\tilde{G}_0 = G_0 + 1e-2 * max_diag * I`.
    let (gl_raw, gr_raw) = build_reference_pivot_gram_28_dual(
        star,
        &psi_star,
        psi_star_m4.as_ref().map(|(p, _, _)| p),
        n_probe,
        w_start,
        sr,
        is_stereo,
    );
    let Ok(whitener) = MetricWhitener::build(&gl_raw, gr_raw.as_deref(), is_stereo) else {
        return Ok(report);
    };

    let (obs, max_r2) = collect_off_pivot_ridge_displacements(
        model,
        stems,
        star_idx,
        &psi_star,
        psi_star_m4.as_ref(),
        (&fwd_star.out_l, &fwd_star.out_r),
        eval_lite_cfg,
        n_probe,
        w_start,
        is_stereo,
        ridge_rel,
        star_e_target,
    )?;
    report.accepted_stems = obs.len();
    report.max_r2 = max_r2;

    let raw_tuples: Vec<([f64; 28], [f64; 28], f64, f64)> = obs
        .iter()
        .map(|o| (o.dw_l, o.dw_r, o.explained_r2, o.audibility))
        .collect();
    report.empirical_heads = assemble_pissa_dora_heads(
        &mut model.strips[0],
        &whitener,
        &raw_tuples,
        SVD_MAX_EMPIRICAL_HEADS,
    );
    Ok(report)
}

#[cfg(test)]
mod tests {
    use dnam_vm::bin::DNBN_FLAG_STEREO_OUT;

    use crate::linalg::cholesky::symv_uplo_u;
    use crate::solver::afars::attention::symmetric_jacobi_eigen_sorted;
    use crate::solver::afars::stem::SweepWindowSlice;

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

        // Exercise G_0-whitened PiSSA-DoRA seeding across stereo dual-mode off-center + V-fold stems.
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
        let mut u_far = [0.0_f32; 16];
        u_far[0] = 1.0;
        let sweep_wins = [SweepWindowSlice {
            start_frame: 0,
            end_frame: n,
            switch_opts: [0; 16],
            u_norm: u_far,
            weight: 1.0,
        }];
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
                is_sweep: true,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: u_far,
                dry_l: &dry_l,
                dry_r: &dry_r,
                target_l: &y_off.out_l,
                target_r: &y_off.out_r,
                sweep_windows: &sweep_wins,
                freeze_hold_window: None,
            },
        ];
        let rep = seed_strip0_w_ro_head_from_off_center_svd(
            &mut model, &stems, 0, &cfg, 64, true, 1.0e-6,
        )
        .unwrap();
        assert_eq!(
            rep.accepted_stems, 1,
            "outer V-fold window must be accepted"
        );
        assert!(rep.empirical_heads >= 1 && rep.max_r2 > 0.5);
        assert_eq!(model.strips[0].w_ro_head[0], model.strips[0].w_ro_lr);

        let (gl, gr_opt) =
            compute_strip0_regularized_metric_gram(&model, &stems[0], &cfg, 64, true).unwrap();
        let gr = gr_opt.as_deref().unwrap_or(&gl);
        let mut g7 = vec![0.0_f64; 49];
        for i in 0..7 {
            let gl_bi = symv_uplo_u(28, &gl, &model.strips[0].w_ro_head[1 + i][0]);
            let gr_bi = symv_uplo_u(28, gr, &model.strips[0].w_ro_head[1 + i][1]);
            for j in 0..7 {
                g7[i * 7 + j] = model.strips[0].w_ro_head[1 + j][0]
                    .iter()
                    .zip(&gl_bi)
                    .map(|(&a, &b)| a * b)
                    .sum::<f64>()
                    + model.strips[0].w_ro_head[1 + j][1]
                        .iter()
                        .zip(&gr_bi)
                        .map(|(&a, &b)| a * b)
                        .sum::<f64>();
            }
        }
        let eig = symmetric_jacobi_eigen_sorted(&g7, 7);
        let cond = eig[0].0 / eig[6].0.max(1.0e-18);
        assert!(
            cond <= 1.05,
            "stereo PiSSA-DoRA kappa expected ~1.0, got {cond:.4}"
        );
    }
}
