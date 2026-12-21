//! Matrix-Free `< 0.8 ms`, `<= 260 KiB` Coherence-Blended Perceptual `GNvpro` readout solver
//! (`ADR-0030`, `ref[train.pipeline.nested-varpro-schur]`).
//!
//! Solves unlocked `[W_ro,t, G_di]` readouts directly under the non-quadratic composite perceptual
//! objective `L_UATT(y_{<t} + Psi_free * alpha)` across both coherent (`gamma_phase^2 > 0.15`) and
//! phase-incoherent (`gamma_phase^2 <= 0.15`) targets without materializing `58.8 MiB` per-cell
//! `C_{b,z}` matrices:
//!
//! ```text
//! (w_phase(gamma_phase^2) * G_ERB + J_E^T W_RBA J_E + lambda_TR * diag(G_ERB + eps_0 I)) * d_alpha
//!     = -Psi_free^T grad_y L_UATT
//! ```

mod je_matrix;

use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT};

use crate::error::TrainError;
use crate::linalg::cholesky::{factorize_uplo_u_cholesky_exact_no_ridge, solve_factorized_uplo_u};
use crate::perceptual::loss::{UattLossEvaluator, UattLossWeights};
use crate::perceptual::rba::RBA_CELLS;
use crate::perceptual::uatt::UattEvaluator;
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::model::SonaV5ModelF64;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::basis::{
    SONA_V5_G_DI_COL, SonaV5BasisMatrix, pack_model_readout_weights,
    unpack_readout_weights_into_model,
};
use super::fast_proj::{PreweightedVarProContext, weight_basis_columns};
use je_matrix::{
    FreeBasisSpectra, assemble_matrix_free_je, break_incoherent_zero_symmetry,
    build_free_erb_gram_uplo_u, compute_rba_gn_cell_weights,
};

/// Canonical maximum damped GGN steps per `GNvpro` readout refresh (`2`).
pub const GNVPRO_MAX_STEPS: usize = 2;

/// Coherence ceiling below which deterministic max-band-correlation symmetry breaking activates
/// on zero-initialized `Lite` readouts (`0.15`).
pub const GNVPRO_SYMMETRY_BREAK_GAMMA_MAX: f64 = 0.15;

/// Strict upper memory bound (`260 KiB`) on the matrix-free `J_E in R^{144 x D_free}` buffer.
pub const GNVPRO_MAX_JE_BYTES: usize = 260 * 1024;

const GNVPRO_TR_LADDER: [f64; 5] = [1.0e-3, 1.0e-2, 1.0e-1, 1.0, 10.0];

const _: () = assert!(
    GNVPRO_MAX_STEPS == 2
        && GNVPRO_SYMMETRY_BREAK_GAMMA_MAX == 0.15
        && RBA_CELLS * 226 * core::mem::size_of::<f64>() <= GNVPRO_MAX_JE_BYTES
);

/// Configuration for [`project_readout_perceptual_gn_vpro`].
#[derive(Clone, Copy, Debug)]
pub struct GnVproConfig {
    /// Empirical phase coherence $\gamma_{\text{phase}}^2$ (`<= 0.15` disables `G_ERB` phase term).
    pub mean_gamma_phase_sq: f64,
    /// First unlocked basis column (`0` on `Lite`, `tier_basis_dim(prev)` on `Full..Ultra`).
    pub unlock_from_col: usize,
    /// Lock direct-dry `G_di` (`col = 28`) strictly to `0.0`.
    pub lock_g_di_zero: bool,
    /// Maximum damped Generalized Gauss–Newton steps (`1..=2`, default `2`).
    pub max_steps: usize,
}

impl Default for GnVproConfig {
    fn default() -> Self {
        Self {
            mean_gamma_phase_sq: 0.95,
            unlock_from_col: 0,
            lock_g_di_zero: false,
            max_steps: GNVPRO_MAX_STEPS,
        }
    }
}

/// Diagnostic summary returned by [`project_readout_perceptual_gn_vpro`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GnVproResult {
    /// `true` if updated readouts strictly improved perceptual `UATT` loss (and `UattScore` when provided).
    pub accepted: bool,
    /// Number of accepted damped GGN steps (`0..=2`).
    pub steps_taken: usize,
    /// `true` if deterministic max-band-correlation column symmetry breaking fired on `Lite`.
    pub symmetry_broken: bool,
    /// Initial perceptual `UATT` loss before `GNvpro`.
    pub initial_uatt_loss: f64,
    /// Final perceptual `UATT` loss after `GNvpro` (never worse than `initial_uatt_loss`).
    pub final_uatt_loss: f64,
    /// Matrix-free `J_E` buffer footprint in bytes (`144 * D_free * 8 <= 260 KiB`).
    pub je_bytes: usize,
}

/// Projects unlocked `[W_ro,t, G_di]` readouts directly under the composite perceptual `UATT`
/// objective via `<= 2` matrix-free damped Generalized Gauss–Newton (`GNvpro`) steps (`< 0.8 ms`,
/// `<= 260 KiB`, `0` strip passes), committing strictly on perceptual improvement.
#[allow(clippy::too_many_arguments)]
pub fn project_readout_perceptual_gn_vpro(
    model: &mut SonaV5ModelF64,
    psi: &SonaV5BasisMatrix,
    vp_ctx: &PreweightedVarProContext,
    loss_eval: &mut UattLossEvaluator,
    weights: &UattLossWeights,
    eval_cfg: &SonaV5EvalConfig,
    cfg: &GnVproConfig,
    uatt_gate: Option<&UattEvaluator>,
) -> Result<GnVproResult, TrainError> {
    let n = psi.num_frames.min(loss_eval.total_len());
    let warmup = loss_eval.warmup().min(n);
    let dim = psi.dim;
    let start_col = cfg.unlock_from_col.min(dim);
    let free_dim = dim - start_col;
    let je_bytes = RBA_CELLS * free_dim * core::mem::size_of::<f64>();
    if free_dim == 0 || n <= warmup + 4 {
        return Ok(GnVproResult {
            accepted: false,
            steps_taken: 0,
            symmetry_broken: false,
            initial_uatt_loss: 0.0,
            final_uatt_loss: 0.0,
            je_bytes,
        });
    }

    let stereo_out = (model.header_flags & DNBN_FLAG_STEREO_OUT) != 0 && loss_eval.is_stereo();
    let single_input = (model.header_flags & DNBN_FLAG_SINGLE_INPUT) != 0;
    let is_mono_shared =
        !stereo_out && (psi.mono_4lane || single_input || psi.cols_l == psi.cols_r);
    let masked_local_col =
        (cfg.lock_g_di_zero && start_col <= SONA_V5_G_DI_COL && SONA_V5_G_DI_COL < dim)
            .then(|| SONA_V5_G_DI_COL - start_col);

    let (mut w_l, mut w_r) = pack_model_readout_weights(model, eval_cfg.tier);
    if cfg.lock_g_di_zero && SONA_V5_G_DI_COL < dim {
        w_l[SONA_V5_G_DI_COL] = 0.0;
        w_r[SONA_V5_G_DI_COL] = 0.0;
    }

    let render_lr = |wl: &[f64], wr: &[f64]| -> (Vec<f64>, Vec<f64>) {
        let (mut ol, mut or) = psi.contract_weights(wl, wr);
        if !stereo_out {
            for i in 0..n {
                let m = 0.5 * (ol[i] + or[i]);
                ol[i] = m;
                or[i] = m;
            }
        }
        (ol, or)
    };

    let (mut cur_l, mut cur_r) = render_lr(&w_l, &w_r);
    let mut gl_buf = vec![0.0_f64; n];
    let mut gr_buf = vec![0.0_f64; n];
    let mut bd_cur = loss_eval.eval_and_adjoint(
        &cur_l,
        &cur_r,
        weights,
        Some(&mut gl_buf),
        Some(&mut gr_buf),
    )?;
    let initial_uatt_loss = bd_cur.total;
    let initial_score = uatt_gate
        .and_then(|u| u.evaluate(eval_cfg.tier, &cur_l, &cur_r, false).ok())
        .map(|s| s.composite_score(stereo_out, false));

    let spectra = FreeBasisSpectra::build(
        psi,
        loss_eval.bank(),
        warmup,
        start_col,
        stereo_out,
        is_mono_shared,
    );

    // Deterministic symmetry breaker when `gamma_phase^2 <= 0.15` and `y^(0) == 0` on `Lite`.
    let mut symmetry_broken = false;
    let cur_y_e: f64 = (warmup..n)
        .map(|i| cur_l[i] * cur_l[i] + cur_r[i] * cur_r[i])
        .sum();
    if cfg.mean_gamma_phase_sq <= GNVPRO_SYMMETRY_BREAK_GAMMA_MAX
        && start_col == 0
        && cur_y_e <= 1.0e-18
        && let Some((j_l, a_l)) = break_incoherent_zero_symmetry(
            psi,
            loss_eval.bank(),
            loss_eval.cache(),
            &spectra,
            start_col,
            warmup,
            0,
            stereo_out,
            masked_local_col,
        )
    {
        w_l[start_col + j_l] = a_l;
        if stereo_out {
            if let Some((j_r, a_r)) = break_incoherent_zero_symmetry(
                psi,
                loss_eval.bank(),
                loss_eval.cache(),
                &spectra,
                start_col,
                warmup,
                1,
                stereo_out,
                masked_local_col,
            ) {
                w_r[start_col + j_r] = a_r;
            } else {
                w_r[start_col + j_l] = a_l;
            }
        } else {
            w_r[start_col + j_l] = a_l;
        }
        let (ol_sb, or_sb) = render_lr(&w_l, &w_r);
        cur_l = ol_sb;
        cur_r = or_sb;
        bd_cur = loss_eval.eval_and_adjoint(
            &cur_l,
            &cur_r,
            weights,
            Some(&mut gl_buf),
            Some(&mut gr_buf),
        )?;
        symmetry_broken = true;
    }

    let psi_w = weight_basis_columns(psi, &vp_ctx.sqrt_zone, &vp_ctx.erb_filter, warmup);
    let g_erb_l = build_free_erb_gram_uplo_u(
        &psi_w,
        start_col,
        free_dim,
        warmup,
        0,
        stereo_out,
        masked_local_col,
    );
    let g_erb_r = if stereo_out {
        build_free_erb_gram_uplo_u(
            &psi_w,
            start_col,
            free_dim,
            warmup,
            1,
            stereo_out,
            masked_local_col,
        )
    } else {
        Vec::new()
    };

    let coh_ramp = coherence_phase_weight(cfg.mean_gamma_phase_sq);
    let tgt_e_scale = (loss_eval.cache().active_rms_sq * (loss_eval.sig_len() as f64)).max(1.0e-12);
    let w_phase_eff = if coh_ramp > 0.0 && weights.w_phase_lock > 0.0 {
        (coh_ramp * weights.w_phase_lock * 2.0) / tgt_e_scale
    } else {
        0.0
    };

    let mut je = vec![0.0_f64; RBA_CELLS * free_dim];
    let mut best_wl = w_l.clone();
    let mut best_wr = w_r.clone();
    let mut best_loss = if symmetry_broken && bd_cur.total < initial_uatt_loss {
        bd_cur.total
    } else {
        initial_uatt_loss
    };
    let mut steps_taken = 0_usize;
    let max_steps = cfg.max_steps.clamp(1, GNVPRO_MAX_STEPS);
    let n_ch_pass = if stereo_out { 2_usize } else { 1_usize };

    for _step in 0..max_steps {
        let mut step_accepted = false;
        for ch in 0..n_ch_pass {
            let g_erb = if ch == 0 { &g_erb_l } else { &g_erb_r };
            let rba_w =
                compute_rba_gn_cell_weights(loss_eval.cache(), &bd_cur.rba_weights, weights);
            assemble_matrix_free_je(
                loss_eval.bank(),
                loss_eval.cache(),
                loss_eval.last_erblet_out(),
                &spectra,
                ch,
                stereo_out,
                masked_local_col,
                &mut je,
            );

            let rhs = assemble_neg_readout_grad(
                psi,
                start_col,
                free_dim,
                warmup,
                n,
                ch,
                stereo_out,
                masked_local_col,
                &gl_buf,
                &gr_buf,
            );
            let rhs_norm_sq: f64 = rhs.iter().map(|&v| v * v).sum();
            if !rhs_norm_sq.is_finite() || rhs_norm_sq <= 1.0e-24 {
                continue;
            }

            let h_base = assemble_psd_ggn_uplo_u(
                g_erb,
                &je,
                &rba_w,
                free_dim,
                w_phase_eff,
                masked_local_col,
            );
            let mut h_diag_max = 0.0_f64;
            let mut g_diag_max = 0.0_f64;
            for c in 0..free_dim {
                h_diag_max = h_diag_max.max(h_base[uplo_u_index(c, c)]);
                g_diag_max = g_diag_max.max(g_erb[uplo_u_index(c, c)]);
            }
            let tr_scale = (h_diag_max / g_diag_max.max(1.0e-18)).max(1.0e-6);
            let eps_0 = (g_diag_max * 1.0e-3).max(1.0e-8);

            for &lam_tr in &GNVPRO_TR_LADDER {
                let mut h_tr = h_base.clone();
                for c in 0..free_dim {
                    let d_idx = uplo_u_index(c, c);
                    if masked_local_col == Some(c) {
                        h_tr[d_idx] = 1.0;
                    } else {
                        let d_c = (g_erb[d_idx] + eps_0) * tr_scale;
                        h_tr[d_idx] += (lam_tr * d_c).max(1.0e-10);
                    }
                }
                let Ok(r_fac) = factorize_uplo_u_cholesky_exact_no_ridge(free_dim, &h_tr) else {
                    continue;
                };
                let Ok(delta) = solve_factorized_uplo_u(free_dim, &r_fac, &rhs) else {
                    continue;
                };
                let mut cand_wl = w_l.clone();
                let mut cand_wr = w_r.clone();
                for j in 0..free_dim {
                    if masked_local_col == Some(j) {
                        continue;
                    }
                    let dj = delta[j].clamp(-4.0, 4.0);
                    if stereo_out {
                        if ch == 0 {
                            cand_wl[start_col + j] =
                                (cand_wl[start_col + j] + dj).clamp(-16.0, 16.0);
                        } else {
                            cand_wr[start_col + j] =
                                (cand_wr[start_col + j] + dj).clamp(-16.0, 16.0);
                        }
                    } else {
                        let v = (cand_wl[start_col + j] + dj).clamp(-16.0, 16.0);
                        cand_wl[start_col + j] = v;
                        cand_wr[start_col + j] = v;
                    }
                }
                let (ol_tr, or_tr) = render_lr(&cand_wl, &cand_wr);
                let bd_tr = loss_eval.eval_and_adjoint(&ol_tr, &or_tr, weights, None, None)?;
                if bd_tr.total.is_finite() && bd_tr.total < bd_cur.total {
                    w_l = cand_wl;
                    w_r = cand_wr;
                    cur_l = ol_tr;
                    cur_r = or_tr;
                    bd_cur = loss_eval.eval_and_adjoint(
                        &cur_l,
                        &cur_r,
                        weights,
                        Some(&mut gl_buf),
                        Some(&mut gr_buf),
                    )?;
                    step_accepted = true;
                    break;
                }
            }
        }
        if step_accepted {
            steps_taken += 1;
            if bd_cur.total < best_loss {
                best_loss = bd_cur.total;
                best_wl.clone_from(&w_l);
                best_wr.clone_from(&w_r);
            }
        } else {
            break;
        }
    }

    let mut accepted = best_loss < initial_uatt_loss;
    if accepted && let (Some(uatt), Some(init_sc)) = (uatt_gate, initial_score) {
        let (ol_b, or_b) = render_lr(&best_wl, &best_wr);
        if let Ok(sum_b) = uatt.evaluate(eval_cfg.tier, &ol_b, &or_b, false) {
            let final_sc = sum_b.composite_score(stereo_out, false);
            if !final_sc.is_finite() || final_sc > init_sc {
                accepted = false;
            }
        }
    }

    if accepted {
        unpack_readout_weights_into_model(model, eval_cfg.tier, &best_wl, &best_wr, start_col);
    }

    Ok(GnVproResult {
        accepted,
        steps_taken,
        symmetry_broken,
        initial_uatt_loss,
        final_uatt_loss: if accepted {
            best_loss
        } else {
            initial_uatt_loss
        },
        je_bytes,
    })
}

/// Smoothly ramps the phase-coherent `G_ERB` weight from `0.0` at `gamma_phase^2 <= 0.15` to
/// `1.0` at `gamma_phase^2 >= 0.45`.
#[inline]
fn coherence_phase_weight(gamma_phase_sq: f64) -> f64 {
    if !gamma_phase_sq.is_finite() || gamma_phase_sq <= GNVPRO_SYMMETRY_BREAK_GAMMA_MAX {
        return 0.0;
    }
    let t = ((gamma_phase_sq - GNVPRO_SYMMETRY_BREAK_GAMMA_MAX) / 0.30).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[allow(clippy::too_many_arguments)]
fn assemble_neg_readout_grad(
    psi: &SonaV5BasisMatrix,
    start_col: usize,
    free_dim: usize,
    warmup: usize,
    n: usize,
    ch: usize,
    stereo_out: bool,
    masked_local_col: Option<usize>,
    gl_buf: &[f64],
    gr_buf: &[f64],
) -> Vec<f64> {
    let mut rhs = vec![0.0_f64; free_dim];
    for j in 0..free_dim {
        if masked_local_col == Some(j) {
            continue;
        }
        let mut dot = 0.0_f64;
        if stereo_out {
            let col = if ch == 0 {
                psi.col_l(start_col + j)
            } else {
                psi.col_r(start_col + j)
            };
            let g_ch = if ch == 0 { gl_buf } else { gr_buf };
            for i in warmup..n {
                dot += col[i] * g_ch[i];
            }
        } else {
            let cl = psi.col_l(start_col + j);
            let cr = psi.col_r(start_col + j);
            for i in warmup..n {
                let m_col = 0.5 * (cl[i] + cr[i]);
                dot += m_col * (gl_buf[i] + gr_buf[i]);
            }
        }
        rhs[j] = -dot;
    }
    rhs
}

fn assemble_psd_ggn_uplo_u(
    g_erb: &[f64],
    je: &[f64],
    rba_w: &[f64; RBA_CELLS],
    free_dim: usize,
    w_phase_eff: f64,
    masked_local_col: Option<usize>,
) -> Vec<f64> {
    let mut h_base = vec![0.0_f64; uplo_u_packed_len(free_dim)];
    for c in 0..free_dim {
        if masked_local_col == Some(c) {
            continue;
        }
        let col_off = uplo_u_index(0, c);
        for r in 0..=c {
            if masked_local_col == Some(r) {
                continue;
            }
            h_base[col_off + r] = w_phase_eff * g_erb[col_off + r];
        }
    }
    for cell in 0..RBA_CELLS {
        let wc = rba_w[cell];
        if wc <= 0.0 {
            continue;
        }
        let row = &je[cell * free_dim..(cell + 1) * free_dim];
        for c in 0..free_dim {
            let rc = row[c];
            if rc == 0.0 {
                continue;
            }
            let w_rc = wc * rc;
            let col_off = uplo_u_index(0, c);
            for r in 0..=c {
                h_base[col_off + r] += w_rc * row[r];
            }
        }
    }
    h_base
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;

    use crate::perceptual::loss::{UattLossConfig, build_dry_guide_signal};
    use crate::solver::booster::set_strip_unity_passthrough;
    use crate::solver::eval::eval_v5_model_forward;
    use crate::solver::model::StereoTrainingPairs;
    use crate::solver::varpro::{extract_v5_basis_matrix_1x, filter_basis_by_t_reflections};

    use super::*;

    #[test]
    fn test_gnvpro_wakes_incoherent_lite_and_full_monotonically_under_260kib() {
        let sr = 48_000.0;
        let n = 1_024_usize;
        let warmup = 64_usize;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let env = if i < n / 2 { 0.35 } else { 0.90 };
                env * (0.45 * (TAU * 220.0 * t).sin()
                    + 0.30 * (TAU * 910.0 * t).cos()
                    + 0.22 * (TAU * 2_850.0 * t).sin())
            })
            .collect();
        let target: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let env = if i < n / 2 { 0.35 } else { 0.90 };
                let x = env
                    * (0.45 * (TAU * 220.0 * t + 1.57).sin()
                        + 0.30 * (TAU * 910.0 * t + 1.57).cos()
                        + 0.22 * (TAU * 2_850.0 * t + 1.57).sin());
                (2.2 * x).tanh() * 0.72
            })
            .collect();
        let dry_guide = build_dry_guide_signal(&dry, &dry, true);

        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 1;
        model.header_flags = DNBN_FLAG_SINGLE_INPUT;
        set_strip_unity_passthrough(&mut model.strips[0]);
        model.strips[0].stages_s[0].drive = [2.0, 2.2, 1.8, 2.4];
        model.strips[0].stages_s[0].lin_mix = [0.15; 4];
        model.strips[0].w_ro_lr = [[0.0; 28]; 2];
        model.g_di_lr = [0.0; 2];

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            allow_mono_4lane: true,
            ..SonaV5EvalConfig::default()
        };
        let phi = extract_v5_basis_matrix_1x(&model, &dry, &dry, &eval_cfg).unwrap();
        let psi = filter_basis_by_t_reflections(&phi, &model, &eval_cfg);
        let vp_ctx = PreweightedVarProContext::build(
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &target,
                target_r: &target,
            },
            sr,
            warmup,
            1.0e-5,
            0.02,
            0,
        )
        .unwrap();
        let mut loss_eval = UattLossEvaluator::new(
            &dry_guide,
            &target,
            &target,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                is_stereo: false,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let weights = UattLossWeights {
            w_phase_lock: 0.0,
            w_ltas_erb: 1.0,
            w_rba: 0.5,
            w_dyn_env: 0.25,
            ..UattLossWeights::zero()
        };

        let uatt_eval = UattEvaluator::new(&dry_guide, &target, &target, sr, 0.0, false).unwrap();
        let res = project_readout_perceptual_gn_vpro(
            &mut model,
            &psi,
            &vp_ctx,
            &mut loss_eval,
            &weights,
            &eval_cfg,
            &GnVproConfig {
                mean_gamma_phase_sq: 0.02,
                unlock_from_col: 0,
                lock_g_di_zero: false,
                max_steps: 2,
            },
            Some(&uatt_eval),
        )
        .unwrap();
        assert!(res.symmetry_broken);
        assert!(res.accepted && res.final_uatt_loss < res.initial_uatt_loss);
        assert!(res.je_bytes <= GNVPRO_MAX_JE_BYTES);
        let w_norm: f64 = model.strips[0].w_ro_lr[0].iter().map(|&v| v * v).sum();
        assert!(
            w_norm > 1.0e-4,
            "GNvpro must wake W_ro: w_norm={w_norm:.3e}"
        );

        // `Full` (`y_{<t} != 0`) skips zero-symmetry breaking and stays monotone.
        let mut full_m = model.clone();
        set_strip_unity_passthrough(&mut full_m.strips[1]);
        full_m.strips[1].stages_s[0].drive = [2.8, 3.0, 2.5, 2.2];
        full_m.strips[1].w_ro_lr = [[0.0; 28]; 2];
        let full_cfg = SonaV5EvalConfig {
            tier: Tier::Full,
            ..eval_cfg
        };
        let phi_f = extract_v5_basis_matrix_1x(&full_m, &dry, &dry, &full_cfg).unwrap();
        let psi_f = filter_basis_by_t_reflections(&phi_f, &full_m, &full_cfg);
        let res_f = project_readout_perceptual_gn_vpro(
            &mut full_m,
            &psi_f,
            &vp_ctx,
            &mut loss_eval,
            &weights,
            &full_cfg,
            &GnVproConfig {
                mean_gamma_phase_sq: 0.02,
                unlock_from_col: 30,
                lock_g_di_zero: false,
                max_steps: 2,
            },
            Some(&uatt_eval),
        )
        .unwrap();
        assert!(!res_f.symmetry_broken);
        assert!(res_f.final_uatt_loss <= res_f.initial_uatt_loss);
        let fwd_f = eval_v5_model_forward(&full_m, &dry, &dry, &full_cfg).unwrap();
        assert!(fwd_f.out_l.iter().all(|v| v.is_finite()));
    }
}
