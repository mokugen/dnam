//! Stationary and continuous `3 kHz` `MODE_A_SWEEP` trajectory `"GRAS"` Gauss-Newton summary
//! capture (`ADR-0023`, `ADR-0030`, `REQ-5.3`, `ref[container.proj.stat-uplo-u]`,
//! `ref[train.resume.two-tier-execution]`).

use dnam_vm::control::bus::dispatch::control_stride_for_rate;
use dnam_vm::control::gra::{GRA_MAX_M, GRA_MAX_XI, GRA_OUT_DELTA_DIM};

use crate::error::TrainError;
use crate::perceptual::loss::{
    UattLossConfig, UattLossEvaluator, UattLossWeights, build_dry_guide_signal,
};
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::model::SonaV5ModelF64;
use crate::wide_gram::uplo_u_index;

use super::super::GraParamsF64;
use super::super::forward_bwd::{
    GraStaticTapeF64, eval_gra_static_forward_f64, fill_xi_from_controls_f64,
};
use super::super::trajectory::{
    eval_v5_gra_3khz_trajectory_uatt_and_grads, eval_v5_gra_stationary_uatt_and_grads,
};
use super::{
    GRAS_FLAG_ENABLED, GRAS_FLAG_MODE_A_SWEEP, GRAS_FLAG_STAR_CENTER, GRAS_UPLO_U_81_LEN,
    GrasSummaryComponents, GrasVaultSummaryWire, READOUT_DIM,
};

/// Cohesive inputs for stationary control-stem `"GRAS"` summary capture.
#[derive(Clone, Copy, Debug)]
pub struct GrasStemCaptureRequest<'a> {
    /// Zero-based `STMC` `stem_index` matching `stems_registry[*].chunk_id`.
    pub stem_index: u16,
    /// True when capturing the resting `StarCenter` reference stem (`xi === 0`).
    pub is_star_center: bool,
    /// Non-negative stem weight recorded in the `"GRAS"` header.
    pub stem_weight: f64,
    /// `32 B` SHA-256 dependency digest binding `StarCenter` core state.
    pub dependency_digest: [u8; 32],
    /// Base `StarCenter` `SONA v5.0` model (`f64`).
    pub base_model: &'a SonaV5ModelF64,
    /// Fitted unified Arena 0 `GRA(u)` hypernetwork parameters.
    pub gra: &'a GraParamsF64,
    /// Stationary physical control coordinates for this stem.
    pub phys_controls: &'a [f64],
    /// Dry Left input waveform (`1x` host rate).
    pub in_l: &'a [f64],
    /// Dry Right input waveform (`1x` host rate).
    pub in_r: &'a [f64],
    /// Target wet Left waveform (`1x` host rate, PDC-aligned).
    pub target_l: &'a [f64],
    /// Target wet Right waveform (`1x` host rate, PDC-aligned).
    pub target_r: &'a [f64],
    /// Base model evaluation configuration.
    pub base_cfg: &'a SonaV5EvalConfig,
    /// True when evaluating stereo perceptual domains.
    pub is_stereo: bool,
}

/// Cohesive inputs for trajectory-consistent `MODE_A_SWEEP` `"GRAS"` summary capture.
#[derive(Clone, Copy, Debug)]
pub struct GrasTrajectoryCaptureRequest<'a> {
    /// Zero-based `STMC` `stem_index` matching `stems_registry[*].chunk_id`.
    pub stem_index: u16,
    /// Non-negative stem weight recorded in the `"GRAS"` header.
    pub stem_weight: f64,
    /// `32 B` SHA-256 dependency digest binding `StarCenter` core state.
    pub dependency_digest: [u8; 32],
    /// Base `StarCenter` `SONA v5.0` model (`f64`).
    pub base_model: &'a SonaV5ModelF64,
    /// Fitted unified Arena 0 `GRA(u)` hypernetwork parameters.
    pub gra: &'a GraParamsF64,
    /// Per-tick (`3 kHz` `K_ctrl` cadence) physical control vectors along the causal sweep.
    pub sweep_phys_ticks: &'a [Vec<f64>],
    /// Dry Left input waveform (`1x` host rate, causal from frame `0`).
    pub in_l: &'a [f64],
    /// Dry Right input waveform (`1x` host rate, causal from frame `0`).
    pub in_r: &'a [f64],
    /// Target wet Left waveform (`1x` host rate, causal from frame `0`, PDC-aligned).
    pub target_l: &'a [f64],
    /// Target wet Right waveform (`1x` host rate, causal from frame `0`, PDC-aligned).
    pub target_r: &'a [f64],
    /// Base model evaluation configuration.
    pub base_cfg: &'a SonaV5EvalConfig,
    /// Snap microchunk `0` directly to tick `0` (`true` for causal `MODE_A_SWEEP` captures).
    pub snap_initial_tick: bool,
    /// True when evaluating stereo perceptual domains.
    pub is_stereo: bool,
}

pub(super) fn extract_readout_phi(tape: &GraStaticTapeF64) -> [f64; READOUT_DIM] {
    let mut phi = [0.0_f64; READOUT_DIM];
    phi[..15].copy_from_slice(&tape.probs[1..GRA_MAX_M]);
    phi[15..READOUT_DIM].copy_from_slice(&tape.y_rat[..GRA_MAX_M]);
    phi
}

fn spectral_sub_weights(base_w: &UattLossWeights) -> UattLossWeights {
    UattLossWeights {
        w_ltas_erb: base_w.w_ltas_erb,
        w_rba: base_w.w_rba,
        w_harm_fine: base_w.w_harm_fine,
        w_dyn_env: 0.0,
        w_env_ot: 0.0,
        w_mod_am: 0.0,
        w_fm_spin: 0.0,
        w_skew_5view: 0.0,
        w_bispectrum: 0.0,
        w_stereo: 0.0,
        w_phase_lock: 0.0,
        w_oob: 0.0,
        w_tf_sinkhorn: 0.0,
        w_mse: 0.0,
    }
}

fn dynamics_sub_weights(base_w: &UattLossWeights) -> UattLossWeights {
    UattLossWeights {
        w_ltas_erb: 0.0,
        w_rba: 0.0,
        w_harm_fine: 0.0,
        w_dyn_env: base_w.w_dyn_env,
        w_env_ot: base_w.w_env_ot,
        w_mod_am: base_w.w_mod_am,
        w_fm_spin: base_w.w_fm_spin,
        w_skew_5view: base_w.w_skew_5view,
        w_bispectrum: base_w.w_bispectrum,
        w_stereo: base_w.w_stereo,
        w_phase_lock: base_w.w_phase_lock,
        w_oob: base_w.w_oob,
        w_tf_sinkhorn: 0.0,
        w_mse: 0.0,
    }
}

fn add_outer_uplo_u(h: &mut [f64; GRAS_UPLO_U_81_LEN], v: &[f64; GRA_OUT_DELTA_DIM], scale: f64) {
    for j in 0..GRA_OUT_DELTA_DIM {
        let vj = v[j] * scale;
        if vj == 0.0 {
            continue;
        }
        let base = (j * (j + 1)) / 2;
        for (i, &vi) in v.iter().enumerate().take(j + 1) {
            h[base + i] += vi * vj;
        }
    }
}

fn add_diag_conditioning_floor(h: &mut [f64; GRAS_UPLO_U_81_LEN], grad: &[f64; GRA_OUT_DELTA_DIM]) {
    // Physical ctrl_latch targets are scaled in octaves / normalized units (1.0 = 6.02 dB on
    // gain/drive slots), so O(1) octave trust curvature + 4|g_i| keeps single-step zero-WAV
    // Newton updates well inside the quadratic UATT basin across all 81 coupled targets.
    for (i, &gi) in grad.iter().enumerate() {
        let diag_idx = uplo_u_index(i, i);
        h[diag_idx] += 2.0 + 4.0 * gi.abs();
    }
}

#[inline]
fn gn_loss_norm_scale(sub_loss: f64, weight: f64) -> f64 {
    // For L(y) = 0.5 * (y - y*)^T H (y - y*), g g^T / (2 L) recovers the exact rank-1
    // Gauss-Newton Hessian along g with true [Loss / octave^2] scaling.
    (weight / (2.0 * sub_loss.max(1.0e-4))).sqrt()
}

fn select_max_leverage_anchor_and_alphas(
    gra: &GraParamsF64,
    xi_ticks: &[[f64; GRA_MAX_XI]],
    tick_targets: &[[f64; GRA_OUT_DELTA_DIM]],
    adj_ticks: &[[f64; GRA_OUT_DELTA_DIM]],
) -> (usize, [f64; GRA_OUT_DELTA_DIM], Vec<f64>) {
    let mut phis = Vec::with_capacity(xi_ticks.len());
    let mut best_idx = 0_usize;
    let mut best_score = -1.0_f64;
    let mut best_norm_sq = 0.0_f64;
    let mut best_y_ref = [0.0_f64; GRA_OUT_DELTA_DIM];
    for (idx, xi) in xi_ticks.iter().enumerate() {
        let (tape, y_hat) = eval_gra_static_forward_f64(gra, xi);
        let phi = extract_readout_phi(&tape);
        let norm_sq: f64 = phi.iter().map(|&v| v * v).sum();
        let y_vec = tick_targets.get(idx).unwrap_or(&y_hat);
        let y_sq: f64 = y_vec.iter().map(|&v| v * v).sum();
        let g_sq: f64 = adj_ticks
            .get(idx)
            .map_or(0.0, |g| g.iter().map(|&v| v * v).sum());
        let score = norm_sq * (y_sq + g_sq + 1.0e-6);
        if score >= best_score {
            best_score = score;
            best_norm_sq = norm_sq;
            best_idx = idx;
            best_y_ref = y_hat;
        }
        phis.push(phi);
    }
    let phi_star = phis[best_idx];
    let fallback = 1.0 / (xi_ticks.len().max(1) as f64);
    let alphas = phis
        .iter()
        .map(|phi_t| {
            if best_norm_sq > 1.0e-18 {
                let dot: f64 = phi_t
                    .iter()
                    .zip(phi_star.iter())
                    .map(|(&a, &b)| a * b)
                    .sum();
                dot / best_norm_sq
            } else {
                fallback
            }
        })
        .collect();
    (best_idx, best_y_ref, alphas)
}

fn project_tick_adjoints_81(
    adj_ticks: &[[f64; GRA_OUT_DELTA_DIM]],
    alphas: &[f64],
) -> [f64; GRA_OUT_DELTA_DIM] {
    let mut out = [0.0_f64; GRA_OUT_DELTA_DIM];
    for (g_t, &alpha) in adj_ticks.iter().zip(alphas.iter()) {
        if alpha == 0.0 {
            continue;
        }
        for (dst, &gt) in out.iter_mut().zip(g_t.iter()) {
            *dst += alpha * gt;
        }
    }
    out
}

/// Captures a validated `64 B`-aligned [`GrasVaultSummaryWire`] for one stationary control stem
/// from a cohesive [`GrasStemCaptureRequest`] (`ref[container.proj.stat-uplo-u]`).
pub fn capture_gras_vault_summary(
    req: &GrasStemCaptureRequest<'_>,
) -> Result<Box<GrasVaultSummaryWire>, TrainError> {
    let n = req
        .in_l
        .len()
        .min(req.in_r.len())
        .min(req.target_l.len())
        .min(req.target_r.len());
    let dl = &req.in_l[..n];
    let dr = &req.in_r[..n];
    let tl = &req.target_l[..n];
    let tr = &req.target_r[..n];
    let dry_guide = build_dry_guide_signal(dl, dr, dl == dr);
    let mut uatt = UattLossEvaluator::new(
        &dry_guide,
        tl,
        tr,
        UattLossConfig {
            sample_rate_hz: req.base_cfg.sample_rate_hz,
            is_stereo: req.is_stereo,
            ..UattLossConfig::default()
        },
    )?;

    let (xi, xi_dim) = if req.is_star_center {
        ([0.0; GRA_MAX_XI], req.gra.xi_dim)
    } else {
        fill_xi_from_controls_f64(&req.base_model.controls, req.phys_controls)
    };

    let base_w = UattLossWeights::default();
    let full = eval_v5_gra_stationary_uatt_and_grads(
        req.base_model,
        req.gra,
        &xi,
        dl,
        dr,
        req.base_cfg,
        &mut uatt,
        &base_w,
    )?;

    let mut hess_uplo = [0.0_f64; GRAS_UPLO_U_81_LEN];
    add_outer_uplo_u(
        &mut hess_uplo,
        &full.adj_gra_81,
        gn_loss_norm_scale(full.loss.total, 1.0),
    );

    let spec_w = spectral_sub_weights(&base_w);
    let spec = eval_v5_gra_stationary_uatt_and_grads(
        req.base_model,
        req.gra,
        &xi,
        dl,
        dr,
        req.base_cfg,
        &mut uatt,
        &spec_w,
    )?;
    add_outer_uplo_u(
        &mut hess_uplo,
        &spec.adj_gra_81,
        gn_loss_norm_scale(spec.loss.total, 0.5),
    );

    let dyn_w = dynamics_sub_weights(&base_w);
    let dyn_out = eval_v5_gra_stationary_uatt_and_grads(
        req.base_model,
        req.gra,
        &xi,
        dl,
        dr,
        req.base_cfg,
        &mut uatt,
        &dyn_w,
    )?;
    add_outer_uplo_u(
        &mut hess_uplo,
        &dyn_out.adj_gra_81,
        gn_loss_norm_scale(dyn_out.loss.total, 0.5),
    );
    add_diag_conditioning_floor(&mut hess_uplo, &full.adj_gra_81);

    let mut flags = GRAS_FLAG_ENABLED;
    if req.is_star_center {
        flags |= GRAS_FLAG_STAR_CENTER;
    }
    GrasVaultSummaryWire::from_spec(&GrasSummaryComponents {
        stem_index: req.stem_index,
        flags,
        xi_dim,
        stem_weight: req.stem_weight,
        base_loss: full.loss.total,
        dependency_digest: req.dependency_digest,
        xi_64: &xi,
        y_ref_81: &full.gra_81,
        grad_81: &full.adj_gra_81,
        hess_uplo_u: &hess_uplo,
        curvature_rank: 3,
    })
}

/// Positional wrapper around [`capture_gras_vault_summary`] preserved for existing stationary callers.
#[allow(clippy::too_many_arguments)]
pub fn capture_gras_vault_summary_for_stem(
    stem_index: u16,
    is_star_center: bool,
    stem_weight: f64,
    dependency_digest: [u8; 32],
    base_model: &SonaV5ModelF64,
    gra: &GraParamsF64,
    phys_controls: &[f64],
    in_l: &[f64],
    in_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    base_cfg: &SonaV5EvalConfig,
    is_stereo: bool,
) -> Result<Box<GrasVaultSummaryWire>, TrainError> {
    capture_gras_vault_summary(&GrasStemCaptureRequest {
        stem_index,
        is_star_center,
        stem_weight,
        dependency_digest,
        base_model,
        gra,
        phys_controls,
        in_l,
        in_r,
        target_l,
        target_r,
        base_cfg,
        is_stereo,
    })
}

/// Captures a trajectory-consistent `64 B`-aligned [`GrasVaultSummaryWire`] (`GRAS_FLAG_MODE_A_SWEEP`)
/// for a continuous `3 kHz` `MODE_A_SWEEP` stem (`REQ-5.3`, `ref[train.resume.two-tier-execution]`).
///
/// Selects the active-excursion non-nullspace anchor tick
/// $t^* = \arg\max_t \|\boldsymbol{\phi}(\boldsymbol{\xi}_t)\|_2^2 (\|\mathbf{y}_t\|_2^2 + \|\mathbf{g}_t\|_2^2 + 10^{-6})$
/// along the causal `3 kHz` control trajectory, pulls back exact per-tick `8-Domain UATT` adjoints
/// through `ctrl_latch`, projects directional derivatives onto $\boldsymbol{\phi}(\boldsymbol{\xi}_{t^*})$
/// via $\alpha_t = (\boldsymbol{\phi}_t^\top \boldsymbol{\phi}_{t^*}) / \|\boldsymbol{\phi}_{t^*}\|_2^2$ so
/// symmetric `[-1, +1]` sweeps accumulate constructively without opposite-endpoint cancellation,
/// and assembles strictly PSD `uplo='U'` Gauss-Newton curvature from sub-trajectory segments plus
/// spectral and dynamics sub-group pullbacks.
pub fn capture_gras_vault_summary_for_trajectory(
    req: &GrasTrajectoryCaptureRequest<'_>,
) -> Result<Box<GrasVaultSummaryWire>, TrainError> {
    let n = req
        .in_l
        .len()
        .min(req.in_r.len())
        .min(req.target_l.len())
        .min(req.target_r.len());
    if req.sweep_phys_ticks.is_empty() || n == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "capture_gras_vault_summary_for_trajectory",
            expected: 1,
            actual: 0,
        });
    }
    let dl = &req.in_l[..n];
    let dr = &req.in_r[..n];
    let tl = &req.target_l[..n];
    let tr = &req.target_r[..n];
    let tick_stride = (control_stride_for_rate(req.base_cfg.sample_rate_hz as f32) as usize).max(4);
    let needed_ticks = n.div_ceil(tick_stride).max(1);
    let active_tick_count = needed_ticks.min(req.sweep_phys_ticks.len());

    let mut xi_ticks = Vec::with_capacity(active_tick_count);
    let mut xi_dim = req.gra.xi_dim;
    for u_t in &req.sweep_phys_ticks[..active_tick_count] {
        let (xi_t, dim) = fill_xi_from_controls_f64(&req.base_model.controls, u_t);
        xi_dim = dim;
        xi_ticks.push(xi_t);
    }

    let dry_guide = build_dry_guide_signal(dl, dr, dl == dr);
    let mut uatt = UattLossEvaluator::new(
        &dry_guide,
        tl,
        tr,
        UattLossConfig {
            sample_rate_hz: req.base_cfg.sample_rate_hz,
            is_stereo: req.is_stereo,
            ..UattLossConfig::default()
        },
    )?;

    let base_w = UattLossWeights::default();
    let full = eval_v5_gra_3khz_trajectory_uatt_and_grads(
        req.base_model,
        req.gra,
        &xi_ticks,
        dl,
        dr,
        req.base_cfg,
        req.snap_initial_tick,
        &mut uatt,
        &base_w,
    )?;
    let (anchor_idx, y_ref_81, alphas) = select_max_leverage_anchor_and_alphas(
        req.gra,
        &xi_ticks,
        &full.tick_targets,
        &full.adj_ticks,
    );
    let xi_star = xi_ticks[anchor_idx];
    let eff_len = full.adj_ticks.len().min(alphas.len());
    let g_full_eff = project_tick_adjoints_81(&full.adj_ticks[..eff_len], &alphas[..eff_len]);

    let mut hess_uplo = [0.0_f64; GRAS_UPLO_U_81_LEN];
    let num_segs = eff_len.clamp(1, 8);
    let seg_scale = gn_loss_norm_scale(full.loss.total, num_segs as f64);
    for seg in 0..num_segs {
        let s_start = (seg * eff_len) / num_segs;
        let s_end = ((seg + 1) * eff_len) / num_segs;
        if s_end > s_start {
            let g_seg =
                project_tick_adjoints_81(&full.adj_ticks[s_start..s_end], &alphas[s_start..s_end]);
            add_outer_uplo_u(&mut hess_uplo, &g_seg, seg_scale);
        }
    }

    let spec_w = spectral_sub_weights(&base_w);
    let spec = eval_v5_gra_3khz_trajectory_uatt_and_grads(
        req.base_model,
        req.gra,
        &xi_ticks,
        dl,
        dr,
        req.base_cfg,
        req.snap_initial_tick,
        &mut uatt,
        &spec_w,
    )?;
    let g_spec_eff = project_tick_adjoints_81(&spec.adj_ticks[..eff_len], &alphas[..eff_len]);
    add_outer_uplo_u(
        &mut hess_uplo,
        &g_spec_eff,
        gn_loss_norm_scale(spec.loss.total, 0.5),
    );

    let dyn_w = dynamics_sub_weights(&base_w);
    let dyn_out = eval_v5_gra_3khz_trajectory_uatt_and_grads(
        req.base_model,
        req.gra,
        &xi_ticks,
        dl,
        dr,
        req.base_cfg,
        req.snap_initial_tick,
        &mut uatt,
        &dyn_w,
    )?;
    let g_dyn_eff = project_tick_adjoints_81(&dyn_out.adj_ticks[..eff_len], &alphas[..eff_len]);
    add_outer_uplo_u(
        &mut hess_uplo,
        &g_dyn_eff,
        gn_loss_norm_scale(dyn_out.loss.total, 0.5),
    );
    add_diag_conditioning_floor(&mut hess_uplo, &g_full_eff);

    let flags = GRAS_FLAG_ENABLED | GRAS_FLAG_MODE_A_SWEEP;
    GrasVaultSummaryWire::from_spec(&GrasSummaryComponents {
        stem_index: req.stem_index,
        flags,
        xi_dim,
        stem_weight: req.stem_weight,
        base_loss: full.loss.total,
        dependency_digest: req.dependency_digest,
        xi_64: &xi_star,
        y_ref_81: &y_ref_81,
        grad_81: &g_full_eff,
        hess_uplo_u: &hess_uplo,
        curvature_rank: (num_segs + 2) as u8,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;
    use dnam_vm::bin::ControlClampDescriptorWire;
    use dnam_vm::control::descriptor::compute_scale_offset_norm;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::F32;

    use crate::control::gra_bibo::GraBiboProjectionBounds;
    use crate::solver::gra::trajectory::eval_v5_gra_3khz_trajectory_forward;

    use super::super::{GrasResolveConfig, resolve_gra_from_vault_gras_zero_wav};
    use super::*;

    fn make_range_desc(min: f32, max: f32, def: f32) -> ControlClampDescriptorWire {
        let (scale, offset) = compute_scale_offset_norm(min, max);
        let mut w = ControlClampDescriptorWire::new_zeroed();
        w.ctrl_kind = 0;
        w.lobatto_degree = 3;
        w.default_val = F32::new(def);
        w.safe_min_base = F32::new(min);
        w.safe_max_base = F32::new(max);
        w.scale_norm = F32::new(scale);
        w.offset_norm = F32::new(offset);
        w.anchor_nodes_norm = [F32::new(0.0), F32::new(-1.0), F32::new(1.0)];
        w
    }

    #[test]
    fn test_trajectory_gras_capture_avoids_star_nullspace_and_improves_sweep_zero_wav() {
        let sr = 48_000.0;
        let n = 1_024_usize;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.32 * (TAU * 220.0 * t).sin() + 0.22 * (TAU * 910.0 * t).cos()
            })
            .collect();

        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 1;
        model.controls = vec![make_range_desc(-1.0, 1.0, 0.0)];
        model.strips[0].w_in_mid = [0.6, 0.5, 0.4, 0.3];
        for c in 0..4 {
            model.strips[0].stages_s[c].drive = [1.2; 4];
            model.strips[0].stages_s[c].lin_mix = [0.35; 4];
        }
        model.strips[0].w_ro_lr[0][12] = 0.7;
        model.strips[0].w_ro_lr[1][12] = 0.7;

        let init_gra = GraParamsF64::identity_conditioned(3);
        let mut oracle_gra = init_gra.clone();
        // Oracle maps positive control excursion to higher output level (slot 31) and drive (slots 2..6).
        for k in 0..16 {
            oracle_gra.mat.w_rat_direct[31][k] = 0.45 * oracle_gra.mat.w_in[k][0];
            oracle_gra.mat.w_rat_direct[32][k] = 0.45 * oracle_gra.mat.w_in[k][0];
            for c in 0..4 {
                oracle_gra.mat.w_rat_direct[2 + c][k] = 0.55 * oracle_gra.mat.w_in[k][0];
            }
        }
        oracle_gra.enforce_anchor_invariant();

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            allow_mono_4lane: true,
            ..SonaV5EvalConfig::default()
        };

        // Symmetric [-1, +1] linear Mode A sweep whose temporal midpoint is u = 0.0 (StarCenter!).
        let n_ticks = n.div_ceil(16);
        let sweep_phys_ticks: Vec<Vec<f64>> = (0..n_ticks)
            .map(|tk| {
                let alpha = (tk as f64) / ((n_ticks - 1).max(1) as f64);
                vec![-1.0 + 2.0 * alpha]
            })
            .collect();
        let xi_ticks: Vec<[f64; GRA_MAX_XI]> = sweep_phys_ticks
            .iter()
            .map(|u| fill_xi_from_controls_f64(&model.controls, u).0)
            .collect();
        let (target_l, target_r) = eval_v5_gra_3khz_trajectory_forward(
            &model,
            &oracle_gra,
            &xi_ticks,
            &dry,
            &dry,
            &eval_cfg,
            true,
        )
        .unwrap();

        // Empty trajectory must fail closed cleanly.
        assert!(
            capture_gras_vault_summary_for_trajectory(&GrasTrajectoryCaptureRequest {
                stem_index: 1,
                stem_weight: 1.0,
                dependency_digest: [0x33; 32],
                base_model: &model,
                gra: &init_gra,
                sweep_phys_ticks: &[],
                in_l: &dry,
                in_r: &dry,
                target_l: &target_l,
                target_r: &target_r,
                base_cfg: &eval_cfg,
                snap_initial_tick: true,
                is_stereo: false,
            })
            .is_err()
        );

        let traj_gras = capture_gras_vault_summary_for_trajectory(&GrasTrajectoryCaptureRequest {
            stem_index: 1,
            stem_weight: 1.0,
            dependency_digest: [0x33; 32],
            base_model: &model,
            gra: &init_gra,
            sweep_phys_ticks: &sweep_phys_ticks,
            in_l: &dry,
            in_r: &dry,
            target_l: &target_l,
            target_r: &target_r,
            base_cfg: &eval_cfg,
            snap_initial_tick: true,
            is_stereo: false,
        })
        .unwrap();

        assert_ne!(traj_gras.flags.get() & GRAS_FLAG_MODE_A_SWEEP, 0);
        let xi_norm_sq: f64 = traj_gras.xi_64.iter().map(|v| v.get().powi(2)).sum();
        assert!(
            xi_norm_sq > 0.5,
            "anchor xi_64 must avoid StarCenter nullspace: norm_sq={xi_norm_sq}"
        );
        let grad_norm_sq: f64 = traj_gras.grad_81.iter().map(|v| v.get().powi(2)).sum();
        assert!(
            grad_norm_sq > 1.0e-6,
            "projected trajectory gradient must not cancel across symmetric [-1,+1] sweep"
        );

        // Zero-WAV re-solve from the trajectory GRAS summary must strictly lower the true 3 kHz trajectory loss!
        let init_wire = init_gra.to_wire().unwrap();
        let bounds = GraBiboProjectionBounds::from_v5_model(&model);
        let resolved = resolve_gra_from_vault_gras_zero_wav(
            &init_wire,
            &[traj_gras.as_ref()],
            None,
            &bounds,
            Some(&model.controls),
            &GrasResolveConfig::default(),
        )
        .unwrap();
        assert!(resolved.bibo_report.vm_audit_safe);
        assert!(resolved.final_surrogate < resolved.initial_surrogate);

        let dry_guide = build_dry_guide_signal(&dry, &dry, true);
        let mut uatt = UattLossEvaluator::new(
            &dry_guide,
            &target_l,
            &target_r,
            UattLossConfig {
                sample_rate_hz: sr,
                is_stereo: false,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let (ol_init, or_init) = eval_v5_gra_3khz_trajectory_forward(
            &model, &init_gra, &xi_ticks, &dry, &dry, &eval_cfg, true,
        )
        .unwrap();
        let (ol_res, or_res) = eval_v5_gra_3khz_trajectory_forward(
            &model,
            &resolved.gra,
            &xi_ticks,
            &dry,
            &dry,
            &eval_cfg,
            true,
        )
        .unwrap();
        let loss_init = uatt
            .eval_and_adjoint(&ol_init, &or_init, &UattLossWeights::default(), None, None)
            .unwrap()
            .total;
        let loss_res = uatt
            .eval_and_adjoint(&ol_res, &or_res, &UattLossWeights::default(), None, None)
            .unwrap()
            .total;
        assert!(
            loss_res < loss_init,
            "zero-WAV re-solve from trajectory GRAS must reduce true 3 kHz sweep UATT loss: init={loss_init:.6} -> res={loss_res:.6}"
        );
    }
}
