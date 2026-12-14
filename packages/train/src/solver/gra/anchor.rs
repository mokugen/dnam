//! Audio-only max-divergence anchor stem selection, `UATT(y_s, y_star)` per-stem divergence
//! weighting (`REQ-1.6`, `REQ-1.9`), `STMC` `MODE_A_SWEEP` knot decoding, `NW-PANAMA` `54-D`
//! bridge, and Anchor Co-Training (`Strip 0` + unified Arena 0 `D = 16` `GRA(u)` on
//! `{StarCenter} U K_anchor` prior to locking `Arena 0` and running constructive `[2, 4, 8]`
//! strip boosting; `ADR-0030`, `ref[train.pipeline.control-projection-fit]`).

use dnam_kernels::{SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP, SONA_V5_STAGES_L};
use dnam_vm::Tier;
use dnam_vm::bin::ControlBusV5Wire;
use dnam_vm::control::bus::dispatch::control_stride_for_rate;
use dnam_vm::control::gra::{
    GRA_MAX_XI, GRA_OFF_G_STRIP, GRA_OFF_Z_STAGE, GRA_OUT_DELTA_DIM, GRA_Z_HEAD_DIM,
};

use crate::control::gra_bibo::{GraBiboProjectionBounds, GraBiboProjectionReport};
use crate::control::panama::{PANAMA_TARGET_DIM, PanamaSampleRow};
use crate::error::TrainError;
use crate::linalg::adamw::{AdamWConfig, AdamWState, cosine_lr_with_warmup};
use crate::perceptual::loss::{
    UattLossConfig, UattLossEvaluator, UattLossWeights, build_dry_guide_signal,
};
use crate::perceptual::uatt::{UattEvaluator, UattThresholds, UattTierSummary};
use crate::runner::parallel::{ParallelRunnerConfig, deterministic_map_ordered};
use crate::solver::booster::{snap_tier_to_exact_wire, zero_init_additive_tier};
use crate::solver::eval::{SonaV5EvalConfig, SonaV5EvalGrads};
use crate::solver::model::{SONA_V5_STRIPS_ULTRA, SonaV5ModelF64, SonaV5StripF64};

use super::forward_bwd::fill_xi_from_controls_f64;
use super::packing::{
    pack_gra_static_grads, pack_gra_static_params, pack_strip_ctrl_grads, pack_strip_ctrl_params,
    pack_strip0_core_grads, pack_strip0_core_params, scale_add_gra_grads,
    scale_add_strip_ctrl_grads, scale_add_strip_grads, unpack_gra_static_params,
    unpack_strip_ctrl_params, unpack_strip0_core_params,
};
use super::row_mask::{GraRowPartitionMask, preserve_full_rank_strip0_latent_basis};
use super::trajectory::{
    eval_v5_gra_3khz_trajectory_uatt_and_grads, eval_v5_gra_stationary_uatt_and_grads,
};
use super::{GraGradsF64, GraParamsF64, StripCtrlGradsF64};

/// Minimum audio-only anchor stems selected when enough off-center stems are available.
pub const ANCHOR_CO_TRAIN_MIN_K: usize = 6;
/// Maximum audio-only anchor stems selected during Anchor Co-Training (`6..=8` per `ADR-0030`).
pub const ANCHOR_CO_TRAIN_MAX_K: usize = 8;
/// Base domain floor $\pi_{d,\mathrm{base}} = 0.02$ in audio-only `UATT` stem weighting.
pub const STEM_DIV_WEIGHT_BASE: f64 = 0.02;
/// Divergence gain $\kappa_{\mathrm{div}} = 0.35$ in audio-only `UATT` stem weighting.
pub const STEM_DIV_WEIGHT_KAPPA: f64 = 0.35;

/// One training stem (stationary or `MODE_A_SWEEP`) supplied to Anchor Co-Training and Pass 4 `GRA`.
#[derive(Clone, Debug)]
pub struct GraControlStem<'a> {
    /// Deterministic stem identifier (for `NW-PANAMA` sorting and `"GRAS"` attribution).
    pub stem_id: &'a str,
    /// True iff this stem is the `StarCenter` reference stem (`s = 0`, `xi === 0`).
    pub is_star_center: bool,
    /// True iff this stem is a continuous `MODE_A_SWEEP` trajectory stem.
    pub is_sweep: bool,
    /// Aligned dry Left excitation (`1x` host rate).
    pub dry_l: &'a [f64],
    /// Aligned dry Right excitation (`1x` host rate).
    pub dry_r: &'a [f64],
    /// Aligned wet target Left response (`1x` host rate).
    pub target_l: &'a [f64],
    /// Aligned wet target Right response (`1x` host rate).
    pub target_r: &'a [f64],
    /// Stationary physical control vector (one entry per `model.controls`).
    pub phys_controls: &'a [f64],
    /// Optional per-`3 kHz`-tick physical control vectors for `MODE_A_SWEEP` stems.
    pub sweep_phys_ticks: Option<&'a [Vec<f64>]>,
    /// Non-negative stem weight (`1.0` default; `0.0` disables stem without deleting it).
    pub stem_weight: f64,
}

/// Decodes `M_c >= 2` ordered control knots into uniform per-`3 kHz`-tick physical control vectors
/// matching `ref[container.proj.stmc-capsule]` (continuous linear interpolation for `ctrl_kind == 0`,
/// midpoint piecewise-constant step for discrete switches `ctrl_kind == 1`).
#[must_use]
pub fn decode_sweep_knots_to_3khz_ticks(
    knots: &[Vec<f64>],
    ctrl_kinds: &[u8],
    n_frames: usize,
    sample_rate_hz: f64,
) -> Vec<Vec<f64>> {
    let stride = (control_stride_for_rate(sample_rate_hz as f32) as usize).max(4);
    let n_ticks = n_frames.div_ceil(stride).max(1);
    if knots.is_empty() {
        return vec![vec![0.0; ctrl_kinds.len()]; n_ticks];
    }
    if knots.len() == 1 {
        return vec![knots[0].clone(); n_ticks];
    }
    let m = knots.len();
    let p = knots[0].len();
    let n_active_m1 = n_frames.saturating_sub(1).max(1);
    let mut ticks = Vec::with_capacity(n_ticks);
    for tk in 0..n_ticks {
        let frame = (tk * stride).min(n_active_m1);
        let mut j = 0_usize;
        for cand in 0..(m - 1) {
            let t_next = ((cand + 1) * n_active_m1) / (m - 1);
            if frame >= t_next {
                j = cand + 1;
            } else {
                break;
            }
        }
        let mut row = vec![0.0_f64; p];
        if j >= m - 1 {
            row.copy_from_slice(&knots[m - 1]);
        } else {
            let t_j = (j * n_active_m1) / (m - 1);
            let t_j1 = ((j + 1) * n_active_m1) / (m - 1);
            let mid = (t_j + t_j1) / 2;
            let span = t_j1.saturating_sub(t_j).max(1) as f64;
            let alpha = ((frame.saturating_sub(t_j)) as f64 / span).clamp(0.0, 1.0);
            for c in 0..p {
                let kind = ctrl_kinds.get(c).copied().unwrap_or(0);
                if kind == 1 {
                    row[c] = if frame < mid {
                        knots[j][c]
                    } else {
                        knots[j + 1][c]
                    };
                } else {
                    row[c] = knots[j][c] + alpha * (knots[j + 1][c] - knots[j][c]);
                }
            }
        }
        ticks.push(row);
    }
    ticks
}

/// Computes strictly audio-only `UATT(y_s, y_star)` divergence weights across all 8 UATT domains
/// (`REQ-1.6`, `REQ-1.9`, zero control-name heuristics, `w_mse == 0.0`).
#[must_use]
pub fn compute_audio_only_stem_uatt_weights(
    star_l: &[f64],
    star_r: &[f64],
    stem_l: &[f64],
    stem_r: &[f64],
    sr: f64,
    is_stereo: bool,
) -> UattLossWeights {
    let n = star_l
        .len()
        .min(star_r.len())
        .min(stem_l.len())
        .min(stem_r.len());
    let base = UattLossWeights::default();
    if n < 256 {
        return base;
    }
    let dry_guide = build_dry_guide_signal(&star_l[..n], &star_r[..n], !is_stereo);
    let Ok(eval) = UattEvaluator::new(&dry_guide, &star_l[..n], &star_r[..n], sr, 0.0, is_stereo)
    else {
        return base;
    };
    let Ok(div) = eval.evaluate(Tier::Ultra, &stem_l[..n], &stem_r[..n], false) else {
        return base;
    };
    let scale_dom = |ratio: f64| -> f64 {
        let r = if ratio.is_finite() {
            ratio.clamp(0.0, 8.0)
        } else {
            0.0
        };
        STEM_DIV_WEIGHT_BASE + STEM_DIV_WEIGHT_KAPPA * r
    };
    let th = UattThresholds::for_tier(Tier::Ultra);
    let d = &div.domains;
    let w_erb = scale_dom(d.tone_ltas_db / th.ltas_max_db.max(1.0e-6));
    let w_harm = scale_dom(d.harm_fine_db / th.harm_fine_db.max(1.0e-6));
    let w_dyn = scale_dom(d.dyn_env_db / th.dyn_env_db.max(1.0e-6));
    let w_mod = scale_dom(d.am_slow_db / th.am_mod_db.max(1.0e-6));
    let w_skew = scale_dom(d.skew_amp_err / th.skew_amp_err.max(1.0e-6));
    let w_ster = if is_stereo {
        scale_dom(d.stereo_ic_err / th.ic_err.max(1.0e-6))
    } else {
        0.0
    };
    let w_phase = scale_dom((d.phase_lock_db - th.phase_lock_db).max(0.0) / 10.0);
    let sum = (w_erb + w_harm + w_dyn + w_mod + w_skew + w_ster + w_phase).max(1.0e-12);
    let norm = 7.0 / sum;

    UattLossWeights {
        w_ltas_erb: base.w_ltas_erb * w_erb * norm,
        w_rba: base.w_rba * w_erb * norm,
        w_harm_fine: base.w_harm_fine * w_harm * norm,
        w_dyn_env: base.w_dyn_env * w_dyn * norm,
        w_env_ot: base.w_env_ot * w_dyn * norm,
        w_mod_am: base.w_mod_am * w_mod * norm,
        w_fm_spin: base.w_fm_spin * w_mod * norm,
        w_skew_5view: base.w_skew_5view * w_skew * norm,
        w_bispectrum: base.w_bispectrum * w_skew * norm,
        w_stereo: base.w_stereo * w_ster * norm,
        w_phase_lock: base.w_phase_lock * w_phase * norm,
        w_oob: base.w_oob,
        w_tf_sinkhorn: base.w_tf_sinkhorn,
        w_mse: 0.0,
    }
}

/// Deterministically selects `K_anchor` (`6..=8`) max-divergence off-center stems purely from
/// audio waveform/spectral divergence relative to `StarCenter` + farthest-point control diversity
/// (`REQ-1.6`, `REQ-1.9`, zero control-name heuristics).
#[must_use]
pub fn select_max_divergence_anchor_stems(
    stems: &[GraControlStem<'_>],
    descriptors: &[dnam_vm::bin::ControlClampDescriptorWire],
    k_target: usize,
) -> Vec<usize> {
    let k_want = k_target.clamp(1, ANCHOR_CO_TRAIN_MAX_K);
    let star_idx = stems.iter().position(|s| s.is_star_center);
    let mut candidates: Vec<(usize, f64, [f64; GRA_MAX_XI])> = Vec::new();

    for (idx, stem) in stems.iter().enumerate() {
        if stem.is_star_center || stem.stem_weight <= 0.0 {
            continue;
        }
        let (xi, _) = if let Some(ticks) = stem.sweep_phys_ticks {
            if let Some(mid) = ticks.get(ticks.len() / 2) {
                fill_xi_from_controls_f64(descriptors, mid)
            } else {
                ([0.0; GRA_MAX_XI], 0)
            }
        } else {
            fill_xi_from_controls_f64(descriptors, stem.phys_controls)
        };
        let audio_div = if let Some(si) = star_idx {
            let st = &stems[si];
            let n = stem
                .target_l
                .len()
                .min(st.target_l.len())
                .min(stem.target_r.len())
                .min(st.target_r.len());
            if n == 0 {
                0.0
            } else {
                let mut diff_sq = 0.0_f64;
                let mut ref_sq = 1.0e-12_f64;
                for i in 0..n {
                    let dl = stem.target_l[i] - st.target_l[i];
                    let dr = stem.target_r[i] - st.target_r[i];
                    diff_sq += dl * dl + dr * dr;
                    ref_sq += st.target_l[i] * st.target_l[i] + st.target_r[i] * st.target_r[i];
                }
                (diff_sq / ref_sq).sqrt()
            }
        } else {
            xi.iter().map(|v| v * v).sum::<f64>().sqrt()
        };
        candidates.push((idx, audio_div, xi));
    }

    if candidates.len() <= k_want {
        return candidates.into_iter().map(|(i, _, _)| i).collect();
    }

    let mut selected: Vec<(usize, [f64; GRA_MAX_XI])> = Vec::with_capacity(k_want);
    let mut used = vec![false; candidates.len()];
    let first_pos = (0..candidates.len())
        .max_by(|&a, &b| {
            candidates[a]
                .1
                .total_cmp(&candidates[b].1)
                .then_with(|| candidates[b].0.cmp(&candidates[a].0))
        })
        .unwrap_or(0);
    used[first_pos] = true;
    selected.push((candidates[first_pos].0, candidates[first_pos].2));

    while selected.len() < k_want {
        let mut best_pos = None;
        let mut best_score = -1.0_f64;
        for (pos, &(_, div, ref xi)) in candidates.iter().enumerate() {
            if used[pos] {
                continue;
            }
            let mut min_d2 = f64::INFINITY;
            for (_, s_xi) in &selected {
                let mut d2 = 0.0;
                for c in 0..GRA_MAX_XI {
                    let df = xi[c] - s_xi[c];
                    d2 += df * df;
                }
                min_d2 = min_d2.min(d2);
            }
            let score = (div + 1.0e-3) * (min_d2.sqrt() + 0.1);
            if score > best_score {
                best_score = score;
                best_pos = Some(pos);
            }
        }
        if let Some(pos) = best_pos {
            used[pos] = true;
            selected.push((candidates[pos].0, candidates[pos].2));
        } else {
            break;
        }
    }

    let mut out: Vec<usize> = selected.into_iter().map(|(i, _)| i).collect();
    out.sort_unstable();
    out
}

/// Seeds zero `Strip` modulation weights (`z_stage_*` and `W_ro_head`) with well-conditioned
/// non-zero basis sensitivities so `z_stage == 0, z_head == 0` stays `0-ULP` at `StarCenter`
/// while escaping the `(0, 0)` bilinear saddle point immediately at step `0`.
pub fn seed_strip_ctrl_modulation_basis(strip: &mut SonaV5StripF64) {
    let any_z = strip
        .z_stage_l_g
        .iter()
        .flatten()
        .chain(strip.z_stage_l_k.iter().flatten())
        .chain(strip.z_stage_s_drive.iter().flatten())
        .chain(strip.z_stage_d_bias.iter().flatten())
        .any(|&v| v.abs() > 1.0e-9);
    if !any_z {
        for st in 0..SONA_V5_STAGES_L {
            for l in 0..4 {
                strip.z_stage_l_g[st][l] = 0.5;
                strip.z_stage_l_k[st][l] = 0.25;
            }
        }
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            for l in 0..4 {
                strip.z_stage_s_drive[c][l] = 0.5;
                strip.z_stage_d_bias[c][l] = 0.125;
            }
        }
    }
    let any_head = strip
        .w_ro_head
        .iter()
        .flatten()
        .flatten()
        .any(|&v| v.abs() > 1.0e-9);
    if !any_head {
        let max_base_ro = strip
            .w_ro_lr
            .iter()
            .flatten()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let head_seed = if max_base_ro > 1.0e-6 {
            (1.5 * max_base_ro).clamp(1.0e-2, 0.25)
        } else {
            0.25
        };
        for k in 0..GRA_Z_HEAD_DIM {
            // Partition all 28 features into 8 disjoint orthogonal head blocks:
            // heads 0..4 cover L_2 + L_4 (4 * 4 = 16 features), heads 4..8 cover L_5 (4 * 3 = 12 features).
            let (f_start, f_len) = if k < 4 {
                (k * 4, 4)
            } else {
                (16 + (k - 4) * 3, 3)
            };
            for offset in 0..f_len {
                let f = f_start + offset;
                if f < SONA_V5_FEATURES_PER_STRIP {
                    strip.w_ro_head[k][0][f] = head_seed;
                    strip.w_ro_head[k][1][f] = head_seed;
                }
            }
        }
    }
}

/// Converts solved per-stem `81`-D `GRA` target vectors into `54-D` [`PanamaSampleRow`] records
/// (`0..32` `stage_targets`, `32..38` `g_strip[0..6]`, `38..54` `z_stage[0..16]`) for
/// `54-D NW-PANAMA` active corner recommendation (`ref[train.audit.report.prescription]`).
#[must_use]
pub fn build_panama_rows_from_gra_81(
    stems: &[GraControlStem<'_>],
    per_stem_gra_81: &[[f64; GRA_OUT_DELTA_DIM]],
) -> Vec<PanamaSampleRow> {
    let mut rows = Vec::with_capacity(stems.len().min(per_stem_gra_81.len()));
    for (stem, g81) in stems.iter().zip(per_stem_gra_81.iter()) {
        if stem.stem_weight <= 0.0 || stem.phys_controls.is_empty() {
            continue;
        }
        let mut t54 = [0.0_f64; PANAMA_TARGET_DIM];
        t54[0..32].copy_from_slice(&g81[0..32]);
        t54[32..38].copy_from_slice(&g81[GRA_OFF_G_STRIP..GRA_OFF_G_STRIP + 6]);
        t54[38..54].copy_from_slice(&g81[GRA_OFF_Z_STAGE..GRA_OFF_Z_STAGE + 16]);
        rows.push(PanamaSampleRow {
            stem_id: stem.stem_id.to_owned(),
            window_idx: 0,
            control_values: stem.phys_controls.to_vec(),
            stage_targets: t54,
        });
    }
    rows
}

/// Configuration for the Anchor Co-Training stage (`Strip 0` + unified Arena 0 `D = 16` `GRA(u)`
/// jointly optimized on `{StarCenter} U K_anchor` before locking `Arena 0`).
#[derive(Clone, Copy, Debug)]
pub struct AnchorCoTrainConfig {
    /// Host `1x` sample rate in Hz (`48_000.0` canonical).
    pub sample_rate_hz: f64,
    /// Core oversampling factor (`2` = direct `HB31_LIVE` `2x`; `1` = `1x` bypass).
    pub oversample_factor: u16,
    /// Stereo output mode (`false` enables `1 -> 1` mono fast path).
    pub is_stereo: bool,
    /// Number of max-divergence off-center anchor stems (`6..=8`, clamped to available stems).
    pub k_anchor: usize,
    /// Joint AdamW co-training iterations over `{StarCenter} U K_anchor`.
    pub steps: usize,
    /// Peak learning rate for `Strip 0` and `GRA` parameters (`2.5e-2` default).
    pub lr: f64,
    /// Decoupled weight decay (`1e-4` default).
    pub weight_decay: f64,
    /// Relative loss weight assigned to `StarCenter` (`1.5` default so `StarCenter` stays anchored).
    pub star_center_weight: f64,
    /// Deterministic multi-core parallel runner configuration (`0-ULP` `1`-vs-`N`-thread).
    pub parallel: ParallelRunnerConfig,
}

impl Default for AnchorCoTrainConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000.0,
            oversample_factor: 2,
            is_stereo: true,
            k_anchor: ANCHOR_CO_TRAIN_MIN_K,
            steps: 24,
            lr: 2.5e-2,
            weight_decay: 1.0e-4,
            star_center_weight: 1.5,
            parallel: ParallelRunnerConfig::default(),
        }
    }
}

/// Output of [`run_anchor_co_training`].
#[derive(Clone, Debug)]
pub struct AnchorCoTrainResult {
    /// Updated wire-snapped `Arena 0` (`Strip 0` + `ControlBusV5Wire`) model ready for locked
    /// constructive `[2, 4, 8]` strip boosting (`Arena 1..3` remain zero-initialized).
    pub model: SonaV5ModelF64,
    /// Co-trained double-precision `GRA` parameters (`V_0 == 0` locked, BIBO-projected).
    pub gra: GraParamsF64,
    /// Serialized `Arena 0` `ControlBusV5Wire`.
    pub control_bus_wire: ControlBusV5Wire,
    /// Selected stem indices (`{StarCenter} U K_anchor`) in canonical ascending order.
    pub selected_stem_indices: Vec<usize>,
    /// Final `O(P + M)` `81`-row convex-hull BIBO projection report (`vm_audit_safe == true`).
    pub bibo_report: GraBiboProjectionReport,
    /// Initial weighted `8-Domain UATT` loss across `{StarCenter} U K_anchor`.
    pub initial_loss: f64,
    /// Final weighted `8-Domain UATT` loss across `{StarCenter} U K_anchor`.
    pub final_loss: f64,
    /// Wire-evaluated `Lite` `8-Domain UATT` summary on `StarCenter` after `Arena 0` wire-snap.
    pub star_center_lite_summary: Option<UattTierSummary>,
}

/// Runs Anchor Co-Training jointly optimizing `Strip 0` (`Arena 0` base strip + `z_stage_*` +
/// `W_ro_head`) AND unified Arena 0 `D = 16` `GRA(u)` on `{StarCenter} U K_anchor` (`6..=8`
/// max-divergence off-center stems) prior to locking `Arena 0` and running constructive `[2, 4, 8]`
/// strip boosting (`ADR-0030`, `ref[train.pipeline.control-projection-fit]`).
pub fn run_anchor_co_training(
    initial_model: &SonaV5ModelF64,
    stems: &[GraControlStem<'_>],
    cfg: &AnchorCoTrainConfig,
) -> Result<AnchorCoTrainResult, TrainError> {
    if stems.is_empty() {
        return Err(TrainError::InvalidDimensions {
            context: "run_anchor_co_training: stems",
            expected: 1,
            actual: 0,
        });
    }
    let mut model = initial_model.clone();
    for t in [Tier::Full, Tier::Pro, Tier::Ultra] {
        zero_init_additive_tier(&mut model, t);
    }
    seed_strip_ctrl_modulation_basis(&mut model.strips[0]);

    let (_, xi_dim) = fill_xi_from_controls_f64(&model.controls, &[]);
    let mut gra = if (model.control_bus.flags & dnam_vm::bin::CTRL_BUS_V5_FLAG_ACTIVE) != 0 {
        GraParamsF64::from_wire(&model.control_bus)?
    } else {
        GraParamsF64::identity_conditioned(xi_dim)
    };
    gra.xi_dim = xi_dim;
    gra.active = xi_dim > 0;
    gra.has_rat_direct = true;
    gra.enforce_anchor_invariant();

    let star_idx = stems.iter().position(|s| s.is_star_center);
    let mut selected = Vec::new();
    if let Some(si) = star_idx {
        selected.push(si);
    }
    let off_anchors = select_max_divergence_anchor_stems(stems, &model.controls, cfg.k_anchor);
    selected.extend(off_anchors);
    selected.sort_unstable();
    selected.dedup();

    let bounds = GraBiboProjectionBounds::from_v5_model(&model);
    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: cfg.sample_rate_hz,
        oversample_factor: cfg.oversample_factor,
        allow_mono_4lane: !cfg.is_stereo,
        ..SonaV5EvalConfig::default()
    };

    let star_ref = star_idx.map(|i| &stems[i]);
    let mut stem_xis: Vec<[f64; GRA_MAX_XI]> = Vec::with_capacity(selected.len());
    let mut stem_sweep_xis: Vec<Option<Vec<[f64; GRA_MAX_XI]>>> =
        Vec::with_capacity(selected.len());
    let mut stem_weights_uatt: Vec<UattLossWeights> = Vec::with_capacity(selected.len());
    let mut stem_scalars: Vec<f64> = Vec::with_capacity(selected.len());

    for &idx in &selected {
        let s = &stems[idx];
        let (xi, _) = if s.is_star_center {
            ([0.0; GRA_MAX_XI], xi_dim)
        } else {
            fill_xi_from_controls_f64(&model.controls, s.phys_controls)
        };
        let sweep_opt = s.sweep_phys_ticks.map(|ticks| {
            ticks
                .iter()
                .map(|u_t| fill_xi_from_controls_f64(&model.controls, u_t).0)
                .collect::<Vec<_>>()
        });
        let lw = if s.is_star_center {
            UattLossWeights::default()
        } else if let Some(sr_stem) = star_ref {
            compute_audio_only_stem_uatt_weights(
                sr_stem.target_l,
                sr_stem.target_r,
                s.target_l,
                s.target_r,
                cfg.sample_rate_hz,
                cfg.is_stereo,
            )
        } else {
            UattLossWeights::default()
        };
        let sc = if s.is_star_center {
            s.stem_weight * cfg.star_center_weight
        } else {
            s.stem_weight
        };
        stem_xis.push(xi);
        stem_sweep_xis.push(sweep_opt);
        stem_weights_uatt.push(lw);
        stem_scalars.push(sc);
    }

    let mut theta = Vec::new();
    pack_strip0_core_params(&model.strips[0], &mut theta);
    pack_strip_ctrl_params(&model.strips[0], &mut theta);
    pack_gra_static_params(&gra, &mut theta);

    let mut adam = AdamWState::new(theta.len());
    let total_steps = cfg.steps.max(1);
    let adam_cfg = AdamWConfig {
        beta1: 0.9,
        beta2: 0.99,
        eps: 1.0e-8,
        lr_max: cfg.lr,
        lr_min: cfg.lr * 0.1,
        warmup_steps: (total_steps / 8).min(3),
        weight_decay: cfg.weight_decay,
        grad_clip_norm: 10.0,
    };

    let mut initial_loss = f64::INFINITY;
    let mut best_loss = f64::INFINITY;
    let mut best_model = model.clone();
    let mut best_gra = gra.clone();
    let mut grad_buf = Vec::with_capacity(theta.len());

    for step in 0..total_steps {
        let per_stem = deterministic_map_ordered(selected.len(), cfg.parallel, |local_i| {
            let s = &stems[selected[local_i]];
            let n = s
                .dry_l
                .len()
                .min(s.dry_r.len())
                .min(s.target_l.len())
                .min(s.target_r.len());
            let dl = &s.dry_l[..n];
            let dr = &s.dry_r[..n];
            let tl = &s.target_l[..n];
            let tr = &s.target_r[..n];
            let dry_guide = build_dry_guide_signal(dl, dr, dl == dr);
            let mut uatt = UattLossEvaluator::new(
                &dry_guide,
                tl,
                tr,
                UattLossConfig {
                    sample_rate_hz: cfg.sample_rate_hz,
                    is_stereo: cfg.is_stereo,
                    ..UattLossConfig::default()
                },
            )?;
            let lw = &stem_weights_uatt[local_i];
            if s.is_sweep
                && let Some(ref xi_ticks) = stem_sweep_xis[local_i]
            {
                let out = eval_v5_gra_3khz_trajectory_uatt_and_grads(
                    &model, &gra, xi_ticks, dl, dr, &eval_cfg, true, &mut uatt, lw,
                )?;
                Ok((
                    out.loss.total,
                    out.gra_grads,
                    out.base_model_grads,
                    out.strip_ctrl_grads,
                ))
            } else {
                let out = eval_v5_gra_stationary_uatt_and_grads(
                    &model,
                    &gra,
                    &stem_xis[local_i],
                    dl,
                    dr,
                    &eval_cfg,
                    &mut uatt,
                    lw,
                )?;
                Ok((
                    out.loss.total,
                    out.gra_grads,
                    out.base_model_grads,
                    out.strip_ctrl_grads,
                ))
            }
        })?;

        let mut total_loss = 0.0_f64;
        let mut total_w = 0.0_f64;
        let mut agg_gra = GraGradsF64::zero();
        let mut agg_base = SonaV5EvalGrads::zero();
        let mut agg_ctrl = Box::new([StripCtrlGradsF64::zero(); SONA_V5_STRIPS_ULTRA]);

        for (local_i, (loss_i, gg, bg, scg)) in per_stem.into_iter().enumerate() {
            let w = stem_scalars[local_i];
            if w <= 0.0 {
                continue;
            }
            total_loss += w * loss_i;
            total_w += w;
            scale_add_gra_grads(&mut agg_gra, &gg, w);
            scale_add_strip_grads(&mut agg_base.strips[0], &bg.strips[0], w);
            scale_add_strip_ctrl_grads(&mut agg_ctrl[0], &scg[0], w);
        }
        let inv_w = if total_w > 0.0 { 1.0 / total_w } else { 1.0 };
        let mean_loss = total_loss * inv_w;
        if step == 0 {
            initial_loss = mean_loss;
        }
        if mean_loss < best_loss {
            best_loss = mean_loss;
            best_model = model.clone();
            best_gra = gra.clone();
        }
        if step + 1 == total_steps {
            break;
        }

        grad_buf.clear();
        pack_strip0_core_grads(&agg_base.strips[0], &mut grad_buf);
        pack_strip_ctrl_grads(&agg_ctrl[0], &mut grad_buf);
        pack_gra_static_grads(&agg_gra, gra.xi_dim, gra.has_rat_direct, &mut grad_buf);
        for g in &mut grad_buf {
            *g = if g.is_finite() { *g * inv_w } else { 0.0 };
        }
        let lr_t = cosine_lr_with_warmup(step, total_steps, &adam_cfg);
        adam.step_u(&mut theta, &mut grad_buf, lr_t, &adam_cfg, None);

        let mut cursor = 0_usize;
        unpack_strip0_core_params(&mut model.strips[0], &theta, &mut cursor);
        unpack_strip_ctrl_params(&mut model.strips[0], &theta, &mut cursor);
        unpack_gra_static_params(&mut gra, &theta, &mut cursor);
        let _ = gra.project_bibo_in_place(&bounds, Some(&model.controls));

        theta.clear();
        pack_strip0_core_params(&model.strips[0], &mut theta);
        pack_strip_ctrl_params(&model.strips[0], &mut theta);
        pack_gra_static_params(&gra, &mut theta);
    }

    let lite_row_mask = GraRowPartitionMask::for_tier(Tier::Lite);
    let mut final_model = best_model;
    preserve_full_rank_strip0_latent_basis(&mut final_model.strips[0]);
    let mut final_gra = best_gra;
    lite_row_mask.restore_frozen_params(&mut final_gra, &GraParamsF64::zeros(xi_dim));
    let bibo_report = final_gra.project_bibo_in_place(&bounds, Some(&final_model.controls));
    let mut wire = final_gra.to_wire()?;
    let wire_snap = wire;
    lite_row_mask.restore_frozen_wire(&mut wire, &wire_snap);
    *final_model.control_bus = wire;
    for t in [Tier::Full, Tier::Pro, Tier::Ultra] {
        zero_init_additive_tier(&mut final_model, t);
    }
    snap_tier_to_exact_wire(&mut final_model, Tier::Lite)?;

    let star_center_lite_summary = if let Some(si) = star_idx {
        let st = &stems[si];
        let n = st
            .dry_l
            .len()
            .min(st.dry_r.len())
            .min(st.target_l.len())
            .min(st.target_r.len());
        let dry_guide =
            build_dry_guide_signal(&st.dry_l[..n], &st.dry_r[..n], st.dry_l == st.dry_r);
        let eval = UattEvaluator::new(
            &dry_guide,
            &st.target_l[..n],
            &st.target_r[..n],
            cfg.sample_rate_hz,
            0.0,
            cfg.is_stereo,
        )?;
        let fwd = crate::solver::eval::eval_v5_model_forward(
            &final_model,
            &st.dry_l[..n],
            &st.dry_r[..n],
            &eval_cfg,
        )?;
        Some(eval.evaluate(Tier::Lite, &fwd.out_l, &fwd.out_r, false)?)
    } else {
        None
    };

    Ok(AnchorCoTrainResult {
        model: final_model,
        gra: final_gra,
        control_bus_wire: wire,
        selected_stem_indices: selected,
        bibo_report,
        initial_loss,
        final_loss: best_loss,
        star_center_lite_summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_seed_strip_ctrl_modulation_basis_scales_with_readout_gauge() {
        let mut unprojected = SonaV5StripF64::identity();
        seed_strip_ctrl_modulation_basis(&mut unprojected);
        assert_eq!(unprojected.w_ro_head[0][0][0], 0.25);

        let mut high_gain_strip = SonaV5StripF64::identity();
        high_gain_strip.w_ro_lr[0][1] = -0.044;
        high_gain_strip.w_ro_lr[1][1] = -0.044;
        seed_strip_ctrl_modulation_basis(&mut high_gain_strip);
        assert!(
            (high_gain_strip.w_ro_head[0][0][0] - 0.066).abs() < 1.0e-12,
            "expected gauge-covariant head seed 0.066, got {}",
            high_gain_strip.w_ro_head[0][0][0]
        );

        let mut moderate_strip = SonaV5StripF64::identity();
        moderate_strip.w_ro_lr[0][0] = 0.18;
        seed_strip_ctrl_modulation_basis(&mut moderate_strip);
        assert_eq!(moderate_strip.w_ro_head[0][0][0], 0.25);
    }
}
