//! Stage 3 `< 10 ms` closed-form pullback-metric `AFARS` assembly and `< 2 ms` zero-WAV Studio
//! `"CTLC"` capsule re-solve (`ADR-0030`, `REQ-5.6`, `ref[train.pipeline.control-projection-fit]`,
//! `ref[container.proj.stat-uplo-u]`).
//!
//! Assembles `ControlBusAfarsV5Wire` (`11,968 B`) strictly in closed form:
//! - Level 0: Algebraic origin shift of `Theta_board` to declared default pose `(s_0, u_0)` so
//!   `AFARS(s_0, u_0) === 0` (`0` idle MACs) with strictly positive multiplicative bases.
//! - Level 1: Exact ANOVA switch inclusion-exclusion rows (`0-ULP` on observed switch tuples).
//! - Level 2: Disjoint 1D Möbius-warped `Padé-[1/1]` cubic Hermite splines under pullback metric
//!   `B_s` + Fritsch–Carlson slope bounds (`0-ULP` 1D knot interpolation, exact 1D separability).
//! - Level 3: Vanishing-boundary `2D`/`3D` octant cliques (`0-ULP` invariant on `L1` and 1-knob rays).
//! - Level 4: Dynamic `12`-channel Quad-LFO / inertia metadata (`LOG_INERTIA_ALPHA_3K_LUT`).
//! - Certification: `< 1.5 µs` `project_afars_wire_bibo_in_place` (`audit_afars_bibo_with_bases_f32`).

mod cliques;
pub mod de_boor;
mod joint_anova;
pub mod origin_shift;
pub mod spline_1d;
pub mod tier_slice;
pub mod z_head_kronecker;

use dnam_vm::Tier;
use dnam_vm::bin::{
    AFARS_FLAG_ACTIVE, AFARS_FLAG_LOG_INERTIA, AFARS_FLAG_QUAD_LFO, AFARS_MAX_TARGETS,
    AFARS_Z_HEAD_DIM, AfarsTargetId, CONTROL_BUS_AFARS_MAGIC, ControlBusAfarsV5Wire,
};
use dnam_vm::math::f32_to_fp16;
use zerocopy::byteorder::little_endian::{F32, U16};

use crate::control::afars_bibo::{
    AfarsBiboProjectionReport, build_afars_physical_bases_from_model,
    project_afars_wire_bibo_in_place,
};
use crate::error::TrainError;
use crate::solver::model::SonaV5ModelF64;

use super::attention::{LfoWakeObservation, pool_lfo_wake_attention};
use super::ctlc_capsule::{
    AfarsCtlcCapsuleWire, CTLC_FLAG_ENABLED, CTLC_FLAG_MODE_A_SWEEP, CTLC_FLAG_REFERENCE_PIVOT,
};
use super::homotopy::PerSettingSolveResult;
use super::homotopy::sweep_rollout::SweepDynamicSummary;
use super::stem::{AfarsControlMeta, compute_board_digest};
pub use cliques::inherit_clique_axis_pade_warps;
use cliques::{assemble_level1_switch_anova, assemble_level3_coupled_cliques};
pub use de_boor::{
    PADE_WARP_GRID_EXTENDED, PADE_WARP_MAX, PADE_WARP_MIN,
    enforce_warped_fritsch_carlson_slopes_f32, estimate_ray_curvature_density,
    eval_clamped_cubic_bspline_and_deriv, eval_hermite_segment_warped_f32,
    fit_de_boor_cubic_bspline_to_hermite, select_de_boor_free_knots,
};
pub use joint_anova::{BGS_MAX_PULLBACK_RANK, BGS_SWEEP_COUNT};
use joint_anova::{
    is_complete_star_ray_design, pack_joint_helmert_into_wire, solve_joint_helmert_anova,
};
use origin_shift::shift_board_origin_to_default_pose;
use spline_1d::assemble_level2_1d_splines;
use tier_slice::append_tier_slice_to_wire_preserving_prefix;
pub use tier_slice::{AfarsTierSliceResult, assemble_afars_tier_slice_preserving_prefix};
pub use z_head_kronecker::{
    DEFAULT_KRONECKER_PCG_SWEEPS, KRONECKER_SWEEP_BLOCK_FRAMES, KroneckerAudioBlock,
    KroneckerZHeadPolishConfig, KroneckerZHeadPolishReport, MAX_KRONECKER_BLOCK_STORAGE_BYTES,
    MAX_KRONECKER_BLOCKS, eval_wire_z_head_block_loss, extract_kronecker_audio_blocks,
    polish_afars_z_head_kronecker_from_blocks, polish_afars_z_head_kronecker_from_stems,
    writeback_afars_z_head_to_settings,
};

/// Configuration for Stage 3 closed-form pullback-metric `AFARS` assembly.
#[derive(Clone, Copy, Debug)]
pub struct AfarsAssemblyConfig {
    /// Active tier for target prefix ends and Bernstein BIBO certification (`Lite..Ultra`).
    pub tier: Tier,
    /// Require strict SHA-256 `board_digest` validation on `"CTLC"` zero-WAV re-solve (`true`).
    pub verify_board_digest: bool,
    /// Enable Level 3 vanishing-boundary `2D`/`3D` coupled cliques when residuals exceed noise floor.
    pub enable_cliques: bool,
    /// Enable algebraic origin shifting of `Theta_board` to declared default pose `(s_0, u_0)`.
    pub enable_origin_shift: bool,
}

impl Default for AfarsAssemblyConfig {
    fn default() -> Self {
        Self {
            tier: Tier::Ultra,
            verify_board_digest: true,
            enable_cliques: true,
            enable_origin_shift: true,
        }
    }
}

/// Complete output of Stage 3 closed-form `AFARS` assembly or `< 2 ms` zero-WAV `"CTLC"` re-solve.
#[derive(Clone, Debug)]
pub struct AfarsAssemblyResult {
    /// Origin-shifted `SONA v5.0` model with `wire` installed into `control_bus` (`AFARS(s_0, u_0) === 0`).
    pub model: SonaV5ModelF64,
    /// Validated, BIBO-certified `11,968 B` [`ControlBusAfarsV5Wire`].
    pub wire: Box<ControlBusAfarsV5Wire>,
    /// `< 1.5 µs` cubic-Bernstein convex-box BIBO certification & projection report.
    pub bibo_report: AfarsBiboProjectionReport,
    /// Number of enabled settings consumed in assembly.
    pub num_active_settings: usize,
    /// Number of emitted Level 1 ANOVA switch rows (`0..=9`).
    pub num_sw_rows: usize,
    /// Number of emitted Level 2 disjoint 1D curves (`0..=20`).
    pub num_curves_1d: usize,
    /// Number of emitted Level 3 vanishing-boundary cliques (`0..=4`).
    pub num_cliques: usize,
    /// Exact absorbed Level 0 origin-shift natural-coordinate deltas (`len == num_targets`) for
    /// single-pass `"CTLC"` re-centering (`Theta_board -> Theta_base`, `0` double-shift drift).
    pub absorbed_deltas: Vec<f64>,
    /// Exact absorbed Level 0 `Strip 0` `z_head[0..8]` origin-shift offsets for `"CTLC"` re-centering.
    pub absorbed_z_head: [f64; AFARS_Z_HEAD_DIM],
}

/// Internal origin-shifted per-setting view shared between direct and `"CTLC"` zero-WAV assembly.
pub(crate) struct ShiftedSettingView<'a> {
    pub(crate) is_sweep: bool,
    pub(crate) switch_opts: [u8; 16],
    pub(crate) u_norm: [f32; 16],
    pub(crate) effective_weight: f64,
    pub(crate) theta: Vec<f64>,
    pub(crate) z_head: [f64; AFARS_Z_HEAD_DIM],
    pub(crate) z_prec: [f32; AFARS_Z_HEAD_DIM],
    pub(crate) diag_prec: Vec<f64>,
    pub(crate) _marker: core::marker::PhantomData<&'a ()>,
}

impl ShiftedSettingView<'_> {
    #[inline]
    pub(crate) fn coord_precision(&self, i: usize) -> f64 {
        self.diag_prec.get(i).copied().unwrap_or(1.0e-4).max(1.0e-4)
    }
}

struct OwnedSettingInput {
    is_reference_pivot: bool,
    is_sweep: bool,
    enabled: bool,
    stem_weight: f64,
    switch_opts: [u8; 16],
    u_norm: [f32; 16],
    theta: Vec<f64>,
    z_head: [f64; AFARS_Z_HEAD_DIM],
    z_prec: [f32; AFARS_Z_HEAD_DIM],
    diag_prec: Vec<f64>,
    pullback_b_rows: Vec<Vec<f32>>,
}

fn assemble_from_owned_settings(
    board_model: &SonaV5ModelF64,
    target_ids: &[AfarsTargetId],
    raw_settings: &[OwnedSettingInput],
    meta: &AfarsControlMeta,
    sweep_summaries: &[SweepDynamicSummary],
    cfg: &AfarsAssemblyConfig,
) -> Result<AfarsAssemblyResult, TrainError> {
    let n_coords = target_ids.len().min(AFARS_MAX_TARGETS);
    let mut target_kinds = Vec::with_capacity(n_coords);
    for &tid in target_ids.iter().take(n_coords) {
        let kind = tid.decode().ok_or(TrainError::InvalidControlSpec {
            context: "afars.assemble",
            detail: "invalid AfarsTargetId in target registry",
        })?;
        target_kinds.push(kind);
    }

    let enabled_settings: Vec<&OwnedSettingInput> = raw_settings
        .iter()
        .filter(|s| s.enabled && s.stem_weight.is_finite() && s.stem_weight > 0.0)
        .collect();

    let te0 = target_ids[..n_coords]
        .iter()
        .take_while(|tid| tid.owner_tier() == 0)
        .count();
    let tier_causal_split = te0 > 0 && te0 < n_coords;
    let init_coords = if tier_causal_split { te0 } else { n_coords };

    let use_star_ray_fast_path = is_complete_star_ray_design(&enabled_settings, meta);
    let joint_sol = (!use_star_ray_fast_path).then(|| {
        solve_joint_helmert_anova(
            &enabled_settings,
            meta,
            init_coords,
            !cfg.enable_origin_shift,
        )
    });

    // Locate anchor offset `(delta_0, z_head_0)` at declared default pose `(s_0, u_0)`.
    let mut delta_0 = vec![0.0_f64; n_coords];
    let mut z_head_0 = [0.0_f64; AFARS_Z_HEAD_DIM];
    if cfg.enable_origin_shift {
        let exact_default_opt = enabled_settings.iter().copied().find(|s| {
            meta.moved_controls_from_default(&s.switch_opts, &s.u_norm)
                .is_empty()
        });
        if let Some(def_s) = exact_default_opt {
            for (i, slot) in delta_0.iter_mut().enumerate().take(n_coords) {
                *slot = def_s.theta.get(i).copied().unwrap_or(0.0);
            }
            z_head_0 = def_s.z_head;
        } else if let Some(ref jsol) = joint_sol {
            for (i, slot) in delta_0.iter_mut().enumerate().take(n_coords) {
                *slot = jsol.default_theta.get(i).copied().unwrap_or(0.0);
            }
            z_head_0 = jsol.default_z_head;
        } else if let Some(star) = enabled_settings
            .iter()
            .copied()
            .find(|s| s.is_reference_pivot)
        {
            for (i, slot) in delta_0.iter_mut().enumerate().take(n_coords) {
                *slot = star.theta.get(i).copied().unwrap_or(0.0);
            }
            z_head_0 = star.z_head;
        }
    }

    // Level 0: Algebraic origin shift of `Theta_board` to `(s_0, u_0)` (`AFARS(s_0, u_0) === 0`).
    let shift = shift_board_origin_to_default_pose(
        board_model,
        cfg.tier,
        &target_kinds,
        &delta_0,
        &z_head_0,
    );
    let mut model = shift.shifted_board;

    let shifted_views: Vec<ShiftedSettingView<'_>> = enabled_settings
        .iter()
        .map(|s| {
            let mut th = vec![0.0_f64; n_coords];
            for i in 0..n_coords {
                th[i] = s.theta.get(i).copied().unwrap_or(0.0) - shift.absorbed_deltas[i];
            }
            let mut zh = [0.0_f64; AFARS_Z_HEAD_DIM];
            for m in 0..AFARS_Z_HEAD_DIM {
                zh[m] = s.z_head[m] - shift.absorbed_z_head[m];
            }
            ShiftedSettingView {
                is_sweep: s.is_sweep,
                switch_opts: s.switch_opts,
                u_norm: s.u_norm,
                effective_weight: s.stem_weight,
                theta: th,
                z_head: zh,
                z_prec: s.z_prec,
                diag_prec: s.diag_prec.clone(),
                _marker: core::marker::PhantomData,
            }
        })
        .collect();

    let mut wire = Box::new(ControlBusAfarsV5Wire::active_empty());
    wire.hdr.magic = CONTROL_BUS_AFARS_MAGIC;
    wire.hdr.flags = AFARS_FLAG_ACTIVE | AFARS_FLAG_LOG_INERTIA;
    wire.hdr.num_targets = init_coords as u8;
    wire.hdr.switch_ctrl_mask = U16::new(meta.switch_ctrl_mask);
    wire.hdr.default_switch_opts = meta.default_switch_opts;
    for (slot, &tid) in target_ids.iter().take(init_coords).enumerate() {
        wire.target_ids[slot] = U16::new(tid.0);
    }
    wire.recompute_tier_target_ends()
        .map_err(|_| TrainError::InvalidControlSpec {
            context: "afars.assemble",
            detail: "target_ids are not monotonically tier-sorted",
        })?;

    // Level 1 & Level 2: exact star-ray decomposition when complete star rays exist (preserving
    // 0-ULP knot interpolation & 1D separability), or Joint Helmert-ANOVA for scattered designs.
    let (_init_sw_rows, _init_curves_1d) = if let Some(ref jsol) = joint_sol {
        pack_joint_helmert_into_wire(&mut wire, jsol, &shifted_views, meta, init_coords)?
    } else {
        let n_sw = assemble_level1_switch_anova(&mut wire, &shifted_views, meta, init_coords);
        let n_c = assemble_level2_1d_splines(&mut wire, &shifted_views, meta, init_coords)?;
        (n_sw, n_c)
    };

    // Level 3: Vanishing-boundary `2D`/`3D` coupled cliques (only when residual exceeds noise floor).
    let init_tier = if tier_causal_split {
        Tier::Lite
    } else {
        cfg.tier
    };
    let _init_cliques = if cfg.enable_cliques {
        assemble_level3_coupled_cliques(
            &mut wire,
            &shifted_views,
            meta,
            init_tier.index(),
            init_coords,
        )?
    } else {
        0
    };

    // Level 4: Dynamic Quad-LFO inertia & base rates via salience-gated `1.5-Entmax` pooling.
    let lfo_obs: Vec<LfoWakeObservation> = sweep_summaries
        .iter()
        .map(|s| LfoWakeObservation {
            rate_hz: s.dominant_lfo_rate_hz,
            depth_score: if s.dominant_lfo_rate_hz > 0.15 {
                if s.tau_up_sec > 1.0e-3 || s.tau_dn_sec > 1.0e-3 {
                    1.0
                } else {
                    0.5
                }
            } else {
                0.0
            },
            alpha_up_q8: s.lfo_alpha_up_q8,
            alpha_dn_q8: s.lfo_alpha_dn_q8,
        })
        .collect();
    let pooled_lfo = pool_lfo_wake_attention(&lfo_obs);
    let mut lfo_mask = 0_u8;
    for j in 0..4 {
        let mut hz = shift.lfo_rate_offset_hz[j].clamp(0.0, 16.0);
        if j == 0
            && let Some(pooled) = pooled_lfo
        {
            hz = pooled.rate_hz.clamp(0.0, 16.0) as f32;
            wire.hdr.lfo_alpha_up_q8[0] = pooled.alpha_up_q8;
            wire.hdr.lfo_alpha_dn_q8[0] = pooled.alpha_dn_q8;
        }
        wire.hdr.lfo_base_hz[j] = F32::new(hz);
        wire.hdr.lfo_skew_fp16[j] = U16::new(f32_to_fp16(shift.lfo_skew_offset[j]));
        if hz > 0.05 {
            lfo_mask |= 1_u8 << j;
        }
    }
    for c in 0..12 {
        wire.hdr.dyn_gate_base_fp16[c] = U16::new(f32_to_fp16(shift.dyn_gate_offset[c]));
    }
    if lfo_mask != 0 {
        wire.hdr.flags |= AFARS_FLAG_QUAD_LFO;
        wire.hdr.lfo_active_mask = lfo_mask;
    }

    // Certify & project via `< 1.5 µs` cubic-Bernstein convex-box BIBO verifier.
    let bases = build_afars_physical_bases_from_model(&model);
    let min_tau = if model.is_temporal_crossbar_coupled() {
        crate::control::stability::MIN_DELAY_CROSSBAR_SAMP as f32
    } else {
        crate::control::stability::MIN_DELAY_STANDALONE_SAMP as f32
    };
    let mut bibo_report = project_afars_wire_bibo_in_place(
        &mut wire,
        &meta.descriptors,
        init_tier,
        min_tau,
        Some(&bases),
    )?;
    if !bibo_report.vm_report.is_bibo_safe {
        return Err(TrainError::AuditViolation {
            context: "afars.assemble",
            detail: "cubic-Bernstein AFARS BIBO audit failed after projection",
        });
    }

    // Tier-causal upper slices (`t = 1..=cfg.tier`): append exclusive tier-`t` targets onto the
    // locked lower-tier wire so `< 2 ms` zero-WAV CTLC re-solve matches progressive Matryoshka
    // assembly to `0-ULP` (`REQ-5.6`).
    if tier_causal_split {
        let mut cursor = te0;
        for t_idx in 1..=cfg.tier.index() {
            let tier_t = match t_idx {
                1 => Tier::Full,
                2 => Tier::Pro,
                _ => Tier::Ultra,
            };
            let end = cursor
                + target_ids[cursor..n_coords]
                    .iter()
                    .take_while(|tid| usize::from(tid.owner_tier()) == t_idx)
                    .count();
            if end > cursor {
                let _ = append_tier_slice_to_wire_preserving_prefix(
                    &mut wire,
                    tier_t,
                    &target_ids[cursor..end],
                    &shifted_views,
                    meta,
                )?;
                bibo_report = project_afars_wire_bibo_in_place(
                    &mut wire,
                    &meta.descriptors,
                    tier_t,
                    min_tau,
                    Some(&bases),
                )?;
                if !bibo_report.vm_report.is_bibo_safe {
                    return Err(TrainError::AuditViolation {
                        context: "afars.assemble",
                        detail: "cubic-Bernstein AFARS BIBO audit failed on upper tier slice",
                    });
                }
                cursor = end;
            }
        }
    }

    let num_sw_rows = usize::from(wire.hdr.num_sw_rows);
    let num_curves_1d = usize::from(wire.hdr.num_curves_1d);
    let num_cliques = usize::from(wire.hdr.num_cliques);

    *model.control_bus = *wire;
    model.controls = meta.descriptors.clone();

    Ok(AfarsAssemblyResult {
        model,
        wire,
        bibo_report,
        num_active_settings: shifted_views.len(),
        num_sw_rows,
        num_curves_1d,
        num_cliques,
        absorbed_deltas: shift.absorbed_deltas,
        absorbed_z_head: shift.absorbed_z_head,
    })
}

/// Stage 3 closed-form pullback-metric `AFARS` assembly from Stage 2B [`PerSettingSolveResult`]s
/// (`< 10 ms` CPU, `0` gradient steps, `< 1.5 µs` Bernstein BIBO certified).
pub fn assemble_afars_from_solved_settings(
    board_model: &SonaV5ModelF64,
    settings: &[PerSettingSolveResult],
    meta: &AfarsControlMeta,
    sweep_summaries: &[SweepDynamicSummary],
    cfg: &AfarsAssemblyConfig,
) -> Result<AfarsAssemblyResult, TrainError> {
    let target_ids: Vec<AfarsTargetId> = settings
        .first()
        .map(|s| s.target_ids.clone())
        .unwrap_or_default();
    let n_coords = target_ids.len().min(AFARS_MAX_TARGETS);

    let owned: Vec<OwnedSettingInput> = settings
        .iter()
        .map(|s| {
            let mut diag_prec = vec![1.0e-4_f64; n_coords];
            for (i, dp) in diag_prec.iter_mut().enumerate() {
                let mut p = s.hess_diag.get(i).copied().unwrap_or(1.0e-4).max(1.0e-4);
                for row in &s.pullback_b_rows {
                    if let Some(&b) = row.get(i) {
                        p += f64::from(b) * f64::from(b);
                    }
                }
                *dp = p;
            }
            let mut z_head = [0.0_f64; AFARS_Z_HEAD_DIM];
            for m in 0..AFARS_Z_HEAD_DIM {
                z_head[m] = f64::from(s.z_head_hat_per_strip[0][m]);
            }
            let pullback_b_rows: Vec<Vec<f32>> = s
                .pullback_b_rows
                .iter()
                .take(BGS_MAX_PULLBACK_RANK)
                .map(|row| {
                    let mut v = vec![0.0_f32; n_coords];
                    let take_n = row.len().min(n_coords);
                    v[..take_n].copy_from_slice(&row[..take_n]);
                    v
                })
                .collect();
            OwnedSettingInput {
                is_reference_pivot: s.is_reference_pivot,
                is_sweep: s.is_sweep,
                enabled: s.enabled,
                stem_weight: s.stem_weight,
                switch_opts: s.switch_opts,
                u_norm: s.u_norm,
                theta: s.theta_hat_delta[..n_coords.min(s.theta_hat_delta.len())].to_vec(),
                z_head,
                z_prec: s.z_head_prec[0],
                diag_prec,
                pullback_b_rows,
            }
        })
        .collect();

    assemble_from_owned_settings(board_model, &target_ids, &owned, meta, sweep_summaries, cfg)
}

/// `< 2 ms` zero-WAV Studio vault re-solve consuming validated `7,104 B` [`AfarsCtlcCapsuleWire`]
/// records with optional per-stem `(stem_index, enabled, weight)` overrides (`ADR-0030`,
/// `ref[container.proj.stat-uplo-u]`).
pub fn resolve_afars_from_vault_ctlc_zero_wav(
    board_model: &SonaV5ModelF64,
    capsules: &[&AfarsCtlcCapsuleWire],
    overrides: Option<&[(u16, bool, f64)]>,
    meta: &AfarsControlMeta,
    sweep_summaries: &[SweepDynamicSummary],
    cfg: &AfarsAssemblyConfig,
) -> Result<AfarsAssemblyResult, TrainError> {
    if capsules.is_empty() {
        return assemble_from_owned_settings(board_model, &[], &[], meta, sweep_summaries, cfg);
    }

    let expected_digest = compute_board_digest(board_model, cfg.tier);
    let mut target_ids: Vec<AfarsTargetId> = Vec::new();
    let mut owned = Vec::with_capacity(capsules.len());

    for &cap in capsules {
        cap.validate()?;
        if cfg.verify_board_digest && cap.board_digest != expected_digest {
            return Err(TrainError::InvalidControlSpec {
                context: "afars.ctlc",
                detail: "CTLC capsule board_digest mismatch against frozen Theta_board",
            });
        }
        let n_coords = usize::from(cap.num_coords).min(AFARS_MAX_TARGETS);
        if target_ids.is_empty() {
            target_ids = (0..n_coords)
                .map(|i| AfarsTargetId(cap.target_ids[i].get()))
                .collect();
        } else if target_ids.len() != n_coords
            || (0..n_coords).any(|i| cap.target_ids[i].get() != target_ids[i].0)
        {
            return Err(TrainError::InvalidControlSpec {
                context: "afars.ctlc",
                detail: "CTLC capsule target_ids mismatch across settings",
            });
        }

        let sidx = cap.stem_index.get();
        let mut enabled = (cap.flags.get() & CTLC_FLAG_ENABLED) != 0;
        let mut stem_weight = cap.stem_weight.get();
        if let Some(ov_list) = overrides
            && let Some(&(_, ov_en, ov_w)) = ov_list.iter().find(|&&(id, _, _)| id == sidx)
        {
            enabled = ov_en;
            stem_weight = ov_w;
        }
        let is_reference_pivot = (cap.flags.get() & CTLC_FLAG_REFERENCE_PIVOT) != 0;
        let is_sweep = (cap.flags.get() & CTLC_FLAG_MODE_A_SWEEP) != 0;
        let mut u_norm = [0.0_f32; 16];
        for c in 0..16 {
            u_norm[c] = cap.u_norm[c].get();
        }
        let mut theta = vec![0.0_f64; n_coords];
        let mut diag_prec = vec![1.0e-4_f64; n_coords];
        let rank_r = usize::from(cap.rank_r).min(cap.pullback_b_factors.len());
        for i in 0..n_coords {
            theta[i] = cap.theta_hat_delta[i].get();
            let mut p = cap.hess_diag[i].get().max(1.0e-4);
            for r in 0..rank_r {
                let b = f64::from(cap.pullback_b_factors[r][i].get());
                p += b * b;
            }
            diag_prec[i] = p;
        }
        let mut z_head = [0.0_f64; AFARS_Z_HEAD_DIM];
        let mut z_prec = [1.0_f32; AFARS_Z_HEAD_DIM];
        for m in 0..AFARS_Z_HEAD_DIM {
            z_head[m] = f64::from(cap.z_head_hat_per_strip[0][m].get());
            z_prec[m] = cap.z_head_prec[0][m].get().max(1.0e-4);
        }
        let mut pullback_b_rows: Vec<Vec<f32>> =
            Vec::with_capacity(rank_r.min(BGS_MAX_PULLBACK_RANK));
        for r in 0..rank_r.min(BGS_MAX_PULLBACK_RANK) {
            let mut row = vec![0.0_f32; n_coords];
            for (i, dst) in row.iter_mut().enumerate() {
                *dst = cap.pullback_b_factors[r][i].get();
            }
            pullback_b_rows.push(row);
        }
        owned.push(OwnedSettingInput {
            is_reference_pivot,
            is_sweep,
            enabled,
            stem_weight,
            switch_opts: cap.switch_opts,
            u_norm,
            theta,
            z_head,
            z_prec,
            diag_prec,
            pullback_b_rows,
        });
    }

    assemble_from_owned_settings(board_model, &target_ids, &owned, meta, sweep_summaries, cfg)
}

#[cfg(test)]
mod tests {
    use dnam_kernels::SONA_V5_MAX_STRIPS;
    use dnam_vm::bin::{AfarsTargetKind, StripLParam, StripSParam};
    use dnam_vm::control::afars::eval_afars_wire_point_f32;
    use dnam_vm::math::{f32_to_fp16, fp16_to_f32};

    use super::*;

    fn mk_setting(
        idx: u16,
        is_star: bool,
        sw: [u8; 16],
        u: [f32; 16],
        tids: &[AfarsTargetId],
        theta: Vec<f64>,
        z0: [f32; 8],
    ) -> PerSettingSolveResult {
        let mut zh = [[0.0_f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
        let mut zp = [[1.0_f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
        zh[0] = z0;
        zp[0] = [10.0; AFARS_Z_HEAD_DIM];
        PerSettingSolveResult {
            stem_index: idx,
            is_reference_pivot: is_star,
            is_sweep: false,
            is_switch_flip: sw != [0; 16],
            enabled: true,
            stem_weight: 1.0,
            switch_opts: sw,
            u_norm: u,
            uatt_loss: 0.01,
            target_ids: tids.to_vec(),
            theta_hat_delta: theta,
            z_head_hat_per_strip: zh,
            z_head_prec: zp,
            hess_diag: vec![4.0; tids.len()],
            pullback_b_rows: vec![vec![1.0; tids.len()]],
        }
    }

    #[test]
    fn test_afars_assembly_separability_0ulp_interpolation_cliques_origin_shift_and_zero_wav() {
        let mut board = SonaV5ModelF64::new(48_000.0);
        board.strips[0].stages_s[0].drive = [1.0; 4];
        board.strips[0].stages_l[4].log2_fc_hz = [
            250.0_f64.log2(),
            750.0_f64.log2(),
            2_200.0_f64.log2(),
            5_500.0_f64.log2(),
        ];

        let tids = vec![
            AfarsTargetId::encode(AfarsTargetKind::StripL {
                strip: 0,
                stage: 4,
                lane: 0,
                param: StripLParam::Log2Fc,
            })
            .unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::Log2Drive,
            })
            .unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 0 }).unwrap(),
        ];

        let mut meta = AfarsControlMeta {
            num_controls: 3,
            switch_ctrl_mask: 1 << 2,
            ..AfarsControlMeta::default()
        };
        meta.default_u_norm[0] = 0.0;
        meta.default_u_norm[1] = 0.0;
        meta.default_switch_opts[2] = 0;

        let u_pt = |u0: f32, u1: f32| {
            let mut u = [0.0_f32; 16];
            u[0] = u0;
            u[1] = u1;
            u
        };
        let mut sw1 = [0_u8; 16];
        sw1[2] = 1;

        let base_settings = vec![
            mk_setting(
                0,
                true,
                [0; 16],
                u_pt(0.0, 0.0),
                &tids,
                vec![0.25, 0.5, -0.25],
                [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
            mk_setting(
                1,
                false,
                [0; 16],
                u_pt(-1.0, 0.0),
                &tids,
                vec![-0.5, -0.25, -0.5],
                [0.0; 8],
            ),
            mk_setting(
                2,
                false,
                [0; 16],
                u_pt(1.0, 0.0),
                &tids,
                vec![1.25, 1.5, 0.25],
                [1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
            mk_setting(
                3,
                false,
                [0; 16],
                u_pt(0.0, -1.0),
                &tids,
                vec![-0.25, 0.5, -0.75],
                [0.5, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
            mk_setting(
                4,
                false,
                [0; 16],
                u_pt(0.0, 1.0),
                &tids,
                vec![0.75, 0.5, 0.25],
                [0.5, 0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
            // Switch flip at u_0
            mk_setting(
                5,
                false,
                sw1,
                u_pt(0.0, 0.0),
                &tids,
                vec![0.25, 1.25, 0.0],
                [0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
            // Coupled 2D corner (+1, +1) with genuine non-additive interaction residual
            mk_setting(
                6,
                false,
                [0; 16],
                u_pt(1.0, 1.0),
                &tids,
                vec![2.25, 2.0, 1.25],
                [1.5, 0.75, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
            ),
        ];

        let cfg = AfarsAssemblyConfig {
            tier: Tier::Lite,
            ..AfarsAssemblyConfig::default()
        };
        let res =
            assemble_afars_from_solved_settings(&board, &base_settings, &meta, &[], &cfg).unwrap();
        assert!(res.bibo_report.vm_report.is_bibo_safe);
        assert_eq!(res.num_sw_rows, 1);
        assert_eq!(res.num_curves_1d, 2);
        assert_eq!(res.num_cliques, 1);

        // 1) Exact 0-ULP origin invariance at declared default pose `(s_0, u_0)`.
        let (t0, z0) = eval_afars_wire_point_f32(
            &res.wire,
            0,
            &[0; 16],
            &u_pt(0.0, 0.0),
            &[0.0; 8],
            &[0.0; 4],
        );
        assert!(
            t0[..3].iter().all(|&v| v == 0.0),
            "AFARS(s_0, u_0) must be exact 0: {:?}",
            &t0[..3]
        );
        assert!(
            z0.iter().all(|&v| v == 0.0),
            "AFARS z_head(s_0, u_0) must be exact 0: {z0:?}"
        );

        // 2) Exact 0-ULP fp16 interpolation on observed 1D ray knots (unaffected by Level 3 clique!).
        let (t_k0_hi, z_k0_hi) = eval_afars_wire_point_f32(
            &res.wire,
            0,
            &[0; 16],
            &u_pt(1.0, 0.0),
            &[0.0; 8],
            &[0.0; 4],
        );
        assert_eq!(t_k0_hi[0], fp16_to_f32(f32_to_fp16(1.0)), "1D knot 0-ULP");
        assert_eq!(t_k0_hi[1], fp16_to_f32(f32_to_fp16(1.0)), "1D knot 0-ULP");
        assert_eq!(z_k0_hi[0], fp16_to_f32(f32_to_fp16(1.0)), "1D z_head 0-ULP");

        // 3) Exact 1D separability: modifying knob 1's ray MUST NOT change knob 0's curve by 1 bit!
        let mut perturbed = base_settings.clone();
        perturbed[4].theta_hat_delta[0] = 2.0;
        let res_p =
            assemble_afars_from_solved_settings(&board, &perturbed, &meta, &[], &cfg).unwrap();
        assert_eq!(
            res.wire.curves_1d[0], res_p.wire.curves_1d[0],
            "knob 0 curve header 0-ULP invariant"
        );
        assert_eq!(
            res.wire.curve1d_z_head_fp16[0], res_p.wire.curve1d_z_head_fp16[0],
            "knob 0 z_head 0-ULP invariant"
        );

        // 4) Zero-WAV CTLC capsule re-solve parity & stem toggle speed (< 2 ms).
        let digest = compute_board_digest(&board, Tier::Lite);
        let caps: Vec<Box<AfarsCtlcCapsuleWire>> = base_settings
            .iter()
            .map(|s| s.to_ctlc_capsule(3, Tier::Lite, digest).unwrap())
            .collect();
        let cap_refs: Vec<&AfarsCtlcCapsuleWire> = caps.iter().map(Box::as_ref).collect();
        let res_z =
            resolve_afars_from_vault_ctlc_zero_wav(&board, &cap_refs, None, &meta, &[], &cfg)
                .unwrap();
        assert_eq!(
            res.wire, res_z.wire,
            "zero-WAV CTLC re-solve must match direct assembly bit-for-bit"
        );
    }
}
