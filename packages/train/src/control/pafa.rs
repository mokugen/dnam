//! Pullback Alias-Aware Functional-ANOVA Acquisition (`PAFA`) engine (`uatt_jnd` units,
//! `< 1.5 ms` at `P = 16`, 100% PRNG-free deterministic IEEE-754 `binary64`)
//! (`docs/specs/training/control_space_audit.md` §2 `ref[train.audit.report.prescription]`).
//!
//! Operates directly over packed `7,104 B` `"GRAS"` pullback capsules across all active unaliased
//! targets (`D <= 128`) plus dense `z_head[0..8]` (or under an open-loop isotropic prior fallback
//! when `gras_capsules` is empty inside `hub_free_plan`), combining:
//! - Position-dependent Gaussian-Hamming Riemannian audibility suppressing muted/dry-bypassed rails,
//! - Zero-name-heuristic operator non-commutativity heredity priors (`tau_pq^2`, `tau_pqr^2`),
//! - DuMouchel–Jones alias-orthogonalized potential-interaction uncertainty accelerated via `Q_alias`,
//! - Empirical `"GRAS"` underfit cusp residual energy (`eps_cusp^2`), and
//! - Sequential rank-1 Schur/Woodbury batch conditioning with `0.15 uatt_jnd` JND stop gate.

mod candidates;
mod design;
mod metrics;
mod schur;

use dnam_vm::bin::{AFARS_MAX_TARGETS, DnamBinView};

use crate::control::afars_bibo::build_afars_physical_bases_from_view;
use crate::control::clamp::dynamic::compute_dynamic_excursion_bounds_afars;
use crate::error::TrainError;
use crate::solver::afars::gras_capsule::AfarsGrasCapsuleWire;

use candidates::{
    build_axis_grids_and_midpoints, candidate_passes_exclusion_c, compare_score_and_tuple,
    d_inf_norm_masked, format_pafa_prescription, generate_candidates,
};
use design::{PotentialBasisSet, PrimaryDesign, build_varying_axes, round_half_away_i64};
use metrics::{
    FastAudibilityTables, MaskDInfCache, SparseDInfIndex, build_gras_metrics_bundle,
    obs_poses_to_var_phys, sort_enabled_gras,
};
use schur::SchurAcquisitionState;

/// Maximum primary Helmert-ANOVA column dimension (`1 + 16*4 + 20 = 85`).
pub const PAFA_MAX_PRIMARY_DIM: usize = 85;
/// Number of nonlinear causal SONA subunits (`Strip 0..7` core, `Strip 0..7` modal, `Op-T 0..3`,
/// `PooledQ`, `PooledP/D0/LFO`).
pub const PAFA_NONLINEAR_SUBUNITS: usize = 22;
/// Continuous Gaussian-Hamming audibility lengthscale `l_u` (`0.55`).
pub const PAFA_KERNEL_LU: f64 = 0.55;
/// Switch Hamming decay weight `gamma_s` (`1.0`).
pub const PAFA_KERNEL_GAMMA_S: f64 = 1.0;
/// Per-axis muted/dry rail matching radius in normalized `[-1, +1]` coordinates (`0.25`).
pub const PAFA_RAIL_MATCH_DIST: f64 = 0.25;
/// Per-axis muted/dry rail sensitivity threshold ratio (`0.10`).
pub const PAFA_RAIL_MUTE_RATIO: f64 = 0.10;
/// Operator non-commutativity shared-subunit prior coefficient `eta_nl` (`0.25`).
pub const PAFA_ETA_NL: f64 = 0.25;
/// Pullback Gauss-Newton inner-product prior coefficient `eta_gn` (`0.10`).
pub const PAFA_ETA_GN: f64 = 0.10;
/// 3D triple heredity prior geometric-mean scale `eta_3` (`0.35`).
pub const PAFA_ETA_3: f64 = 0.35;
/// Baseline pair prior variance floor `tau_floor^2` (`0.04`).
pub const PAFA_TAU_FLOOR_SQ: f64 = 0.04;
/// Baseline primary observation noise variance floor `sigma_obs_floor^2` (`0.005`).
pub const PAFA_SIGMA_OBS_FLOOR_SQ: f64 = 0.005;
/// Empirical cusp excess energy floor `eps_floor^2` (`0.04`, i.e., `0.20^2 uatt_jnd^2`).
pub const PAFA_CUSP_FLOOR_SQ: f64 = 0.04;
/// Cusp residual distance gate half-scale `l_0` (`0.12`).
pub const PAFA_CUSP_L0: f64 = 0.12;
/// Primary Helmert ridge `lambda_prim` (`1e-3`).
pub const PAFA_PRIM_RIDGE: f64 = 1.0e-3;
/// Primary continuous second-difference smoothness penalty `mu_smooth` (`0.05`).
pub const PAFA_SMOOTH_MU: f64 = 0.05;
/// Minimum DuMouchel–Jones orthogonal information decay gain `gamma_info_min` (`20.0`).
pub const PAFA_GAMMA_INFO_MIN: f64 = 20.0;
/// Minimum normalized Chebyshev distance `d_inf` for candidate exclusion `(a)` (`1e-3`).
pub const PAFA_EXCLUSION_DINF: f64 = 1.0e-3;
/// Conditional-bound exclusion tolerance `(b)` (`1e-6`).
pub const PAFA_COND_BOUND_TOL: f64 = 1.0e-6;
/// Control departure threshold `Delta_default` for prescription formatting (`1e-6`).
pub const PAFA_DELTA_TOL: f64 = 1.0e-6;
/// Default perceptual JND stop gate in `Ultra`-tier `uatt_jnd` (`0.15`).
pub const PAFA_MIN_UATT_JND: f64 = 0.15;
/// Maximum number of vault `PAFA` prescriptions per training cycle (`3`).
pub const PAFA_MAX_RECOMMENDATIONS: usize = 3;
/// Maximum varying controls for full Cartesian grid enumeration (`4`).
pub const PAFA_FULL_GRID_MAX_PVAR: usize = 4;
/// Maximum Cartesian grid cardinality before switching to 1D + 2D + top-6 3D (`1024`).
pub const PAFA_FULL_GRID_MAX_CARTESIAN: usize = 1024;
/// Number of top-heredity 3D triples evaluated when `P_var > 4` (`6`).
pub const PAFA_TOP_TRIPLES_COUNT: usize = 6;

const _: () = assert!(PAFA_MAX_PRIMARY_DIM == 85);
const _: () = assert!(PAFA_NONLINEAR_SUBUNITS == 22);
const _: () = assert!(PAFA_KERNEL_LU > 0.0 && PAFA_KERNEL_GAMMA_S > 0.0);
const _: () = assert!(PAFA_MIN_UATT_JND == 0.15);
const _: () = assert!(PAFA_MAX_RECOMMENDATIONS == 3);
const _: () = assert!(PAFA_TOP_TRIPLES_COUNT == 6);
const _: () = assert!(PAFA_EXCLUSION_DINF == 1.0e-3);

/// Control metadata kind passed to [`recommend_pafa_probes`].
#[derive(Clone, Debug, PartialEq)]
pub enum PafaControlKind {
    /// Continuous range control with `safe_min..=safe_max`, `DefaultOrigin`, and `ReferencePivot`.
    Range {
        /// Safe minimum physical value (`safe_min_base`).
        safe_min: f64,
        /// Safe maximum physical value (`safe_max_base`).
        safe_max: f64,
        /// Physical value at `DefaultOrigin` (`controls_schema[*].default`).
        default_val: f64,
        /// Physical value at active `ReferencePivot` (`(s*, u*)`).
        pivot_val: f64,
    },
    /// Discrete switch control with active option indices, labels, `DefaultOrigin`, and `ReferencePivot`.
    Switch {
        /// Observed active option indices (`0..16`).
        active_options: Vec<u8>,
        /// Human-readable option labels indexed by option value.
        declared_option_names: Vec<String>,
        /// Option index at `DefaultOrigin`.
        default_option: u8,
        /// Option index at active `ReferencePivot`.
        pivot_option: u8,
    },
}

/// Control descriptor aligned to `.dnam-bin` `ControlClampDescriptorWire` slots.
#[derive(Clone, Debug, PartialEq)]
pub struct PafaControlDesc {
    /// Canonical `ControlDescriptorJson.id` (`control_id`).
    pub control_id: String,
    /// Wire slot index (`0..16`).
    pub wire_ctrl_idx: usize,
    /// Range or switch kind with `DefaultOrigin` and `ReferencePivot` metadata.
    pub kind: PafaControlKind,
}

/// Observation pose `(switch_opts, u_norm, weight)` for open-loop planner mode (`W_gras == 0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PafaObservationPose {
    /// Active switch option index per wire control slot (`0..16`).
    pub switch_opts: [u8; 16],
    /// Normalized range coordinates in `[-1.0, +1.0]` per wire control slot (`0..16`).
    pub u_norm: [f64; 16],
    /// Positive observation weight (defaults to `1.0`).
    pub weight: f64,
}

/// Execution configuration for [`recommend_pafa_probes`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PafaConfig {
    /// Maximum probes to select sequentially (`3` for vault prescriptions, `<= 2` for planner).
    pub max_recommendations: usize,
    /// Perceptual JND stop threshold (`0.15` for vault prescriptions, `0.0` for open-loop planner).
    pub min_uatt_jnd: f64,
    /// When `true`, restricts continuous candidate grid to interior active levels (`±0.75`, `u_pivot`).
    pub interior_only: bool,
    /// When `true` and `view.is_some()`, enforces static `AFARS` + `[CLAMP-DYNAMIC]` Exclusion `(c)`.
    pub enforce_dynamic_exclusions: bool,
}

impl Default for PafaConfig {
    fn default() -> Self {
        Self::vault_prescriptions()
    }
}

impl PafaConfig {
    /// Canonical post-training vault prescription configuration (`K <= 3`, `0.15 uatt_jnd` gate).
    #[must_use]
    pub const fn vault_prescriptions() -> Self {
        Self {
            max_recommendations: PAFA_MAX_RECOMMENDATIONS,
            min_uatt_jnd: PAFA_MIN_UATT_JND,
            interior_only: false,
            enforce_dynamic_exclusions: true,
        }
    }

    /// Open-loop capture planner configuration (`interior_only = true`, zero JND cutoff).
    #[must_use]
    pub const fn open_loop_planner(max_probes: usize) -> Self {
        Self {
            max_recommendations: max_probes,
            min_uatt_jnd: 0.0,
            interior_only: true,
            enforce_dynamic_exclusions: false,
        }
    }
}

/// Input bundle for [`recommend_pafa_probes`].
#[derive(Clone, Copy)]
pub struct PafaInput<'a> {
    /// Optional parsed `.dnam-bin` view (present in closed-loop audit; `None` in open-loop planner).
    pub view: Option<&'a DnamBinView<'a>>,
    /// Control descriptors with `DefaultOrigin` and `ReferencePivot` anchors.
    pub controls: &'a [PafaControlDesc],
    /// Packed `7,104 B` `"GRAS"` capsules (empty triggers open-loop isotropic prior mode).
    pub gras_capsules: &'a [&'a AfarsGrasCapsuleWire],
    /// Planned/observed poses used when `gras_capsules` has zero enabled entries.
    pub open_loop_poses: &'a [PafaObservationPose],
    /// Acquisition mode configuration.
    pub config: PafaConfig,
}

impl core::fmt::Debug for PafaInput<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PafaInput")
            .field("has_view", &self.view.is_some())
            .field("controls_len", &self.controls.len())
            .field("gras_capsules_len", &self.gras_capsules.len())
            .field("open_loop_poses_len", &self.open_loop_poses.len())
            .field("config", &self.config)
            .finish()
    }
}

/// Ranked `PAFA` probe recommendation in `Ultra`-tier `uatt_jnd` units.
#[derive(Clone, Debug, PartialEq)]
pub struct PafaProbeScore {
    /// Physical control values ordered identically to `PafaInput::controls`.
    pub control_values: Vec<f64>,
    /// Total predicted perceptual uncertainty `eps_UATT(x)` in `uatt_jnd`.
    pub uatt_jnd: f64,
    /// Primary Helmert-ANOVA epistemic term `sqrt(eps_prim^2(x))` in `uatt_jnd`.
    pub eps_prim_jnd: f64,
    /// DuMouchel–Jones potential-interaction term `sqrt(eps_pot^2(x))` in `uatt_jnd`.
    pub eps_pot_jnd: f64,
    /// Empirical local `"GRAS"` underfit cusp term `sqrt(eps_cusp^2(x))` in `uatt_jnd`.
    pub eps_cusp_jnd: f64,
    /// Canonical `"[AFARS-PROBE] Probe (<id>=<val>, ...) (uatt_jnd=<x.xxxx>)"` string.
    pub prescription: String,
}

/// Complete output of [`recommend_pafa_probes`].
#[derive(Clone, Debug, PartialEq)]
pub struct PafaOutput {
    /// Count of varying controls (`P_var`).
    pub varying_controls: usize,
    /// Count of enabled `"GRAS"` capsules consumed (`0` in open-loop mode).
    pub gras_records_used: usize,
    /// Total deduplicated candidates evaluated after Exclusions `(a)` and `(b)`.
    pub candidates_evaluated: usize,
    /// Selected mutually orthogonal probe recommendations (`<= config.max_recommendations`).
    pub recommendations: Vec<PafaProbeScore>,
}

struct PreparedCandidate {
    all_vals: [f64; 16],
    var_norm01: [f64; 16],
    var_sw: [u8; 16],
    tuple_q: [i64; 16],
    moved_mask: u16,
    s_aud_prim: f64,
    s_aud_pot: f64,
    cusp_ratio: f64,
    d_inf_min: f64,
    prim_lev: f64,
    psi_delta_range: (usize, usize),
    active_phi_range: (usize, usize),
    excluded: bool,
}

/// Runs deterministic PRNG-free `PAFA` acquisition (`< 1.5 ms` at `P = 16`) and returns up to
/// `config.max_recommendations` mutually orthogonal probe recommendations in `uatt_jnd` units
/// (`ref[train.audit.report.prescription]`).
pub fn recommend_pafa_probes(input: &PafaInput<'_>) -> Result<PafaOutput, TrainError> {
    let spec = build_varying_axes(input.view, input.controls)?;
    let (axes, fixed_pivots, wire_descs) = (spec.axes, spec.fixed_pivots, spec.wire_descs);
    let p_var = axes.len();
    if p_var == 0 || input.config.max_recommendations == 0 {
        return Ok(PafaOutput {
            varying_controls: p_var,
            gras_records_used: 0,
            candidates_evaluated: 0,
            recommendations: Vec::new(),
        });
    }

    let enabled_caps = sort_enabled_gras(input.gras_capsules);
    let gras_records_used = enabled_caps.len();

    let obs_poses: Vec<([u8; 16], [f64; 16], f64)> = if !enabled_caps.is_empty() {
        enabled_caps
            .iter()
            .map(|c| {
                let mut u = [0.0_f64; 16];
                for i in 0..16 {
                    u[i] = f64::from(c.u_norm[i].get());
                }
                (c.switch_opts, u, c.stem_weight.get())
            })
            .collect()
    } else {
        let mut poses: Vec<([u8; 16], [f64; 16], f64)> = input
            .open_loop_poses
            .iter()
            .filter(|p| p.weight.is_finite() && p.weight > 0.0)
            .map(|p| (p.switch_opts, p.u_norm, p.weight))
            .collect();
        poses.sort_by(|a, b| {
            a.0.cmp(&b.0).then_with(|| {
                for i in 0..16 {
                    let ord = a.1[i].total_cmp(&b.1[i]);
                    if ord != core::cmp::Ordering::Equal {
                        return ord;
                    }
                }
                a.2.total_cmp(&b.2)
            })
        });
        poses
    };

    let primary = PrimaryDesign::build(&axes, &obs_poses)?;
    let bundle = build_gras_metrics_bundle(&axes, input.view, &enabled_caps, &primary);
    let pot = PotentialBasisSet::build(
        &axes,
        &primary,
        &obs_poses,
        &bundle.pair_tau_sq,
        &bundle.top_triples_with_tau,
        bundle.sigma_obs_sq,
        PAFA_GAMMA_INFO_MIN,
    );
    let top_triples = pot.top_triples.clone();
    let mut schur = SchurAcquisitionState::new(&primary, pot);

    let obs_var_phys = obs_poses_to_var_phys(&axes, &obs_poses);
    let d_inf_index = SparseDInfIndex::build(&axes, &obs_var_phys);
    let (main_grids, midpoints_by_axis) =
        build_axis_grids_and_midpoints(&axes, &obs_var_phys, input.config.interior_only);

    let mut all_levels_by_axis = main_grids.clone();
    for (ax_idx, mids) in midpoints_by_axis.iter().enumerate() {
        all_levels_by_axis[ax_idx].extend_from_slice(mids);
    }
    let aud_tables = FastAudibilityTables::build(&axes, &all_levels_by_axis, &bundle);

    let raw_cands = generate_candidates(
        input.controls,
        &axes,
        &fixed_pivots,
        &wire_descs,
        &main_grids,
        &midpoints_by_axis,
        &top_triples,
    );

    let mut psi_delta_arena: Vec<(usize, f64)> = Vec::with_capacity(raw_cands.len() * 8);
    let mut active_phi_arena: Vec<(usize, f64)> = Vec::with_capacity(raw_cands.len() * 2);
    let mut delta_scratch: Vec<(usize, f64)> = Vec::with_capacity(16);
    let mut phi_scratch: Vec<(usize, f64)> = Vec::with_capacity(16);
    let mut prepared: Vec<PreparedCandidate> = Vec::with_capacity(raw_cands.len());

    let mut mask_cache = MaskDInfCache::default();
    let n_ctrl = input.controls.len();
    for raw in raw_cands {
        let moved = &raw.moved_phys[..usize::from(raw.moved_len)];
        let d_inf_min = d_inf_index.min_d_inf_moved_cached(
            &axes,
            &raw.var_norm01,
            &raw.var_sw,
            moved,
            raw.moved_mask,
            &mut mask_cache,
        );
        if d_inf_min <= PAFA_EXCLUSION_DINF {
            continue;
        }
        let (s_aud_prim, s_aud_pot, cusp_ratio) =
            aud_tables.eval_candidate_static(&axes, &bundle, moved, &raw.cand_sw);
        primary.eval_sparse_delta_into(&axes, moved, &mut delta_scratch);
        let prim_lev = schur.eval_prim_leverage(&delta_scratch);
        schur
            .pot
            .eval_active_for_moved(&axes, moved, &mut phi_scratch);

        let psi_start = psi_delta_arena.len();
        psi_delta_arena.extend_from_slice(&delta_scratch);
        let psi_end = psi_delta_arena.len();

        let phi_start = active_phi_arena.len();
        active_phi_arena.extend_from_slice(&phi_scratch);
        let phi_end = active_phi_arena.len();

        prepared.push(PreparedCandidate {
            all_vals: raw.all_vals,
            var_norm01: raw.var_norm01,
            var_sw: raw.var_sw,
            tuple_q: raw.tuple_q,
            moved_mask: raw.moved_mask,
            s_aud_prim,
            s_aud_pot,
            cusp_ratio,
            d_inf_min,
            prim_lev,
            psi_delta_range: (psi_start, psi_end),
            active_phi_range: (phi_start, phi_end),
            excluded: false,
        });
    }

    let candidates_evaluated = prepared.len();
    let dyn_excursion: [f64; AFARS_MAX_TARGETS] = if input.config.enforce_dynamic_exclusions {
        input.view.map_or(
            [0.0; AFARS_MAX_TARGETS],
            compute_dynamic_excursion_bounds_afars,
        )
    } else {
        [0.0; AFARS_MAX_TARGETS]
    };
    let phys_bases = if input.config.enforce_dynamic_exclusions {
        input
            .view
            .map(|v| build_afars_physical_bases_from_view(v, v.retained_tier, true))
    } else {
        None
    };

    let mut recommendations = Vec::with_capacity(input.config.max_recommendations);
    let l0_sq = PAFA_CUSP_L0 * PAFA_CUSP_L0;
    let min_jnd = input.config.min_uatt_jnd.max(0.0);

    for step in 0..input.config.max_recommendations {
        let mut winner: Option<(usize, i64, f64, f64, f64, f64)> = None;

        // Lazily check Exclusion `(c)` strictly on the highest-scoring surviving candidate(s)
        // (`~1` check per pick instead of `O(N)` — bit-for-bit identical to eager filtering).
        loop {
            let mut best: Option<(usize, i64, f64, f64, f64, f64)> = None;
            for (idx, cand) in prepared.iter().enumerate() {
                if cand.excluded {
                    continue;
                }
                let psi_delta = &psi_delta_arena[cand.psi_delta_range.0..cand.psi_delta_range.1];
                let active_phi =
                    &active_phi_arena[cand.active_phi_range.0..cand.active_phi_range.1];
                let pot_raw = schur.eval_pot_raw(psi_delta, active_phi);
                let eps_prim_sq = (cand.s_aud_prim * bundle.sigma_obs_sq * cand.prim_lev).max(0.0);
                let eps_pot_sq = (cand.s_aud_pot * pot_raw).max(0.0);
                let d2 = cand.d_inf_min * cand.d_inf_min;
                let eps_cusp_sq = ((d2 / (d2 + l0_sq)) * cand.cusp_ratio).max(0.0);
                let uatt_jnd = (eps_prim_sq + eps_pot_sq + eps_cusp_sq).sqrt();
                if uatt_jnd < min_jnd {
                    continue;
                }
                let score_q = round_half_away_i64(uatt_jnd * 1.0e6);
                let is_better = match best {
                    None => true,
                    Some((b_idx, b_sq, ..)) => compare_score_and_tuple(
                        score_q,
                        &cand.tuple_q[..p_var],
                        b_sq,
                        &prepared[b_idx].tuple_q[..p_var],
                    )
                    .is_lt(),
                };
                if is_better {
                    best = Some((idx, score_q, uatt_jnd, eps_prim_sq, eps_pot_sq, eps_cusp_sq));
                }
            }

            let Some(b) = best else {
                break;
            };
            let cand_idx = b.0;
            let passes_c = if input.config.enforce_dynamic_exclusions
                && let Some(view) = input.view
            {
                candidate_passes_exclusion_c(
                    view,
                    input.controls,
                    &prepared[cand_idx].all_vals[..n_ctrl],
                    &dyn_excursion,
                    phys_bases.as_ref(),
                )?
            } else {
                true
            };
            if passes_c {
                winner = Some(b);
                break;
            }
            prepared[cand_idx].excluded = true;
        }

        let Some((best_idx, _sq, uatt_jnd, eps_prim_sq, eps_pot_sq, eps_cusp_sq)) = winner else {
            break;
        };

        let prescription = format_pafa_prescription(
            input.controls,
            &axes,
            &prepared[best_idx].all_vals[..n_ctrl],
            uatt_jnd,
        );
        recommendations.push(PafaProbeScore {
            control_values: prepared[best_idx].all_vals[..n_ctrl].to_vec(),
            uatt_jnd,
            eps_prim_jnd: eps_prim_sq.sqrt(),
            eps_pot_jnd: eps_pot_sq.sqrt(),
            eps_cusp_jnd: eps_cusp_sq.sqrt(),
            prescription,
        });

        prepared[best_idx].excluded = true;
        if step + 1 < input.config.max_recommendations {
            let psi_delta = &psi_delta_arena
                [prepared[best_idx].psi_delta_range.0..prepared[best_idx].psi_delta_range.1];
            let active_phi = &active_phi_arena
                [prepared[best_idx].active_phi_range.0..prepared[best_idx].active_phi_range.1];
            let psi_pick = primary.materialize_psi(psi_delta);
            let downdate = schur.apply_fantasized_pick(&psi_pick, active_phi, 1.0);

            let picked_norm01 = prepared[best_idx].var_norm01;
            let picked_sw = prepared[best_idx].var_sw;
            let picked_mask = prepared[best_idx].moved_mask;
            for cand in &mut prepared {
                if cand.excluded {
                    continue;
                }
                if let Some((alpha, v_piv_dot, ref v)) = downdate {
                    let pd = &psi_delta_arena[cand.psi_delta_range.0..cand.psi_delta_range.1];
                    let mut proj = v_piv_dot;
                    for &(ci, di) in pd {
                        proj += di * v[ci];
                    }
                    cand.prim_lev = (cand.prim_lev - alpha * proj * proj).max(0.0);
                }
                let d_pick = d_inf_norm_masked(
                    &axes,
                    &cand.var_norm01,
                    &cand.var_sw,
                    &picked_norm01,
                    &picked_sw,
                    cand.moved_mask | picked_mask,
                );
                if d_pick <= PAFA_EXCLUSION_DINF {
                    cand.excluded = true;
                } else if d_pick < cand.d_inf_min {
                    cand.d_inf_min = d_pick;
                }
            }
        }
    }

    Ok(PafaOutput {
        varying_controls: p_var,
        gras_records_used,
        candidates_evaluated,
        recommendations,
    })
}

#[cfg(test)]
mod tests {
    use dnam_kernels::{SONA_V5_MAX_STRIPS, f32_to_fp16};
    use dnam_vm::bin::{
        AFARS_COND_SW_UNCONDITIONAL, AFARS_Z_HEAD_DIM, AfarsSpline1DHeaderWire,
        AfarsSpline1DTermWire, AfarsTargetId, AfarsTargetKind, ControlBusAfarsV5Wire,
        DnamBinBuildInput, StripSParam, encode_dnam_bin,
    };
    use dnam_vm::math::TANK_DC_BLOCKER_48K_F32;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16};

    use crate::control::clamp::audit_phase1_controls;
    use crate::control::{ControlKindSpec, ControlSpec, StageStabilityConstraint};
    use crate::solver::afars::gras_capsule::{AfarsGrasBuildInput, GRAS_FLAG_ENABLED};

    use super::*;

    fn mk_range_ctrl(id: &str, idx: usize, def: f64, piv: f64) -> PafaControlDesc {
        PafaControlDesc {
            control_id: id.into(),
            wire_ctrl_idx: idx,
            kind: PafaControlKind::Range {
                safe_min: 0.0,
                safe_max: 1.0,
                default_val: def,
                pivot_val: piv,
            },
        }
    }

    #[test]
    fn test_pafa_zero_varying_and_1d_cusp_bisection() {
        let fixed = vec![PafaControlDesc {
            control_id: "locked".into(),
            wire_ctrl_idx: 0,
            kind: PafaControlKind::Range {
                safe_min: 0.5,
                safe_max: 0.5,
                default_val: 0.5,
                pivot_val: 0.5,
            },
        }];
        let empty_out = recommend_pafa_probes(&PafaInput {
            view: None,
            controls: &fixed,
            gras_capsules: &[],
            open_loop_poses: &[],
            config: PafaConfig::vault_prescriptions(),
        })
        .unwrap();
        assert_eq!(empty_out.varying_controls, 0);
        assert!(empty_out.recommendations.is_empty());

        let p1 = audit_phase1_controls(
            &[ControlSpec {
                kind: ControlKindSpec::Range {
                    declared_min: 0.0,
                    declared_max: 1.0,
                    default_val: 0.5,
                    obs_min: 0.0,
                    obs_max: 1.0,
                    unique_values: 5,
                    lobatto_anchors: [0.0, 0.5, 1.0],
                },
            }],
            &StageStabilityConstraint::default(),
        )
        .unwrap();
        let tid = AfarsTargetId::encode(AfarsTargetKind::StripS {
            strip: 0,
            cell: 0,
            lane: 0,
            param: StripSParam::Log2Drive,
        })
        .unwrap();
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        let mut wire = ControlBusAfarsV5Wire::active_empty();
        wire.hdr.num_targets = 1;
        wire.target_ids[0] = U16::new(tid.0);
        wire.hdr.num_curves_1d = 1;
        wire.hdr.num_terms_1d = 1;
        let mut ch = AfarsSpline1DHeaderWire::new_zeroed();
        ch.ctrl_idx = 0;
        ch.num_knots = 2;
        ch.anchor_idx = 0;
        ch.cond_sw_ctrl = AFARS_COND_SW_UNCONDITIONAL;
        ch.term_start = 0;
        ch.term_count = 1;
        ch.knots_norm[0] = F32::new(-1.0);
        ch.knots_norm[1] = F32::new(1.0);
        ch.inv_seg_h[0] = F32::new(0.5);
        ch.pade_w_fp16[0] = U16::new(f32_to_fp16(1.0));
        ch.h_div_w_fp16[0] = U16::new(f32_to_fp16(2.0));
        wire.curves_1d[0] = ch;
        let mut term = AfarsSpline1DTermWire::new_zeroed();
        term.target_slot = 0;
        term.curve_idx = 0;
        wire.terms_1d[0] = term;
        wire.recompute_tier_target_ends().unwrap();
        a0.control_bus = wire;
        let bin = encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: 0,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 128,
            dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 10.0,
            switch_xfade_samples: 64,
            content_hash_prefix: [0; 8],
            controls: &p1.wire_descriptors,
            tsyn: &[],
            arena0: &a0,
            arena1: None,
            arena2: None,
            arena3: None,
        })
        .unwrap();
        let view = DnamBinView::parse(&bin).unwrap();
        let c1 = vec![mk_range_ctrl("gain", 0, 0.5, 0.5)];
        let b1 = [2.0_f32];
        let mut caps1 = Vec::new();
        for (i, &(u0, th0)) in [
            (-1.0_f32, 0.0_f64),
            (-0.5, 0.0),
            (0.0, 0.0),
            (0.5, 1.2),
            (1.0, 0.0),
        ]
        .iter()
        .enumerate()
        {
            let mut u = [0.0_f32; 16];
            u[0] = u0;
            caps1.push(
                AfarsGrasCapsuleWire::from_components(&AfarsGrasBuildInput {
                    stem_index: i as u16,
                    flags: GRAS_FLAG_ENABLED,
                    num_controls: 1,
                    active_tier: 0,
                    switch_opts: [0; 16],
                    u_norm: u,
                    stem_weight: 1.0,
                    uatt_loss: 0.01,
                    board_digest: [0; 32],
                    target_ids: &[tid],
                    theta_hat_delta: &[th0],
                    z_head_hat_per_strip: [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
                    z_head_prec: [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
                    hess_diag: &[4.0],
                    pullback_b_rows: &[&b1],
                })
                .unwrap(),
            );
        }
        let refs1: Vec<&AfarsGrasCapsuleWire> = caps1.iter().map(Box::as_ref).collect();
        let out_cusp = recommend_pafa_probes(&PafaInput {
            view: Some(&view),
            controls: &c1,
            gras_capsules: &refs1,
            open_loop_poses: &[],
            config: PafaConfig::vault_prescriptions(),
        })
        .unwrap();
        assert!(!out_cusp.recommendations.is_empty());
        assert!(out_cusp.recommendations[0].control_values[0] > 0.55);
        assert!(out_cusp.recommendations[0].eps_cusp_jnd > 0.1);
    }
}
