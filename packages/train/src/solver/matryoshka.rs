//! Unified Causal Stop-Gradient (`sg`) + Straight-Through Estimator (`STE`) Strip-Highway
//! Matryoshka Solver (`t = 0` `Lite` -> `t = 1` `Full` -> `t = 2` `Pro` -> `t = 3` `Ultra`) and
//! Multi-Scale Bi-Level `P == 0` / `P >= 1` Optimizer (`ADR-0030`, `REQ-1.6`, `REQ-1.9`,
//! `REQ-5.4`, `REQ-5.5`, `REQ-5.6`, `ref[train.pipeline.backbone-trajectory-opt]`,
//! `ref[train.pipeline.nested-varpro-schur]`, `ref[train.pipeline.control-projection-fit]`,
//! `ref[train.pipeline.joint-qat-monotone-and-stat]`).

mod arena0_joint;
pub mod multiscale;
mod tier_joint_step;
mod upper_tier;

use dnam_vm::Tier;
use dnam_vm::bin::{ControlClampDescriptorWire, STRIP_POST_S3_MODAL_BIQUADS};
use dnam_vm::control::gra::{GRA_MAX_XI, GRA_OUT_DELTA_DIM};

pub use multiscale::{
    DEFAULT_MAX_MACRO_WINDOW_FRAMES, DEFAULT_MIN_MACRO_WINDOW_FRAMES, DEFAULT_MINIBATCH_STEMS,
    DEFAULT_TRANSIENT_TILE_FRAMES, MultiScaleWindowConfig, select_crest_stratified_transient_range,
};

use crate::control::gra_bibo::GraBiboProjectionReport;
use crate::error::TrainError;
use crate::perceptual::loss::{
    UattLossConfig, UattLossEvaluator, UattLossWeights, build_dry_guide_signal,
};
use crate::perceptual::uatt::{UattEvaluator, UattTierSummary, check_uatt_adjacent_monotone};
use crate::runner::TrainRunner;
use crate::runner::parallel::{ParallelRunnerConfig, deterministic_map_ordered};
use crate::solver::booster::{
    ConstructiveBoosterConfig, run_constructive_strip_booster, snap_tier_to_exact_wire,
    zero_init_additive_tier,
};
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::gra::{
    ANCHOR_CO_TRAIN_MIN_K, GraControlStem, eval_gra_static_forward_f64,
    eval_v5_gra_3khz_trajectory_forward_cached, eval_v5_gra_stationary_uatt_and_grads,
    fill_xi_from_controls_f64,
};
use crate::solver::model::{SonaV5ModelF64, encode_v5_model_to_dnam_bin};
use crate::solver::stat::{BlockTriangularStatPayload, contract_v5_stat_from_basis};
use crate::solver::varpro::{extract_v5_basis_matrix_1x, filter_basis_by_t_reflections};
use crate::solver::vector_fit::{BlaStimulusFraming, ErbSpectrum2048};

use self::arena0_joint::run_arena0_joint_solve;
use self::multiscale::prepare_multiscale_stems;
use self::upper_tier::{UpperTierStageInput, run_progressive_upper_tier_stage};

/// Configuration for [`run_matryoshka_strip_highway_solver`].
#[derive(Clone, Debug)]
pub struct MatryoshkaSolverConfig {
    /// Host `1x` sample rate in Hz (`48_000.0` canonical).
    pub sample_rate_hz: f64,
    /// Core oversampling factor (`2` = direct `HB31_LIVE` `2x`; `1` = `1x` + `SHARP3`).
    pub oversample_factor: u16,
    /// Warmup frames excluded from Zone+ERB `VarPro` and `STAT` contraction (`256` default).
    pub warmup_frames: usize,
    /// Stereo output mode (`false` enables `0-ULP` `1 -> 1` 4-lane mono fast path).
    pub is_stereo: bool,
    /// Enable `< 5 ms` Pass-1 Wiener-Hammerstein ERB Vector Fitting (`true` default).
    pub run_erb_vector_fit: bool,
    /// Maximum coupled modal biquads in `Strip 0` `[L_4 -> M_4 -> L_5]` (`8` default).
    pub vf_num_modal_biquads: usize,
    /// Maximum `Arena 0` `1x` `T` reflection taps seeded in Pass-1 (`16` default).
    pub vf_max_t_reflections: usize,
    /// Candidates evaluated per tier (`4` default).
    pub candidates_per_tier: usize,
    /// `P == 0` full-window Reduced-Manifold `L-BFGS` steps on `Lite` (`10` default).
    pub lite_lbfgs_steps: usize,
    /// `P == 0` (and upper-tier `StarCenter` warm-start) `L-BFGS` steps per tier (`6` default).
    pub tier_lbfgs_steps: usize,
    /// Terminal wire-snapped `STE(Theta_t)` polish iterations per tier (`3` default).
    pub ste_polish_steps: usize,
    /// `P >= 1` joint `Arena 0` (`Strip 0 + {T_Lite, P, Q} + GRA`) `AdamW` steps (`24` default).
    pub arena0_adamw_steps: usize,
    /// `P >= 1` progressive upper-tier (`Full`, `Pro`, `Ultra`) `AdamW` steps per tier (`12` default).
    pub upper_tier_adamw_steps: usize,
    /// Peak `AdamW` learning rate for `t = 0` `Arena 0` joint optimization (`2.5e-2` default).
    pub arena0_lr: f64,
    /// Peak `AdamW` learning rate for `t >= 1` row-partitioned optimization (`2.0e-2` default).
    pub upper_tier_lr: f64,
    /// Decoupled `AdamW` weight decay (`1.0e-4` default).
    pub weight_decay: f64,
    /// Relative `StarCenter` anchor loss weight (`1.5` default).
    pub star_center_weight: f64,
    /// Period (in `AdamW` steps) between closed-form `[30, 58, 114, 226]` `VarPro` refreshes (`4` default).
    pub varpro_refresh_interval: usize,
    /// Number of max-divergence off-center anchor stems for `Arena 0` (`6` default).
    pub k_anchor: usize,
    /// Multi-scale `4,096`-frame transient + `32,768+`-frame macro window scheduler (`0` `85 ms` truncation).
    pub multiscale: MultiScaleWindowConfig,
    /// Relative diagonal ridge for `VarPro` Cholesky (`1e-5` default).
    pub ridge_rel: f64,
    /// Empirical phase coherence $\gamma_{\text{phase}}^2$ (`0.95` default).
    pub mean_gamma_phase_sq: f64,
    /// Control descriptors (`empty` selects `P == 0` full-window `L-BFGS` + `VarPro`).
    pub controls: Vec<ControlClampDescriptorWire>,
    /// Deterministic `0-ULP` parallel worker pool configuration.
    pub parallel: ParallelRunnerConfig,
    /// Optional Stage A `{T, P, Q}` initial physics seed.
    pub initial_physics_seed: Option<Box<SonaV5ModelF64>>,
    /// Optional precomputed `StarCenter` BLA spectrum.
    pub precomputed_bla_spec: Option<ErbSpectrum2048>,
    /// Optional precomputed off-center anchor BLA spectra for unexcited-bin WH factorization.
    pub anchor_bla_spectra: Vec<ErbSpectrum2048>,
    /// Optional periodic multisine BLA framing descriptor.
    pub bla_framing: Option<BlaStimulusFraming>,
    /// Optional full-coreset `[dry_l, dry_r, target_l_pdc, target_r_pdc]` evaluation audio
    /// guarding incremental tier monotonicity across regimes outside the optimization window.
    pub cert_coreset_audio: Option<Box<[Vec<f64>; 4]>>,
    /// Highest tier unlocked during progressive `t = 0 -> 1 -> 2 -> 3` optimization
    /// (`Tier::Ultra` default; tiers above `max_unlocked_tier` remain exact `0-ULP` `W_ro,t = 0`).
    pub max_unlocked_tier: Tier,
}

impl Default for MatryoshkaSolverConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000.0,
            oversample_factor: 2,
            warmup_frames: 256,
            is_stereo: true,
            run_erb_vector_fit: true,
            vf_num_modal_biquads: STRIP_POST_S3_MODAL_BIQUADS,
            vf_max_t_reflections: 16,
            candidates_per_tier: 4,
            lite_lbfgs_steps: 10,
            tier_lbfgs_steps: 6,
            ste_polish_steps: 3,
            arena0_adamw_steps: 24,
            upper_tier_adamw_steps: 12,
            arena0_lr: 2.5e-2,
            upper_tier_lr: 2.0e-2,
            weight_decay: 1.0e-4,
            star_center_weight: 1.5,
            varpro_refresh_interval: 4,
            k_anchor: ANCHOR_CO_TRAIN_MIN_K,
            multiscale: MultiScaleWindowConfig::default(),
            ridge_rel: 1.0e-5,
            mean_gamma_phase_sq: 0.95,
            controls: Vec::new(),
            parallel: ParallelRunnerConfig::default(),
            initial_physics_seed: None,
            precomputed_bla_spec: None,
            anchor_bla_spectra: Vec::new(),
            bla_framing: None,
            cert_coreset_audio: None,
            max_unlocked_tier: Tier::Ultra,
        }
    }
}

impl MatryoshkaSolverConfig {
    pub(super) fn to_booster_config(&self) -> ConstructiveBoosterConfig {
        ConstructiveBoosterConfig {
            sample_rate_hz: self.sample_rate_hz,
            oversample_factor: self.oversample_factor,
            warmup_frames: self.warmup_frames,
            is_stereo: self.is_stereo,
            run_erb_vector_fit: self.run_erb_vector_fit,
            vf_num_modal_biquads: self.vf_num_modal_biquads,
            vf_max_t_reflections: self.vf_max_t_reflections,
            candidates_per_tier: self.candidates_per_tier,
            lite_lbfgs_steps: self.lite_lbfgs_steps,
            tier_lbfgs_steps: self.tier_lbfgs_steps,
            ste_polish_steps: self.ste_polish_steps,
            ridge_rel: self.ridge_rel,
            mean_gamma_phase_sq: self.mean_gamma_phase_sq,
            controls: self.controls.clone(),
            parallel: self.parallel,
            initial_physics_seed: self.initial_physics_seed.clone(),
            cert_coreset_audio: self.cert_coreset_audio.clone(),
            precomputed_bla_spec: self.precomputed_bla_spec.clone(),
            anchor_bla_spectra: self.anchor_bla_spectra.clone(),
            bla_framing: self.bla_framing.clone(),
        }
    }
}

/// Complete output of [`run_matryoshka_strip_highway_solver`].
#[derive(Clone, Debug)]
pub struct MatryoshkaSolverResult {
    /// Wire-snapped `SONA v5.0` model across all 4 nested tiers (`Lite`, `Full`, `Pro`, `Ultra`).
    pub model: SonaV5ModelF64,
    /// Encoded `64 B`-aligned `SONA v5.0` `.dnam-bin` container (`Arena 0..3`).
    pub dnam_bin: Vec<u8>,
    /// Block-Triangular `uplo='U'` `[30, 28, 56, 112]` `STAT` payload (`< 0.2 ms` resolve).
    pub stat_payload: BlockTriangularStatPayload,
    /// `StarCenter` `8-Domain UATT` summaries across `[Lite, Full, Pro, Ultra]`.
    pub star_center_tier_summaries: [UattTierSummary; 4],
    /// `true` when JND-guarded adjacent-tier monotonicity holds across `Lite..Ultra`.
    pub adjacent_monotone_ok: bool,
    /// Final `O(P + M)` `81`-row convex-hull `ControlBusV5Wire` BIBO report (`Some` when `P >= 1`).
    pub bibo_report: Option<GraBiboProjectionReport>,
    /// Solved `81`-D `GRA(u)` target vectors per input stem (in canonical input order).
    pub per_stem_gra_81: Vec<[f64; GRA_OUT_DELTA_DIM]>,
    /// Terminal exact `81`-D `dL / d(gra_81)` gradients per input stem (feeds `"GRAS"`).
    pub per_stem_adj_81: Vec<[f64; GRA_OUT_DELTA_DIM]>,
    /// Final wire-quantized `Ultra` `8-Domain UATT` summaries per input stem.
    pub per_stem_ultra_uatt: Vec<UattTierSummary>,
    /// `true` when the `P >= 1` multi-scale bi-level `AdamW` + row-partitioned `GRA` solver ran;
    /// `false` when `P == 0` dispatched to full-window Reduced-Manifold `L-BFGS` + `VarPro`.
    pub used_bilevel_multistem_adamw: bool,
}

/// Executes the Unified Causal Stop-Gradient + `STE` Strip-Highway Matryoshka Solver:
/// - **`P == 0` (Single Snapshot):** Full-window Reduced-Manifold Preconditioned `L-BFGS` /
///   Gauss-Newton with exact inner `[30, 58, 114, 226]` Block-Triangular `VarPro` Cholesky and
///   cached lower-tier `(y_strips_<t, s_core_<t)` replay.
/// - **`P >= 1` (Multi-Stem + `MODE_A_SWEEP` Dataset):** Joint `Arena 0` (`t = 0`, `Strip 0` +
///   `{T_Lite, P, Q}` + `Arena 0` `GRA(u)`, `0-ULP` `GRA(0) === 0`, full-rank `z_stage`/`z_head`)
///   solve *before* locking `Arena 0`, followed by progressive cached `t = 1 -> 2 -> 3`
///   `VM_t(u, c; sg(Theta_<t^wire), STE(Theta_t))` + row-partitioned `g_strip` / `op_t_q`
///   unlocking (`0-ULP` `Lite` & `< t` invariance) using multi-scale (`4,096`-frame transient +
///   `32,768+`-frame macro window) minibatch `AdamW` / Diagonal-Fisher + periodic `VarPro` & BIBO.
pub fn run_matryoshka_strip_highway_solver(
    stems: &[GraControlStem<'_>],
    cfg: &MatryoshkaSolverConfig,
    runner: Option<&TrainRunner>,
) -> Result<MatryoshkaSolverResult, TrainError> {
    if stems.is_empty() {
        return Err(TrainError::InvalidDimensions {
            context: "run_matryoshka_strip_highway_solver: stems",
            expected: 1,
            actual: 0,
        });
    }
    let star_idx = stems.iter().position(|s| s.is_star_center).unwrap_or(0);
    let (_, xi_dim) = fill_xi_from_controls_f64(&cfg.controls, &[]);
    let has_off_center = stems
        .iter()
        .enumerate()
        .any(|(i, s)| i != star_idx && s.stem_weight > 0.0);

    // =========================================================================
    // P == 0 Branch: Full-Window Reduced-Manifold Preconditioned L-BFGS + VarPro
    // =========================================================================
    if xi_dim == 0 || !has_off_center {
        let star = &stems[star_idx];
        let booster_cfg = cfg.to_booster_config();
        let res = run_constructive_strip_booster(
            star.dry_l,
            star.dry_r,
            star.target_l,
            star.target_r,
            &booster_cfg,
            runner,
        )?;
        let n_stems = stems.len();
        let ultra_sum = res.tier_summaries[3].clone();
        return Ok(MatryoshkaSolverResult {
            model: res.model,
            dnam_bin: res.dnam_bin,
            stat_payload: res.stat_payload,
            star_center_tier_summaries: res.tier_summaries,
            adjacent_monotone_ok: res.adjacent_monotone_ok,
            bibo_report: None,
            per_stem_gra_81: vec![[0.0; GRA_OUT_DELTA_DIM]; n_stems],
            per_stem_adj_81: vec![[0.0; GRA_OUT_DELTA_DIM]; n_stems],
            per_stem_ultra_uatt: vec![ultra_sum; n_stems],
            used_bilevel_multistem_adamw: false,
        });
    }

    // =========================================================================
    // P >= 1 Branch: Multi-Scale Progressive Cached Matryoshka Bi-Level Solver
    // =========================================================================
    let prepared = prepare_multiscale_stems(
        stems,
        &cfg.controls,
        cfg.sample_rate_hz,
        cfg.warmup_frames,
        cfg.is_stereo,
        &cfg.multiscale,
        cfg.parallel,
    )?;

    // Stage t = 0 (`Arena 0`, `Lite`): Joint Strip 0 + {T_Lite, P, Q} + GRA(u) solve -> wire lock.
    let arena0 = run_arena0_joint_solve(stems, &prepared, star_idx, cfg)?;
    let mut cur_model = arena0.model;
    let mut cur_gra = arena0.gra;
    let mut cur_wire = arena0.control_bus_wire;
    let mut last_bibo = arena0.bibo_report;
    let mut cur_star_sum = arena0.star_lite_summary;
    let mut cur_star_m4 = arena0.star_lite_master_summary;
    let mut tier_summaries = Vec::with_capacity(4);
    tier_summaries.push(cur_star_sum.clone());

    // Progressive Stages t = 1 -> 2 -> 3 (`Full -> Pro -> Ultra`) over cached lower-tier replay.
    for (prev_tier, tier) in [
        (Tier::Lite, Tier::Full),
        (Tier::Full, Tier::Pro),
        (Tier::Pro, Tier::Ultra),
    ] {
        if tier.index() > cfg.max_unlocked_tier.index() {
            zero_init_additive_tier(&mut cur_model, tier);
            snap_tier_to_exact_wire(&mut cur_model, tier)?;
            let locked_sum = UattTierSummary::from_domains(
                tier,
                cur_star_sum.domains.clone(),
                cur_star_sum.phase_coherence,
                cur_star_sum.env_repeat_db,
                cfg.is_stereo,
                false,
            );
            tier_summaries.push(locked_sum);
            continue;
        }
        let stage_out = run_progressive_upper_tier_stage(&UpperTierStageInput {
            prev_tier,
            tier,
            locked_prev_model: &cur_model,
            frozen_prev_gra: &cur_gra,
            frozen_prev_wire: cur_wire,
            prev_star_summary: &cur_star_sum,
            prev_star_master_summary: cur_star_m4.as_ref(),
            er_pool: &arena0.er_pool,
            pass1_modal_valid: arena0.pass1_modal_valid,
            has_active_op_t: arena0.has_active_op_t,
            stems,
            prepared: &prepared,
            star_idx,
            cfg,
        })?;
        cur_model = stage_out.model;
        cur_gra = stage_out.gra;
        cur_wire = stage_out.control_bus_wire;
        if let Some(b) = stage_out.bibo_report {
            last_bibo = b;
        }
        cur_star_sum = stage_out.star_summary;
        cur_star_m4 = stage_out.star_master_summary;
        tier_summaries.push(cur_star_sum.clone());
    }

    *cur_model.control_bus = cur_wire;
    let star_center_tier_summaries: [UattTierSummary; 4] = tier_summaries
        .try_into()
        .expect("four nested tiers Lite..Ultra");
    let adjacent_monotone_ok = check_uatt_adjacent_monotone(&star_center_tier_summaries);

    // Contract frozen-feature Block-Triangular uplo='U' STAT payload on StarCenter macro window.
    let star = &stems[star_idx];
    let star_macro_len = cfg.multiscale.resolve_macro_len(
        star.dry_l
            .len()
            .min(star.dry_r.len())
            .min(star.target_l.len())
            .min(star.target_r.len()),
    );
    let eval_ultra_cfg = SonaV5EvalConfig {
        tier: Tier::Ultra,
        sample_rate_hz: cfg.sample_rate_hz,
        oversample_factor: cfg.oversample_factor,
        allow_mono_4lane: !cfg.is_stereo,
        ..SonaV5EvalConfig::default()
    };
    let phi_ultra = extract_v5_basis_matrix_1x(
        &cur_model,
        &star.dry_l[..star_macro_len],
        &star.dry_r[..star_macro_len],
        &eval_ultra_cfg,
    )?;
    let psi_ultra = filter_basis_by_t_reflections(&phi_ultra, &cur_model, &eval_ultra_cfg);
    let stat_payload = contract_v5_stat_from_basis(
        &psi_ultra,
        &star.target_l[..star_macro_len],
        &star.target_r[..star_macro_len],
        cfg.warmup_frames.min(star_macro_len / 4),
        runner,
    )?;
    let dnam_bin = encode_v5_model_to_dnam_bin(&cur_model, Tier::Ultra)?;

    // Collect terminal per-stem 81-D GRA targets, 81-D adjoints (for `"GRAS"`), and Ultra UATT.
    let stem_finals = deterministic_map_ordered(stems.len(), cfg.parallel, |idx| {
        let s = &stems[idx];
        let n = cfg.multiscale.resolve_macro_len(
            s.dry_l
                .len()
                .min(s.dry_r.len())
                .min(s.target_l.len())
                .min(s.target_r.len()),
        );
        let dl = &s.dry_l[..n];
        let dr = &s.dry_r[..n];
        let tl = &s.target_l[..n];
        let tr = &s.target_r[..n];
        let dry_guide = build_dry_guide_signal(dl, dr, dl == dr);
        let uatt_eval =
            UattEvaluator::new(&dry_guide, tl, tr, cfg.sample_rate_hz, 0.0, cfg.is_stereo)?;

        if s.is_sweep
            && let Some(ticks) = s.sweep_phys_ticks
        {
            let xi_ticks: Vec<[f64; GRA_MAX_XI]> = ticks
                .iter()
                .map(|u_t| fill_xi_from_controls_f64(&cur_model.controls, u_t).0)
                .collect();
            let mid_xi = xi_ticks
                .get(xi_ticks.len() / 2)
                .copied()
                .unwrap_or([0.0; GRA_MAX_XI]);
            let (_, g81_mid) = eval_gra_static_forward_f64(&cur_gra, &mid_xi);
            let (ol, or) = eval_v5_gra_3khz_trajectory_forward_cached(
                &cur_model,
                &cur_gra,
                &xi_ticks,
                dl,
                dr,
                &eval_ultra_cfg,
                true,
                None,
            )?;
            let summary = uatt_eval.evaluate(Tier::Ultra, &ol, &or, false)?;
            Ok((g81_mid, [0.0; GRA_OUT_DELTA_DIM], summary))
        } else {
            let (xi, _) = if s.is_star_center {
                ([0.0; GRA_MAX_XI], xi_dim)
            } else {
                fill_xi_from_controls_f64(&cur_model.controls, s.phys_controls)
            };
            let mut uatt_loss = UattLossEvaluator::new(
                &dry_guide,
                tl,
                tr,
                UattLossConfig {
                    sample_rate_hz: cfg.sample_rate_hz,
                    warmup: cfg.warmup_frames.min(n / 4),
                    is_stereo: cfg.is_stereo,
                    ..UattLossConfig::default()
                },
            )?;
            let out = eval_v5_gra_stationary_uatt_and_grads(
                &cur_model,
                &cur_gra,
                &xi,
                dl,
                dr,
                &eval_ultra_cfg,
                &mut uatt_loss,
                &UattLossWeights::default(),
            )?;
            let summary = uatt_eval.evaluate(Tier::Ultra, &out.out_l, &out.out_r, false)?;
            Ok((out.gra_81, out.adj_gra_81, summary))
        }
    })?;

    let mut per_stem_gra_81 = Vec::with_capacity(stems.len());
    let mut per_stem_adj_81 = Vec::with_capacity(stems.len());
    let mut per_stem_ultra_uatt = Vec::with_capacity(stems.len());
    for (g81, a81, sum) in stem_finals {
        per_stem_gra_81.push(g81);
        per_stem_adj_81.push(a81);
        per_stem_ultra_uatt.push(sum);
    }

    Ok(MatryoshkaSolverResult {
        model: cur_model,
        dnam_bin,
        stat_payload,
        star_center_tier_summaries,
        adjacent_monotone_ok,
        bibo_report: Some(last_bibo),
        per_stem_gra_81,
        per_stem_adj_81,
        per_stem_ultra_uatt,
        used_bilevel_multistem_adamw: true,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::control::descriptor::compute_scale_offset_norm;
    use dnam_vm::control::gra::GRA_Z_HEAD_DIM;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::F32;

    use crate::solver::eval::eval_v5_model_forward;
    use crate::solver::gra::{GraParamsF64, apply_gra_81_ctrl_latch_into};
    use crate::solver::model::encode_v5_model_to_arenas;
    use crate::solver::pooled::is_op_t_quad_active;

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

    fn eval_stem_at_tier(
        model: &SonaV5ModelF64,
        tier: Tier,
        phys_u: &[f64],
        dry: &[f64],
    ) -> Vec<f64> {
        let gra = GraParamsF64::from_wire(&model.control_bus).unwrap();
        let (xi, _) = fill_xi_from_controls_f64(&model.controls, phys_u);
        let (_, gra81) = eval_gra_static_forward_f64(&gra, &xi);
        let base_cfg = SonaV5EvalConfig {
            tier,
            sample_rate_hz: model.sample_rate_hz,
            oversample_factor: model.oversample_factor,
            allow_mono_4lane: true,
            ..SonaV5EvalConfig::default()
        };
        let mut eff_m = model.clone();
        let mut eff_c = base_cfg;
        apply_gra_81_ctrl_latch_into(model, &base_cfg, &gra81, &mut eff_m, &mut eff_c);
        eval_v5_model_forward(&eff_m, dry, dry, &eff_c)
            .unwrap()
            .out_l
    }

    #[test]
    fn test_matryoshka_clean_and_dry_star_center_joint_arena0_and_0ulp_lite_invariance() {
        let sr = 48_000.0;
        let n = 1_536_usize;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let burst = if (i / 384) % 2 == 0 { 0.75 } else { 0.08 };
                burst * (0.45 * (TAU * 230.0 * t).sin() + 0.30 * (TAU * 910.0 * t).cos())
            })
            .collect();

        // Device with 2 controls: Drive in [0, 1] (StarCenter = 0.0 CLEAN!) and Echo Mix in [0, 1]
        // (StarCenter = 0.0 DRY!, slapback delay = 96 samples = 2.0 ms at 48 kHz).
        let delay_samp = 96_usize;
        let pdc = 3_usize; // 1x SHARP3 PDC
        let synth = |drive: f64, mix: f64| -> Vec<f64> {
            let mut out = vec![0.0_f64; n];
            let mut wet_buf = vec![0.0_f64; n];
            for i in pdc..n {
                let x = dry[i - pdc];
                let core = if drive <= 1.0e-6 {
                    x
                } else {
                    let g = 1.0 + 4.5 * drive;
                    (g * x).tanh() * 0.80
                };
                let fb = if i >= delay_samp {
                    0.25 * wet_buf[i - delay_samp]
                } else {
                    0.0
                };
                wet_buf[i] = core + fb;
                let echo = if i >= delay_samp {
                    wet_buf[i - delay_samp]
                } else {
                    0.0
                };
                out[i] = core + 0.55 * mix * echo;
            }
            out
        };

        let y_star = synth(0.0, 0.0); // 100% CLEAN & 100% DRY StarCenter!
        let y_drv = synth(1.0, 0.0);
        let y_echo = synth(0.0, 1.0);
        let y_both = synth(0.85, 0.85);

        let u_star = [0.0, 0.0];
        let u_drv = [1.0, 0.0];
        let u_echo = [0.0, 1.0];
        let u_both = [0.85, 0.85];
        let stems = [
            GraControlStem {
                stem_id: "s0_star_clean_dry",
                is_star_center: true,
                is_sweep: false,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_star,
                target_r: &y_star,
                phys_controls: &u_star,
                sweep_phys_ticks: None,
                stem_weight: 1.0,
            },
            GraControlStem {
                stem_id: "s1_drive_only",
                is_star_center: false,
                is_sweep: false,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_drv,
                target_r: &y_drv,
                phys_controls: &u_drv,
                sweep_phys_ticks: None,
                stem_weight: 1.0,
            },
            GraControlStem {
                stem_id: "s2_echo_only",
                is_star_center: false,
                is_sweep: false,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_echo,
                target_r: &y_echo,
                phys_controls: &u_echo,
                sweep_phys_ticks: None,
                stem_weight: 1.0,
            },
            GraControlStem {
                stem_id: "s3_drive_and_echo",
                is_star_center: false,
                is_sweep: false,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_both,
                target_r: &y_both,
                phys_controls: &u_both,
                sweep_phys_ticks: None,
                stem_weight: 1.0,
            },
        ];

        let cfg = MatryoshkaSolverConfig {
            sample_rate_hz: sr,
            oversample_factor: 1,
            warmup_frames: 128,
            is_stereo: false,
            run_erb_vector_fit: false,
            candidates_per_tier: 2,
            lite_lbfgs_steps: 3,
            tier_lbfgs_steps: 2,
            ste_polish_steps: 1,
            arena0_adamw_steps: 10,
            upper_tier_adamw_steps: 6,
            controls: vec![
                make_range_desc(0.0, 1.0, 0.0),
                make_range_desc(0.0, 1.0, 0.0),
            ],
            parallel: ParallelRunnerConfig::with_threads(2),
            ..MatryoshkaSolverConfig::default()
        };

        // Run Arena 0 alone first (`upper_tier_adamw_steps = 0, tier_lbfgs_steps = 0`) to capture
        // the exact locked `Arena 0` Lite trajectory before upper tiers fit g_strip[1..8]/op_t_q[4..16].
        let cfg_arena0_only = MatryoshkaSolverConfig {
            tier_lbfgs_steps: 0,
            upper_tier_adamw_steps: 0,
            ste_polish_steps: 1,
            ..cfg.clone()
        };
        let res_arena0 =
            run_matryoshka_strip_highway_solver(&stems, &cfg_arena0_only, None).unwrap();
        let res_full = run_matryoshka_strip_highway_solver(&stems, &cfg, None).unwrap();
        assert!(res_full.used_bilevel_multistem_adamw);
        assert!(res_full.bibo_report.as_ref().unwrap().vm_audit_safe);

        // 1. Off-center echo discovery must wake Quad 0 (`quad_uin_send == 0.0`) despite dry StarCenter!
        assert!(
            is_op_t_quad_active(&res_full.model.transport_quads[0]),
            "off-center echo must be discovered into Arena 0 Quad 0 when StarCenter has Mix = 0"
        );
        assert_eq!(res_full.model.temporal_route.quad_uin_send, 0.0);

        // 2. 0-ULP GRA(0) === 0 at StarCenter.
        assert!(
            res_full.per_stem_gra_81[0]
                .iter()
                .all(|&v| v.to_bits() == 0),
            "StarCenter GRA(0) must be 0-ULP zero"
        );

        // 3. Full-rank orthogonal z_stage[0..16] and z_head[0..8] preserved on Strip 0.
        let s0 = &res_full.model.strips[0];
        for c in 0..4 {
            for l in 0..4 {
                let col_norm_sq = s0.z_stage_l_g[c][l].powi(2)
                    + s0.z_stage_l_k[c][l].powi(2)
                    + s0.z_stage_s_drive[c][l].powi(2)
                    + s0.z_stage_d_bias[c][l].powi(2);
                assert!(col_norm_sq >= 1.0e-5, "z_stage[{c},{l}] collapsed");
            }
        }
        for k in 0..GRA_Z_HEAD_DIM {
            let head_norm_sq: f64 = s0.w_ro_head[k][0].iter().map(|&v| v * v).sum();
            assert!(head_norm_sq >= 1.0e-5, "W_ro_head[{k}] collapsed");
        }

        // 4. Strict 0-ULP Arena 0 byte & Lite output invariance after Full/Pro/Ultra fitting!
        let arenas_0 = encode_v5_model_to_arenas(&res_arena0.model, Tier::Ultra);
        let arenas_f = encode_v5_model_to_arenas(&res_full.model, Tier::Ultra);
        // Arena 0 core strip0 + transport_quad0 + pooled P/Q bytes are locked, and Lite-read GRA
        // rows produce 0-ULP identical Lite waveforms across ALL off-center stems!
        assert_eq!(arenas_0.arena0.strip_0, arenas_f.arena0.strip_0);
        assert_eq!(
            arenas_0.arena0.reflections_lite,
            arenas_f.arena0.reflections_lite
        );
        assert_eq!(
            arenas_0.arena0.transport_lite,
            arenas_f.arena0.transport_lite
        );
        for u in [&u_star[..], &u_drv[..], &u_echo[..], &u_both[..]] {
            let y_lite_0 = eval_stem_at_tier(&res_arena0.model, Tier::Lite, u, &dry);
            let y_lite_f = eval_stem_at_tier(&res_full.model, Tier::Lite, u, &dry);
            for i in 0..n {
                assert_eq!(y_lite_0[i].to_bits(), y_lite_f[i].to_bits());
            }
        }
    }

    #[test]
    fn test_matryoshka_long_32k_macro_window_recovers_slow_sag_and_sub_hz_lfo() {
        let sr = 48_000.0;
        let n = 36_864_usize; // 768 ms >= 32,768 frames (9x longer than 85 ms truncation!)
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                // Sustained 350 ms note burst followed by 418 ms quiet recovery testing slow sag/release
                let gate = if i < 16_800 { 0.72 } else { 0.12 };
                gate * (0.55 * (TAU * 196.0 * t).sin() + 0.30 * (TAU * 588.0 * t).cos())
            })
            .collect();

        // Target exhibits 1.5 Hz slow LFO tremolo (667 ms period, completely unobservable in 85 ms
        // = 0.13 cycles, while completing 1.15 cycles in 36,864 frames = 768 ms) + 180 ms slow
        // optical/B+ sag gain reduction over a bursty dry envelope!
        let tau_sag_samp = 0.180 * sr;
        let alpha_sag = (-1.0 / tau_sag_samp).exp();
        let synth_slow = |depth: f64| -> Vec<f64> {
            let mut env = 0.0_f64;
            let mut out = vec![0.0_f64; n];
            for i in 3..n {
                let x = dry[i - 3];
                env = alpha_sag * env + (1.0 - alpha_sag) * x.abs();
                let t = (i as f64) / sr;
                let lfo = 1.0 + 0.35 * depth * (TAU * 1.50 * t).sin();
                let sag_gain = 1.0 / (1.0 + 1.8 * depth * env);
                out[i] = (1.3 * x * sag_gain).tanh() * lfo;
            }
            out
        };

        let y_star = synth_slow(0.5);
        let y_max = synth_slow(1.0);
        let u_star = [0.5];
        let u_max = [1.0];
        let stems = [
            GraControlStem {
                stem_id: "star",
                is_star_center: true,
                is_sweep: false,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_star,
                target_r: &y_star,
                phys_controls: &u_star,
                sweep_phys_ticks: None,
                stem_weight: 1.0,
            },
            GraControlStem {
                stem_id: "max_mod",
                is_star_center: false,
                is_sweep: false,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_max,
                target_r: &y_max,
                phys_controls: &u_max,
                sweep_phys_ticks: None,
                stem_weight: 1.0,
            },
        ];

        let cfg = MatryoshkaSolverConfig {
            sample_rate_hz: sr,
            oversample_factor: 1,
            warmup_frames: 256,
            is_stereo: false,
            run_erb_vector_fit: false,
            candidates_per_tier: 1,
            lite_lbfgs_steps: 0,
            tier_lbfgs_steps: 0,
            ste_polish_steps: 0,
            arena0_adamw_steps: 4,
            upper_tier_adamw_steps: 2,
            max_unlocked_tier: Tier::Full,
            controls: vec![make_range_desc(0.0, 1.0, 0.5)],
            parallel: ParallelRunnerConfig::with_threads(2),
            ..MatryoshkaSolverConfig::default()
        };
        let res = run_matryoshka_strip_highway_solver(&stems, &cfg, None).unwrap();
        assert!(
            (res.model.pooled_p.phasor_freq_hz[0] - 1.50).abs() <= 0.30,
            "36,864-frame macro window must recover 1.50 Hz slow LFO rate despite bursty dry gate (got {} Hz)",
            res.model.pooled_p.phasor_freq_hz[0]
        );
        assert!(res.adjacent_monotone_ok);

        // Compare against an 85 ms (`4,096`-frame) truncated solve: 4,096 frames cannot resolve
        // the 1.5 Hz LFO (`0.13` cycles) or the post-350 ms 180 ms sag recovery, leaving Pooled P
        // unseeded (`0.0 Hz`) and degrading full-horizon 36,864-frame waveform error.
        let stems_85ms = [
            GraControlStem {
                dry_l: &dry[..4_096],
                dry_r: &dry[..4_096],
                target_l: &y_star[..4_096],
                target_r: &y_star[..4_096],
                ..stems[0].clone()
            },
            GraControlStem {
                dry_l: &dry[..4_096],
                dry_r: &dry[..4_096],
                target_l: &y_max[..4_096],
                target_r: &y_max[..4_096],
                ..stems[1].clone()
            },
        ];
        let res_85ms = run_matryoshka_strip_highway_solver(&stems_85ms, &cfg, None).unwrap();
        assert_eq!(
            res_85ms.model.pooled_p.phasor_freq_hz[0], 0.0,
            "85 ms truncated window misses slow LFO completely, whereas 36,864-frame window recovers it"
        );
        let pred_macro = eval_stem_at_tier(&res.model, Tier::Full, &u_max, &dry);
        let pred_85ms = eval_stem_at_tier(&res_85ms.model, Tier::Full, &u_max, &dry);
        let mse_macro: f64 = (256..n).map(|i| (pred_macro[i] - y_max[i]).powi(2)).sum();
        let mse_85ms: f64 = (256..n).map(|i| (pred_85ms[i] - y_max[i]).powi(2)).sum();
        assert!(
            mse_macro < mse_85ms,
            "36,864-frame macro window must reduce full-horizon slow sag/LFO MSE vs 85 ms truncation ({mse_macro:.4} vs {mse_85ms:.4})"
        );
    }
}
