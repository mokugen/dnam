//! Tier-`t` full-coreset `AFARS` control-space solve, `< 1 ms` Block-Kronecker `z_head`
//! Functional-`VarPro` polish, `SO(7)` SpinQuant Cayley-Hadamard gauge + dual `fp16` Babai
//! wire-snap, upper-strip `w_ro_head[s]` regression, exclusive tier-`t` `AFARS` slice solving,
//! and cross-stem JND monotonicity gating (`ADR-0030`, `REQ-5.3`, `REQ-5.5`, `REQ-5.6`).

mod upper_gate;

pub(crate) use upper_gate::{UpperTierAfarsCtx, solve_upper_tier_afars_and_gate};

use dnam_kernels::{SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP, SONA_V5_MAX_STRIPS};
use dnam_vm::Tier;
use dnam_vm::bin::AFARS_Z_HEAD_DIM;

use crate::error::TrainError;
use crate::solver::afars::assemble::{
    AfarsAssemblyConfig, KroneckerZHeadPolishConfig, KroneckerZHeadPolishReport,
    assemble_afars_from_solved_settings, polish_afars_z_head_kronecker_from_stems,
    writeback_afars_z_head_to_settings,
};
use crate::solver::afars::board::{
    CircuitUnionBoardConfig, CircuitUnionBoardResult, build_simo_circuit_union_board,
};
use crate::solver::afars::homotopy::sweep_rollout::SweepDynamicSummary;
use crate::solver::afars::homotopy::{
    AfarsHomotopyConfig, PerSettingSolveResult, solve_stems_two_wave_homotopy,
};
use crate::solver::afars::ro_head_svd::{
    SPINQUANT_SO7_DIM, SpinQuantGaugeConfig, SpinQuantGaugeReport,
    apply_so7_spinquant_gauge_and_dual_babai, compute_strip0_regularized_metric_gram,
};
use crate::solver::afars::router::{AfarsRoutingPlan, route_controls_from_audio_observables};
use crate::solver::afars::stem::{AfarsControlMeta, AfarsControlStem};
use crate::solver::booster::snap_tier_to_exact_wire;
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::model::SonaV5ModelF64;

/// State accumulated from locking `Arena 0` (`Lite`) `AFARS`, `Kronecker z_head`, and `SO(7)`
/// SpinQuant gauge, carried through upper tiers `Full -> Pro -> Ultra`.
pub(crate) struct LiteAfarsState {
    pub model: SonaV5ModelF64,
    pub routing: AfarsRoutingPlan,
    pub settings: Vec<PerSettingSolveResult>,
    pub absorbed_deltas: Vec<f64>,
    pub absorbed_z_head: [f64; AFARS_Z_HEAD_DIM],
    pub sweep_summaries: Vec<SweepDynamicSummary>,
    pub per_setting_diag_a: Vec<(u16, [f32; AFARS_Z_HEAD_DIM])>,
    pub kronecker_report: Option<KroneckerZHeadPolishReport>,
    pub spinquant_report: Option<SpinQuantGaugeReport>,
}

/// Preserves `ReferencePivot`'s `Lite` physical strip backbone while adopting Circuit-Union
/// off-center `w_ro_head[0..8]` on `Strip 0` and performing `0-ULP`-safe wakes for dormant
/// operators needed by off-center stems. Returns `(board_model, needs_star_origin_shift)`, where
/// `needs_star_origin_shift` is `true` strictly when waking dormant `Op-T Quad 0` alters the
/// default pose response (`REQ-5.3`, `REQ-5.6`).
fn prepare_pivot_preserving_board(
    pivot_model: &SonaV5ModelF64,
    board_res: &CircuitUnionBoardResult,
) -> (SonaV5ModelF64, bool) {
    let mut b = pivot_model.clone();
    // Keep `w_ro_head[0..8]` exclusively on Arena 0 (`Strip 0`) so broadcast `z_head[0..8]`
    // delivers identical `0-ULP` control response across `Lite ⊂ Full ⊂ Pro ⊂ Ultra` (`REQ-5.5`).
    b.strips[0].w_ro_head = board_res.board_model.strips[0].w_ro_head;
    for st in b.strips.iter_mut().skip(1) {
        st.w_ro_head = [[[0.0; SONA_V5_FEATURES_PER_STRIP]; 2]; AFARS_Z_HEAD_DIM];
    }

    // Wake S_c drive on pure-linear bypass lanes (`lin_mix >= 0.999` -> 0-ULP at ReferencePivot).
    if board_res.has_active_nonlinear {
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            for l in 0..4 {
                if b.strips[0].stages_s[c].drive[l] <= 1.0e-6
                    && b.strips[0].stages_s[c].lin_mix[l] >= 0.999
                {
                    b.strips[0].stages_s[c].drive[l] =
                        board_res.board_model.strips[0].stages_s[c].drive[l];
                }
            }
        }
    }

    // Wake D_c ballistics on dormant modulation lanes (0-ULP when all D_c gains are 0).
    if board_res.has_active_dynamics {
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            let ds = &mut b.strips[0].stages_d[c];
            let src = &board_res.board_model.strips[0].stages_d[c];
            for l in 0..4 {
                let gain_zero = ds.b_dyn[l] == 0.0
                    && ds.beta_signed[l] == 0.0
                    && ds.beta_rect[l] == 0.0
                    && ds.vca_slope[l] == 0.0
                    && ds.w_p[l] == 0.0;
                if gain_zero && ds.tau_atk_inv_hz[l] <= 0.0 && ds.tau_rel_inv_hz[l] <= 0.0 {
                    ds.tau_atk_inv_hz[l] = src.tau_atk_inv_hz[l];
                    ds.tau_rel_inv_hz[l] = src.tau_rel_inv_hz[l];
                }
            }
        }
    }

    // Wake Pooled Q routing at zero crush depth (0-ULP at ReferencePivot while gamma_bc == zoh == 0).
    if board_res.has_active_quantizer && b.pooled_q.pre_mix <= 0.0 && b.pooled_q.post_mix <= 0.0 {
        b.pooled_q.post_mix = board_res.board_model.pooled_q.post_mix;
        b.pooled_q.beta_q = board_res.board_model.pooled_q.beta_q;
    }

    // Wake Pooled P carrier phasor when completely dormant (0-ULP when carrier gains are 0).
    if board_res.has_active_pooled_p
        && b.pooled_p.phasor_freq_hz.iter().all(|&f| f.abs() <= 1.0e-6)
        && b.pooled_p
            .carrier_basis_w
            .iter()
            .flatten()
            .all(|&w| w.abs() <= 1.0e-6)
    {
        b.pooled_p.phasor_freq_hz = board_res.board_model.pooled_p.phasor_freq_hz;
        b.pooled_p.carrier_basis_w = board_res.board_model.pooled_p.carrier_basis_w;
    }

    // Wake dormant Op-T Quad 0 only when ReferencePivot was dry and off-center stems have transport.
    let mut needs_shift = false;
    if board_res.has_active_transport
        && !crate::solver::pooled::op_t_quad::is_op_t_quad_active(&b.transport_quads[0])
    {
        b.transport_quads[0] = board_res.board_model.transport_quads[0];
        b.pooled_p.crossbar_op_gains[1] = board_res.board_model.pooled_p.crossbar_op_gains[1];
        for k in 0..4 {
            b.temporal_route.opt_to_lr[k] = board_res.board_model.temporal_route.opt_to_lr[k];
        }
        needs_shift = true;
    }
    (b, needs_shift)
}

/// Rotates pre-SpinQuant diagonal precisions `diag_a[1..8]` under `Q* in SO(7)` via the exact
/// diagonal formula `(Q* diag(d) Q*^T)_{ii} = sum_j (Q*_{ij})^2 d_j`, preserving `Head 0` `0-ULP`.
fn rotate_diag_a_by_so7(
    per_setting_diag_a: &[(u16, [f32; AFARS_Z_HEAD_DIM])],
    q_so7: &[[f64; SPINQUANT_SO7_DIM]; SPINQUANT_SO7_DIM],
) -> Vec<(u16, [f32; AFARS_Z_HEAD_DIM])> {
    per_setting_diag_a
        .iter()
        .map(|&(id, d)| {
            let mut out = d;
            for i in 0..SPINQUANT_SO7_DIM {
                let mut acc = 0.0_f64;
                for j in 0..SPINQUANT_SO7_DIM {
                    let qij = q_so7[i][j];
                    acc += qij * qij * f64::from(d[1 + j]).max(1.0e-4);
                }
                out[1 + i] = (acc as f32).clamp(1.0e-4, 1.0e6);
            }
            (id, out)
        })
        .collect()
}

/// Context bundled for [`solve_lite_tier_afars_spinquant_kronecker`].
pub(crate) struct LiteAfarsSolveCtx<'a> {
    pub sample_rate_hz: f64,
    pub oversample_factor: u16,
    pub warmup_frames: usize,
    pub is_stereo: bool,
    pub target_pdc_samples: usize,
    pub homotopy_cfg: &'a AfarsHomotopyConfig,
    pub kronecker_cfg: &'a KroneckerZHeadPolishConfig,
    pub spinquant_cfg: &'a SpinQuantGaugeConfig,
    pub preserve_backbone_0ulp: bool,
}

/// Stage `t = 0` (`Lite`) full-coreset `AFARS` solve: Circuit-Union board -> audio-observable
/// router -> Wave-1->2/3 nullspace ANOVA consensus homotopy -> closed-form De Boor/cliques/BGS
/// assembly -> `< 1 ms` Block-Kronecker `z_head` Functional-`VarPro` -> `SO(7)` SpinQuant + dual
/// `fp16` Babai -> settings writeback (`0-ULP` locking `Arena 0`).
pub(crate) fn solve_lite_tier_afars_spinquant_kronecker(
    lite_model: &SonaV5ModelF64,
    stems: &[AfarsControlStem<'_>],
    meta: &AfarsControlMeta,
    ctx: &LiteAfarsSolveCtx<'_>,
) -> Result<LiteAfarsState, TrainError> {
    let sample_rate_hz = ctx.sample_rate_hz;
    let oversample_factor = ctx.oversample_factor;
    let warmup_frames = ctx.warmup_frames;
    let is_stereo = ctx.is_stereo;
    let target_pdc_samples = ctx.target_pdc_samples;
    let homotopy_cfg = ctx.homotopy_cfg;
    let kronecker_cfg = ctx.kronecker_cfg;
    let spinquant_cfg = ctx.spinquant_cfg;
    let preserve_backbone_0ulp = ctx.preserve_backbone_0ulp;
    let mut board_res = build_simo_circuit_union_board(
        Some(lite_model),
        stems,
        meta,
        CircuitUnionBoardConfig {
            tier: Tier::Lite,
            sample_rate_hz,
            oversample_factor,
            warmup_frames,
            is_stereo,
            target_pdc_samples,
            ..CircuitUnionBoardConfig::default()
        },
    )?;

    let star_departs = stems
        .iter()
        .find(|s| s.is_reference_pivot)
        .is_some_and(|s| {
            !meta
                .moved_controls_from_default(&s.switch_opts, &s.u_norm)
                .is_empty()
        });
    let (board_for_homotopy, board_needs_shift) = if preserve_backbone_0ulp {
        let mut b = lite_model.clone();
        b.strips[0].w_ro_head = board_res.board_model.strips[0].w_ro_head;
        (b, false)
    } else {
        prepare_pivot_preserving_board(lite_model, &board_res)
    };
    let needs_origin_shift = !preserve_backbone_0ulp && (board_needs_shift || star_departs);
    board_res.board_model.g_di_lr = board_for_homotopy.g_di_lr;

    let routing =
        route_controls_from_audio_observables(&board_res, stems, meta, Tier::Lite, is_stereo);

    let mut hom_cfg = *homotopy_cfg;
    hom_cfg.tier = Tier::Lite;
    hom_cfg.sample_rate_hz = sample_rate_hz;
    hom_cfg.oversample_factor = oversample_factor;
    hom_cfg.warmup_frames = warmup_frames;
    hom_cfg.is_stereo = is_stereo;
    hom_cfg.num_controls_hint = meta.num_controls;

    let mut hom_res =
        solve_stems_two_wave_homotopy(&board_for_homotopy, stems, meta, &routing, &hom_cfg)?;
    if !board_needs_shift {
        for s in &mut hom_res.settings {
            if s.is_reference_pivot {
                s.theta_hat_delta.fill(0.0);
                s.z_head_hat_per_strip = [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
            }
        }
    }

    let asm = assemble_afars_from_solved_settings(
        &board_for_homotopy,
        &hom_res.settings,
        meta,
        &hom_res.sweep_summaries,
        &AfarsAssemblyConfig {
            tier: Tier::Lite,
            verify_board_digest: true,
            enable_cliques: true,
            enable_origin_shift: needs_origin_shift,
        },
    )?;

    let mut model = asm.model;
    let mut wire = asm.wire;
    let absorbed_deltas = asm.absorbed_deltas;
    let mut absorbed_z_head = asm.absorbed_z_head;

    // 1. `< 1 ms` Block-Kronecker `z_head` Functional-VarPro polish across full coreset blocks.
    let mut k_cfg = *kronecker_cfg;
    k_cfg.tier = Tier::Lite;
    k_cfg.sample_rate_hz = sample_rate_hz;
    k_cfg.oversample_factor = oversample_factor;
    k_cfg.warmup_frames = warmup_frames;
    k_cfg.is_stereo = is_stereo;
    let kronecker_report =
        polish_afars_z_head_kronecker_from_stems(&model, &mut wire, stems, meta, &k_cfg).ok();
    let mut per_setting_diag_a = kronecker_report
        .as_ref()
        .map_or_else(Vec::new, |r| r.per_setting_diag_a.clone());
    *model.control_bus = *wire;

    // 2. `SO(7)` SpinQuant Cayley-Hadamard incoherence rotation + dual-factor `fp16` Babai
    //    (`Head 0` pinned `0-ULP` at `1.0`).
    let spinquant_report = if let Some(star) = stems
        .iter()
        .find(|s| s.is_reference_pivot && s.enabled)
        .or_else(|| stems.first())
    {
        let eval_lite_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz,
            oversample_factor,
            ..SonaV5EvalConfig::default()
        };
        if let Ok((gram_l, gram_r)) = compute_strip0_regularized_metric_gram(
            &model,
            star,
            &eval_lite_cfg,
            warmup_frames,
            is_stereo,
        ) {
            let mut sq_cfg = *spinquant_cfg;
            sq_cfg.tier = Tier::Lite;
            sq_cfg.pin_head0 = true;
            let rep = apply_so7_spinquant_gauge_and_dual_babai(
                &mut model,
                &mut wire,
                &gram_l,
                gram_r.as_deref(),
                is_stereo,
                meta,
                &sq_cfg,
                Some(&mut hom_res.settings),
                Some(&mut absorbed_z_head),
            )
            .ok();
            if let Some(ref r) = rep
                && r.accepted
            {
                per_setting_diag_a = rotate_diag_a_by_so7(&per_setting_diag_a, &r.rotation.q);
            }
            *model.control_bus = *wire;
            rep
        } else {
            None
        }
    } else {
        None
    };

    // 3. Synchronize de-blurred wire `z_head` and `diag(A_w)` back into settings (`+0 B` CTLC).
    writeback_afars_z_head_to_settings(
        &wire,
        Tier::Lite,
        &absorbed_z_head,
        &per_setting_diag_a,
        &mut hom_res.settings,
    );
    snap_tier_to_exact_wire(&mut model, Tier::Lite)?;
    *model.control_bus = *wire;

    Ok(LiteAfarsState {
        model,
        routing,
        settings: hom_res.settings,
        absorbed_deltas,
        absorbed_z_head,
        sweep_summaries: hom_res.sweep_summaries,
        per_setting_diag_a,
        kronecker_report,
        spinquant_report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::afars::ro_head_svd::RoHeadSvdSeedReport;
    use crate::solver::eval::eval_v5_model_forward;

    #[test]
    fn test_prepare_pivot_preserving_board_0ulp_dormant_wakes_and_no_false_gdi_shift() {
        let sr = 48_000.0;
        let mut pivot = SonaV5ModelF64::new(sr);
        pivot.oversample_factor = 1;
        pivot.g_di_lr = [0.0, 0.0];
        pivot.strips[0].w_in_mid = [0.8, 0.6, 0.4, 0.2];
        pivot.strips[0].w_ro_lr[0][16] = 0.7;
        pivot.strips[0].w_ro_lr[1][16] = 0.7;
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            pivot.strips[0].stages_s[c].drive = [0.0; 4];
            pivot.strips[0].stages_s[c].lin_mix = [1.0; 4];
        }

        let mut union_m = pivot.clone();
        union_m.strips[0].w_ro_head[0][0][16] = 0.5;
        union_m.strips[0].stages_s[0].drive = [0.75; 4];
        union_m.strips[0].stages_d[0].tau_atk_inv_hz = [12.0, 40.0, 0.0, 0.0];
        union_m.strips[0].stages_d[0].tau_rel_inv_hz = [0.0, 0.0, 8.0, 24.0];
        union_m.pooled_q.post_mix = 1.0;
        union_m.pooled_q.beta_q = 4.0;
        union_m.pooled_p.phasor_freq_hz[0] = 2.0;
        union_m.pooled_p.carrier_basis_w[0] = [0.5; 4];

        let mut board_res = CircuitUnionBoardResult {
            board_model: union_m.clone(),
            board_digest: [0; 32],
            stem_profiles: Vec::new(),
            star_idx: 0,
            needs_parallel_gdi: true,
            has_active_nonlinear: true,
            has_active_dynamics: true,
            has_active_transport: false,
            has_active_quantizer: true,
            has_active_pooled_p: true,
            ro_head_report: RoHeadSvdSeedReport::default(),
        };

        let (prepared, needs_shift) = prepare_pivot_preserving_board(&pivot, &board_res);
        assert!(
            !needs_shift,
            "needs_parallel_gdi and 0-ULP dormant wakes must not force ReferencePivot origin shift"
        );
        assert_eq!(prepared.strips[0].stages_s[0].drive, [0.75; 4]);
        assert_eq!(prepared.strips[0].stages_d[0].tau_atk_inv_hz[0], 12.0);
        assert_eq!(prepared.pooled_q.post_mix, 1.0);
        assert_eq!(prepared.pooled_p.phasor_freq_hz[0], 2.0);

        let dry: Vec<f64> = (0..256).map(|i| 0.3 * ((i as f64) * 0.1).sin()).collect();
        let cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let y0 = eval_v5_model_forward(&pivot, &dry, &dry, &cfg).unwrap();
        let y1 = eval_v5_model_forward(&prepared, &dry, &dry, &cfg).unwrap();
        for i in 0..dry.len() {
            assert_eq!(y0.out_l[i].to_bits(), y1.out_l[i].to_bits());
            assert_eq!(y0.out_r[i].to_bits(), y1.out_r[i].to_bits());
        }

        // Waking dormant Op-T Quad 0 MUST set needs_shift and preserve sense_vca_params.
        pivot.temporal_route.sense_vca_params[4] = 1.25;
        board_res.has_active_transport = true;
        board_res.board_model.transport_quads[0].delay_samples = [600.0; 4];
        board_res.board_model.transport_quads[0].input_gains = [0.25; 4];
        board_res.board_model.pooled_p.crossbar_op_gains[1] = 0.5;
        board_res.board_model.temporal_route.opt_to_lr[0] = [0.25, 0.25];
        board_res.board_model.temporal_route.sense_vca_params[4] = 0.0;
        let (prepared_t, needs_shift_t) = prepare_pivot_preserving_board(&pivot, &board_res);
        assert!(needs_shift_t);
        assert_eq!(prepared_t.temporal_route.sense_vca_params[4], 1.25);
        assert_eq!(prepared_t.pooled_p.crossbar_op_gains[1], 0.5);
    }
}
