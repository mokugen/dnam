//! Control-space safety auditing (`Phase 1..3`), deterministic `54-D` `NW-PANAMA` active corner
//! recommender, and SONA v5.0 `Arena 0..3` stability/rail-lockup verification
//! (`ADR-0030`, `docs/specs/training/control_space_audit.md`).

pub mod afars_bibo;
pub mod clamp;
pub mod pafa;
pub mod panama;
pub mod stability;

pub use afars_bibo::{
    AFARS_BIBO_FP16_SAFETY_MARGIN, AFARS_MAX_Z_HEAD_ABS_F32, AfarsBiboProjectionReport,
    build_afars_physical_bases_from_model, build_afars_physical_bases_from_view,
    enforce_fritsch_carlson_slopes_f32, project_afars_wire_bibo_in_place,
};

pub use clamp::{
    ControlKindSpec, ControlSpec, DYNAMIC_ALLPASS_G_MAX, DYNAMIC_DAMP_POLE_MAX, DYNAMIC_G_LOOP_MAX,
    DynamicCornerAuditReport, DynamicCornerViolation, ExtremeCornerDcReport, MAX_GAIN_6DB_LIN,
    MAX_GAIN_IDEMPOTENT, Phase1ClampOutput, Phase3AuditInput, Phase3AuditReport,
    StageStabilityConstraint, ZERO_DC_CORNER_FRAMES, ZERO_DC_CORNER_MAX_ABS, audit_phase1_controls,
    audit_phase3_dynamic_and_head_gain, check_corner_dynamic_stability,
    compute_dynamic_excursion_bounds_afars, compute_dynamic_excursion_bounds_afars_for_tier,
    eval_static_control_bus_targets, evaluate_readout_spectral_magnitudes,
    verify_extreme_corners_zero_dc_256,
};
pub use pafa::{
    PAFA_COND_BOUND_TOL, PAFA_CUSP_FLOOR_SQ, PAFA_CUSP_L0, PAFA_DELTA_TOL, PAFA_ETA_3, PAFA_ETA_GN,
    PAFA_ETA_NL, PAFA_EXCLUSION_DINF, PAFA_FULL_GRID_MAX_CARTESIAN, PAFA_FULL_GRID_MAX_PVAR,
    PAFA_GAMMA_INFO_MIN, PAFA_KERNEL_GAMMA_S, PAFA_KERNEL_LU, PAFA_MAX_PRIMARY_DIM,
    PAFA_MAX_RECOMMENDATIONS, PAFA_MIN_UATT_JND, PAFA_NONLINEAR_SUBUNITS, PAFA_PRIM_RIDGE,
    PAFA_RAIL_MATCH_DIST, PAFA_RAIL_MUTE_RATIO, PAFA_SIGMA_OBS_FLOOR_SQ, PAFA_SMOOTH_MU,
    PAFA_TAU_FLOOR_SQ, PAFA_TOP_TRIPLES_COUNT, PafaConfig, PafaControlDesc, PafaControlKind,
    PafaInput, PafaObservationPose, PafaOutput, PafaProbeScore, recommend_pafa_probes,
};
pub use panama::{
    DELAY_VARIANCE_GATE_SAMPLES2, PANAMA_COND_BOUND_TOL, PANAMA_DELTA_TOL, PANAMA_ENSEMBLE_SIZE,
    PANAMA_EXCLUSION_DINF, PANAMA_FULL_GRID_MAX_PVAR, PANAMA_GAMMA_LEV, PANAMA_LAMBDA_CP1,
    PANAMA_LAMBDA_MULTS, PANAMA_MAX_PROTOTYPE_SEEDS, PANAMA_MAX_RECOMMENDATIONS, PANAMA_MIN_SIGMA2,
    PANAMA_TARGET_DIM, PANAMA_TOP_TRIPLES_COUNT, PanamaControlDesc, PanamaControlKind,
    PanamaCornerScore, PanamaInput, PanamaOutput, PanamaPrototypeSeed, PanamaSampleRow,
    compute_stems_key_sha256, recommend_panama_corners,
};
pub use stability::{
    AfarsLatchedTargets, CORNER_BARRIER_FLOOR, MIN_DELAY_CROSSBAR_SAMP, MIN_DELAY_STANDALONE_SAMP,
    RAIL_BURST_FRAMES, RailBurstReport, SAT_OCCUPANCY_LIMIT, SonaCoreStabilityParams,
    StageTargetBounds, check_preact_occupancy, enforce_all_v5_arenas_stability_invariants,
    enforce_arena0_stability_invariants, eval_corner_barrier_loss_and_grad,
    eval_stop_grad_corner_and_phys_barrier, run_phase2_rail_burst, run_phase2_rail_burst_reuse,
};

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_vm::Tier;
    use dnam_vm::bin::{DnamBinBuildInput, DnamBinView, encode_dnam_bin};
    use dnam_vm::math::TANK_DC_BLOCKER_48K_F32;

    #[test]
    fn test_control_phase1_rail_and_phase3_v5_pipeline() {
        let specs = vec![
            ControlSpec {
                kind: ControlKindSpec::Range {
                    declared_min: 0.0,
                    declared_max: 1.0,
                    default_val: 0.5,
                    obs_min: 0.2,
                    obs_max: 0.8,
                    unique_values: 5,
                    lobatto_anchors: [0.2, 0.5, 0.8],
                },
            },
            ControlSpec {
                kind: ControlKindSpec::Switch {
                    num_options: 2,
                    default_opt: 0,
                    declared_mask: 0b11,
                    observed_mask: 0b11,
                },
            },
        ];
        let p1 = audit_phase1_controls(&specs, &StageStabilityConstraint::default()).unwrap();
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        enforce_arena0_stability_invariants(&mut a0);
        let bin = encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: 0,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 4_096,
            dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 40.0,
            switch_xfade_samples: 64,
            content_hash_prefix: [3; 8],
            controls: &p1.wire_descriptors,
            tsyn: &[],
            arena0: &a0,
            arena1: None,
            arena2: None,
            arena3: None,
        })
        .unwrap();
        let view = DnamBinView::parse(&bin).unwrap();
        assert_eq!(view.control_descriptors.len(), 2);

        let rail = run_phase2_rail_burst(&bin, Tier::Lite, 48_000.0, 1.0).unwrap();
        assert!(!rail.flagged);

        let gains = vec![2.3];
        let mags = evaluate_readout_spectral_magnitudes(&gains, 48_000.0, 32);
        let mut p3 = Phase3AuditInput {
            min_delay_samples: 6.0,
            max_delay_excursion: 0.5,
            max_paralru_r_excursion: 0.95,
            max_tank_g_excursion: 0.8,
            crossbar_coupled: true,
            readout_gains_l: gains,
            readout_gains_r: vec![1.0],
            freq_mag_l: mags,
            freq_mag_r: vec![1.0; 32],
            burst_peak_abs: 2.5,
        };
        let r3 = audit_phase3_dynamic_and_head_gain(&mut p3).unwrap();
        assert!(r3.peak_gain_after <= MAX_GAIN_6DB_LIN);
    }
}
