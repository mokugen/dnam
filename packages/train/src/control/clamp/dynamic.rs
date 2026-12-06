//! Phase-3 pre-clamp `[CLAMP-DYNAMIC]` excursion/wire verification and 256-frame extreme-corner
//! `[STAB-ZERO-DC]` runtime verification (`ref[train.audit.phase3.clamp-dynamic]`,
//! `ref[train.audit.phase3.numeric-envelope]`, `docs/specs/training/control_space_audit.md`).

mod bounds;
mod checks;

use dnam_kernels::{OP_N_PRE_MAX_ZOH_HOLD_DEPTH, TANK_MAX_G_LIN_F32, TANK_MAX_SIGMA_SAT_FP16};
use dnam_vm::bin::DnamBinView;
use dnam_vm::control::bus::laws::stage_latent_dot_fp16;
use dnam_vm::control::{GRA_OUT_DELTA_DIM, STAGE_TARGET_SLOTS};
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

use crate::control::stability::{
    MIN_DELAY_CROSSBAR_SAMP, MIN_DELAY_STANDALONE_SAMP, StageTargetBounds,
};
use crate::error::TrainError;

use bounds::has_active_gra_for_tier;
pub use bounds::{
    compute_dynamic_excursion_bounds_32, compute_dynamic_excursion_bounds_32_for_tier,
    compute_dynamic_excursion_bounds_67, compute_dynamic_excursion_bounds_67_for_tier,
    compute_gra_weights_excursion_bounds_67, eval_static_control_bus_targets,
    eval_static_control_bus_targets_67,
};
use checks::{
    check_kautz_blocks, check_stage_latent_wire_tables, check_transport_quads,
    collect_active_transport_quads, collect_kautz_blocks,
};

/// Number of zero-input frames rendered per extreme knob corner (`[STAB-ZERO-DC]`).
pub const ZERO_DC_CORNER_FRAMES: usize = 256;
/// Maximum permitted absolute DC offset across all `256` zero-input corner frames.
pub const ZERO_DC_CORNER_MAX_ABS: f32 = 1.0e-5;
/// Maximum allowed dynamic Kautz modal pole radius (`[CLAMP-DYNAMIC]`).
pub const DYNAMIC_KAUTZ_R_MAX: f32 = 0.9995;
/// Maximum allowed effective `Op-T` damping pole (`[CLAMP-DYNAMIC]`).
pub const DYNAMIC_DAMP_POLE_MAX: f32 = 0.999_95;
/// Maximum allowed dynamic `Op-T` loop feedback gain (`[CLAMP-DYNAMIC]`).
pub const DYNAMIC_G_LOOP_MAX: f32 = 0.9990;
/// Maximum allowed dynamic `Op-T` Schroeder allpass magnitude (`[CLAMP-DYNAMIC]`).
pub const DYNAMIC_ALLPASS_G_MAX: f32 = 0.75;

const _: () = assert!(ZERO_DC_CORNER_FRAMES == 256);
const _: () = assert!(TANK_MAX_G_LIN_F32.to_bits() == 0x3F7F_BE76);
const _: () = assert!(TANK_MAX_SIGMA_SAT_FP16 == 0x3BE0);
const _: () = assert!(OP_N_PRE_MAX_ZOH_HOLD_DEPTH == 0.9999_f32);
const _: () = assert!(DYNAMIC_KAUTZ_R_MAX > 0.0 && DYNAMIC_KAUTZ_R_MAX < 1.0);
const _: () = assert!(DYNAMIC_DAMP_POLE_MAX > 0.0 && DYNAMIC_DAMP_POLE_MAX < 1.0);
const _: () = assert!(DYNAMIC_G_LOOP_MAX >= TANK_MAX_G_LIN_F32 && DYNAMIC_G_LOOP_MAX < 1.0);
const _: () = assert!(DYNAMIC_ALLPASS_G_MAX > 0.0 && DYNAMIC_ALLPASS_G_MAX < 1.0);
const _: () = assert!(STAGE_TARGET_SLOTS == 32);

/// Structured Phase-3 `[CLAMP-DYNAMIC]` corner stability violation (`ref[train.audit.phase3.clamp-dynamic]`).
#[derive(Clone, Debug, PartialEq)]
pub enum DynamicCornerViolation {
    /// Static target on active slot `0..=30` (or reserved slot `31`) fell outside `StageTargetBounds`.
    RawStageTargetBound {
        /// `stage_targets` slot index (`0..32`).
        slot: usize,
        /// Evaluated static target value.
        value: f64,
        /// Permitted lower interval bound.
        lo: f64,
        /// Permitted upper interval bound.
        hi: f64,
    },
    /// Worst-case modulated Kautz pole radius exceeded `DYNAMIC_KAUTZ_R_MAX` (`0.9995`).
    KautzPoleRadius {
        /// Conjugate mode index across the compiled tier's Kautz banks.
        mode_index: usize,
        /// Effective worst-case pole radius `r_eff`.
        r_eff: f64,
        /// Canonical upper ceiling (`0.9995`).
        max_allowed: f64,
    },
    /// Worst-case modulated `Op-T` damping pole exceeded `DYNAMIC_DAMP_POLE_MAX` (`0.99995`).
    TransportDampPole {
        /// Active `TransportQuad` index (`0..4`).
        quad_index: usize,
        /// Worst-case `damp_base + t[21] + delta[21]`.
        damp_eff: f64,
        /// Canonical upper ceiling (`0.99995`).
        max_allowed: f64,
    },
    /// Minimum dynamic causal delay violated `tau_floor` (`5.0` crossbar / `4.0` standalone).
    TransportDelayFloor {
        /// Active `TransportQuad` index (`0..4`).
        quad_index: usize,
        /// Delay lane index (`0..4`).
        lane: usize,
        /// Worst-case minimum delay `tau_min` in 48 kHz samples.
        tau_min: f64,
        /// Canonical causal delay floor (`5.0` or `4.0`).
        tau_floor: f64,
    },
    /// Dynamic `Op-T` loop feedback interval exited `[0.0, DYNAMIC_G_LOOP_MAX]`.
    TransportLoopGain {
        /// Active `TransportQuad` index (`0..4`).
        quad_index: usize,
        /// Minimum dynamic loop gain `g_base + t[13] - delta[13]`.
        g_lo: f64,
        /// Maximum dynamic loop gain `g_base + t[13] + delta[13]`.
        g_hi: f64,
        /// Canonical upper ceiling (`0.9990`).
        max_allowed: f64,
    },
    /// Dynamic `Op-T` Schroeder allpass gain exceeded `DYNAMIC_ALLPASS_G_MAX` (`0.75`).
    TransportAllpassGain {
        /// Active `TransportQuad` index (`0..4`).
        quad_index: usize,
        /// Allpass lane index (`0..4`).
        lane: usize,
        /// Worst-case `|a_base + t[25]| + delta[25]`.
        abs_max: f64,
        /// Canonical upper ceiling (`0.75`).
        max_allowed: f64,
    },
    /// Wire `sigma_knee_fp16` exceeded `TANK_MAX_SIGMA_SAT_FP16` (`0x3BE0`) or was invalid.
    TransportSigmaKnee {
        /// Active `TransportQuad` index (`0..4`).
        quad_index: usize,
        /// Raw little-endian `fp16` bits.
        bits: u16,
        /// Canonical maximum bit pattern (`0x3BE0`).
        max_bits: u16,
    },
    /// Base wire `g_loop` exceeded `TANK_MAX_G_LIN_F32` or was non-finite/negative.
    TransportBaseLoopGain {
        /// Active `TransportQuad` index (`0..4`).
        quad_index: usize,
        /// Base wire `g_loop` value.
        g_base: f32,
        /// Canonical wire ceiling (`TANK_MAX_G_LIN_F32`).
        max_allowed: f32,
    },
    /// Base wire `freeze_mix_fp16` was non-finite or outside `[0.0, 1.0]`.
    TransportFreezeMix {
        /// Active `TransportQuad` index (`0..4`).
        quad_index: usize,
        /// Decoded `fp16` base `freeze_mix`.
        base_freeze: f32,
    },
    /// Base wire `window_depth_fp16` (or active-ramp modulation) was non-finite or out of `[0.0, 1.0]`.
    TransportWindowDepth {
        /// Active `TransportQuad` index (`0..4`).
        quad_index: usize,
        /// Decoded `fp16` base `window_depth`.
        base_window_depth: f32,
    },
    /// Dynamic `Op-N[Pre]` `zoh_hold_depth` interval exited `[0.0, 0.9999]`.
    OpNPreZohHoldDepth {
        /// Minimum dynamic `zoh_hold_depth`.
        zoh_lo: f64,
        /// Maximum dynamic `zoh_hold_depth`.
        zoh_hi: f64,
        /// Canonical upper ceiling (`0.9999`).
        max_allowed: f64,
    },
    /// Dynamic `op_p_phasor_rate_oct` (`slot 29`) exceeded `4.0` octaves.
    PhasorRateOctave {
        /// Worst-case `|t[29]| + delta[29]`.
        abs_max: f64,
        /// Canonical ceiling (`4.0`).
        max_allowed: f64,
    },
    /// Dynamic `sense_vca_gain_delta` (`slot 30`) exceeded magnitude `1.0`.
    SensoryVcaGainDelta {
        /// Worst-case `|t[30]| + delta[30]`.
        abs_max: f64,
        /// Canonical ceiling (`1.0`).
        max_allowed: f64,
    },
    /// Wire `stage_latent_*` table entry was non-finite, exceeded bounds, or violated reserved zeros.
    StageLatentTableBound {
        /// Wire table name (`stage_latent_mods_fp16` or `stage_latent_ctrl_ultra_fp16`).
        table: &'static str,
        /// Flat element index inside the table.
        index: usize,
        /// Decoded `fp16` value.
        value: f32,
    },
    /// Extended `GRA` row (`32..67`: `slot31_r`, `z_stage`, `z_head[4..8]`, `g_edge`, `op_t_q`)
    /// exited canonical BIBO bounds under `[CLAMP-DYNAMIC]`.
    GraExtendedRowBound {
        /// `GRA` flat output row (`32..67`).
        row: usize,
        /// Worst-case lower excursion `static_r - delta_r`.
        lo: f64,
        /// Worst-case upper excursion `static_r + delta_r`.
        hi: f64,
        /// Permitted lower interval bound.
        min_allowed: f64,
        /// Permitted upper interval bound.
        max_allowed: f64,
    },
}

impl DynamicCornerViolation {
    /// Returns `true` iff this violation belongs to `PANAMA` candidate exclusion condition (c)
    /// (`ref[train.audit.report.prescription]`).
    #[must_use]
    pub const fn is_panama_exclusion(&self) -> bool {
        matches!(
            self,
            Self::RawStageTargetBound { .. }
                | Self::KautzPoleRadius { .. }
                | Self::TransportDampPole { .. }
                | Self::TransportDelayFloor { .. }
                | Self::TransportLoopGain { .. }
                | Self::TransportAllpassGain { .. }
        )
    }
}

/// Consolidated Phase-3 `[CLAMP-DYNAMIC]` audit report for a single control corner.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicCornerAuditReport {
    /// True iff no violations occurred.
    pub passed: bool,
    /// Worst dynamic Kautz pole radius inspected (`0.0` when no active Kautz modes exist).
    pub max_kautz_r: f64,
    /// Minimum dynamic causal delay inspected (`tau_floor` when no active `TransportQuad`s exist).
    pub min_tau_samples: f64,
    /// Maximum dynamic `Op-T` loop gain inspected (`0.0` when no active `TransportQuad`s exist).
    pub max_g_loop: f64,
    /// Minimum dynamic `Op-T` loop gain inspected (`0.0` when no active `TransportQuad`s exist).
    pub min_g_loop: f64,
    /// Maximum dynamic `Op-T` allpass magnitude inspected (`0.0` when no active `TransportQuad`s exist).
    pub max_abs_allpass_g: f64,
    /// All stability/wire violations detected at this corner.
    pub violations: Vec<DynamicCornerViolation>,
}

/// Consolidated 256-frame zero-input DC equilibrium report across extreme valid corners (`[STAB-ZERO-DC]`).
#[derive(Clone, Debug, PartialEq)]
pub struct ExtremeCornerDcReport {
    /// Total extreme corners evaluated.
    pub corners_checked: usize,
    /// Maximum absolute L/R sample amplitude across all checked corners and frames.
    pub max_abs_dc: f32,
    /// Pairs `(corner_index, peak_abs)` where `!peak_abs.is_finite() || peak_abs > ZERO_DC_CORNER_MAX_ABS`.
    pub failing_corners: Vec<(usize, f32)>,
    /// True iff `failing_corners.is_empty()`.
    pub passed: bool,
}

/// Checks Phase-3 `[CLAMP-DYNAMIC]` stability and wire invariants across all `67` `GRA` output
/// rows (`0..32` stage targets, `32` `slot31_r`, `33..45` `z_stage`/`z_head[4..8]`, `45..51` `g_edge`,
/// `51..67` `op_t_q`) for one corner (`ref[train.audit.phase3.clamp-dynamic]`).
#[must_use]
pub fn check_corner_dynamic_stability_67(
    view: &DnamBinView<'_>,
    tier: Tier,
    static_67: &[f64; GRA_OUT_DELTA_DIM],
    static_z_stage: &[f32; 8],
    delta_67: &[f64; GRA_OUT_DELTA_DIM],
    crossbar_coupled: bool,
) -> DynamicCornerAuditReport {
    let mut violations = Vec::new();
    let tau_floor = if crossbar_coupled {
        MIN_DELAY_CROSSBAR_SAMP
    } else {
        MIN_DELAY_STANDALONE_SAMP
    };
    let active_quads = collect_active_transport_quads(view, tier);
    let min_base_delay = active_quads
        .iter()
        .flat_map(|&(_, q)| q.delay_samples.iter().map(|d| f64::from(d.get())))
        .filter(|d| d.is_finite())
        .fold(f64::INFINITY, f64::min);
    let eff_base_delay = if min_base_delay.is_finite() {
        min_base_delay.max(tau_floor)
    } else {
        tau_floor
    };
    let bounds = StageTargetBounds::canonical(crossbar_coupled, eff_base_delay);

    let mut static_targets = [0.0_f64; STAGE_TARGET_SLOTS];
    static_targets.copy_from_slice(&static_67[..STAGE_TARGET_SLOTS]);
    let mut delta_32 = [0.0_f64; STAGE_TARGET_SLOTS];
    delta_32.copy_from_slice(&delta_67[..STAGE_TARGET_SLOTS]);

    for (slot, &val) in static_targets.iter().enumerate().take(31) {
        if !val.is_finite() || val < bounds.min[slot] || val > bounds.max[slot] {
            violations.push(DynamicCornerViolation::RawStageTargetBound {
                slot,
                value: val,
                lo: bounds.min[slot],
                hi: bounds.max[slot],
            });
        }
    }
    let gra_active = has_active_gra_for_tier(view, tier);
    if gra_active {
        let lo31 = static_67[31] - delta_67[31];
        let hi31 = static_67[31] + delta_67[31];
        if !lo31.is_finite() || !hi31.is_finite() || lo31 < bounds.min[31] || hi31 > bounds.max[31]
        {
            violations.push(DynamicCornerViolation::RawStageTargetBound {
                slot: 31,
                value: if hi31.abs() >= lo31.abs() { hi31 } else { lo31 },
                lo: bounds.min[31],
                hi: bounds.max[31],
            });
        }
    } else if !static_targets[31].is_finite() || static_targets[31].abs() > 0.0 {
        violations.push(DynamicCornerViolation::RawStageTargetBound {
            slot: 31,
            value: static_targets[31],
            lo: 0.0,
            hi: 0.0,
        });
    }

    for row in STAGE_TARGET_SLOTS..GRA_OUT_DELTA_DIM {
        let lo = static_67[row] - delta_67[row];
        let hi = static_67[row] + delta_67[row];
        let (min_allowed, max_allowed) = if row == 32 {
            (bounds.min[31], bounds.max[31])
        } else if (45..51).contains(&row) {
            (-1.0, 1.0)
        } else if (51..67).contains(&row) {
            (-4.0, 4.0)
        } else {
            (-16.0, 16.0)
        };
        if !lo.is_finite() || !hi.is_finite() || lo < min_allowed || hi > max_allowed {
            violations.push(DynamicCornerViolation::GraExtendedRowBound {
                row,
                lo,
                hi,
                min_allowed,
                max_allowed,
            });
        }
    }

    let mods_u16 = view
        .arena0
        .linear_readout_lite
        .stage_latent_mods_fp16
        .map(|w| w.get());
    let w_kautz_damp_dot =
        stage_latent_dot_fp16(&mods_u16[32..40], static_z_stage, tier.stage_latent_dim());
    let damp_min =
        (static_targets[11] + f64::from(w_kautz_damp_dot) - delta_32[11]).clamp(-1.5, 1.5);
    let kautz_blocks = collect_kautz_blocks(view, tier);
    let max_kautz_r = check_kautz_blocks(&kautz_blocks, damp_min, &mut violations);

    let mut op_t_q_static = [0.0_f64; 16];
    op_t_q_static.copy_from_slice(&static_67[51..67]);
    let mut op_t_q_delta = [0.0_f64; 16];
    op_t_q_delta.copy_from_slice(&delta_67[51..67]);
    let (min_tau_samples, max_g_loop, min_g_loop, max_abs_allpass_g) = check_transport_quads(
        &active_quads,
        &static_targets,
        &delta_32,
        &op_t_q_static,
        &op_t_q_delta,
        tau_floor,
        &mut violations,
    );

    let zoh_base = f64::from(view.arena0.crossbar.op_n_pre_base.zoh_hold_depth.get());
    let zoh_lo = zoh_base + static_targets[27] - delta_32[27];
    let zoh_hi = zoh_base + static_targets[27] + delta_32[27];
    let zoh_max = f64::from(OP_N_PRE_MAX_ZOH_HOLD_DEPTH);
    if !zoh_lo.is_finite() || !zoh_hi.is_finite() || zoh_lo < 0.0 || zoh_hi > zoh_max {
        violations.push(DynamicCornerViolation::OpNPreZohHoldDepth {
            zoh_lo,
            zoh_hi,
            max_allowed: zoh_max,
        });
    }

    let phasor_abs = static_targets[29].abs() + delta_32[29];
    if !phasor_abs.is_finite() || phasor_abs > 4.0 {
        violations.push(DynamicCornerViolation::PhasorRateOctave {
            abs_max: phasor_abs,
            max_allowed: 4.0,
        });
    }

    let vca_abs = static_targets[30].abs() + delta_32[30];
    if !vca_abs.is_finite() || vca_abs > 1.0 {
        violations.push(DynamicCornerViolation::SensoryVcaGainDelta {
            abs_max: vca_abs,
            max_allowed: 1.0,
        });
    }

    check_stage_latent_wire_tables(view, tier, &mut violations);

    DynamicCornerAuditReport {
        passed: violations.is_empty(),
        max_kautz_r,
        min_tau_samples,
        max_g_loop,
        min_g_loop,
        max_abs_allpass_g,
        violations,
    }
}

/// Checks Phase-3 `[CLAMP-DYNAMIC]` stability and wire invariants for one corner's static
/// `stage_targets` and `static_z_stage` (`ref[train.audit.phase3.clamp-dynamic]`).
#[must_use]
pub fn check_corner_dynamic_stability(
    view: &DnamBinView<'_>,
    tier: Tier,
    static_targets: &[f64; STAGE_TARGET_SLOTS],
    static_z_stage: &[f32; 8],
    delta_32: &[f64; STAGE_TARGET_SLOTS],
    crossbar_coupled: bool,
) -> DynamicCornerAuditReport {
    let mut static_67 = [0.0_f64; GRA_OUT_DELTA_DIM];
    static_67[..STAGE_TARGET_SLOTS].copy_from_slice(static_targets);
    let mut delta_67 = compute_dynamic_excursion_bounds_67_for_tier(view, tier);
    let matches_wire_delta = delta_32
        .iter()
        .zip(delta_67[..STAGE_TARGET_SLOTS].iter())
        .all(|(a, b)| (a - b).abs() <= 1.0e-12);
    let any_delta_32 = delta_32.iter().any(|&v| v != 0.0);
    if !any_delta_32 && !matches_wire_delta {
        delta_67 = [0.0_f64; GRA_OUT_DELTA_DIM];
    } else {
        delta_67[..STAGE_TARGET_SLOTS].copy_from_slice(delta_32);
    }
    check_corner_dynamic_stability_67(
        view,
        tier,
        &static_67,
        static_z_stage,
        &delta_67,
        crossbar_coupled,
    )
}

/// Evaluates `ZERO_DC_CORNER_FRAMES` (`256`) zero-input frames per extreme valid knob corner on a
/// single persistent `SonaVm` against `ZERO_DC_CORNER_MAX_ABS` (`1e-5`) (`[STAB-ZERO-DC]`).
pub fn verify_extreme_corners_zero_dc_256(
    view: &DnamBinView<'_>,
    tier: Tier,
    corners: &[Vec<(usize, f32)>],
) -> Result<ExtremeCornerDcReport, TrainError> {
    let mut vm = SonaVm::<DefaultMathBackend>::from_view_owned(view, tier, 48_000.0, false)?;
    let in_l = [0.0_f32; ZERO_DC_CORNER_FRAMES];
    let in_r = [0.0_f32; ZERO_DC_CORNER_FRAMES];
    let mut out_l = [0.0_f32; ZERO_DC_CORNER_FRAMES];
    let mut out_r = [0.0_f32; ZERO_DC_CORNER_FRAMES];

    let mut max_abs_dc = 0.0_f32;
    let mut failing_corners = Vec::new();
    for (idx, corner) in corners.iter().enumerate() {
        vm.reset_and_set_controls_immediate(corner)?;
        out_l.fill(0.0);
        out_r.fill(0.0);
        vm.process_block(&in_l, &in_r, &mut out_l, &mut out_r)?;

        let mut peak = 0.0_f32;
        for (&l, &r) in out_l.iter().zip(out_r.iter()) {
            if !l.is_finite() || !r.is_finite() {
                peak = f32::INFINITY;
                break;
            }
            peak = peak.max(l.abs()).max(r.abs());
        }
        if peak.is_finite() {
            max_abs_dc = max_abs_dc.max(peak);
        } else {
            max_abs_dc = f32::INFINITY;
        }
        if !peak.is_finite() || peak > ZERO_DC_CORNER_MAX_ABS {
            failing_corners.push((idx, peak));
        }
    }

    Ok(ExtremeCornerDcReport {
        corners_checked: corners.len(),
        max_abs_dc,
        passed: failing_corners.is_empty(),
        failing_corners,
    })
}

#[cfg(test)]
mod tests {
    use dnam_kernels::f32_to_fp16;
    use dnam_vm::Tier;
    use dnam_vm::bin::DnamBinView;
    use dnam_vm::control::bus::load::wire_gra::encode_overflow_gra_stream_into;
    use dnam_vm::control::{ControlBus, GraBaseWeights, GraTierProfile};
    use dnam_vm::math::DefaultMathBackend;
    use zerocopy::byteorder::little_endian::U16;

    use crate::solver::model::SonaModelF64;
    use crate::solver::pass5_emit::{Pass5EmitConfig, encode_model_to_dnam_bin};

    use super::*;

    fn build_clean_ultra_dnam_bin(dc_carrier: bool) -> Vec<u8> {
        let mut model = SonaModelF64::new(48_000.0);
        model.ro_pole_48k = 0.99;
        for tq in &mut model.transport_quads {
            tq.delay_samples = [32.0; 4];
            tq.g_loop = 0.5;
            tq.damp_pole = 0.25;
            tq.allpass_g = [0.25; 4];
            tq.window_depth = 0.5;
            tq.freeze_mix = 0.0;
        }
        if dc_carrier {
            model.carrier_basis_w[2][0] = 1.0;
            model.phasor_freq_hz[0] = 0.0;
            model.phasor_init_phase_q32[0] = 0x4000_0000;
            model.crossbar_op_gains[0] = 1.0;
            model.phasor_to_core[0][0] = 1.0;
            model.core_quads[0].tone_dir[0] = 1.0;
            model.fir_l[0] = 1.0;
            model.w_ro[0] = [1.0; 12];
        }
        encode_model_to_dnam_bin(
            &model,
            Pass5EmitConfig {
                calibrate_lufs_trims: false,
                ..Pass5EmitConfig::default()
            },
        )
        .expect("clean Ultra model encodes")
    }

    #[test]
    fn test_dynamic_excursion_bounds_and_static_eval_no_lfo_leakage() {
        let bytes = build_clean_ultra_dnam_bin(false);
        let mut view_owned = DnamBinView::parse(&bytes).unwrap();
        let mut a0 = *view_owned.arena0;
        a0.control_bus_lite.lfo_skew_fp16 =
            [U16::new(f32_to_fp16(0.5)), U16::new(f32_to_fp16(-0.25))];
        view_owned.arena0 = &a0;

        let mut gra = GraBaseWeights::zeros(GraTierProfile::Lite);
        gra.active = true;
        gra.dyn_gate.w_lfo_base = [1.0, 0.0, 0.0, 0.0];
        gra.dyn_gate.w_env_base = [1.0, 0.0, 0.0, 0.0];
        gra.dyn_gate.dyn_to_out[13][0] = 0.1;
        gra.dyn_gate.dyn_to_out[13][4] = -0.2;
        gra.enforce_anchor_invariant();
        let mut overflow = [0_u8; 4_096];
        let ov_len = encode_overflow_gra_stream_into(Some(&gra), None, &mut overflow).unwrap();
        view_owned.cp1_overflow = &overflow[..ov_len];

        let delta = compute_dynamic_excursion_bounds_32(&view_owned);
        assert!((delta[13] - (0.1 * 1.5 + 0.2 * 1.0)).abs() < 1.0e-3);
        assert_eq!(delta[31], 0.0);

        let mut bus = ControlBus::<DefaultMathBackend>::from_dnam_bin_owned(
            &view_owned,
            Tier::Lite,
            48_000.0,
        )
        .unwrap();
        let (t_static, z_static) = eval_static_control_bus_targets(&mut bus, &[]).unwrap();
        assert_eq!(t_static[13], 0.0);
        assert_eq!(t_static[31], 0.0);
        assert_eq!(z_static, [0.0; 8]);
        assert!((bus.stage_targets()[13] - 0.1 * 1.5).abs() < 1.0e-3);
    }

    #[test]
    fn test_check_corner_dynamic_stability_and_zero_dc_256_pass_and_fail() {
        let bytes = build_clean_ultra_dnam_bin(false);
        let view = DnamBinView::parse(&bytes).unwrap();
        let t_zero = [0.0_f64; STAGE_TARGET_SLOTS];
        let z_zero = [0.0_f32; 8];
        let d_zero = [0.0_f64; STAGE_TARGET_SLOTS];

        let ok_rep =
            check_corner_dynamic_stability(&view, Tier::Ultra, &t_zero, &z_zero, &d_zero, true);
        assert!(ok_rep.passed, "expected pass, got {:?}", ok_rep.violations);
        assert!(ok_rep.min_tau_samples >= MIN_DELAY_CROSSBAR_SAMP);

        let mut t_bad = t_zero;
        t_bad[14] = 4.0;
        t_bad[27] = 1.0;
        t_bad[29] = 4.5;
        t_bad[30] = 1.5;
        let bad_rep =
            check_corner_dynamic_stability(&view, Tier::Ultra, &t_bad, &z_zero, &d_zero, true);
        assert!(bad_rep.violations.iter().any(|v| {
            matches!(
                v,
                DynamicCornerViolation::RawStageTargetBound { slot: 14, .. }
            ) && v.is_panama_exclusion()
        }));
        assert!(
            bad_rep
                .violations
                .iter()
                .any(|v| matches!(v, DynamicCornerViolation::OpNPreZohHoldDepth { .. }))
        );
        assert!(
            bad_rep
                .violations
                .iter()
                .any(|v| matches!(v, DynamicCornerViolation::PhasorRateOctave { .. }))
        );
        assert!(
            bad_rep
                .violations
                .iter()
                .any(|v| matches!(v, DynamicCornerViolation::SensoryVcaGainDelta { .. }))
        );

        let dc_ok = verify_extreme_corners_zero_dc_256(&view, Tier::Ultra, &[vec![], vec![]])
            .expect("zero-DC pass evaluation succeeds");
        assert!(dc_ok.passed, "expected zero DC, got {dc_ok:?}");
        assert!(dc_ok.max_abs_dc <= ZERO_DC_CORNER_MAX_ABS);

        let dc_bytes = build_clean_ultra_dnam_bin(true);
        let dc_view = DnamBinView::parse(&dc_bytes).unwrap();
        let dc_fail = verify_extreme_corners_zero_dc_256(&dc_view, Tier::Ultra, &[vec![]])
            .expect("zero-DC failure evaluation succeeds");
        assert!(!dc_fail.passed);
        assert_eq!(dc_fail.failing_corners.len(), 1);
        assert!(dc_fail.max_abs_dc > ZERO_DC_CORNER_MAX_ABS);
    }

    #[test]
    fn test_quad_lfo_ext_2_3_and_gra_rows_32_67_caught_by_clamp_dynamic() {
        let bytes = build_clean_ultra_dnam_bin(false);
        let v0 = DnamBinView::parse(&bytes).unwrap();
        let a0 = *v0.arena0;

        let mut gra = GraBaseWeights::zeros(GraTierProfile::Lite);
        gra.active = true;
        gra.xi_dim = 1;
        gra.dyn_gate.quad_lfo_active = true;
        gra.dyn_gate.lfo_active_mask = 0x0F;
        gra.dyn_gate.w_lfo_base_ext = [1.0; 4];
        gra.dyn_gate.lfo_skew_ext = [0.5, -0.25];
        // LFO 2 (channel 0: max 1 + |0.5| = 1.5) drives row 13 (`g_loop`) into violation:
        // g_base=0.5, + 0.4 * 1.5 = +1.1 > 0.9990.
        gra.dyn_gate.dyn_to_out_lfo_ext[13][0] = 0.4;
        // LFO 3 (channel 2: max 1 + |-0.25| = 1.25) drives row 51 (`op_t_q[0].delay_oct`):
        // scale = 2^(-1.5) = 0.35355 * 32.0 -> still >= 5, so drive row 46 (`g_edge[1]`) > 1.0
        // and row 52 (`op_t_q[0].g_delta`) to also violate `g_loop` when row 13 is cleared!
        gra.dyn_gate.dyn_to_out_lfo_ext[46][2] = 0.9;
        gra.dyn_gate.dyn_to_out_lfo_ext[52][2] = 0.45;

        let mut overflow = vec![0_u8; 4096];
        let ov_len = encode_overflow_gra_stream_into(Some(&gra), None, &mut overflow).unwrap();
        let mut view = DnamBinView::parse(&bytes).unwrap();
        view.arena0 = &a0;
        view.cp1_overflow = &overflow[..ov_len];

        let d32 = compute_dynamic_excursion_bounds_32(&view);
        assert!((d32[13] - 0.6).abs() < 1.0e-3, "d32[13]={}", d32[13]);
        let d67 = compute_dynamic_excursion_bounds_67(&view);
        assert!((d67[46] - 0.9 * 1.25).abs() < 1.5e-3);
        assert!((d67[52] - 0.45 * 1.25).abs() < 1.5e-3);

        let t_zero = [0.0_f64; STAGE_TARGET_SLOTS];
        let z_zero = [0.0_f32; 8];
        let rep = check_corner_dynamic_stability(&view, Tier::Lite, &t_zero, &z_zero, &d32, true);
        assert!(!rep.passed);
        assert!(
            rep.violations
                .iter()
                .any(|v| matches!(v, DynamicCornerViolation::TransportLoopGain { .. })),
            "expected TransportLoopGain from LFO 2..3, got {:?}",
            rep.violations
        );
        assert!(
            rep.violations.iter().any(|v| matches!(
                v,
                DynamicCornerViolation::GraExtendedRowBound { row: 46, .. }
            )),
            "expected GraExtendedRowBound(46) from LFO 3, got {:?}",
            rep.violations
        );

        // Clear row 13 (`w_ctrl[13]` / `dyn_to_out[13]`) and row 46; verify `op_t_q` row 51
        // (`delay_oct` driven by LFO 2 via `dyn_to_out_lfo_ext[51][0]`) still triggers `TransportDelayFloor`
        // when base delay is near 8.0 (`8.0 * 2^(-1.5) = 2.83 < 5.0`).
        gra.dyn_gate.dyn_to_out_lfo_ext[13] = [0.0; 4];
        gra.dyn_gate.dyn_to_out_lfo_ext[46] = [0.0; 4];
        gra.dyn_gate.dyn_to_out_lfo_ext[52] = [0.0; 4];
        gra.dyn_gate.dyn_to_out_lfo_ext[51][0] = 1.0;
        let mut model_near = SonaModelF64::new(48_000.0);
        model_near.transport_quads[0].delay_samples = [8.0; 4];
        let bytes_near = encode_model_to_dnam_bin(
            &model_near,
            Pass5EmitConfig {
                calibrate_lufs_trims: false,
                ..Pass5EmitConfig::default()
            },
        )
        .unwrap();
        let ov_len2 = encode_overflow_gra_stream_into(Some(&gra), None, &mut overflow).unwrap();
        let mut view_near = DnamBinView::parse(&bytes_near).unwrap();
        view_near.cp1_overflow = &overflow[..ov_len2];
        let d32_near = compute_dynamic_excursion_bounds_32(&view_near);
        let rep_near = check_corner_dynamic_stability(
            &view_near,
            Tier::Lite,
            &t_zero,
            &z_zero,
            &d32_near,
            true,
        );
        assert!(
            rep_near
                .violations
                .iter()
                .any(|v| matches!(v, DynamicCornerViolation::TransportDelayFloor { .. })),
            "expected TransportDelayFloor via op_t_q[0] driven by LFO 2, got {:?}",
            rep_near.violations
        );
    }
}
