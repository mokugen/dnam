//! SONA v5.0 unified Arena 0 `ControlBusV5Wire` dynamic excursion bounds, corner dynamic
//! stability auditing (`NW-PANAMA` exclusion checks), and `256`-frame extreme-corner zero-DC
//! verification (`ADR-0030`, `ref[train.audit.phase3.clamp-dynamic]`,
//! `ref[train.audit.phase2.clamp-rail]`).

use dnam_kernels::TANK_MAX_G_LIN_F32;
use dnam_vm::bin::{DnamBinView, TransportQuadWire, strip_dnam_bin_to_tier};
use dnam_vm::control::gra::{
    GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE, GRA_Z_STAGE_DIM, GraWeights,
};
use dnam_vm::control::{ControlBus, GraTierProfile, STAGE_TARGET_SLOTS};
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

use crate::control::stability::{MIN_DELAY_CROSSBAR_SAMP, MIN_DELAY_STANDALONE_SAMP};
use crate::error::TrainError;

/// Upper dynamic stability ceiling for `Op-T` tank feedback gain (`g_loop`, `0.999`).
pub const DYNAMIC_G_LOOP_MAX: f64 = 0.999;
/// Upper dynamic stability ceiling for `Op-T` damping pole (`0.99995`).
pub const DYNAMIC_DAMP_POLE_MAX: f64 = 0.999_95;
/// Upper dynamic stability ceiling for Schroeder allpass coefficient (`0.75`).
pub const DYNAMIC_ALLPASS_G_MAX: f64 = 0.75;
/// Frame count evaluated during extreme-corner `[STAB-ZERO-DC]` verification (`256`).
pub const ZERO_DC_CORNER_FRAMES: usize = 256;
/// Maximum allowed output magnitude on silent extreme corners (`1e-5`).
pub const ZERO_DC_CORNER_MAX_ABS: f64 = 1.0e-5;

const _: () = assert!(ZERO_DC_CORNER_FRAMES == 256);
const _: () = assert!(DYNAMIC_G_LOOP_MAX >= TANK_MAX_G_LIN_F32 as f64 && DYNAMIC_G_LOOP_MAX < 1.0);
const _: () = assert!(DYNAMIC_DAMP_POLE_MAX > 0.0 && DYNAMIC_DAMP_POLE_MAX < 1.0);
const _: () = assert!(DYNAMIC_ALLPASS_G_MAX > 0.0 && DYNAMIC_ALLPASS_G_MAX < 1.0);

/// Structured Phase-3 `[CLAMP-DYNAMIC]` corner stability violation (`ref[train.audit.phase3.clamp-dynamic]`).
#[derive(Clone, Debug, PartialEq)]
pub enum DynamicCornerViolation {
    /// Worst-case modulated `Op-T` damping pole exceeded `DYNAMIC_DAMP_POLE_MAX`.
    TransportDampPole {
        /// Active `TransportQuad` index (`0..4`).
        quad_index: usize,
        /// Worst-case modulated damping pole.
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
        min_allowed: f64,
    },
    /// Worst-case modulated `Op-T` loop feedback gain exceeded `DYNAMIC_G_LOOP_MAX`.
    TransportLoopGain {
        /// Active `TransportQuad` index (`0..4`).
        quad_index: usize,
        /// Worst-case `|g_loop|`.
        g_loop_eff: f64,
        /// Canonical upper ceiling (`0.999`).
        max_allowed: f64,
    },
}

impl DynamicCornerViolation {
    /// Returns `true` when this violation triggers `NW-PANAMA` candidate exclusion.
    #[inline]
    #[must_use]
    pub const fn is_panama_exclusion(&self) -> bool {
        matches!(
            self,
            Self::TransportDampPole { .. }
                | Self::TransportDelayFloor { .. }
                | Self::TransportLoopGain { .. }
        )
    }
}

/// Summary report returned by [`check_corner_dynamic_stability`].
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicCornerAuditReport {
    /// All dynamic stability violations detected at the evaluated corner.
    pub violations: Vec<DynamicCornerViolation>,
}

impl DynamicCornerAuditReport {
    /// Returns `true` when zero stability violations were detected.
    #[inline]
    #[must_use]
    pub fn passed(&self) -> bool {
        self.violations.is_empty()
    }
}

/// Summary of silent extreme-corner `[STAB-ZERO-DC]` verification across `256` zero frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExtremeCornerDcReport {
    /// Total control corners tested (`>= 1`).
    pub corners_tested: usize,
    /// Peak absolute output observed across all corners and frames.
    pub max_abs_dc: f64,
    /// Whether `max_abs_dc <= ZERO_DC_CORNER_MAX_ABS` and all outputs were finite.
    pub passed: bool,
}

/// Computes worst-case `O(P + M)` excursion bounds `[delta_i; 32]` (max `|delta|`) over the 32
/// `stage_targets` slots from the unified Arena 0 `ControlBusV5Wire`.
#[must_use]
pub fn compute_dynamic_excursion_bounds_32(view: &DnamBinView<'_>) -> [f64; STAGE_TARGET_SLOTS] {
    compute_dynamic_excursion_bounds_32_for_tier(view, view.retained_tier)
}

/// Computes worst-case excursion bounds `[delta_i; 32]` (max `|delta|`) for a requested [`Tier`]
/// from unified Arena 0 `ControlBusV5Wire` (shared identically across all tiers in SONA v5.0).
#[must_use]
pub fn compute_dynamic_excursion_bounds_32_for_tier(
    view: &DnamBinView<'_>,
    _tier: Tier,
) -> [f64; STAGE_TARGET_SLOTS] {
    let mut bounds = [0.0_f64; STAGE_TARGET_SLOTS];
    let mut gra =
        GraWeights::<GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE>::zeros(GraTierProfile::Ultra);
    if view.arena0.control_bus.decode_into(&mut gra).is_err() || !gra.active {
        return bounds;
    }
    let active_protos = usize::from(view.arena0.control_bus.active_protos).min(GRA_MAX_M);
    for (slot, dst) in bounds.iter_mut().enumerate() {
        let mut max_abs = 0.0_f64;
        for m in 1..active_protos {
            let v = f64::from(gra.v_proto[m][slot]);
            if v.is_finite() {
                max_abs = max_abs.max(v.abs());
            }
        }
        if gra.has_rat_direct {
            for k in 0..GRA_MAX_M {
                let w = f64::from(gra.w_rat_direct[slot][k]);
                if w.is_finite() {
                    max_abs += w.abs();
                }
            }
        }
        for c in 0..8 {
            let w = f64::from(gra.dyn_gate.dyn_to_out[slot][c]);
            if w.is_finite() {
                max_abs += w.abs();
            }
        }
        if gra.dyn_gate.quad_lfo_active {
            for c in 0..4 {
                let w = f64::from(gra.dyn_gate.dyn_to_out_lfo_ext[slot][c]);
                if w.is_finite() {
                    max_abs += w.abs();
                }
            }
        }
        *dst = max_abs;
    }
    bounds
}

/// Evaluates static (`q2 = q3 = 0`) `ControlBus` targets `(stage_targets[32], z_stage[16])`
/// after applying `updates = &[(wire_ctrl_idx, phys_val)]`.
pub fn eval_static_control_bus_targets(
    bus: &mut ControlBus<'_, DefaultMathBackend>,
    updates: &[(usize, f32)],
) -> Result<([f32; STAGE_TARGET_SLOTS], [f32; GRA_Z_STAGE_DIM]), TrainError> {
    bus.set_controls_batch(updates)?;
    bus.eval_static_and_snap_if_dirty();
    Ok((bus.stage_targets, bus.current_z_stage_16()))
}

fn collect_active_transport_quads<'a>(
    view: &'a DnamBinView<'a>,
    tier: Tier,
) -> Vec<&'a TransportQuadWire> {
    let mut out = vec![&view.arena0.transport_lite];
    if tier >= Tier::Full
        && let Some(a1) = view.arena1
    {
        out.push(&a1.transport_full);
    }
    if tier >= Tier::Pro
        && let Some(a2) = view.arena2
    {
        out.push(&a2.transport_pro);
    }
    if tier >= Tier::Ultra
        && let Some(a3) = view.arena3
    {
        out.push(&a3.transport_ultra);
    }
    out
}

/// Checks worst-case dynamic stability at one static corner against `Op-T` delay, damping, and
/// feedback ceilings (`ref[train.audit.phase3.clamp-dynamic]`).
#[must_use]
pub fn check_corner_dynamic_stability(
    view: &DnamBinView<'_>,
    tier: Tier,
    static_targets: &[f32; STAGE_TARGET_SLOTS],
    _static_z_stage: &[f32; GRA_Z_STAGE_DIM],
    delta_32: &[f64; STAGE_TARGET_SLOTS],
    crossbar_coupled: bool,
) -> DynamicCornerAuditReport {
    let mut violations = Vec::new();
    let tau_floor = if crossbar_coupled {
        MIN_DELAY_CROSSBAR_SAMP
    } else {
        MIN_DELAY_STANDALONE_SAMP
    };
    let quads = collect_active_transport_quads(view, tier);
    let t12 = f64::from(static_targets[12]);
    let d12 = delta_32[12].abs();
    let t13 = f64::from(static_targets[13]);
    let d13 = delta_32[13].abs();
    let t17 = f64::from(static_targets[17]);
    let d17 = delta_32[17].abs();
    let t21 = f64::from(static_targets[21]);
    let d21 = delta_32[21].abs();

    let min_scale = 2.0_f64.powf((t17 - d17).clamp(-4.0, 4.0));

    for (q_idx, tq) in quads.iter().enumerate() {
        let g_base = f64::from(tq.g_loop.get());
        let g_eff = (g_base.abs() + t13.abs() + d13).max(0.0);
        if g_eff > DYNAMIC_G_LOOP_MAX {
            violations.push(DynamicCornerViolation::TransportLoopGain {
                quad_index: q_idx,
                g_loop_eff: g_eff,
                max_allowed: DYNAMIC_G_LOOP_MAX,
            });
        }

        let damp_base = f64::from(tq.damp_pole.get());
        let damp_eff = damp_base + t21 + d21;
        if damp_eff > DYNAMIC_DAMP_POLE_MAX {
            violations.push(DynamicCornerViolation::TransportDampPole {
                quad_index: q_idx,
                damp_eff,
                max_allowed: DYNAMIC_DAMP_POLE_MAX,
            });
        }

        let is_active = g_base.abs() > 1.0e-7
            || tq
                .input_gains_fp16
                .iter()
                .any(|v| dnam_kernels::fp16_to_f32(v.get()).abs() > 1.0e-7);
        if !is_active {
            continue;
        }
        for lane in 0..4 {
            let base_d = f64::from(tq.delay_samples[lane].get());
            let lfo_d = f64::from(dnam_kernels::fp16_to_f32(tq.lfo_depths_fp16[lane].get())).abs();
            let tau_min = base_d * min_scale + (t12 - d12) - lfo_d;
            if tau_min < tau_floor {
                violations.push(DynamicCornerViolation::TransportDelayFloor {
                    quad_index: q_idx,
                    lane,
                    tau_min,
                    min_allowed: tau_floor,
                });
            }
        }
    }

    DynamicCornerAuditReport { violations }
}

/// Verifies zero-DC equilibrium (`|y[n]| <= ZERO_DC_CORNER_MAX_ABS` across `256` silent frames)
/// at `StarCenter` and extreme control corners on `SonaVm`.
pub fn verify_extreme_corners_zero_dc_256(
    dnam_bin: &[u8],
    tier: Tier,
    sample_rate_hz: f32,
) -> Result<ExtremeCornerDcReport, TrainError> {
    let sliced = strip_dnam_bin_to_tier(dnam_bin, tier)?;
    let view = DnamBinView::parse(sliced)?;
    let mut vm = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(sliced, tier, sample_rate_hz)?;

    let mut corners: Vec<Vec<f32>> = Vec::new();
    let defaults: Vec<f32> = view
        .control_descriptors
        .iter()
        .map(|d| d.default_val.get())
        .collect();
    corners.push(defaults);
    if !view.control_descriptors.is_empty() {
        let mins: Vec<f32> = view
            .control_descriptors
            .iter()
            .map(|d| d.safe_min_base.get())
            .collect();
        let maxs: Vec<f32> = view
            .control_descriptors
            .iter()
            .map(|d| d.safe_max_base.get())
            .collect();
        corners.push(mins);
        corners.push(maxs);
    }

    let zeros = [0.0_f32; ZERO_DC_CORNER_FRAMES];
    let mut out_l = [0.0_f32; ZERO_DC_CORNER_FRAMES];
    let mut out_r = [0.0_f32; ZERO_DC_CORNER_FRAMES];
    let mut max_abs = 0.0_f64;
    let mut all_finite = true;

    for corner in &corners {
        vm.reset();
        for (idx, &val) in corner.iter().enumerate() {
            let _ = vm.set_control_physical(idx, val);
        }
        vm.process_block(&zeros, &zeros, &mut out_l, &mut out_r)?;
        for (&l, &r) in out_l.iter().zip(&out_r) {
            if !l.is_finite() || !r.is_finite() {
                all_finite = false;
            } else {
                max_abs = max_abs.max(f64::from(l.abs())).max(f64::from(r.abs()));
            }
        }
    }

    Ok(ExtremeCornerDcReport {
        corners_tested: corners.len(),
        max_abs_dc: max_abs,
        passed: all_finite && max_abs <= ZERO_DC_CORNER_MAX_ABS,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_vm::bin::{ControlBusV5Wire, DnamBinBuildInput, encode_dnam_bin};

    #[test]
    fn test_v5_dynamic_bounds_and_zero_dc_corner_audit() {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        let mut gra = GraWeights::<GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE>::zeros(
            GraTierProfile::Ultra,
        );
        gra.active = true;
        gra.xi_dim = 1;
        gra.v_proto[1][12] = -2.5;
        gra.v_proto[2][12] = 3.0;
        gra.enforce_anchor_invariant();
        a0.control_bus = ControlBusV5Wire::from_gra_weights(&gra, [0.0; 4], [0.0; 4], 1.0).unwrap();

        let bin = encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: 0,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 128,
            dc_blocker_pole_5hz: dnam_vm::math::TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 10.0,
            switch_xfade_samples: 64,
            content_hash_prefix: [0; 8],
            controls: &[],
            tsyn: &[],
            arena0: &a0,
            arena1: None,
            arena2: None,
            arena3: None,
        })
        .unwrap();
        let view = DnamBinView::parse(&bin).unwrap();
        let b = compute_dynamic_excursion_bounds_32(&view);
        assert!((b[12] - 3.0).abs() < 1.0e-3);

        let mut bus =
            ControlBus::<DefaultMathBackend>::from_dnam_bin_owned(&view, Tier::Lite, 48_000.0)
                .unwrap();
        let (st, zs) = eval_static_control_bus_targets(&mut bus, &[]).unwrap();
        assert!(st.iter().all(|&v| v == 0.0));
        assert!(zs.iter().all(|&v| v == 0.0));

        let rep = check_corner_dynamic_stability(&view, Tier::Lite, &st, &zs, &b, true);
        assert!(rep.passed());

        let dc = verify_extreme_corners_zero_dc_256(&bin, Tier::Lite, 48_000.0).unwrap();
        assert!(dc.passed);
        assert_eq!(dc.corners_tested, 1);
    }
}
