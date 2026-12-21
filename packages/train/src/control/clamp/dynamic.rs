//! SONA v5.0 unified Arena 0 `ControlBusAfarsV5Wire` dynamic excursion bounds, corner dynamic
//! stability auditing (`NW-PANAMA` exclusion checks), and `256`-frame extreme-corner zero-DC
//! verification (`ADR-0030`, `ref[train.audit.phase3.clamp-dynamic]`,
//! `ref[train.audit.phase2.clamp-rail]`).

use dnam_kernels::TANK_MAX_G_LIN_F32;
use dnam_vm::bin::{
    AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind, DnamBinView, OpTQuadParam,
    TransportQuadWire, strip_dnam_bin_to_tier,
};
use dnam_vm::control::{ControlClampDescriptor, audit_afars_bibo_f32, eval_afars_wire_point_f32};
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
        self.is_pafa_exclusion()
    }

    /// Returns `true` when this violation triggers `PAFA` candidate exclusion `(c)`.
    #[inline]
    #[must_use]
    pub const fn is_pafa_exclusion(&self) -> bool {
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

/// Computes worst-case per-target dynamic excursion bounds `[delta_i; 128]` from unified Arena 0
/// `ControlBusAfarsV5Wire` at `view.retained_tier`.
#[must_use]
pub fn compute_dynamic_excursion_bounds_afars(view: &DnamBinView<'_>) -> [f64; AFARS_MAX_TARGETS] {
    compute_dynamic_excursion_bounds_afars_for_tier(view, view.retained_tier)
}

/// Computes worst-case per-target dynamic excursion bounds `[delta_i; 128]` for a requested
/// [`Tier`] from unified Arena 0 `ControlBusAfarsV5Wire` via `< 1.5 us` Bernstein BIBO audit.
#[must_use]
pub fn compute_dynamic_excursion_bounds_afars_for_tier(
    view: &DnamBinView<'_>,
    tier: Tier,
) -> [f64; AFARS_MAX_TARGETS] {
    let mut bounds = [0.0_f64; AFARS_MAX_TARGETS];
    let wire = &view.arena0.control_bus;
    if !wire.is_active() {
        return bounds;
    }
    let descs: Vec<ControlClampDescriptor> = view
        .control_descriptors
        .iter()
        .map(ControlClampDescriptor::from_wire)
        .collect();
    let rep = audit_afars_bibo_f32(wire, &descs, tier, MIN_DELAY_STANDALONE_SAMP as f32);
    for slot in 0..rep.active_targets.min(AFARS_MAX_TARGETS) {
        let dyn_hi = (f64::from(rep.total_max[slot]) - f64::from(rep.stat_max[slot])).max(0.0);
        let dyn_lo = (f64::from(rep.stat_min[slot]) - f64::from(rep.total_min[slot])).max(0.0);
        let d = dyn_hi.max(dyn_lo);
        bounds[slot] = if d.is_finite() { d } else { 0.0 };
    }
    bounds
}

/// Evaluates pure static (`q2 = q3 = 0`) `AFARS` targets `(targets[128], z_head[8])`
/// after `3-Phase` clamping `updates = &[(wire_ctrl_idx, phys_val)]`.
pub fn eval_static_control_bus_targets(
    view: &DnamBinView<'_>,
    tier: Tier,
    updates: &[(usize, f32)],
) -> Result<([f32; AFARS_MAX_TARGETS], [f32; AFARS_Z_HEAD_DIM]), TrainError> {
    let n_wire = view.control_descriptors.len();
    let p = n_wire.min(16);
    let mut descs = [ControlClampDescriptor::default(); 16];
    let mut raw = [0.0_f32; 16];
    for i in 0..p {
        descs[i] = ControlClampDescriptor::from_wire(&view.control_descriptors[i]);
        raw[i] = descs[i].default_val;
    }
    for &(idx, val) in updates {
        if idx >= n_wire {
            return Err(TrainError::InvalidControlSpec {
                context: "eval_static_control_bus_targets",
                detail: "control index out of range",
            });
        }
        if idx < p {
            raw[idx] = val;
        }
    }
    let mut clamped = [0.0_f32; 16];
    let mut u_norm = [0.0_f32; 16];
    let mut sw_opts = [0_u8; 16];
    if p > 0 {
        ControlClampDescriptor::clamp_and_normalize_all(
            &descs[..p],
            p,
            &raw[..p],
            &mut clamped[..p],
            &mut u_norm[..p],
            &mut sw_opts[..p],
        );
    }
    let wire = &view.arena0.control_bus;
    if !wire.is_active() {
        return Ok(([0.0; AFARS_MAX_TARGETS], [0.0; AFARS_Z_HEAD_DIM]));
    }
    Ok(eval_afars_wire_point_f32(
        wire,
        tier.index(),
        &sw_opts,
        &u_norm,
        &[0.0; 8],
        &[0.0; 4],
    ))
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
    static_targets: &[f32; AFARS_MAX_TARGETS],
    dyn_excursion: &[f64; AFARS_MAX_TARGETS],
    crossbar_coupled: bool,
) -> DynamicCornerAuditReport {
    let mut violations = Vec::new();
    let tau_floor = if crossbar_coupled {
        MIN_DELAY_CROSSBAR_SAMP
    } else {
        MIN_DELAY_STANDALONE_SAMP
    };
    let quads = collect_active_transport_quads(view, tier);
    let wire = &view.arena0.control_bus;
    let n_targets = usize::from(wire.hdr.tier_target_end[tier.index()]).min(AFARS_MAX_TARGETS);

    let mut q_g_stat = [0.0_f64; 4];
    let mut q_g_dyn = [0.0_f64; 4];
    let mut q_damp_stat = [0.0_f64; 4];
    let mut q_damp_dyn = [0.0_f64; 4];
    let mut q_doct_stat = [0.0_f64; 4];
    let mut q_doct_dyn = [0.0_f64; 4];
    let mut q_dsamp_stat = [0.0_f64; 4];
    let mut q_dsamp_dyn = [0.0_f64; 4];
    let mut q_lfo_oct_stat = [0.0_f64; 4];
    let mut q_lfo_oct_dyn = [0.0_f64; 4];
    let mut q_span_oct_stat = [0.0_f64; 4];
    let mut q_span_oct_dyn = [0.0_f64; 4];

    if wire.is_active() {
        for slot in 0..n_targets {
            let Some(AfarsTargetKind::OpTQuad { quad, param }) =
                AfarsTargetId(wire.target_ids[slot].get()).decode()
            else {
                continue;
            };
            let q = usize::from(quad);
            if q >= 4 {
                continue;
            }
            let st = f64::from(static_targets[slot]);
            let dy = dyn_excursion[slot].abs();
            match param {
                OpTQuadParam::GLoop => {
                    q_g_stat[q] += st;
                    q_g_dyn[q] += dy;
                }
                OpTQuadParam::DampPole => {
                    q_damp_stat[q] += st;
                    q_damp_dyn[q] += dy;
                }
                OpTQuadParam::DelayOct => {
                    q_doct_stat[q] += st;
                    q_doct_dyn[q] += dy;
                }
                OpTQuadParam::DelaySamp => {
                    q_dsamp_stat[q] += st;
                    q_dsamp_dyn[q] += dy;
                }
                OpTQuadParam::LfoDepthOct => {
                    q_lfo_oct_stat[q] += st;
                    q_lfo_oct_dyn[q] += dy;
                }
                OpTQuadParam::RampSpanOct => {
                    q_span_oct_stat[q] += st;
                    q_span_oct_dyn[q] += dy;
                }
                _ => {}
            }
        }
    }

    for (q_idx, tq) in quads.iter().enumerate() {
        let g_base = f64::from(tq.g_loop.get());
        let g_hi = (g_base + q_g_stat[q_idx] + q_g_dyn[q_idx]).abs();
        let g_lo = (g_base + q_g_stat[q_idx] - q_g_dyn[q_idx]).abs();
        let g_eff = g_hi.max(g_lo);
        if g_eff > DYNAMIC_G_LOOP_MAX {
            violations.push(DynamicCornerViolation::TransportLoopGain {
                quad_index: q_idx,
                g_loop_eff: g_eff,
                max_allowed: DYNAMIC_G_LOOP_MAX,
            });
        }

        let damp_base = f64::from(tq.damp_pole.get());
        let damp_eff = damp_base + q_damp_stat[q_idx] + q_damp_dyn[q_idx];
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
        let min_scale = 2.0_f64.powf((q_doct_stat[q_idx] - q_doct_dyn[q_idx]).clamp(-3.0, 3.0));
        let lfo_scale =
            2.0_f64.powf((q_lfo_oct_stat[q_idx] + q_lfo_oct_dyn[q_idx]).clamp(-4.0, 4.0));
        let span_scale =
            2.0_f64.powf((q_span_oct_stat[q_idx] + q_span_oct_dyn[q_idx]).clamp(-2.0, 2.0));
        for lane in 0..4 {
            let base_d = f64::from(tq.delay_samples[lane].get());
            let lfo_d = f64::from(dnam_kernels::fp16_to_f32(tq.lfo_depths_fp16[lane].get())).abs()
                * lfo_scale;
            let span_d = 0.5 * f64::from(tq.ramp_spans_samples[lane].get()).abs() * span_scale;
            let tau_min =
                base_d * min_scale + (q_dsamp_stat[q_idx] - q_dsamp_dyn[q_idx]) - lfo_d - span_d;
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
    use dnam_kernels::f32_to_fp16;
    use dnam_vm::bin::{
        AfarsDynTermWire, ControlBusAfarsV5Wire, DnamBinBuildInput, encode_dnam_bin,
    };
    use zerocopy::byteorder::little_endian::{F32, U16};

    #[test]
    fn test_v5_afars_dynamic_bounds_and_zero_dc_corner_audit() {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        let mut wire = ControlBusAfarsV5Wire::active_empty();
        wire.hdr.num_targets = 1;
        wire.target_ids[0] = U16::new(
            AfarsTargetId::encode(AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DelaySamp,
            })
            .unwrap()
            .0,
        );
        wire.hdr.lfo_active_mask = 1;
        wire.hdr.lfo_base_hz[0] = F32::new(2.0);
        wire.hdr.dyn_gate_base_fp16[0] = U16::new(f32_to_fp16(1.0));
        wire.hdr.num_dyn_terms = 1;
        wire.dyn_terms[0] = AfarsDynTermWire {
            target_slot: 0,
            dyn_ch: 0,
            weight_fp16: U16::new(f32_to_fp16(2.5)),
        };
        wire.recompute_tier_target_ends().unwrap();
        a0.control_bus = wire;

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
        let b = compute_dynamic_excursion_bounds_afars(&view);
        assert!((b[0] - 2.5).abs() < 1.0e-2);

        let (st, zh) = eval_static_control_bus_targets(&view, Tier::Lite, &[]).unwrap();
        assert!(st.iter().all(|&v| v == 0.0));
        assert!(zh.iter().all(|&v| v == 0.0));

        let rep = check_corner_dynamic_stability(&view, Tier::Lite, &st, &b, true);
        assert!(rep.passed());

        let dc = verify_extreme_corners_zero_dc_256(&bin, Tier::Lite, 48_000.0).unwrap();
        assert!(dc.passed);
        assert_eq!(dc.corners_tested, 1);
    }
}
