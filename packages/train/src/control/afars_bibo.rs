//! Post-`fp16` cubic-Bernstein convex-box BIBO / Lyapunov / passive-feedback (`||G_loop|| < 1`)
//! projector, Fritsch–Carlson monotone slope limiter, and `3-Phase` unobserved control clamping
//! for unified Arena 0 [`ControlBusAfarsV5Wire`] (`ADR-0030`, `REQ-5.6`,
//! `ref[dsp.ctrl.afars.bibo-convex-hull]`, `ref[train.audit.phase1.clamp-stability]`).

mod bases;

pub use bases::{
    build_afars_physical_bases_from_model, build_afars_physical_bases_from_view,
    enforce_fritsch_carlson_slopes_f32,
};

use bases::{MIN_TPT_K_F32, decode_fp16_clean};

use dnam_kernels::{MAX_LTV_TPT_K_BASE, f32_to_fp16};
use dnam_vm::Tier;
use dnam_vm::bin::{
    AFARS_DYN_CHANNELS, AFARS_FLAG_ACTIVE, AFARS_MAX_CURVES_1D, AFARS_MAX_KNOTS, AFARS_MAX_TARGETS,
    AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind, ControlBusAfarsV5Wire,
    ControlClampDescriptorWire, OpTQuadParam, StripLParam,
};
use dnam_vm::control::{
    AfarsBiboReportF32, AfarsPhysicalBasesF32, ControlClampDescriptor,
    audit_afars_bibo_with_bases_f32,
};
use zerocopy::byteorder::little_endian::U16;

use crate::control::clamp::dynamic::{
    DYNAMIC_ALLPASS_G_MAX, DYNAMIC_DAMP_POLE_MAX, DYNAMIC_G_LOOP_MAX,
};
use crate::error::TrainError;

/// Conservative `fp16` + `NR3` safety slack factor (`0.997`) guaranteeing projected `AFARS`
/// weights stay strictly inside `dnam_vm::audit_afars_bibo_with_bases_f32` after `fp16` rounding.
pub const AFARS_BIBO_FP16_SAFETY_MARGIN: f32 = 0.997_f32;
/// Maximum allowed `|z_head[m]|` excursion matching `dnam_vm::control::afars::bibo::certify`.
pub const AFARS_MAX_Z_HEAD_ABS_F32: f32 = 64.0_f32;
/// Maximum projection iterations before zeroing stubborn zero-headroom slots.
const MAX_BIBO_PROJ_ITERS: usize = 8;

const _: () = assert!(AFARS_BIBO_FP16_SAFETY_MARGIN > 0.99 && AFARS_BIBO_FP16_SAFETY_MARGIN < 1.0);
const _: () = assert!(AFARS_MAX_Z_HEAD_ABS_F32 == 64.0);
const _: () = assert!(MAX_BIBO_PROJ_ITERS >= 4);

/// Summary returned by [`project_afars_wire_bibo_in_place`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AfarsBiboProjectionReport {
    /// Count of active target slots whose deltas were rescaled for BIBO/Lyapunov/passivity bounds.
    pub projected_targets: usize,
    /// Minimum multiplicative scale applied across all active targets (`1.0` if untouched).
    pub min_scale: f32,
    /// Number of unobserved switch rows zeroed by `3-Phase` control clamping.
    pub clamped_switch_rows: usize,
    /// Number of unobserved 1D curves zeroed by `3-Phase` control clamping.
    pub clamped_curves: usize,
    /// Number of unobserved 2D/3D cliques zeroed by `3-Phase` control clamping.
    pub clamped_cliques: usize,
    /// Authoritative `< 1.5 us` `dnam-vm` Bernstein convex-box BIBO audit report (`is_bibo_safe == true`).
    pub vm_report: AfarsBiboReportF32,
}

#[inline]
fn fp16_clean(v: f32) -> U16 {
    if !v.is_finite() || v == 0.0 {
        U16::new(0)
    } else {
        U16::new(f32_to_fp16(v))
    }
}

fn effective_slot_bounds(
    kind: AfarsTargetKind,
    min_tau_samp: f32,
    bases: Option<&AfarsPhysicalBasesF32>,
) -> (f32, f32) {
    let (mut lo, mut hi) = AfarsTargetId::canonical_delta_bounds_for_kind(kind, min_tau_samp);
    if let Some(pb) = bases {
        match kind {
            AfarsTargetKind::StripL {
                strip,
                stage,
                lane,
                param: StripLParam::K,
            } => {
                let kb =
                    pb.strip_l_k_base[usize::from(strip)][usize::from(stage)][usize::from(lane)];
                lo = lo.max(MIN_TPT_K_F32 - kb);
                hi = hi.min(MAX_LTV_TPT_K_BASE - kb);
            }
            AfarsTargetKind::OpTQuad { quad, param } => {
                let q = usize::from(quad);
                match param {
                    OpTQuadParam::GLoop => {
                        let gb = pb.quad_g_loop_base[q];
                        let lim = DYNAMIC_G_LOOP_MAX as f32;
                        lo = lo.max(-lim - gb);
                        hi = hi.min(lim - gb);
                    }
                    OpTQuadParam::DampPole => {
                        let db = pb.quad_damp_pole_base[q];
                        lo = lo.max(-db);
                        hi = hi.min((DYNAMIC_DAMP_POLE_MAX as f32) - db);
                    }
                    OpTQuadParam::AllpassG => {
                        let lim = DYNAMIC_ALLPASS_G_MAX as f32;
                        for &ab in &pb.quad_allpass_g_base[q] {
                            lo = lo.max(-lim - ab);
                            hi = hi.min(lim - ab);
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    if lo > 0.0 {
        lo = 0.0;
    }
    if hi < 0.0 {
        hi = 0.0;
    }
    (lo, hi)
}

fn scale_target_slot_in_wire(wire: &mut ControlBusAfarsV5Wire, slot: usize, scale: f32) {
    let n_sw = usize::from(wire.hdr.num_sw_rows).min(wire.sw_rows.len());
    for row in &mut wire.sw_rows[..n_sw] {
        let v = decode_fp16_clean(row.deltas_fp16[slot]) * scale;
        row.deltas_fp16[slot] = fp16_clean(v);
    }
    let n_terms1d = usize::from(wire.hdr.num_terms_1d).min(wire.terms_1d.len());
    let n_curves = usize::from(wire.hdr.num_curves_1d).min(AFARS_MAX_CURVES_1D);
    for term in &mut wire.terms_1d[..n_terms1d] {
        if usize::from(term.target_slot) != slot {
            continue;
        }
        let c_idx = usize::from(term.curve_idx);
        let anchor_idx = if c_idx < n_curves {
            usize::from(wire.curves_1d[c_idx].anchor_idx).min(AFARS_MAX_KNOTS - 1)
        } else {
            0
        };
        for k in 0..AFARS_MAX_KNOTS {
            let yv = if k == anchor_idx {
                0.0
            } else {
                decode_fp16_clean(term.y_knots_fp16[k]) * scale
            };
            let sv = decode_fp16_clean(term.s_knots_fp16[k]) * scale;
            term.y_knots_fp16[k] = fp16_clean(yv);
            term.s_knots_fp16[k] = fp16_clean(sv);
        }
    }
    let n_cterms = usize::from(wire.hdr.num_clique_terms).min(wire.clique_terms.len());
    for term in &mut wire.clique_terms[..n_cterms] {
        if usize::from(term.target_slot) != slot {
            continue;
        }
        let c_idx = usize::from(term.clique_idx);
        let max_o = if c_idx < wire.cliques.len() && wire.cliques[c_idx].arity == 2 {
            4
        } else {
            8
        };
        for o in 0..8 {
            let cv = if o < max_o {
                decode_fp16_clean(term.coeffs_fp16[o]) * scale
            } else {
                0.0
            };
            term.coeffs_fp16[o] = fp16_clean(cv);
        }
    }
    let n_dyn = usize::from(wire.hdr.num_dyn_terms).min(wire.dyn_terms.len());
    for edge in &mut wire.dyn_terms[..n_dyn] {
        if usize::from(edge.target_slot) == slot {
            let w = decode_fp16_clean(edge.weight_fp16) * scale;
            edge.weight_fp16 = fp16_clean(w);
        }
    }
}

fn scale_z_head_mode_in_wire(wire: &mut ControlBusAfarsV5Wire, mode: usize, scale: f32) {
    let n_sw = usize::from(wire.hdr.num_sw_rows).min(wire.sw_rows.len());
    for r in 0..n_sw {
        let v = decode_fp16_clean(wire.sw_z_head_fp16[r][mode]) * scale;
        wire.sw_z_head_fp16[r][mode] = fp16_clean(v);
    }
    let n_curves = usize::from(wire.hdr.num_curves_1d).min(wire.curve1d_z_head_fp16.len());
    for c in 0..n_curves {
        let anchor_idx = usize::from(wire.curves_1d[c].anchor_idx).min(AFARS_MAX_KNOTS - 1);
        for k in 0..AFARS_MAX_KNOTS {
            let yv = if k == anchor_idx {
                0.0
            } else {
                decode_fp16_clean(wire.curve1d_z_head_fp16[c][k][mode]) * scale
            };
            let sv = decode_fp16_clean(wire.curve1d_z_head_fp16[c][5 + k][mode]) * scale;
            wire.curve1d_z_head_fp16[c][k][mode] = fp16_clean(yv);
            wire.curve1d_z_head_fp16[c][5 + k][mode] = fp16_clean(sv);
        }
    }
    let n_cliques = usize::from(wire.hdr.num_cliques).min(wire.cliques.len());
    for c in 0..n_cliques {
        let max_o = if wire.cliques[c].arity == 2 { 4 } else { 8 };
        for o in 0..8 {
            let cv = if o < max_o {
                decode_fp16_clean(wire.clique_z_head_fp16[c][o][mode]) * scale
            } else {
                0.0
            };
            wire.clique_z_head_fp16[c][o][mode] = fp16_clean(cv);
        }
    }
    for ch in 0..AFARS_DYN_CHANNELS {
        let w = decode_fp16_clean(wire.dyn_z_head_fp16[ch][mode]) * scale;
        wire.dyn_z_head_fp16[ch][mode] = fp16_clean(w);
    }
}

fn clamp_unobserved_controls_in_wire(
    wire: &mut ControlBusAfarsV5Wire,
    descriptors: &[ControlClampDescriptorWire],
) -> (usize, usize, usize) {
    let mut range_locked = [false; 16];
    for (idx, desc) in descriptors.iter().take(16).enumerate() {
        if desc.ctrl_kind == 0 {
            let lo = desc.safe_min_base.get();
            let hi = desc.safe_max_base.get();
            let varying = lo.is_finite() && hi.is_finite() && hi > lo && desc.lobatto_degree > 0;
            range_locked[idx] = !varying;
        }
    }

    // 1. Zero switch rows matching any unobserved switch option (`active_options_mask`).
    let mut clamped_sw = 0_usize;
    let n_sw = usize::from(wire.hdr.num_sw_rows).min(wire.sw_rows.len());
    for r in 0..n_sw {
        let mask = wire.sw_rows[r].match_mask.get();
        let mut unobserved = false;
        for (idx, desc) in descriptors.iter().take(16).enumerate() {
            if (mask & (1_u16 << idx)) != 0 && desc.ctrl_kind == 1 {
                let opt = wire.sw_rows[r].match_opts[idx];
                let active_bits = desc.active_options_mask.get();
                if opt >= 16 || (active_bits & (1_u16 << opt)) == 0 {
                    unobserved = true;
                    break;
                }
            }
        }
        if unobserved {
            wire.sw_rows[r].deltas_fp16.fill(U16::new(0));
            wire.sw_z_head_fp16[r].fill(U16::new(0));
            clamped_sw += 1;
        }
    }

    // 2. Zero 1D curves on unobserved/locked range controls (or invalid switch condition).
    let mut clamped_curves = 0_usize;
    let n_curves = usize::from(wire.hdr.num_curves_1d).min(AFARS_MAX_CURVES_1D);
    let n_terms1d = usize::from(wire.hdr.num_terms_1d).min(wire.terms_1d.len());
    for c in 0..n_curves {
        let ctrl_idx = usize::from(wire.curves_1d[c].ctrl_idx);
        let cond_sw = usize::from(wire.curves_1d[c].cond_sw_ctrl);
        let cond_unobs =
            if cond_sw < descriptors.len().min(16) && descriptors[cond_sw].ctrl_kind == 1 {
                let opt_mask = wire.curves_1d[c].cond_sw_opt_mask.get();
                opt_mask != 0 && (opt_mask & descriptors[cond_sw].active_options_mask.get()) == 0
            } else {
                false
            };
        if (ctrl_idx < 16 && range_locked[ctrl_idx]) || cond_unobs {
            for term in &mut wire.terms_1d[..n_terms1d] {
                if usize::from(term.curve_idx) == c {
                    term.y_knots_fp16.fill(U16::new(0));
                    term.s_knots_fp16.fill(U16::new(0));
                }
            }
            if c < wire.curve1d_z_head_fp16.len() {
                wire.curve1d_z_head_fp16[c] = [[U16::new(0); AFARS_Z_HEAD_DIM]; 10];
            }
            clamped_curves += 1;
        }
    }

    // 3. Zero 2D/3D cliques touching any unobserved/locked range control.
    let mut clamped_cliques = 0_usize;
    let n_cliques = usize::from(wire.hdr.num_cliques).min(wire.cliques.len());
    let n_cterms = usize::from(wire.hdr.num_clique_terms).min(wire.clique_terms.len());
    for c in 0..n_cliques {
        let arity = usize::from(wire.cliques[c].arity).min(3);
        let locked = (0..arity).any(|a| {
            let ci = usize::from(wire.cliques[c].ctrl_indices[a]);
            ci < 16 && range_locked[ci]
        });
        if locked {
            for term in &mut wire.clique_terms[..n_cterms] {
                if usize::from(term.clique_idx) == c {
                    term.coeffs_fp16.fill(U16::new(0));
                }
            }
            wire.clique_z_head_fp16[c] = [[U16::new(0); AFARS_Z_HEAD_DIM]; 8];
            clamped_cliques += 1;
        }
    }

    (clamped_sw, clamped_curves, clamped_cliques)
}

/// Sanitizes finiteness, applies `3-Phase` unobserved control clamping, enforces Fritsch–Carlson
/// cubic Hermite slope bounds and origin-anchor invariants, and projects [`ControlBusAfarsV5Wire`]
/// onto the exact `< 1.5 us` `dnam_vm::audit_afars_bibo_with_bases_f32` convex-box BIBO /
/// Lyapunov / passive-feedback domain (`ref[dsp.ctrl.afars.bibo-convex-hull]`,
/// `ref[train.audit.phase1.clamp-stability]`).
pub fn project_afars_wire_bibo_in_place(
    wire: &mut ControlBusAfarsV5Wire,
    descriptors: &[ControlClampDescriptorWire],
    active_tier: Tier,
    min_tau_samp: f32,
    bases: Option<&AfarsPhysicalBasesF32>,
) -> Result<AfarsBiboProjectionReport, TrainError> {
    if (wire.hdr.flags & AFARS_FLAG_ACTIVE) == 0 {
        let descs: Vec<ControlClampDescriptor> = descriptors
            .iter()
            .map(ControlClampDescriptor::from_wire)
            .collect();
        let vm_report =
            audit_afars_bibo_with_bases_f32(wire, &descs, active_tier, min_tau_samp, bases);
        return Ok(AfarsBiboProjectionReport {
            projected_targets: 0,
            min_scale: 1.0,
            clamped_switch_rows: 0,
            clamped_curves: 0,
            clamped_cliques: 0,
            vm_report,
        });
    }

    wire.recompute_tier_target_ends()?;
    let (clamped_switch_rows, clamped_curves, clamped_cliques) =
        clamp_unobserved_controls_in_wire(wire, descriptors);

    // Enforce origin anchor `y_knots[anchor_idx] === 0.0` and Fritsch-Carlson slopes on all 1D terms.
    let n_curves = usize::from(wire.hdr.num_curves_1d).min(AFARS_MAX_CURVES_1D);
    let n_terms1d = usize::from(wire.hdr.num_terms_1d).min(wire.terms_1d.len());
    for term in &mut wire.terms_1d[..n_terms1d] {
        let c_idx = usize::from(term.curve_idx);
        if c_idx >= n_curves {
            continue;
        }
        let ch = &wire.curves_1d[c_idx];
        let n_k = usize::from(ch.num_knots).clamp(2, AFARS_MAX_KNOTS);
        let anchor_idx = usize::from(ch.anchor_idx).min(n_k - 1);
        let knots = ch.knots_norm.map(|k| k.get());
        let mut y = term.y_knots_fp16.map(decode_fp16_clean);
        let mut s = term.s_knots_fp16.map(decode_fp16_clean);
        y[anchor_idx] = 0.0;
        for k in n_k..AFARS_MAX_KNOTS {
            y[k] = 0.0;
            s[k] = 0.0;
        }
        enforce_fritsch_carlson_slopes_f32(&knots, n_k, &y, &mut s);
        for k in 0..AFARS_MAX_KNOTS {
            term.y_knots_fp16[k] = if k == anchor_idx {
                U16::new(0)
            } else {
                fp16_clean(y[k])
            };
            term.s_knots_fp16[k] = fp16_clean(s[k]);
        }
    }
    for c in 0..n_curves.min(wire.curve1d_z_head_fp16.len()) {
        let ch = &wire.curves_1d[c];
        let n_k = usize::from(ch.num_knots).clamp(2, AFARS_MAX_KNOTS);
        let anchor_idx = usize::from(ch.anchor_idx).min(n_k - 1);
        let knots = ch.knots_norm.map(|k| k.get());
        for m in 0..AFARS_Z_HEAD_DIM {
            let mut y = [0.0_f32; AFARS_MAX_KNOTS];
            let mut s = [0.0_f32; AFARS_MAX_KNOTS];
            for k in 0..n_k {
                y[k] = if k == anchor_idx {
                    0.0
                } else {
                    decode_fp16_clean(wire.curve1d_z_head_fp16[c][k][m])
                };
                s[k] = decode_fp16_clean(wire.curve1d_z_head_fp16[c][5 + k][m]);
            }
            enforce_fritsch_carlson_slopes_f32(&knots, n_k, &y, &mut s);
            for k in 0..AFARS_MAX_KNOTS {
                wire.curve1d_z_head_fp16[c][k][m] = if k == anchor_idx {
                    U16::new(0)
                } else {
                    fp16_clean(y[k])
                };
                wire.curve1d_z_head_fp16[c][5 + k][m] = fp16_clean(s[k]);
            }
        }
    }

    let descs: Vec<ControlClampDescriptor> = descriptors
        .iter()
        .map(ControlClampDescriptor::from_wire)
        .collect();
    let mut touched_slots = [false; AFARS_MAX_TARGETS];
    let mut min_scale = 1.0_f32;

    let mut rep = audit_afars_bibo_with_bases_f32(wire, &descs, active_tier, min_tau_samp, bases);
    for iter in 0..MAX_BIBO_PROJ_ITERS {
        if rep.is_bibo_safe {
            break;
        }
        let n_active = rep.active_targets.min(AFARS_MAX_TARGETS);
        let final_pass = iter + 1 == MAX_BIBO_PROJ_ITERS;

        // 1. Project violating target slots onto canonical + physical base bounds.
        for slot in 0..n_active {
            if !rep.violating_slots[slot] {
                continue;
            }
            let tid = AfarsTargetId(wire.target_ids[slot].get());
            let scale = if let Some(kind) = tid.decode() {
                let (lo_lim, hi_lim) = effective_slot_bounds(kind, min_tau_samp, bases);
                let t_lo = rep.total_min[slot];
                let t_hi = rep.total_max[slot];
                let mut r = 1.0_f32;
                if !t_lo.is_finite() || !t_hi.is_finite() || final_pass {
                    0.0_f32
                } else {
                    if t_lo < lo_lim {
                        r = r.min(if lo_lim < 0.0 && t_lo < 0.0 {
                            (lo_lim / t_lo).clamp(0.0, 1.0)
                        } else {
                            0.0
                        });
                    }
                    if t_hi > hi_lim {
                        r = r.min(if hi_lim > 0.0 && t_hi > 0.0 {
                            (hi_lim / t_hi).clamp(0.0, 1.0)
                        } else {
                            0.0
                        });
                    }
                    let scaled = (r * AFARS_BIBO_FP16_SAFETY_MARGIN).clamp(0.0, 0.995);
                    if scaled < 1.0e-4 { 0.0 } else { scaled }
                }
            } else {
                0.0
            };
            scale_target_slot_in_wire(wire, slot, scale);
            touched_slots[slot] = true;
            min_scale = min_scale.min(scale);
        }

        // 2. Project any quad delay-floor violation by shrinking delay/LFO/span slots on that quad.
        for q in 0..4 {
            if !rep.quad_delay_floor_violated[q] {
                continue;
            }
            let shrink = if final_pass { 0.0_f32 } else { 0.5_f32 };
            for slot in 0..n_active {
                if let Some(AfarsTargetKind::OpTQuad { quad, param }) =
                    AfarsTargetId(wire.target_ids[slot].get()).decode()
                    && usize::from(quad) == q
                    && matches!(
                        param,
                        OpTQuadParam::DelayOct
                            | OpTQuadParam::DelaySamp
                            | OpTQuadParam::LfoDepthOct
                            | OpTQuadParam::RampSpanOct
                    )
                {
                    scale_target_slot_in_wire(wire, slot, shrink);
                    touched_slots[slot] = true;
                    min_scale = min_scale.min(shrink);
                }
            }
        }

        // 3. Project dense `z_head[0..8]` modes exceeding `[-64, +64]`.
        for m in 0..AFARS_Z_HEAD_DIM {
            let max_abs = rep.z_head_min[m].abs().max(rep.z_head_max[m].abs());
            if !max_abs.is_finite() || max_abs > AFARS_MAX_Z_HEAD_ABS_F32 {
                let scale = if !max_abs.is_finite() || final_pass {
                    0.0_f32
                } else {
                    ((AFARS_MAX_Z_HEAD_ABS_F32 / max_abs) * AFARS_BIBO_FP16_SAFETY_MARGIN)
                        .clamp(0.0, 0.995)
                };
                scale_z_head_mode_in_wire(wire, m, scale);
                min_scale = min_scale.min(scale);
            }
        }

        rep = audit_afars_bibo_with_bases_f32(wire, &descs, active_tier, min_tau_samp, bases);
    }

    wire.validate()?;
    let projected_targets = touched_slots.iter().filter(|&&b| b).count();
    Ok(AfarsBiboProjectionReport {
        projected_targets,
        min_scale,
        clamped_switch_rows,
        clamped_curves,
        clamped_cliques,
        vm_report: rep,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::clamp::{
        ControlKindSpec, ControlSpec, StageStabilityConstraint, audit_phase1_controls,
    };
    use crate::solver::model::SonaV5ModelF64;
    use dnam_vm::bin::{AfarsSpline1DTermWire, AfarsSwitchRowWire, StripSParam};
    use zerocopy::FromZeros;

    /// verify[dsp.ctrl.afars.bibo-convex-hull]
    /// verify[train.audit.phase1.clamp-stability]
    /// verify[train.audit.phase1.clamp-range]
    /// verify[train.audit.phase1.clamp-switch]
    /// verify[dsp.ctrl.range.f32-rank-bounds]
    /// verify[dsp.ctrl.afars.rational-and-cliques]
    #[test]
    fn test_afars_bibo_projection_enforces_bernstein_box_and_3phase_unobserved_clamps() {
        let specs = vec![
            ControlSpec {
                kind: ControlKindSpec::Range {
                    declared_min: 0.0,
                    declared_max: 1.0,
                    default_val: 0.5,
                    obs_min: 0.0,
                    obs_max: 1.0,
                    unique_values: 5,
                    lobatto_anchors: [0.0, 0.5, 1.0],
                },
            },
            // Unobserved range knob (obs_min == obs_max) -> 3-Phase clamp must zero its 1D curve.
            ControlSpec {
                kind: ControlKindSpec::Range {
                    declared_min: 0.0,
                    declared_max: 1.0,
                    default_val: 0.5,
                    obs_min: 0.5,
                    obs_max: 0.5,
                    unique_values: 1,
                    lobatto_anchors: [0.5, 0.5, 0.5],
                },
            },
            // Switch where option 2 was never observed -> 3-Phase clamp must zero its switch row.
            ControlSpec {
                kind: ControlKindSpec::Switch {
                    num_options: 3,
                    default_opt: 0,
                    declared_mask: 0b111,
                    observed_mask: 0b011,
                },
            },
        ];
        let p1 = audit_phase1_controls(&specs, &StageStabilityConstraint::default()).unwrap();

        let mut wire = ControlBusAfarsV5Wire::active_empty();
        wire.hdr.switch_ctrl_mask = U16::new(1 << 2);
        wire.hdr.num_targets = 3;
        wire.target_ids[0] = U16::new(
            AfarsTargetId::encode(AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::GLoop,
            })
            .unwrap()
            .0,
        );
        wire.target_ids[1] = U16::new(
            AfarsTargetId::encode(AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::Log2Drive,
            })
            .unwrap()
            .0,
        );
        wire.target_ids[2] = U16::new(
            AfarsTargetId::encode(AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DelayOct,
            })
            .unwrap()
            .0,
        );
        wire.recompute_tier_target_ends().unwrap();

        // Curve 0 on observed knob 0 with wild GLoop & DelayOct excursion that violates BIBO.
        wire.hdr.num_curves_1d = 2;
        wire.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
            0,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.35, 0.75],
            None,
            0,
            3,
        )
        .unwrap();
        // Curve 1 on unobserved knob 1 -> must be zeroed by 3-Phase clamp.
        wire.curves_1d[1] = ControlBusAfarsV5Wire::build_curve_1d_header(
            1,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.0, 1.0],
            None,
            3,
            1,
        )
        .unwrap();

        wire.hdr.num_terms_1d = 4;
        wire.terms_1d[0] = AfarsSpline1DTermWire {
            target_slot: 0,
            curve_idx: 0,
            flags: 0,
            reserved: 0,
            y_knots_fp16: [
                fp16_clean(-0.8),
                U16::new(0),
                fp16_clean(1.5),
                U16::new(0),
                U16::new(0),
            ],
            s_knots_fp16: [
                fp16_clean(4.0),
                fp16_clean(4.0),
                fp16_clean(4.0),
                U16::new(0),
                U16::new(0),
            ],
        };
        wire.terms_1d[1] = AfarsSpline1DTermWire {
            target_slot: 1,
            curve_idx: 0,
            flags: 0,
            reserved: 0,
            y_knots_fp16: [
                fp16_clean(-5.0),
                U16::new(0),
                fp16_clean(5.0),
                U16::new(0),
                U16::new(0),
            ],
            s_knots_fp16: [
                fp16_clean(2.0),
                fp16_clean(2.0),
                fp16_clean(2.0),
                U16::new(0),
                U16::new(0),
            ],
        };
        wire.terms_1d[2] = AfarsSpline1DTermWire {
            target_slot: 2,
            curve_idx: 0,
            flags: 0,
            reserved: 0,
            y_knots_fp16: [
                fp16_clean(-2.9),
                U16::new(0),
                fp16_clean(0.5),
                U16::new(0),
                U16::new(0),
            ],
            s_knots_fp16: [U16::new(0); 5],
        };
        wire.terms_1d[3] = AfarsSpline1DTermWire {
            target_slot: 1,
            curve_idx: 1,
            flags: 0,
            reserved: 0,
            y_knots_fp16: [
                fp16_clean(-1.0),
                U16::new(0),
                fp16_clean(1.0),
                U16::new(0),
                U16::new(0),
            ],
            s_knots_fp16: [U16::new(0); 5],
        };

        // Switch row 0 matches unobserved option 2 -> must be zeroed.
        wire.hdr.num_sw_rows = 1;
        let mut sw0 = AfarsSwitchRowWire::new_zeroed();
        sw0.match_mask = U16::new(1 << 2);
        sw0.match_opts[2] = 2;
        sw0.deltas_fp16[1] = fp16_clean(1.25);
        wire.sw_rows[0] = sw0;

        let mut model = SonaV5ModelF64::new(48_000.0);
        model.transport_quads[0].g_loop = 0.7;
        model.transport_quads[0].input_gains = [0.5; 4];
        model.transport_quads[0].delay_samples = [16.0; 4];
        let bases = build_afars_physical_bases_from_model(&model);

        let report = project_afars_wire_bibo_in_place(
            &mut wire,
            &p1.wire_descriptors,
            Tier::Ultra,
            5.0,
            Some(&bases),
        )
        .unwrap();

        assert!(report.vm_report.is_bibo_safe);
        assert_eq!(report.vm_report.violating_count, 0);
        assert_eq!(report.clamped_curves, 1);
        assert_eq!(report.clamped_switch_rows, 1);
        assert!(report.projected_targets >= 2);
        assert_eq!(wire.terms_1d[3].y_knots_fp16[0].get(), 0);
        assert_eq!(wire.terms_1d[3].y_knots_fp16[2].get(), 0);
        assert_eq!(wire.sw_rows[0].deltas_fp16[1].get(), 0);
        // Active quad 0 GLoop base + delta must stay strictly <= 0.999.
        assert!(bases.quad_g_loop_base[0] + report.vm_report.total_max[0] <= 0.9991);
        assert!(wire.validate().is_ok());
    }

    #[test]
    fn test_afars_bibo_projects_k_damp_allpass_cliques_dyn_edges_and_z_head_limits() {
        use dnam_vm::bin::{AfarsCliqueTermWire, AfarsDynTermWire};

        let mk_rng = |obs_lo: f64, obs_hi: f64, uniq: usize| ControlSpec {
            kind: ControlKindSpec::Range {
                declared_min: 0.0,
                declared_max: 1.0,
                default_val: 0.5,
                obs_min: obs_lo,
                obs_max: obs_hi,
                unique_values: uniq,
                lobatto_anchors: [obs_lo as f32, 0.5, obs_hi as f32],
            },
        };
        let specs = vec![
            mk_rng(0.0, 1.0, 5),
            mk_rng(0.0, 1.0, 5),
            mk_rng(0.5, 0.5, 1),
        ];
        let p1 = audit_phase1_controls(&specs, &StageStabilityConstraint::default()).unwrap();

        let mut wire = ControlBusAfarsV5Wire::active_empty();
        wire.hdr.num_targets = 4;
        let tids = [
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: StripLParam::K,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DampPole,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::AllpassG,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DelaySamp,
            },
        ];
        for (i, kind) in tids.into_iter().enumerate() {
            wire.target_ids[i] = U16::new(AfarsTargetId::encode(kind).unwrap().0);
        }
        wire.recompute_tier_target_ends().unwrap();

        wire.hdr.num_curves_1d = 1;
        wire.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
            0,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.0, 1.0],
            None,
            0,
            1,
        )
        .unwrap();
        wire.hdr.num_terms_1d = 1;
        wire.terms_1d[0] = AfarsSpline1DTermWire {
            target_slot: 3,
            curve_idx: 0,
            flags: 0,
            reserved: 0,
            y_knots_fp16: [
                fp16_clean(-14.0),
                U16::new(0),
                fp16_clean(1.0),
                U16::new(0),
                U16::new(0),
            ],
            s_knots_fp16: [U16::new(0); 5],
        };
        wire.curve1d_z_head_fp16[0][0][0] = fp16_clean(120.0);

        wire.hdr.num_cliques = 2;
        wire.cliques[0] = ControlBusAfarsV5Wire::build_clique_header(
            &[0, 1],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[1.0, 1.0],
            None,
            0,
            3,
        )
        .unwrap();
        wire.cliques[1] = ControlBusAfarsV5Wire::build_clique_header(
            &[0, 2],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[1.0, 1.0],
            None,
            3,
            1,
        )
        .unwrap();
        wire.hdr.num_clique_terms = 4;
        for (idx, (slot, ci, val)) in [(0, 0, -1.5_f32), (1, 0, 1.5), (2, 0, 1.5), (0, 1, 0.5)]
            .into_iter()
            .enumerate()
        {
            wire.clique_terms[idx] = AfarsCliqueTermWire {
                target_slot: slot,
                clique_idx: ci,
                flags: 0,
                reserved: 0,
                coeffs_fp16: [fp16_clean(val); 8],
            };
        }
        wire.clique_z_head_fp16[0][0][0] = fp16_clean(40.0);
        wire.hdr.num_dyn_terms = 1;
        wire.dyn_terms[0] = AfarsDynTermWire {
            target_slot: 1,
            dyn_ch: 0,
            weight_fp16: fp16_clean(0.8),
        };
        wire.dyn_z_head_fp16[0][0] = fp16_clean(20.0);

        let mut model = SonaV5ModelF64::new(48_000.0);
        model.strips[0].stages_l[0].k[0] = 0.5;
        model.transport_quads[0].g_loop = 0.4;
        model.transport_quads[0].damp_pole = 0.7;
        model.transport_quads[0].allpass_g = [0.6; 4];
        model.transport_quads[0].input_gains = [0.5; 4];
        model.transport_quads[0].delay_samples = [10.0; 4];
        let bases = build_afars_physical_bases_from_model(&model);

        let rep = project_afars_wire_bibo_in_place(
            &mut wire,
            &p1.wire_descriptors,
            Tier::Lite,
            5.0,
            Some(&bases),
        )
        .unwrap();
        assert!(rep.vm_report.is_bibo_safe);
        assert_eq!(rep.clamped_cliques, 1);
        assert!(rep.projected_targets >= 3);
        assert!(rep.vm_report.z_head_max[0] <= AFARS_MAX_Z_HEAD_ABS_F32 + 1.0e-3);
    }
}
