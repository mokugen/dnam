//! `< 1.5 µs` `#![no_std]` `!alloc` `0-FDIV`/`0-FSQRT` cubic-Bernstein + mutually-exclusive
//! octant + switch + `ConditionalClampRule` + `L1` `12`-channel dynamic Padé convex-box BIBO,
//! Lyapunov, `H_2`, and Zero-DC verifier (`ADR-0030`, `ref[dsp.ctrl.afars.bibo-convex-hull]`,
//! `ref[train.audit.phase1.clamp-stability]`, `ref[train.audit.phase3.clamp-dynamic]`).

#![forbid(unsafe_code)]

mod certify;
mod envelopes;

use dnam_kernels::{SONA_V5_MAX_STRIPS, SONA_V5_STAGES_L};

use crate::bin::arena_wire::afars::{
    AFARS_DYN_CHANNELS, AFARS_MAX_CLIQUES, AFARS_MAX_CURVES_1D, AFARS_MAX_TARGETS,
    AFARS_Z_HEAD_DIM, ControlBusAfarsV5Wire,
};
use crate::control::descriptor::ControlClampDescriptor;
use crate::types::Tier;

use certify::finalize_and_certify_bibo_in_place;
use envelopes::{
    AfarsEnvAccum, accumulate_clique_env, accumulate_curve_1d_env,
    accumulate_switch_row_conservative, accumulate_switch_row_exact, clique_reachable_oct_mask,
    collect_active_switches, curve_reachable_seg_mask, knob_has_cond_rules,
    normalized_bounds_for_tuple, validate_active_bibo_header,
};

/// Maximum Cartesian switch-tuple product enumerated exactly before falling back to additive hull.
const MAX_EXACT_SWITCH_TUPLES: usize = 36;

/// Optional physical base parameters for Phase 3 `[CLAMP-DYNAMIC]` joint corner certification
/// (`ref[train.audit.phase3.clamp-dynamic]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AfarsPhysicalBasesF32 {
    /// Base `TPT-SVF` damping `k_base[strip][stage][lane]` (`L_0..L_5`, default `1/sqrt(2)`).
    pub strip_l_k_base: [[[f32; 4]; SONA_V5_STAGES_L]; SONA_V5_MAX_STRIPS],
    /// Base `Op-T` bipolar loop feedback gain per quad (`[-0.9990, +0.9990]`).
    pub quad_g_loop_base: [f32; 4],
    /// Base `Op-T` HF damping pole per quad (`[0.0, 0.99995]`).
    pub quad_damp_pole_base: [f32; 4],
    /// Base `Op-T` Schroeder allpass gains per quad (`[-0.75, +0.75]`).
    pub quad_allpass_g_base: [[f32; 4]; 4],
    /// Minimum base `48 kHz` delay per quad across active lanes (`0.0` disables delay floor check).
    pub quad_min_delay_48k: [f32; 4],
    /// Maximum base LFO depth magnitude per quad (`|d_lfo|`).
    pub quad_max_lfo_depth: [f32; 4],
    /// Maximum base granular ramp span magnitude per quad (`|S_span|`).
    pub quad_max_ramp_span: [f32; 4],
    /// Causal delay floor per quad (`4.0` `v_T -> Strip` / standalone, `5.0` self-feedback).
    pub quad_delay_floor: [f32; 4],
}

impl Default for AfarsPhysicalBasesF32 {
    fn default() -> Self {
        Self {
            strip_l_k_base: [[[core::f32::consts::FRAC_1_SQRT_2; 4]; SONA_V5_STAGES_L];
                SONA_V5_MAX_STRIPS],
            quad_g_loop_base: [0.0; 4],
            quad_damp_pole_base: [0.0; 4],
            quad_allpass_g_base: [[0.0; 4]; 4],
            quad_min_delay_48k: [0.0; 4],
            quad_max_lfo_depth: [0.0; 4],
            quad_max_ramp_span: [0.0; 4],
            quad_delay_floor: [4.0; 4],
        }
    }
}

/// Fixed-size `#![no_std]` `!alloc` `< 1.5 µs` cubic-Bernstein convex-box BIBO report.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AfarsBiboReportF32 {
    pub is_bibo_safe: bool,
    pub active_targets: usize,
    pub switch_tuples_checked: usize,
    pub used_exact_switch_enum: bool,
    pub stat_min: [f32; AFARS_MAX_TARGETS],
    pub stat_max: [f32; AFARS_MAX_TARGETS],
    pub total_min: [f32; AFARS_MAX_TARGETS],
    pub total_max: [f32; AFARS_MAX_TARGETS],
    pub z_head_min: [f32; AFARS_Z_HEAD_DIM],
    pub z_head_max: [f32; AFARS_Z_HEAD_DIM],
    pub dyn_channel_bounds: [f32; AFARS_DYN_CHANNELS],
    pub violating_slots: [bool; AFARS_MAX_TARGETS],
    pub violating_count: usize,
    pub quad_delay_floor_violated: [bool; 4],
}

impl AfarsBiboReportF32 {
    fn safe_empty() -> Self {
        Self {
            is_bibo_safe: true,
            active_targets: 0,
            switch_tuples_checked: 0,
            used_exact_switch_enum: true,
            stat_min: [0.0; AFARS_MAX_TARGETS],
            stat_max: [0.0; AFARS_MAX_TARGETS],
            total_min: [0.0; AFARS_MAX_TARGETS],
            total_max: [0.0; AFARS_MAX_TARGETS],
            z_head_min: [0.0; AFARS_Z_HEAD_DIM],
            z_head_max: [0.0; AFARS_Z_HEAD_DIM],
            dyn_channel_bounds: [0.0; AFARS_DYN_CHANNELS],
            violating_slots: [false; AFARS_MAX_TARGETS],
            violating_count: 0,
            quad_delay_floor_violated: [false; 4],
        }
    }

    fn failed_invalid(active_targets: usize) -> Self {
        let mut rep = Self::safe_empty();
        rep.is_bibo_safe = false;
        rep.active_targets = active_targets;
        rep.violating_count = active_targets.max(1);
        for slot in 0..active_targets.min(AFARS_MAX_TARGETS) {
            rep.violating_slots[slot] = true;
        }
        rep
    }
}

/// Audits global BIBO, Lyapunov, `H_2`, and Zero-DC stability across `S x [-1, +1]^P` in
/// `< 1.5 µs` (`0 FDIV`, `0 FSQRT`, `!alloc`) using exact cubic-Bernstein segment envelopes,
/// mutually-exclusive octant bounds, exact switch-tuple enumeration under `ConditionalClampRule`,
/// and `L1` `12`-channel dynamic Padé bounds (`ref[dsp.ctrl.afars.bibo-convex-hull]`).
#[inline(never)]
#[must_use]
pub fn audit_afars_bibo_f32(
    wire: &ControlBusAfarsV5Wire,
    descriptors: &[ControlClampDescriptor],
    active_tier: Tier,
    min_tau_samp: f32,
) -> AfarsBiboReportF32 {
    audit_afars_bibo_with_bases_f32(wire, descriptors, active_tier, min_tau_samp, None)
}

/// Full `< 1.5 µs` Bernstein convex-box BIBO verifier with optional physical base parameters
/// enforcing `k >= 0.01`, `|g_loop| <= 0.9990`, `damp_pole <= 0.99995`, `|allpass_g| <= 0.75`,
/// and causal `Op-T` delay floor `tau_min >= floor` (`ref[train.audit.phase3.clamp-dynamic]`).
#[inline(never)]
#[must_use]
pub fn audit_afars_bibo_with_bases_f32(
    wire: &ControlBusAfarsV5Wire,
    descriptors: &[ControlClampDescriptor],
    active_tier: Tier,
    min_tau_samp: f32,
    bases: Option<&AfarsPhysicalBasesF32>,
) -> AfarsBiboReportF32 {
    if !wire.is_active() {
        return AfarsBiboReportF32::safe_empty();
    }
    if !validate_active_bibo_header(wire) {
        return AfarsBiboReportF32::failed_invalid(
            usize::from(wire.hdr.num_targets).min(AFARS_MAX_TARGETS),
        );
    }

    let n_targets =
        usize::from(wire.hdr.tier_target_end[active_tier.index()]).min(AFARS_MAX_TARGETS);
    let n_sw = usize::from(wire.hdr.num_sw_rows);
    let n_curves = usize::from(wire.hdr.num_curves_1d);
    let n_terms1d = usize::from(wire.hdr.num_terms_1d);
    let n_cliques = usize::from(wire.hdr.num_cliques);
    let n_cterms = usize::from(wire.hdr.num_clique_terms);

    let mut report = AfarsBiboReportF32::safe_empty();
    let mut base_z_lo = [0.0_f32; AFARS_Z_HEAD_DIM];
    let mut base_z_hi = [0.0_f32; AFARS_Z_HEAD_DIM];
    let mut all_finite = true;

    // Pre-reduce unconditional curves & cliques directly into `report.stat_min`/`report.stat_max`
    // so switch-independent topologies perform zero intermediate `[f32; 128]` stack copies.
    let mut curve_needs_per_tuple = [false; AFARS_MAX_CURVES_1D];
    let mut any_per_tuple = n_sw > 0;
    for c in 0..n_curves {
        let ch = &wire.curves_1d[c];
        if ch.num_knots == 0 {
            continue;
        }
        if ch.cond_sw_ctrl < 16 || knob_has_cond_rules(descriptors, usize::from(ch.ctrl_idx)) {
            curve_needs_per_tuple[c] = true;
            any_per_tuple = true;
        } else {
            let all_segs = (1_u8 << (ch.num_knots - 1)).wrapping_sub(1);
            let mut acc = AfarsEnvAccum {
                lo: &mut report.stat_min,
                hi: &mut report.stat_max,
                z_lo: &mut base_z_lo,
                z_hi: &mut base_z_hi,
                all_finite: &mut all_finite,
            };
            accumulate_curve_1d_env(wire, c, all_segs, n_targets, n_terms1d, &mut acc);
        }
    }

    let mut clique_needs_per_tuple = [false; AFARS_MAX_CLIQUES];
    for c in 0..n_cliques {
        let cl = &wire.cliques[c];
        if cl.arity == 0 {
            continue;
        }
        let arity = usize::from(cl.arity);
        let any_cond_knob =
            (0..arity).any(|a| knob_has_cond_rules(descriptors, usize::from(cl.ctrl_indices[a])));
        if cl.cond_sw_ctrl < 16 || any_cond_knob {
            clique_needs_per_tuple[c] = true;
            any_per_tuple = true;
        } else {
            let all_oct = ((1_u16 << (1_usize << arity)) - 1) as u8;
            let mut acc = AfarsEnvAccum {
                lo: &mut report.stat_min,
                hi: &mut report.stat_max,
                z_lo: &mut base_z_lo,
                z_hi: &mut base_z_hi,
                all_finite: &mut all_finite,
            };
            accumulate_clique_env(wire, c, all_oct, n_targets, n_cterms, &mut acc);
        }
    }

    let sw = collect_active_switches(wire, descriptors);
    let exact_enum = sw.count == 0 || sw.product <= MAX_EXACT_SWITCH_TUPLES;
    let total_tuples = if sw.count == 0 { 1 } else { sw.product };

    let mut z_stat_min = base_z_lo;
    let mut z_stat_max = base_z_hi;

    if !any_per_tuple {
        report.used_exact_switch_enum = exact_enum;
        report.switch_tuples_checked = if exact_enum { total_tuples } else { 0 };
    } else if exact_enum {
        report.used_exact_switch_enum = true;
        let mut base_lo = [0.0_f32; AFARS_MAX_TARGETS];
        let mut base_hi = [0.0_f32; AFARS_MAX_TARGETS];
        base_lo[..n_targets].copy_from_slice(&report.stat_min[..n_targets]);
        base_hi[..n_targets].copy_from_slice(&report.stat_max[..n_targets]);

        let mut odo = [0_u8; 16];
        let mut tuple_lo = [0.0_f32; AFARS_MAX_TARGETS];
        let mut tuple_hi = [0.0_f32; AFARS_MAX_TARGETS];

        for t_idx in 0..total_tuples {
            let mut active_opts = wire.hdr.default_switch_opts;
            for i in 0..sw.count {
                active_opts[usize::from(sw.ctrls[i])] = sw.opts[i][usize::from(odo[i])];
            }
            tuple_lo[..n_targets].copy_from_slice(&base_lo[..n_targets]);
            tuple_hi[..n_targets].copy_from_slice(&base_hi[..n_targets]);
            let mut tuple_z_lo = base_z_lo;
            let mut tuple_z_hi = base_z_hi;

            // Exact additive switch sum for this tuple (safety-clamping residuals cancel excess).
            for r in 0..n_sw {
                let row = &wire.sw_rows[r];
                let mask = row.match_mask.get();
                if mask == 0 {
                    continue;
                }
                let mut matched = true;
                let mut rem = mask;
                while rem != 0 {
                    let p = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    if active_opts[p] != row.match_opts[p] {
                        matched = false;
                        break;
                    }
                }
                if matched {
                    let mut acc = AfarsEnvAccum {
                        lo: &mut tuple_lo,
                        hi: &mut tuple_hi,
                        z_lo: &mut tuple_z_lo,
                        z_hi: &mut tuple_z_hi,
                        all_finite: &mut all_finite,
                    };
                    accumulate_switch_row_exact(wire, r, n_targets, &mut acc);
                }
            }

            // Conditional / range-clamped 1D curves for this switch tuple.
            for c in 0..n_curves {
                if !curve_needs_per_tuple[c] {
                    continue;
                }
                let ch = &wire.curves_1d[c];
                if ch.cond_sw_ctrl < 16 {
                    let opt = active_opts[usize::from(ch.cond_sw_ctrl)];
                    if (ch.cond_sw_opt_mask.get() & (1_u16 << opt)) == 0 {
                        continue;
                    }
                }
                let (u_min, u_max) = normalized_bounds_for_tuple(
                    descriptors,
                    usize::from(ch.ctrl_idx),
                    &active_opts,
                );
                let seg_mask = curve_reachable_seg_mask(ch, u_min, u_max);
                let mut acc = AfarsEnvAccum {
                    lo: &mut tuple_lo,
                    hi: &mut tuple_hi,
                    z_lo: &mut tuple_z_lo,
                    z_hi: &mut tuple_z_hi,
                    all_finite: &mut all_finite,
                };
                accumulate_curve_1d_env(wire, c, seg_mask, n_targets, n_terms1d, &mut acc);
            }

            // Conditional / range-clamped 2D/3D cliques for this switch tuple.
            for c in 0..n_cliques {
                if !clique_needs_per_tuple[c] {
                    continue;
                }
                let cl = &wire.cliques[c];
                if cl.cond_sw_ctrl < 16 {
                    let opt = active_opts[usize::from(cl.cond_sw_ctrl)];
                    if (cl.cond_sw_opt_mask.get() & (1_u16 << opt)) == 0 {
                        continue;
                    }
                }
                let oct_mask = clique_reachable_oct_mask(cl, descriptors, &active_opts);
                let mut acc = AfarsEnvAccum {
                    lo: &mut tuple_lo,
                    hi: &mut tuple_hi,
                    z_lo: &mut tuple_z_lo,
                    z_hi: &mut tuple_z_hi,
                    all_finite: &mut all_finite,
                };
                accumulate_clique_env(wire, c, oct_mask, n_targets, n_cterms, &mut acc);
            }

            if t_idx == 0 {
                report.stat_min[..n_targets].copy_from_slice(&tuple_lo[..n_targets]);
                report.stat_max[..n_targets].copy_from_slice(&tuple_hi[..n_targets]);
                z_stat_min = tuple_z_lo;
                z_stat_max = tuple_z_hi;
            } else {
                for slot in 0..n_targets {
                    if !tuple_lo[slot].is_finite() || !tuple_hi[slot].is_finite() {
                        all_finite = false;
                    }
                    report.stat_min[slot] = report.stat_min[slot].min(tuple_lo[slot]);
                    report.stat_max[slot] = report.stat_max[slot].max(tuple_hi[slot]);
                }
                for m in 0..AFARS_Z_HEAD_DIM {
                    if !tuple_z_lo[m].is_finite() || !tuple_z_hi[m].is_finite() {
                        all_finite = false;
                    }
                    z_stat_min[m] = z_stat_min[m].min(tuple_z_lo[m]);
                    z_stat_max[m] = z_stat_max[m].max(tuple_z_hi[m]);
                }
            }
            report.switch_tuples_checked += 1;

            // Advance switch odometer.
            for i in 0..sw.count {
                odo[i] += 1;
                if odo[i] < sw.lens[i] {
                    break;
                }
                odo[i] = 0;
            }
        }
    } else {
        // Sound conservative outer bound when switch Cartesian product exceeds 36.
        report.used_exact_switch_enum = false;
        for r in 0..n_sw {
            if wire.sw_rows[r].match_mask.get() == 0 {
                continue;
            }
            let mut acc = AfarsEnvAccum {
                lo: &mut report.stat_min,
                hi: &mut report.stat_max,
                z_lo: &mut z_stat_min,
                z_hi: &mut z_stat_max,
                all_finite: &mut all_finite,
            };
            accumulate_switch_row_conservative(wire, r, n_targets, &mut acc);
        }
        for c in 0..n_curves {
            if curve_needs_per_tuple[c] {
                let ch = &wire.curves_1d[c];
                let all_segs = (1_u8 << (ch.num_knots - 1)).wrapping_sub(1);
                let mut acc = AfarsEnvAccum {
                    lo: &mut report.stat_min,
                    hi: &mut report.stat_max,
                    z_lo: &mut z_stat_min,
                    z_hi: &mut z_stat_max,
                    all_finite: &mut all_finite,
                };
                accumulate_curve_1d_env(wire, c, all_segs, n_targets, n_terms1d, &mut acc);
            }
        }
        for c in 0..n_cliques {
            if clique_needs_per_tuple[c] {
                let arity = usize::from(wire.cliques[c].arity);
                let all_oct = ((1_u16 << (1_usize << arity)) - 1) as u8;
                let mut acc = AfarsEnvAccum {
                    lo: &mut report.stat_min,
                    hi: &mut report.stat_max,
                    z_lo: &mut z_stat_min,
                    z_hi: &mut z_stat_max,
                    all_finite: &mut all_finite,
                };
                accumulate_clique_env(wire, c, all_oct, n_targets, n_cterms, &mut acc);
            }
        }
    }

    report.active_targets = n_targets;
    report.z_head_min = z_stat_min;
    report.z_head_max = z_stat_max;
    finalize_and_certify_bibo_in_place(wire, &mut report, all_finite, min_tau_samp, bases);
    report
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use zerocopy::byteorder::little_endian::{F32, U16};

    use super::*;
    use crate::bin::arena_wire::afars::{
        AFARS_FLAG_QUAD_LFO, AfarsDynTermWire, AfarsTargetId, AfarsTargetKind, OpTQuadParam,
        StripDParam, StripLParam, StripSParam,
    };
    use crate::control::afars::{AFARS_ENV_MAX_F32, eval_afars_wire_point_f32};
    use crate::control::descriptor::ConditionalClampRule;
    use crate::math::f32_to_fp16;

    fn build_rich_test_wire() -> (ControlBusAfarsV5Wire, [ControlClampDescriptor; 5]) {
        let mut wire = ControlBusAfarsV5Wire::active_empty();
        wire.hdr.flags |= AFARS_FLAG_QUAD_LFO;
        wire.hdr.lfo_active_mask = 0x03;
        wire.hdr.lfo_base_hz = [F32::new(1.2), F32::new(3.4), F32::new(0.0), F32::new(0.0)];
        wire.hdr.lfo_skew_fp16 = [
            U16::new(f32_to_fp16(0.3)),
            U16::new(f32_to_fp16(-0.2)),
            U16::new(0),
            U16::new(0),
        ];
        wire.hdr.env_pade_den_fp16 = [U16::new(f32_to_fp16(0.5)); 4];
        wire.hdr.switch_ctrl_mask = U16::new(0b0011); // ctrl 0 & ctrl 1 are switches
        wire.hdr.default_switch_opts[0] = 0;
        wire.hdr.default_switch_opts[1] = 0;
        wire.hdr.dyn_gate_base_fp16[0] = U16::new(f32_to_fp16(0.4));
        wire.hdr.dyn_gate_base_fp16[8] = U16::new(f32_to_fp16(0.3));

        // 6 targets sorted by owner_tier (0, 0, 0, 0, 1, 2).
        let ids = [
            AfarsTargetId::encode(AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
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
            AfarsTargetId::encode(AfarsTargetKind::DynGateCh { ch: 0 }).unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::LfoSkewDelta { lfo: 0 }).unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::StripD {
                strip: 1,
                cell: 0,
                lane: 1,
                param: StripDParam::BDyn,
            })
            .unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::OpTQuad {
                quad: 2,
                param: OpTQuadParam::GLoop,
            })
            .unwrap(),
        ];
        for (i, id) in ids.iter().enumerate() {
            wire.target_ids[i] = U16::new(id.raw());
        }
        wire.hdr.num_targets = ids.len() as u8;
        wire.recompute_tier_target_ends().unwrap();

        // 3 switch rows: sw0==1 (+1.5 on slot 0), sw1==1 (+1.5 on slot 0), and safety-clamping
        // 2-switch residual (sw0==1 && sw1==1: -1.0 on slot 0 so sum = 2.0 <= 4.0!).
        wire.hdr.num_sw_rows = 3;
        wire.sw_rows[0].match_mask = U16::new(0b0001);
        wire.sw_rows[0].match_opts[0] = 1;
        wire.sw_rows[0].deltas_fp16[0] = U16::new(f32_to_fp16(1.5));
        wire.sw_z_head_fp16[0][0] = U16::new(f32_to_fp16(0.25));

        wire.sw_rows[1].match_mask = U16::new(0b0010);
        wire.sw_rows[1].match_opts[1] = 1;
        wire.sw_rows[1].deltas_fp16[0] = U16::new(f32_to_fp16(1.5));
        wire.sw_z_head_fp16[1][0] = U16::new(f32_to_fp16(0.25));

        wire.sw_rows[2].match_mask = U16::new(0b0011);
        wire.sw_rows[2].match_opts[0] = 1;
        wire.sw_rows[2].match_opts[1] = 1;
        wire.sw_rows[2].deltas_fp16[0] = U16::new(f32_to_fp16(-1.0));
        wire.sw_z_head_fp16[2][0] = U16::new(f32_to_fp16(-0.125));

        // 2 Möbius 1D curves on ctrl 2 and ctrl 3.
        wire.hdr.num_curves_1d = 2;
        wire.hdr.num_terms_1d = 4;
        wire.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
            2,
            &[-1.0, 0.0, 1.0],
            1,
            &[0.5, 2.5],
            None,
            0,
            2,
        )
        .unwrap();
        wire.curves_1d[1] = ControlBusAfarsV5Wire::build_curve_1d_header(
            3,
            &[-1.0, -0.5, 0.0, 0.5, 1.0],
            2,
            &[1.0, 1.5, 0.75, 2.0],
            None,
            2,
            2,
        )
        .unwrap();
        wire.terms_1d[0].target_slot = 0;
        wire.terms_1d[0].curve_idx = 0;
        wire.terms_1d[0].y_knots_fp16 =
            [f32_to_fp16(-0.6), 0, f32_to_fp16(0.8), 0, 0].map(U16::new);
        wire.terms_1d[0].s_knots_fp16 =
            [f32_to_fp16(0.4), f32_to_fp16(0.7), f32_to_fp16(0.3), 0, 0].map(U16::new);

        wire.terms_1d[1].target_slot = 2; // DynGateCh 0
        wire.terms_1d[1].curve_idx = 0;
        wire.terms_1d[1].y_knots_fp16 =
            [f32_to_fp16(-0.2), 0, f32_to_fp16(0.3), 0, 0].map(U16::new);

        wire.terms_1d[2].target_slot = 1; // S_0 drive
        wire.terms_1d[2].curve_idx = 1;
        wire.terms_1d[2].y_knots_fp16 = [
            f32_to_fp16(-1.0),
            f32_to_fp16(-0.4),
            0,
            f32_to_fp16(0.5),
            f32_to_fp16(1.1),
        ]
        .map(U16::new);
        wire.terms_1d[2].s_knots_fp16 = [
            f32_to_fp16(0.6),
            f32_to_fp16(1.0),
            f32_to_fp16(0.9),
            f32_to_fp16(1.1),
            f32_to_fp16(0.5),
        ]
        .map(U16::new);

        wire.terms_1d[3].target_slot = 3; // LfoSkewDelta 0
        wire.terms_1d[3].curve_idx = 1;
        wire.terms_1d[3].y_knots_fp16 = [
            f32_to_fp16(-0.2),
            f32_to_fp16(-0.1),
            0,
            f32_to_fp16(0.1),
            f32_to_fp16(0.2),
        ]
        .map(U16::new);

        wire.curve1d_z_head_fp16[0][0][0] = U16::new(f32_to_fp16(-0.3));
        wire.curve1d_z_head_fp16[0][2][0] = U16::new(f32_to_fp16(0.4));
        wire.curve1d_z_head_fp16[0][5 + 1][0] = U16::new(f32_to_fp16(0.35));

        // 2D clique on (ctrl 2, ctrl 3) -> slot 5 (Op-T quad 2 g_loop) & slot 4 (Strip 1 b_dyn).
        wire.hdr.num_cliques = 1;
        wire.hdr.num_clique_terms = 2;
        wire.cliques[0] = ControlBusAfarsV5Wire::build_clique_header(
            &[2, 3],
            &[0.0, 0.0],
            &[1.0, 0.75],
            &[1.5, 1.25],
            None,
            0,
            2,
        )
        .unwrap();
        wire.clique_terms[0].target_slot = 4;
        wire.clique_terms[0].clique_idx = 0;
        wire.clique_terms[0].coeffs_fp16[..4].copy_from_slice(
            &[
                f32_to_fp16(-0.2),
                f32_to_fp16(0.15),
                f32_to_fp16(0.25),
                f32_to_fp16(-0.3),
            ]
            .map(U16::new),
        );
        wire.clique_terms[1].target_slot = 5;
        wire.clique_terms[1].clique_idx = 0;
        wire.clique_terms[1].coeffs_fp16[..4].copy_from_slice(
            &[
                f32_to_fp16(0.1),
                f32_to_fp16(-0.15),
                f32_to_fp16(0.2),
                f32_to_fp16(0.3),
            ]
            .map(U16::new),
        );

        // Dynamic edges from LFO0_c (ch 0) & Env0 (ch 8).
        wire.hdr.num_dyn_terms = 2;
        wire.dyn_terms[0] = AfarsDynTermWire {
            target_slot: 0,
            dyn_ch: 0,
            weight_fp16: U16::new(f32_to_fp16(0.25)),
        };
        wire.dyn_terms[1] = AfarsDynTermWire {
            target_slot: 1,
            dyn_ch: 8,
            weight_fp16: U16::new(f32_to_fp16(0.2)),
        };
        wire.dyn_z_head_fp16[0][0] = U16::new(f32_to_fp16(0.1));
        wire.dyn_z_head_fp16[8][0] = U16::new(f32_to_fp16(-0.15));

        let descs = [
            ControlClampDescriptor::switch(2, 0b11, 0),
            ControlClampDescriptor::switch(2, 0b11, 0),
            ControlClampDescriptor::range(0.0, 1.0, 0.5, 2, [0.0; 3]),
            ControlClampDescriptor::range(0.0, 1.0, 0.5, 3, [0.0; 3]),
            ControlClampDescriptor::empty(),
        ];
        wire.validate().unwrap();
        (wire, descs)
    }

    /// verify[dsp.ctrl.afars.bibo-convex-hull]
    /// verify[train.audit.phase1.clamp-stability]
    /// verify[train.audit.phase3.clamp-dynamic]
    #[test]
    fn verify_bernstein_bibo_encloses_10000_points_and_catches_interknot_overshoot() {
        let (wire, descs) = build_rich_test_wire();
        let report = audit_afars_bibo_f32(&wire, &descs, Tier::Ultra, 5.0);
        assert!(report.is_bibo_safe, "violating={}", report.violating_count);
        assert_eq!(report.switch_tuples_checked, 4);
        assert!(report.used_exact_switch_enum);

        // Exhaustive 4 switch tuples x 51 x 51 knob grid = 10,404 points + dynamic extremes!
        for sw0 in 0..=1_u8 {
            for sw1 in 0..=1_u8 {
                let mut sw_opts = [0_u8; 16];
                sw_opts[0] = sw0;
                sw_opts[1] = sw1;
                for i in 0..51 {
                    let u2 = -1.0 + 2.0 * (i as f32) / 50.0;
                    for j in 0..51 {
                        let u3 = -1.0 + 2.0 * (j as f32) / 50.0;
                        let mut u = [0.0_f32; 16];
                        u[2] = u2;
                        u[3] = u3;
                        let lfo_quad = [1.5, -1.0, 1.2, 1.0, 0.0, 0.0, 0.0, 0.0];
                        let raw_env = [AFARS_ENV_MAX_F32; 4];
                        let (t_out, z_out) =
                            eval_afars_wire_point_f32(&wire, 3, &sw_opts, &u, &lfo_quad, &raw_env);
                        for slot in 0..report.active_targets {
                            assert!(
                                t_out[slot] >= report.total_min[slot]
                                    && t_out[slot] <= report.total_max[slot],
                                "slot {slot} value {} outside [{}, {}]",
                                t_out[slot],
                                report.total_min[slot],
                                report.total_max[slot]
                            );
                        }
                        for m in 0..AFARS_Z_HEAD_DIM {
                            assert!(
                                z_out[m] >= report.z_head_min[m]
                                    && z_out[m] <= report.z_head_max[m],
                                "z_head[{m}]={} outside [{}, {}]",
                                z_out[m],
                                report.z_head_min[m],
                                report.z_head_max[m]
                            );
                        }
                    }
                }
            }
        }

        // Catch inter-knot Runge overshoot via Bernstein control point b1 even when y_knots are small!
        let mut overshoot = wire;
        overshoot.terms_1d[0].s_knots_fp16[1] = U16::new(f32_to_fp16(40.0));
        let ov_rep = audit_afars_bibo_f32(&overshoot, &descs, Tier::Ultra, 5.0);
        assert!(!ov_rep.is_bibo_safe);
        assert!(ov_rep.violating_slots[0]);

        // Physical base certification catches k_base + delta_k < 0.01 and tau_min < delay_floor.
        let mut bases = AfarsPhysicalBasesF32::default();
        bases.quad_g_loop_base[2] = 0.85; // 0.85 + 0.30 clique = 1.15 > 0.9990 -> must reject!
        let pb_rep = audit_afars_bibo_with_bases_f32(&wire, &descs, Tier::Ultra, 5.0, Some(&bases));
        assert!(!pb_rep.is_bibo_safe);
        assert!(pb_rep.violating_slots[5]);
    }

    #[test]
    fn test_conditional_clamp_rule_and_safety_switch_residual_tighten_bibo_box() {
        let mut wire = ControlBusAfarsV5Wire::active_empty();
        wire.hdr.switch_ctrl_mask = U16::new(0b0001); // ctrl 0 switch
        wire.hdr.default_switch_opts[0] = 0;
        let tid = AfarsTargetId::encode(AfarsTargetKind::StripS {
            strip: 0,
            cell: 0,
            lane: 0,
            param: StripSParam::Log2Drive, // bounds [-3.0, +3.0]
        })
        .unwrap();
        wire.target_ids[0] = U16::new(tid.raw());
        wire.hdr.num_targets = 1;
        wire.recompute_tier_target_ends().unwrap();

        // Switch 0 == 1 adds +2.0 drive; curve on ctrl 1 adds +2.0 on upper half [0, 1].
        // Unconstrained, sw0=1 + u1=1 gives +4.0 > +3.0 (unsafe).
        // With ConditionalClampRule capping ctrl 1 <= 0.5 (u1 <= 0.0) whenever sw0 == 1,
        // upper segment [0, 1] is unreachable under sw0 == 1 -> max becomes +2.0 <= +3.0 (SAFE!).
        wire.hdr.num_sw_rows = 1;
        wire.sw_rows[0].match_mask = U16::new(0b0001);
        wire.sw_rows[0].match_opts[0] = 1;
        wire.sw_rows[0].deltas_fp16[0] = U16::new(f32_to_fp16(2.0));

        wire.hdr.num_curves_1d = 1;
        wire.hdr.num_terms_1d = 1;
        wire.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
            1,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.0, 1.0],
            None,
            0,
            1,
        )
        .unwrap();
        wire.terms_1d[0].target_slot = 0;
        wire.terms_1d[0].curve_idx = 0;
        wire.terms_1d[0].y_knots_fp16 =
            [f32_to_fp16(-1.0), 0, f32_to_fp16(2.0), 0, 0].map(U16::new);
        wire.validate().unwrap();

        let sw = ControlClampDescriptor::switch(2, 0b11, 0);
        let rng_unclamped = ControlClampDescriptor::range(0.0, 1.0, 0.5, 2, [0.0; 3]);
        assert!(!audit_afars_bibo_f32(&wire, &[sw, rng_unclamped], Tier::Lite, 4.0).is_bibo_safe);

        let mut rng_clamped = rng_unclamped;
        rng_clamped.cond_rules[0] = ConditionalClampRule {
            switch_ctrl_idx: 0,
            switch_opt_idx: 1,
            rule_op: 1,     // max_ceil
            bound_val: 0.5, // maps to u1 <= 0.0
        };
        let rep = audit_afars_bibo_f32(&wire, &[sw, rng_clamped], Tier::Lite, 4.0);
        assert!(rep.is_bibo_safe);
        assert!(rep.total_max[0] <= 2.01);

        // Conservative fallback (> 36 switch tuples: 6 binary switches = 64 > 36) & physical base checks.
        let mut many_sw = ControlBusAfarsV5Wire::active_empty();
        many_sw.hdr.switch_ctrl_mask = U16::new(0b0011_1111);
        let t_k = AfarsTargetId::encode(AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 0,
            param: StripLParam::K,
        })
        .unwrap();
        let t_delay = AfarsTargetId::encode(AfarsTargetKind::OpTQuad {
            quad: 0,
            param: OpTQuadParam::DelayOct,
        })
        .unwrap();
        let t_damp = AfarsTargetId::encode(AfarsTargetKind::OpTQuad {
            quad: 0,
            param: OpTQuadParam::DampPole,
        })
        .unwrap();
        let t_ap = AfarsTargetId::encode(AfarsTargetKind::OpTQuad {
            quad: 0,
            param: OpTQuadParam::AllpassG,
        })
        .unwrap();
        many_sw.target_ids[..4]
            .copy_from_slice(&[t_k, t_delay, t_damp, t_ap].map(|t| U16::new(t.raw())));
        many_sw.hdr.num_targets = 4;
        many_sw.recompute_tier_target_ends().unwrap();
        many_sw.hdr.num_sw_rows = 1;
        many_sw.sw_rows[0].match_mask = U16::new(0b0001);
        many_sw.sw_rows[0].match_opts[0] = 1;
        many_sw.sw_rows[0].deltas_fp16[0] = U16::new(f32_to_fp16(-0.5));
        many_sw.sw_rows[0].deltas_fp16[1] = U16::new(f32_to_fp16(-2.0));
        many_sw.sw_rows[0].deltas_fp16[2] = U16::new(f32_to_fp16(0.2));
        many_sw.sw_rows[0].deltas_fp16[3] = U16::new(f32_to_fp16(0.4));
        let six_sw = [ControlClampDescriptor::switch(2, 0b11, 0); 6];
        let fb_rep = audit_afars_bibo_f32(&many_sw, &six_sw, Tier::Lite, 4.0);
        assert!(!fb_rep.used_exact_switch_enum);
        assert!(fb_rep.is_bibo_safe);

        let mut bases = AfarsPhysicalBasesF32::default();
        bases.strip_l_k_base[0][0][0] = 0.2; // 0.2 - 0.5 < 0.01 -> fail
        bases.quad_damp_pole_base[0] = 0.9; // 0.9 + 0.2 > 0.99995 -> fail
        bases.quad_allpass_g_base[0][0] = 0.5; // 0.5 + 0.4 > 0.75 -> fail
        bases.quad_min_delay_48k[0] = 8.0; // 8 * 2^-2 = 2.0 < 4.0 -> fail
        let pb_bad =
            audit_afars_bibo_with_bases_f32(&many_sw, &six_sw, Tier::Lite, 4.0, Some(&bases));
        assert!(!pb_bad.is_bibo_safe);
        assert!(
            pb_bad.violating_slots[0] && pb_bad.violating_slots[2] && pb_bad.violating_slots[3]
        );
        assert!(pb_bad.quad_delay_floor_violated[0]);
        assert!(
            audit_afars_bibo_f32(
                &ControlBusAfarsV5Wire::inactive_default(),
                &[],
                Tier::Lite,
                4.0
            )
            .is_bibo_safe
        );
    }

    proptest! {
        #[test]
        fn prop_bernstein_bibo_encloses_arbitrary_normalized_and_dynamic_inputs(
            sw0 in 0_u8..=1_u8,
            sw1 in 0_u8..=1_u8,
            u2 in -1.0_f32..=1.0_f32,
            u3 in -1.0_f32..=1.0_f32,
            c0 in -1.0_f32..=1.0_f32,
            s0 in -1.0_f32..=1.0_f32,
            c1 in -1.0_f32..=1.0_f32,
            s1 in -1.0_f32..=1.0_f32,
            env in prop::array::uniform4(0.0_f32..=AFARS_ENV_MAX_F32),
        ) {
            let (wire, descs) = build_rich_test_wire();
            let rep = audit_afars_bibo_f32(&wire, &descs, Tier::Ultra, 5.0);
            prop_assert!(rep.is_bibo_safe);
            let mut sw_opts = [0_u8; 16];
            sw_opts[0] = sw0;
            sw_opts[1] = sw1;
            let mut u = [0.0_f32; 16];
            u[2] = u2;
            u[3] = u3;
            // Effective skewed cosine bounded by 1 + |beta_eff| (here <= 1.5 for LFO0, <= 1.2 for LFO1).
            let lfo_quad = [c0 * 1.5, s0, c1 * 1.2, s1, 0.0, 0.0, 0.0, 0.0];
            let (t_out, z_out) = eval_afars_wire_point_f32(&wire, 3, &sw_opts, &u, &lfo_quad, &env);
            for slot in 0..rep.active_targets {
                prop_assert!(t_out[slot] >= rep.total_min[slot] && t_out[slot] <= rep.total_max[slot]);
            }
            for m in 0..AFARS_Z_HEAD_DIM {
                prop_assert!(z_out[m] >= rep.z_head_min[m] && z_out[m] <= rep.z_head_max[m]);
            }
        }
    }
}
