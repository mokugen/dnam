//! `L1` `12`-channel dynamic Padé excursion assembly and physical-base certification for the
//! `< 1.5 µs` `AFARS` convex-box BIBO verifier (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`,
//! `0 FDIV`, `0 FSQRT`, `ref[train.audit.phase3.clamp-dynamic]`).

#![forbid(unsafe_code)]

use dnam_kernels::MAX_LTV_TPT_K_BASE;

use crate::bin::arena_wire::afars::{
    AFARS_DYN_CHANNELS, AfarsTargetId, AfarsTargetKind, ControlBusAfarsV5Wire, OpTQuadParam,
    StripLParam, fp16_bits_is_finite,
};
use crate::control::afars::AFARS_ENV_MAX_F32;
use crate::math::{SimdVec4, clamp_finite_f32, exp2_signed_oct_f32, recip_nr3_pos_f32};

use super::envelopes::{BiboVec4, fp16x4_u16_to_f32x4, wire_fp16x4_to_f32x4, wire_fp16x4_to_vec4};
use super::{AfarsBiboReportF32, AfarsPhysicalBasesF32};

/// Outward floating-point safety margin (`1 + 1e-5`) covering `NR3` reciprocal & rounding ULPs.
const UPPER_SLACK_F32: f32 = 1.000_01_f32;
/// Maximum permitted `|z_head[m]|` excursion matching readout finite clamp bounds.
const MAX_Z_HEAD_ABS_F32: f32 = 64.0;
/// Maximum passive `Op-T` bipolar loop feedback magnitude (`0x3F7F_BE76` = `0.9990`).
const MAX_OPT_G_LOOP_ABS_F32: f32 = 0.9990;
/// Maximum passive `Op-T` HF damping pole (`0.99995`).
const MAX_OPT_DAMP_POLE_F32: f32 = 0.999_95;
/// Maximum passive Schroeder allpass magnitude (`0.75`).
const MAX_OPT_ALLPASS_ABS_F32: f32 = 0.75;
/// Minimum passive `TPT-SVF` damping (`0.01`).
const MIN_TPT_K_F32: f32 = 0.01;

/// Combines static convex-box envelopes (stored in `report.stat_min`/`report.stat_max` and
/// `report.z_head_min`/`report.z_head_max` for `0..report.active_targets`) with `L1` `12`-channel
/// dynamic Padé excursions and certifies every active target and optional physical base bound
/// in-place (`0 FDIV`, `0 FSQRT`, zero intermediate `[f32; 128]` copies).
#[inline(always)]
pub(super) fn finalize_and_certify_bibo_in_place(
    wire: &ControlBusAfarsV5Wire,
    report: &mut AfarsBiboReportF32,
    mut all_finite: bool,
    min_tau_samp: f32,
    bases: Option<&AfarsPhysicalBasesF32>,
) {
    let n_targets = report.active_targets;
    let z_stat_min = report.z_head_min;
    let z_stat_max = report.z_head_max;
    let n_dyn = usize::from(wire.hdr.num_dyn_terms).min(wire.dyn_terms.len());

    // Extract static LFO_SKEW_DELTA[0..4] and DYN_GATE_CH[0..12] envelopes for L1 dynamic bounds.
    let mut skew_lo = [0.0_f32; 4];
    let mut skew_hi = [0.0_f32; 4];
    let mut gate_abs_max = [0.0_f32; AFARS_DYN_CHANNELS];
    for slot in 0..n_targets {
        let tid = AfarsTargetId(wire.target_ids[slot].get());
        if !tid.is_lfo_skew_or_dyn_gate() {
            continue;
        }
        match tid.decode() {
            Some(AfarsTargetKind::LfoSkewDelta { lfo }) => {
                let j = usize::from(lfo);
                skew_lo[j] = report.stat_min[slot];
                skew_hi[j] = report.stat_max[slot];
            }
            Some(AfarsTargetKind::DynGateCh { ch }) => {
                let c = usize::from(ch);
                gate_abs_max[c] = report.stat_min[slot].abs().max(report.stat_max[slot].abs());
            }
            _ => {}
        }
    }

    let lfo_skew_f32 = wire_fp16x4_to_f32x4(&wire.hdr.lfo_skew_fp16);
    let env_den_f32 = wire_fp16x4_to_f32x4(&wire.hdr.env_pade_den_fp16);
    let gate_base_0 = wire_fp16x4_to_f32x4(&wire.hdr.dyn_gate_base_fp16[0..4]);
    let gate_base_1 = wire_fp16x4_to_f32x4(&wire.hdr.dyn_gate_base_fp16[4..8]);
    let gate_base_2 = wire_fp16x4_to_f32x4(&wire.hdr.dyn_gate_base_fp16[8..12]);

    let mut m_max = [0.0_f32; AFARS_DYN_CHANNELS];
    let lfo_mask = wire.hdr.lfo_active_mask;
    for j in 0..4 {
        if (lfo_mask & (1_u8 << j)) != 0 {
            let base_sk = clamp_finite_f32(lfo_skew_f32[j], -1.0, 1.0, 0.0);
            let sk_min = (base_sk + skew_lo[j]).clamp(-1.0, 1.0);
            let sk_max = (base_sk + skew_hi[j]).clamp(-1.0, 1.0);
            let beta_abs = sk_min.abs().max(sk_max.abs());
            m_max[2 * j] = (1.0 + beta_abs) * UPPER_SLACK_F32;
            m_max[2 * j + 1] = UPPER_SLACK_F32;
        }
    }
    for b in 0..4 {
        let d_env = env_den_f32[b].max(0.0);
        m_max[8 + b] = (AFARS_ENV_MAX_F32 * recip_nr3_pos_f32(1.0 + AFARS_ENV_MAX_F32 * d_env))
            * UPPER_SLACK_F32;
    }

    for i in 0..4 {
        report.dyn_channel_bounds[i] = (gate_base_0[i].abs() + gate_abs_max[i]) * m_max[i];
        report.dyn_channel_bounds[4 + i] =
            (gate_base_1[i].abs() + gate_abs_max[4 + i]) * m_max[4 + i];
        report.dyn_channel_bounds[8 + i] =
            (gate_base_2[i].abs() + gate_abs_max[8 + i]) * m_max[8 + i];
    }

    // Seed total envelopes directly from static envelopes and accumulate dynamic excursions in-place.
    report.total_min[..n_targets].copy_from_slice(&report.stat_min[..n_targets]);
    report.total_max[..n_targets].copy_from_slice(&report.stat_max[..n_targets]);

    let mut e = 0_usize;
    while e + 4 <= n_dyn {
        let e0 = &wire.dyn_terms[e];
        let e1 = &wire.dyn_terms[e + 1];
        let e2 = &wire.dyn_terms[e + 2];
        let e3 = &wire.dyn_terms[e + 3];
        let b0 = e0.weight_fp16.get();
        let b1 = e1.weight_fp16.get();
        let b2 = e2.weight_fp16.get();
        let b3 = e3.weight_fp16.get();
        let w = fp16x4_u16_to_f32x4([b0, b1, b2, b3]);
        let items = [
            (e0.target_slot, e0.dyn_ch, b0, w[0]),
            (e1.target_slot, e1.dyn_ch, b1, w[1]),
            (e2.target_slot, e2.dyn_ch, b2, w[2]),
            (e3.target_slot, e3.dyn_ch, b3, w[3]),
        ];
        for (slot_u8, ch_u8, bits, wf) in items {
            let ch = usize::from(ch_u8);
            if !fp16_bits_is_finite(bits) || ch >= AFARS_DYN_CHANNELS {
                all_finite = false;
                continue;
            }
            let slot = usize::from(slot_u8);
            if slot < n_targets {
                let d = wf.abs() * report.dyn_channel_bounds[ch];
                report.total_min[slot] -= d;
                report.total_max[slot] += d;
            }
        }
        e += 4;
    }
    if e < n_dyn {
        let rem = n_dyn - e;
        let mut raw = [0_u16; 4];
        for i in 0..rem {
            raw[i] = wire.dyn_terms[e + i].weight_fp16.get();
        }
        let w = fp16x4_u16_to_f32x4(raw);
        for i in 0..rem {
            let edge = &wire.dyn_terms[e + i];
            let ch = usize::from(edge.dyn_ch);
            if !fp16_bits_is_finite(raw[i]) || ch >= AFARS_DYN_CHANNELS {
                all_finite = false;
                continue;
            }
            let slot = usize::from(edge.target_slot);
            if slot < n_targets {
                let d = w[i].abs() * report.dyn_channel_bounds[ch];
                report.total_min[slot] -= d;
                report.total_max[slot] += d;
            }
        }
    }

    // SIMD 2 x Vec4 dynamic excursion assembly across all 8 dense `z_head` modes (`12` channels).
    // Note: in IEEE-754 `f32`, `|NaN| * 0.0 == NaN` and `|Inf| * 0.0 == NaN`, so any non-finite
    // `dyn_z_head_fp16` bit pattern propagates monotonically into `z_dyn_0`/`z_dyn_1`!
    let mut z_dyn_0 = BiboVec4::splat(0.0);
    let mut z_dyn_1 = BiboVec4::splat(0.0);
    for c in 0..AFARS_DYN_CHANNELS {
        let bound_v = BiboVec4::splat(report.dyn_channel_bounds[c]);
        let row = &wire.dyn_z_head_fp16[c];
        let w0 = wire_fp16x4_to_vec4(&row[..4]).abs();
        let w1 = wire_fp16x4_to_vec4(&row[4..8]).abs();
        z_dyn_0 = z_dyn_0.fma(w0, bound_v);
        z_dyn_1 = z_dyn_1.fma(w1, bound_v);
    }
    let zd0 = z_dyn_0.to_array();
    let zd1 = z_dyn_1.to_array();
    let mut z_head_ok = true;
    for m in 0..4 {
        let z0_lo = z_stat_min[m] - zd0[m];
        let z0_hi = z_stat_max[m] + zd0[m];
        let z1_lo = z_stat_min[4 + m] - zd1[m];
        let z1_hi = z_stat_max[4 + m] + zd1[m];
        report.z_head_min[m] = z0_lo;
        report.z_head_max[m] = z0_hi;
        report.z_head_min[4 + m] = z1_lo;
        report.z_head_max[4 + m] = z1_hi;
        if !z0_lo.is_finite()
            || !z0_hi.is_finite()
            || !z1_lo.is_finite()
            || !z1_hi.is_finite()
            || z0_lo < -MAX_Z_HEAD_ABS_F32
            || z0_hi > MAX_Z_HEAD_ABS_F32
            || z1_lo < -MAX_Z_HEAD_ABS_F32
            || z1_hi > MAX_Z_HEAD_ABS_F32
        {
            z_head_ok = false;
        }
    }

    let mut violating_count = 0_usize;
    let mut quad_delay_oct_min = [0.0_f32; 4];
    let mut quad_delay_samp_min = [0.0_f32; 4];
    let mut quad_lfo_depth_oct_max = [0.0_f32; 4];
    let mut quad_ramp_span_oct_max = [0.0_f32; 4];

    for slot in 0..n_targets {
        let t_lo = report.total_min[slot];
        let t_hi = report.total_max[slot];
        let tid = AfarsTargetId(wire.target_ids[slot].get());
        let decoded = tid.decode();
        let mut ok = if let Some(kind) = decoded {
            let (lo_lim, hi_lim) =
                AfarsTargetId::canonical_delta_bounds_for_kind(kind, min_tau_samp);
            all_finite && t_lo.is_finite() && t_hi.is_finite() && t_lo >= lo_lim && t_hi <= hi_lim
        } else {
            false
        };

        if ok && let (Some(pb), Some(kind)) = (bases, decoded) {
            match kind {
                AfarsTargetKind::StripL {
                    strip,
                    stage,
                    lane,
                    param: StripLParam::K,
                } => {
                    let kb = pb.strip_l_k_base[usize::from(strip)][usize::from(stage)]
                        [usize::from(lane)];
                    ok &= (kb + t_lo) >= MIN_TPT_K_F32 && (kb + t_hi) <= MAX_LTV_TPT_K_BASE;
                }
                AfarsTargetKind::OpTQuad { quad, param } => {
                    let q = usize::from(quad);
                    match param {
                        OpTQuadParam::GLoop => {
                            let gb = pb.quad_g_loop_base[q];
                            ok &= (gb + t_lo).abs() <= MAX_OPT_G_LOOP_ABS_F32
                                && (gb + t_hi).abs() <= MAX_OPT_G_LOOP_ABS_F32;
                        }
                        OpTQuadParam::DampPole => {
                            let db = pb.quad_damp_pole_base[q];
                            ok &= (db + t_lo) >= 0.0 && (db + t_hi) <= MAX_OPT_DAMP_POLE_F32;
                        }
                        OpTQuadParam::AllpassG => {
                            for &ab in &pb.quad_allpass_g_base[q] {
                                ok &= (ab + t_lo).abs() <= MAX_OPT_ALLPASS_ABS_F32
                                    && (ab + t_hi).abs() <= MAX_OPT_ALLPASS_ABS_F32;
                            }
                        }
                        OpTQuadParam::DelayOct => {
                            quad_delay_oct_min[q] = quad_delay_oct_min[q].min(t_lo);
                        }
                        OpTQuadParam::DelaySamp => {
                            quad_delay_samp_min[q] = quad_delay_samp_min[q].min(t_lo);
                        }
                        OpTQuadParam::LfoDepthOct => {
                            quad_lfo_depth_oct_max[q] = quad_lfo_depth_oct_max[q].max(t_hi);
                        }
                        OpTQuadParam::RampSpanOct => {
                            quad_ramp_span_oct_max[q] = quad_ramp_span_oct_max[q].max(t_hi);
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }

        if !ok {
            report.violating_slots[slot] = true;
            violating_count += 1;
        }
    }

    let mut any_delay_viol = false;
    if let Some(pb) = bases {
        for q in 0..4 {
            if pb.quad_min_delay_48k[q] > 0.0 {
                let d_scaled = pb.quad_min_delay_48k[q]
                    * exp2_signed_oct_f32(quad_delay_oct_min[q].clamp(-3.0, 3.0));
                let lfo_exc = pb.quad_max_lfo_depth[q].abs()
                    * exp2_signed_oct_f32(quad_lfo_depth_oct_max[q].clamp(-4.0, 4.0));
                let span_exc = 0.5
                    * pb.quad_max_ramp_span[q].abs()
                    * exp2_signed_oct_f32(quad_ramp_span_oct_max[q].clamp(-2.0, 2.0));
                let tau_min = d_scaled + quad_delay_samp_min[q] - lfo_exc - span_exc;
                if !tau_min.is_finite() || tau_min < pb.quad_delay_floor[q] {
                    report.quad_delay_floor_violated[q] = true;
                    any_delay_viol = true;
                }
            }
        }
    }

    report.active_targets = n_targets;
    report.violating_count = violating_count;
    report.is_bibo_safe = all_finite && z_head_ok && violating_count == 0 && !any_delay_viol;
}

#[cfg(test)]
mod tests {
    use zerocopy::byteorder::little_endian::U16;

    use super::super::{
        AfarsPhysicalBasesF32, audit_afars_bibo_f32, audit_afars_bibo_with_bases_f32,
    };
    use super::*;
    use crate::bin::arena_wire::afars::{AFARS_FLAG_QUAD_LFO, AfarsDynTermWire};
    use crate::math::f32_to_fp16;
    use crate::types::Tier;

    #[test]
    fn test_certify_dyn_batches_nan_rejection_and_physical_base_delay_floor() {
        let mut wire = ControlBusAfarsV5Wire::active_empty();
        wire.hdr.flags |= AFARS_FLAG_QUAD_LFO;
        wire.hdr.lfo_active_mask = 0x0F;
        for c in 0..AFARS_DYN_CHANNELS {
            wire.hdr.dyn_gate_base_fp16[c] = U16::new(f32_to_fp16(0.25));
        }

        let ids = [
            AfarsTargetId::encode(AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DelayOct,
            })
            .unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DelaySamp,
            })
            .unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::LfoDepthOct,
            })
            .unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::RampSpanOct,
            })
            .unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::GLoop,
            })
            .unwrap(),
        ];
        for (i, id) in ids.iter().enumerate() {
            wire.target_ids[i] = U16::new(id.raw());
        }
        wire.hdr.num_targets = 5;
        wire.recompute_tier_target_ends().unwrap();

        // 5 dynamic edges hit both the 4-wide SIMD batch loop and the remainder tail loop.
        wire.hdr.num_dyn_terms = 5;
        for e in 0..5_usize {
            wire.dyn_terms[e] = AfarsDynTermWire {
                target_slot: e as u8,
                dyn_ch: e as u8,
                weight_fp16: U16::new(f32_to_fp16(0.2)),
            };
        }

        let mut bases = AfarsPhysicalBasesF32::default();
        bases.quad_min_delay_48k[0] = 6.0;
        bases.quad_max_lfo_depth[0] = 3.0;
        bases.quad_max_ramp_span[0] = 4.0;
        bases.quad_delay_floor[0] = 5.0;
        let rep = audit_afars_bibo_with_bases_f32(&wire, &[], Tier::Ultra, 5.0, Some(&bases));
        assert!(!rep.is_bibo_safe);
        assert!(rep.quad_delay_floor_violated[0]);

        // Non-finite dynamic edge in batch & tail, invalid target_id, and z_head overflow/NaN.
        let mut bad_batch = wire;
        bad_batch.dyn_terms[1].weight_fp16 = U16::new(0x7E00);
        assert!(!audit_afars_bibo_f32(&bad_batch, &[], Tier::Ultra, 5.0).is_bibo_safe);

        let mut bad_tail = wire;
        bad_tail.dyn_terms[4].dyn_ch = 99;
        assert!(!audit_afars_bibo_f32(&bad_tail, &[], Tier::Ultra, 5.0).is_bibo_safe);

        let mut bad_tid = wire;
        bad_tid.target_ids[0] = U16::new(0);
        assert!(!audit_afars_bibo_f32(&bad_tid, &[], Tier::Ultra, 5.0).is_bibo_safe);

        let mut bad_z = wire;
        bad_z.dyn_z_head_fp16[0][0] = U16::new(0x7E00);
        assert!(!audit_afars_bibo_f32(&bad_z, &[], Tier::Ultra, 5.0).is_bibo_safe);
    }
}
