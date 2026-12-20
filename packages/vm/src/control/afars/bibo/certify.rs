//! `L1` `12`-channel dynamic Padé excursion assembly and physical-base certification for the
//! `< 1.5 µs` `AFARS` convex-box BIBO verifier (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`,
//! `0 FDIV`, `0 FSQRT`, `ref[train.audit.phase3.clamp-dynamic]`).

#![forbid(unsafe_code)]

use dnam_kernels::MAX_LTV_TPT_K_BASE;

use crate::bin::arena_wire::afars::{
    AFARS_DYN_CHANNELS, AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind,
    ControlBusAfarsV5Wire, OpTQuadParam, StripLParam, fp16_bits_is_finite,
};
use crate::control::afars::AFARS_ENV_MAX_F32;
use crate::math::{clamp_finite_f32, exp2_signed_oct_f32, fp16_to_f32, recip_nr3_pos_f32};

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

pub(super) struct StaticEnvelopeSummary {
    pub stat_min: [f32; AFARS_MAX_TARGETS],
    pub stat_max: [f32; AFARS_MAX_TARGETS],
    pub z_stat_min: [f32; AFARS_Z_HEAD_DIM],
    pub z_stat_max: [f32; AFARS_Z_HEAD_DIM],
    pub n_targets: usize,
    pub switch_tuples_checked: usize,
    pub used_exact_switch_enum: bool,
}

/// Combines static convex-box envelopes with `L1` `12`-channel dynamic Padé excursions and
/// certifies every active target and optional physical base bound (`0 FDIV`, `0 FSQRT`).
pub(super) fn finalize_and_certify_bibo(
    wire: &ControlBusAfarsV5Wire,
    stat: StaticEnvelopeSummary,
    min_tau_samp: f32,
    bases: Option<&AfarsPhysicalBasesF32>,
) -> AfarsBiboReportF32 {
    let n_targets = stat.n_targets;
    let n_dyn = usize::from(wire.hdr.num_dyn_terms).min(wire.dyn_terms.len());

    // Extract static LFO_SKEW_DELTA[0..4] and DYN_GATE_CH[0..12] envelopes for L1 dynamic bounds.
    let mut skew_lo = [0.0_f32; 4];
    let mut skew_hi = [0.0_f32; 4];
    let mut gate_abs_max = [0.0_f32; AFARS_DYN_CHANNELS];
    for slot in 0..n_targets {
        match AfarsTargetId(wire.target_ids[slot].get()).decode() {
            Some(AfarsTargetKind::LfoSkewDelta { lfo }) => {
                let j = usize::from(lfo);
                skew_lo[j] = stat.stat_min[slot];
                skew_hi[j] = stat.stat_max[slot];
            }
            Some(AfarsTargetKind::DynGateCh { ch }) => {
                let c = usize::from(ch);
                gate_abs_max[c] = stat.stat_min[slot].abs().max(stat.stat_max[slot].abs());
            }
            _ => {}
        }
    }

    let mut m_max = [0.0_f32; AFARS_DYN_CHANNELS];
    for j in 0..4 {
        if (wire.hdr.lfo_active_mask & (1_u8 << j)) != 0 {
            let base_sk =
                clamp_finite_f32(fp16_to_f32(wire.hdr.lfo_skew_fp16[j].get()), -1.0, 1.0, 0.0);
            let sk_min = (base_sk + skew_lo[j]).clamp(-1.0, 1.0);
            let sk_max = (base_sk + skew_hi[j]).clamp(-1.0, 1.0);
            let beta_abs = sk_min.abs().max(sk_max.abs());
            m_max[2 * j] = (1.0 + beta_abs) * UPPER_SLACK_F32;
            m_max[2 * j + 1] = UPPER_SLACK_F32;
        }
    }
    for b in 0..4 {
        let d_env = fp16_to_f32(wire.hdr.env_pade_den_fp16[b].get()).max(0.0);
        m_max[8 + b] = (AFARS_ENV_MAX_F32 * recip_nr3_pos_f32(1.0 + AFARS_ENV_MAX_F32 * d_env))
            * UPPER_SLACK_F32;
    }

    let mut dyn_channel_bounds = [0.0_f32; AFARS_DYN_CHANNELS];
    for c in 0..AFARS_DYN_CHANNELS {
        let w_base = fp16_to_f32(wire.hdr.dyn_gate_base_fp16[c].get()).abs();
        dyn_channel_bounds[c] = (w_base + gate_abs_max[c]) * m_max[c];
    }

    let mut dyn_exc = [0.0_f32; AFARS_MAX_TARGETS];
    let mut all_finite = true;
    for e in 0..n_dyn {
        let edge = &wire.dyn_terms[e];
        let slot = usize::from(edge.target_slot);
        let ch = usize::from(edge.dyn_ch);
        if !fp16_bits_is_finite(edge.weight_fp16.get()) || ch >= AFARS_DYN_CHANNELS {
            all_finite = false;
            continue;
        }
        if slot < n_targets {
            dyn_exc[slot] += fp16_to_f32(edge.weight_fp16.get()).abs() * dyn_channel_bounds[ch];
        }
    }

    let mut z_head_min = [0.0_f32; AFARS_Z_HEAD_DIM];
    let mut z_head_max = [0.0_f32; AFARS_Z_HEAD_DIM];
    let mut z_head_ok = true;
    for m in 0..AFARS_Z_HEAD_DIM {
        let mut z_dyn = 0.0_f32;
        for c in 0..AFARS_DYN_CHANNELS {
            let bits = wire.dyn_z_head_fp16[c][m].get();
            if !fp16_bits_is_finite(bits) {
                all_finite = false;
            } else {
                z_dyn += fp16_to_f32(bits).abs() * dyn_channel_bounds[c];
            }
        }
        z_head_min[m] = stat.z_stat_min[m] - z_dyn;
        z_head_max[m] = stat.z_stat_max[m] + z_dyn;
        if !z_head_min[m].is_finite()
            || !z_head_max[m].is_finite()
            || z_head_min[m] < -MAX_Z_HEAD_ABS_F32
            || z_head_max[m] > MAX_Z_HEAD_ABS_F32
        {
            z_head_ok = false;
        }
    }

    let mut total_min = [0.0_f32; AFARS_MAX_TARGETS];
    let mut total_max = [0.0_f32; AFARS_MAX_TARGETS];
    let mut violating_slots = [false; AFARS_MAX_TARGETS];
    let mut violating_count = 0_usize;

    let mut quad_delay_oct_min = [0.0_f32; 4];
    let mut quad_delay_samp_min = [0.0_f32; 4];
    let mut quad_lfo_depth_oct_max = [0.0_f32; 4];
    let mut quad_ramp_span_oct_max = [0.0_f32; 4];

    for slot in 0..n_targets {
        let t_lo = stat.stat_min[slot] - dyn_exc[slot];
        let t_hi = stat.stat_max[slot] + dyn_exc[slot];
        total_min[slot] = t_lo;
        total_max[slot] = t_hi;

        let tid = AfarsTargetId(wire.target_ids[slot].get());
        let (lo_lim, hi_lim) = tid.canonical_delta_bounds(min_tau_samp);
        let mut ok = all_finite
            && tid.is_valid()
            && t_lo.is_finite()
            && t_hi.is_finite()
            && t_lo >= lo_lim
            && t_hi <= hi_lim;

        if ok && let Some(pb) = bases {
            match tid.decode() {
                Some(AfarsTargetKind::StripL {
                    strip,
                    stage,
                    lane,
                    param: StripLParam::K,
                }) => {
                    let kb = pb.strip_l_k_base[usize::from(strip)][usize::from(stage)]
                        [usize::from(lane)];
                    ok &= (kb + t_lo) >= MIN_TPT_K_F32 && (kb + t_hi) <= MAX_LTV_TPT_K_BASE;
                }
                Some(AfarsTargetKind::OpTQuad { quad, param }) => {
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
            violating_slots[slot] = true;
            violating_count += 1;
        }
    }

    let mut quad_delay_floor_violated = [false; 4];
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
                    quad_delay_floor_violated[q] = true;
                    any_delay_viol = true;
                }
            }
        }
    }

    AfarsBiboReportF32 {
        is_bibo_safe: all_finite && z_head_ok && violating_count == 0 && !any_delay_viol,
        active_targets: n_targets,
        switch_tuples_checked: stat.switch_tuples_checked,
        used_exact_switch_enum: stat.used_exact_switch_enum,
        stat_min: stat.stat_min,
        stat_max: stat.stat_max,
        total_min,
        total_max,
        z_head_min,
        z_head_max,
        dyn_channel_bounds,
        violating_slots,
        violating_count,
        quad_delay_floor_violated,
    }
}
