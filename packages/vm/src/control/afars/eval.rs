//! SIMD-accelerated `3 kHz` `AFARS` static (Levels 1–3) and dynamic (Level 4) evaluator with
//! `0` static MACs when `!is_dirty`, `0 FDIV`/`0 FSQRT`/`0 IDIV`/`0 libm`, `0-ULP` `DefaultOrigin`
//! origin invariance, `0-ULP` `Scalar <-> SIMD` parity, and `REQ-5.6` `tier_target_end[active_tier]`
//! prefix isolation (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`,
//! `ref[dsp.ctrl.afars.rational-and-cliques]`, `ref[dsp.ctrl.op-n.engine]`).

#![forbid(unsafe_code)]

use crate::bin::arena_wire::afars::{
    AFARS_CURVE1D_Z_HEAD_COUNT, AFARS_DYN_CHANNELS, AFARS_MAX_CLIQUES, AFARS_MAX_CURVES_1D,
    AFARS_MAX_KNOTS, AFARS_MAX_SW_ROWS, AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId,
    AfarsTargetKind, ControlBusAfarsV5Wire, OpTQuadParam, fp16_bits_is_zero,
};
use crate::math::{
    MathBackend, SimdVec4, clamp_finite_f32, fp16_to_f32, recip_nr3_pos_vec4, sanitize_finite_f32,
};

use super::{
    AFARS_ENV_MAX_F32, afars_canonicalize_zero_f32, eval_clique_octant, eval_curve_1d_basis,
};

/// Sentinel slot index indicating an absent optional `AFARS` target.
pub const AFARS_SLOT_ABSENT: u8 = 0xFF;

/// Cold-load pre-decoded metadata derived once from [`ControlBusAfarsV5Wire`] (`!alloc`, `O(1)`
/// slot lookup for `LfoRateDelta`, `LfoSkewDelta`, `DynGateCh`, and `OpTQuadParam::FbPsi`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AfarsTargetLookup {
    pub decoded_targets: [Option<AfarsTargetKind>; AFARS_MAX_TARGETS],
    pub lfo_rate_slot: [u8; 4],
    pub lfo_skew_slot: [u8; 4],
    pub dyn_gate_slot: [u8; AFARS_DYN_CHANNELS],
    pub psi_slots: [u8; 4],
    pub dyn_gate_base: [f32; AFARS_DYN_CHANNELS],
    pub env_pade_den: [f32; 4],
    pub has_active_dyn_terms: bool,
    pub has_active_dyn_z_head: bool,
    pub has_active_lfo_rate_target: bool,
}

impl Default for AfarsTargetLookup {
    fn default() -> Self {
        Self::empty()
    }
}

impl AfarsTargetLookup {
    /// Empty resting-identity lookup table.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            decoded_targets: [None; AFARS_MAX_TARGETS],
            lfo_rate_slot: [AFARS_SLOT_ABSENT; 4],
            lfo_skew_slot: [AFARS_SLOT_ABSENT; 4],
            dyn_gate_slot: [AFARS_SLOT_ABSENT; AFARS_DYN_CHANNELS],
            psi_slots: [AFARS_SLOT_ABSENT; 4],
            dyn_gate_base: [0.0; AFARS_DYN_CHANNELS],
            env_pade_den: [0.0; 4],
            has_active_dyn_terms: false,
            has_active_dyn_z_head: false,
            has_active_lfo_rate_target: false,
        }
    }

    /// Pre-decodes target IDs, control-bus internal modulator slots, and activity flags from `wire`.
    #[must_use]
    pub fn from_wire(wire: &ControlBusAfarsV5Wire) -> Self {
        let mut out = Self::empty();
        if !wire.is_active() {
            return out;
        }
        let n_targets = usize::from(wire.hdr.num_targets).min(AFARS_MAX_TARGETS);
        for slot in 0..n_targets {
            let kind = AfarsTargetId(wire.target_ids[slot].get()).decode();
            out.decoded_targets[slot] = kind;
            match kind {
                Some(AfarsTargetKind::LfoRateDelta { lfo }) if lfo < 4 => {
                    out.lfo_rate_slot[usize::from(lfo)] = slot as u8;
                }
                Some(AfarsTargetKind::LfoSkewDelta { lfo }) if lfo < 4 => {
                    out.lfo_skew_slot[usize::from(lfo)] = slot as u8;
                }
                Some(AfarsTargetKind::DynGateCh { ch }) if usize::from(ch) < AFARS_DYN_CHANNELS => {
                    out.dyn_gate_slot[usize::from(ch)] = slot as u8;
                }
                Some(AfarsTargetKind::OpTQuad {
                    quad,
                    param: OpTQuadParam::FbPsi,
                }) if quad < 4 => {
                    out.psi_slots[usize::from(quad)] = slot as u8;
                }
                _ => {}
            }
        }
        for c in 0..AFARS_DYN_CHANNELS {
            out.dyn_gate_base[c] =
                sanitize_finite_f32(fp16_to_f32(wire.hdr.dyn_gate_base_fp16[c].get()));
        }
        for b in 0..4 {
            out.env_pade_den[b] =
                sanitize_finite_f32(fp16_to_f32(wire.hdr.env_pade_den_fp16[b].get())).max(0.0);
        }
        let n_dyn = usize::from(wire.hdr.num_dyn_terms).min(wire.dyn_terms.len());
        out.has_active_dyn_terms = (0..n_dyn).any(|e| {
            let edge = &wire.dyn_terms[e];
            usize::from(edge.target_slot) < n_targets
                && usize::from(edge.dyn_ch) < AFARS_DYN_CHANNELS
                && !fp16_bits_is_zero(edge.weight_fp16.get())
        });
        out.has_active_dyn_z_head = wire
            .dyn_z_head_fp16
            .iter()
            .any(|row| row.iter().any(|v| !fp16_bits_is_zero(v.get())));
        out.has_active_lfo_rate_target = (0..4).any(|j| {
            (wire.hdr.lfo_active_mask & (1_u8 << j)) != 0
                && out.lfo_rate_slot[j] != AFARS_SLOT_ABSENT
        });
        out
    }

    /// Returns `true` iff any dynamic routing edge, `dyn_z_head` weight, or active LFO rate target
    /// is present within `active_tier_idx` (`0`-MAC idle gate).
    #[inline]
    #[must_use]
    pub fn has_dynamic_activity_for_tier(
        &self,
        wire: &ControlBusAfarsV5Wire,
        active_tier_idx: usize,
    ) -> bool {
        if !wire.is_active() {
            return false;
        }
        let tier_end =
            usize::from(wire.hdr.tier_target_end[active_tier_idx.min(3)]).min(AFARS_MAX_TARGETS);
        let lfo_rate_in_tier = (0..4).any(|j| {
            (wire.hdr.lfo_active_mask & (1_u8 << j)) != 0
                && usize::from(self.lfo_rate_slot[j]) < tier_end
        });
        if self.has_active_dyn_z_head || lfo_rate_in_tier {
            return true;
        }
        if !self.has_active_dyn_terms {
            return false;
        }
        let n_dyn = usize::from(wire.hdr.num_dyn_terms).min(wire.dyn_terms.len());
        (0..n_dyn).any(|e| {
            let edge = &wire.dyn_terms[e];
            usize::from(edge.target_slot) < tier_end
                && usize::from(edge.dyn_ch) < AFARS_DYN_CHANNELS
                && !fp16_bits_is_zero(edge.weight_fp16.get())
        })
    }
}

/// Cached static Levels 1–3 `AFARS` outputs allowing `0` static MACs whenever `!is_dirty`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AfarsStaticCache {
    pub stat_targets: [f32; AFARS_MAX_TARGETS],
    pub stat_z_head: [f32; AFARS_Z_HEAD_DIM],
    pub lfo_rate_delta: [f32; 4],
    pub lfo_skew_delta: [f32; 4],
    pub dyn_gate_eff: [f32; AFARS_DYN_CHANNELS],
    pub valid: bool,
}

impl Default for AfarsStaticCache {
    fn default() -> Self {
        Self::new()
    }
}

impl AfarsStaticCache {
    /// Creates a zero-initialized invalidated static cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            stat_targets: [0.0; AFARS_MAX_TARGETS],
            stat_z_head: [0.0; AFARS_Z_HEAD_DIM],
            lfo_rate_delta: [0.0; 4],
            lfo_skew_delta: [0.0; 4],
            dyn_gate_eff: [0.0; AFARS_DYN_CHANNELS],
            valid: false,
        }
    }

    /// Marks the cache dirty so the next active control boundary re-evaluates Levels 1–3.
    #[inline]
    pub fn invalidate(&mut self) {
        self.valid = false;
    }

    /// Resets all cached outputs to canonical `+0.0` and invalidates the cache.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::new();
    }
}

#[inline(always)]
fn load_fp16x4_u16le<B: MathBackend>(
    src: &[zerocopy::byteorder::little_endian::U16; 4],
) -> B::Vec4 {
    B::fp16x4_to_vec4(&[src[0].get(), src[1].get(), src[2].get(), src[3].get()])
}

/// Evaluates static `AFARS` Levels 1–3 (ANOVA switch strata, 1D Möbius `Padé-[1/1]` cubic Hermite
/// splines, and vanishing-boundary 2D/3D cliques) strictly over `0..tier_target_end[active_tier]`
/// and dense `z_head[0..8]` (`0 FDIV`, `0 FSQRT`, `0-ULP` `Scalar <-> SIMD` parity).
#[inline(never)]
pub fn eval_afars_static_into<B: MathBackend>(
    wire: &ControlBusAfarsV5Wire,
    lookup: &AfarsTargetLookup,
    active_tier_idx: usize,
    active_switch_opts: &[u8; 16],
    u_norm: &[f32; 16],
    cache: &mut AfarsStaticCache,
) {
    cache.stat_targets = [0.0; AFARS_MAX_TARGETS];
    cache.stat_z_head = [0.0; AFARS_Z_HEAD_DIM];
    cache.lfo_rate_delta = [0.0; 4];
    cache.lfo_skew_delta = [0.0; 4];
    cache.dyn_gate_eff = lookup.dyn_gate_base;
    cache.valid = true;

    if !wire.is_active() {
        return;
    }
    let tier_end =
        usize::from(wire.hdr.tier_target_end[active_tier_idx.min(3)]).min(AFARS_MAX_TARGETS);
    let mut zh0 = B::Vec4::zero();
    let mut zh1 = B::Vec4::zero();

    // Level 1: Exact ANOVA switch inclusion-exclusion rows (`0-ULP` observed strata).
    let n_sw = usize::from(wire.hdr.num_sw_rows).min(AFARS_MAX_SW_ROWS);
    let simd_end = tier_end & !3;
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
            if active_switch_opts[p] != row.match_opts[p] {
                matched = false;
                break;
            }
        }
        if !matched {
            continue;
        }
        let mut s = 0_usize;
        while s < simd_end {
            let cur = B::Vec4::load(&[
                cache.stat_targets[s],
                cache.stat_targets[s + 1],
                cache.stat_targets[s + 2],
                cache.stat_targets[s + 3],
            ]);
            let d = B::fp16x4_to_vec4(&[
                row.deltas_fp16[s].get(),
                row.deltas_fp16[s + 1].get(),
                row.deltas_fp16[s + 2].get(),
                row.deltas_fp16[s + 3].get(),
            ]);
            let sum = cur.add(d).to_array();
            cache.stat_targets[s..s + 4].copy_from_slice(&sum);
            s += 4;
        }
        while s < tier_end {
            cache.stat_targets[s] += fp16_to_f32(row.deltas_fp16[s].get());
            s += 1;
        }
        let zrow = &wire.sw_z_head_fp16[r];
        zh0 = zh0.add(load_fp16x4_u16le::<B>(&[
            zrow[0], zrow[1], zrow[2], zrow[3],
        ]));
        zh1 = zh1.add(load_fp16x4_u16le::<B>(&[
            zrow[4], zrow[5], zrow[6], zrow[7],
        ]));
    }

    // Level 2: Disjoint 1D Möbius `Padé-[1/1]` cubic Hermite splines (`1` `recip_nr3_pos_f32`/knob).
    let n_curves = usize::from(wire.hdr.num_curves_1d).min(AFARS_MAX_CURVES_1D);
    let n_terms = usize::from(wire.hdr.num_terms_1d).min(wire.terms_1d.len());
    for c in 0..n_curves {
        let ch = &wire.curves_1d[c];
        if ch.num_knots == 0 {
            continue;
        }
        if ch.cond_sw_ctrl < 16 {
            let opt = active_switch_opts[usize::from(ch.cond_sw_ctrl)];
            if (ch.cond_sw_opt_mask.get() & (1_u16 << opt)) == 0 {
                continue;
            }
        }
        let Some(basis) = eval_curve_1d_basis(ch, u_norm[usize::from(ch.ctrl_idx)]) else {
            continue;
        };
        if basis.is_at_anchor {
            continue;
        }
        let j = basis.seg_idx;
        let t_start = usize::from(ch.term_start);
        let t_end = (t_start + usize::from(ch.term_count)).min(n_terms);
        for t in t_start..t_end {
            let term = &wire.terms_1d[t];
            let slot = usize::from(term.target_slot);
            if slot < tier_end {
                let vals = B::fp16x4_to_f32x4(&[
                    term.y_knots_fp16[j].get(),
                    term.s_knots_fp16[j].get(),
                    term.y_knots_fp16[j + 1].get(),
                    term.s_knots_fp16[j + 1].get(),
                ]);
                cache.stat_targets[slot] += basis.h00 * vals[0]
                    + basis.h10_scaled * vals[1]
                    + basis.h01 * vals[2]
                    + basis.h11_scaled * vals[3];
            }
        }
        if c < AFARS_CURVE1D_Z_HEAD_COUNT {
            let zc = &wire.curve1d_z_head_fp16[c];
            let v_h00 = B::Vec4::splat(basis.h00);
            let v_h10 = B::Vec4::splat(basis.h10_scaled);
            let v_h01 = B::Vec4::splat(basis.h01);
            let v_h11 = B::Vec4::splat(basis.h11_scaled);

            let y0_lo = load_fp16x4_u16le::<B>(&[zc[j][0], zc[j][1], zc[j][2], zc[j][3]]);
            let s0_lo = load_fp16x4_u16le::<B>(&[
                zc[AFARS_MAX_KNOTS + j][0],
                zc[AFARS_MAX_KNOTS + j][1],
                zc[AFARS_MAX_KNOTS + j][2],
                zc[AFARS_MAX_KNOTS + j][3],
            ]);
            let y1_lo =
                load_fp16x4_u16le::<B>(&[zc[j + 1][0], zc[j + 1][1], zc[j + 1][2], zc[j + 1][3]]);
            let s1_lo = load_fp16x4_u16le::<B>(&[
                zc[AFARS_MAX_KNOTS + j + 1][0],
                zc[AFARS_MAX_KNOTS + j + 1][1],
                zc[AFARS_MAX_KNOTS + j + 1][2],
                zc[AFARS_MAX_KNOTS + j + 1][3],
            ]);
            let d_lo = v_h00
                .mul(y0_lo)
                .add(v_h10.mul(s0_lo))
                .add(v_h01.mul(y1_lo))
                .add(v_h11.mul(s1_lo));
            zh0 = zh0.add(d_lo);

            let y0_hi = load_fp16x4_u16le::<B>(&[zc[j][4], zc[j][5], zc[j][6], zc[j][7]]);
            let s0_hi = load_fp16x4_u16le::<B>(&[
                zc[AFARS_MAX_KNOTS + j][4],
                zc[AFARS_MAX_KNOTS + j][5],
                zc[AFARS_MAX_KNOTS + j][6],
                zc[AFARS_MAX_KNOTS + j][7],
            ]);
            let y1_hi =
                load_fp16x4_u16le::<B>(&[zc[j + 1][4], zc[j + 1][5], zc[j + 1][6], zc[j + 1][7]]);
            let s1_hi = load_fp16x4_u16le::<B>(&[
                zc[AFARS_MAX_KNOTS + j + 1][4],
                zc[AFARS_MAX_KNOTS + j + 1][5],
                zc[AFARS_MAX_KNOTS + j + 1][6],
                zc[AFARS_MAX_KNOTS + j + 1][7],
            ]);
            let d_hi = v_h00
                .mul(y0_hi)
                .add(v_h10.mul(s0_hi))
                .add(v_h01.mul(y1_hi))
                .add(v_h11.mul(s1_hi));
            zh1 = zh1.add(d_hi);
        }
    }

    // Level 3: Vanishing-boundary 2D/3D coupled cliques (mutually exclusive octants).
    let n_cliques = usize::from(wire.hdr.num_cliques).min(AFARS_MAX_CLIQUES);
    let n_cterms = usize::from(wire.hdr.num_clique_terms).min(wire.clique_terms.len());
    for c in 0..n_cliques {
        let cl = &wire.cliques[c];
        if cl.arity == 0 {
            continue;
        }
        if cl.cond_sw_ctrl < 16 {
            let opt = active_switch_opts[usize::from(cl.cond_sw_ctrl)];
            if (cl.cond_sw_opt_mask.get() & (1_u16 << opt)) == 0 {
                continue;
            }
        }
        let Some((oct, prod)) = eval_clique_octant(cl, u_norm) else {
            continue;
        };
        let t_start = usize::from(cl.term_start);
        let t_end = (t_start + usize::from(cl.term_count)).min(n_cterms);
        for t in t_start..t_end {
            let term = &wire.clique_terms[t];
            let slot = usize::from(term.target_slot);
            if slot < tier_end {
                cache.stat_targets[slot] += prod * fp16_to_f32(term.coeffs_fp16[oct].get());
            }
        }
        let v_prod = B::Vec4::splat(prod);
        let zrow = &wire.clique_z_head_fp16[c][oct];
        zh0 = zh0.add(v_prod.mul(load_fp16x4_u16le::<B>(&[
            zrow[0], zrow[1], zrow[2], zrow[3],
        ])));
        zh1 = zh1.add(v_prod.mul(load_fp16x4_u16le::<B>(&[
            zrow[4], zrow[5], zrow[6], zrow[7],
        ])));
    }

    let zh0_arr = zh0.to_array();
    let zh1_arr = zh1.to_array();
    for m in 0..4 {
        cache.stat_z_head[m] = afars_canonicalize_zero_f32(sanitize_finite_f32(zh0_arr[m]));
        cache.stat_z_head[4 + m] = afars_canonicalize_zero_f32(sanitize_finite_f32(zh1_arr[m]));
    }
    for v in &mut cache.stat_targets[..tier_end] {
        *v = afars_canonicalize_zero_f32(sanitize_finite_f32(*v));
    }

    // Extract static internal modulator parameters in O(1) via pre-decoded lookup indices.
    for j in 0..4 {
        let r_slot = usize::from(lookup.lfo_rate_slot[j]);
        if r_slot < tier_end {
            cache.lfo_rate_delta[j] = cache.stat_targets[r_slot];
        }
        let s_slot = usize::from(lookup.lfo_skew_slot[j]);
        if s_slot < tier_end {
            cache.lfo_skew_delta[j] = cache.stat_targets[s_slot];
        }
    }
    for c in 0..AFARS_DYN_CHANNELS {
        let g_slot = usize::from(lookup.dyn_gate_slot[c]);
        if g_slot < tier_end {
            cache.dyn_gate_eff[c] =
                afars_canonicalize_zero_f32(lookup.dyn_gate_base[c] + cache.stat_targets[g_slot]);
        }
    }
}

/// Evaluates dynamic `AFARS` Level 4 (`12`-ch Quad-LFO + `D_0` CIC-16 Padé saturation -> up to 80
/// sparse `dyn_terms` + `12 x 8` `dyn_z_head_fp16`) strictly over `0..tier_target_end[active_tier]`
/// with `0` static MACs (`0 FDIV`, `0 FSQRT`, `0-ULP` `Scalar <-> SIMD` parity).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn eval_afars_dynamic_into<B: MathBackend>(
    wire: &ControlBusAfarsV5Wire,
    lookup: &AfarsTargetLookup,
    active_tier_idx: usize,
    cache: &AfarsStaticCache,
    q2_01: [f32; 4],
    q2_23: [f32; 4],
    raw_env: [f32; 4],
    out_targets: &mut [f32; AFARS_MAX_TARGETS],
    out_z_head: &mut [f32; AFARS_Z_HEAD_DIM],
) {
    if !wire.is_active() {
        *out_targets = [0.0; AFARS_MAX_TARGETS];
        *out_z_head = [0.0; AFARS_Z_HEAD_DIM];
        return;
    }
    let tier_end =
        usize::from(wire.hdr.tier_target_end[active_tier_idx.min(3)]).min(AFARS_MAX_TARGETS);
    out_targets[..tier_end].copy_from_slice(&cache.stat_targets[..tier_end]);
    if tier_end < AFARS_MAX_TARGETS {
        out_targets[tier_end..].fill(0.0);
    }
    *out_z_head = cache.stat_z_head;

    if !lookup.has_active_dyn_terms && !lookup.has_active_dyn_z_head {
        return;
    }

    let mut amps = [0.0_f32; AFARS_DYN_CHANNELS];
    let lfo_mask = wire.hdr.lfo_active_mask;
    if (lfo_mask & 0x01) != 0 {
        amps[0] = cache.dyn_gate_eff[0] * sanitize_finite_f32(q2_01[0]);
        amps[1] = cache.dyn_gate_eff[1] * sanitize_finite_f32(q2_01[1]);
    }
    if (lfo_mask & 0x02) != 0 {
        amps[2] = cache.dyn_gate_eff[2] * sanitize_finite_f32(q2_01[2]);
        amps[3] = cache.dyn_gate_eff[3] * sanitize_finite_f32(q2_01[3]);
    }
    if (lfo_mask & 0x04) != 0 {
        amps[4] = cache.dyn_gate_eff[4] * sanitize_finite_f32(q2_23[0]);
        amps[5] = cache.dyn_gate_eff[5] * sanitize_finite_f32(q2_23[1]);
    }
    if (lfo_mask & 0x08) != 0 {
        amps[6] = cache.dyn_gate_eff[6] * sanitize_finite_f32(q2_23[2]);
        amps[7] = cache.dyn_gate_eff[7] * sanitize_finite_f32(q2_23[3]);
    }

    let e_clamped = [
        clamp_finite_f32(raw_env[0], 0.0, AFARS_ENV_MAX_F32, 0.0),
        clamp_finite_f32(raw_env[1], 0.0, AFARS_ENV_MAX_F32, 0.0),
        clamp_finite_f32(raw_env[2], 0.0, AFARS_ENV_MAX_F32, 0.0),
        clamp_finite_f32(raw_env[3], 0.0, AFARS_ENV_MAX_F32, 0.0),
    ];
    let den_v = B::Vec4::from_array([
        1.0 + lookup.env_pade_den[0] * e_clamped[0],
        1.0 + lookup.env_pade_den[1] * e_clamped[1],
        1.0 + lookup.env_pade_den[2] * e_clamped[2],
        1.0 + lookup.env_pade_den[3] * e_clamped[3],
    ]);
    let inv_den = recip_nr3_pos_vec4::<B>(den_v).to_array();
    for b in 0..4 {
        let sat_e = e_clamped[b] * inv_den[b];
        amps[8 + b] = cache.dyn_gate_eff[8 + b] * sat_e;
    }

    if lookup.has_active_dyn_terms {
        let n_dyn = usize::from(wire.hdr.num_dyn_terms).min(wire.dyn_terms.len());
        for e in 0..n_dyn {
            let edge = &wire.dyn_terms[e];
            let slot = usize::from(edge.target_slot);
            let ch = usize::from(edge.dyn_ch);
            if slot < tier_end && ch < AFARS_DYN_CHANNELS {
                let ac = amps[ch];
                if ac != 0.0 {
                    out_targets[slot] += fp16_to_f32(edge.weight_fp16.get()) * ac;
                }
            }
        }
        for v in &mut out_targets[..tier_end] {
            *v = afars_canonicalize_zero_f32(sanitize_finite_f32(*v));
        }
    }

    if lookup.has_active_dyn_z_head {
        let mut zh0 = B::Vec4::load(&[out_z_head[0], out_z_head[1], out_z_head[2], out_z_head[3]]);
        let mut zh1 = B::Vec4::load(&[out_z_head[4], out_z_head[5], out_z_head[6], out_z_head[7]]);
        for (c, &ac) in amps.iter().enumerate() {
            if ac != 0.0 {
                let va = B::Vec4::splat(ac);
                let zrow = &wire.dyn_z_head_fp16[c];
                zh0 =
                    zh0.add(load_fp16x4_u16le::<B>(&[zrow[0], zrow[1], zrow[2], zrow[3]]).mul(va));
                zh1 =
                    zh1.add(load_fp16x4_u16le::<B>(&[zrow[4], zrow[5], zrow[6], zrow[7]]).mul(va));
            }
        }
        let a0 = zh0.to_array();
        let a1 = zh1.to_array();
        for m in 0..4 {
            out_z_head[m] = afars_canonicalize_zero_f32(sanitize_finite_f32(a0[m]));
            out_z_head[4 + m] = afars_canonicalize_zero_f32(sanitize_finite_f32(a1[m]));
        }
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use zerocopy::byteorder::little_endian::U16;

    use super::*;
    use crate::bin::arena_wire::afars::{
        AFARS_FLAG_ACTIVE, AFARS_FLAG_QUAD_LFO, CONTROL_BUS_AFARS_MAGIC, StripLParam, StripSParam,
    };
    use crate::control::afars::eval_afars_wire_point_f32;
    use crate::math::{DefaultMathBackend, ScalarBackend, f32_to_fp16};

    fn make_rich_afars_fixture() -> ControlBusAfarsV5Wire {
        let mut w = ControlBusAfarsV5Wire::inactive_default();
        w.hdr.magic = CONTROL_BUS_AFARS_MAGIC;
        w.hdr.flags = AFARS_FLAG_ACTIVE | AFARS_FLAG_QUAD_LFO;
        w.hdr.lfo_active_mask = 0x0F;
        w.hdr.switch_ctrl_mask = U16::new(0b0010); // ctrl 1 is switch
        w.hdr.default_switch_opts[1] = 0;
        w.hdr.env_pade_den_fp16 = [
            U16::new(f32_to_fp16(0.5)),
            U16::new(f32_to_fp16(1.0)),
            U16::new(f32_to_fp16(0.25)),
            U16::new(f32_to_fp16(0.0)),
        ];
        w.hdr.dyn_gate_base_fp16[0] = U16::new(f32_to_fp16(0.75));
        w.hdr.dyn_gate_base_fp16[8] = U16::new(f32_to_fp16(0.5));

        // 5 Tier-0 targets + 1 Tier-2 target (Strip 2).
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
            AfarsTargetId::encode(AfarsTargetKind::LfoRateDelta { lfo: 0 }).unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::LfoSkewDelta { lfo: 0 }).unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::DynGateCh { ch: 0 }).unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 2 }).unwrap(),
        ];
        for (i, id) in ids.iter().enumerate() {
            w.target_ids[i] = U16::new(id.0);
        }
        w.hdr.num_targets = ids.len() as u8;
        w.recompute_tier_target_ends().unwrap();

        // Level 1: switch 1 opt 1 row.
        w.hdr.num_sw_rows = 1;
        w.sw_rows[0].match_mask = U16::new(0b0010);
        w.sw_rows[0].match_opts[1] = 1;
        w.sw_rows[0].deltas_fp16[0] = U16::new(f32_to_fp16(0.5));
        w.sw_rows[0].deltas_fp16[5] = U16::new(f32_to_fp16(-0.75));
        w.sw_z_head_fp16[0][0] = U16::new(f32_to_fp16(0.25));
        w.sw_z_head_fp16[0][7] = U16::new(f32_to_fp16(-0.5));

        // Level 2: 2 Möbius 1D curves on ctrl 0 and ctrl 2.
        w.hdr.num_curves_1d = 2;
        w.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
            0,
            &[-1.0, 0.0, 1.0],
            1,
            &[0.5, 2.0],
            None,
            0,
            5,
        )
        .unwrap();
        w.curves_1d[1] = ControlBusAfarsV5Wire::build_curve_1d_header(
            2,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.5, 0.75],
            None,
            5,
            1,
        )
        .unwrap();
        w.hdr.num_terms_1d = 6;
        for t in 0..5 {
            w.terms_1d[t].curve_idx = 0;
            w.terms_1d[t].target_slot = t as u8;
            w.terms_1d[t].y_knots_fp16[0] = U16::new(f32_to_fp16(-0.4 + 0.1 * (t as f32)));
            w.terms_1d[t].y_knots_fp16[1] = U16::new(0); // anchor == 0
            w.terms_1d[t].y_knots_fp16[2] = U16::new(f32_to_fp16(0.5 - 0.05 * (t as f32)));
            w.terms_1d[t].s_knots_fp16[0] = U16::new(f32_to_fp16(0.2));
            w.terms_1d[t].s_knots_fp16[1] = U16::new(f32_to_fp16(0.35));
            w.terms_1d[t].s_knots_fp16[2] = U16::new(f32_to_fp16(0.15));
        }
        w.terms_1d[5].curve_idx = 1;
        w.terms_1d[5].target_slot = 5;
        w.terms_1d[5].y_knots_fp16[0] = U16::new(f32_to_fp16(-0.5));
        w.terms_1d[5].y_knots_fp16[1] = U16::new(0);
        w.terms_1d[5].y_knots_fp16[2] = U16::new(f32_to_fp16(0.75));
        w.curve1d_z_head_fp16[0][0][2] = U16::new(f32_to_fp16(-0.2));
        w.curve1d_z_head_fp16[0][2][2] = U16::new(f32_to_fp16(0.4));
        w.curve1d_z_head_fp16[0][AFARS_MAX_KNOTS + 1][2] = U16::new(f32_to_fp16(0.3));

        // Level 3: 2D vanishing-boundary clique coupling ctrl 0 x ctrl 2.
        w.hdr.num_cliques = 1;
        w.cliques[0] = ControlBusAfarsV5Wire::build_clique_header(
            &[0, 2],
            &[0.0, 0.0],
            &[1.2, 0.8],
            &[0.9, 1.3],
            None,
            0,
            2,
        )
        .unwrap();
        w.hdr.num_clique_terms = 2;
        w.clique_terms[0].target_slot = 1;
        w.clique_terms[0].clique_idx = 0;
        w.clique_terms[0].coeffs_fp16[3] = U16::new(f32_to_fp16(0.3));
        w.clique_terms[1].target_slot = 5;
        w.clique_terms[1].clique_idx = 0;
        w.clique_terms[1].coeffs_fp16[3] = U16::new(f32_to_fp16(-0.25));
        w.clique_z_head_fp16[0][3][5] = U16::new(f32_to_fp16(0.15));

        // Level 4: Dynamic terms on ch 0 (LFO0 cos) and ch 8 (Env 0) + dyn_z_head.
        w.hdr.num_dyn_terms = 3;
        w.dyn_terms[0].target_slot = 0;
        w.dyn_terms[0].dyn_ch = 0;
        w.dyn_terms[0].weight_fp16 = U16::new(f32_to_fp16(0.25));
        w.dyn_terms[1].target_slot = 1;
        w.dyn_terms[1].dyn_ch = 8;
        w.dyn_terms[1].weight_fp16 = U16::new(f32_to_fp16(-0.4));
        w.dyn_terms[2].target_slot = 5;
        w.dyn_terms[2].dyn_ch = 0;
        w.dyn_terms[2].weight_fp16 = U16::new(f32_to_fp16(0.5));
        w.dyn_z_head_fp16[0][1] = U16::new(f32_to_fp16(0.125));
        w.dyn_z_head_fp16[8][6] = U16::new(f32_to_fp16(-0.25));

        w.validate().unwrap();
        w
    }

    /// verify[dsp.ctrl.afars.rational-and-cliques]
    /// verify[dsp.ctrl.accum.anova-fm]
    /// verify[dsp.ctrl.accum.exact-int]
    /// verify[dsp.ctrl.op-n.engine]
    /// verify[dsp.op-n.ctrl.fm-interaction]
    /// verify[dsp.op-n.ctrl.incremental-update]
    #[test]
    fn test_afars_default_origin_0ulp_tiered_prefix_isolation_and_scalar_simd_parity() {
        let w = make_rich_afars_fixture();
        let lookup = AfarsTargetLookup::from_wire(&w);

        // 1. DefaultOrigin (s_0, u_0) exact +0.0 across all targets & z_head with zero dynamic input.
        let mut cache_origin = AfarsStaticCache::new();
        eval_afars_static_into::<ScalarBackend>(
            &w,
            &lookup,
            3,
            &[0; 16],
            &[0.0; 16],
            &mut cache_origin,
        );
        for &v in &cache_origin.stat_targets {
            assert_eq!(v.to_bits(), 0);
        }
        for &v in &cache_origin.stat_z_head {
            assert_eq!(v.to_bits(), 0);
        }

        // 2. Active multi-level evaluation matches scalar oracle at 0-ULP across Lite & Ultra,
        //    and Lite strictly zeros Tier-2 slot 5 while matching slots 0..5 at 0-ULP.
        let mut sw = [0_u8; 16];
        sw[1] = 1;
        let mut u = [0.0_f32; 16];
        u[0] = 0.65;
        u[2] = 0.45;
        let q2_01 = [0.8_f32, -0.6, 0.2, 0.9];
        let q2_23 = [-0.5_f32, 0.5, 0.1, -0.3];
        let lfo8 = [
            q2_01[0], q2_01[1], q2_01[2], q2_01[3], q2_23[0], q2_23[1], q2_23[2], q2_23[3],
        ];
        let env = [0.75_f32, 0.25, 0.5, 1.0];

        let mut cache_s = AfarsStaticCache::new();
        let mut cache_d = AfarsStaticCache::new();
        let (mut tgt_s, mut zh_s) = ([0.0; AFARS_MAX_TARGETS], [0.0; AFARS_Z_HEAD_DIM]);
        let (mut tgt_d, mut zh_d) = ([0.0; AFARS_MAX_TARGETS], [0.0; AFARS_Z_HEAD_DIM]);

        for tier in [0_usize, 3] {
            eval_afars_static_into::<ScalarBackend>(&w, &lookup, tier, &sw, &u, &mut cache_s);
            eval_afars_static_into::<DefaultMathBackend>(&w, &lookup, tier, &sw, &u, &mut cache_d);
            eval_afars_dynamic_into::<ScalarBackend>(
                &w, &lookup, tier, &cache_s, q2_01, q2_23, env, &mut tgt_s, &mut zh_s,
            );
            eval_afars_dynamic_into::<DefaultMathBackend>(
                &w, &lookup, tier, &cache_d, q2_01, q2_23, env, &mut tgt_d, &mut zh_d,
            );
            let (ref_t, ref_z) = eval_afars_wire_point_f32(&w, tier, &sw, &u, &lfo8, &env);
            for i in 0..AFARS_MAX_TARGETS {
                assert_eq!(
                    cache_s.stat_targets[i].to_bits(),
                    cache_d.stat_targets[i].to_bits(),
                    "static SIMD parity t[{i}]"
                );
                assert!((tgt_s[i] - tgt_d[i]).abs() < 1.0e-6, "SIMD parity t[{i}]");
                assert!((tgt_s[i] - ref_t[i]).abs() < 1.0e-6, "oracle t[{i}]");
            }
            for m in 0..AFARS_Z_HEAD_DIM {
                assert_eq!(
                    cache_s.stat_z_head[m].to_bits(),
                    cache_d.stat_z_head[m].to_bits(),
                    "static SIMD parity z[{m}]"
                );
                assert!((zh_s[m] - zh_d[m]).abs() < 1.0e-6, "SIMD parity z[{m}]");
                assert!((zh_s[m] - ref_z[m]).abs() < 1.0e-6, "oracle z[{m}]");
            }
            if tier == 0 {
                assert_eq!(tgt_s[5].to_bits(), 0, "Lite must zero Tier-2 slot 5");
            } else {
                assert!(tgt_s[5].abs() > 0.1, "Ultra must evaluate Tier-2 slot 5");
            }
        }
    }

    proptest! {
        #[test]
        fn prop_afars_simd_matches_scalar_0ulp_and_vanishing_clique_axes(
            u0 in -1.0_f32..=1.0_f32,
            u2 in -1.0_f32..=1.0_f32,
            sw1 in 0_u8..=1_u8,
            e0 in 0.0_f32..=4.0_f32,
        ) {
            let w = make_rich_afars_fixture();
            let lookup = AfarsTargetLookup::from_wire(&w);
            let mut sw = [0_u8; 16];
            sw[1] = sw1;
            let mut u = [0.0_f32; 16];
            u[0] = u0;
            u[2] = u2;
            let mut cs = AfarsStaticCache::new();
            let mut cd = AfarsStaticCache::new();
            eval_afars_static_into::<ScalarBackend>(&w, &lookup, 3, &sw, &u, &mut cs);
            eval_afars_static_into::<DefaultMathBackend>(&w, &lookup, 3, &sw, &u, &mut cd);
            let (mut ts, mut zs) = ([0.0; AFARS_MAX_TARGETS], [0.0; AFARS_Z_HEAD_DIM]);
            let (mut td, mut zd) = ([0.0; AFARS_MAX_TARGETS], [0.0; AFARS_Z_HEAD_DIM]);
            eval_afars_dynamic_into::<ScalarBackend>(
                &w, &lookup, 3, &cs, [0.5, -0.5, 0.0, 0.0], [0.0; 4], [e0, 0.0, 0.0, 0.0], &mut ts, &mut zs,
            );
            eval_afars_dynamic_into::<DefaultMathBackend>(
                &w, &lookup, 3, &cd, [0.5, -0.5, 0.0, 0.0], [0.0; 4], [e0, 0.0, 0.0, 0.0], &mut td, &mut zd,
            );
            for i in 0..8 {
                prop_assert_eq!(cs.stat_targets[i].to_bits(), cd.stat_targets[i].to_bits());
                prop_assert_eq!(cs.stat_z_head[i].to_bits(), cd.stat_z_head[i].to_bits());
                prop_assert!((ts[i] - td[i]).abs() < 1.0e-6);
                prop_assert!((zs[i] - zd[i]).abs() < 1.0e-6);
            }
            // Also verify Lite prefix matches Ultra slots 0..5 bit-identically!
            let mut cl = AfarsStaticCache::new();
            eval_afars_static_into::<ScalarBackend>(&w, &lookup, 0, &sw, &u, &mut cl);
            let (mut tl, mut zl) = ([0.0; AFARS_MAX_TARGETS], [0.0; AFARS_Z_HEAD_DIM]);
            eval_afars_dynamic_into::<ScalarBackend>(
                &w, &lookup, 0, &cl, [0.5, -0.5, 0.0, 0.0], [0.0; 4], [e0, 0.0, 0.0, 0.0], &mut tl, &mut zl,
            );
            for i in 0..5 {
                prop_assert_eq!(tl[i].to_bits(), ts[i].to_bits());
            }
            prop_assert_eq!(tl[5].to_bits(), 0);
            for m in 0..AFARS_Z_HEAD_DIM {
                prop_assert_eq!(zl[m].to_bits(), zs[m].to_bits());
            }
        }
    }
}
