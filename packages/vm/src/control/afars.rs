//! Anchored Functional-ANOVA Rational-Simplicial (`AFARS`) runtime math primitives and
//! `< 1.5 µs` cubic-Bernstein convex-box BIBO verifier (`#![no_std]`, `!alloc`,
//! `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, `ADR-0030`,
//! `ref[dsp.ctrl.afars.rational-and-cliques]`, `ref[dsp.ctrl.afars.bibo-convex-hull]`).

#![forbid(unsafe_code)]

pub mod bibo;
pub mod eval;

use crate::bin::arena_wire::afars::{
    AFARS_CURVE1D_Z_HEAD_COUNT, AFARS_DYN_CHANNELS, AFARS_MAX_CLIQUES, AFARS_MAX_CURVES_1D,
    AFARS_MAX_KNOTS, AFARS_MAX_SW_ROWS, AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsCliqueHeaderWire,
    AfarsSpline1DHeaderWire, ControlBusAfarsV5Wire,
};
use crate::math::{fp16_to_f32, recip_nr3_pos_f32};

pub use bibo::{
    AfarsBiboReportF32, AfarsPhysicalBasesF32, audit_afars_bibo_f32,
    audit_afars_bibo_with_bases_f32,
};
pub use eval::{
    AFARS_SLOT_ABSENT, AfarsStaticCache, AfarsTargetLookup, eval_afars_dynamic_into,
    eval_afars_static_into,
};

/// Upper clamp for `D_0` CIC-16 detector envelopes fed into `AFARS` Padé saturation (`4.0`).
pub const AFARS_ENV_MAX_F32: f32 = 4.0;

/// Canonicalizes IEEE-754 `-0.0` to `+0.0` for `0-ULP` `DefaultOrigin` origin invariance.
#[inline(always)]
#[must_use]
pub fn afars_canonicalize_zero_f32(x: f32) -> f32 {
    if x == 0.0 { 0.0 } else { x }
}

/// Evaluates the endpoint-exact Möbius `Padé-[1/1]` warp `t_tilde(t, w)` in `[0, 1]` using
/// strictly one `recip_nr3_pos_f32` call (`0 FDIV`, `0 FSQRT`, `0-ULP` endpoint pins at
/// `t <= 0 -> +0.0` and `t >= 1 -> 1.0`, `ref[dsp.ctrl.basis.lobatto]`).
#[inline(always)]
#[must_use]
pub fn afars_mobius_warp_f32(t: f32, w: f32) -> f32 {
    if t <= 0.0 {
        return 0.0;
    }
    if t >= 1.0 {
        return 1.0;
    }
    let one_minus_t = 1.0 - t;
    let den = one_minus_t + w * t;
    let inv_den = recip_nr3_pos_f32(den);
    if t <= 0.5 {
        ((w * t) * inv_den).clamp(0.0, 1.0)
    } else {
        (1.0 - one_minus_t * inv_den).clamp(0.0, 1.0)
    }
}

/// Evaluates the four cubic Hermite basis polynomials `[H00, H10, H01, H11]` at `u in [0, 1]`
/// (`0-ULP` exact `[1, 0, 0, 0]` at `u == 0` and `[0, 0, 1, 0]` at `u == 1`).
#[inline(always)]
#[must_use]
pub fn afars_hermite_basis_f32(u: f32) -> [f32; 4] {
    let om = 1.0 - u;
    let om2 = om * om;
    let u2 = u * u;
    [
        (1.0 + 2.0 * u) * om2,
        u * om2,
        u2 * (3.0 - 2.0 * u),
        u2 * (u - 1.0),
    ]
}

/// Precomputed per-curve segment basis `(seg_idx, h00, h10_scaled, h01, h11_scaled)` for one
/// active 1D Möbius-warped `Padé-[1/1]` cubic Hermite curve (`1` `recip_nr3_pos_f32` per knob).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AfarsCurve1DEvalBasis {
    pub seg_idx: usize,
    pub h00: f32,
    pub h10_scaled: f32,
    pub h01: f32,
    pub h11_scaled: f32,
    /// `true` iff `u` equals the exact zero-anchored `DefaultOrigin` knot (`0` MACs).
    pub is_at_anchor: bool,
}

/// Resolves the active segment and pre-scaled Hermite weights `(H00, H10*(h/w), H01, H11*(h*w))`
/// for one 1D curve at normalized coordinate `u_norm in [-1, 1]` (`0 FDIV`, `1` `recip_nr3_pos_f32`).
#[inline]
#[must_use]
pub fn eval_curve_1d_basis(
    hdr: &AfarsSpline1DHeaderWire,
    u_norm: f32,
) -> Option<AfarsCurve1DEvalBasis> {
    let k_cnt = usize::from(hdr.num_knots);
    if !(2..=AFARS_MAX_KNOTS).contains(&k_cnt) {
        return None;
    }
    let a_idx = usize::from(hdr.anchor_idx);
    if a_idx < k_cnt && u_norm == hdr.knots_norm[a_idx].get() {
        return Some(AfarsCurve1DEvalBasis {
            seg_idx: a_idx.min(k_cnt - 2),
            h00: 1.0,
            h10_scaled: 0.0,
            h01: 0.0,
            h11_scaled: 0.0,
            is_at_anchor: true,
        });
    }
    let last_seg = k_cnt - 2;
    let mut seg = 0_usize;
    while seg < last_seg && u_norm > hdr.knots_norm[seg + 1].get() {
        seg += 1;
    }
    let k0 = hdr.knots_norm[seg].get();
    let k1 = hdr.knots_norm[seg + 1].get();
    let t = (u_norm - k0) * hdr.inv_seg_h[seg].get();
    let w = fp16_to_f32(hdr.pade_w_fp16[seg].get());
    let u_warp = afars_mobius_warp_f32(t, w);
    let [h00, h10, h01, h11] = afars_hermite_basis_f32(u_warp);
    let h_div_w = fp16_to_f32(hdr.h_div_w_fp16[seg].get());
    let h_mul_w = (k1 - k0) * w;
    Some(AfarsCurve1DEvalBasis {
        seg_idx: seg,
        h00,
        h10_scaled: h10 * h_div_w,
        h01,
        h11_scaled: h11 * h_mul_w,
        is_at_anchor: false,
    })
}

/// Evaluates the single active vanishing-boundary octant `(octant_idx, product)` for one 2D/3D
/// clique at `u_norm[0..16]`. Returns `None` if inactive or if any axis sits on its anchor (`+0.0`).
#[inline]
#[must_use]
pub fn eval_clique_octant(cl: &AfarsCliqueHeaderWire, u_norm: &[f32; 16]) -> Option<(usize, f32)> {
    let arity = usize::from(cl.arity);
    if arity != 2 && arity != 3 {
        return None;
    }
    let mut octant = 0_usize;
    let mut prod = 1.0_f32;
    for a in 0..arity {
        let ci = usize::from(cl.ctrl_indices[a]);
        if ci >= 16 {
            return None;
        }
        let u = u_norm[ci];
        let anc = cl.anchors[a].get();
        let diff = u - anc;
        if diff == 0.0 {
            return None;
        }
        let warped = if diff > 0.0 {
            octant |= 1_usize << a;
            let t = (diff * cl.inv_span_pos[a].get()).clamp(0.0, 1.0);
            let w = fp16_to_f32(cl.pade_w_pos_fp16[a].get());
            afars_mobius_warp_f32(t, w)
        } else {
            let t = ((-diff) * cl.inv_span_neg[a].get()).clamp(0.0, 1.0);
            let w = fp16_to_f32(cl.pade_w_neg_fp16[a].get());
            afars_mobius_warp_f32(t, w)
        };
        if warped <= 0.0 {
            return None;
        }
        prod *= warped;
    }
    Some((octant, prod))
}

/// Evaluates static + dynamic `ControlBusAfarsV5Wire` directly into `(target_deltas, z_head)` for
/// testing and oracle certification (`0 FDIV`, `0 FSQRT`, `!alloc`).
pub fn eval_afars_wire_point_f32(
    wire: &ControlBusAfarsV5Wire,
    active_tier_idx: usize,
    active_switch_opts: &[u8; 16],
    u_norm: &[f32; 16],
    lfo_quad: &[f32; 8],
    raw_env: &[f32; 4],
) -> ([f32; AFARS_MAX_TARGETS], [f32; AFARS_Z_HEAD_DIM]) {
    let mut stat_targets = [0.0_f32; AFARS_MAX_TARGETS];
    let mut z_head = [0.0_f32; AFARS_Z_HEAD_DIM];
    if !wire.is_active() {
        return (stat_targets, z_head);
    }
    let tier_end =
        usize::from(wire.hdr.tier_target_end[active_tier_idx.min(3)]).min(AFARS_MAX_TARGETS);

    // Level 1: Exact ANOVA switch inclusion-exclusion rows.
    let n_sw = usize::from(wire.hdr.num_sw_rows).min(AFARS_MAX_SW_ROWS);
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
        if matched {
            for slot in 0..tier_end {
                stat_targets[slot] += fp16_to_f32(row.deltas_fp16[slot].get());
            }
            for m in 0..AFARS_Z_HEAD_DIM {
                z_head[m] += fp16_to_f32(wire.sw_z_head_fp16[r][m].get());
            }
        }
    }

    // Level 2: Disjoint 1D Möbius Padé-[1/1] cubic Hermite splines.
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
                let y0 = fp16_to_f32(term.y_knots_fp16[j].get());
                let s0 = fp16_to_f32(term.s_knots_fp16[j].get());
                let y1 = fp16_to_f32(term.y_knots_fp16[j + 1].get());
                let s1 = fp16_to_f32(term.s_knots_fp16[j + 1].get());
                stat_targets[slot] +=
                    basis.h00 * y0 + basis.h10_scaled * s0 + basis.h01 * y1 + basis.h11_scaled * s1;
            }
        }
        if c < AFARS_CURVE1D_Z_HEAD_COUNT {
            let zc = &wire.curve1d_z_head_fp16[c];
            for m in 0..AFARS_Z_HEAD_DIM {
                let y0 = fp16_to_f32(zc[j][m].get());
                let s0 = fp16_to_f32(zc[AFARS_MAX_KNOTS + j][m].get());
                let y1 = fp16_to_f32(zc[j + 1][m].get());
                let s1 = fp16_to_f32(zc[AFARS_MAX_KNOTS + j + 1][m].get());
                z_head[m] +=
                    basis.h00 * y0 + basis.h10_scaled * s0 + basis.h01 * y1 + basis.h11_scaled * s1;
            }
        }
    }

    // Level 3: Vanishing-boundary 2D/3D coupled cliques.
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
                stat_targets[slot] += prod * fp16_to_f32(term.coeffs_fp16[oct].get());
            }
        }
        for m in 0..AFARS_Z_HEAD_DIM {
            z_head[m] += prod * fp16_to_f32(wire.clique_z_head_fp16[c][oct][m].get());
        }
    }

    // Level 4: 12-channel bilinear dynamic gate (`a_c = (w_base[c] + stat_gate[c]) * m_c`).
    let mut mod_basis = [0.0_f32; AFARS_DYN_CHANNELS];
    for j in 0..4 {
        if (wire.hdr.lfo_active_mask & (1_u8 << j)) != 0 {
            mod_basis[2 * j] = lfo_quad[2 * j];
            mod_basis[2 * j + 1] = lfo_quad[2 * j + 1];
        }
    }
    for b in 0..4 {
        let e = raw_env[b].clamp(0.0, AFARS_ENV_MAX_F32);
        let d_env = fp16_to_f32(wire.hdr.env_pade_den_fp16[b].get()).max(0.0);
        mod_basis[8 + b] = e * recip_nr3_pos_f32(1.0 + d_env * e);
    }

    let mut gate_delta = [0.0_f32; AFARS_DYN_CHANNELS];
    for slot in 0..tier_end {
        if let Some(crate::bin::arena_wire::afars::AfarsTargetKind::DynGateCh { ch }) =
            crate::bin::arena_wire::afars::AfarsTargetId(wire.target_ids[slot].get()).decode()
        {
            gate_delta[usize::from(ch)] = stat_targets[slot];
        }
    }
    let mut amps = [0.0_f32; AFARS_DYN_CHANNELS];
    for c in 0..AFARS_DYN_CHANNELS {
        let w_base = fp16_to_f32(wire.hdr.dyn_gate_base_fp16[c].get());
        amps[c] = (w_base + gate_delta[c]) * mod_basis[c];
    }

    let mut out_targets = stat_targets;
    let n_dyn = usize::from(wire.hdr.num_dyn_terms).min(wire.dyn_terms.len());
    for e in 0..n_dyn {
        let edge = &wire.dyn_terms[e];
        let slot = usize::from(edge.target_slot);
        let ch = usize::from(edge.dyn_ch);
        if slot < tier_end && ch < AFARS_DYN_CHANNELS {
            out_targets[slot] += fp16_to_f32(edge.weight_fp16.get()) * amps[ch];
        }
    }
    for c in 0..AFARS_DYN_CHANNELS {
        let ac = amps[c];
        if ac != 0.0 {
            for m in 0..AFARS_Z_HEAD_DIM {
                z_head[m] += fp16_to_f32(wire.dyn_z_head_fp16[c][m].get()) * ac;
            }
        }
    }
    for v in &mut out_targets[..tier_end] {
        *v = afars_canonicalize_zero_f32(*v);
    }
    for v in &mut z_head {
        *v = afars_canonicalize_zero_f32(*v);
    }
    (out_targets, z_head)
}
