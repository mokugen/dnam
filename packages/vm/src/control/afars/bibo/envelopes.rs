//! Bernstein segment hulls, conditional switch-tuple enumeration helpers, and clique octant
//! envelope accumulators for the `< 1.5 µs` `AFARS` convex-box BIBO verifier
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `0 FDIV`, `0 FSQRT`).

#![forbid(unsafe_code)]

use crate::bin::arena_wire::afars::{
    AFARS_CURVE1D_Z_HEAD_COUNT, AFARS_MAX_CLIQUES, AFARS_MAX_CURVES_1D, AFARS_MAX_KNOTS,
    AFARS_MAX_SEGS, AFARS_MAX_SW_ROWS, AFARS_MAX_TARGETS, AFARS_MAX_TERMS_1D, AFARS_Z_HEAD_DIM,
    AfarsCliqueHeaderWire, AfarsSpline1DHeaderWire, CONTROL_BUS_AFARS_MAGIC, ControlBusAfarsV5Wire,
    fp16_bits_is_finite,
};
use crate::control::descriptor::ControlClampDescriptor;
use crate::math::fp16_to_f32;

/// Exact compile-time `1 / 3` constant for Hermite-to-Bernstein conversion (`b1 = y0 + m0/3`).
const ONE_THIRD_F32: f32 = 1.0_f32 / 3.0_f32;
/// Absolute rounding tolerance guarding Bernstein convex hull endpoints against `binary32` ULP drift.
const BERNSTEIN_ULP_EPS_F32: f32 = 1.0e-5_f32;

/// Borrowed accumulator for `[lo, hi]` target and dense `z_head[0..8]` static envelopes.
pub(super) struct AfarsEnvAccum<'a> {
    pub lo: &'a mut [f32; AFARS_MAX_TARGETS],
    pub hi: &'a mut [f32; AFARS_MAX_TARGETS],
    pub z_lo: &'a mut [f32; AFARS_Z_HEAD_DIM],
    pub z_hi: &'a mut [f32; AFARS_Z_HEAD_DIM],
}

/// Computes exact cubic-Bernstein segment envelope `[min(b0..b3), max(b0..b3)]` over `t_tilde in [0, 1]`
/// in 4 scalar ops (`0 FDIV`, `0 FSQRT`, `ref[dsp.ctrl.gra.bibo-convex-hull]`).
#[inline(always)]
pub(super) fn bernstein_segment_bounds_f32(
    y0: f32,
    s0: f32,
    y1: f32,
    s1: f32,
    m0_third: f32,
    m1_third: f32,
) -> (f32, f32) {
    let b0 = y0;
    let b1 = y0 + m0_third * s0;
    let b2 = y1 - m1_third * s1;
    let b3 = y1;
    let lo = b0.min(b1).min(b2.min(b3));
    let hi = b0.max(b1).max(b2.max(b3));
    let scale = y0.abs() + y1.abs() + (m0_third * s0).abs() + (m1_third * s1).abs();
    let pad = BERNSTEIN_ULP_EPS_F32 * scale;
    (lo - pad, hi + pad)
}

#[inline]
pub(super) fn knob_has_cond_rules(descriptors: &[ControlClampDescriptor], ctrl_idx: usize) -> bool {
    descriptors
        .get(ctrl_idx)
        .is_some_and(|d| d.ctrl_kind == 0 && d.cond_rules.iter().any(|r| r.rule_op != 0))
}

#[inline]
pub(super) fn normalized_bounds_for_tuple(
    descriptors: &[ControlClampDescriptor],
    ctrl_idx: usize,
    sw_opts: &[u8; 16],
) -> (f32, f32) {
    let Some(desc) = descriptors.get(ctrl_idx) else {
        return (-1.0, 1.0);
    };
    if desc.ctrl_kind != 0 {
        return (-1.0, 1.0);
    }
    let (eff_min, eff_max) = desc.effective_bounds(sw_opts);
    let u_min = (eff_min * desc.scale_norm + desc.offset_norm).clamp(-1.0, 1.0);
    let u_max = (eff_max * desc.scale_norm + desc.offset_norm).clamp(-1.0, 1.0);
    if u_min <= u_max {
        (u_min, u_max)
    } else {
        (u_max, u_min)
    }
}

#[inline]
pub(super) fn curve_reachable_seg_mask(
    hdr: &AfarsSpline1DHeaderWire,
    u_min: f32,
    u_max: f32,
) -> u8 {
    let k_cnt = usize::from(hdr.num_knots);
    if !(2..=AFARS_MAX_KNOTS).contains(&k_cnt) {
        return 0;
    }
    let n_segs = k_cnt - 1;
    if u_max <= u_min + 1.0e-6 {
        let u = 0.5 * (u_min + u_max);
        let mut seg = 0_usize;
        while seg + 1 < n_segs && u > hdr.knots_norm[seg + 1].get() {
            seg += 1;
        }
        return 1_u8 << seg;
    }
    let mut mask = 0_u8;
    for j in 0..n_segs {
        let left_ok = j == 0 || u_max > hdr.knots_norm[j].get() + 1.0e-6;
        let right_ok = j + 1 == n_segs || u_min < hdr.knots_norm[j + 1].get() - 1.0e-6;
        if left_ok && right_ok {
            mask |= 1_u8 << j;
        }
    }
    if mask == 0 {
        let mut seg = 0_usize;
        while seg + 1 < n_segs && u_min > hdr.knots_norm[seg + 1].get() {
            seg += 1;
        }
        mask = 1_u8 << seg;
    }
    mask
}

#[inline]
pub(super) fn clique_reachable_oct_mask(
    cl: &AfarsCliqueHeaderWire,
    descriptors: &[ControlClampDescriptor],
    sw_opts: &[u8; 16],
) -> u8 {
    let arity = usize::from(cl.arity);
    if arity != 2 && arity != 3 {
        return 0;
    }
    let n_oct = 1_usize << arity;
    let mut allowed = (1_u8 << n_oct).wrapping_sub(1);
    for a in 0..arity {
        let ci = usize::from(cl.ctrl_indices[a]);
        let (u_min, u_max) = normalized_bounds_for_tuple(descriptors, ci, sw_opts);
        let anc = cl.anchors[a].get();
        let bit = 1_usize << a;
        if u_min >= anc - 1.0e-7 {
            for o in 0..n_oct {
                if (o & bit) == 0 {
                    allowed &= !(1_u8 << o);
                }
            }
        }
        if u_max <= anc + 1.0e-7 {
            for o in 0..n_oct {
                if (o & bit) != 0 {
                    allowed &= !(1_u8 << o);
                }
            }
        }
    }
    allowed
}

/// Collects active discrete switches and their option lists `(num_switches, ctrl_idx, opts, opt_lens, product)`.
pub(super) fn collect_active_switches(
    wire: &ControlBusAfarsV5Wire,
    descriptors: &[ControlClampDescriptor],
) -> (usize, [usize; 16], [[u8; 16]; 16], [usize; 16], usize) {
    let mut sw_ctrls = [0_usize; 16];
    let mut sw_opts = [[0_u8; 16]; 16];
    let mut sw_lens = [0_usize; 16];
    let mut sw_count = 0_usize;
    let mut product = 1_usize;

    let sw_mask = wire.hdr.switch_ctrl_mask.get();
    for p in 0..16_usize {
        if (sw_mask & (1_u16 << p)) == 0 {
            continue;
        }
        let mut opt_mask = if let Some(desc) = descriptors.get(p) {
            if desc.ctrl_kind == 1 {
                desc.active_options_mask
            } else {
                0
            }
        } else {
            0
        };
        if opt_mask == 0 {
            let def_opt = wire.hdr.default_switch_opts[p].min(15);
            opt_mask |= 1_u16 << def_opt;
            let n_sw = usize::from(wire.hdr.num_sw_rows).min(AFARS_MAX_SW_ROWS);
            for r in 0..n_sw {
                let row = &wire.sw_rows[r];
                if (row.match_mask.get() & (1_u16 << p)) != 0 {
                    opt_mask |= 1_u16 << row.match_opts[p].min(15);
                }
            }
            let n_c = usize::from(wire.hdr.num_curves_1d).min(AFARS_MAX_CURVES_1D);
            for c in 0..n_c {
                if usize::from(wire.curves_1d[c].cond_sw_ctrl) == p {
                    opt_mask |= wire.curves_1d[c].cond_sw_opt_mask.get();
                }
            }
            let n_cl = usize::from(wire.hdr.num_cliques).min(AFARS_MAX_CLIQUES);
            for c in 0..n_cl {
                if usize::from(wire.cliques[c].cond_sw_ctrl) == p {
                    opt_mask |= wire.cliques[c].cond_sw_opt_mask.get();
                }
            }
        }
        let mut len = 0_usize;
        let mut rem = opt_mask;
        while rem != 0 {
            let opt = rem.trailing_zeros() as u8;
            rem &= rem - 1;
            sw_opts[sw_count][len] = opt;
            len += 1;
        }
        if len > 0 {
            sw_ctrls[sw_count] = p;
            sw_lens[sw_count] = len;
            sw_count += 1;
            product = product.saturating_mul(len);
        }
    }
    (sw_count, sw_ctrls, sw_opts, sw_lens, product)
}

#[inline]
pub(super) fn accumulate_curve_1d_env(
    wire: &ControlBusAfarsV5Wire,
    c: usize,
    seg_mask: u8,
    n_targets: usize,
    n_terms: usize,
    acc: &mut AfarsEnvAccum<'_>,
) {
    let hdr = &wire.curves_1d[c];
    let k_cnt = usize::from(hdr.num_knots);
    if !(2..=AFARS_MAX_KNOTS).contains(&k_cnt) || seg_mask == 0 {
        return;
    }
    let n_segs = k_cnt - 1;
    let mut m0_third = [0.0_f32; AFARS_MAX_SEGS];
    let mut m1_third = [0.0_f32; AFARS_MAX_SEGS];
    for j in 0..n_segs {
        if (seg_mask & (1_u8 << j)) != 0 {
            let h_j = hdr.knots_norm[j + 1].get() - hdr.knots_norm[j].get();
            let w_j = fp16_to_f32(hdr.pade_w_fp16[j].get());
            m0_third[j] = ONE_THIRD_F32 * fp16_to_f32(hdr.h_div_w_fp16[j].get());
            m1_third[j] = ONE_THIRD_F32 * (h_j * w_j);
        }
    }

    let t_start = usize::from(hdr.term_start);
    let t_end = (t_start + usize::from(hdr.term_count)).min(n_terms);
    for t in t_start..t_end {
        let term = &wire.terms_1d[t];
        let slot = usize::from(term.target_slot);
        if slot >= n_targets {
            continue;
        }
        let mut t_lo = f32::INFINITY;
        let mut t_hi = f32::NEG_INFINITY;
        for j in 0..n_segs {
            if (seg_mask & (1_u8 << j)) == 0 {
                continue;
            }
            let (slo, shi) = bernstein_segment_bounds_f32(
                fp16_to_f32(term.y_knots_fp16[j].get()),
                fp16_to_f32(term.s_knots_fp16[j].get()),
                fp16_to_f32(term.y_knots_fp16[j + 1].get()),
                fp16_to_f32(term.s_knots_fp16[j + 1].get()),
                m0_third[j],
                m1_third[j],
            );
            t_lo = t_lo.min(slo);
            t_hi = t_hi.max(shi);
        }
        if t_lo.is_finite() && t_hi.is_finite() {
            acc.lo[slot] += t_lo;
            acc.hi[slot] += t_hi;
        }
    }

    if c < AFARS_CURVE1D_Z_HEAD_COUNT {
        let zc = &wire.curve1d_z_head_fp16[c];
        for m in 0..AFARS_Z_HEAD_DIM {
            let mut z_lo = f32::INFINITY;
            let mut z_hi = f32::NEG_INFINITY;
            for j in 0..n_segs {
                if (seg_mask & (1_u8 << j)) == 0 {
                    continue;
                }
                let (slo, shi) = bernstein_segment_bounds_f32(
                    fp16_to_f32(zc[j][m].get()),
                    fp16_to_f32(zc[AFARS_MAX_KNOTS + j][m].get()),
                    fp16_to_f32(zc[j + 1][m].get()),
                    fp16_to_f32(zc[AFARS_MAX_KNOTS + j + 1][m].get()),
                    m0_third[j],
                    m1_third[j],
                );
                z_lo = z_lo.min(slo);
                z_hi = z_hi.max(shi);
            }
            if z_lo.is_finite() && z_hi.is_finite() {
                acc.z_lo[m] += z_lo;
                acc.z_hi[m] += z_hi;
            }
        }
    }
}

#[inline]
pub(super) fn accumulate_clique_env(
    wire: &ControlBusAfarsV5Wire,
    c: usize,
    oct_mask: u8,
    n_targets: usize,
    n_cterms: usize,
    acc: &mut AfarsEnvAccum<'_>,
) {
    let cl = &wire.cliques[c];
    let arity = usize::from(cl.arity);
    if (arity != 2 && arity != 3) || oct_mask == 0 {
        return;
    }
    let n_oct = 1_usize << arity;
    let t_start = usize::from(cl.term_start);
    let t_end = (t_start + usize::from(cl.term_count)).min(n_cterms);
    for t in t_start..t_end {
        let term = &wire.clique_terms[t];
        let slot = usize::from(term.target_slot);
        if slot >= n_targets {
            continue;
        }
        let mut lo = 0.0_f32;
        let mut hi = 0.0_f32;
        for o in 0..n_oct {
            if (oct_mask & (1_u8 << o)) != 0 {
                let w = fp16_to_f32(term.coeffs_fp16[o].get());
                lo = lo.min(w);
                hi = hi.max(w);
            }
        }
        acc.lo[slot] += lo;
        acc.hi[slot] += hi;
    }
    for m in 0..AFARS_Z_HEAD_DIM {
        let mut lo = 0.0_f32;
        let mut hi = 0.0_f32;
        for o in 0..n_oct {
            if (oct_mask & (1_u8 << o)) != 0 {
                let w = fp16_to_f32(wire.clique_z_head_fp16[c][o][m].get());
                lo = lo.min(w);
                hi = hi.max(w);
            }
        }
        acc.z_lo[m] += lo;
        acc.z_hi[m] += hi;
    }
}

/// Fast active-slice structural sanity & finiteness check executed inside `< 1.5 µs` BIBO
/// verification without scanning untouched tail padding.
pub(super) fn validate_active_bibo_header(wire: &ControlBusAfarsV5Wire) -> bool {
    let h = &wire.hdr;
    if h.magic != CONTROL_BUS_AFARS_MAGIC {
        return false;
    }
    let n_t = usize::from(h.num_targets);
    let te = h.tier_target_end;
    if n_t > AFARS_MAX_TARGETS
        || usize::from(h.num_sw_rows) > AFARS_MAX_SW_ROWS
        || usize::from(h.num_curves_1d) > AFARS_MAX_CURVES_1D
        || usize::from(h.num_terms_1d) > AFARS_MAX_TERMS_1D
        || usize::from(h.num_cliques) > AFARS_MAX_CLIQUES
        || usize::from(h.num_clique_terms) > wire.clique_terms.len()
        || usize::from(h.num_dyn_terms) > wire.dyn_terms.len()
        || te[0] > te[1]
        || te[1] > te[2]
        || te[2] > te[3]
        || usize::from(te[3]) != n_t
    {
        return false;
    }
    for &u in &h.lfo_skew_fp16 {
        if !fp16_bits_is_finite(u.get()) {
            return false;
        }
    }
    for &u in &h.env_pade_den_fp16 {
        if !fp16_bits_is_finite(u.get()) || fp16_to_f32(u.get()) < 0.0 {
            return false;
        }
    }
    for &u in &h.dyn_gate_base_fp16 {
        if !fp16_bits_is_finite(u.get()) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::descriptor::ConditionalClampRule;

    #[test]
    fn test_segment_and_octant_reachability_masks() {
        let hdr = ControlBusAfarsV5Wire::build_curve_1d_header(
            1,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.0, 1.0],
            None,
            0,
            0,
        )
        .unwrap();
        assert_eq!(curve_reachable_seg_mask(&hdr, -1.0, 0.0), 0b01);
        assert_eq!(curve_reachable_seg_mask(&hdr, 0.0, 1.0), 0b10);
        assert_eq!(curve_reachable_seg_mask(&hdr, -0.5, 0.5), 0b11);
        assert_eq!(curve_reachable_seg_mask(&hdr, 0.0, 0.0), 0b01);

        let cl = ControlBusAfarsV5Wire::build_clique_header(
            &[1, 2],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[1.0, 1.0],
            None,
            0,
            0,
        )
        .unwrap();
        let sw = ControlClampDescriptor::switch(2, 0b11, 0);
        let mut r1 = ControlClampDescriptor::range(0.0, 1.0, 0.5, 2, [0.0; 3]);
        r1.cond_rules[0] = ConditionalClampRule {
            switch_ctrl_idx: 0,
            switch_opt_idx: 1,
            rule_op: 2, // min_floor -> >= 0.5 (u >= 0.0)
            bound_val: 0.5,
        };
        let r2 = ControlClampDescriptor::range(0.0, 1.0, 0.5, 2, [0.0; 3]);
        let mut opts = [0_u8; 16];
        opts[0] = 1;
        // Axis 0 restricted to >= 0.0 -> only octants with bit 0 == 1 (octants 1 and 3 -> mask 0b1010).
        assert_eq!(clique_reachable_oct_mask(&cl, &[sw, r1, r2], &opts), 0b1010);
    }
}
