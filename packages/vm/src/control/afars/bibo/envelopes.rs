//! Bernstein segment hulls, conditional switch-tuple enumeration helpers, and clique octant
//! envelope accumulators for the `< 1.5 µs` `AFARS` convex-box BIBO verifier
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `0 FDIV`, `0 FSQRT`).

#![forbid(unsafe_code)]

use zerocopy::byteorder::little_endian::U16;

use crate::bin::arena_wire::afars::{
    AFARS_CURVE1D_Z_HEAD_COUNT, AFARS_MAX_CLIQUES, AFARS_MAX_CURVES_1D, AFARS_MAX_KNOTS,
    AFARS_MAX_SW_ROWS, AFARS_MAX_TARGETS, AFARS_MAX_TERMS_1D, AFARS_Z_HEAD_DIM,
    AfarsCliqueHeaderWire, AfarsSpline1DHeaderWire, CONTROL_BUS_AFARS_MAGIC, ControlBusAfarsV5Wire,
    fp16_bits_is_finite,
};
use crate::control::descriptor::ControlClampDescriptor;
use crate::math::{DefaultMathBackend, MathBackend, SimdVec4};

/// Platform 4-lane SIMD vector (`NeonVec4` / `X86Vec4` / `WasmVec4` / `ScalarVec4`).
pub(super) type BiboVec4 = <DefaultMathBackend as MathBackend>::Vec4;

/// Exact compile-time `1 / 3` constant for Hermite-to-Bernstein conversion (`b1 = y0 + m0/3`).
const ONE_THIRD_F32: f32 = 1.0_f32 / 3.0_f32;
/// Absolute rounding tolerance guarding Bernstein convex hull endpoints against `binary32` ULP drift.
const BERNSTEIN_ULP_EPS_F32: f32 = 1.0e-5_f32;
/// IEEE-754 `fp16` sign bit (`0x8000`) and magnitude mask (`0x7FFF`) for branchless `< 0.0` check.
const FP16_SIGN_BIT: u16 = 0x8000;
const FP16_MAG_MASK: u16 = 0x7FFF;

/// Converts 4 little-endian `fp16` wire lanes into a 4-lane hardware SIMD register (`fcvtl`/`vcvtph2ps`).
#[inline(always)]
pub(super) fn fp16x4_u16_to_vec4(raw: [u16; 4]) -> BiboVec4 {
    DefaultMathBackend::fp16x4_to_vec4(&raw)
}

/// Converts 4 little-endian `fp16` wire lanes into `[f32; 4]` via hardware SIMD (`fcvtl`/`vcvtph2ps`).
#[inline(always)]
pub(super) fn fp16x4_u16_to_f32x4(raw: [u16; 4]) -> [f32; 4] {
    DefaultMathBackend::fp16x4_to_f32x4(&raw)
}

/// Converts 4 wire `U16` `fp16` entries into a `BiboVec4` register.
#[inline(always)]
pub(super) fn wire_fp16x4_to_vec4(src: &[U16]) -> BiboVec4 {
    fp16x4_u16_to_vec4([src[0].get(), src[1].get(), src[2].get(), src[3].get()])
}

/// Converts 4 wire `U16` `fp16` entries into `[f32; 4]`.
#[inline(always)]
pub(super) fn wire_fp16x4_to_f32x4(src: &[U16]) -> [f32; 4] {
    fp16x4_u16_to_f32x4([src[0].get(), src[1].get(), src[2].get(), src[3].get()])
}

/// Borrowed accumulator for `[lo, hi]` target and dense `z_head[0..8]` static envelopes.
pub(super) struct AfarsEnvAccum<'a> {
    pub lo: &'a mut [f32; AFARS_MAX_TARGETS],
    pub hi: &'a mut [f32; AFARS_MAX_TARGETS],
    pub z_lo: &'a mut [f32; AFARS_Z_HEAD_DIM],
    pub z_hi: &'a mut [f32; AFARS_Z_HEAD_DIM],
    pub all_finite: &'a mut bool,
}

/// Computes exact cubic-Bernstein segment envelopes `[min(b0..b3), max(b0..b3)]` across 4 parallel
/// lanes (either 4 segments of one target term or 4 `z_head` modes of one segment), returning
/// `(lo, hi, scale)` where `scale >= 0` propagates any `NaN`/`Inf` monotonically through additions.
#[inline(always)]
fn bernstein_segment_bounds_vec4(
    y0: BiboVec4,
    s0: BiboVec4,
    y1: BiboVec4,
    s1: BiboVec4,
    m0_third: BiboVec4,
    m1_third: BiboVec4,
) -> (BiboVec4, BiboVec4, BiboVec4) {
    let m0_s0 = m0_third.mul(s0);
    let m1_s1 = m1_third.mul(s1);
    let b1 = y0.add(m0_s0);
    let b2 = y1.sub(m1_s1);
    let lo = y0.min(b1).min(b2.min(y1));
    let hi = y0.max(b1).max(b2.max(y1));
    let scale = y0.abs().add(y1.abs()).add(m0_s0.abs()).add(m1_s1.abs());
    let pad = scale.mul(BiboVec4::splat(BERNSTEIN_ULP_EPS_F32));
    (lo.sub(pad), hi.add(pad), scale)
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
    let mut allowed = ((1_u16 << n_oct) - 1) as u8;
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

/// Compact active discrete switch set for exact Cartesian tuple enumeration (`<= 36` tuples).
pub(super) struct ActiveSwitchSet {
    pub count: usize,
    pub ctrls: [u8; 16],
    pub opts: [[u8; 16]; 16],
    pub lens: [u8; 16],
    pub product: usize,
}

/// Collects active discrete switches and their option lists.
#[inline]
pub(super) fn collect_active_switches(
    wire: &ControlBusAfarsV5Wire,
    descriptors: &[ControlClampDescriptor],
) -> ActiveSwitchSet {
    let mut set = ActiveSwitchSet {
        count: 0,
        ctrls: [0; 16],
        opts: [[0; 16]; 16],
        lens: [0; 16],
        product: 1,
    };

    let mut sw_mask = wire.hdr.switch_ctrl_mask.get();
    while sw_mask != 0 {
        let p = sw_mask.trailing_zeros() as usize;
        sw_mask &= sw_mask - 1;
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
            set.opts[set.count][len] = opt;
            len += 1;
        }
        if len > 0 {
            set.ctrls[set.count] = p as u8;
            set.lens[set.count] = len as u8;
            set.count += 1;
            set.product = set.product.saturating_mul(len);
        }
    }
    set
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
    let active_mask = seg_mask & ((1_u8 << n_segs) - 1);
    if active_mask == 0 {
        return;
    }

    // Batch-decode all 4 segments' `(pade_w, h_div_w)` in 2 hardware `fcvtl`/`vcvtph2ps` ops.
    let one_third = BiboVec4::splat(ONE_THIRD_F32);
    let knots = [
        hdr.knots_norm[0].get(),
        hdr.knots_norm[1].get(),
        hdr.knots_norm[2].get(),
        hdr.knots_norm[3].get(),
        hdr.knots_norm[4].get(),
    ];
    let h_vec = BiboVec4::load(&[
        knots[1] - knots[0],
        knots[2] - knots[1],
        knots[3] - knots[2],
        knots[4] - knots[3],
    ]);
    let w_vec = wire_fp16x4_to_vec4(&hdr.pade_w_fp16);
    let h_div_w_vec = wire_fp16x4_to_vec4(&hdr.h_div_w_fp16);
    let vm0 = h_div_w_vec.mul(one_third);
    let vm1 = h_vec.mul(w_vec).mul(one_third);
    let m0_arr = vm0.to_array();
    let m1_arr = vm1.to_array();

    let t_start = usize::from(hdr.term_start);
    let t_end = (t_start + usize::from(hdr.term_count)).min(n_terms);
    for t in t_start..t_end {
        let term = &wire.terms_1d[t];
        let slot = usize::from(term.target_slot);
        if slot >= n_targets {
            continue;
        }
        // Single-load all 5 knots (`y[0..5]`, `s[0..5]`) via 3 hardware `fp16x4` ops, then
        // evaluate all 4 Bernstein segments in parallel inside one SIMD `Vec4` call.
        let y03 = wire_fp16x4_to_f32x4(&term.y_knots_fp16[..4]);
        let s03 = wire_fp16x4_to_f32x4(&term.s_knots_fp16[..4]);
        let tail =
            fp16x4_u16_to_f32x4([term.y_knots_fp16[4].get(), term.s_knots_fp16[4].get(), 0, 0]);
        let (slo_v, shi_v, scale_v) = bernstein_segment_bounds_vec4(
            BiboVec4::load(&y03),
            BiboVec4::load(&s03),
            BiboVec4::load(&[y03[1], y03[2], y03[3], tail[0]]),
            BiboVec4::load(&[s03[1], s03[2], s03[3], tail[1]]),
            vm0,
            vm1,
        );
        let slo = slo_v.to_array();
        let shi = shi_v.to_array();
        let scl = scale_v.to_array();

        let mut rem = active_mask;
        let first = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        let mut t_lo = slo[first];
        let mut t_hi = shi[first];
        let mut scale_sum = scl[first];
        while rem != 0 {
            let j = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            t_lo = t_lo.min(slo[j]);
            t_hi = t_hi.max(shi[j]);
            scale_sum += scl[j];
        }
        if scale_sum.is_finite() {
            acc.lo[slot] += t_lo;
            acc.hi[slot] += t_hi;
        } else {
            *acc.all_finite = false;
            acc.lo[slot] = f32::NAN;
            acc.hi[slot] = f32::NAN;
        }
    }

    if c < AFARS_CURVE1D_Z_HEAD_COUNT {
        // Stream all 8 `z_head` modes simultaneously in `2 x Vec4` (`0..4` and `4..8`), loading
        // each knot row once (`20` `fcvtl` ops per curve vs `128` scalar software conversions).
        let zc = &wire.curve1d_z_head_fp16[c];
        let mut y_prev_0 = wire_fp16x4_to_vec4(&zc[0][..4]);
        let mut y_prev_1 = wire_fp16x4_to_vec4(&zc[0][4..8]);
        let mut s_prev_0 = wire_fp16x4_to_vec4(&zc[AFARS_MAX_KNOTS][..4]);
        let mut s_prev_1 = wire_fp16x4_to_vec4(&zc[AFARS_MAX_KNOTS][4..8]);

        let mut z_lo_0 = BiboVec4::splat(0.0);
        let mut z_hi_0 = BiboVec4::splat(0.0);
        let mut z_lo_1 = BiboVec4::splat(0.0);
        let mut z_hi_1 = BiboVec4::splat(0.0);
        let mut z_scale_0 = BiboVec4::splat(0.0);
        let mut z_scale_1 = BiboVec4::splat(0.0);
        let mut has_seg = false;

        for j in 0..n_segs {
            let y_next_0 = wire_fp16x4_to_vec4(&zc[j + 1][..4]);
            let y_next_1 = wire_fp16x4_to_vec4(&zc[j + 1][4..8]);
            let s_next_0 = wire_fp16x4_to_vec4(&zc[AFARS_MAX_KNOTS + j + 1][..4]);
            let s_next_1 = wire_fp16x4_to_vec4(&zc[AFARS_MAX_KNOTS + j + 1][4..8]);
            if (active_mask & (1_u8 << j)) != 0 {
                let m0_s = BiboVec4::splat(m0_arr[j]);
                let m1_s = BiboVec4::splat(m1_arr[j]);
                let (lo0, hi0, sc0) = bernstein_segment_bounds_vec4(
                    y_prev_0, s_prev_0, y_next_0, s_next_0, m0_s, m1_s,
                );
                let (lo1, hi1, sc1) = bernstein_segment_bounds_vec4(
                    y_prev_1, s_prev_1, y_next_1, s_next_1, m0_s, m1_s,
                );
                if !has_seg {
                    z_lo_0 = lo0;
                    z_hi_0 = hi0;
                    z_lo_1 = lo1;
                    z_hi_1 = hi1;
                    z_scale_0 = sc0;
                    z_scale_1 = sc1;
                    has_seg = true;
                } else {
                    z_lo_0 = z_lo_0.min(lo0);
                    z_hi_0 = z_hi_0.max(hi0);
                    z_lo_1 = z_lo_1.min(lo1);
                    z_hi_1 = z_hi_1.max(hi1);
                    z_scale_0 = z_scale_0.add(sc0);
                    z_scale_1 = z_scale_1.add(sc1);
                }
            }
            y_prev_0 = y_next_0;
            y_prev_1 = y_next_1;
            s_prev_0 = s_next_0;
            s_prev_1 = s_next_1;
        }

        if has_seg {
            let sc_ok = z_scale_0.add(z_scale_1).horizontal_sum().is_finite();
            if sc_ok {
                let lo0 = z_lo_0.to_array();
                let hi0 = z_hi_0.to_array();
                let lo1 = z_lo_1.to_array();
                let hi1 = z_hi_1.to_array();
                for m in 0..4 {
                    acc.z_lo[m] += lo0[m];
                    acc.z_hi[m] += hi0[m];
                    acc.z_lo[4 + m] += lo1[m];
                    acc.z_hi[4 + m] += hi1[m];
                }
            } else {
                *acc.all_finite = false;
                for m in 0..AFARS_Z_HEAD_DIM {
                    acc.z_lo[m] = f32::NAN;
                    acc.z_hi[m] = f32::NAN;
                }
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
    let active_oct = oct_mask & (((1_u16 << n_oct) - 1) as u8);
    if active_oct == 0 {
        return;
    }
    let t_start = usize::from(cl.term_start);
    let t_end = (t_start + usize::from(cl.term_count)).min(n_cterms);
    for t in t_start..t_end {
        let term = &wire.clique_terms[t];
        let slot = usize::from(term.target_slot);
        if slot >= n_targets {
            continue;
        }
        let c0 = wire_fp16x4_to_f32x4(&term.coeffs_fp16[..4]);
        let c1 = if arity == 3 {
            wire_fp16x4_to_f32x4(&term.coeffs_fp16[4..8])
        } else {
            [0.0; 4]
        };
        let mut lo = 0.0_f32;
        let mut hi = 0.0_f32;
        let mut abs_sum = 0.0_f32;
        let mut rem = active_oct;
        while rem != 0 {
            let o = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let w = if o < 4 { c0[o] } else { c1[o - 4] };
            lo = lo.min(w);
            hi = hi.max(w);
            abs_sum += w.abs();
        }
        if abs_sum.is_finite() {
            acc.lo[slot] += lo;
            acc.hi[slot] += hi;
        } else {
            *acc.all_finite = false;
            acc.lo[slot] = f32::NAN;
            acc.hi[slot] = f32::NAN;
        }
    }

    let mut z_lo_0 = BiboVec4::splat(0.0);
    let mut z_hi_0 = BiboVec4::splat(0.0);
    let mut z_lo_1 = BiboVec4::splat(0.0);
    let mut z_hi_1 = BiboVec4::splat(0.0);
    let mut z_abs = BiboVec4::splat(0.0);
    let mut rem = active_oct;
    while rem != 0 {
        let o = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        let row = &wire.clique_z_head_fp16[c][o];
        let w0 = wire_fp16x4_to_vec4(&row[..4]);
        let w1 = wire_fp16x4_to_vec4(&row[4..8]);
        z_lo_0 = z_lo_0.min(w0);
        z_hi_0 = z_hi_0.max(w0);
        z_lo_1 = z_lo_1.min(w1);
        z_hi_1 = z_hi_1.max(w1);
        z_abs = z_abs.add(w0.abs()).add(w1.abs());
    }
    if z_abs.horizontal_sum().is_finite() {
        let lo0 = z_lo_0.to_array();
        let hi0 = z_hi_0.to_array();
        let lo1 = z_lo_1.to_array();
        let hi1 = z_hi_1.to_array();
        for m in 0..4 {
            acc.z_lo[m] += lo0[m];
            acc.z_hi[m] += hi0[m];
            acc.z_lo[4 + m] += lo1[m];
            acc.z_hi[4 + m] += hi1[m];
        }
    } else {
        *acc.all_finite = false;
        for m in 0..AFARS_Z_HEAD_DIM {
            acc.z_lo[m] = f32::NAN;
            acc.z_hi[m] = f32::NAN;
        }
    }
}

/// Adds one matched ANOVA switch row `r` across `0..n_targets` and `z_head[0..8]` via hardware
/// `fp16x4` SIMD, propagating any non-finite `fp16` bit pattern into `acc.all_finite`.
#[inline]
pub(super) fn accumulate_switch_row_exact(
    wire: &ControlBusAfarsV5Wire,
    r: usize,
    n_targets: usize,
    acc: &mut AfarsEnvAccum<'_>,
) {
    let row = &wire.sw_rows[r];
    let mut abs_sum = BiboVec4::splat(0.0);
    let mut slot = 0_usize;
    while slot + 4 <= n_targets {
        let dv = wire_fp16x4_to_vec4(&row.deltas_fp16[slot..slot + 4]);
        abs_sum = abs_sum.add(dv.abs());
        let d = dv.to_array();
        for i in 0..4 {
            acc.lo[slot + i] += d[i];
            acc.hi[slot + i] += d[i];
        }
        slot += 4;
    }
    if slot < n_targets {
        let rem_t = n_targets - slot;
        let mut raw = [0_u16; 4];
        for i in 0..rem_t {
            raw[i] = row.deltas_fp16[slot + i].get();
        }
        let dv = fp16x4_u16_to_vec4(raw);
        abs_sum = abs_sum.add(dv.abs());
        let d = dv.to_array();
        for i in 0..rem_t {
            acc.lo[slot + i] += d[i];
            acc.hi[slot + i] += d[i];
        }
    }
    let zd0 = wire_fp16x4_to_vec4(&wire.sw_z_head_fp16[r][..4]);
    let zd1 = wire_fp16x4_to_vec4(&wire.sw_z_head_fp16[r][4..8]);
    abs_sum = abs_sum.add(zd0.abs()).add(zd1.abs());
    let z0 = zd0.to_array();
    let z1 = zd1.to_array();
    for m in 0..4 {
        acc.z_lo[m] += z0[m];
        acc.z_hi[m] += z0[m];
        acc.z_lo[4 + m] += z1[m];
        acc.z_hi[4 + m] += z1[m];
    }
    if !abs_sum.horizontal_sum().is_finite() {
        *acc.all_finite = false;
    }
}

/// Conservatively widens `acc` by `[min(d, 0), max(d, 0)]` for switch row `r` when switch tuple
/// count exceeds `MAX_EXACT_SWITCH_TUPLES` (`36`), via hardware `fp16x4` SIMD.
#[inline]
pub(super) fn accumulate_switch_row_conservative(
    wire: &ControlBusAfarsV5Wire,
    r: usize,
    n_targets: usize,
    acc: &mut AfarsEnvAccum<'_>,
) {
    let row = &wire.sw_rows[r];
    let zero_v = BiboVec4::splat(0.0);
    let mut abs_sum = BiboVec4::splat(0.0);
    let mut slot = 0_usize;
    while slot + 4 <= n_targets {
        let dv = wire_fp16x4_to_vec4(&row.deltas_fp16[slot..slot + 4]);
        abs_sum = abs_sum.add(dv.abs());
        let lo = dv.min(zero_v).to_array();
        let hi = dv.max(zero_v).to_array();
        for i in 0..4 {
            acc.lo[slot + i] += lo[i];
            acc.hi[slot + i] += hi[i];
        }
        slot += 4;
    }
    if slot < n_targets {
        let rem_t = n_targets - slot;
        let mut raw = [0_u16; 4];
        for i in 0..rem_t {
            raw[i] = row.deltas_fp16[slot + i].get();
        }
        let dv = fp16x4_u16_to_vec4(raw);
        abs_sum = abs_sum.add(dv.abs());
        let lo = dv.min(zero_v).to_array();
        let hi = dv.max(zero_v).to_array();
        for i in 0..rem_t {
            acc.lo[slot + i] += lo[i];
            acc.hi[slot + i] += hi[i];
        }
    }
    let zd0 = wire_fp16x4_to_vec4(&wire.sw_z_head_fp16[r][..4]);
    let zd1 = wire_fp16x4_to_vec4(&wire.sw_z_head_fp16[r][4..8]);
    abs_sum = abs_sum.add(zd0.abs()).add(zd1.abs());
    let lo0 = zd0.min(zero_v).to_array();
    let hi0 = zd0.max(zero_v).to_array();
    let lo1 = zd1.min(zero_v).to_array();
    let hi1 = zd1.max(zero_v).to_array();
    for m in 0..4 {
        acc.z_lo[m] += lo0[m];
        acc.z_hi[m] += hi0[m];
        acc.z_lo[4 + m] += lo1[m];
        acc.z_hi[4 + m] += hi1[m];
    }
    if !abs_sum.horizontal_sum().is_finite() {
        *acc.all_finite = false;
    }
}

/// Fast active-slice structural sanity & finiteness check executed inside `< 1.5 µs` BIBO
/// verification without scanning untouched tail padding.
#[inline(always)]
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
        let bits = u.get();
        if !fp16_bits_is_finite(bits)
            || ((bits & FP16_SIGN_BIT) != 0 && (bits & FP16_MAG_MASK) != 0)
        {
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

        // Upper-bound rule (u_max <= anc) restricts to bit 0 == 0 (octants 0 and 2 -> mask 0b0101).
        let mut r1_hi = ControlClampDescriptor::range(0.0, 1.0, 0.5, 2, [0.0; 3]);
        r1_hi.cond_rules[0] = ConditionalClampRule {
            switch_ctrl_idx: 0,
            switch_opt_idx: 1,
            rule_op: 1, // max_ceil -> <= 0.5 (u <= 0.0)
            bound_val: 0.5,
        };
        assert_eq!(
            clique_reachable_oct_mask(&cl, &[sw, r1_hi, r2], &opts),
            0b0101
        );
        // Invalid/degenerate headers & non-range descriptor fallback.
        let mut bad_hdr = hdr;
        bad_hdr.num_knots = 1;
        assert_eq!(curve_reachable_seg_mask(&bad_hdr, -1.0, 1.0), 0);
        assert_eq!(curve_reachable_seg_mask(&hdr, 1.0, 1.0), 0b10);
        assert_eq!(normalized_bounds_for_tuple(&[sw], 0, &opts), (-1.0, 1.0));
        assert_eq!(normalized_bounds_for_tuple(&[], 0, &opts), (-1.0, 1.0));
        let mut bad_cl = cl;
        bad_cl.arity = 1;
        assert_eq!(clique_reachable_oct_mask(&bad_cl, &[], &opts), 0);
    }

    #[test]
    fn test_bibo_header_validation_switch_discovery_and_simd_nan_edges() {
        use crate::bin::arena_wire::afars::{AfarsTargetId, AfarsTargetKind, StripLParam};
        use crate::control::afars::bibo::audit_afars_bibo_f32;
        use crate::math::f32_to_fp16;
        use crate::types::Tier;

        let mut wire = ControlBusAfarsV5Wire::active_empty();
        assert!(validate_active_bibo_header(&wire));
        let mut bad = wire;
        bad.hdr.magic = *b"BAD!";
        assert!(!validate_active_bibo_header(&bad));
        assert!(!audit_afars_bibo_f32(&bad, &[], Tier::Lite, 4.0).is_bibo_safe);

        let mut bad_cnt = wire;
        bad_cnt.hdr.num_targets = 200;
        assert!(!validate_active_bibo_header(&bad_cnt));
        let mut bad_sk = wire;
        bad_sk.hdr.lfo_skew_fp16[0] = U16::new(0x7E00);
        assert!(!validate_active_bibo_header(&bad_sk));
        let mut bad_env = wire;
        bad_env.hdr.env_pade_den_fp16[0] = U16::new(f32_to_fp16(-0.5));
        assert!(!validate_active_bibo_header(&bad_env));
        let mut bad_gate = wire;
        bad_gate.hdr.dyn_gate_base_fp16[0] = U16::new(0x7C00);
        assert!(!validate_active_bibo_header(&bad_gate));

        // Inactive wire short-circuits safely.
        assert!(
            audit_afars_bibo_f32(
                &ControlBusAfarsV5Wire::inactive_default(),
                &[],
                Tier::Lite,
                4.0
            )
            .is_bibo_safe
        );

        // Switch option discovery fallback without switch descriptors + 5 targets (SIMD + tail)
        // + conditional 1D curve + 3D conditional clique + conservative (>36) conditional path.
        wire.hdr.switch_ctrl_mask = U16::new(0b0001);
        for slot in 0..5_usize {
            let tid = AfarsTargetId::encode(AfarsTargetKind::StripL {
                strip: 0,
                stage: (slot / 4) as u8,
                lane: (slot % 4) as u8,
                param: StripLParam::Log2Fc,
            })
            .unwrap();
            wire.target_ids[slot] = U16::new(tid.raw());
        }
        wire.hdr.num_targets = 5;
        wire.recompute_tier_target_ends().unwrap();
        wire.hdr.num_sw_rows = 2;
        wire.sw_rows[0].match_mask = U16::new(0); // skipped
        wire.sw_rows[1].match_mask = U16::new(0b0001);
        wire.sw_rows[1].match_opts[0] = 1;
        for s in 0..5 {
            wire.sw_rows[1].deltas_fp16[s] = U16::new(f32_to_fp16(0.25));
        }
        wire.hdr.num_curves_1d = 1;
        wire.hdr.num_terms_1d = 1;
        wire.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
            1,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.0, 1.0],
            Some((0, 0b10)),
            0,
            1,
        )
        .unwrap();
        wire.terms_1d[0].target_slot = 0;
        wire.terms_1d[0].y_knots_fp16[2] = U16::new(f32_to_fp16(0.2));
        wire.hdr.num_cliques = 1;
        wire.hdr.num_clique_terms = 1;
        wire.cliques[0] = ControlBusAfarsV5Wire::build_clique_header(
            &[1, 2, 3],
            &[0.0, 0.0, 0.0],
            &[1.0, 1.0, 1.0],
            &[1.0, 1.0, 1.0],
            Some((0, 0b100)),
            0,
            1,
        )
        .unwrap();
        wire.clique_terms[0].target_slot = 4;
        wire.clique_terms[0].coeffs_fp16[7] = U16::new(f32_to_fp16(0.3));
        wire.clique_z_head_fp16[0][7][0] = U16::new(f32_to_fp16(0.1));

        let sw_set = collect_active_switches(&wire, &[]);
        assert_eq!(sw_set.count, 1);
        assert_eq!(sw_set.lens[0], 3); // opts 0, 1, 2 discovered from default + sw_row + curve + clique
        assert!(audit_afars_bibo_f32(&wire, &[], Tier::Ultra, 4.0).is_bibo_safe);

        // Conservative >36-tuple path with conditional curve, conditional 3D clique, and 5-target sw_row.
        let mut cons = wire;
        cons.hdr.switch_ctrl_mask = U16::new(0b0011_1111);
        let six_sw = [ControlClampDescriptor::switch(2, 0b11, 0); 6];
        let cons_rep = audit_afars_bibo_f32(&cons, &six_sw, Tier::Ultra, 4.0);
        assert!(!cons_rep.used_exact_switch_enum);
        assert!(cons_rep.is_bibo_safe);

        // NaN propagation across terms_1d, curve1d_z_head, clique_terms, clique_z_head, and sw_rows.
        let mut nan_t = wire;
        nan_t.terms_1d[0].y_knots_fp16[2] = U16::new(0x7E00);
        assert!(!audit_afars_bibo_f32(&nan_t, &[], Tier::Ultra, 4.0).is_bibo_safe);

        let mut nan_cz = wire;
        nan_cz.curve1d_z_head_fp16[0][2][0] = U16::new(0x7E00);
        assert!(!audit_afars_bibo_f32(&nan_cz, &[], Tier::Ultra, 4.0).is_bibo_safe);

        let mut nan_cl = wire;
        nan_cl.clique_terms[0].coeffs_fp16[7] = U16::new(0x7E00);
        assert!(!audit_afars_bibo_f32(&nan_cl, &[], Tier::Ultra, 4.0).is_bibo_safe);

        let mut nan_clz = wire;
        nan_clz.clique_z_head_fp16[0][7][0] = U16::new(0x7E00);
        assert!(!audit_afars_bibo_f32(&nan_clz, &[], Tier::Ultra, 4.0).is_bibo_safe);

        let mut nan_sw = wire;
        nan_sw.sw_rows[1].deltas_fp16[4] = U16::new(0x7E00);
        assert!(!audit_afars_bibo_f32(&nan_sw, &[], Tier::Ultra, 4.0).is_bibo_safe);

        let mut nan_cons = cons;
        nan_cons.sw_rows[1].deltas_fp16[4] = U16::new(0x7E00);
        assert!(!audit_afars_bibo_f32(&nan_cons, &six_sw, Tier::Ultra, 4.0).is_bibo_safe);
    }
}
