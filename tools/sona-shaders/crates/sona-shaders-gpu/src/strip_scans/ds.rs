#![forbid(unsafe_code)]

//! Workgroup-uniform `<= 3,136 B` `D + S` parallel scan primitives: `LinearScanElem`, `2-step`
//! `Quasi-ELK` asymmetric `ParaLRU` affine scans, exact `Play-ADAA1` associative monoid scans,
//! coupled dual-RHS reverse suffix scans, and `1,024`-tile upper-triangular spine scans
//! (`ADR-0030`, `ref[train.pipeline.webgpu-scans-and-ozaki]`).

use crate::abi::{STRIP_DS_HALO_FLOATS, STRIP_DS_SCAN_FLOATS, TILE_FRAMES};
use crate::reduce::{clamp_idx, flush_zero, wg_barrier};
use crate::strip_math::clamp_f32_fallback;
use dnam_kernels::{
    DYN_D_SAFETY_RAIL, LinearScanElem, apply_linear_scan, compose_linear_scan,
    soft_rect_quartic_f32,
};
#[cfg(all(target_arch = "spirv", feature = "subgroups"))]
use spirv_std::arch::subgroup_f_add;

const HALF_TILE: usize = TILE_FRAMES / 2;
const PLAY_INF_SENTINEL: f32 = 1.0e30;
const PLAY_ID_CHECK: f32 = 0.5e30;

const _: () = assert!(TILE_FRAMES == 256 && HALF_TILE == 128);
const _: () = assert!(STRIP_DS_SCAN_FLOATS == 768 && STRIP_DS_HALO_FLOATS == 16);
const _: () = assert!(5 * HALF_TILE <= STRIP_DS_SCAN_FLOATS);

/// Exact associative monoid element for leaky-maximum envelope seeding:
/// `apply(e, x) = max(e.a * x, e.m)` with `e.a >= 0.0`.
#[derive(Copy, Clone)]
pub struct LeakyMaxElem {
    pub a: f32,
    pub m: f32,
}

impl LeakyMaxElem {
    /// Two-sided finite identity element (zero `OpConstant Inf`).
    #[inline(always)]
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            a: 1.0,
            m: -PLAY_INF_SENTINEL,
        }
    }
}

/// Composes leaky-maximum `e1` followed by `e2` (`e2(e1(x))`) with exact finite identity handling.
#[inline(always)]
#[must_use]
pub fn compose_leaky_max(e1: LeakyMaxElem, e2: LeakyMaxElem) -> LeakyMaxElem {
    if e1.m <= -PLAY_ID_CHECK {
        return e2;
    }
    if e2.m <= -PLAY_ID_CHECK {
        return e1;
    }
    let propagated = e2.a * e1.m;
    LeakyMaxElem {
        a: flush_zero(e2.a * e1.a),
        m: if propagated > e2.m { propagated } else { e2.m },
    }
}

/// Applies `LeakyMaxElem` to an initial state `x`.
#[inline(always)]
#[must_use]
pub fn apply_leaky_max(e: LeakyMaxElem, x: f32) -> f32 {
    if e.m <= -PLAY_ID_CHECK {
        return flush_zero(x);
    }
    let propagated = e.a * x;
    flush_zero(if propagated > e.m { propagated } else { e.m })
}

/// Computes `base^exp` via binary exponentiation (`<= 8` multiplies for `exp <= 256`, zero `libm`).
#[inline(always)]
#[must_use]
pub fn pow_f32_u32(mut base: f32, mut exp: u32) -> f32 {
    let mut acc = 1.0_f32;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc *= base;
        }
        base *= base;
        exp >>= 1;
    }
    flush_zero(acc)
}

/// Runs an `8`-step `256`-wide Hillis-Steele inclusive forward scan over `LeakyMaxElem` inside
/// `scratch[0..512]`, returning `state_at_lid`.
#[inline]
pub fn leaky_max_forward_scan_256(
    scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    lid: usize,
    elem: LeakyMaxElem,
    x_init: f32,
) -> f32 {
    let i = lid & 255;
    let mut cur = elem;
    scratch[i] = cur.a;
    scratch[TILE_FRAMES + i] = cur.m;
    wg_barrier();

    let mut step = 1_usize;
    while step < TILE_FRAMES {
        let next = if i >= step {
            let p = (i - step) & 255;
            let pred = LeakyMaxElem {
                a: scratch[p],
                m: scratch[TILE_FRAMES + p],
            };
            compose_leaky_max(pred, cur)
        } else {
            cur
        };
        wg_barrier();
        scratch[i] = next.a;
        scratch[TILE_FRAMES + i] = next.m;
        cur = next;
        wg_barrier();
        step <<= 1;
    }

    let val = apply_leaky_max(cur, x_init);
    wg_barrier();
    val
}

/// Exact associative monoid element for demagnetized `Play-ADAA1` hysteresis:
/// `apply(e, x) = clamp(e.a * x, e.lo, e.hi)` with `e.a >= 0.0` and `e.lo <= e.hi`.
#[derive(Copy, Clone)]
pub struct PlayScanElem {
    pub a: f32,
    pub lo: f32,
    pub hi: f32,
}

impl PlayScanElem {
    /// Two-sided finite identity element (zero `OpConstant Inf`).
    #[inline(always)]
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            a: 1.0,
            lo: -PLAY_INF_SENTINEL,
            hi: PLAY_INF_SENTINEL,
        }
    }

    /// Single-sample step `p[t] = clamp(alpha_demag * p[t-1], r - rho, r + rho)`.
    #[inline(always)]
    #[must_use]
    pub fn from_step(alpha_demag: f32, r: f32, rho: f32) -> Self {
        Self {
            a: alpha_demag,
            lo: r - rho,
            hi: r + rho,
        }
    }
}

/// Composes `e1` followed by `e2` (`e2(e1(x))`) with exact two-sided finite identity handling.
#[inline(always)]
#[must_use]
pub fn compose_play_scan(e1: PlayScanElem, e2: PlayScanElem) -> PlayScanElem {
    if e1.lo <= -PLAY_ID_CHECK && e1.hi >= PLAY_ID_CHECK {
        return e2;
    }
    if e2.lo <= -PLAY_ID_CHECK && e2.hi >= PLAY_ID_CHECK {
        return e1;
    }
    let lo = clamp_f32_fallback(e2.a * e1.lo, e2.lo, e2.hi, e2.lo);
    let hi_raw = clamp_f32_fallback(e2.a * e1.hi, e2.lo, e2.hi, e2.hi);
    PlayScanElem {
        a: flush_zero(e2.a * e1.a),
        lo,
        hi: if hi_raw < lo { lo } else { hi_raw },
    }
}

/// Applies `PlayScanElem` to an initial state `p_init`.
#[inline(always)]
#[must_use]
pub fn apply_play_scan(e: PlayScanElem, p_init: f32) -> f32 {
    if e.lo <= -PLAY_ID_CHECK && e.hi >= PLAY_ID_CHECK {
        return flush_zero(p_init);
    }
    flush_zero(clamp_f32_fallback(e.a * p_init, e.lo, e.hi, e.lo))
}

/// Upper-triangular `2x2` coupled reverse-time adjoint monoid for `(lam_e, lam_p)`:
/// `lam_e_in = a_ee * lam_e_out + a_ep * lam_p_out + b_e`,
/// `lam_p_in = a_pp * lam_p_out + b_p`.
#[derive(Copy, Clone)]
pub struct TriAdjElem {
    pub a_ee: f32,
    pub a_pp: f32,
    pub a_ep: f32,
    pub b_e: f32,
    pub b_p: f32,
}

impl TriAdjElem {
    #[inline(always)]
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            a_ee: 1.0,
            a_pp: 1.0,
            a_ep: 0.0,
            b_e: 0.0,
            b_p: 0.0,
        }
    }
}

/// Composes reverse-time `left` (earlier tile) with `right` (later tile): `left(right(x))`.
#[inline(always)]
#[must_use]
pub fn compose_tri_adj(left: TriAdjElem, right: TriAdjElem) -> TriAdjElem {
    TriAdjElem {
        a_ee: flush_zero(left.a_ee * right.a_ee),
        a_pp: flush_zero(left.a_pp * right.a_pp),
        a_ep: flush_zero(left.a_ee * right.a_ep + left.a_ep * right.a_pp),
        b_e: flush_zero(left.a_ee * right.b_e + left.a_ep * right.b_p + left.b_e),
        b_p: flush_zero(left.a_pp * right.b_p + left.b_p),
    }
}

/// Applies `TriAdjElem` to exit boundary `[exit_e, exit_p]`.
#[inline(always)]
#[must_use]
pub fn apply_tri_adj(e: TriAdjElem, exit: [f32; 2]) -> [f32; 2] {
    [
        flush_zero(e.a_ee * exit[0] + e.a_ep * exit[1] + e.b_e),
        flush_zero(e.a_pp * exit[1] + e.b_p),
    ]
}

#[inline(always)]
fn store_tri_128(scratch: &mut [f32; STRIP_DS_SCAN_FLOATS], idx: usize, e: TriAdjElem) {
    let k = idx & 127;
    scratch[k] = e.a_ee;
    scratch[HALF_TILE + k] = e.a_pp;
    scratch[2 * HALF_TILE + k] = e.a_ep;
    scratch[3 * HALF_TILE + k] = e.b_e;
    scratch[4 * HALF_TILE + k] = e.b_p;
}

#[inline(always)]
fn load_tri_128(scratch: &[f32; STRIP_DS_SCAN_FLOATS], idx: usize) -> TriAdjElem {
    let k = idx & 127;
    TriAdjElem {
        a_ee: scratch[k],
        a_pp: scratch[HALF_TILE + k],
        a_ep: scratch[2 * HALF_TILE + k],
        b_e: scratch[3 * HALF_TILE + k],
        b_p: scratch[4 * HALF_TILE + k],
    }
}

/// Runs an `8`-step `256`-wide Hillis-Steele inclusive forward scan over `LinearScanElem` inside
/// `scratch[0..512]`, returning `(state_at_lid, tile_end_state, tile_summary)`.
#[inline]
pub fn linear_forward_scan_256_with_summary(
    scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    lid: usize,
    valid_len: usize,
    elem: LinearScanElem,
    e_init: f32,
) -> (f32, f32, LinearScanElem) {
    let i = lid & 255;
    let mut cur = elem;
    scratch[i] = cur.a;
    scratch[TILE_FRAMES + i] = cur.b;
    wg_barrier();

    let mut step = 1_usize;
    while step < TILE_FRAMES {
        let next = if i >= step {
            let p = (i - step) & 255;
            let pred = LinearScanElem {
                a: scratch[p],
                b: scratch[TILE_FRAMES + p],
            };
            compose_linear_scan(pred, cur)
        } else {
            cur
        };
        wg_barrier();
        scratch[i] = next.a;
        scratch[TILE_FRAMES + i] = next.b;
        cur = next;
        wg_barrier();
        step <<= 1;
    }

    let e_val = flush_zero(apply_linear_scan(cur, e_init));
    let (e_end, tile_sum) = if valid_len > 0 {
        let last = if valid_len <= TILE_FRAMES {
            valid_len - 1
        } else {
            TILE_FRAMES - 1
        };
        let last_e = LinearScanElem {
            a: scratch[last],
            b: scratch[TILE_FRAMES + last],
        };
        (flush_zero(apply_linear_scan(last_e, e_init)), last_e)
    } else {
        (e_init, LinearScanElem::identity())
    };
    wg_barrier();
    (e_val, e_end, tile_sum)
}

/// Runs branchless `C^2` asymmetric `ParaLRU` forward scan via `3-step` `Quasi-ELK` affine
/// `(J_m, b_m)` parallel scans when `delta_alpha > 0.0`, and `0-ULP` legacy linear scan when
/// `delta_alpha == 0.0`.
///
/// Returns `(e_val, e_prev, e_end, tile_linear_summary)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn quasi_elk_paralru_forward_scan_256(
    scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    halo: &mut [f32; STRIP_DS_HALO_FLOATS],
    lid: usize,
    valid_len: usize,
    is_active: bool,
    alpha: f32,
    delta_alpha: f32,
    drive_e: f32,
    e_init: f32,
) -> (f32, f32, f32, LinearScanElem) {
    let one_m_alpha = 1.0 - alpha;
    let lin_elem = if is_active {
        LinearScanElem {
            a: alpha,
            b: one_m_alpha * drive_e,
        }
    } else {
        LinearScanElem::identity()
    };

    let (e_seed_raw, e_seed_end_raw, lin_sum) =
        linear_forward_scan_256_with_summary(scratch, lid, valid_len, lin_elem, e_init);
    let mut e_est = clamp_f32_fallback(e_seed_raw, -DYN_D_SAFETY_RAIL, DYN_D_SAFETY_RAIL, 0.0);
    let mut e_end = clamp_f32_fallback(e_seed_end_raw, -DYN_D_SAFETY_RAIL, DYN_D_SAFETY_RAIL, 0.0);
    let mut cur_sum = lin_sum;

    // Extract e_prev[lid] for either the 0-ULP linear path or Quasi-ELK iteration 0.
    scratch[lid] = e_est;
    if lid == 0 {
        halo[0] = flush_zero(e_init);
    }
    wg_barrier();
    let mut e_prev = if lid == 0 {
        halo[0]
    } else {
        scratch[(lid - 1) & 255]
    };
    wg_barrier();

    if delta_alpha > 0.0 {
        let mut iter = 0_usize;
        while iter < 3 {
            let elem = if is_active {
                let (phi, dphi) = soft_rect_quartic_f32(drive_e - e_prev);
                let j_m = alpha - delta_alpha * dphi;
                let b_m = one_m_alpha * drive_e + delta_alpha * (phi + dphi * e_prev);
                LinearScanElem { a: j_m, b: b_m }
            } else {
                LinearScanElem::identity()
            };
            let (e_next_raw, e_next_end_raw, sum_next) =
                linear_forward_scan_256_with_summary(scratch, lid, valid_len, elem, e_init);
            e_est = clamp_f32_fallback(e_next_raw, -DYN_D_SAFETY_RAIL, DYN_D_SAFETY_RAIL, 0.0);
            e_end = clamp_f32_fallback(e_next_end_raw, -DYN_D_SAFETY_RAIL, DYN_D_SAFETY_RAIL, 0.0);
            cur_sum = sum_next;

            scratch[lid] = e_est;
            if lid == 0 {
                halo[0] = flush_zero(e_init);
            }
            wg_barrier();
            e_prev = if lid == 0 {
                halo[0]
            } else {
                scratch[(lid - 1) & 255]
            };
            wg_barrier();
            iter += 1;
        }
    }

    (e_est, e_prev, e_end, cur_sum)
}

/// Runs an exact `8`-step `256`-wide inclusive forward scan over `PlayScanElem` inside
/// `scratch[0..768]` (`3,072 B`), returning `(p_val, p_end, full_summary, penultimate_summary)`.
#[inline]
pub fn play_forward_scan_256(
    scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    lid: usize,
    valid_len: usize,
    elem: PlayScanElem,
    p_init: f32,
) -> (f32, f32, PlayScanElem, PlayScanElem) {
    let i = lid & 255;
    let mut cur = elem;
    scratch[i] = cur.a;
    scratch[TILE_FRAMES + i] = cur.lo;
    scratch[2 * TILE_FRAMES + i] = cur.hi;
    wg_barrier();

    let mut step = 1_usize;
    while step < TILE_FRAMES {
        let next = if i >= step {
            let p = (i - step) & 255;
            let pred = PlayScanElem {
                a: scratch[p],
                lo: scratch[TILE_FRAMES + p],
                hi: scratch[2 * TILE_FRAMES + p],
            };
            compose_play_scan(pred, cur)
        } else {
            cur
        };
        wg_barrier();
        scratch[i] = next.a;
        scratch[TILE_FRAMES + i] = next.lo;
        scratch[2 * TILE_FRAMES + i] = next.hi;
        cur = next;
        wg_barrier();
        step <<= 1;
    }

    let p_val = apply_play_scan(cur, p_init);
    let (p_end, full_sum, m1_sum) = if valid_len > 0 {
        let last = if valid_len <= TILE_FRAMES {
            valid_len - 1
        } else {
            TILE_FRAMES - 1
        };
        let last_e = PlayScanElem {
            a: scratch[last],
            lo: scratch[TILE_FRAMES + last],
            hi: scratch[2 * TILE_FRAMES + last],
        };
        let pen_e = if last > 0 {
            let m1 = last - 1;
            PlayScanElem {
                a: scratch[m1],
                lo: scratch[TILE_FRAMES + m1],
                hi: scratch[2 * TILE_FRAMES + m1],
            }
        } else {
            PlayScanElem::identity()
        };
        (apply_play_scan(last_e, p_init), last_e, pen_e)
    } else {
        (p_init, PlayScanElem::identity(), PlayScanElem::identity())
    };
    wg_barrier();
    (p_val, p_end, full_sum, m1_sum)
}

/// Runs an `8`-step `256`-wide reverse-time inclusive suffix scan over `LinearScanElem` inside
/// `scratch[0..512]`, returning `(summary_0, cur_at_lid, lam_at_lid)`.
#[inline]
pub fn linear_reverse_suffix_scan_256_full(
    scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    lid: usize,
    elem: LinearScanElem,
    adj_out: f32,
) -> (LinearScanElem, LinearScanElem, f32) {
    let i = lid & 255;
    let mut cur = elem;
    scratch[i] = cur.a;
    scratch[TILE_FRAMES + i] = cur.b;
    wg_barrier();

    let mut step = 1_usize;
    while step < TILE_FRAMES {
        let next = if i + step < TILE_FRAMES {
            let s = (i + step) & 255;
            let succ = LinearScanElem {
                a: scratch[s],
                b: scratch[TILE_FRAMES + s],
            };
            LinearScanElem {
                a: cur.a * succ.a,
                b: cur.a * succ.b + cur.b,
            }
        } else {
            cur
        };
        wg_barrier();
        scratch[i] = next.a;
        scratch[TILE_FRAMES + i] = next.b;
        cur = next;
        wg_barrier();
        step <<= 1;
    }

    let lam = flush_zero(apply_linear_scan(cur, adj_out));
    let summary = LinearScanElem {
        a: scratch[0],
        b: scratch[TILE_FRAMES],
    };
    wg_barrier();
    (summary, cur, lam)
}

/// Runs an `8`-step `256`-wide dual-RHS reverse-time inclusive suffix scan `(a, b0, b1)` inside
/// `scratch[0..768]` (`3,072 B`), returning `(sum_a, sum_b0, sum_b1, lam_at_lid)`.
#[inline]
pub fn linear_reverse_suffix_scan_256_dual(
    scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    lid: usize,
    a_in: f32,
    b0_in: f32,
    b1_in: f32,
    adj_out: f32,
) -> (f32, f32, f32, f32) {
    let i = lid & 255;
    let mut ca = a_in;
    let mut cb0 = b0_in;
    let mut cb1 = b1_in;
    scratch[i] = ca;
    scratch[TILE_FRAMES + i] = cb0;
    scratch[2 * TILE_FRAMES + i] = cb1;
    wg_barrier();

    let mut step = 1_usize;
    while step < TILE_FRAMES {
        let (na, nb0, nb1) = if i + step < TILE_FRAMES {
            let s = (i + step) & 255;
            let sa = scratch[s];
            let sb0 = scratch[TILE_FRAMES + s];
            let sb1 = scratch[2 * TILE_FRAMES + s];
            (ca * sa, ca * sb0 + cb0, ca * sb1 + cb1)
        } else {
            (ca, cb0, cb1)
        };
        wg_barrier();
        scratch[i] = na;
        scratch[TILE_FRAMES + i] = nb0;
        scratch[2 * TILE_FRAMES + i] = nb1;
        ca = na;
        cb0 = nb0;
        cb1 = nb1;
        wg_barrier();
        step <<= 1;
    }

    let lam = flush_zero(ca * adj_out + cb0);
    let sum_a = scratch[0];
    let sum_b0 = scratch[TILE_FRAMES];
    let sum_b1 = scratch[2 * TILE_FRAMES];
    wg_barrier();
    (sum_a, sum_b0, sum_b1, lam)
}

/// Runs a `256`-wide pair-contracted (`128 x 5 = 640 <= 768` floats) reverse suffix scan over
/// `TriAdjElem`, returning `(wave_total, adj_after_lid)`.
#[inline]
pub fn tri_adj_reverse_suffix_256(
    scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    lid: usize,
    elem: TriAdjElem,
    exit_adj: [f32; 2],
) -> (TriAdjElem, [f32; 2]) {
    let i = lid & 255;
    let k = i >> 1;
    let is_odd = (i & 1) != 0;

    if is_odd {
        store_tri_128(scratch, k, elem);
    }
    wg_barrier();

    let mut odd_e = TriAdjElem::identity();
    let mut pair_e = TriAdjElem::identity();
    if !is_odd {
        odd_e = load_tri_128(scratch, k);
        pair_e = compose_tri_adj(elem, odd_e);
    }
    wg_barrier();
    if !is_odd {
        store_tri_128(scratch, k, pair_e);
    }
    wg_barrier();

    let mut cur = if i < HALF_TILE {
        load_tri_128(scratch, i)
    } else {
        TriAdjElem::identity()
    };
    let mut step = 1_usize;
    while step < HALF_TILE {
        let next = if i < HALF_TILE && i + step < HALF_TILE {
            let succ = load_tri_128(scratch, i + step);
            compose_tri_adj(cur, succ)
        } else {
            cur
        };
        wg_barrier();
        if i < HALF_TILE {
            store_tri_128(scratch, i, next);
            cur = next;
        }
        wg_barrier();
        step <<= 1;
    }

    let after_pair = if k + 1 < HALF_TILE {
        load_tri_128(scratch, k + 1)
    } else {
        TriAdjElem::identity()
    };
    let after_elem = if is_odd {
        after_pair
    } else {
        compose_tri_adj(odd_e, after_pair)
    };
    let wave_total = load_tri_128(scratch, 0);
    wg_barrier();
    (wave_total, apply_tri_adj(after_elem, exit_adj))
}

/// Reduces `2` `f32` values simultaneously across all `256` threads inside `scratch[0..512]`.
#[inline]
pub fn reduce_sum_f32_2_in_ds_scratch(
    scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    lid: usize,
    va: f32,
    vb: f32,
    sg_lid: u32,
) -> (f32, f32) {
    let i = lid & 255;
    let (ca, cb) = {
        let a = flush_zero(va);
        let b = flush_zero(vb);
        #[cfg(all(target_arch = "spirv", feature = "subgroups"))]
        {
            let sa = subgroup_f_add(a);
            let sb = subgroup_f_add(b);
            if sg_lid == 0 { (sa, sb) } else { (0.0, 0.0) }
        }
        #[cfg(not(all(target_arch = "spirv", feature = "subgroups")))]
        {
            let _ = sg_lid;
            (a, b)
        }
    };

    scratch[clamp_idx(i, TILE_FRAMES)] = ca;
    scratch[TILE_FRAMES + clamp_idx(i, TILE_FRAMES)] = cb;
    wg_barrier();

    let mut stride = TILE_FRAMES >> 1;
    while stride > 0 {
        if i < stride {
            let p = i + stride;
            scratch[i] += scratch[p];
            scratch[TILE_FRAMES + i] += scratch[TILE_FRAMES + p];
        }
        wg_barrier();
        stride >>= 1;
    }

    let out = (flush_zero(scratch[0]), flush_zero(scratch[TILE_FRAMES]));
    wg_barrier();
    out
}
