#![forbid(unsafe_code)]

//! Compact `<= 4,096 B` workgroup-uniform associative scan and reduction primitives for
//! `SONA v5.0` fused `L + M` (`4,096 B`) and `D + S` (`2,064 B`) kernels (`ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`, `ref[arch.operators.differentiability]`).

use crate::abi::{STRIP_DS_SCAN_FLOATS, STRIP_LM_SCAN_FLOATS, TILE_FRAMES};
use crate::reduce::{clamp_idx, flush_zero, wg_barrier};
use dnam_kernels::{
    LinearScanElem, TptAdjointElem, TptScanElem, apply_linear_scan, apply_tpt_adjoint,
    apply_tpt_init, compose_linear_scan, compose_tpt_adjoint_scan, compose_tpt_scan,
};
#[cfg(all(target_arch = "spirv", feature = "subgroups"))]
use spirv_std::arch::subgroup_f_add;

const HALF_TILE: usize = TILE_FRAMES / 2;

const _: () = assert!(TILE_FRAMES == 256 && HALF_TILE == 128);
const _: () = assert!(STRIP_LM_SCAN_FLOATS == 1_024);
const _: () = assert!(STRIP_DS_SCAN_FLOATS == 512);
const _: () = assert!(6 * HALF_TILE <= STRIP_LM_SCAN_FLOATS);

#[inline(always)]
fn square_mat2(c00: f32, c01: f32, c10: f32, c11: f32) -> (f32, f32, f32, f32) {
    (
        c00 * c00 + c01 * c10,
        c00 * c01 + c01 * c11,
        c10 * c00 + c11 * c10,
        c10 * c01 + c11 * c11,
    )
}

#[inline(always)]
fn store_tpt_128(scratch: &mut [f32; STRIP_LM_SCAN_FLOATS], idx: usize, e: TptScanElem) {
    let k = idx & 127;
    scratch[k] = e.m00;
    scratch[HALF_TILE + k] = e.m01;
    scratch[2 * HALF_TILE + k] = e.m10;
    scratch[3 * HALF_TILE + k] = e.m11;
    scratch[4 * HALF_TILE + k] = e.b0;
    scratch[5 * HALF_TILE + k] = e.b1;
}

#[inline(always)]
fn load_tpt_128(scratch: &[f32; STRIP_LM_SCAN_FLOATS], idx: usize) -> TptScanElem {
    let k = idx & 127;
    TptScanElem {
        m00: scratch[k],
        m01: scratch[HALF_TILE + k],
        m10: scratch[2 * HALF_TILE + k],
        m11: scratch[3 * HALF_TILE + k],
        b0: scratch[4 * HALF_TILE + k],
        b1: scratch[5 * HALF_TILE + k],
    }
}

#[inline(always)]
fn store_tpt_adj_128(scratch: &mut [f32; STRIP_LM_SCAN_FLOATS], idx: usize, e: TptAdjointElem) {
    let k = idx & 127;
    scratch[k] = e.t00;
    scratch[HALF_TILE + k] = e.t01;
    scratch[2 * HALF_TILE + k] = e.t10;
    scratch[3 * HALF_TILE + k] = e.t11;
    scratch[4 * HALF_TILE + k] = e.g0;
    scratch[5 * HALF_TILE + k] = e.g1;
}

#[inline(always)]
fn load_tpt_adj_128(scratch: &[f32; STRIP_LM_SCAN_FLOATS], idx: usize) -> TptAdjointElem {
    let k = idx & 127;
    TptAdjointElem {
        t00: scratch[k],
        t01: scratch[HALF_TILE + k],
        t10: scratch[2 * HALF_TILE + k],
        t11: scratch[3 * HALF_TILE + k],
        g0: scratch[4 * HALF_TILE + k],
        g1: scratch[5 * HALF_TILE + k],
    }
}

/// Runs an exact `256`-frame general LTV `2x2` `TPT-SVF` exclusive forward scan inside `3,072 B`
/// (`128 x 6` floats in `scratch[0..768]`) via 2-way pair contraction + 7-step Hillis-Steele scan.
///
/// Returns `(s_prev_at_lid, tile_end_state)`.
#[inline]
pub fn tpt_ltv_forward_scan_256(
    scratch: &mut [f32; STRIP_LM_SCAN_FLOATS],
    lid: usize,
    valid_len: usize,
    elem: TptScanElem,
    init: [f32; 2],
) -> ([f32; 2], [f32; 2]) {
    let i = lid & 255;
    let k = i >> 1;
    let is_odd = (i & 1) != 0;

    if !is_odd {
        store_tpt_128(scratch, k, elem);
    }
    wg_barrier();

    let mut even_e = TptScanElem::identity();
    let mut pair_e = TptScanElem::identity();
    if is_odd {
        even_e = load_tpt_128(scratch, k);
        pair_e = compose_tpt_scan(even_e, elem);
    }
    wg_barrier();
    if is_odd {
        store_tpt_128(scratch, k, pair_e);
    }
    wg_barrier();

    let mut cur = if i < HALF_TILE {
        load_tpt_128(scratch, i)
    } else {
        TptScanElem::identity()
    };
    let mut step = 1_usize;
    while step < HALF_TILE {
        let next = if i < HALF_TILE && i >= step {
            let pred = load_tpt_128(scratch, i - step);
            compose_tpt_scan(pred, cur)
        } else {
            cur
        };
        wg_barrier();
        if i < HALF_TILE {
            store_tpt_128(scratch, i, next);
            cur = next;
        }
        wg_barrier();
        step <<= 1;
    }

    let s_before_pair = if k == 0 {
        init
    } else {
        apply_tpt_init(load_tpt_128(scratch, k - 1), init)
    };
    let s_prev = if is_odd {
        apply_tpt_init(even_e, s_before_pair)
    } else {
        s_before_pair
    };
    wg_barrier();

    let last_idx = if valid_len == 0 {
        0
    } else if valid_len <= TILE_FRAMES {
        valid_len - 1
    } else {
        TILE_FRAMES - 1
    };
    if valid_len == 0 {
        if i == 0 {
            scratch[0] = init[0];
            scratch[1] = init[1];
        }
    } else if i == last_idx {
        let s_end = apply_tpt_init(elem, s_prev);
        scratch[0] = flush_zero(s_end[0]);
        scratch[1] = flush_zero(s_end[1]);
    }
    wg_barrier();
    let end_state = [scratch[0], scratch[1]];
    wg_barrier();
    (s_prev, end_state)
}

/// Runs simultaneous `256`-frame LTI constant-`M` register-squaring `TPT-SVF` forward scans for
/// `L` and `R` inside `4,096 B` (`4 x 256` floats), returning `(s_prev_l, s_prev_r, end_l, end_r)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn tpt_const_m_forward_scan_256_lr(
    scratch: &mut [f32; STRIP_LM_SCAN_FLOATS],
    lid: usize,
    valid_len: usize,
    a1: f32,
    a2: f32,
    a3: f32,
    u_l: f32,
    u_r: f32,
    is_active: bool,
    init_l: [f32; 2],
    init_r: [f32; 2],
) -> ([f32; 2], [f32; 2], [f32; 2], [f32; 2]) {
    let i = lid & 255;
    let two_a2 = a2 + a2;
    let two_a3 = a3 + a3;
    let mut c00 = (a1 + a1) - 1.0;
    let mut c01 = -two_a2;
    let mut c10 = two_a2;
    let mut c11 = 1.0 - two_a3;

    let mut cur_l0 = if is_active { two_a2 * u_l } else { 0.0 };
    let mut cur_l1 = if is_active { two_a3 * u_l } else { 0.0 };
    let mut cur_r0 = if is_active { two_a2 * u_r } else { 0.0 };
    let mut cur_r1 = if is_active { two_a3 * u_r } else { 0.0 };

    if i == 0 && valid_len > 0 {
        cur_l0 += c00 * init_l[0] + c01 * init_l[1];
        cur_l1 += c10 * init_l[0] + c11 * init_l[1];
        cur_r0 += c00 * init_r[0] + c01 * init_r[1];
        cur_r1 += c10 * init_r[0] + c11 * init_r[1];
    }

    scratch[i] = cur_l0;
    scratch[TILE_FRAMES + i] = cur_l1;
    scratch[2 * TILE_FRAMES + i] = cur_r0;
    scratch[3 * TILE_FRAMES + i] = cur_r1;
    wg_barrier();

    let mut step = 1_usize;
    while step < TILE_FRAMES {
        let (nl0, nl1, nr0, nr1) = if i >= step {
            let p = (i - step) & 255;
            let pl0 = scratch[p];
            let pl1 = scratch[TILE_FRAMES + p];
            let pr0 = scratch[2 * TILE_FRAMES + p];
            let pr1 = scratch[3 * TILE_FRAMES + p];
            (
                c00 * pl0 + c01 * pl1 + cur_l0,
                c10 * pl0 + c11 * pl1 + cur_l1,
                c00 * pr0 + c01 * pr1 + cur_r0,
                c10 * pr0 + c11 * pr1 + cur_r1,
            )
        } else {
            (cur_l0, cur_l1, cur_r0, cur_r1)
        };
        wg_barrier();
        scratch[i] = nl0;
        scratch[TILE_FRAMES + i] = nl1;
        scratch[2 * TILE_FRAMES + i] = nr0;
        scratch[3 * TILE_FRAMES + i] = nr1;
        cur_l0 = nl0;
        cur_l1 = nl1;
        cur_r0 = nr0;
        cur_r1 = nr1;
        (c00, c01, c10, c11) = square_mat2(c00, c01, c10, c11);
        wg_barrier();
        step <<= 1;
    }

    let (s_prev_l, s_prev_r) = if i == 0 {
        (init_l, init_r)
    } else {
        let p = (i - 1) & 255;
        (
            [scratch[p], scratch[TILE_FRAMES + p]],
            [scratch[2 * TILE_FRAMES + p], scratch[3 * TILE_FRAMES + p]],
        )
    };
    let (end_l, end_r) = if valid_len > 0 {
        let last = if valid_len <= TILE_FRAMES {
            valid_len - 1
        } else {
            TILE_FRAMES - 1
        };
        (
            [
                flush_zero(scratch[last]),
                flush_zero(scratch[TILE_FRAMES + last]),
            ],
            [
                flush_zero(scratch[2 * TILE_FRAMES + last]),
                flush_zero(scratch[3 * TILE_FRAMES + last]),
            ],
        )
    } else {
        (init_l, init_r)
    };
    wg_barrier();
    (s_prev_l, s_prev_r, end_l, end_r)
}

/// Runs a `256`-frame mono LTI constant-`M` register-squaring `TPT-SVF` forward scan inside `2,048 B`
/// (`scratch[0..512]`), returning `(s_prev, end_state)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn tpt_const_m_forward_scan_256_mono(
    scratch: &mut [f32; STRIP_LM_SCAN_FLOATS],
    lid: usize,
    valid_len: usize,
    a1: f32,
    a2: f32,
    a3: f32,
    u: f32,
    is_active: bool,
    init: [f32; 2],
) -> ([f32; 2], [f32; 2]) {
    let i = lid & 255;
    let two_a2 = a2 + a2;
    let two_a3 = a3 + a3;
    let mut c00 = (a1 + a1) - 1.0;
    let mut c01 = -two_a2;
    let mut c10 = two_a2;
    let mut c11 = 1.0 - two_a3;

    let mut cur0 = if is_active { two_a2 * u } else { 0.0 };
    let mut cur1 = if is_active { two_a3 * u } else { 0.0 };
    if i == 0 && valid_len > 0 {
        cur0 += c00 * init[0] + c01 * init[1];
        cur1 += c10 * init[0] + c11 * init[1];
    }

    scratch[i] = cur0;
    scratch[TILE_FRAMES + i] = cur1;
    wg_barrier();

    let mut step = 1_usize;
    while step < TILE_FRAMES {
        let (n0, n1) = if i >= step {
            let p = (i - step) & 255;
            let p0 = scratch[p];
            let p1 = scratch[TILE_FRAMES + p];
            (c00 * p0 + c01 * p1 + cur0, c10 * p0 + c11 * p1 + cur1)
        } else {
            (cur0, cur1)
        };
        wg_barrier();
        scratch[i] = n0;
        scratch[TILE_FRAMES + i] = n1;
        cur0 = n0;
        cur1 = n1;
        (c00, c01, c10, c11) = square_mat2(c00, c01, c10, c11);
        wg_barrier();
        step <<= 1;
    }

    let s_prev = if i == 0 {
        init
    } else {
        let p = (i - 1) & 255;
        [scratch[p], scratch[TILE_FRAMES + p]]
    };
    let end_state = if valid_len > 0 {
        let last = if valid_len <= TILE_FRAMES {
            valid_len - 1
        } else {
            TILE_FRAMES - 1
        };
        [
            flush_zero(scratch[last]),
            flush_zero(scratch[TILE_FRAMES + last]),
        ]
    } else {
        init
    };
    wg_barrier();
    (s_prev, end_state)
}

/// Runs an exact `256`-frame reverse-time `2x2` `TPT-SVF` suffix scan inside `3,072 B`
/// (`128 x 6` floats in `scratch[0..768]`) via 2-way pair contraction + 7-step Hillis-Steele scan.
///
/// Returns `(summary_0, psi_at_lid)` where `psi_at_lid = apply_tpt_adjoint(after[lid], adj_s_out)`.
#[inline]
pub fn tpt_adjoint_reverse_suffix_256(
    scratch: &mut [f32; STRIP_LM_SCAN_FLOATS],
    lid: usize,
    elem: TptAdjointElem,
    adj_s_out: [f32; 2],
) -> (TptAdjointElem, [f32; 2]) {
    let i = lid & 255;
    let k = i >> 1;
    let is_odd = (i & 1) != 0;

    if is_odd {
        store_tpt_adj_128(scratch, k, elem);
    }
    wg_barrier();

    let mut odd_e = TptAdjointElem::identity();
    let mut pair_e = TptAdjointElem::identity();
    if !is_odd {
        odd_e = load_tpt_adj_128(scratch, k);
        pair_e = compose_tpt_adjoint_scan(elem, odd_e);
    }
    wg_barrier();
    if !is_odd {
        store_tpt_adj_128(scratch, k, pair_e);
    }
    wg_barrier();

    let mut cur = if i < HALF_TILE {
        load_tpt_adj_128(scratch, i)
    } else {
        TptAdjointElem::identity()
    };
    let mut step = 1_usize;
    while step < HALF_TILE {
        let next = if i < HALF_TILE && i + step < HALF_TILE {
            let succ = load_tpt_adj_128(scratch, i + step);
            compose_tpt_adjoint_scan(cur, succ)
        } else {
            cur
        };
        wg_barrier();
        if i < HALF_TILE {
            store_tpt_adj_128(scratch, i, next);
            cur = next;
        }
        wg_barrier();
        step <<= 1;
    }

    let after_pair = if k + 1 < HALF_TILE {
        load_tpt_adj_128(scratch, k + 1)
    } else {
        TptAdjointElem::identity()
    };
    let after_elem = if is_odd {
        after_pair
    } else {
        compose_tpt_adjoint_scan(odd_e, after_pair)
    };
    let summary = load_tpt_adj_128(scratch, 0);
    wg_barrier();
    (summary, apply_tpt_adjoint(after_elem, adj_s_out))
}

/// Reduces `4` `f32` values simultaneously across all `256` threads inside `scratch[0..1024]` (`4,096 B`).
#[inline]
pub fn reduce_sum_f32_4_in_lm_scratch(
    scratch: &mut [f32; STRIP_LM_SCAN_FLOATS],
    lid: usize,
    vals: [f32; 4],
    sg_lid: u32,
) -> [f32; 4] {
    let i = lid & 255;
    let contribs = {
        let v = [
            flush_zero(vals[0]),
            flush_zero(vals[1]),
            flush_zero(vals[2]),
            flush_zero(vals[3]),
        ];
        #[cfg(all(target_arch = "spirv", feature = "subgroups"))]
        {
            let s0 = subgroup_f_add(v[0]);
            let s1 = subgroup_f_add(v[1]);
            let s2 = subgroup_f_add(v[2]);
            let s3 = subgroup_f_add(v[3]);
            if sg_lid == 0 {
                [s0, s1, s2, s3]
            } else {
                [0.0; 4]
            }
        }
        #[cfg(not(all(target_arch = "spirv", feature = "subgroups")))]
        {
            let _ = sg_lid;
            v
        }
    };

    scratch[i] = contribs[0];
    scratch[TILE_FRAMES + i] = contribs[1];
    scratch[2 * TILE_FRAMES + i] = contribs[2];
    scratch[3 * TILE_FRAMES + i] = contribs[3];
    wg_barrier();

    let mut stride = TILE_FRAMES >> 1;
    while stride > 0 {
        if i < stride {
            let p = i + stride;
            scratch[i] += scratch[p];
            scratch[TILE_FRAMES + i] += scratch[TILE_FRAMES + p];
            scratch[2 * TILE_FRAMES + i] += scratch[2 * TILE_FRAMES + p];
            scratch[3 * TILE_FRAMES + i] += scratch[3 * TILE_FRAMES + p];
        }
        wg_barrier();
        stride >>= 1;
    }

    let out = [
        flush_zero(scratch[0]),
        flush_zero(scratch[TILE_FRAMES]),
        flush_zero(scratch[2 * TILE_FRAMES]),
        flush_zero(scratch[3 * TILE_FRAMES]),
    ];
    wg_barrier();
    out
}

/// Runs an `8`-step `256`-wide Hillis-Steele inclusive forward scan over `LinearScanElem` inside
/// `2,048 B` (`scratch[0..512]`), returning `(state_at_lid, tile_end_state)`.
#[inline]
pub fn linear_forward_scan_256(
    scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    lid: usize,
    valid_len: usize,
    elem: LinearScanElem,
    e_init: f32,
) -> (f32, f32) {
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
    let e_end = if valid_len > 0 {
        let last = if valid_len <= TILE_FRAMES {
            valid_len - 1
        } else {
            TILE_FRAMES - 1
        };
        let last_e = LinearScanElem {
            a: scratch[last],
            b: scratch[TILE_FRAMES + last],
        };
        flush_zero(apply_linear_scan(last_e, e_init))
    } else {
        e_init
    };
    wg_barrier();
    (e_val, e_end)
}

/// Runs an `8`-step `256`-wide reverse-time inclusive suffix scan over `LinearScanElem` inside
/// `2,048 B` (`scratch[0..512]`), where `elem[t]` represents `lam[t] = elem[t].a * lam[t+1] + elem[t].b`.
///
/// Returns `(summary_0, lam_at_lid)`.
#[inline]
pub fn linear_reverse_suffix_scan_256(
    scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    lid: usize,
    elem: LinearScanElem,
    adj_e_out: f32,
) -> (LinearScanElem, f32) {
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
            // Reverse composition: lam_i = cur.a * (succ.a * x + succ.b) + cur.b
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

    let lam = flush_zero(apply_linear_scan(cur, adj_e_out));
    let summary = LinearScanElem {
        a: scratch[0],
        b: scratch[TILE_FRAMES],
    };
    wg_barrier();
    (summary, lam)
}

/// Reduces `2` `f32` values simultaneously across all `256` threads inside `scratch[0..512]` (`2,048 B`).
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
