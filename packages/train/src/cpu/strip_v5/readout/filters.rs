//! Rate-bracketed `DECIM47_LIVE`, `DECIM63_MASTER`, and `HB23` symmetric FIR decimation,
//! exact transpose pullbacks, and binomial `L_2` readout alignment helpers for
//! [`super::run_readout_downsample_cpu`].

use dnam_kernels::{
    DECIM47_CENTER_TAPS, DECIM47_EVEN_PAIR_COUNT, DECIM47_EVEN_PAIRS_OUTER, DECIM47_HALF_ORDER,
    DECIM47_ODD_PAIR_COUNT, DECIM47_ODD_PAIRS_OUTER, DECIM63_CENTER_TAPS, DECIM63_EVEN_PAIR_COUNT,
    DECIM63_EVEN_PAIRS_OUTER, DECIM63_HALF_ORDER, DECIM63_ODD_PAIR_COUNT, DECIM63_ODD_PAIRS_OUTER,
    HB23_DN_ODD_TAPS_OUTER, HB23_HALF_ORDER, HB23_ODD_TAP_COUNT,
};

use crate::cpu::strip_v5::flush_zero;
use crate::gpu::abi::{
    READOUT_FILTER_BYPASS_1X, READOUT_FILTER_HB23_4X_TO_2X, READOUT_FILTER_HB31_LIVE_2X,
    READOUT_FILTER_HB63_2X, READOUT_FLAG_RATE_MASK, READOUT_FLAG_RATE_SHIFT,
};

#[inline(always)]
pub(super) fn dot8_fixed_tree(lp: [f32; 4], bp: [f32; 4], w_lp: [f32; 4], w_bp: [f32; 4]) -> f32 {
    let a0 = lp[0] * w_lp[0] + bp[0] * w_bp[0];
    let a1 = lp[1] * w_lp[1] + bp[1] * w_bp[1];
    let a2 = lp[2] * w_lp[2] + bp[2] * w_bp[2];
    let a3 = lp[3] * w_lp[3] + bp[3] * w_bp[3];
    (a0 + a1) + (a2 + a3)
}

#[inline(always)]
pub(super) fn dot12_fixed_tree(
    lp: [f32; 4],
    bp: [f32; 4],
    hp: [f32; 4],
    w_lp: [f32; 4],
    w_bp: [f32; 4],
    w_hp: [f32; 4],
) -> f32 {
    let a0 = (lp[0] * w_lp[0] + bp[0] * w_bp[0]) + hp[0] * w_hp[0];
    let a1 = (lp[1] * w_lp[1] + bp[1] * w_bp[1]) + hp[1] * w_hp[1];
    let a2 = (lp[2] * w_lp[2] + bp[2] * w_bp[2]) + hp[2] * w_hp[2];
    let a3 = (lp[3] * w_lp[3] + bp[3] * w_bp[3]) + hp[3] * w_hp[3];
    (a0 + a1) + (a2 + a3)
}

#[inline(always)]
fn sample_at(buf: &[f32], idx: isize) -> f32 {
    if idx < 0 || (idx as usize) >= buf.len() {
        0.0
    } else {
        buf[idx as usize]
    }
}

#[inline(always)]
fn decim47_table_from_flags(mode_flags: u32) -> usize {
    match (mode_flags & READOUT_FLAG_RATE_MASK) >> READOUT_FLAG_RATE_SHIFT {
        0 => 1,
        1 => 0,
        _ => 2,
    }
}

#[inline(always)]
fn decim63_table_from_flags(mode_flags: u32) -> usize {
    match (mode_flags & READOUT_FLAG_RATE_MASK) >> READOUT_FLAG_RATE_SHIFT {
        0 => 1,
        1 => 0,
        2 => 2,
        _ => 3,
    }
}

#[inline(always)]
pub(super) fn eval_hb_decimate(sig: &[f32], m0: usize, filter_mode: u32, mode_flags: u32) -> f32 {
    let m0_i = m0 as isize;
    match filter_mode {
        READOUT_FILTER_HB31_LIVE_2X => {
            let tbl = decim47_table_from_flags(mode_flags);
            let h0 = DECIM47_CENTER_TAPS[tbl];
            let odd = &DECIM47_ODD_PAIRS_OUTER[tbl];
            let even = &DECIM47_EVEN_PAIRS_OUTER[tbl];
            let h = DECIM47_HALF_ORDER as isize;
            let mut out = h0 * sample_at(sig, m0_i - h)
                + odd[0] * (sample_at(sig, m0_i) + sample_at(sig, m0_i - 2 * h));
            for k in 1..DECIM47_ODD_PAIR_COUNT {
                let k2 = (2 * k) as isize;
                out += odd[k] * (sample_at(sig, m0_i - k2) + sample_at(sig, m0_i - (2 * h - k2)));
            }
            for j in 0..DECIM47_EVEN_PAIR_COUNT {
                let j2 = (2 * j + 1) as isize;
                out += even[j] * (sample_at(sig, m0_i - j2) + sample_at(sig, m0_i - (2 * h - j2)));
            }
            flush_zero(out)
        }
        READOUT_FILTER_HB63_2X => {
            let tbl = decim63_table_from_flags(mode_flags);
            let h0 = DECIM63_CENTER_TAPS[tbl];
            let odd = &DECIM63_ODD_PAIRS_OUTER[tbl];
            let even = &DECIM63_EVEN_PAIRS_OUTER[tbl];
            let h = DECIM63_HALF_ORDER as isize;
            let mut out = h0 * sample_at(sig, m0_i - h)
                + odd[0] * (sample_at(sig, m0_i) + sample_at(sig, m0_i - 2 * h));
            for k in 1..DECIM63_ODD_PAIR_COUNT {
                let k2 = (2 * k) as isize;
                out += odd[k] * (sample_at(sig, m0_i - k2) + sample_at(sig, m0_i - (2 * h - k2)));
            }
            for j in 0..DECIM63_EVEN_PAIR_COUNT {
                let j2 = (2 * j + 1) as isize;
                out += even[j] * (sample_at(sig, m0_i - j2) + sample_at(sig, m0_i - (2 * h - j2)));
            }
            flush_zero(out)
        }
        READOUT_FILTER_HB23_4X_TO_2X => {
            let d = HB23_DN_ODD_TAPS_OUTER;
            let h = HB23_HALF_ORDER as isize;
            let mut out = 0.5 * sample_at(sig, m0_i - h)
                + d[0] * (sample_at(sig, m0_i) + sample_at(sig, m0_i - 2 * h));
            for k in 1..HB23_ODD_TAP_COUNT {
                let k2 = (2 * k) as isize;
                out += d[k] * (sample_at(sig, m0_i - k2) + sample_at(sig, m0_i - (2 * h - k2)));
            }
            flush_zero(out)
        }
        _ => flush_zero(sample_at(sig, m0_i)),
    }
}

#[inline(always)]
pub(super) fn eval_hb_transpose(
    adj_y: &[f32],
    m_core: usize,
    filter_mode: u32,
    mode_flags: u32,
) -> f32 {
    if filter_mode == READOUT_FILTER_BYPASS_1X {
        return flush_zero(adj_y.get(m_core).copied().unwrap_or(0.0));
    }
    let is_odd = (m_core & 1) != 0;
    let half_m = m_core >> 1;
    match filter_mode {
        READOUT_FILTER_HB31_LIVE_2X => {
            let tbl = decim47_table_from_flags(mode_flags);
            if is_odd {
                let n = (m_core + DECIM47_HALF_ORDER) >> 1;
                let mut acc = DECIM47_CENTER_TAPS[tbl] * adj_y.get(n).copied().unwrap_or(0.0);
                for (j, &ej) in DECIM47_EVEN_PAIRS_OUTER[tbl].iter().enumerate() {
                    let a = adj_y.get(half_m + 1 + j).copied().unwrap_or(0.0);
                    let b = adj_y
                        .get(half_m + DECIM47_HALF_ORDER - j)
                        .copied()
                        .unwrap_or(0.0);
                    acc += ej * (a + b);
                }
                flush_zero(acc)
            } else {
                let mut acc = 0.0_f32;
                for (k, &dk) in DECIM47_ODD_PAIRS_OUTER[tbl].iter().enumerate() {
                    let a = adj_y.get(half_m + k).copied().unwrap_or(0.0);
                    let b = adj_y
                        .get(half_m + DECIM47_HALF_ORDER - k)
                        .copied()
                        .unwrap_or(0.0);
                    acc += dk * (a + b);
                }
                flush_zero(acc)
            }
        }
        READOUT_FILTER_HB63_2X => {
            let tbl = decim63_table_from_flags(mode_flags);
            if is_odd {
                let n = (m_core + DECIM63_HALF_ORDER) >> 1;
                let mut acc = DECIM63_CENTER_TAPS[tbl] * adj_y.get(n).copied().unwrap_or(0.0);
                for (j, &ej) in DECIM63_EVEN_PAIRS_OUTER[tbl].iter().enumerate() {
                    let a = adj_y.get(half_m + 1 + j).copied().unwrap_or(0.0);
                    let b = adj_y
                        .get(half_m + DECIM63_HALF_ORDER - j)
                        .copied()
                        .unwrap_or(0.0);
                    acc += ej * (a + b);
                }
                flush_zero(acc)
            } else {
                let mut acc = 0.0_f32;
                for (k, &dk) in DECIM63_ODD_PAIRS_OUTER[tbl].iter().enumerate() {
                    let a = adj_y.get(half_m + k).copied().unwrap_or(0.0);
                    let b = adj_y
                        .get(half_m + DECIM63_HALF_ORDER - k)
                        .copied()
                        .unwrap_or(0.0);
                    acc += dk * (a + b);
                }
                flush_zero(acc)
            }
        }
        READOUT_FILTER_HB23_4X_TO_2X => {
            if is_odd {
                let n = (m_core + HB23_HALF_ORDER) >> 1;
                flush_zero(0.5 * adj_y.get(n).copied().unwrap_or(0.0))
            } else {
                let mut acc = 0.0_f32;
                for (k, &dk) in HB23_DN_ODD_TAPS_OUTER.iter().enumerate() {
                    let a = adj_y.get(half_m + k).copied().unwrap_or(0.0);
                    let b = adj_y
                        .get(half_m + HB23_HALF_ORDER - k)
                        .copied()
                        .unwrap_or(0.0);
                    acc += dk * (a + b);
                }
                flush_zero(acc)
            }
        }
        _ => 0.0,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn eval_l2_binomial_dot8_ch(
    ss_idx: usize,
    m_core: usize,
    num_core: usize,
    ortho_taps_stride: usize,
    ch_off: usize,
    is_master4x: bool,
    l2_taps: &[[f32; 4]],
    w_lp: [f32; 4],
    w_bp: [f32; 4],
) -> f32 {
    let dot_at = |lag: usize| -> f32 {
        if m_core >= lag {
            let f2 = (ss_idx * num_core + (m_core - lag)) * ortho_taps_stride + ch_off;
            dot8_fixed_tree(l2_taps[f2], l2_taps[f2 + 1], w_lp, w_bp)
        } else {
            0.0
        }
    };
    if is_master4x {
        let (v0, v1, v2, v3, v4) = (dot_at(0), dot_at(1), dot_at(2), dot_at(3), dot_at(4));
        0.0625 * ((v0 + v4) + 4.0 * (v1 + v3) + 6.0 * v2)
    } else {
        let (v0, v1, v2) = (dot_at(0), dot_at(1), dot_at(2));
        0.25 * ((v0 + v2) + 2.0 * v1)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn eval_total_core_adj(
    up_y: &[f32],
    s_core_adj: &[f32],
    m_core: usize,
    num_core: usize,
    filter: u32,
    mode_flags: u32,
) -> f32 {
    if m_core >= num_core {
        return 0.0;
    }
    let mut adj = eval_hb_transpose(up_y, m_core, filter, mode_flags);
    if let Some(&sc) = s_core_adj.get(m_core) {
        adj += flush_zero(sc);
    }
    flush_zero(adj)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn eval_l2_binomial_transpose(
    up_y: &[f32],
    s_core_adj: &[f32],
    m_core: usize,
    num_core: usize,
    filter: u32,
    mode_flags: u32,
    is_master4x: bool,
) -> f32 {
    let at = |shift: usize| -> f32 {
        eval_total_core_adj(
            up_y,
            s_core_adj,
            m_core + shift,
            num_core,
            filter,
            mode_flags,
        )
    };
    if is_master4x {
        let (a0, a1, a2, a3, a4) = (at(0), at(1), at(2), at(3), at(4));
        0.0625 * ((a0 + a4) + 4.0 * (a1 + a3) + 6.0 * a2)
    } else {
        let (a0, a1, a2) = (at(0), at(1), at(2));
        0.25 * ((a0 + a2) + 2.0 * a1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decim_rate_tables_and_binomial_transpose_inner_product() {
        let num_core = 128_usize;
        let num_out = num_core / 2;
        let sig: Vec<f32> = (0..num_core).map(|i| ((i as f32) * 0.17).sin()).collect();
        let up: Vec<f32> = (0..num_out).map(|i| ((i as f32) * 0.23).cos()).collect();
        for filter in [
            READOUT_FILTER_HB31_LIVE_2X,
            READOUT_FILTER_HB63_2X,
            READOUT_FILTER_HB23_4X_TO_2X,
            READOUT_FILTER_BYPASS_1X,
        ] {
            for rate_bits in 0_u32..4 {
                let flags = rate_bits << READOUT_FLAG_RATE_SHIFT;
                let n_y = if filter == READOUT_FILTER_BYPASS_1X {
                    num_core
                } else {
                    num_out
                };
                let up_s: Vec<f32> = (0..n_y).map(|i| ((i as f32) * 0.23).cos()).collect();
                let mut lhs = 0.0_f64;
                for n in 0..n_y {
                    let m0 = if filter == READOUT_FILTER_BYPASS_1X {
                        n
                    } else {
                        2 * n
                    };
                    lhs +=
                        f64::from(eval_hb_decimate(&sig, m0, filter, flags)) * f64::from(up_s[n]);
                }
                let mut rhs = 0.0_f64;
                for m in 0..num_core {
                    rhs +=
                        f64::from(sig[m]) * f64::from(eval_hb_transpose(&up_s, m, filter, flags));
                }
                assert!(
                    (lhs - rhs).abs() < 1.0e-4,
                    "filter={filter} rate={rate_bits} lhs={lhs} rhs={rhs}"
                );
            }
        }
        assert_eq!(eval_hb_transpose(&up, 0, 99, 0), 0.0);
        for is_m4 in [false, true] {
            let v = eval_l2_binomial_transpose(
                &up,
                &[],
                12,
                num_core,
                READOUT_FILTER_HB31_LIVE_2X,
                0,
                is_m4,
            );
            assert!(v.is_finite());
        }
    }
}
