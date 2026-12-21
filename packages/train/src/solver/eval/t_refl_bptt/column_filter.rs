//! Direct zero-ring `1x` `T` reflection basis-column filter (`0-ULP` identical to stepping
//! [`super::step_t_refl_forward_f64`] from a zeroed state, avoiding `512 KiB` ring buffer clears
//! and per-frame hydration across `226`-column `VarPro` solves).

use crate::solver::model::NUM_SPARSE_ER_TAPS_ULTRA;

use super::HydratedReflBankF64;

/// Gain, topology, and direct-passthrough options for [`filter_column_by_hydrated_t_refl_f64`].
#[derive(Clone, Copy, Debug)]
pub struct ColumnReflFilterSpec {
    /// `true` when `src_r == src_l` (`1 -> 1` 4-lane mono fast path).
    pub mono_4lane: bool,
    /// `true` for `(I + g_refl * T_refl)`, `false` for pure reflection `g_refl * T_refl`.
    pub include_direct: bool,
    /// Outer polarity/tier trim factor.
    pub scale: f64,
    /// Reflection mix scalar `g_refl`.
    pub g_refl: f64,
}

/// Filters a contiguous stereo/mono basis column `(src_l, src_r)` from zero initial state through
/// `scale * (include_direct * I + g_refl * T_refl)` without allocating or zeroing `32,768`-sample
/// ring buffers (`0-ULP` identical to stepping [`super::step_t_refl_forward_f64`] from zero state).
pub fn filter_column_by_hydrated_t_refl_f64(
    bank: &HydratedReflBankF64,
    src_l: &[f64],
    src_r: &[f64],
    spec: ColumnReflFilterSpec,
    dst_l: &mut [f64],
    dst_r: &mut [f64],
) {
    let ColumnReflFilterSpec {
        mono_4lane,
        include_direct,
        scale,
        g_refl,
    } = spec;
    let n = src_l
        .len()
        .min(src_r.len())
        .min(dst_l.len())
        .min(dst_r.len());
    let mut damp_l = [0.0_f64; NUM_SPARSE_ER_TAPS_ULTRA];
    let mut damp_r = [0.0_f64; NUM_SPARSE_ER_TAPS_ULTRA];
    let active = bank.as_slice();

    for t in 0..n {
        let mut refl_acc = [0.0_f64; 2];
        for ht in active {
            let d = ht.d_int;
            let (s_m1_l, s_m1_r) = if t + 1 >= d {
                let idx = t + 1 - d;
                let l = src_l[idx];
                (l, if mono_4lane { l } else { src_r[idx] })
            } else {
                (0.0, 0.0)
            };
            let (s_0_l, s_0_r) = if t >= d {
                let idx = t - d;
                let l = src_l[idx];
                (l, if mono_4lane { l } else { src_r[idx] })
            } else {
                (0.0, 0.0)
            };
            let (s_1_l, s_1_r) = if t > d {
                let idx = t - (d + 1);
                let l = src_l[idx];
                (l, if mono_4lane { l } else { src_r[idx] })
            } else {
                (0.0, 0.0)
            };
            let (s_2_l, s_2_r) = if t >= d + 2 {
                let idx = t - (d + 2);
                let l = src_l[idx];
                (l, if mono_4lane { l } else { src_r[idx] })
            } else {
                (0.0, 0.0)
            };

            let raw_l = ht.w[0] * s_m1_l + ht.w[1] * s_0_l + ht.w[2] * s_1_l + ht.w[3] * s_2_l;
            let raw_r = if mono_4lane {
                raw_l
            } else {
                ht.w[0] * s_m1_r + ht.w[1] * s_0_r + ht.w[2] * s_1_r + ht.w[3] * s_2_r
            };

            let (yl, yr) = if ht.damped {
                let one_m_p = 1.0 - ht.p;
                let nl = one_m_p * raw_l + ht.p * damp_l[ht.idx];
                let nr = if mono_4lane {
                    nl
                } else {
                    one_m_p * raw_r + ht.p * damp_r[ht.idx]
                };
                damp_l[ht.idx] = nl;
                damp_r[ht.idx] = nr;
                (nl, nr)
            } else {
                (raw_l, raw_r)
            };
            refl_acc[0] += ht.gain_l * yl;
            refl_acc[1] += ht.gain_r * yr;
        }
        let dir_l = if include_direct { src_l[t] } else { 0.0 };
        dst_l[t] = scale * (dir_l + g_refl * refl_acc[0]);
        dst_r[t] = if mono_4lane {
            dst_l[t]
        } else {
            let dir_r = if include_direct { src_r[t] } else { 0.0 };
            scale * (dir_r + g_refl * refl_acc[1])
        };
    }
}

/// Filters a periodic stereo/mono basis column `(src_l, src_r)` of length `N = k * n_p` through
/// `scale * (include_direct * I + g_refl * T_refl)` at exact Periodic Steady-State (`PSS`):
/// circular Catmull-Rom taps modulo `n_p` and exact `(1 - p^{n_p})^{-1}` 1-pole damping jump.
pub fn filter_column_by_hydrated_t_refl_pss_f64(
    bank: &HydratedReflBankF64,
    src_l: &[f64],
    src_r: &[f64],
    period_frames: usize,
    spec: ColumnReflFilterSpec,
    dst_l: &mut [f64],
    dst_r: &mut [f64],
) {
    let n = src_l
        .len()
        .min(src_r.len())
        .min(dst_l.len())
        .min(dst_r.len());
    if period_frames == 0 || n < period_frames || !n.is_multiple_of(period_frames) {
        filter_column_by_hydrated_t_refl_f64(bank, src_l, src_r, spec, dst_l, dst_r);
        return;
    }
    let ColumnReflFilterSpec {
        mono_4lane,
        include_direct,
        scale,
        g_refl,
    } = spec;
    let np = period_frames;
    let active = bank.as_slice();
    let mut damp_l = [0.0_f64; NUM_SPARSE_ER_TAPS_ULTRA];
    let mut damp_r = [0.0_f64; NUM_SPARSE_ER_TAPS_ULTRA];

    // Pass 1: closed-form 1-pole PSS initialization for damped reflection taps.
    for ht in active {
        if !ht.damped {
            continue;
        }
        let d = ht.d_int;
        let one_m_p = 1.0 - ht.p;
        let (mut dl, mut dr) = (0.0_f64, 0.0_f64);
        for t in 0..np {
            let i_m1 = (t + np - ((d - 1) % np)) % np;
            let i_0 = (t + np - (d % np)) % np;
            let i_1 = (t + np - ((d + 1) % np)) % np;
            let i_2 = (t + np - ((d + 2) % np)) % np;
            let raw_l = ht.w[0] * src_l[i_m1]
                + ht.w[1] * src_l[i_0]
                + ht.w[2] * src_l[i_1]
                + ht.w[3] * src_l[i_2];
            dl = one_m_p * raw_l + ht.p * dl;
            if !mono_4lane {
                let raw_r = ht.w[0] * src_r[i_m1]
                    + ht.w[1] * src_r[i_0]
                    + ht.w[2] * src_r[i_1]
                    + ht.w[3] * src_r[i_2];
                dr = one_m_p * raw_r + ht.p * dr;
            }
        }
        let denom = (1.0 - ht.p.powi(np.min(i32::MAX as usize) as i32)).max(1.0e-15);
        damp_l[ht.idx] = dl / denom;
        damp_r[ht.idx] = if mono_4lane {
            damp_l[ht.idx]
        } else {
            dr / denom
        };
    }

    // Pass 2: evaluate 1 exact periodic orbit and tile across all k = n / np periods.
    for t in 0..np {
        let mut refl_acc = [0.0_f64; 2];
        for ht in active {
            let d = ht.d_int;
            let i_m1 = (t + np - ((d - 1) % np)) % np;
            let i_0 = (t + np - (d % np)) % np;
            let i_1 = (t + np - ((d + 1) % np)) % np;
            let i_2 = (t + np - ((d + 2) % np)) % np;
            let raw_l = ht.w[0] * src_l[i_m1]
                + ht.w[1] * src_l[i_0]
                + ht.w[2] * src_l[i_1]
                + ht.w[3] * src_l[i_2];
            let raw_r = if mono_4lane {
                raw_l
            } else {
                ht.w[0] * src_r[i_m1]
                    + ht.w[1] * src_r[i_0]
                    + ht.w[2] * src_r[i_1]
                    + ht.w[3] * src_r[i_2]
            };
            let (yl, yr) = if ht.damped {
                let one_m_p = 1.0 - ht.p;
                let nl = one_m_p * raw_l + ht.p * damp_l[ht.idx];
                let nr = if mono_4lane {
                    nl
                } else {
                    one_m_p * raw_r + ht.p * damp_r[ht.idx]
                };
                damp_l[ht.idx] = nl;
                damp_r[ht.idx] = nr;
                (nl, nr)
            } else {
                (raw_l, raw_r)
            };
            refl_acc[0] += ht.gain_l * yl;
            refl_acc[1] += ht.gain_r * yr;
        }
        let dir_l = if include_direct { src_l[t] } else { 0.0 };
        let out_l = scale * (dir_l + g_refl * refl_acc[0]);
        let out_r = if mono_4lane {
            out_l
        } else {
            let dir_r = if include_direct { src_r[t] } else { 0.0 };
            scale * (dir_r + g_refl * refl_acc[1])
        };
        let mut dst_idx = t;
        while dst_idx < n {
            dst_l[dst_idx] = out_l;
            dst_r[dst_idx] = out_r;
            dst_idx += np;
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::solver::eval::t_refl_bptt::{TReflStateF64, step_t_refl_forward_f64};
    use crate::solver::model::SparseErTapF64;

    use super::*;

    #[test]
    fn test_filter_column_by_hydrated_t_refl_zero_ulp_parity() {
        let mut taps = [SparseErTapF64::default(); NUM_SPARSE_ER_TAPS_ULTRA];
        taps[0] = SparseErTapF64 {
            delay_samples_48k: 1.35,
            gain_l: 0.24,
            gain_r: -0.19,
            damp_log2_fc_hz: 11.4,
        };
        taps[1] = SparseErTapF64 {
            delay_samples_48k: 18.75,
            gain_l: -0.12,
            gain_r: 0.16,
            damp_log2_fc_hz: 0.0,
        };
        let n = 96;
        let src_l: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.23).sin() * 0.4).collect();
        let src_r: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).cos() * 0.3).collect();
        let bank = HydratedReflBankF64::hydrate(&taps, 16, 48_000.0);
        let (scale, g_refl) = (1.125, 0.85);
        let (mut dst_l, mut dst_r) = (vec![0.0; n], vec![0.0; n]);
        filter_column_by_hydrated_t_refl_f64(
            &bank,
            &src_l,
            &src_r,
            ColumnReflFilterSpec {
                mono_4lane: false,
                include_direct: true,
                scale,
                g_refl,
            },
            &mut dst_l,
            &mut dst_r,
        );
        let mut st = TReflStateF64::default();
        for t in 0..n {
            let (_, acc) = step_t_refl_forward_f64(
                &taps,
                16,
                48_000.0,
                [0.0, 0.0],
                0,
                [src_l[t], src_r[t]],
                &mut st,
            );
            assert_eq!(
                dst_l[t].to_bits(),
                (scale * (src_l[t] + g_refl * acc[0])).to_bits()
            );
            assert_eq!(
                dst_r[t].to_bits(),
                (scale * (src_r[t] + g_refl * acc[1])).to_bits()
            );
        }
    }
}
