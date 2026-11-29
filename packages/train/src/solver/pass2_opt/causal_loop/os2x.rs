//! Per-frame `2x` `HbFir15` oversampling and reverse-time adjoint carry helpers for `CausalLoop`
//! matching [`crate::solver::model::cascade`] and `dnam-vm` (`Lite..Ultra` at `2x` `HbFir15`,
//! `Op-N[Pre]` and `FIR + Kautz + Op-T` at `1x`, `CORE_OS_LIVE_LATENCY_1X = 7`).

use dnam_kernels::{
    HB15_DN_ODD_TAPS_OUTER, HB15_HIST_LEN, HB15_ODD_DELAY_LEN, HB15_ODD_TAPS_OUTER,
};

#[inline]
const fn hb15_sym_taps_f64(outer: [f32; 4]) -> [f64; 8] {
    [
        outer[0] as f64,
        outer[1] as f64,
        outer[2] as f64,
        outer[3] as f64,
        outer[3] as f64,
        outer[2] as f64,
        outer[1] as f64,
        outer[0] as f64,
    ]
}

const HB15_UP_TAPS_F64: [f64; 8] = hb15_sym_taps_f64(HB15_ODD_TAPS_OUTER);
const HB15_DN_TAPS_F64: [f64; 8] = hb15_sym_taps_f64(HB15_DN_ODD_TAPS_OUTER);
const _: () = assert!(HB15_HIST_LEN == 7 && HB15_ODD_DELAY_LEN == 4);

/// Stateful `1x -> 2x` stereo `15`-tap linear-phase `HbFir15` upsampler (`eval_hb15_upsample_stereo`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Os2xUpsampler {
    hist: [[f64; 2]; HB15_HIST_LEN],
}

impl Os2xUpsampler {
    #[inline]
    pub(super) fn new() -> Self {
        Self {
            hist: [[0.0; 2]; HB15_HIST_LEN],
        }
    }

    #[inline]
    pub(super) fn step(&mut self, x_l: f64, x_r: f64) -> ([f64; 2], [f64; 2]) {
        let t = HB15_ODD_TAPS_OUTER.map(f64::from);
        let s0_l = t[0] * (x_l + self.hist[6][0])
            + t[1] * (self.hist[0][0] + self.hist[5][0])
            + t[2] * (self.hist[1][0] + self.hist[4][0])
            + t[3] * (self.hist[2][0] + self.hist[3][0]);
        let s0_r = t[0] * (x_r + self.hist[6][1])
            + t[1] * (self.hist[0][1] + self.hist[5][1])
            + t[2] * (self.hist[1][1] + self.hist[4][1])
            + t[3] * (self.hist[2][1] + self.hist[3][1]);
        let sub1 = self.hist[2];
        for idx in (1..HB15_HIST_LEN).rev() {
            self.hist[idx] = self.hist[idx - 1];
        }
        self.hist[0] = [x_l, x_r];
        ([s0_l, s0_r], sub1)
    }
}

/// Stateful `2x -> 1x` 4-channel `15`-tap linear-phase `HbFir15` decimator
/// (`[pre_l, pre_r, tank_l, tank_r]`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Os2xDecimator {
    even_hist: [[f64; 4]; HB15_HIST_LEN],
    odd_delay: [[f64; 4]; HB15_ODD_DELAY_LEN],
}

impl Os2xDecimator {
    #[inline]
    pub(super) fn new() -> Self {
        Self {
            even_hist: [[0.0; 4]; HB15_HIST_LEN],
            odd_delay: [[0.0; 4]; HB15_ODD_DELAY_LEN],
        }
    }

    #[inline]
    pub(super) fn step(&mut self, sub0: [f64; 4], sub1: [f64; 4]) -> [f64; 4] {
        let d = HB15_DN_ODD_TAPS_OUTER.map(f64::from);
        let odd_delayed = self.odd_delay[HB15_ODD_DELAY_LEN - 1];
        let out = core::array::from_fn(|k| {
            0.5 * odd_delayed[k]
                + d[0] * (sub0[k] + self.even_hist[6][k])
                + d[1] * (self.even_hist[0][k] + self.even_hist[5][k])
                + d[2] * (self.even_hist[1][k] + self.even_hist[4][k])
                + d[3] * (self.even_hist[2][k] + self.even_hist[3][k])
        });
        for idx in (1..HB15_HIST_LEN).rev() {
            self.even_hist[idx] = self.even_hist[idx - 1];
        }
        self.even_hist[0] = sub0;
        for idx in (1..HB15_ODD_DELAY_LEN).rev() {
            self.odd_delay[idx] = self.odd_delay[idx - 1];
        }
        self.odd_delay[0] = sub1;
        out
    }
}

/// Exact reverse-time carry state pulling back `1x` readout/decimation sensitivities through
/// `HbFir15` `Os2xDecimator` -> `sub{1,0}` and `HbFir15` `Os2xUpsampler` -> `1x` `Op-N[Pre]`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Os2xReverseState {
    dec_even_carry: [[f64; 4]; HB15_HIST_LEN],
    dec_odd_carry: [[f64; 4]; HB15_ODD_DELAY_LEN],
    up_carry: [[f64; 2]; HB15_HIST_LEN],
}

impl Os2xReverseState {
    #[inline]
    pub(super) fn new() -> Self {
        Self {
            dec_even_carry: [[0.0; 4]; HB15_HIST_LEN],
            dec_odd_carry: [[0.0; 4]; HB15_ODD_DELAY_LEN],
            up_carry: [[0.0; 2]; HB15_HIST_LEN],
        }
    }

    /// Maps `1x` `[g_pre_l, g_pre_r, g_tank_l, g_tank_r]` to `(g_sub1, g_sub0)` at `2x`.
    #[inline]
    pub(super) fn split_decimator(&mut self, g_1x: [f64; 4]) -> ([f64; 4], [f64; 4]) {
        let g_sub0 =
            core::array::from_fn(|ch| HB15_DN_TAPS_F64[0] * g_1x[ch] + self.dec_even_carry[0][ch]);
        let g_sub1 = self.dec_odd_carry[0];
        for i in 0..(HB15_HIST_LEN - 1) {
            self.dec_even_carry[i] = self.dec_even_carry[i + 1];
        }
        self.dec_even_carry[HB15_HIST_LEN - 1] = [0.0; 4];
        for (k, &dk) in HB15_DN_TAPS_F64.iter().enumerate().skip(1) {
            for ch in 0..4 {
                self.dec_even_carry[k - 1][ch] += dk * g_1x[ch];
            }
        }
        for i in 0..(HB15_ODD_DELAY_LEN - 1) {
            self.dec_odd_carry[i] = self.dec_odd_carry[i + 1];
        }
        self.dec_odd_carry[HB15_ODD_DELAY_LEN - 1] = core::array::from_fn(|ch| 0.5 * g_1x[ch]);
        (g_sub1, g_sub0)
    }

    /// Maps `2x` core-input sensitivities `(g_sub0, g_sub1)` back into `1x` `[g_ux_l, g_ux_r]`.
    #[inline]
    pub(super) fn pullback_upsampler(&mut self, g_sub0: [f64; 2], g_sub1: [f64; 2]) -> [f64; 2] {
        let out = core::array::from_fn(|c| HB15_UP_TAPS_F64[0] * g_sub0[c] + self.up_carry[0][c]);
        for i in 0..(HB15_HIST_LEN - 1) {
            self.up_carry[i] = self.up_carry[i + 1];
        }
        self.up_carry[HB15_HIST_LEN - 1] = [0.0; 2];
        for (k, &wk) in HB15_UP_TAPS_F64.iter().enumerate().skip(1) {
            for c in 0..2 {
                self.up_carry[k - 1][c] += wk * g_sub0[c];
            }
        }
        for c in 0..2 {
            self.up_carry[2][c] += g_sub1[c];
        }
        out
    }
}
