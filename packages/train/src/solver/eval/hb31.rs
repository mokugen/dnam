//! Direct `HB31_LIVE` `2x` stereo/mono half-band FIR upsampler, `DECIM47_LIVE` `2x -> 1x`
//! downsampler, and `SHARP3` `1x` post-core sharpener (`f64` forward + exact FIR-transpose reverse
//! BPTT with chunk-boundary state carry; `ADR-0030`, `ref[arch.bounce.oversampling]`).

use dnam_kernels::{
    DECIM47_CENTER_TAPS, DECIM47_EVEN_PAIR_COUNT, DECIM47_EVEN_PAIRS_OUTER, DECIM47_HIST_LEN,
    DECIM47_ODD_CENTER_IDX, DECIM47_ODD_PAIR_COUNT, DECIM47_ODD_PAIRS_OUTER, DECIM47_TABLE_COUNT,
    HB31_HIST_LEN, HB31_ODD_TAP_COUNT, HB31_ODD_TAPS_OUTER, SHARP3_ALPHA_TABLES,
    SHARP3_TABLE_COUNT, SONA_V5_BYPASS_1X_PDC, SONA_V5_LIVE_2X_PDC,
};

/// Exact `1x` host-frame PDC latency for `Live 2x` (`HB31_LIVE` up `7.5` + `DECIM47_LIVE` down
/// `11.5` + `1` strip ADAA = `20`).
pub const CORE_PDC_LIVE_2X: usize = SONA_V5_LIVE_2X_PDC;
/// Exact `1x` host-frame PDC latency for `1x` core execution (`4` half-sample ADAA cells `2` +
/// `SHARP3` `1` = `3`).
pub const CORE_PDC_BYPASS_1X: usize = SONA_V5_BYPASS_1X_PDC;

/// `f64` `HB31_LIVE` `1x -> 2x` stereo upsampler state matching `dnam_kernels::HbFir31UpsamplerStereo`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hb31UpStateF64 {
    /// Past `15` `1x` stereo frames `[x[n-1], ..., x[n-15]]`.
    pub hist: [[f64; 2]; HB31_HIST_LEN],
}

impl Default for Hb31UpStateF64 {
    fn default() -> Self {
        Self {
            hist: [[0.0; 2]; HB31_HIST_LEN],
        }
    }
}

impl Hb31UpStateF64 {
    /// Steps one `1x` stereo frame `[L, R]` into two chronological `2x` stereo frames `[sub0, sub1]`.
    #[inline]
    pub fn step_stereo(&mut self, x: [f64; 2]) -> [[f64; 2]; 2] {
        let t0 = f64::from(HB31_ODD_TAPS_OUTER[0]);
        let mut s0_l = t0 * (x[0] + self.hist[HB31_HIST_LEN - 1][0]);
        let mut s0_r = t0 * (x[1] + self.hist[HB31_HIST_LEN - 1][1]);
        for k in 1..HB31_ODD_TAP_COUNT {
            let tk = f64::from(HB31_ODD_TAPS_OUTER[k]);
            let a = self.hist[k - 1];
            let b = self.hist[HB31_HIST_LEN - 1 - k];
            s0_l += tk * (a[0] + b[0]);
            s0_r += tk * (a[1] + b[1]);
        }
        let s1 = self.hist[HB31_ODD_TAP_COUNT - 2];
        for i in (1..HB31_HIST_LEN).rev() {
            self.hist[i] = self.hist[i - 1];
        }
        self.hist[0] = x;
        [[s0_l, s0_r], s1]
    }

    /// Exact reverse-mode step matching [`Self::step_stereo`], updating `adj_hist` in-place.
    #[inline]
    pub fn step_stereo_adj(
        adj_hist: &mut [[f64; 2]; HB31_HIST_LEN],
        adj_sub0: [f64; 2],
        adj_sub1: [f64; 2],
    ) -> [f64; 2] {
        let t0 = f64::from(HB31_ODD_TAPS_OUTER[0]);
        let adj_x = [
            adj_hist[0][0] + t0 * adj_sub0[0],
            adj_hist[0][1] + t0 * adj_sub0[1],
        ];
        for i in 0..(HB31_HIST_LEN - 1) {
            adj_hist[i] = adj_hist[i + 1];
        }
        adj_hist[HB31_HIST_LEN - 1] = [t0 * adj_sub0[0], t0 * adj_sub0[1]];
        for k in 1..HB31_ODD_TAP_COUNT {
            let tk = f64::from(HB31_ODD_TAPS_OUTER[k]);
            let ia = k - 1;
            let ib = HB31_HIST_LEN - 1 - k;
            adj_hist[ia][0] += tk * adj_sub0[0];
            adj_hist[ia][1] += tk * adj_sub0[1];
            adj_hist[ib][0] += tk * adj_sub0[0];
            adj_hist[ib][1] += tk * adj_sub0[1];
        }
        let s1_idx = HB31_ODD_TAP_COUNT - 2;
        adj_hist[s1_idx][0] += adj_sub1[0];
        adj_hist[s1_idx][1] += adj_sub1[1];
        adj_x
    }
}

/// `f64` `DECIM47_LIVE` `2x -> 1x` stereo downsampler state matching `dnam_kernels::Decim47Downsampler2Ch`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hb31DownStateF64 {
    /// Past `23` even-phase `2x` stereo frames.
    pub even_hist: [[f64; 2]; DECIM47_HIST_LEN],
    /// Past `23` odd-phase `2x` stereo frames.
    pub odd_delay: [[f64; 2]; DECIM47_HIST_LEN],
}

impl Default for Hb31DownStateF64 {
    fn default() -> Self {
        Self {
            even_hist: [[0.0; 2]; DECIM47_HIST_LEN],
            odd_delay: [[0.0; 2]; DECIM47_HIST_LEN],
        }
    }
}

impl Hb31DownStateF64 {
    /// Decimates two chronological `2x` stereo frames `(sub0, sub1)` into one `1x` stereo frame
    /// using rate-bracketed `DECIM47_LIVE` table `table_idx in 0..3` (`0 = 44.1k`, `1 = 48k`, `2 = >=88.2k`).
    #[inline]
    pub fn step_stereo_with_table(
        &mut self,
        sub0: [f64; 2],
        sub1: [f64; 2],
        table_idx: usize,
    ) -> [f64; 2] {
        let idx = table_idx.min(DECIM47_TABLE_COUNT - 1);
        let h0 = f64::from(DECIM47_CENTER_TAPS[idx]);
        let odd_t = &DECIM47_ODD_PAIRS_OUTER[idx];
        let even_t = &DECIM47_EVEN_PAIRS_OUTER[idx];
        let d0 = f64::from(odd_t[0]);
        let odd_c = self.odd_delay[DECIM47_ODD_CENTER_IDX];
        let mut out_l = h0 * odd_c[0] + d0 * (sub0[0] + self.even_hist[DECIM47_HIST_LEN - 1][0]);
        let mut out_r = h0 * odd_c[1] + d0 * (sub0[1] + self.even_hist[DECIM47_HIST_LEN - 1][1]);
        for k in 1..DECIM47_ODD_PAIR_COUNT {
            let dk = f64::from(odd_t[k]);
            let a = self.even_hist[k - 1];
            let b = self.even_hist[DECIM47_HIST_LEN - 1 - k];
            out_l += dk * (a[0] + b[0]);
            out_r += dk * (a[1] + b[1]);
        }
        for j in 0..DECIM47_EVEN_PAIR_COUNT {
            let ej = f64::from(even_t[j]);
            let a = self.odd_delay[j];
            let b = self.odd_delay[DECIM47_HIST_LEN - 1 - j];
            out_l += ej * (a[0] + b[0]);
            out_r += ej * (a[1] + b[1]);
        }
        for i in (1..DECIM47_HIST_LEN).rev() {
            self.even_hist[i] = self.even_hist[i - 1];
            self.odd_delay[i] = self.odd_delay[i - 1];
        }
        self.even_hist[0] = sub0;
        self.odd_delay[0] = sub1;
        [out_l, out_r]
    }

    /// Decimates two chronological `2x` stereo frames using the nominal `48 kHz` table (`1`).
    #[inline]
    pub fn step_stereo(&mut self, sub0: [f64; 2], sub1: [f64; 2]) -> [f64; 2] {
        self.step_stereo_with_table(sub0, sub1, 1)
    }

    /// Exact reverse-mode step matching [`Self::step_stereo_with_table`], updating `adj` in-place.
    #[inline]
    pub fn step_stereo_adj_with_table(
        adj: &mut Self,
        adj_out: [f64; 2],
        table_idx: usize,
    ) -> ([f64; 2], [f64; 2]) {
        let idx = table_idx.min(DECIM47_TABLE_COUNT - 1);
        let h0 = f64::from(DECIM47_CENTER_TAPS[idx]);
        let odd_t = &DECIM47_ODD_PAIRS_OUTER[idx];
        let even_t = &DECIM47_EVEN_PAIRS_OUTER[idx];
        let d0 = f64::from(odd_t[0]);
        let adj_sub0 = [
            adj.even_hist[0][0] + d0 * adj_out[0],
            adj.even_hist[0][1] + d0 * adj_out[1],
        ];
        let adj_sub1 = adj.odd_delay[0];

        for i in 0..(DECIM47_HIST_LEN - 1) {
            adj.even_hist[i] = adj.even_hist[i + 1];
            adj.odd_delay[i] = adj.odd_delay[i + 1];
        }
        adj.even_hist[DECIM47_HIST_LEN - 1] = [d0 * adj_out[0], d0 * adj_out[1]];
        adj.odd_delay[DECIM47_HIST_LEN - 1] = [0.0, 0.0];
        for k in 1..DECIM47_ODD_PAIR_COUNT {
            let dk = f64::from(odd_t[k]);
            let ia = k - 1;
            let ib = DECIM47_HIST_LEN - 1 - k;
            adj.even_hist[ia][0] += dk * adj_out[0];
            adj.even_hist[ia][1] += dk * adj_out[1];
            adj.even_hist[ib][0] += dk * adj_out[0];
            adj.even_hist[ib][1] += dk * adj_out[1];
        }
        adj.odd_delay[DECIM47_ODD_CENTER_IDX][0] += h0 * adj_out[0];
        adj.odd_delay[DECIM47_ODD_CENTER_IDX][1] += h0 * adj_out[1];
        for j in 0..DECIM47_EVEN_PAIR_COUNT {
            let ej = f64::from(even_t[j]);
            let ia = j;
            let ib = DECIM47_HIST_LEN - 1 - j;
            adj.odd_delay[ia][0] += ej * adj_out[0];
            adj.odd_delay[ia][1] += ej * adj_out[1];
            adj.odd_delay[ib][0] += ej * adj_out[0];
            adj.odd_delay[ib][1] += ej * adj_out[1];
        }
        (adj_sub0, adj_sub1)
    }

    /// Exact reverse-mode step matching [`Self::step_stereo`] (`48 kHz` table `1`).
    #[inline]
    pub fn step_stereo_adj(adj: &mut Self, adj_out: [f64; 2]) -> ([f64; 2], [f64; 2]) {
        Self::step_stereo_adj_with_table(adj, adj_out, 1)
    }
}

/// `f64` `SHARP3` 3-tap symmetric post-core sharpener (`[-a, 1 + 2a, -a]`) matching
/// `dnam_kernels::Sharpener3Stereo` on `m_core == 1` core paths.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sharp3StateF64 {
    /// Previous two stereo frames `[x[n-1], x[n-2]]`.
    pub hist: [[f64; 2]; 2],
}

impl Sharp3StateF64 {
    /// Steps one stereo frame through `SHARP3` table `table_idx in 0..2`.
    #[inline]
    pub fn step_stereo(&mut self, x: [f64; 2], table_idx: usize) -> [f64; 2] {
        let a = f64::from(SHARP3_ALPHA_TABLES[table_idx.min(SHARP3_TABLE_COUNT - 1)]);
        let c = 1.0 + 2.0 * a;
        let d0 = self.hist[0];
        let d1 = self.hist[1];
        self.hist[1] = d0;
        self.hist[0] = x;
        [
            c * d0[0] - a * (x[0] + d1[0]),
            c * d0[1] - a * (x[1] + d1[1]),
        ]
    }

    /// Exact reverse-mode step matching [`Self::step_stereo`].
    #[inline]
    pub fn step_stereo_adj(adj: &mut Self, adj_out: [f64; 2], table_idx: usize) -> [f64; 2] {
        let a = f64::from(SHARP3_ALPHA_TABLES[table_idx.min(SHARP3_TABLE_COUNT - 1)]);
        let c = 1.0 + 2.0 * a;
        let adj_x = [
            adj.hist[0][0] - a * adj_out[0],
            adj.hist[0][1] - a * adj_out[1],
        ];
        let next_d0 = [
            c * adj_out[0] + adj.hist[1][0],
            c * adj_out[1] + adj.hist[1][1],
        ];
        let next_d1 = [-a * adj_out[0], -a * adj_out[1]];
        adj.hist[0] = next_d0;
        adj.hist[1] = next_d1;
        adj_x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hb31_live_up_down_exact_transpose_and_chunk_boundary() {
        let n = 96_usize;
        let x: Vec<[f64; 2]> = (0..n)
            .map(|t| [((t as f64) * 0.13).sin(), -0.7 * ((t as f64) * 0.19).cos()])
            .collect();
        let w: Vec<[f64; 2]> = (0..n)
            .map(|t| [((t as f64) * 0.07).cos(), ((t as f64) * 0.11).sin()])
            .collect();

        // Forward: 1x -> HB31 up -> HB31 down -> 1x
        let mut up = Hb31UpStateF64::default();
        let mut dn = Hb31DownStateF64::default();
        let mut y = vec![[0.0; 2]; n];
        for t in 0..n {
            let s = up.step_stereo(x[t]);
            y[t] = dn.step_stereo(s[0], s[1]);
        }

        // Reverse BPTT across split boundary
        let mut adj_dn = Hb31DownStateF64::default();
        let mut adj_up = [[0.0_f64; 2]; HB31_HIST_LEN];
        let mut adj_x = vec![[0.0; 2]; n];
        for t in (0..n).rev() {
            let (as0, as1) = Hb31DownStateF64::step_stereo_adj(&mut adj_dn, w[t]);
            adj_x[t] = Hb31UpStateF64::step_stereo_adj(&mut adj_up, as0, as1);
        }

        let lhs: f64 = (0..n).map(|t| y[t][0] * w[t][0] + y[t][1] * w[t][1]).sum();
        let rhs: f64 = (0..n)
            .map(|t| x[t][0] * adj_x[t][0] + x[t][1] * adj_x[t][1])
            .sum();
        assert!(
            (lhs - rhs).abs() < 1.0e-13,
            "HB31 transpose mismatch: lhs={lhs} rhs={rhs}"
        );

        for tbl in 0..3 {
            let mut up_t = Hb31UpStateF64::default();
            let mut dn_t = Hb31DownStateF64::default();
            let mut y_t = vec![[0.0; 2]; n];
            for t in 0..n {
                let s = up_t.step_stereo(x[t]);
                y_t[t] = dn_t.step_stereo_with_table(s[0], s[1], tbl);
            }
            let mut adj_dn_t = Hb31DownStateF64::default();
            let mut adj_up_t = [[0.0_f64; 2]; HB31_HIST_LEN];
            let mut adj_x_t = vec![[0.0; 2]; n];
            for t in (0..n).rev() {
                let (as0, as1) =
                    Hb31DownStateF64::step_stereo_adj_with_table(&mut adj_dn_t, w[t], tbl);
                adj_x_t[t] = Hb31UpStateF64::step_stereo_adj(&mut adj_up_t, as0, as1);
            }
            let lhs_t: f64 = (0..n)
                .map(|t| y_t[t][0] * w[t][0] + y_t[t][1] * w[t][1])
                .sum();
            let rhs_t: f64 = (0..n)
                .map(|t| x[t][0] * adj_x_t[t][0] + x[t][1] * adj_x_t[t][1])
                .sum();
            assert!(
                (lhs_t - rhs_t).abs() < 1.0e-13,
                "DECIM47 tbl {tbl} transpose mismatch"
            );
        }

        for tbl in 0..2 {
            let mut sh = Sharp3StateF64::default();
            let mut y_s = vec![[0.0; 2]; n];
            for t in 0..n {
                y_s[t] = sh.step_stereo(x[t], tbl);
            }
            let mut adj_sh = Sharp3StateF64::default();
            let mut adj_x_s = vec![[0.0; 2]; n];
            for t in (0..n).rev() {
                adj_x_s[t] = Sharp3StateF64::step_stereo_adj(&mut adj_sh, w[t], tbl);
            }
            let lhs_s: f64 = (0..n)
                .map(|t| y_s[t][0] * w[t][0] + y_s[t][1] * w[t][1])
                .sum();
            let rhs_s: f64 = (0..n)
                .map(|t| x[t][0] * adj_x_s[t][0] + x[t][1] * adj_x_s[t][1])
                .sum();
            assert!(
                (lhs_s - rhs_s).abs() < 1.0e-13,
                "SHARP3 tbl {tbl} transpose mismatch"
            );
        }
    }
}
