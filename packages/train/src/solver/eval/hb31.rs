//! Direct `HB31_LIVE` `2x` stereo/mono half-band FIR upsampler & downsampler (`f64` forward +
//! exact FIR-transpose reverse BPTT with chunk-boundary state carry; zero `HB15` on the core path),
//! plus the gated `Node 1` mid-strip `tau_fb >= 64` feedback bridge forward & exact reverse BPTT
//! (`ADR-0030`, `ref[arch.bounce.oversampling]`, `ref[dsp.op-t.ring.declaration]`).

use dnam_kernels::{
    DECIM47_CENTER_TAPS, DECIM47_EVEN_PAIR_COUNT, DECIM47_EVEN_PAIRS_OUTER, DECIM47_HIST_LEN,
    DECIM47_ODD_CENTER_IDX, DECIM47_ODD_PAIR_COUNT, DECIM47_ODD_PAIRS_OUTER, DECIM47_TABLE_COUNT,
    HB15_DN_ODD_TAPS_OUTER, HB15_HIST_LEN, HB15_ODD_DELAY_LEN, HB15_ODD_TAPS_OUTER, HB31_HIST_LEN,
    HB31_ODD_TAP_COUNT, HB31_ODD_TAPS_OUTER, SHARP3_ALPHA_TABLES, SHARP3_TABLE_COUNT,
    SONA_V5_BYPASS_1X_PDC, SONA_V5_LIVE_2X_PDC,
};
use dnam_vm::graph::pooled_bus::{
    NODE1_MAX_FB_GAIN, NODE1_MIN_TAU_RING, NODE1_RING_CAP, NODE1_RING_MASK,
};

use crate::solver::model::StageTemporalRouteF64;

/// Exact `1x` host-frame PDC latency for `Live 2x` (`HB31_LIVE` up `7.5` + `DECIM47_LIVE` down
/// `11.5` + `1` strip ADAA = `20`).
pub const CORE_PDC_LIVE_2X: usize = SONA_V5_LIVE_2X_PDC;
/// Exact `1x` host-frame PDC latency for `1x` `352.8..384 kHz` (`4` half-sample ADAA cells `2` +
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
/// `dnam_kernels::Sharpener3Stereo` at `352.8..384 kHz`.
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

/// `f64` state for the gated `Node 1` mid-strip `tau_fb >= 64` feedback bridge (`HB15` `2x <-> 1x`
/// + `1,024`-sample Catmull-Rom delay ring + 1-frame causal `S_1` send latch).
#[derive(Clone, Debug, PartialEq)]
pub struct Node1BridgeStateF64 {
    /// Previous host frame's `m_core` Strip-0 `S_1` mean sends (`[sub0, sub1]`).
    pub prev_s1_send: [[f64; 2]; 2],
    /// `HB15` `2x -> 1x` downsampler even history.
    pub dn15_even: [[f64; 2]; HB15_HIST_LEN],
    /// `HB15` `2x -> 1x` downsampler odd delay.
    pub dn15_odd: [[f64; 2]; HB15_ODD_DELAY_LEN],
    /// `HB15` `1x -> 2x` upsampler history.
    pub up15_hist: [[f64; 2]; HB15_HIST_LEN],
    /// `1,024`-frame `1x` Left delay ring (heap-boxed to keep `SonaV5EvalState` small on stack).
    pub ring_l: Box<[f64; NODE1_RING_CAP]>,
    /// `1,024`-frame `1x` Right delay ring.
    pub ring_r: Box<[f64; NODE1_RING_CAP]>,
    /// Current ring write cursor.
    pub write_idx: usize,
}

impl Default for Node1BridgeStateF64 {
    fn default() -> Self {
        Self {
            prev_s1_send: [[0.0; 2]; 2],
            dn15_even: [[0.0; 2]; HB15_HIST_LEN],
            dn15_odd: [[0.0; 2]; HB15_ODD_DELAY_LEN],
            up15_hist: [[0.0; 2]; HB15_HIST_LEN],
            ring_l: Box::new([0.0; NODE1_RING_CAP]),
            ring_r: Box::new([0.0; NODE1_RING_CAP]),
            write_idx: 0,
        }
    }
}

/// Per-frame forward record for exact reverse BPTT of [`Node1BridgeStateF64`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Node1FrameRec {
    pub send_1x: [f64; 2],
    pub delayed: [f64; 2],
    pub write_idx: usize,
    pub tap_vals_l: [f64; 4],
    pub tap_vals_r: [f64; 4],
    pub write_open_l: bool,
    pub write_open_r: bool,
}

/// Resolved `Node 1` parameters for one evaluation run.
#[derive(Clone, Copy, Debug)]
pub struct Node1BridgeParamsF64 {
    /// Whether `Node 1` mid-strip feedback is active (`tau_fb >= 64` and non-zero send/return).
    pub active: bool,
    /// Core oversampling factor (`1` or `2`).
    pub m_core: usize,
    /// Ring delay in host `1x` frames after bridge latency subtraction.
    pub tau_ring: f64,
    /// Whether `tau_ring` lies strictly inside clamping bounds for differentiation.
    pub tau_open: bool,
    /// `Node 1` send gains `[L, R]`.
    pub send_lr: [f64; 2],
    /// `Node 1` return gains `[L, R]`.
    pub ret_lr: [f64; 2],
    /// `Node 1` feedback loop gain.
    pub fb_gain: f64,
    /// Host sample-rate ratio `host_rate_hz / 48_000.0`.
    pub scale_48k: f64,
}

impl Node1BridgeParamsF64 {
    /// Resolves `Node 1` bridge parameters from [`StageTemporalRouteF64`].
    #[must_use]
    pub fn from_route(route: &StageTemporalRouteF64, host_rate_hz: f64, m_core: usize) -> Self {
        let send_lr = [
            route.node1_send_lr[0].clamp(-4.0, 4.0),
            route.node1_send_lr[1].clamp(-4.0, 4.0),
        ];
        let ret_lr = [
            route.node1_ret_lr[0].clamp(-4.0, 4.0),
            route.node1_ret_lr[1].clamp(-4.0, 4.0),
        ];
        let fb_gain = route
            .node1_fb_gain
            .clamp(-f64::from(NODE1_MAX_FB_GAIN), f64::from(NODE1_MAX_FB_GAIN));
        let has_gain =
            (send_lr[0] != 0.0 || send_lr[1] != 0.0) && (ret_lr[0] != 0.0 || ret_lr[1] != 0.0);
        let scale_48k = host_rate_hz / 48_000.0;
        let d_bridge = if m_core == 2 { 7.0 } else { 0.0 };
        let raw_ring = route.node1_tau_fb_48k * scale_48k - d_bridge;
        let min_r = f64::from(NODE1_MIN_TAU_RING);
        let max_r = (NODE1_RING_CAP - 4) as f64;
        let tau_ring = if route.node1_tau_fb_48k >= 64.0 {
            raw_ring.clamp(min_r, max_r)
        } else {
            0.0
        };
        let active = has_gain && tau_ring >= min_r;
        let tau_open = active && raw_ring > min_r && raw_ring < max_r;
        Self {
            active,
            m_core,
            tau_ring,
            tau_open,
            send_lr,
            ret_lr,
            fb_gain,
            scale_48k,
        }
    }
}

#[inline]
fn catmull_rom_weights_and_derivs(t: f64) -> ([f64; 4], [f64; 4]) {
    let t2 = t * t;
    let t3 = t2 * t;
    let w = [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ];
    let dw = [
        -0.5 + 2.0 * t - 1.5 * t2,
        -5.0 * t + 4.5 * t2,
        0.5 + 4.0 * t - 4.5 * t2,
        -t + 1.5 * t2,
    ];
    (w, dw)
}

#[inline]
fn hb15_dn_step(
    even: &mut [[f64; 2]; HB15_HIST_LEN],
    odd: &mut [[f64; 2]; HB15_ODD_DELAY_LEN],
    s0: [f64; 2],
    s1: [f64; 2],
) -> [f64; 2] {
    let d = HB15_DN_ODD_TAPS_OUTER.map(f64::from);
    let od = odd[HB15_ODD_DELAY_LEN - 1];
    let out_l = 0.5 * od[0]
        + d[0] * (s0[0] + even[6][0])
        + d[1] * (even[0][0] + even[5][0])
        + d[2] * (even[1][0] + even[4][0])
        + d[3] * (even[2][0] + even[3][0]);
    let out_r = 0.5 * od[1]
        + d[0] * (s0[1] + even[6][1])
        + d[1] * (even[0][1] + even[5][1])
        + d[2] * (even[1][1] + even[4][1])
        + d[3] * (even[2][1] + even[3][1]);
    for i in (1..HB15_HIST_LEN).rev() {
        even[i] = even[i - 1];
    }
    even[0] = s0;
    for j in (1..HB15_ODD_DELAY_LEN).rev() {
        odd[j] = odd[j - 1];
    }
    odd[0] = s1;
    [out_l, out_r]
}

#[inline]
fn hb15_dn_adj(
    even: &mut [[f64; 2]; HB15_HIST_LEN],
    odd: &mut [[f64; 2]; HB15_ODD_DELAY_LEN],
    adj_out: [f64; 2],
) -> ([f64; 2], [f64; 2]) {
    let d = HB15_DN_ODD_TAPS_OUTER.map(f64::from);
    let adj_s0 = [
        even[0][0] + d[0] * adj_out[0],
        even[0][1] + d[0] * adj_out[1],
    ];
    let adj_s1 = odd[0];
    for i in 0..(HB15_HIST_LEN - 1) {
        even[i] = even[i + 1];
    }
    even[6] = [d[0] * adj_out[0], d[0] * adj_out[1]];
    for (k, &dk) in d.iter().enumerate().skip(1) {
        let ia = k - 1;
        let ib = 6 - k;
        even[ia][0] += dk * adj_out[0];
        even[ia][1] += dk * adj_out[1];
        even[ib][0] += dk * adj_out[0];
        even[ib][1] += dk * adj_out[1];
    }
    for j in 0..(HB15_ODD_DELAY_LEN - 1) {
        odd[j] = odd[j + 1];
    }
    odd[HB15_ODD_DELAY_LEN - 1] = [0.5 * adj_out[0], 0.5 * adj_out[1]];
    (adj_s0, adj_s1)
}

#[inline]
fn hb15_up_step(hist: &mut [[f64; 2]; HB15_HIST_LEN], x: [f64; 2]) -> [[f64; 2]; 2] {
    let t = HB15_ODD_TAPS_OUTER.map(f64::from);
    let s0_l = t[0] * (x[0] + hist[6][0])
        + t[1] * (hist[0][0] + hist[5][0])
        + t[2] * (hist[1][0] + hist[4][0])
        + t[3] * (hist[2][0] + hist[3][0]);
    let s0_r = t[0] * (x[1] + hist[6][1])
        + t[1] * (hist[0][1] + hist[5][1])
        + t[2] * (hist[1][1] + hist[4][1])
        + t[3] * (hist[2][1] + hist[3][1]);
    let s1 = hist[2];
    for i in (1..HB15_HIST_LEN).rev() {
        hist[i] = hist[i - 1];
    }
    hist[0] = x;
    [[s0_l, s0_r], s1]
}

#[inline]
fn hb15_up_adj(
    hist: &mut [[f64; 2]; HB15_HIST_LEN],
    adj_s0: [f64; 2],
    adj_s1: [f64; 2],
) -> [f64; 2] {
    let t = HB15_ODD_TAPS_OUTER.map(f64::from);
    let adj_x = [hist[0][0] + t[0] * adj_s0[0], hist[0][1] + t[0] * adj_s0[1]];
    for i in 0..(HB15_HIST_LEN - 1) {
        hist[i] = hist[i + 1];
    }
    hist[6] = [t[0] * adj_s0[0], t[0] * adj_s0[1]];
    for (k, &tk) in t.iter().enumerate().skip(1) {
        let ia = k - 1;
        let ib = 6 - k;
        hist[ia][0] += tk * adj_s0[0];
        hist[ia][1] += tk * adj_s0[1];
        hist[ib][0] += tk * adj_s0[0];
        hist[ib][1] += tk * adj_s0[1];
    }
    hist[2][0] += adj_s1[0];
    hist[2][1] += adj_s1[1];
    adj_x
}

/// Mutable gradient targets for [`Node1BridgeStateF64::exchange_host_frame_adj`].
pub(crate) struct Node1BridgeGradsMut<'a> {
    pub d_send_lr: &'a mut [f64; 2],
    pub d_ret_lr: &'a mut [f64; 2],
    pub d_fb_gain: &'a mut f64,
    pub d_tau_fb_48k: &'a mut f64,
}

impl Node1BridgeStateF64 {
    /// Exchanges one host frame across the `Node 1` bridge, returning `m_core` return samples
    /// (`[sub0, sub1]`) and recording the forward trace for exact reverse BPTT.
    #[inline]
    pub(crate) fn exchange_host_frame(
        &mut self,
        params: &Node1BridgeParamsF64,
    ) -> ([[f64; 2]; 2], Node1FrameRec) {
        if !params.active {
            return ([[0.0; 2]; 2], Node1FrameRec::default());
        }
        let send_1x = if params.m_core == 2 {
            hb15_dn_step(
                &mut self.dn15_even,
                &mut self.dn15_odd,
                self.prev_s1_send[0],
                self.prev_s1_send[1],
            )
        } else {
            self.prev_s1_send[0]
        };

        let d_int = params.tau_ring.floor() as usize;
        let frac = params.tau_ring - (d_int as f64);
        let (w, _) = catmull_rom_weights_and_derivs(frac);
        let wi = self.write_idx;
        let idxs = [
            wi.wrapping_add(1).wrapping_sub(d_int) & NODE1_RING_MASK,
            wi.wrapping_sub(d_int) & NODE1_RING_MASK,
            wi.wrapping_sub(d_int + 1) & NODE1_RING_MASK,
            wi.wrapping_sub(d_int + 2) & NODE1_RING_MASK,
        ];
        let tap_vals_l = idxs.map(|i| self.ring_l[i]);
        let tap_vals_r = idxs.map(|i| self.ring_r[i]);
        let delayed_l = w[0] * tap_vals_l[0]
            + w[1] * tap_vals_l[1]
            + w[2] * tap_vals_l[2]
            + w[3] * tap_vals_l[3];
        let delayed_r = w[0] * tap_vals_r[0]
            + w[1] * tap_vals_r[1]
            + w[2] * tap_vals_r[2]
            + w[3] * tap_vals_r[3];
        let raw_wl = send_1x[0] * params.send_lr[0] + params.fb_gain * delayed_l;
        let raw_wr = send_1x[1] * params.send_lr[1] + params.fb_gain * delayed_r;
        let write_open_l = raw_wl.abs() < 1.0e6;
        let write_open_r = raw_wr.abs() < 1.0e6;
        self.ring_l[wi & NODE1_RING_MASK] = raw_wl.clamp(-1.0e6, 1.0e6);
        self.ring_r[wi & NODE1_RING_MASK] = raw_wr.clamp(-1.0e6, 1.0e6);
        self.write_idx = wi.wrapping_add(1);

        let ret_1x = [delayed_l * params.ret_lr[0], delayed_r * params.ret_lr[1]];
        let ret_core = if params.m_core == 2 {
            hb15_up_step(&mut self.up15_hist, ret_1x)
        } else {
            [ret_1x, [0.0; 2]]
        };
        (
            ret_core,
            Node1FrameRec {
                send_1x,
                delayed: [delayed_l, delayed_r],
                write_idx: wi,
                tap_vals_l,
                tap_vals_r,
                write_open_l,
                write_open_r,
            },
        )
    }

    /// Exact reverse-mode step matching [`Self::exchange_host_frame`], returning `adj_prev_s1_send`
    /// (`[[f64; 2]; 2]`) and accumulating `Node 1` parameter gradients into `grads`.
    #[inline]
    pub(crate) fn exchange_host_frame_adj(
        adj_state: &mut Self,
        params: &Node1BridgeParamsF64,
        rec: &Node1FrameRec,
        adj_ret_core: [[f64; 2]; 2],
        grads: &mut Node1BridgeGradsMut<'_>,
    ) -> [[f64; 2]; 2] {
        if !params.active {
            return [[0.0; 2]; 2];
        }
        let adj_ret_1x = if params.m_core == 2 {
            hb15_up_adj(&mut adj_state.up15_hist, adj_ret_core[0], adj_ret_core[1])
        } else {
            adj_ret_core[0]
        };

        grads.d_ret_lr[0] += adj_ret_1x[0] * rec.delayed[0];
        grads.d_ret_lr[1] += adj_ret_1x[1] * rec.delayed[1];
        let mut adj_del_l = adj_ret_1x[0] * params.ret_lr[0];
        let mut adj_del_r = adj_ret_1x[1] * params.ret_lr[1];

        let wi = rec.write_idx;
        let w_slot = wi & NODE1_RING_MASK;
        let adj_write_l = core::mem::take(&mut adj_state.ring_l[w_slot]);
        let adj_write_r = core::mem::take(&mut adj_state.ring_r[w_slot]);
        let adj_raw_wl = if rec.write_open_l { adj_write_l } else { 0.0 };
        let adj_raw_wr = if rec.write_open_r { adj_write_r } else { 0.0 };

        grads.d_send_lr[0] += adj_raw_wl * rec.send_1x[0];
        grads.d_send_lr[1] += adj_raw_wr * rec.send_1x[1];
        *grads.d_fb_gain += adj_raw_wl * rec.delayed[0] + adj_raw_wr * rec.delayed[1];
        adj_del_l += adj_raw_wl * params.fb_gain;
        adj_del_r += adj_raw_wr * params.fb_gain;
        let adj_send_1x = [
            adj_raw_wl * params.send_lr[0],
            adj_raw_wr * params.send_lr[1],
        ];

        let d_int = params.tau_ring.floor() as usize;
        let frac = params.tau_ring - (d_int as f64);
        let (w, dw) = catmull_rom_weights_and_derivs(frac);
        let idxs = [
            wi.wrapping_add(1).wrapping_sub(d_int) & NODE1_RING_MASK,
            wi.wrapping_sub(d_int) & NODE1_RING_MASK,
            wi.wrapping_sub(d_int + 1) & NODE1_RING_MASK,
            wi.wrapping_sub(d_int + 2) & NODE1_RING_MASK,
        ];
        if params.tau_open {
            let d_dl_dt = dw[0] * rec.tap_vals_l[0]
                + dw[1] * rec.tap_vals_l[1]
                + dw[2] * rec.tap_vals_l[2]
                + dw[3] * rec.tap_vals_l[3];
            let d_dr_dt = dw[0] * rec.tap_vals_r[0]
                + dw[1] * rec.tap_vals_r[1]
                + dw[2] * rec.tap_vals_r[2]
                + dw[3] * rec.tap_vals_r[3];
            *grads.d_tau_fb_48k += (adj_del_l * d_dl_dt + adj_del_r * d_dr_dt) * params.scale_48k;
        }
        for k in 0..4 {
            adj_state.ring_l[idxs[k]] += adj_del_l * w[k];
            adj_state.ring_r[idxs[k]] += adj_del_r * w[k];
        }

        if params.m_core == 2 {
            let (as0, as1) = hb15_dn_adj(
                &mut adj_state.dn15_even,
                &mut adj_state.dn15_odd,
                adj_send_1x,
            );
            [as0, as1]
        } else {
            [adj_send_1x, [0.0; 2]]
        }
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

        // Reverse BPTT across split boundary (chunks of 32 frames)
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
