//! Gated cold `Node 1` mid-strip pooled `T` crossing (`tau_fb >= 64` host frames between
//! `Cell 1` `S_1` and `Cell 2` `L_2`) with cold `2Ch` half-band `m_core <-> 1x` resampling,
//! load-time `tau_ring = tau_phys * f_host - D_node1 >= 53` lag subtraction, and strictly `0`
//! cycles when `node1_gain == 0` (`ADR-0030`, `ref[dsp.op-t.ring.declaration]`).
//!
//! Strictly `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`.

#![forbid(unsafe_code)]

use dnam_kernels::{
    HB15_DELAY_SAMPLES_1X, HbFir15Downsampler2Ch, HbFir15UpsamplerStereo, HbFir23Downsampler2Ch,
    HbFir23UpsamplerStereo, canonicalize_zero_f32_bits, fp16_to_f32, read_catmull_rom_f32,
};

use crate::bin::{NODE1_MIN_TAU_FB_48K, StageTemporalNodeRouteWire};
use crate::math::clamp_finite_f32;

/// Power-of-two `1x` host-rate feedback ring capacity for `Node 1` (`1,024` frames = `8 KiB` cold).
pub const NODE1_RING_CAP: usize = 1_024;
/// Bitmask for [`NODE1_RING_CAP`] (`1,023`).
pub const NODE1_RING_MASK: usize = NODE1_RING_CAP - 1;
/// Minimum admissible ring lag `tau_ring = tau_phys * f_host - D_node1 >= 53` (`64 - 11`).
pub const NODE1_MIN_TAU_RING: f32 = 53.0;
/// Maximum `||G_loop|| < 1.0` passive feedback loop bound for `Node 1`.
pub const NODE1_MAX_FB_GAIN: f32 = 0.999;

const INV_48K_F64: f64 = 1.0 / 48_000.0;
/// Exact round-trip `2Ch` half-band bridge delay `D_node1` at `m_core == 2` (`HB15`: `7` frames).
pub const NODE1_BRIDGE_DELAY_2X: usize = HB15_DELAY_SAMPLES_1X;
/// Exact round-trip `2Ch` half-band bridge delay `D_node1` at `m_core == 4` (`HB15 + HB23`: `11` frames).
pub const NODE1_BRIDGE_DELAY_4X: usize = HB15_DELAY_SAMPLES_1X + 4;

const _: () = assert!(NODE1_RING_CAP.is_power_of_two());
const _: () = assert!(NODE1_BRIDGE_DELAY_2X == 7 && NODE1_BRIDGE_DELAY_4X == 11);
const _: () = assert!(NODE1_MIN_TAU_FB_48K - (NODE1_BRIDGE_DELAY_4X as f32) == NODE1_MIN_TAU_RING);

/// Returns exact `1x` host-frame bridge latency `D_node1` for `m_core in {1, 2, 4}`.
#[inline]
#[must_use]
pub const fn node1_bridge_delay_samples(m_core: usize) -> usize {
    match m_core {
        4 => NODE1_BRIDGE_DELAY_4X,
        2 => NODE1_BRIDGE_DELAY_2X,
        _ => 0,
    }
}

/// Computes cold load-time ring lag `tau_ring = tau_phys * f_host - D_node1` clamped cleanly into
/// `[NODE1_MIN_TAU_RING, NODE1_RING_CAP - 4]`.
#[inline]
#[must_use]
pub fn compute_node1_tau_ring(tau_fb_48k: f32, host_rate_hz: f64, m_core: usize) -> f32 {
    if !tau_fb_48k.is_finite() || tau_fb_48k < NODE1_MIN_TAU_FB_48K {
        return 0.0;
    }
    let fs = if host_rate_hz.is_finite() && host_rate_hz > 0.0 {
        host_rate_hz
    } else {
        48_000.0
    };
    let tau_host = f64::from(tau_fb_48k) * (fs * INV_48K_F64);
    let d_bridge = node1_bridge_delay_samples(m_core) as f64;
    let ring_lag = (tau_host - d_bridge) as f32;
    ring_lag.clamp(NODE1_MIN_TAU_RING, (NODE1_RING_CAP - 4) as f32)
}

/// Cold `Node 1` mid-strip pooled `T` feedback bridge (`SonaColdTail`; `0` hot L1D bytes and `0`
/// cycles whenever `active == false`).
#[derive(Clone, Debug, PartialEq)]
pub struct Node1MidStripBridgeCold {
    /// True iff `node1_tau_fb_48k >= 64` and at least one send/return gain is non-zero.
    pub active: bool,
    /// Active core oversampling multiplier (`1`, `2`, or `4`).
    pub m_core: usize,
    /// Load-time lag-compensated `1x` ring delay `tau_ring >= 53.0`.
    pub tau_ring: f32,
    /// Send gain `[L, R]` (`[-4.0, 4.0]`).
    pub send_lr: [f32; 2],
    /// Return gain `[L, R]` (`[-4.0, 4.0]`).
    pub ret_lr: [f32; 2],
    /// Contractive local feedback gain `|fb_gain| <= 0.999`.
    pub fb_gain: f32,
    /// `1x` host-rate Left delay ring (`4 KiB` cold).
    pub ring_l: [f32; NODE1_RING_CAP],
    /// `1x` host-rate Right delay ring (`4 KiB` cold).
    pub ring_r: [f32; NODE1_RING_CAP],
    /// Current `1x` write cursor.
    pub write_idx: usize,
    /// Stage-1 `2x -> 1x` cold downsampler.
    pub dn15: HbFir15Downsampler2Ch,
    /// Stage-1 `1x -> 2x` cold upsampler.
    pub up15: HbFir15UpsamplerStereo,
    /// Stage-2 `4x -> 2x` cold downsampler (used only when `m_core == 4`).
    pub dn23: HbFir23Downsampler2Ch,
    /// Stage-2 `2x -> 4x` cold upsampler (used only when `m_core == 4`).
    pub up23: HbFir23UpsamplerStereo,
}

impl Default for Node1MidStripBridgeCold {
    fn default() -> Self {
        Self::inactive()
    }
}

impl Node1MidStripBridgeCold {
    /// Creates an inactive `Node 1` bridge consuming `0` runtime cycles.
    #[must_use]
    pub const fn inactive() -> Self {
        Self {
            active: false,
            m_core: 2,
            tau_ring: 0.0,
            send_lr: [0.0; 2],
            ret_lr: [0.0; 2],
            fb_gain: 0.0,
            ring_l: [0.0; NODE1_RING_CAP],
            ring_r: [0.0; NODE1_RING_CAP],
            write_idx: 0,
            dn15: HbFir15Downsampler2Ch::new(),
            up15: HbFir15UpsamplerStereo::new(),
            dn23: HbFir23Downsampler2Ch::new(),
            up23: HbFir23UpsamplerStereo::new(),
        }
    }

    /// Resets delay rings and half-band filter states to canonical `+0.0`.
    pub fn reset(&mut self) {
        self.ring_l = [0.0; NODE1_RING_CAP];
        self.ring_r = [0.0; NODE1_RING_CAP];
        self.write_idx = 0;
        self.dn15.reset();
        self.up15.reset();
        self.dn23.reset();
        self.up23.reset();
    }

    /// Hydrates `Node 1` gains, activation gate, and `tau_ring = tau_phys * f_host - D_node1`
    /// from [`StageTemporalNodeRouteWire`] at cold load or `retime_sample_rate`.
    pub fn hydrate_from_wire(
        &mut self,
        route: &StageTemporalNodeRouteWire,
        host_rate_hz: f64,
        m_core: usize,
    ) {
        self.m_core = m_core;
        let tau_fb_48k = route.node1_tau_fb_48k.get();
        let send_l = clamp_finite_f32(
            fp16_to_f32(route.node1_send_lr_fp16[0].get()),
            -4.0,
            4.0,
            0.0,
        );
        let send_r = clamp_finite_f32(
            fp16_to_f32(route.node1_send_lr_fp16[1].get()),
            -4.0,
            4.0,
            0.0,
        );
        let ret_l = clamp_finite_f32(
            fp16_to_f32(route.node1_ret_lr_fp16[0].get()),
            -4.0,
            4.0,
            0.0,
        );
        let ret_r = clamp_finite_f32(
            fp16_to_f32(route.node1_ret_lr_fp16[1].get()),
            -4.0,
            4.0,
            0.0,
        );
        let fb = clamp_finite_f32(
            fp16_to_f32(route.node1_fb_gain_fp16.get()),
            -NODE1_MAX_FB_GAIN,
            NODE1_MAX_FB_GAIN,
            0.0,
        );
        self.send_lr = [send_l, send_r];
        self.ret_lr = [ret_l, ret_r];
        self.fb_gain = fb;
        let has_gain = (send_l != 0.0 || send_r != 0.0) && (ret_l != 0.0 || ret_r != 0.0);
        self.tau_ring = compute_node1_tau_ring(tau_fb_48k, host_rate_hz, m_core);
        self.active = has_gain && self.tau_ring >= NODE1_MIN_TAU_RING;
    }

    #[inline(always)]
    fn step_1x_ring(&mut self, send_1x: [f32; 2]) -> [f32; 2] {
        let d_int = self.tau_ring as usize;
        let frac = self.tau_ring - (d_int as f32);
        let delayed_l =
            read_catmull_rom_f32(&self.ring_l, NODE1_RING_MASK, self.write_idx, d_int, frac);
        let delayed_r =
            read_catmull_rom_f32(&self.ring_r, NODE1_RING_MASK, self.write_idx, d_int, frac);
        let write_l = canonicalize_zero_f32_bits(
            (send_1x[0] * self.send_lr[0] + self.fb_gain * delayed_l).clamp(-1.0e6, 1.0e6),
        );
        let write_r = canonicalize_zero_f32_bits(
            (send_1x[1] * self.send_lr[1] + self.fb_gain * delayed_r).clamp(-1.0e6, 1.0e6),
        );
        self.ring_l[self.write_idx & NODE1_RING_MASK] = write_l;
        self.ring_r[self.write_idx & NODE1_RING_MASK] = write_r;
        self.write_idx = self.write_idx.wrapping_add(1);
        [
            canonicalize_zero_f32_bits(delayed_l * self.ret_lr[0]),
            canonicalize_zero_f32_bits(delayed_r * self.ret_lr[1]),
        ]
    }

    /// Reads the next `m_core` core-rate return samples `[L, R]` from `Node 1` (`0` cycles when
    /// inactive) and writes the previous `m_core` `S_1` send samples into the `1x` feedback ring.
    #[inline]
    pub fn exchange_host_frame(&mut self, prev_s1_send_core: &[[f32; 2]; 4]) -> [[f32; 2]; 4] {
        if !self.active {
            return [[0.0; 2]; 4];
        }
        match self.m_core {
            4 => {
                let y2a = self.dn23.step(prev_s1_send_core[0], prev_s1_send_core[1]);
                let y2b = self.dn23.step(prev_s1_send_core[2], prev_s1_send_core[3]);
                let s1x = self.dn15.step(y2a, y2b);
                let ret_1x = self.step_1x_ring(s1x);
                let u2 = self.up15.step(ret_1x);
                let u4a = self.up23.step(u2[0]);
                let u4b = self.up23.step(u2[1]);
                [u4a[0], u4a[1], u4b[0], u4b[1]]
            }
            2 => {
                let s1x = self.dn15.step(prev_s1_send_core[0], prev_s1_send_core[1]);
                let ret_1x = self.step_1x_ring(s1x);
                let u2 = self.up15.step(ret_1x);
                [u2[0], u2[1], [0.0; 2], [0.0; 2]]
            }
            _ => {
                let ret_1x = self.step_1x_ring(prev_s1_send_core[0]);
                [ret_1x, [0.0; 2], [0.0; 2], [0.0; 2]]
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::f32_to_fp16;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16};

    #[test]
    fn test_node1_bridge_zero_cycles_when_inactive_and_exact_lag_subtraction() {
        assert_eq!(node1_bridge_delay_samples(1), 0);
        assert_eq!(node1_bridge_delay_samples(2), 7);
        assert_eq!(node1_bridge_delay_samples(4), 11);

        // At 48 kHz with minimum tau_fb = 64: tau_ring = 64 - 11 = 53 @ 4x, 57 @ 2x, 64 @ 1x.
        assert_eq!(compute_node1_tau_ring(64.0, 48_000.0, 4), 53.0);
        assert_eq!(compute_node1_tau_ring(64.0, 48_000.0, 2), 57.0);
        assert_eq!(compute_node1_tau_ring(64.0, 48_000.0, 1), 64.0);
        assert_eq!(compute_node1_tau_ring(0.0, 48_000.0, 2), 0.0);

        let mut bridge = Node1MidStripBridgeCold::inactive();
        assert!(!bridge.active);
        let out_idle = bridge.exchange_host_frame(&[[1.0, -1.0]; 4]);
        assert_eq!(out_idle, [[0.0; 2]; 4]);
        assert_eq!(bridge.write_idx, 0);

        let mut route = StageTemporalNodeRouteWire::new_zeroed();
        route.node1_tau_fb_48k = F32::new(64.0);
        route.node1_send_lr_fp16 = [U16::new(f32_to_fp16(1.0)); 2];
        route.node1_ret_lr_fp16 = [U16::new(f32_to_fp16(0.5)); 2];
        route.node1_fb_gain_fp16 = U16::new(f32_to_fp16(0.4));

        // Verify Live 2x, Master 4x, and 1x active impulse arrival aligns near 64 host frames.
        for &m_core in &[1_usize, 2, 4] {
            bridge.reset();
            bridge.hydrate_from_wire(&route, 48_000.0, m_core);
            assert!(bridge.active);
            let mut peak_frame = 0_usize;
            let mut peak_val = 0.0_f32;
            for n in 0..80 {
                let send = if n == 0 {
                    [[1.0, 1.0]; 4]
                } else {
                    [[0.0, 0.0]; 4]
                };
                let ret = bridge.exchange_host_frame(&send);
                let amp = ret[..m_core]
                    .iter()
                    .map(|lr| lr[0].abs())
                    .fold(0.0_f32, f32::max);
                if amp > peak_val {
                    peak_val = amp;
                    peak_frame = n;
                }
            }
            assert!(peak_val > 0.1, "m_core={m_core} peak_val={peak_val}");
            assert!(
                (62..=66).contains(&peak_frame),
                "m_core={m_core} expected impulse arrival ~64 frames, got {peak_frame}"
            );
        }
    }
}
