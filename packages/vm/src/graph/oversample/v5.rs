//! `SONA v5.0` 2-mode (`Live` `HB31_LIVE` up / `DECIM47_LIVE` down `2Ch`/`1Ch` and `Master`
//! `HB63+z^-1+HB23` up / `HB23+DECIM63_MASTER` down `2Ch`/`1Ch`, `8`-strip `Box2`, and rate-aware
//! `3`/`2`-microchunk control delay ring) multirate oversampler (`ADR-0030`,
//! `ref[arch.bounce.oversampling]`, `ref[dsp.router.signal-flow]`).
//!
//! Strictly `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`.

#![forbid(unsafe_code)]

use core::mem::{align_of, size_of};

use dnam_kernels::{
    DECIM47_LIVE_1CH_BYTES, DECIM47_LIVE_2CH_BYTES, Decim47Downsampler1Ch, Decim47Downsampler2Ch,
    Decim63Downsampler1Ch, Decim63Downsampler2Ch, GpuVec4, HbFir23Downsampler1Ch,
    HbFir23Downsampler2Ch, HbFir23UpsamplerMono, HbFir23UpsamplerStereo, HbFir31UpsamplerMono,
    HbFir31UpsamplerStereo, HbFir63UpsamplerMono, HbFir63UpsamplerStereo, InterleavedStereo8,
    SONA_V5_BYPASS_1X_PDC, SONA_V5_LIVE_2X_PDC, SONA_V5_MASTER_2X_PDC, SONA_V5_MASTER_4X_PDC,
    SONA_V5_MAX_STRIPS, StripCoreMode, StripMasterBox2StateMono4, StripMasterBox2StateStereo8,
};

use super::RenderMode;
use crate::bin::{AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM};
use crate::math::flush_recursive_state_f32;

/// Master `4x` (`44.1..96 kHz`) cold control snapshot ring depth (`3` microchunks = `12` frames).
pub const MASTER_V5_CTRL_DELAY_4X_CHUNKS: usize = 3;

/// Master `2x` (`176.4..192 kHz`) cold control snapshot ring depth (`2` microchunks = `8` frames).
pub const MASTER_V5_CTRL_DELAY_2X_CHUNKS: usize = 2;

/// Exact `2Ch` stereo `Master` FIR state footprint (`248 + 496 + 88 + 136 + 8 == 976 B`).
pub const MASTER_V5_FIR_2CH_BYTES: usize = 976;

const _: () = assert!(SONA_V5_LIVE_2X_PDC == 20 && SONA_V5_BYPASS_1X_PDC == 3);
const _: () = assert!(SONA_V5_MASTER_4X_PDC == 38 && SONA_V5_MASTER_2X_PDC == 32);

/// Resolves `(m_core, pdc_samples)` for `SONA v5.0` across `44.1..384 kHz` (`0 FDIV`):
/// - `Live`: `20 / 20 / 3` across `44.1..96 / 176.4..192 / 352.8..384 kHz`
/// - `Master`: `38 / 32 / 3` across `44.1..96 / 176.4..192 / 352.8..384 kHz`
#[inline]
#[must_use]
pub const fn resolve_v5_m_core_and_pdc(mode: RenderMode, host_rate_hz: f64) -> (usize, usize) {
    let m_core = if host_rate_hz <= 0.0 || !host_rate_hz.is_finite() {
        1
    } else {
        match mode {
            RenderMode::Live => {
                if host_rate_hz <= 192_000.0 {
                    2
                } else {
                    1
                }
            }
            RenderMode::Master => {
                if host_rate_hz <= 96_000.0 {
                    4
                } else if host_rate_hz <= 192_000.0 {
                    2
                } else {
                    1
                }
            }
        }
    };
    let pdc = match (mode, m_core) {
        (RenderMode::Live, 2) => SONA_V5_LIVE_2X_PDC,
        (RenderMode::Master, 4) => SONA_V5_MASTER_4X_PDC,
        (RenderMode::Master, 2) => SONA_V5_MASTER_2X_PDC,
        _ => SONA_V5_BYPASS_1X_PDC,
    };
    (m_core, pdc)
}

/// Maps `(mode, m_core)` onto the exact [`StripCoreMode`] (`Bypass1x`, `Live2x`, `Master4x`).
#[inline]
#[must_use]
pub const fn strip_core_mode_for(mode: RenderMode, m_core: usize) -> StripCoreMode {
    match (mode, m_core) {
        (RenderMode::Master, 4) => StripCoreMode::Master4x,
        (_, 2) => StripCoreMode::Live2x,
        _ => StripCoreMode::Bypass1x,
    }
}

/// Exact `488 B` (`align(4)`) `Live 2x` stereo `HB31_LIVE` up / `DECIM47_LIVE` down hot
/// oversampler (`120 B + 368 B`) housed inside `SonaLiteHotPrefix` (`ref[arch.bounce.oversampling]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct CoreOversamplerLiveHotV5 {
    /// `1x -> 2x` stereo `31`-tap `HB31_LIVE` upsampler (`120 B`).
    pub up31: HbFir31UpsamplerStereo,
    /// `2x -> 1x` `2Ch` stereo `47`-tap sinc-equalized `DECIM47_LIVE` downsampler (`368 B`).
    pub dn47: Decim47Downsampler2Ch,
}

const _: () = assert!(size_of::<CoreOversamplerLiveHotV5>() == DECIM47_LIVE_2CH_BYTES);
const _: () = assert!(size_of::<CoreOversamplerLiveHotV5>() == 488);
const _: () = assert!(align_of::<CoreOversamplerLiveHotV5>() == 4);

impl CoreOversamplerLiveHotV5 {
    /// Creates a zero-initialized `488 B` `Live 2x` `2Ch` oversampler at canonical `+0.0`.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            up31: HbFir31UpsamplerStereo::new(),
            dn47: Decim47Downsampler2Ch::new(),
        }
    }

    /// Resets all upsampler and downsampler delay lines to `+0.0`.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.up31.reset();
        self.dn47.reset();
    }

    /// Upsamples one `1x` stereo frame `[in_l, in_r]` into two chronological `2x` frames.
    #[inline(always)]
    pub fn upsample_stereo(&mut self, in_l: f32, in_r: f32) -> [[f32; 2]; 2] {
        self.up31.step([in_l, in_r])
    }

    /// Decimates two chronological `2x` stereo frames `(sub0, sub1)` using rate-bracketed
    /// `DECIM47_LIVE` table `table_idx in 0..3`.
    #[inline(always)]
    pub fn downsample_2ch_with_table(
        &mut self,
        sub0: [f32; 2],
        sub1: [f32; 2],
        table_idx: usize,
    ) -> [f32; 2] {
        self.dn47.step_with_table(sub0, sub1, table_idx)
    }

    /// Decimates two chronological `2x` stereo frames `(sub0, sub1)` using the nominal `48 kHz` table.
    #[inline(always)]
    pub fn downsample_2ch(&mut self, sub0: [f32; 2], sub1: [f32; 2]) -> [f32; 2] {
        self.dn47.step_with_table(sub0, sub1, 1)
    }
}

/// Exact `244 B` (`align(4)`) `Live 2x` `1Ch` mono `HB31_LIVE` up / `DECIM47_LIVE` down
/// oversampler (`60 B + 184 B`) used by the `1 -> 1` mono fast path (`0-ULP` parity with
/// [`CoreOversamplerLiveHotV5`], `REQ-7.4`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct CoreOversamplerLiveMono1Ch {
    /// `1x -> 2x` `1Ch` mono `31`-tap `HB31_LIVE` upsampler (`60 B`).
    pub up31: HbFir31UpsamplerMono,
    /// `2x -> 1x` `1Ch` mono `47`-tap sinc-equalized `DECIM47_LIVE` downsampler (`184 B`).
    pub dn47: Decim47Downsampler1Ch,
}

const _: () = assert!(size_of::<CoreOversamplerLiveMono1Ch>() == DECIM47_LIVE_1CH_BYTES);
const _: () = assert!(size_of::<CoreOversamplerLiveMono1Ch>() == 244);
const _: () = assert!(align_of::<CoreOversamplerLiveMono1Ch>() == 4);

impl CoreOversamplerLiveMono1Ch {
    /// Creates a zero-initialized `244 B` `Live 2x` `1Ch` oversampler at canonical `+0.0`.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            up31: HbFir31UpsamplerMono::new(),
            dn47: Decim47Downsampler1Ch::new(),
        }
    }

    /// Resets all mono upsampler and downsampler delay lines to `+0.0`.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.up31.reset();
        self.dn47.reset();
    }

    /// Upsamples one `1x` mono sample into two chronological `2x` mono samples.
    #[inline(always)]
    pub fn upsample_mono(&mut self, x_1x: f32) -> [f32; 2] {
        self.up31.step(x_1x)
    }

    /// Decimates two chronological `2x` mono samples `(sub0, sub1)` using rate-bracketed
    /// `DECIM47_LIVE` table `table_idx in 0..3`.
    #[inline(always)]
    pub fn downsample_1ch_with_table(&mut self, sub0: f32, sub1: f32, table_idx: usize) -> f32 {
        self.dn47.step_with_table(sub0, sub1, table_idx)
    }

    /// Decimates two chronological `2x` mono samples `(sub0, sub1)` using the nominal `48 kHz` table.
    #[inline(always)]
    pub fn downsample_1ch(&mut self, sub0: f32, sub1: f32) -> f32 {
        self.dn47.step_with_table(sub0, sub1, 1)
    }
}

/// Exact `976 B` stereo `2Ch` Master-mode FIR filter bank (`HB63 + z^-1@2x + HB23` up /
/// `HB23 + DECIM63_MASTER` down).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct MasterFir2ChBank {
    /// Stage-1 `1x -> 2x` `63`-tap Kaiser half-band FIR upsampler (`248 B`).
    pub up63: HbFir63UpsamplerStereo,
    /// Stage-1 `2x -> 1x` `63`-tap sinc-equalized `DECIM63_MASTER` `2Ch` downsampler (`496 B`).
    pub dn63: Decim63Downsampler2Ch,
    /// Stage-2 `2x -> 4x` `23`-tap Remez half-band FIR upsampler (`88 B`).
    pub up23: HbFir23UpsamplerStereo,
    /// Stage-2 `4x -> 2x` `23`-tap Remez half-band `2Ch` downsampler (`136 B`).
    pub dn23: HbFir23Downsampler2Ch,
    /// Half-sample alignment register `z^-1@2x` (`+0.5` `1x`-sample -> exact integer `PDC = 38`, `8 B`).
    pub z_m1_2x: [f32; 2],
}

const _: () = assert!(size_of::<MasterFir2ChBank>() == MASTER_V5_FIR_2CH_BYTES);
const _: () = assert!(align_of::<MasterFir2ChBank>() == 4);

impl MasterFir2ChBank {
    /// Creates a zero-initialized `976 B` stereo Master FIR bank.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            up63: HbFir63UpsamplerStereo::new(),
            dn63: Decim63Downsampler2Ch::new(),
            up23: HbFir23UpsamplerStereo::new(),
            dn23: HbFir23Downsampler2Ch::new(),
            z_m1_2x: [0.0; 2],
        }
    }

    /// Resets all FIR histories and alignment register to `+0.0`.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Upsamples one `1x` stereo frame to four chronological `4x` frames (`HB63 -> z^-1@2x -> HB23`).
    #[inline(always)]
    pub fn upsample_1x_to_4x(&mut self, in_l: f32, in_r: f32) -> [[f32; 2]; 4] {
        let s2 = self.up63.step([in_l, in_r]);
        let d2_a = self.z_m1_2x;
        let d2_b = s2[0];
        self.z_m1_2x = [
            flush_recursive_state_f32(s2[1][0]),
            flush_recursive_state_f32(s2[1][1]),
        ];
        let s4_a = self.up23.step(d2_a);
        let s4_b = self.up23.step(d2_b);
        [s4_a[0], s4_a[1], s4_b[0], s4_b[1]]
    }

    /// Downsamples four chronological `4x` stereo frames back to one `1x` frame (`HB23 -> DECIM63_MASTER`)
    /// using rate-bracketed table `table_idx in 0..4`.
    #[inline(always)]
    pub fn downsample_4x_to_1x_with_table(
        &mut self,
        sub4: [[f32; 2]; 4],
        table_idx: usize,
    ) -> [f32; 2] {
        let y2_a = self.dn23.step(sub4[0], sub4[1]);
        let y2_b = self.dn23.step(sub4[2], sub4[3]);
        self.dn63.step_with_table(y2_a, y2_b, table_idx)
    }

    /// Downsamples four chronological `4x` stereo frames back to one `1x` frame (`48 kHz` table).
    #[inline(always)]
    pub fn downsample_4x_to_1x(&mut self, sub4: [[f32; 2]; 4]) -> [f32; 2] {
        self.downsample_4x_to_1x_with_table(sub4, 1)
    }

    /// Upsamples one `1x` stereo frame to two `2x` frames via `HB63` (`176.4/192 kHz` Master `2x`).
    #[inline(always)]
    pub fn upsample_1x_to_2x(&mut self, in_l: f32, in_r: f32) -> [[f32; 2]; 2] {
        self.up63.step([in_l, in_r])
    }

    /// Downsamples two `2x` stereo frames back to one `1x` frame via `DECIM63_MASTER`.
    #[inline(always)]
    pub fn downsample_2x_to_1x_with_table(
        &mut self,
        sub2: [[f32; 2]; 2],
        table_idx: usize,
    ) -> [f32; 2] {
        self.dn63.step_with_table(sub2[0], sub2[1], table_idx)
    }

    /// Downsamples two `2x` stereo frames back to one `1x` frame (`176.4/192 kHz` table `3`).
    #[inline(always)]
    pub fn downsample_2x_to_1x(&mut self, sub2: [[f32; 2]; 2]) -> [f32; 2] {
        self.dn63.step_with_table(sub2[0], sub2[1], 3)
    }
}

/// Exact `488 B` `1Ch` mono Master-mode FIR filter bank (`0-ULP` parity with [`MasterFir2ChBank`]).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct MasterFir1ChBank {
    pub up63: HbFir63UpsamplerMono,
    pub dn63: Decim63Downsampler1Ch,
    pub up23: HbFir23UpsamplerMono,
    pub dn23: HbFir23Downsampler1Ch,
    pub z_m1_2x: f32,
}

const _: () = assert!(size_of::<MasterFir1ChBank>() == MASTER_V5_FIR_2CH_BYTES / 2);

impl MasterFir1ChBank {
    /// Creates a zero-initialized `488 B` mono Master FIR bank.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            up63: HbFir63UpsamplerMono::new(),
            dn63: Decim63Downsampler1Ch::new(),
            up23: HbFir23UpsamplerMono::new(),
            dn23: HbFir23Downsampler1Ch::new(),
            z_m1_2x: 0.0,
        }
    }

    /// Resets all mono Master FIR histories to `+0.0`.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Upsamples one `1x` mono sample to four `4x` samples (`HB63 -> z^-1@2x -> HB23`).
    #[inline(always)]
    pub fn upsample_1x_to_4x(&mut self, x_1x: f32) -> [f32; 4] {
        let s2 = self.up63.step(x_1x);
        let d2_a = self.z_m1_2x;
        let d2_b = s2[0];
        self.z_m1_2x = flush_recursive_state_f32(s2[1]);
        let s4_a = self.up23.step(d2_a);
        let s4_b = self.up23.step(d2_b);
        [s4_a[0], s4_a[1], s4_b[0], s4_b[1]]
    }

    /// Downsamples four `4x` mono samples back to one `1x` sample (`HB23 -> DECIM63_MASTER`)
    /// using rate-bracketed table `table_idx in 0..4`.
    #[inline(always)]
    pub fn downsample_4x_to_1x_with_table(&mut self, sub4: [f32; 4], table_idx: usize) -> f32 {
        let y2_a = self.dn23.step(sub4[0], sub4[1]);
        let y2_b = self.dn23.step(sub4[2], sub4[3]);
        self.dn63.step_with_table(y2_a, y2_b, table_idx)
    }

    /// Downsamples four `4x` mono samples back to one `1x` sample (`48 kHz` table).
    #[inline(always)]
    pub fn downsample_4x_to_1x(&mut self, sub4: [f32; 4]) -> f32 {
        self.downsample_4x_to_1x_with_table(sub4, 1)
    }

    /// Upsamples one `1x` mono sample to two `2x` samples via `HB63`.
    #[inline(always)]
    pub fn upsample_1x_to_2x(&mut self, x_1x: f32) -> [f32; 2] {
        self.up63.step(x_1x)
    }

    /// Downsamples two `2x` mono samples back to one `1x` sample via `DECIM63_MASTER`.
    #[inline(always)]
    pub fn downsample_2x_to_1x_with_table(&mut self, sub2: [f32; 2], table_idx: usize) -> f32 {
        self.dn63.step_with_table(sub2[0], sub2[1], table_idx)
    }

    /// Downsamples two `2x` mono samples back to one `1x` sample (`176.4/192 kHz` table `3`).
    #[inline(always)]
    pub fn downsample_2x_to_1x(&mut self, sub2: [f32; 2]) -> f32 {
        self.dn63.step_with_table(sub2[0], sub2[1], 3)
    }
}

/// Core-bound `SONA v5.0` `AFARS` control snapshot delayed in `Master` mode
/// (`active_targets`, `target_deltas[128]`, and dense `z_head[8]`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MasterCtrlSnapshotV5Cold {
    pub active_targets: u8,
    pub target_deltas: [f32; AFARS_MAX_TARGETS],
    pub z_head: [f32; AFARS_Z_HEAD_DIM],
}

impl Default for MasterCtrlSnapshotV5Cold {
    fn default() -> Self {
        Self {
            active_targets: 0,
            target_deltas: [0.0; AFARS_MAX_TARGETS],
            z_head: [0.0; AFARS_Z_HEAD_DIM],
        }
    }
}

/// Rate-aware cold microchunk control delay ring (`3` microchunks = `12` frames @ `Master 4x`,
/// `2` microchunks = `8` frames @ `Master 2x` `176.4..192 kHz`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MasterCtrlDelayRingV5Cold {
    pub slots: [MasterCtrlSnapshotV5Cold; MASTER_V5_CTRL_DELAY_4X_CHUNKS],
    pub depth: usize,
    pub cursor: usize,
}

impl Default for MasterCtrlDelayRingV5Cold {
    fn default() -> Self {
        Self::new(MASTER_V5_CTRL_DELAY_4X_CHUNKS)
    }
}

impl MasterCtrlDelayRingV5Cold {
    /// Creates an identity-initialized control delay ring with `depth` in `{2, 3}`.
    #[must_use]
    pub fn new(depth: usize) -> Self {
        let clamped = if depth == MASTER_V5_CTRL_DELAY_2X_CHUNKS {
            MASTER_V5_CTRL_DELAY_2X_CHUNKS
        } else {
            MASTER_V5_CTRL_DELAY_4X_CHUNKS
        };
        Self {
            slots: [MasterCtrlSnapshotV5Cold::default(); MASTER_V5_CTRL_DELAY_4X_CHUNKS],
            depth: clamped,
            cursor: 0,
        }
    }

    /// Configures active ring depth from `m_core` (`4 -> 3` chunks, `2 -> 2` chunks) and seeds all slots.
    pub fn seed_for_m_core(&mut self, m_core: usize, initial: MasterCtrlSnapshotV5Cold) {
        self.depth = if m_core == 2 {
            MASTER_V5_CTRL_DELAY_2X_CHUNKS
        } else {
            MASTER_V5_CTRL_DELAY_4X_CHUNKS
        };
        self.slots = [initial; MASTER_V5_CTRL_DELAY_4X_CHUNKS];
        self.cursor = 0;
    }

    /// Pushes `newest` and pops the delayed snapshot (`0` integer divisions, branchless wrap).
    #[inline(always)]
    pub fn push_and_pop(&mut self, newest: MasterCtrlSnapshotV5Cold) -> MasterCtrlSnapshotV5Cold {
        let idx = self.cursor;
        let delayed = self.slots[idx];
        self.slots[idx] = newest;
        let next = idx + 1;
        self.cursor = if next >= self.depth { 0 } else { next };
        delayed
    }
}

/// Cold `SONA v5.0` `Master`-mode `4x`/`2x` `2Ch`/`1Ch` oversampler + `8`-strip `Box2` state +
/// rate-aware `3`/`2`-microchunk control delay ring housed in `SonaColdTail`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CoreOversamplerMasterV5Cold {
    /// Stereo `2Ch` Master FIR bank (`856 B`).
    pub fir_2ch: MasterFir2ChBank,
    /// Mono `1Ch` Master FIR bank (`428 B`, `0-ULP` parity with `fir_2ch`).
    pub fir_1ch: MasterFir1ChBank,
    /// Cold `Master 4x` `Box2` quadrature state across all `8` stereo strips (`8 x 128 = 1,024 B`).
    pub box2_stereo: [StripMasterBox2StateStereo8<InterleavedStereo8<GpuVec4>>; SONA_V5_MAX_STRIPS],
    /// Cold `Master 4x` `Box2` quadrature state across all `8` mono strips (`8 x 64 = 512 B`).
    pub box2_mono: [StripMasterBox2StateMono4<GpuVec4>; SONA_V5_MAX_STRIPS],
    /// Rate-aware (`3` chunks @ `4x`, `2` chunks @ `2x`) cold control snapshot ring.
    pub ctrl_delay_ring: MasterCtrlDelayRingV5Cold,
    /// Active delayed control snapshot latched for the current microchunk.
    pub active_ctrl: MasterCtrlSnapshotV5Cold,
}

impl Default for CoreOversamplerMasterV5Cold {
    fn default() -> Self {
        Self::new()
    }
}

impl CoreOversamplerMasterV5Cold {
    /// Creates a zero-initialized cold Master oversampler and `Box2` bank.
    #[must_use]
    pub fn new() -> Self {
        Self {
            fir_2ch: MasterFir2ChBank::new(),
            fir_1ch: MasterFir1ChBank::new(),
            box2_stereo: [StripMasterBox2StateStereo8::zero(); SONA_V5_MAX_STRIPS],
            box2_mono: [StripMasterBox2StateMono4::zero(); SONA_V5_MAX_STRIPS],
            ctrl_delay_ring: MasterCtrlDelayRingV5Cold::new(MASTER_V5_CTRL_DELAY_4X_CHUNKS),
            active_ctrl: MasterCtrlSnapshotV5Cold::default(),
        }
    }

    /// Resets all FIR histories, `Box2` registers, and control delay ring to resting defaults.
    pub fn reset(&mut self) {
        self.fir_2ch.reset();
        self.fir_1ch.reset();
        self.box2_stereo = [StripMasterBox2StateStereo8::zero(); SONA_V5_MAX_STRIPS];
        self.box2_mono = [StripMasterBox2StateMono4::zero(); SONA_V5_MAX_STRIPS];
        self.ctrl_delay_ring = MasterCtrlDelayRingV5Cold::new(self.ctrl_delay_ring.depth);
        self.active_ctrl = MasterCtrlSnapshotV5Cold::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn test_v5_pdc_table_and_exact_sizes_across_44k1_to_384k() {
        assert_eq!(size_of::<CoreOversamplerLiveHotV5>(), 488);
        assert_eq!(size_of::<CoreOversamplerLiveMono1Ch>(), 244);
        assert_eq!(size_of::<MasterFir2ChBank>(), 976);
        assert_eq!(size_of::<MasterFir1ChBank>(), 488);

        assert_eq!(
            resolve_v5_m_core_and_pdc(RenderMode::Live, 44_100.0),
            (2, 20)
        );
        assert_eq!(
            resolve_v5_m_core_and_pdc(RenderMode::Live, 48_000.0),
            (2, 20)
        );
        assert_eq!(
            resolve_v5_m_core_and_pdc(RenderMode::Live, 96_000.0),
            (2, 20)
        );
        assert_eq!(
            resolve_v5_m_core_and_pdc(RenderMode::Live, 176_400.0),
            (2, 20)
        );
        assert_eq!(
            resolve_v5_m_core_and_pdc(RenderMode::Live, 192_000.0),
            (2, 20)
        );
        assert_eq!(
            resolve_v5_m_core_and_pdc(RenderMode::Live, 352_800.0),
            (1, 3)
        );
        assert_eq!(
            resolve_v5_m_core_and_pdc(RenderMode::Live, 384_000.0),
            (1, 3)
        );

        assert_eq!(
            resolve_v5_m_core_and_pdc(RenderMode::Master, 44_100.0),
            (4, 38)
        );
        assert_eq!(
            resolve_v5_m_core_and_pdc(RenderMode::Master, 48_000.0),
            (4, 38)
        );
        assert_eq!(
            resolve_v5_m_core_and_pdc(RenderMode::Master, 96_000.0),
            (4, 38)
        );
        assert_eq!(
            resolve_v5_m_core_and_pdc(RenderMode::Master, 176_400.0),
            (2, 32)
        );
        assert_eq!(
            resolve_v5_m_core_and_pdc(RenderMode::Master, 192_000.0),
            (2, 32)
        );
        assert_eq!(
            resolve_v5_m_core_and_pdc(RenderMode::Master, 352_800.0),
            (1, 3)
        );
        assert_eq!(
            resolve_v5_m_core_and_pdc(RenderMode::Master, 384_000.0),
            (1, 3)
        );

        assert_eq!(
            strip_core_mode_for(RenderMode::Live, 2),
            StripCoreMode::Live2x
        );
        assert_eq!(
            strip_core_mode_for(RenderMode::Live, 1),
            StripCoreMode::Bypass1x
        );
        assert_eq!(
            strip_core_mode_for(RenderMode::Master, 4),
            StripCoreMode::Master4x
        );
        assert_eq!(
            strip_core_mode_for(RenderMode::Master, 2),
            StripCoreMode::Live2x
        );
        assert_eq!(
            strip_core_mode_for(RenderMode::Master, 1),
            StripCoreMode::Bypass1x
        );
    }

    #[test]
    fn test_v5_oversamplers_exact_impulse_pdc_zero_dc_and_ctrl_delay_ring() {
        let mut live2 = CoreOversamplerLiveHotV5::new();
        let mut live1 = CoreOversamplerLiveMono1Ch::new();
        let mut master = CoreOversamplerMasterV5Cold::new();

        let mut ir_live = [0.0_f32; 40];
        let mut ir_m4 = [0.0_f32; 96];
        let mut ir_m2 = [0.0_f32; 80];
        for n in 0..96 {
            let x = if n == 0 { 1.0 } else { 0.0 };
            if n < 40 {
                let u2 = live2.upsample_stereo(x, x);
                let y2 = live2.downsample_2ch(u2[0], u2[1]);
                let u1 = live1.upsample_mono(x);
                let y1 = live1.downsample_1ch(u1[0], u1[1]);
                assert_eq!(y2[0].to_bits(), y1.to_bits());
                assert_eq!(y2[1].to_bits(), y1.to_bits());
                ir_live[n] = y2[0];
            }
            let u4 = master.fir_2ch.upsample_1x_to_4x(x, x);
            let y4 = master.fir_2ch.downsample_4x_to_1x(u4);
            let u4m = master.fir_1ch.upsample_1x_to_4x(x);
            let y4m = master.fir_1ch.downsample_4x_to_1x(u4m);
            assert_eq!(y4[0].to_bits(), y4m.to_bits());
            assert_eq!(y4[1].to_bits(), y4m.to_bits());
            ir_m4[n] = y4[0];
        }
        master.reset();
        for (n, dst) in ir_m2.iter_mut().enumerate() {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let u2 = master.fir_2ch.upsample_1x_to_2x(x, x);
            let y2 = master.fir_2ch.downsample_2x_to_1x(u2);
            let u2m = master.fir_1ch.upsample_1x_to_2x(x);
            let y2m = master.fir_1ch.downsample_2x_to_1x(u2m);
            assert_eq!(y2[0].to_bits(), y2m.to_bits());
            *dst = y2[0];
        }

        let peak = |s: &[f32]| {
            s.iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap()
                .0
        };
        // Oversampler FIR delay is PDC - 1 (the +1 host sample comes from 4x S_0..S_3).
        assert_eq!(peak(&ir_live) + 1, SONA_V5_LIVE_2X_PDC);
        assert_eq!(peak(&ir_m4) + 1, SONA_V5_MASTER_4X_PDC);
        assert_eq!(peak(&ir_m2) + 1, SONA_V5_MASTER_2X_PDC);

        // Control delay ring: 3-chunk delay @ Master 4x, 2-chunk delay @ Master 2x.
        let mut ring = MasterCtrlDelayRingV5Cold::default();
        let make_snap = |v: f32| {
            let mut s = MasterCtrlSnapshotV5Cold {
                active_targets: 1,
                ..Default::default()
            };
            s.target_deltas[0] = v;
            s
        };
        ring.seed_for_m_core(4, make_snap(0.0));
        assert_eq!(ring.push_and_pop(make_snap(1.0)).target_deltas[0], 0.0);
        assert_eq!(ring.push_and_pop(make_snap(2.0)).target_deltas[0], 0.0);
        assert_eq!(ring.push_and_pop(make_snap(3.0)).target_deltas[0], 0.0);
        assert_eq!(ring.push_and_pop(make_snap(4.0)).target_deltas[0], 1.0);

        ring.seed_for_m_core(2, make_snap(0.0));
        assert_eq!(ring.push_and_pop(make_snap(10.0)).target_deltas[0], 0.0);
        assert_eq!(ring.push_and_pop(make_snap(20.0)).target_deltas[0], 0.0);
        assert_eq!(ring.push_and_pop(make_snap(30.0)).target_deltas[0], 10.0);
    }

    proptest! {
        #[test]
        fn prop_v5_1ch_matches_2ch_centered_0ulp(xs in prop::collection::vec(-100.0_f32..100.0_f32, 32)) {
            let mut live2 = CoreOversamplerLiveHotV5::new();
            let mut live1 = CoreOversamplerLiveMono1Ch::new();
            let mut m2 = MasterFir2ChBank::new();
            let mut m1 = MasterFir1ChBank::new();
            for x in xs {
                let l2 = live2.upsample_stereo(x, x);
                let l2y = live2.downsample_2ch(l2[0], l2[1]);
                let l1 = live1.upsample_mono(x);
                let l1y = live1.downsample_1ch(l1[0], l1[1]);
                prop_assert_eq!(l2y[0].to_bits(), l1y.to_bits());
                prop_assert_eq!(l2y[1].to_bits(), l1y.to_bits());

                let u4 = m2.upsample_1x_to_4x(x, x);
                let y4 = m2.downsample_4x_to_1x(u4);
                let u4m = m1.upsample_1x_to_4x(x);
                let y4m = m1.downsample_4x_to_1x(u4m);
                prop_assert_eq!(y4[0].to_bits(), y4m.to_bits());
                prop_assert_eq!(y4[1].to_bits(), y4m.to_bits());
            }
        }
    }
}
