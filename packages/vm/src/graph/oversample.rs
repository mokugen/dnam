//! Unified 2-mode (`RenderMode::{Live, Master}`) `SONA v5.0` Core-Only Multirate oversampler
//! (`CoreOversampler`) separating the `1x` host-rate perimeter from the `<= 384 kHz` `Core`
//! (`ADR-0026`, `ADR-0030`, `ref[arch.bounce.oversampling]`, `ref[dsp.router.signal-flow]`).
//!
//! - `Live`: Hot `CoreOversamplerLiveHot` (`HB31_LIVE` up + `DECIM47_LIVE` down `2Ch` `488 B` /
//!   `1Ch` `244 B`, `PDC = 20` @ `44.1..192 kHz`, `3` @ `352.8..384 kHz`) inside `SonaLiteHotPrefix`.
//! - `Master`: Cold `CoreOversamplerMasterCold` (`HB63 + z^-1 + HB23` up / `HB23 + DECIM63_MASTER`
//!   down `2Ch` `976 B` / `1Ch` `488 B` + `8`-strip `Box2` + rate-aware `3`/`2`-microchunk control
//!   ring, `PDC = 38 / 32 / 3`).
//!
//! Strictly `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`.

#![forbid(unsafe_code)]

pub mod v5;

pub use dnam_kernels::{
    SONA_V5_BYPASS_1X_PDC, SONA_V5_LIVE_2X_PDC, SONA_V5_MASTER_2X_PDC, SONA_V5_MASTER_4X_PDC,
};
pub use v5::{
    CoreOversamplerLiveHotV5, CoreOversamplerLiveHotV5 as CoreOversamplerLiveHot,
    CoreOversamplerLiveMono1Ch, CoreOversamplerMasterV5Cold,
    CoreOversamplerMasterV5Cold as CoreOversamplerMasterCold, MASTER_V5_CTRL_DELAY_2X_CHUNKS,
    MASTER_V5_CTRL_DELAY_4X_CHUNKS,
    MASTER_V5_CTRL_DELAY_4X_CHUNKS as MASTER_CTRL_DELAY_MICROCHUNKS, MASTER_V5_FIR_2CH_BYTES,
    MasterCtrlDelayRingV5Cold, MasterCtrlDelayRingV5Cold as MasterCtrlDelayRingCold,
    MasterCtrlSnapshotV5Cold, MasterCtrlSnapshotV5Cold as MasterCtrlSnapshotCold, MasterFir1ChBank,
    MasterFir2ChBank, resolve_v5_m_core_and_pdc, strip_core_mode_for,
};

/// Core oversampling execution mode (`ADR-0026`, `ADR-0030`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum RenderMode {
    /// Low-latency real-time mode (`HB31_LIVE` up / `DECIM47_LIVE` down `2x`, `PDC = 20 / 20 / 3`).
    #[default]
    Live = 0,
    /// Offline bounce / mastering mode (`HB63 + z^-1 + HB23` / `DECIM63_MASTER + Box2`, `PDC = 38 / 32 / 3`).
    Master = 1,
}

/// Unified 2-mode rate & PDC descriptor for the Core-Only Multirate oversampler (`ADR-0030`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CoreOversampler {
    /// Active render mode (`Live` vs `Master`).
    pub mode: RenderMode,
    /// Effective Core integer oversampling multiplier `m_core in {1, 2, 4}` (`m_core * f_host <= 384 kHz`).
    pub m_core: usize,
    /// Exact integer Plugin Delay Compensation (`PDC`) in `1x` host samples (`20 / 38 / 32 / 3`).
    pub pdc_samples: usize,
}

impl Default for CoreOversampler {
    fn default() -> Self {
        Self::for_rate(RenderMode::Live, 48_000.0)
    }
}

impl CoreOversampler {
    /// Computes `(m_core, pdc_samples)` for `(mode, host_rate_hz)` capped at `f_s_core <= 384 kHz`
    /// (`m_core in {1, 2, 4}`, strictly comparison-based -> `0 FDIV`).
    #[must_use]
    pub const fn resolve_m_core_and_pdc(mode: RenderMode, host_rate_hz: f64) -> (usize, usize) {
        resolve_v5_m_core_and_pdc(mode, host_rate_hz)
    }

    /// Constructs a [`CoreOversampler`] descriptor for `(mode, host_rate_hz)`.
    #[must_use]
    pub const fn for_rate(mode: RenderMode, host_rate_hz: f64) -> Self {
        let (m_core, pdc_samples) = Self::resolve_m_core_and_pdc(mode, host_rate_hz);
        Self {
            mode,
            m_core,
            pdc_samples,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_core_oversampler_v5_pdc_and_m_core_table() {
        assert_eq!(
            CoreOversampler::resolve_m_core_and_pdc(RenderMode::Live, 44_100.0),
            (2, 20)
        );
        assert_eq!(
            CoreOversampler::resolve_m_core_and_pdc(RenderMode::Live, 48_000.0),
            (2, 20)
        );
        assert_eq!(
            CoreOversampler::resolve_m_core_and_pdc(RenderMode::Live, 192_000.0),
            (2, 20)
        );
        assert_eq!(
            CoreOversampler::resolve_m_core_and_pdc(RenderMode::Live, 384_000.0),
            (1, 3)
        );
        assert_eq!(
            CoreOversampler::resolve_m_core_and_pdc(RenderMode::Master, 48_000.0),
            (4, 38)
        );
        assert_eq!(
            CoreOversampler::resolve_m_core_and_pdc(RenderMode::Master, 96_000.0),
            (4, 38)
        );
        assert_eq!(
            CoreOversampler::resolve_m_core_and_pdc(RenderMode::Master, 192_000.0),
            (2, 32)
        );
        assert_eq!(
            CoreOversampler::resolve_m_core_and_pdc(RenderMode::Master, 384_000.0),
            (1, 3)
        );
        assert_eq!(CoreOversampler::default().pdc_samples, 20);
    }
}
