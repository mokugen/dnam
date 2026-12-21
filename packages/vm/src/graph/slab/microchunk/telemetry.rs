//! Block-end cold telemetry & `48`-frame tier crossfade state accumulator
//! (`#![no_std]`, `#![forbid(unsafe_code)]`, `0-ULP` parity vs per-frame `SonaColdTail` writes).

#![forbid(unsafe_code)]

use crate::graph::GraphBackend;
use crate::math::sanitize_output_sample;

use super::super::layout::{FLAG_XFADE_ACTIVE, SonaHotSlab, TIER_SWITCH_XFADE_SAMPLES};

const INV_XFADE_LEN_F32: f32 = 1.0 / (TIER_SWITCH_XFADE_SAMPLES as f32);

/// Stack-resident telemetry & crossfade state accumulated across a `process_block` / `step_frame`
/// invocation and flushed once to `SonaColdTail` at exit (`0-ULP`).
#[derive(Clone, Copy, Debug)]
pub(super) struct BlockTelemetry {
    pub eff_trim: f32,
    pub mono: bool,
    pub xfade_rem: u16,
    pub xfade_prev_out: [f32; 2],
    pub sat_flags: u32,
    pub xfade_cleared: bool,
    pub dirty: bool,
}

impl BlockTelemetry {
    /// Captures block-invariant flags/trim and active crossfade state once at block entry.
    #[inline(always)]
    pub(super) fn begin_block<B: GraphBackend>(slab: &SonaHotSlab<'_, B>) -> Self {
        let tier_idx = slab.lite.tier.index();
        let sign = if slab.wet_polarity_inv() { -1.0 } else { 1.0 };
        let cold = slab.cold();
        let eff_trim = sign * cold.tier_gain_trim[tier_idx];
        let xfade_rem = if slab.xfade_active() {
            cold.xfade_rem
        } else {
            0
        };
        let xfade_prev_out = if xfade_rem > 0 {
            cold.xfade_prev_out
        } else {
            [0.0; 2]
        };
        Self {
            eff_trim,
            mono: slab.mono_out(),
            xfade_rem,
            xfade_prev_out,
            sat_flags: 0,
            xfade_cleared: false,
            dirty: false,
        }
    }

    /// Flushes accumulated crossfade state and saturation flags to `SonaColdTail` once.
    #[inline(always)]
    pub(super) fn flush_into<B: GraphBackend>(self, slab: &mut SonaHotSlab<'_, B>) {
        if self.xfade_cleared {
            slab.set_flag(FLAG_XFADE_ACTIVE, false);
        }
        let cold = slab.cold_mut();
        if self.dirty {
            cold.xfade_rem = self.xfade_rem;
            cold.xfade_prev_out = self.xfade_prev_out;
        }
        if self.sat_flags != 0 {
            cold.saturation_flags |= self.sat_flags;
        }
    }
}

#[inline(always)]
fn fold_mono_lr(mono: bool, l: f32, r: f32) -> (f32, f32) {
    if mono {
        let m = 0.5 * (l + r);
        (m, m)
    } else {
        (l, r)
    }
}

#[inline(always)]
pub(super) fn finalize_frame_output_with_telem(
    raw_l: f32,
    raw_r: f32,
    tel: &mut BlockTelemetry,
) -> (f32, f32) {
    let (mut out_l, mut out_r) = fold_mono_lr(tel.mono, raw_l, raw_r);
    let eff_trim = tel.eff_trim;
    out_l *= eff_trim;
    out_r *= eff_trim;
    let was_xfading = tel.xfade_rem > 0;
    if was_xfading {
        let alpha = (f32::from(tel.xfade_rem) * INV_XFADE_LEN_F32).clamp(0.0, 1.0);
        let one_m = 1.0 - alpha;
        out_l = alpha * tel.xfade_prev_out[0] + one_m * out_l;
        out_r = alpha * tel.xfade_prev_out[1] + one_m * out_r;
        tel.xfade_rem -= 1;
        if tel.xfade_rem == 0 {
            tel.xfade_cleared = true;
        }
    }
    let clean_l = sanitize_output_sample(out_l, &mut tel.sat_flags);
    let clean_r = sanitize_output_sample(out_r, &mut tel.sat_flags);
    // Freeze pre-switch output across active downward crossfades (zero 1-pole IIR feedback).
    if !was_xfading || tel.xfade_rem == 0 {
        tel.xfade_prev_out = [clean_l, clean_r];
    }
    tel.dirty = true;
    (clean_l, clean_r)
}
