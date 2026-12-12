//! Block-end cold telemetry & crossfade state accumulator (`#![no_std]`, `#![forbid(unsafe_code)]`,
//! `0-ULP` parity vs per-frame `SonaColdTail` writes).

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
    pub xfade_prev_core: [f32; 2],
    pub xfade_prev_wet: [f32; 2],
    pub last_core_lr: [f32; 2],
    pub last_transport_wet_lr: [f32; 2],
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
        let (xfade_prev_out, xfade_prev_core, xfade_prev_wet) = if xfade_rem > 0 {
            (
                cold.xfade_prev_out,
                cold.xfade_prev_core,
                cold.xfade_prev_wet,
            )
        } else {
            ([0.0; 2], [0.0; 2], [0.0; 2])
        };
        Self {
            eff_trim,
            mono: slab.mono_out(),
            xfade_rem,
            xfade_prev_out,
            xfade_prev_core,
            xfade_prev_wet,
            last_core_lr: [0.0; 2],
            last_transport_wet_lr: [0.0; 2],
            sat_flags: 0,
            xfade_cleared: false,
            dirty: false,
        }
    }

    /// Flushes accumulated telemetry, crossfade state, and saturation flags to `SonaColdTail` once.
    #[inline(always)]
    pub(super) fn flush_into<B: GraphBackend>(self, slab: &mut SonaHotSlab<'_, B>) {
        if self.xfade_cleared {
            slab.set_flag(FLAG_XFADE_ACTIVE, false);
        }
        let cold = slab.cold_mut();
        if self.dirty {
            cold.xfade_rem = self.xfade_rem;
            cold.xfade_prev_out = self.xfade_prev_out;
            cold.xfade_prev_core = self.xfade_prev_core;
            cold.xfade_prev_wet = self.xfade_prev_wet;
            cold.last_core_lr = self.last_core_lr;
            cold.last_transport_wet_lr = self.last_transport_wet_lr;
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
    tank_l: f32,
    tank_r: f32,
    raw_core_lr: [f32; 2],
    raw_wet_lr: [f32; 2],
    tel: &mut BlockTelemetry,
) -> (f32, f32) {
    let mono = tel.mono;
    let (mut out_l, mut out_r) = fold_mono_lr(mono, tank_l, tank_r);
    let (mut core_l, mut core_r) = fold_mono_lr(mono, raw_core_lr[0], raw_core_lr[1]);
    let (mut wet_l, mut wet_r) = fold_mono_lr(mono, raw_wet_lr[0], raw_wet_lr[1]);
    let eff_trim = tel.eff_trim;
    out_l *= eff_trim;
    out_r *= eff_trim;
    core_l *= eff_trim;
    core_r *= eff_trim;
    wet_l *= eff_trim;
    wet_r *= eff_trim;
    if tel.xfade_rem > 0 {
        let alpha = (f32::from(tel.xfade_rem) * INV_XFADE_LEN_F32).clamp(0.0, 1.0);
        let one_m = 1.0 - alpha;
        out_l = alpha * tel.xfade_prev_out[0] + one_m * out_l;
        out_r = alpha * tel.xfade_prev_out[1] + one_m * out_r;
        core_l = alpha * tel.xfade_prev_core[0] + one_m * core_l;
        core_r = alpha * tel.xfade_prev_core[1] + one_m * core_r;
        wet_l = alpha * tel.xfade_prev_wet[0] + one_m * wet_l;
        wet_r = alpha * tel.xfade_prev_wet[1] + one_m * wet_r;
        tel.xfade_rem -= 1;
        if tel.xfade_rem == 0 {
            tel.xfade_cleared = true;
        }
    }
    let clean_l = sanitize_output_sample(out_l, &mut tel.sat_flags);
    let clean_r = sanitize_output_sample(out_r, &mut tel.sat_flags);
    let mut discard = 0_u32;
    let clean_core_l = sanitize_output_sample(core_l, &mut discard);
    let clean_core_r = sanitize_output_sample(core_r, &mut discard);
    let clean_wet_l = sanitize_output_sample(wet_l, &mut discard);
    let clean_wet_r = sanitize_output_sample(wet_r, &mut discard);
    tel.xfade_prev_out = [clean_l, clean_r];
    tel.xfade_prev_core = [clean_core_l, clean_core_r];
    tel.xfade_prev_wet = [clean_wet_l, clean_wet_r];
    tel.last_core_lr = [clean_core_l, clean_core_r];
    tel.last_transport_wet_lr = [clean_wet_l, clean_wet_r];
    tel.dirty = true;
    (clean_l, clean_r)
}
