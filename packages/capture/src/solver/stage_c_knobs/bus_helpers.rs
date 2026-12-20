#![forbid(unsafe_code)]
//! `ControlBusAfarsV5Wire` resting reset, physical/switch stem coordinate parsing, `<f4` coreset PCM
//! decoding, and `StarCenter` Quad-LFO physics projection helpers (`solver::stage_c_knobs::bus_helpers`).

use std::collections::BTreeMap;

use dnam_engine::schema::{ControlKind, DnamError};
use dnam_kernels::f32_to_fp16;
use dnam_train::control::PanamaSampleRow;
use dnam_vm::bin::{
    AFARS_FLAG_LOG_INERTIA, AFARS_FLAG_QUAD_LFO, ControlBusAfarsV5Wire, DnamBinBuildInput,
    DnamBinView, encode_dnam_bin,
};
use zerocopy::FromBytes;
use zerocopy::byteorder::little_endian::{F32, U16};

use super::map_stage_err;
use super::panama_rows::build_panama_sample_rows_from_fitted_bus;
use crate::proj::schema::DnamProjManifest;

/// Clears unified Arena 0 `ControlBusAfarsV5Wire` back to resting inactive default while preserving
/// every other arena byte bit-for-bit.
pub(crate) fn clear_dnam_bin_control_bus_state(dnam_bin: &mut Vec<u8>) -> Result<(), DnamError> {
    let view = DnamBinView::parse(dnam_bin).map_err(map_stage_err)?;
    let mut a0 = *view.arena0;
    a0.control_bus = ControlBusAfarsV5Wire::inactive_default();
    *dnam_bin = encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: view.header.reference_sample_rate_hz.get(),
        header_flags: view.header.flags.get(),
        ext_ring_pow2_frames: view.runtime_meta.ext_ring_pow2_frames,
        ext_ring_lines: view.runtime_meta.ext_ring_lines,
        ext_ring_format: view.runtime_meta.ext_ring_format,
        declared_max_delay_48k: view.runtime_meta.declared_max_delay_48k.get(),
        dc_blocker_pole_5hz: view.runtime_meta.dc_blocker_pole_5hz.get(),
        tail_time_ms: view.runtime_meta.tail_time_ms.get(),
        switch_xfade_samples: view.runtime_meta.switch_xfade_samples.get(),
        content_hash_prefix: view.runtime_meta.content_hash_prefix,
        controls: view.control_descriptors,
        tsyn: view.tsyn_entries,
        arena0: &a0,
        arena1: view.arena1,
        arena2: view.arena2,
        arena3: view.arena3,
    })
    .map_err(map_stage_err)?;
    Ok(())
}

/// Builds `NW-PANAMA` `54-D` sample rows directly from a solved `.dnam-bin` (zero-WAV Path-1
/// vault resume helper).
#[must_use]
pub(crate) fn build_panama_rows_for_dnam_bin(
    manifest: &DnamProjManifest,
    dnam_bin: &[u8],
) -> Vec<PanamaSampleRow> {
    build_panama_sample_rows_from_fitted_bus(manifest, dnam_bin, &BTreeMap::new(), 0)
        .unwrap_or_default()
}

/// Returns the default `StarCenter` (`s = 0`) physical/index control vector `[0..P]` from `manifest`.
#[must_use]
pub fn star_center_control_values(manifest: &DnamProjManifest) -> Vec<f32> {
    manifest
        .base
        .controls_schema
        .iter()
        .map(|ctrl| match ctrl.kind {
            ControlKind::Range => ctrl.default.as_f64().unwrap_or(0.0) as f32,
            ControlKind::Switch => {
                let def_str = ctrl.default.as_str().unwrap_or("");
                let idx = ctrl
                    .declared_options
                    .as_ref()
                    .and_then(|opts| opts.iter().position(|o| o == def_str))
                    .unwrap_or(0);
                idx as f32
            }
        })
        .collect()
}

/// Decodes little-endian `fp32` (`<f4`) interleaved PCM bytes (`INPC` or `STMC`) into `[L, R]` frames.
#[must_use]
pub fn decode_coreset_lr(bytes_fp32: &[u8], channels: usize) -> Vec<[f32; 2]> {
    let ch = channels.max(1);
    let bytes_per_frame = ch * 4;
    let n_frames = bytes_fp32.len() / bytes_per_frame;
    let raw = &bytes_fp32[..n_frames * bytes_per_frame];
    let Ok(words) = <[F32]>::ref_from_bytes(raw) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let base = f * ch;
        let l = words[base].get();
        let r = if ch >= 2 { words[base + 1].get() } else { l };
        out.push([
            if l.is_finite() { l } else { 0.0 },
            if r.is_finite() { r } else { 0.0 },
        ]);
    }
    out
}

pub(crate) fn parse_stem_control_values(
    manifest: &DnamProjManifest,
    controls_meta: &BTreeMap<String, serde_json::Value>,
    base_ctrls: &[f32],
) -> Vec<f32> {
    let mut out = base_ctrls.to_vec();
    for (p, ctrl) in manifest.base.controls_schema.iter().enumerate() {
        let Some(val) = controls_meta.get(&ctrl.id) else {
            continue;
        };
        match ctrl.kind {
            ControlKind::Range => {
                if let Some(v) = val.as_f64()
                    && v.is_finite()
                {
                    out[p] = v as f32;
                }
            }
            ControlKind::Switch => {
                if let Some(opt_name) = val.as_str()
                    && let Some(idx) = ctrl
                        .declared_options
                        .as_ref()
                        .and_then(|opts| opts.iter().position(|o| o == opt_name))
                {
                    out[p] = idx as f32;
                } else if let Some(v) = val.as_f64()
                    && v.is_finite()
                {
                    out[p] = v.round().max(0.0) as f32;
                }
            }
        }
    }
    out
}

/// Projects data-driven `StarCenter` extracted Quad-LFO rates, skews, active bitmask, and
/// brake/inertia slew coefficients from `manifest.stems_registry` onto `ControlBusAfarsV5Wire`
/// (`REQ-1.6`, `REQ-1.9`).
pub(super) fn apply_extracted_lfo_physics_to_control_bus(
    manifest: &DnamProjManifest,
    bus: &mut ControlBusAfarsV5Wire,
) -> bool {
    let Some(star) = manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_star_center)
    else {
        return false;
    };
    let Some(ep) = star.extracted_physics.as_ref() else {
        return false;
    };
    if ep.lfo_freqs_hz.is_empty() {
        return false;
    }

    let mut active_mask = 0_u8;
    for j in 0..4 {
        let hz = ep.lfo_freqs_hz.get(j).copied().unwrap_or(0.0);
        if hz.is_finite() && hz > 0.0 {
            bus.hdr.lfo_base_hz[j] = F32::new(hz.clamp(0.01, 16.0));
            active_mask |= 1_u8 << j;
            let key = format!("phys_lfo_skew_{j}");
            let skew = star
                .user_metadata
                .get(&key)
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            let skew_f32 = if skew.is_finite() {
                (skew as f32).clamp(-0.98, 0.98)
            } else {
                0.0
            };
            bus.hdr.lfo_skew_fp16[j] = U16::new(f32_to_fp16(skew_f32));
        } else {
            bus.hdr.lfo_base_hz[j] = F32::new(0.0);
            bus.hdr.lfo_skew_fp16[j] = U16::new(0);
        }
    }
    if active_mask == 0 {
        return false;
    }
    bus.hdr.lfo_active_mask = active_mask & 0x0F;
    bus.hdr.flags |= AFARS_FLAG_QUAD_LFO | AFARS_FLAG_LOG_INERTIA;
    let brake_detected = star
        .user_metadata
        .get("phys_lfo_brake")
        .and_then(|v| v.as_f64())
        .is_some_and(|v| v > 0.5);
    for j in 0..4 {
        if brake_detected {
            bus.hdr.lfo_alpha_up_q8[j] = 144;
            bus.hdr.lfo_alpha_dn_q8[j] = 128;
        } else {
            if bus.hdr.lfo_alpha_up_q8[j] == 0 {
                bus.hdr.lfo_alpha_up_q8[j] = 239;
            }
            if bus.hdr.lfo_alpha_dn_q8[j] == 0 {
                bus.hdr.lfo_alpha_dn_q8[j] = 239;
            }
        }
    }
    true
}
