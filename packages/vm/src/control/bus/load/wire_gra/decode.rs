//! Decoding and validation for `"GRA0"` inline payloads and `"GRA\0"` overflow streams
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use core::mem::size_of;

use zerocopy::FromBytes;
use zerocopy::byteorder::little_endian::U16;

use super::{
    GRA_INLINE_FLAG_HAS_ULTRA_PAYLOAD, GRA_INLINE_MAGIC, GRA_PROFILE_FLAG_FULL_DYN,
    GRA_PROFILE_FLAG_LOG_INERTIA, GRA_PROFILE_FLAG_QUAD_LFO, GRA_PROFILE_FLAG_RAT_DIRECT,
    GRA_STREAM_FLAG_HAS_BASE, GRA_STREAM_FLAG_HAS_ULTRA, GRA_STREAM_MAGIC, GRA_STREAM_VERSION,
    GraInlineScalarsWire, GraProfileWireHeader, GraStreamHeaderWire, QUAD_LFO_EXT_WIRE_BYTES,
    QUAD_LFO_EXT_WIRE_U16_ELEMS, QuadLfoExtWire, decode_fp16_finite, inline_cp1_byte_spans,
    profile_static_prefix_elems, validate_profile_header,
};
use crate::bin::arena_wire::{Arena0ControlBusWire, Arena3ControlBusWire};
use crate::control::gra::{GraBaseWeights, GraTierProfile, GraUltraWeights, GraWeights};
use crate::math::LOG_INERTIA_ALPHA_3K_LUT;
use crate::types::VmError;

fn validate_quad_lfo_ext_wire(ext: &QuadLfoExtWire) -> Result<(), VmError> {
    if !ext.lfo_dphi_train_ext[0].get().is_finite()
        || !ext.lfo_dphi_train_ext[1].get().is_finite()
        || (ext.lfo_active_mask & !0x0F) != 0
        || (ext.lfo_rate_oct_mask & !0x0F) != 0
        || ext._pad != [0, 0]
    {
        return Err(VmError::InvalidCp1Stream);
    }
    let _ = decode_fp16_finite(ext.lfo_skew_ext_fp16[0])?;
    let _ = decode_fp16_finite(ext.lfo_skew_ext_fp16[1])?;
    for &fm_w in &ext.lfo_fm_lt_fp16 {
        let _ = decode_fp16_finite(fm_w)?;
    }
    Ok(())
}

pub(crate) fn decode_profile_block<
    const D_CAP: usize,
    const H_CAP: usize,
    const M_CAP: usize,
    const R_CAP: usize,
>(
    bytes: &[u8],
    out: &mut GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>,
) -> Result<(), VmError> {
    let (hdr, payload_bytes) =
        GraProfileWireHeader::read_from_prefix(bytes).map_err(|_| VmError::InvalidCp1Stream)?;
    let (expected_len, dyn_rows, total_elems) = validate_profile_header(&hdr)?;
    if bytes.len() != expected_len {
        return Err(VmError::InvalidCp1Stream);
    }
    let words = <[U16]>::ref_from_bytes(payload_bytes).map_err(|_| VmError::InvalidCp1Stream)?;
    if words.len() != total_elems {
        return Err(VmError::InvalidCp1Stream);
    }

    let Some(profile) = GraTierProfile::from_u8(hdr.profile_code) else {
        return Err(VmError::InvalidCp1Stream);
    };
    let d = usize::from(hdr.d);
    let h = usize::from(hdr.h);
    let m = usize::from(hdr.m);
    let r_pade = usize::from(hdr.r_pade);
    if d > D_CAP || h > H_CAP || m > M_CAP || r_pade > R_CAP {
        return Err(VmError::InvalidCp1Stream);
    }
    out.clear(profile);
    out.active = true;
    out.xi_dim = hdr.xi_dim;
    out.trust_radius = decode_fp16_finite(hdr.trust_radius_fp16)?;
    out.anchor_margin = decode_fp16_finite(hdr.anchor_margin_fp16)?;
    out.has_rat_direct = (hdr.flags & GRA_PROFILE_FLAG_RAT_DIRECT) != 0;
    let quad_lfo = (hdr.flags & GRA_PROFILE_FLAG_QUAD_LFO) != 0;
    let log_inertia = quad_lfo || (hdr.flags & GRA_PROFILE_FLAG_LOG_INERTIA) != 0;
    out.dyn_gate.quad_lfo_active = quad_lfo;
    out.dyn_gate.log_inertia_active = log_inertia;
    out.dyn_gate.lfo_alpha_up_q8 = [hdr.alpha_up_q8; 4];
    out.dyn_gate.lfo_alpha_dn_q8 = [hdr.alpha_dn_q8; 4];
    if log_inertia {
        out.dyn_gate.alpha_up = LOG_INERTIA_ALPHA_3K_LUT[usize::from(hdr.alpha_up_q8)];
        out.dyn_gate.alpha_dn = LOG_INERTIA_ALPHA_3K_LUT[usize::from(hdr.alpha_dn_q8)];
    } else {
        out.dyn_gate.alpha_up = f32::from(hdr.alpha_up_q8.max(1)) * (1.0_f32 / 255.0_f32);
        out.dyn_gate.alpha_dn = f32::from(hdr.alpha_dn_q8.max(1)) * (1.0_f32 / 255.0_f32);
    }
    out.dyn_gate.lfo_alpha_up_3k = [out.dyn_gate.alpha_up; 4];
    out.dyn_gate.lfo_alpha_dn_3k = [out.dyn_gate.alpha_dn; 4];

    let xi_dim = usize::from(hdr.xi_dim);
    let out_rows = usize::from(hdr.out_rows);
    let active_protos = usize::from(hdr.active_protos);

    let mut idx = 0_usize;
    let read_fp16 = |slice: &[U16], cursor: &mut usize| -> Result<f32, VmError> {
        let v = decode_fp16_finite(slice[*cursor])?;
        *cursor += 1;
        Ok(v)
    };

    for r in 0..d {
        for c in 0..xi_dim {
            out.w_in[r][c] = read_fp16(words, &mut idx)?;
        }
    }
    for r in 0..h {
        for c in 0..d {
            out.w_g[r][c] = read_fp16(words, &mut idx)?;
        }
    }
    for r in 0..h {
        for c in 0..d {
            out.w_v[r][c] = read_fp16(words, &mut idx)?;
        }
    }
    for r in 0..d {
        for c in 0..h {
            out.w_o[r][c] = read_fp16(words, &mut idx)?;
        }
    }
    for r in 0..r_pade {
        for c in 0..d {
            out.w_den[r][c] = read_fp16(words, &mut idx)?;
        }
    }
    for k in 0..m {
        for c in 0..d {
            out.w_num[k][c] = read_fp16(words, &mut idx)?;
        }
    }
    for k in 1..active_protos {
        for o in 0..out_rows {
            out.v_proto[k][o] = read_fp16(words, &mut idx)?;
        }
    }
    if quad_lfo {
        let ext_start = idx * 2;
        let (ext, _) = QuadLfoExtWire::read_from_prefix(&payload_bytes[ext_start..])
            .map_err(|_| VmError::InvalidCp1Stream)?;
        validate_quad_lfo_ext_wire(&ext)?;
        idx += QUAD_LFO_EXT_WIRE_U16_ELEMS;

        out.dyn_gate.lfo_dphi_train_ext = [
            ext.lfo_dphi_train_ext[0].get(),
            ext.lfo_dphi_train_ext[1].get(),
        ];
        out.dyn_gate.lfo_skew_ext = [
            decode_fp16_finite(ext.lfo_skew_ext_fp16[0])?.clamp(-1.0, 1.0),
            decode_fp16_finite(ext.lfo_skew_ext_fp16[1])?.clamp(-1.0, 1.0),
        ];
        out.dyn_gate.lfo_alpha_up_q8 = ext.lfo_alpha_up_q8;
        out.dyn_gate.lfo_alpha_dn_q8 = ext.lfo_alpha_dn_q8;
        for j in 0..4 {
            out.dyn_gate.lfo_alpha_up_3k[j] =
                LOG_INERTIA_ALPHA_3K_LUT[usize::from(ext.lfo_alpha_up_q8[j])];
            out.dyn_gate.lfo_alpha_dn_3k[j] =
                LOG_INERTIA_ALPHA_3K_LUT[usize::from(ext.lfo_alpha_dn_q8[j])];
        }
        out.dyn_gate.alpha_up = out.dyn_gate.lfo_alpha_up_3k[0];
        out.dyn_gate.alpha_dn = out.dyn_gate.lfo_alpha_dn_3k[0];
        out.dyn_gate.lfo_active_mask = ext.lfo_active_mask;
        out.dyn_gate.lfo_rate_oct_mask = ext.lfo_rate_oct_mask;
        for (dst, &w_fp16) in out
            .dyn_gate
            .lfo_fm_lt
            .iter_mut()
            .zip(ext.lfo_fm_lt_fp16.iter())
        {
            *dst = decode_fp16_finite(w_fp16)?;
        }

        for c in 0..d {
            out.dyn_gate.lfo_rate_knob[c] = read_fp16(words, &mut idx)?;
        }
        for j in 0..3 {
            for c in 0..d {
                out.dyn_gate.lfo_rate_knobs_ext[j][c] = read_fp16(words, &mut idx)?;
            }
        }
        for slot in &mut out.dyn_gate.w_lfo_base {
            *slot = read_fp16(words, &mut idx)?;
        }
        for slot in &mut out.dyn_gate.w_lfo_base_ext {
            *slot = read_fp16(words, &mut idx)?;
        }
        for i in 0..4 {
            for c in 0..d {
                out.dyn_gate.w_knob_lfo[i][c] = read_fp16(words, &mut idx)?;
            }
        }
        for i in 0..4 {
            for c in 0..d {
                out.dyn_gate.w_knob_lfo_ext[i][c] = read_fp16(words, &mut idx)?;
            }
        }
        for slot in &mut out.dyn_gate.w_env_base {
            *slot = read_fp16(words, &mut idx)?;
        }
        for i in 0..4 {
            for c in 0..d {
                out.dyn_gate.w_knob_env[i][c] = read_fp16(words, &mut idx)?;
            }
        }
        for slot in &mut out.dyn_gate.env_pade_den {
            *slot = read_fp16(words, &mut idx)?.max(0.0);
        }
        for o in 0..dyn_rows {
            for j in 0..4 {
                out.dyn_gate.dyn_to_out[o][j] = read_fp16(words, &mut idx)?;
            }
            for j in 0..4 {
                out.dyn_gate.dyn_to_out_lfo_ext[o][j] = read_fp16(words, &mut idx)?;
            }
            for j in 0..4 {
                out.dyn_gate.dyn_to_out[o][4 + j] = read_fp16(words, &mut idx)?;
            }
        }
    } else if dyn_rows > 0 || (hdr.flags & GRA_PROFILE_FLAG_FULL_DYN) != 0 {
        for slot in &mut out.dyn_gate.w_lfo_base {
            *slot = read_fp16(words, &mut idx)?;
        }
        for i in 0..4 {
            for c in 0..d {
                out.dyn_gate.w_knob_lfo[i][c] = read_fp16(words, &mut idx)?;
            }
        }
        for c in 0..d {
            out.dyn_gate.lfo_rate_knob[c] = read_fp16(words, &mut idx)?;
        }
        for slot in &mut out.dyn_gate.w_env_base {
            *slot = read_fp16(words, &mut idx)?;
        }
        for i in 0..4 {
            for c in 0..d {
                out.dyn_gate.w_knob_env[i][c] = read_fp16(words, &mut idx)?;
            }
        }
        for slot in &mut out.dyn_gate.env_pade_den {
            *slot = read_fp16(words, &mut idx)?.max(0.0);
        }
        for o in 0..dyn_rows {
            for j in 0..8 {
                out.dyn_gate.dyn_to_out[o][j] = read_fp16(words, &mut idx)?;
            }
        }
    }
    if out.has_rat_direct {
        for o in 0..out_rows {
            for k in 0..m {
                out.w_rat_direct[o][k] = read_fp16(words, &mut idx)?;
            }
        }
    }
    out.enforce_anchor_invariant();
    out.dyn_gate.rebuild_active_dyn_rows();
    Ok(())
}

pub(crate) fn validate_profile_block(
    bytes: &[u8],
    expect_ultra: Option<bool>,
) -> Result<(), VmError> {
    let (hdr, payload_bytes) =
        GraProfileWireHeader::read_from_prefix(bytes).map_err(|_| VmError::InvalidCp1Stream)?;
    let is_ultra = hdr.profile_code == GraTierProfile::Ultra as u8;
    if let Some(want_ultra) = expect_ultra
        && is_ultra != want_ultra
    {
        return Err(VmError::InvalidCp1Stream);
    }
    let (expected_len, _, total_elems) = validate_profile_header(&hdr)?;
    if bytes.len() != expected_len {
        return Err(VmError::InvalidCp1Stream);
    }
    let words = <[U16]>::ref_from_bytes(payload_bytes).map_err(|_| VmError::InvalidCp1Stream)?;
    if words.len() != total_elems {
        return Err(VmError::InvalidCp1Stream);
    }
    if (hdr.flags & GRA_PROFILE_FLAG_QUAD_LFO) != 0 {
        let dyn_start = profile_static_prefix_elems(&hdr);
        for &w in &words[..dyn_start] {
            let _ = decode_fp16_finite(w)?;
        }
        let ext_start_byte = dyn_start * 2;
        if payload_bytes.len() < ext_start_byte + QUAD_LFO_EXT_WIRE_BYTES {
            return Err(VmError::InvalidCp1Stream);
        }
        let (ext, _) = QuadLfoExtWire::read_from_prefix(&payload_bytes[ext_start_byte..])
            .map_err(|_| VmError::InvalidCp1Stream)?;
        validate_quad_lfo_ext_wire(&ext)?;
        for &w in &words[dyn_start + QUAD_LFO_EXT_WIRE_U16_ELEMS..] {
            let _ = decode_fp16_finite(w)?;
        }
    } else {
        for &w in words {
            let _ = decode_fp16_finite(w)?;
        }
    }
    Ok(())
}

/// Validates inline `"GRA0"` header and payload in `arena0.control_bus_lite` (+ optional `arena3`).
///
/// Inline `"GRA0"` supports either a compact base (`Lite..Pro`) payload in `gra_lite[768]`
/// (`flags == 0`) or a compact Ultra delta `<= 2,432 B` in `gra_ultra_delta[2_432]`
/// (`GRA_INLINE_FLAG_HAS_ULTRA_PAYLOAD`, requiring `a3_cb.is_some()`). Dense Ultra models
/// (`active_protos >= 2`, `>= 2,486 B`) and dual base+ultra payloads use `"GRA\0"` overflow in
/// `shared_controls` (`cp1_overflow`).
pub fn validate_inline_gra0(
    a0_cb: &Arena0ControlBusWire,
    a3_cb: Option<&Arena3ControlBusWire>,
) -> Result<(), VmError> {
    let hdr = GraInlineScalarsWire::read_from_bytes(&a0_cb.reserved_gra_scalars)
        .map_err(|_| VmError::InvalidArenaHeader)?;
    let Some(hdr_profile) = GraTierProfile::from_u8(hdr.profile_code) else {
        return Err(VmError::InvalidArenaHeader);
    };
    if hdr.magic != GRA_INLINE_MAGIC
        || (hdr.flags & !GRA_INLINE_FLAG_HAS_ULTRA_PAYLOAD) != 0
        || usize::from(hdr.xi_dim) > crate::control::gra::GRA_MAX_XI
        || hdr.payload_blocks_pad != 0
        || hdr.reserved_u16.get() != 0
    {
        return Err(VmError::InvalidArenaHeader);
    }
    let trust =
        decode_fp16_finite(hdr.trust_radius_fp16).map_err(|_| VmError::InvalidArenaHeader)?;
    let anchor =
        decode_fp16_finite(hdr.anchor_margin_fp16).map_err(|_| VmError::InvalidArenaHeader)?;
    if !(crate::control::gra::TRUST_RAD_MIN..=crate::control::gra::TRUST_RAD_MAX).contains(&trust)
        || !(crate::control::gra::ANCHOR_MARGIN_MIN..=crate::control::gra::ANCHOR_MARGIN_MAX)
            .contains(&anchor)
    {
        return Err(VmError::InvalidArenaHeader);
    }

    let (cp1_base_bytes, cp1_ultra_bytes) = inline_cp1_byte_spans(a0_cb)?;
    let payload_len = usize::from(hdr.payload_bytes.get());
    if (hdr.flags & GRA_INLINE_FLAG_HAS_ULTRA_PAYLOAD) == 0 {
        if hdr_profile == GraTierProfile::Ultra {
            return Err(VmError::InvalidArenaHeader);
        }
        let start = (cp1_base_bytes + 1) & !1;
        let end = start
            .checked_add(payload_len)
            .ok_or(VmError::InvalidArenaHeader)?;
        if end > a0_cb.gra_lite.len() {
            return Err(VmError::InvalidArenaHeader);
        }
        validate_profile_block(&a0_cb.gra_lite[start..end], Some(false))
            .map_err(|_| VmError::InvalidArenaHeader)?;
    } else {
        let a3 = a3_cb.ok_or(VmError::InvalidArenaHeader)?;
        if hdr_profile != GraTierProfile::Ultra {
            return Err(VmError::InvalidArenaHeader);
        }
        let start = (cp1_ultra_bytes + 1) & !1;
        let end = start
            .checked_add(payload_len)
            .ok_or(VmError::InvalidArenaHeader)?;
        if end > a3.gra_ultra_delta.len() {
            return Err(VmError::InvalidArenaHeader);
        }
        validate_profile_block(&a3.gra_ultra_delta[start..end], Some(true))
            .map_err(|_| VmError::InvalidArenaHeader)?;
    }
    Ok(())
}

/// Validates an overflow `"GRA\0"` stream (`GraStreamHeaderWire` + `base` / `ultra` profile blocks).
pub fn validate_overflow_gra_stream(bytes: &[u8]) -> Result<(), VmError> {
    let (hdr, rem) =
        GraStreamHeaderWire::read_from_prefix(bytes).map_err(|_| VmError::InvalidCp1Stream)?;
    if hdr.magic != GRA_STREAM_MAGIC
        || hdr.version.get() != GRA_STREAM_VERSION
        || (hdr.flags.get() & !(GRA_STREAM_FLAG_HAS_BASE | GRA_STREAM_FLAG_HAS_ULTRA)) != 0
    {
        return Err(VmError::InvalidCp1Stream);
    }
    let has_base = (hdr.flags.get() & GRA_STREAM_FLAG_HAS_BASE) != 0;
    let has_ultra = (hdr.flags.get() & GRA_STREAM_FLAG_HAS_ULTRA) != 0;
    let base_len = hdr.base_bytes.get() as usize;
    let ultra_len = hdr.ultra_bytes.get() as usize;
    if (!has_base && base_len != 0) || (!has_ultra && ultra_len != 0) || (!has_base && !has_ultra) {
        return Err(VmError::InvalidCp1Stream);
    }
    let total = base_len
        .checked_add(ultra_len)
        .ok_or(VmError::InvalidCp1Stream)?;
    if rem.len() != total {
        return Err(VmError::InvalidCp1Stream);
    }
    if has_base {
        validate_profile_block(&rem[..base_len], Some(false))?;
    }
    if has_ultra {
        validate_profile_block(&rem[base_len..base_len + ultra_len], Some(true))?;
    }
    Ok(())
}

/// Extracts optional trailing `"GRA\0"` slice from `view.cp1_overflow`.
#[must_use]
pub fn extract_overflow_gra_slice(cp1_overflow: &[u8]) -> Option<&[u8]> {
    if cp1_overflow.starts_with(&GRA_STREAM_MAGIC) {
        return Some(cp1_overflow);
    }
    let (cp1_hdr, rem) = crate::bin::Cp1StreamHeaderWire::read_from_prefix(cp1_overflow).ok()?;
    if cp1_hdr.magic != crate::bin::CP1_STREAM_MAGIC {
        return None;
    }
    let count = usize::from(cp1_hdr.count.get());
    let dir_len = count.checked_mul(4)?;
    let (dir_bytes, payload) = rem.split_at_checked(dir_len)?;
    let entries = <[crate::bin::Cp1StreamDirEntryWire]>::ref_from_bytes(dir_bytes).ok()?;
    let mut base_bytes = 0_usize;
    let mut ultra_bytes = 0_usize;
    for entry in entries {
        let lanes = usize::from(entry.raw_kl & 0b11);
        base_bytes += 4 * (9 * lanes + 4);
        if (cp1_hdr.flags & crate::bin::CP1_STREAM_FLAG_HAS_ULTRA) != 0 {
            ultra_bytes += 4 * (8 * lanes + 4);
        }
    }
    let end = base_bytes.checked_add(ultra_bytes)?;
    let tail = payload.get(end..)?;
    if tail.is_empty() { None } else { Some(tail) }
}

/// Decodes `"GRA\0"` (overflow stream) and/or `"GRA0"` (inline arena scalars) into `base` and
/// optional `ultra` runtime weights (`0` heap allocations).
///
/// Inline `"GRA0"` supports compact `base` payloads in `gra_lite` (`<= 768 B`) or compact
/// `ultra` payloads (`<= 2,432 B`, requiring `a3_cb.is_some()`), while dense `Ultra` models
/// (`active_protos >= 2`, `>= 2,486 B`) and dual `base + ultra` containers use `"GRA\0"`.
pub fn decode_gra_weights(
    a0_cb: &Arena0ControlBusWire,
    a3_cb: Option<&Arena3ControlBusWire>,
    cp1_overflow: &[u8],
    base_out: &mut GraBaseWeights,
    ultra_out: &mut GraUltraWeights,
    has_ultra_out: &mut bool,
) -> Result<(), VmError> {
    base_out.clear(GraTierProfile::Lite);
    ultra_out.clear(GraTierProfile::Ultra);
    *has_ultra_out = false;

    if let Some(gra_bytes) = extract_overflow_gra_slice(cp1_overflow) {
        validate_overflow_gra_stream(gra_bytes)?;
        let (hdr, rem) = GraStreamHeaderWire::read_from_prefix(gra_bytes)
            .map_err(|_| VmError::InvalidCp1Stream)?;
        let base_len = hdr.base_bytes.get() as usize;
        let ultra_len = hdr.ultra_bytes.get() as usize;
        if (hdr.flags.get() & GRA_STREAM_FLAG_HAS_BASE) != 0 {
            decode_profile_block(&rem[..base_len], base_out)?;
        }
        if (hdr.flags.get() & GRA_STREAM_FLAG_HAS_ULTRA) != 0 && a3_cb.is_some() {
            decode_profile_block(&rem[base_len..base_len + ultra_len], ultra_out)?;
            *has_ultra_out = true;
        }
        return Ok(());
    }

    if a0_cb.reserved_gra_scalars[..4] == GRA_INLINE_MAGIC {
        validate_inline_gra0(a0_cb, a3_cb)?;
        let hdr = GraInlineScalarsWire::read_from_bytes(&a0_cb.reserved_gra_scalars)
            .map_err(|_| VmError::InvalidArenaHeader)?;
        let (cp1_base_bytes, cp1_ultra_bytes) = inline_cp1_byte_spans(a0_cb)?;
        let payload_len = usize::from(hdr.payload_bytes.get());
        if (hdr.flags & GRA_INLINE_FLAG_HAS_ULTRA_PAYLOAD) == 0 {
            let start = (cp1_base_bytes + 1) & !1;
            decode_profile_block(&a0_cb.gra_lite[start..start + payload_len], base_out)?;
        } else {
            let a3 = a3_cb.ok_or(VmError::InvalidArenaHeader)?;
            let start = (cp1_ultra_bytes + 1) & !1;
            decode_profile_block(&a3.gra_ultra_delta[start..start + payload_len], ultra_out)?;
            *has_ultra_out = true;
        }
    }
    let _ = size_of::<GraProfileWireHeader>();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bin::DnamBinBuildInput;

    #[test]
    fn test_validate_overflow_gra_stream_rejects_truncated_and_bad_flags() {
        assert_eq!(
            validate_overflow_gra_stream(&[]),
            Err(VmError::InvalidCp1Stream)
        );
        let bad_flags = [b'G', b'R', b'A', 0, 1, 0, 0x04, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(
            validate_overflow_gra_stream(&bad_flags),
            Err(VmError::InvalidCp1Stream)
        );
        let a0 = DnamBinBuildInput::default_arena0_lite().control_bus_lite;
        assert_eq!(extract_overflow_gra_slice(&[]), None);
        assert!(inline_cp1_byte_spans(&a0).is_ok());
    }
}
