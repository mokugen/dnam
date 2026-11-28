//! `zerocopy 0.8` dual-envelope `ControlBus v4 (GRA)` wire validation, decoding, and encoding
//! (`"GRA0"` inline inside `reserved_gra_scalars[16]` + `gra_lite[768]` + `gra_ultra_delta[2_432]`,
//! and `"GRA\0"` stream inside `shared_controls`/`cp1_overflow`, `#![no_std]`, `!alloc`,
//! `#![forbid(unsafe_code)]`, zero `FDIV`/`libm`).

#![forbid(unsafe_code)]

use core::mem::size_of;

use zerocopy::byteorder::little_endian::{U16, U32};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::bin::arena_wire::{Arena0ControlBusWire, Arena3ControlBusWire};
use crate::control::gra::{
    ANCHOR_MARGIN_MAX, ANCHOR_MARGIN_MIN, GRA_DYN_WIRE_SLOTS, GRA_MAX_XI, GRA_OUT_DELTA_DIM,
    GraBaseWeights, GraTierProfile, GraUltraWeights, GraWeights, TRUST_RAD_MAX, TRUST_RAD_MIN,
};
use crate::math::{f32_to_fp16, fp16_to_f32};
use crate::types::VmError;

/// Inline `"GRA0"` magic stored in `Arena0ControlBusWire::reserved_gra_scalars[0..4]`.
pub const GRA_INLINE_MAGIC: [u8; 4] = *b"GRA0";
/// Overflow stream `"GRA\0"` magic stored inside `DnamBinView::cp1_overflow`.
pub const GRA_STREAM_MAGIC: [u8; 4] = *b"GRA\0";

pub const GRA_STREAM_VERSION: u16 = 1;
pub const GRA_INLINE_FLAG_HAS_ULTRA_PAYLOAD: u8 = 1 << 0;
pub const GRA_STREAM_FLAG_HAS_BASE: u16 = 1 << 0;
pub const GRA_STREAM_FLAG_HAS_ULTRA: u16 = 1 << 1;
pub const GRA_PROFILE_FLAG_RAT_DIRECT: u8 = 1 << 0;
pub const GRA_PROFILE_FLAG_FULL_DYN: u8 = 1 << 1;

/// `16 B` inline `GRA` scalar header occupying `Arena0ControlBusWire::reserved_gra_scalars`.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct GraInlineScalarsWire {
    pub magic: [u8; 4],
    pub profile_code: u8,
    pub flags: u8,
    pub xi_dim: u8,
    pub payload_blocks_pad: u8,
    pub payload_bytes: U16,
    pub reserved_u16: U16,
    pub trust_radius_fp16: U16,
    pub anchor_margin_fp16: U16,
}

/// `16 B` overflow `"GRA\0"` stream header inside `shared_controls` (`view.cp1_overflow`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct GraStreamHeaderWire {
    pub magic: [u8; 4],
    pub version: U16,
    pub flags: U16,
    pub base_bytes: U32,
    pub ultra_bytes: U32,
}

/// `16 B` per-profile header shared by inline `"GRA0"` payloads and overflow `"GRA\0"` blocks.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct GraProfileWireHeader {
    pub profile_code: u8,
    pub xi_dim: u8,
    pub d: u8,
    pub h: u8,
    pub m: u8,
    pub r_pade: u8,
    pub out_rows: u8,
    pub flags: u8,
    pub active_protos: u8,
    pub alpha_up_q8: u8,
    pub alpha_dn_q8: u8,
    pub dyn_rows: u8,
    pub trust_radius_fp16: U16,
    pub anchor_margin_fp16: U16,
}

const _: () = assert!(size_of::<GraInlineScalarsWire>() == 16);
const _: () = assert!(size_of::<GraStreamHeaderWire>() == 16);
const _: () = assert!(size_of::<GraProfileWireHeader>() == 16);

#[inline]
fn decode_fp16_finite(bits: U16) -> Result<f32, VmError> {
    let val = fp16_to_f32(bits.get());
    if val.is_finite() {
        Ok(val)
    } else {
        Err(VmError::InvalidCp1Stream)
    }
}

/// Returns total `(base_bytes, ultra_bytes)` consumed in `gra_lite` / `gra_ultra_delta`
/// by the inline `cp1_dir` contributors.
pub fn inline_cp1_byte_spans(a0_cb: &Arena0ControlBusWire) -> Result<(usize, usize), VmError> {
    let count = usize::from(a0_cb.cp1_dir.cp1_dir_count.get());
    if count > 8 || a0_cb.cp1_dir.flags.get() != 0 {
        return Err(VmError::InvalidArenaHeader);
    }
    let mut base_bytes = 0_usize;
    let mut ultra_bytes = 0_usize;
    for i in 0..count {
        let [_c_idx, kl, _aux] = a0_cb.cp1_dir.entries[i];
        let lanes = usize::from(kl & 0x0F);
        if !(1..=3).contains(&lanes) {
            return Err(VmError::InvalidArenaHeader);
        }
        base_bytes += 4 * (9 * lanes + 4);
        ultra_bytes += 4 * (8 * lanes + 4);
    }
    Ok((base_bytes, ultra_bytes))
}

fn validate_profile_header(hdr: &GraProfileWireHeader) -> Result<(usize, usize, usize), VmError> {
    let Some(profile) = GraTierProfile::from_u8(hdr.profile_code) else {
        return Err(VmError::InvalidCp1Stream);
    };
    let (prof_d, prof_h, prof_m, prof_r) = profile.dims();
    let d = usize::from(hdr.d);
    let h = usize::from(hdr.h);
    let m = usize::from(hdr.m);
    let r_pade = usize::from(hdr.r_pade);
    let xi_dim = usize::from(hdr.xi_dim);
    let out_rows = usize::from(hdr.out_rows);
    let active_protos = usize::from(hdr.active_protos);
    let dyn_rows = usize::from(hdr.dyn_rows);

    if xi_dim > GRA_MAX_XI
        || d == 0
        || (d & 3) != 0
        || d > prof_d
        || h == 0
        || h > prof_h
        || m != prof_m
        || r_pade != prof_r
        || out_rows == 0
        || out_rows > GRA_OUT_DELTA_DIM
        || active_protos == 0
        || active_protos > m
        || (hdr.flags & !(GRA_PROFILE_FLAG_RAT_DIRECT | GRA_PROFILE_FLAG_FULL_DYN)) != 0
        || dyn_rows > out_rows
    {
        return Err(VmError::InvalidCp1Stream);
    }

    let trust = decode_fp16_finite(hdr.trust_radius_fp16)?;
    let anchor = decode_fp16_finite(hdr.anchor_margin_fp16)?;
    if !(TRUST_RAD_MIN..=TRUST_RAD_MAX).contains(&trust)
        || !(ANCHOR_MARGIN_MIN..=ANCHOR_MARGIN_MAX).contains(&anchor)
    {
        return Err(VmError::InvalidCp1Stream);
    }

    let w_in_elems = d * xi_dim;
    let swiglu_elems = 2 * h * d + d * h;
    let pade_elems = r_pade * d + m * d;
    let proto_elems = (active_protos - 1) * out_rows;
    let dyn_elems = if dyn_rows > 0 || (hdr.flags & GRA_PROFILE_FLAG_FULL_DYN) != 0 {
        4 + 4 * d + d + 4 + 4 * d + 4 + dyn_rows * 8
    } else {
        0
    };
    let rat_dir_elems = if (hdr.flags & GRA_PROFILE_FLAG_RAT_DIRECT) != 0 {
        out_rows * m
    } else {
        0
    };
    let total_elems =
        w_in_elems + swiglu_elems + pade_elems + proto_elems + dyn_elems + rat_dir_elems;
    Ok((
        size_of::<GraProfileWireHeader>() + total_elems * 2,
        dyn_rows,
        total_elems,
    ))
}

fn decode_profile_block<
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
    out.dyn_gate.alpha_up = f32::from(hdr.alpha_up_q8.max(1)) * (1.0_f32 / 255.0_f32);
    out.dyn_gate.alpha_dn = f32::from(hdr.alpha_dn_q8.max(1)) * (1.0_f32 / 255.0_f32);

    let d = usize::from(hdr.d);
    let h = usize::from(hdr.h);
    let m = usize::from(hdr.m);
    let r_pade = usize::from(hdr.r_pade);
    let xi_dim = usize::from(hdr.xi_dim);
    let out_rows = usize::from(hdr.out_rows);
    let active_protos = usize::from(hdr.active_protos);

    let mut idx = 0_usize;
    let mut next_f32 = || -> Result<f32, VmError> {
        let v = decode_fp16_finite(words[idx])?;
        idx += 1;
        Ok(v)
    };

    for r in 0..d {
        for c in 0..xi_dim {
            out.w_in[r][c] = next_f32()?;
        }
    }
    for r in 0..h {
        for c in 0..d {
            out.w_g[r][c] = next_f32()?;
        }
    }
    for r in 0..h {
        for c in 0..d {
            out.w_v[r][c] = next_f32()?;
        }
    }
    for r in 0..d {
        for c in 0..h {
            out.w_o[r][c] = next_f32()?;
        }
    }
    for r in 0..r_pade {
        for c in 0..d {
            out.w_den[r][c] = next_f32()?;
        }
    }
    for k in 0..m {
        for c in 0..d {
            out.w_num[k][c] = next_f32()?;
        }
    }
    for k in 1..active_protos {
        for o in 0..out_rows {
            out.v_proto[k][o] = next_f32()?;
        }
    }
    if dyn_rows > 0 || (hdr.flags & GRA_PROFILE_FLAG_FULL_DYN) != 0 {
        for slot in &mut out.dyn_gate.w_lfo_base {
            *slot = next_f32()?;
        }
        for i in 0..4 {
            for c in 0..d {
                out.dyn_gate.w_knob_lfo[i][c] = next_f32()?;
            }
        }
        for c in 0..d {
            out.dyn_gate.lfo_rate_knob[c] = next_f32()?;
        }
        for slot in &mut out.dyn_gate.w_env_base {
            *slot = next_f32()?;
        }
        for i in 0..4 {
            for c in 0..d {
                out.dyn_gate.w_knob_env[i][c] = next_f32()?;
            }
        }
        for slot in &mut out.dyn_gate.env_pade_den {
            *slot = next_f32()?.max(0.0);
        }
        for o in 0..dyn_rows {
            for j in 0..8 {
                out.dyn_gate.dyn_to_out[o][j] = next_f32()?;
            }
        }
    }
    if out.has_rat_direct {
        for o in 0..out_rows {
            for k in 0..m {
                out.w_rat_direct[o][k] = next_f32()?;
            }
        }
    }
    out.enforce_anchor_invariant();
    Ok(())
}

fn validate_profile_block(bytes: &[u8], expect_ultra: Option<bool>) -> Result<(), VmError> {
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
    for &w in words {
        let _ = decode_fp16_finite(w)?;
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
        || usize::from(hdr.xi_dim) > GRA_MAX_XI
        || hdr.payload_blocks_pad != 0
        || hdr.reserved_u16.get() != 0
    {
        return Err(VmError::InvalidArenaHeader);
    }
    let trust =
        decode_fp16_finite(hdr.trust_radius_fp16).map_err(|_| VmError::InvalidArenaHeader)?;
    let anchor =
        decode_fp16_finite(hdr.anchor_margin_fp16).map_err(|_| VmError::InvalidArenaHeader)?;
    if !(TRUST_RAD_MIN..=TRUST_RAD_MAX).contains(&trust)
        || !(ANCHOR_MARGIN_MIN..=ANCHOR_MARGIN_MAX).contains(&anchor)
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
    Ok(())
}

fn active_dyn_rows_count<
    const D_CAP: usize,
    const H_CAP: usize,
    const M_CAP: usize,
    const R_CAP: usize,
>(
    w: &GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>,
    out_rows: usize,
    full_dyn: bool,
) -> usize {
    let dg = &w.dyn_gate;
    let has_any = dg.w_lfo_base.iter().any(|&v| v != 0.0)
        || dg.w_env_base.iter().any(|&v| v != 0.0)
        || dg.w_knob_lfo.iter().any(|r| r.iter().any(|&v| v != 0.0))
        || dg.w_knob_env.iter().any(|r| r.iter().any(|&v| v != 0.0))
        || dg.lfo_rate_knob.iter().any(|&v| v != 0.0)
        || dg.env_pade_den.iter().any(|&v| v != 0.0)
        || dg.dyn_to_out[..out_rows]
            .iter()
            .any(|r| r.iter().any(|&v| v != 0.0));
    if !has_any && !full_dyn {
        return 0;
    }
    if full_dyn {
        out_rows
    } else {
        out_rows.min(GRA_DYN_WIRE_SLOTS)
    }
}

/// Computes exact wire byte length for a `GraWeights` profile block (`out_rows = 67`, `dyn_rows`).
#[must_use]
pub fn encoded_profile_block_len<
    const D_CAP: usize,
    const H_CAP: usize,
    const M_CAP: usize,
    const R_CAP: usize,
>(
    w: &GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>,
    out_rows: usize,
    full_dyn: bool,
) -> usize {
    let (d, h, m, r_pade) = w.profile.dims();
    let xi_dim = usize::from(w.xi_dim).min(GRA_MAX_XI);
    let dyn_rows = active_dyn_rows_count(w, out_rows, full_dyn);
    let mut active_protos = 1_usize;
    for k in (1..m).rev() {
        if w.v_proto[k][..out_rows].iter().any(|&v| v != 0.0) {
            active_protos = k + 1;
            break;
        }
    }
    let dyn_elems = if dyn_rows > 0 || full_dyn {
        4 + 4 * d + d + 4 + 4 * d + 4 + dyn_rows * 8
    } else {
        0
    };
    let elems = d * xi_dim
        + 2 * h * d
        + d * h
        + r_pade * d
        + m * d
        + (active_protos - 1) * out_rows
        + dyn_elems
        + if w.has_rat_direct { out_rows * m } else { 0 };
    size_of::<GraProfileWireHeader>() + elems * 2
}

/// Encodes `GraWeights` into a byte slice (`!alloc`), returning total bytes written.
pub fn encode_profile_block_into<
    const D_CAP: usize,
    const H_CAP: usize,
    const M_CAP: usize,
    const R_CAP: usize,
>(
    w: &GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>,
    out_rows: usize,
    full_dyn: bool,
    dst: &mut [u8],
) -> Result<usize, VmError> {
    let needed = encoded_profile_block_len(w, out_rows, full_dyn);
    if dst.len() < needed || out_rows == 0 || out_rows > GRA_OUT_DELTA_DIM {
        return Err(VmError::InsufficientBackingCapacity);
    }
    let (d, h, m, r_pade) = w.profile.dims();
    let xi_dim = usize::from(w.xi_dim).min(GRA_MAX_XI);
    let dyn_rows = active_dyn_rows_count(w, out_rows, full_dyn);
    let mut active_protos = 1_usize;
    for k in (1..m).rev() {
        if w.v_proto[k][..out_rows].iter().any(|&v| v != 0.0) {
            active_protos = k + 1;
            break;
        }
    }
    let mut flags = 0_u8;
    if w.has_rat_direct {
        flags |= GRA_PROFILE_FLAG_RAT_DIRECT;
    }
    if full_dyn {
        flags |= GRA_PROFILE_FLAG_FULL_DYN;
    }
    let hdr = GraProfileWireHeader {
        profile_code: w.profile as u8,
        xi_dim: xi_dim as u8,
        d: d as u8,
        h: h as u8,
        m: m as u8,
        r_pade: r_pade as u8,
        out_rows: out_rows as u8,
        flags,
        active_protos: active_protos as u8,
        alpha_up_q8: (w.dyn_gate.alpha_up.clamp(1.0 / 255.0, 1.0) * 255.0 + 0.5) as u8,
        alpha_dn_q8: (w.dyn_gate.alpha_dn.clamp(1.0 / 255.0, 1.0) * 255.0 + 0.5) as u8,
        dyn_rows: dyn_rows as u8,
        trust_radius_fp16: U16::new(f32_to_fp16(
            w.trust_radius.clamp(TRUST_RAD_MIN, TRUST_RAD_MAX),
        )),
        anchor_margin_fp16: U16::new(f32_to_fp16(
            w.anchor_margin.clamp(ANCHOR_MARGIN_MIN, ANCHOR_MARGIN_MAX),
        )),
    };
    hdr.write_to_prefix(dst)
        .map_err(|_| VmError::InsufficientBackingCapacity)?;
    let words = <[U16]>::mut_from_bytes(&mut dst[size_of::<GraProfileWireHeader>()..needed])
        .map_err(|_| VmError::InsufficientBackingCapacity)?;
    let mut idx = 0_usize;
    let mut push_f32 = |v: f32| {
        words[idx] = U16::new(f32_to_fp16(v));
        idx += 1;
    };
    for r in 0..d {
        for c in 0..xi_dim {
            push_f32(w.w_in[r][c]);
        }
    }
    for r in 0..h {
        for c in 0..d {
            push_f32(w.w_g[r][c]);
        }
    }
    for r in 0..h {
        for c in 0..d {
            push_f32(w.w_v[r][c]);
        }
    }
    for r in 0..d {
        for c in 0..h {
            push_f32(w.w_o[r][c]);
        }
    }
    for r in 0..r_pade {
        for c in 0..d {
            push_f32(w.w_den[r][c]);
        }
    }
    for k in 0..m {
        for c in 0..d {
            push_f32(w.w_num[k][c]);
        }
    }
    for k in 1..active_protos {
        for o in 0..out_rows {
            push_f32(w.v_proto[k][o]);
        }
    }
    if dyn_rows > 0 || full_dyn {
        for &v in &w.dyn_gate.w_lfo_base {
            push_f32(v);
        }
        for i in 0..4 {
            for c in 0..d {
                push_f32(w.dyn_gate.w_knob_lfo[i][c]);
            }
        }
        for c in 0..d {
            push_f32(w.dyn_gate.lfo_rate_knob[c]);
        }
        for &v in &w.dyn_gate.w_env_base {
            push_f32(v);
        }
        for i in 0..4 {
            for c in 0..d {
                push_f32(w.dyn_gate.w_knob_env[i][c]);
            }
        }
        for &v in &w.dyn_gate.env_pade_den {
            push_f32(v);
        }
        for o in 0..dyn_rows {
            for j in 0..8 {
                push_f32(w.dyn_gate.dyn_to_out[o][j]);
            }
        }
    }
    if w.has_rat_direct {
        for o in 0..out_rows {
            for k in 0..m {
                push_f32(w.w_rat_direct[o][k]);
            }
        }
    }
    Ok(needed)
}

/// Encodes a complete `"GRA\0"` overflow stream (`base` + optional `ultra`) into `dst` (`!alloc`).
pub fn encode_overflow_gra_stream_into(
    base: Option<&GraBaseWeights>,
    ultra: Option<&GraUltraWeights>,
    dst: &mut [u8],
) -> Result<usize, VmError> {
    let hdr_len = size_of::<GraStreamHeaderWire>();
    if dst.len() < hdr_len {
        return Err(VmError::InsufficientBackingCapacity);
    }
    let mut cursor = hdr_len;
    let mut flags = 0_u16;
    let base_bytes = if let Some(b) = base {
        flags |= GRA_STREAM_FLAG_HAS_BASE;
        let n = encode_profile_block_into(b, GRA_OUT_DELTA_DIM, true, &mut dst[cursor..])?;
        cursor += n;
        n
    } else {
        0
    };
    let ultra_bytes = if let Some(u) = ultra {
        flags |= GRA_STREAM_FLAG_HAS_ULTRA;
        let n = encode_profile_block_into(u, GRA_OUT_DELTA_DIM, true, &mut dst[cursor..])?;
        cursor += n;
        n
    } else {
        0
    };
    let hdr = GraStreamHeaderWire {
        magic: GRA_STREAM_MAGIC,
        version: U16::new(GRA_STREAM_VERSION),
        flags: U16::new(flags),
        base_bytes: U32::new(base_bytes as u32),
        ultra_bytes: U32::new(ultra_bytes as u32),
    };
    hdr.write_to_prefix(dst)
        .map_err(|_| VmError::InsufficientBackingCapacity)?;
    Ok(cursor)
}

/// Encodes an inline `"GRA0"` `Lite` profile block into `a0_cb.reserved_gra_scalars` + `gra_lite`.
pub fn encode_inline_gra0_lite(
    base: &GraBaseWeights,
    out_rows: usize,
    full_dyn: bool,
    a0_cb: &mut Arena0ControlBusWire,
) -> Result<usize, VmError> {
    let (cp1_base_bytes, _) = inline_cp1_byte_spans(a0_cb)?;
    let start = (cp1_base_bytes + 1) & !1;
    let payload_bytes =
        encode_profile_block_into(base, out_rows, full_dyn, &mut a0_cb.gra_lite[start..])?;
    let scalars = GraInlineScalarsWire {
        magic: GRA_INLINE_MAGIC,
        profile_code: base.profile as u8,
        flags: 0,
        xi_dim: base.xi_dim,
        payload_blocks_pad: 0,
        payload_bytes: U16::new(payload_bytes as u16),
        reserved_u16: U16::new(0),
        trust_radius_fp16: U16::new(f32_to_fp16(
            base.trust_radius.clamp(TRUST_RAD_MIN, TRUST_RAD_MAX),
        )),
        anchor_margin_fp16: U16::new(f32_to_fp16(
            base.anchor_margin
                .clamp(ANCHOR_MARGIN_MIN, ANCHOR_MARGIN_MAX),
        )),
    };
    scalars
        .write_to_prefix(&mut a0_cb.reserved_gra_scalars)
        .map_err(|_| VmError::InsufficientBackingCapacity)?;
    Ok(payload_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bin::DnamBinBuildInput;

    #[test]
    fn test_overflow_gra_and_inline_gra0_roundtrip_and_tamper_rejection() {
        let mut base = GraBaseWeights::zeros(GraTierProfile::Lite);
        base.active = true;
        base.xi_dim = 4;
        base.w_in[0][0] = 0.5;
        base.w_g[0][0] = 0.25;
        base.w_v[0][0] = 0.25;
        base.w_o[0][0] = 0.25;
        base.w_num[1][0] = 0.75;
        base.v_proto[1][0] = 0.5;
        base.v_proto[1][32] = -0.25;
        base.v_proto[1][45] = 0.5;
        base.v_proto[1][51] = -0.5;

        let mut buf = [0_u8; 4_096];
        let len = encode_overflow_gra_stream_into(Some(&base), None, &mut buf).unwrap();
        validate_overflow_gra_stream(&buf[..len]).unwrap();

        let a0 = DnamBinBuildInput::default_arena0_lite().control_bus_lite;
        let mut dec_base = GraBaseWeights::zeros(GraTierProfile::Lite);
        let mut dec_ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
        let mut has_ultra = false;
        decode_gra_weights(
            &a0,
            None,
            &buf[..len],
            &mut dec_base,
            &mut dec_ultra,
            &mut has_ultra,
        )
        .unwrap();
        assert!(dec_base.active);
        assert!(!has_ultra);
        assert_eq!(dec_base.v_proto[1][0], 0.5);
        assert_eq!(dec_base.v_proto[1][32], -0.25);

        // Tamper bad magic -> fail closed.
        let mut bad = buf;
        bad[0] = b'X';
        assert_eq!(
            validate_overflow_gra_stream(&bad[..len]),
            Err(VmError::InvalidCp1Stream)
        );

        // Compact inline GRA0 roundtrip inside 768 B gra_lite!
        base.xi_dim = 1;
        let mut a0_inline = a0;
        let inline_len = encode_inline_gra0_lite(&base, 67, false, &mut a0_inline).unwrap();
        assert!(inline_len <= 768);
        validate_inline_gra0(&a0_inline, None).unwrap();

        // HAS_ULTRA_PAYLOAD without Arena 3 must fail closed (zero silent skip).
        let mut a0_missing_a3 = a0_inline;
        a0_missing_a3.reserved_gra_scalars[4] = GraTierProfile::Ultra as u8;
        a0_missing_a3.reserved_gra_scalars[5] = GRA_INLINE_FLAG_HAS_ULTRA_PAYLOAD;
        assert_eq!(
            validate_inline_gra0(&a0_missing_a3, None),
            Err(VmError::InvalidArenaHeader)
        );
    }
}
