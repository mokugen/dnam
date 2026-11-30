//! `zerocopy 0.8` dual-envelope `ControlBus v4 (GRA)` wire validation, decoding, and encoding
//! (`"GRA0"` inline inside `reserved_gra_scalars[16]` + `gra_lite[768]` + `gra_ultra_delta[2_432]`,
//! and `"GRA\0"` stream inside `shared_controls`/`cp1_overflow`, `#![no_std]`, `!alloc`,
//! `#![forbid(unsafe_code)]`, zero `FDIV`/`libm`).

#![forbid(unsafe_code)]

pub mod decode;
pub mod encode;

use core::mem::{align_of, size_of};

use zerocopy::byteorder::little_endian::{F32, U16, U32};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::bin::arena_wire::Arena0ControlBusWire;
use crate::control::gra::{
    ANCHOR_MARGIN_MAX, ANCHOR_MARGIN_MIN, GRA_MAX_XI, GRA_OUT_DELTA_DIM, GraTierProfile,
    TRUST_RAD_MAX, TRUST_RAD_MIN,
};
use crate::math::{LOG_INERTIA_ALPHA_3K_LUT, fp16_to_f32};
use crate::types::VmError;

pub use decode::{
    decode_gra_weights, extract_overflow_gra_slice, validate_inline_gra0,
    validate_overflow_gra_stream,
};
pub use encode::{
    encode_inline_gra0_lite, encode_overflow_gra_stream_into, encode_profile_block_into,
    encoded_profile_block_len,
};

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
/// Decodes `alpha_up_q8` / `alpha_dn_q8` (and Quad-LFO inertia bytes) via `LOG_INERTIA_ALPHA_3K_LUT`.
pub const GRA_PROFILE_FLAG_LOG_INERTIA: u8 = 1 << 2;
/// Signals the `36 B` `QuadLfoExtWire` header and `12`-column dynamic gate matrix.
pub const GRA_PROFILE_FLAG_QUAD_LFO: u8 = 1 << 3;
/// Combined supported profile flag mask for `GRA v4.0`.
pub const GRA_ALL_PROFILE_FLAGS: u8 = GRA_PROFILE_FLAG_RAT_DIRECT
    | GRA_PROFILE_FLAG_FULL_DYN
    | GRA_PROFILE_FLAG_LOG_INERTIA
    | GRA_PROFILE_FLAG_QUAD_LFO;

/// Fixed size of [`QuadLfoExtWire`] in bytes (`36 B` = `18` `U16` wire units).
pub const QUAD_LFO_EXT_WIRE_BYTES: usize = 36;
/// Number of `2`-byte wire units occupied by [`QuadLfoExtWire`] (`18`).
pub const QUAD_LFO_EXT_WIRE_U16_ELEMS: usize = QUAD_LFO_EXT_WIRE_BYTES / 2;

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

/// `36 B` `zerocopy` Quad-LFO extension header embedded at the start of the `"GRA0"` / `"GRA\0"`
/// dynamic section whenever `GRA_PROFILE_FLAG_QUAD_LFO` is set (`ref[dsp.ctrl.lfo.quad-bank]`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct QuadLfoExtWire {
    /// Extended LFO `2..3` base `48 kHz` increment / nominal `Hz` values (`8 B`).
    pub lfo_dphi_train_ext: [F32; 2],
    /// Extended LFO `2..3` Chebyshev-2 skew parameters in `[-1.0, 1.0]` (`4 B`).
    pub lfo_skew_ext_fp16: [U16; 2],
    /// Per-LFO Log-`u8` attack LUT indices (`0..=255` -> `[2^-16, 1.0]`, `4 B`).
    pub lfo_alpha_up_q8: [u8; 4],
    /// Per-LFO Log-`u8` release LUT indices (`0..=255` -> `[2^-16, 1.0]`, `4 B`).
    pub lfo_alpha_dn_q8: [u8; 4],
    /// Active oscillator bitmask (`bits 0..4`).
    pub lfo_active_mask: u8,
    /// Per-oscillator rate modulation mode (`0 = linear-Hz/Brake`, `1 = octave`, `bits 0..4`).
    pub lfo_rate_oct_mask: u8,
    /// Strictly lower-triangular `4x4` causal LFO-FM weights (`[w10, w20, w21, w30, w31, w32]`, `12 B`).
    pub lfo_fm_lt_fp16: [U16; 6],
    /// Explicit zero padding (`2 B` -> exact `36 B` `U16`-aligned payload).
    pub _pad: [u8; 2],
}

const _: () = assert!(size_of::<GraInlineScalarsWire>() == 16);
const _: () = assert!(size_of::<GraStreamHeaderWire>() == 16);
const _: () = assert!(size_of::<GraProfileWireHeader>() == 16);
const _: () = assert!(size_of::<QuadLfoExtWire>() == QUAD_LFO_EXT_WIRE_BYTES);
const _: () = assert!(align_of::<QuadLfoExtWire>() == 1);
const _: () = assert!(QUAD_LFO_EXT_WIRE_BYTES == QUAD_LFO_EXT_WIRE_U16_ELEMS * 2);

/// Quantizes a `3 kHz` inertia coefficient `alpha_3k` to the nearest `LOG_INERTIA_ALPHA_3K_LUT` index.
#[must_use]
pub fn quantize_log_inertia_q8(alpha_3k: f32) -> u8 {
    if !alpha_3k.is_finite() || alpha_3k <= LOG_INERTIA_ALPHA_3K_LUT[0] {
        return 0;
    }
    if alpha_3k >= 1.0 {
        return 255;
    }
    let mut best_q = 0_u8;
    let mut best_err = f32::MAX;
    for (q, &cand) in LOG_INERTIA_ALPHA_3K_LUT.iter().enumerate() {
        let err = (cand - alpha_3k).abs();
        if err < best_err {
            best_err = err;
            best_q = q as u8;
        }
    }
    best_q
}

#[inline]
#[must_use]
pub(crate) fn profile_static_prefix_elems(hdr: &GraProfileWireHeader) -> usize {
    let d = usize::from(hdr.d);
    let h = usize::from(hdr.h);
    let m = usize::from(hdr.m);
    let r_pade = usize::from(hdr.r_pade);
    let xi_dim = usize::from(hdr.xi_dim);
    let out_rows = usize::from(hdr.out_rows);
    let active_protos = usize::from(hdr.active_protos);
    let w_in_elems = d * xi_dim;
    let swiglu_elems = 2 * h * d + d * h;
    let pade_elems = r_pade * d + m * d;
    let proto_elems = active_protos.saturating_sub(1) * out_rows;
    w_in_elems + swiglu_elems + pade_elems + proto_elems
}

#[inline]
pub(crate) fn decode_fp16_finite(bits: U16) -> Result<f32, VmError> {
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

pub(crate) fn validate_profile_header(
    hdr: &GraProfileWireHeader,
) -> Result<(usize, usize, usize), VmError> {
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
        || (hdr.flags & !GRA_ALL_PROFILE_FLAGS) != 0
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

    let static_elems = profile_static_prefix_elems(hdr);
    let dyn_elems = if (hdr.flags & GRA_PROFILE_FLAG_QUAD_LFO) != 0 {
        QUAD_LFO_EXT_WIRE_U16_ELEMS + 4 * d + 8 + 8 * d + 4 + 4 * d + 4 + dyn_rows * 12
    } else if dyn_rows > 0 || (hdr.flags & GRA_PROFILE_FLAG_FULL_DYN) != 0 {
        4 + 4 * d + d + 4 + 4 * d + 4 + dyn_rows * 8
    } else {
        0
    };
    let rat_dir_elems = if (hdr.flags & GRA_PROFILE_FLAG_RAT_DIRECT) != 0 {
        out_rows * m
    } else {
        0
    };
    let total_elems = static_elems + dyn_elems + rat_dir_elems;
    Ok((
        size_of::<GraProfileWireHeader>() + total_elems * 2,
        dyn_rows,
        total_elems,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bin::DnamBinBuildInput;
    use crate::control::gra::{GraBaseWeights, GraTierProfile, GraUltraWeights};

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

        let mut bad = buf;
        bad[0] = b'X';
        assert_eq!(
            validate_overflow_gra_stream(&bad[..len]),
            Err(VmError::InvalidCp1Stream)
        );

        base.xi_dim = 1;
        let mut a0_inline = a0;
        let inline_len = encode_inline_gra0_lite(&base, 67, false, &mut a0_inline).unwrap();
        assert!(inline_len <= 768);
        validate_inline_gra0(&a0_inline, None).unwrap();

        let mut a0_missing_a3 = a0_inline;
        a0_missing_a3.reserved_gra_scalars[4] = GraTierProfile::Ultra as u8;
        a0_missing_a3.reserved_gra_scalars[5] = GRA_INLINE_FLAG_HAS_ULTRA_PAYLOAD;
        assert_eq!(
            validate_inline_gra0(&a0_missing_a3, None),
            Err(VmError::InvalidArenaHeader)
        );
    }

    #[test]
    fn test_quad_lfo_ext_wire_and_log_inertia_roundtrip_and_tamper_rejection() {
        let mut base = GraBaseWeights::zeros(GraTierProfile::Lite);
        base.active = true;
        base.xi_dim = 2;
        base.dyn_gate.quad_lfo_active = true;
        base.dyn_gate.log_inertia_active = true;
        base.dyn_gate.lfo_dphi_train_ext = [1.5, 4.25];
        base.dyn_gate.lfo_skew_ext = [0.25, -0.5];
        base.dyn_gate.lfo_alpha_up_3k = [
            LOG_INERTIA_ALPHA_3K_LUT[0],
            LOG_INERTIA_ALPHA_3K_LUT[64],
            LOG_INERTIA_ALPHA_3K_LUT[128],
            LOG_INERTIA_ALPHA_3K_LUT[255],
        ];
        base.dyn_gate.lfo_alpha_dn_3k = [
            LOG_INERTIA_ALPHA_3K_LUT[12],
            LOG_INERTIA_ALPHA_3K_LUT[96],
            LOG_INERTIA_ALPHA_3K_LUT[192],
            LOG_INERTIA_ALPHA_3K_LUT[240],
        ];
        base.dyn_gate.lfo_active_mask = 0x0F;
        base.dyn_gate.lfo_rate_oct_mask = 0b0101;
        base.dyn_gate.lfo_fm_lt = [0.25, -0.5, 0.125, 0.0, 0.5, -0.25];
        base.dyn_gate.lfo_rate_knobs_ext[2][0] = 0.75;
        base.dyn_gate.w_lfo_base_ext = [0.5, -0.25, 0.125, -0.125];
        base.dyn_gate.dyn_to_out[45][0] = 0.5;
        base.dyn_gate.dyn_to_out_lfo_ext[66][3] = -0.25;

        let mut buf = [0_u8; 8_192];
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
        assert!(dec_base.dyn_gate.quad_lfo_active);
        assert!(dec_base.dyn_gate.log_inertia_active);
        assert_eq!(dec_base.dyn_gate.lfo_dphi_train_ext, [1.5, 4.25]);
        assert_eq!(
            dec_base.dyn_gate.lfo_alpha_up_3k[0],
            LOG_INERTIA_ALPHA_3K_LUT[0]
        );
        assert_eq!(dec_base.dyn_gate.lfo_alpha_up_3k[3], 1.0);
        assert_eq!(dec_base.dyn_gate.lfo_active_mask, 0x0F);
        assert_eq!(dec_base.dyn_gate.lfo_rate_oct_mask, 0b0101);
        assert_eq!(dec_base.dyn_gate.dyn_to_out[45][0], 0.5);
        assert_eq!(dec_base.dyn_gate.dyn_to_out_lfo_ext[66][3], -0.25);
        assert!(dec_base.dyn_gate.active_dyn_mask_built);
        assert_eq!(dec_base.dyn_gate.active_dyn_len, 2);

        // Tamper reserved mask nibble -> must fail validation cleanly.
        let mut bad_mask = buf;
        let block_off = size_of::<GraStreamHeaderWire>();
        let hdr = GraProfileWireHeader::read_from_prefix(&bad_mask[block_off..])
            .unwrap()
            .0;
        let ext_off =
            block_off + size_of::<GraProfileWireHeader>() + profile_static_prefix_elems(&hdr) * 2;
        bad_mask[ext_off + 20] = 0x1F;
        assert_eq!(
            validate_overflow_gra_stream(&bad_mask[..len]),
            Err(VmError::InvalidCp1Stream)
        );
    }
}
