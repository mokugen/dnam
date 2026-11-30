//! Encoding helpers for `"GRA0"` inline payloads and `"GRA\0"` overflow streams
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use core::mem::size_of;

use zerocopy::IntoBytes;
use zerocopy::byteorder::little_endian::{F32, U16, U32};

use super::{
    GRA_INLINE_MAGIC, GRA_PROFILE_FLAG_FULL_DYN, GRA_PROFILE_FLAG_LOG_INERTIA,
    GRA_PROFILE_FLAG_QUAD_LFO, GRA_PROFILE_FLAG_RAT_DIRECT, GRA_STREAM_FLAG_HAS_BASE,
    GRA_STREAM_FLAG_HAS_ULTRA, GRA_STREAM_MAGIC, GRA_STREAM_VERSION, GraInlineScalarsWire,
    GraProfileWireHeader, GraStreamHeaderWire, QUAD_LFO_EXT_WIRE_BYTES,
    QUAD_LFO_EXT_WIRE_U16_ELEMS, QuadLfoExtWire, inline_cp1_byte_spans, quantize_log_inertia_q8,
};
use crate::bin::arena_wire::Arena0ControlBusWire;
use crate::control::gra::{
    ANCHOR_MARGIN_MAX, ANCHOR_MARGIN_MIN, GRA_DYN_WIRE_SLOTS, GRA_MAX_XI, GRA_OUT_DELTA_DIM,
    GraBaseWeights, GraUltraWeights, GraWeights, TRUST_RAD_MAX, TRUST_RAD_MIN,
};
use crate::math::f32_to_fp16;
use crate::types::VmError;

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
    let quad_ext_any = dg.quad_lfo_active
        || dg.w_lfo_base_ext.iter().any(|&v| v != 0.0)
        || dg
            .w_knob_lfo_ext
            .iter()
            .any(|r| r.iter().any(|&v| v != 0.0))
        || dg
            .lfo_rate_knobs_ext
            .iter()
            .any(|r| r.iter().any(|&v| v != 0.0))
        || dg.dyn_to_out_lfo_ext[..out_rows]
            .iter()
            .any(|r| r.iter().any(|&v| v != 0.0));
    let mut last_nz_row: Option<usize> = None;
    for (row_idx, row) in dg.dyn_to_out[..out_rows].iter().enumerate() {
        if row.iter().any(|&v| v != 0.0)
            || (dg.quad_lfo_active && dg.dyn_to_out_lfo_ext[row_idx].iter().any(|&v| v != 0.0))
        {
            last_nz_row = Some(row_idx);
        }
    }
    let has_any = quad_ext_any
        || dg.w_lfo_base.iter().any(|&v| v != 0.0)
        || dg.w_env_base.iter().any(|&v| v != 0.0)
        || dg.w_knob_lfo.iter().any(|r| r.iter().any(|&v| v != 0.0))
        || dg.w_knob_env.iter().any(|r| r.iter().any(|&v| v != 0.0))
        || dg.lfo_rate_knob.iter().any(|&v| v != 0.0)
        || dg.env_pade_den.iter().any(|&v| v != 0.0)
        || last_nz_row.is_some();
    if !has_any && !full_dyn {
        return 0;
    }
    if full_dyn {
        out_rows
    } else {
        last_nz_row
            .map_or(1, |r| r + 1)
            .min(out_rows.min(GRA_DYN_WIRE_SLOTS))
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
    let dyn_elems = if w.dyn_gate.quad_lfo_active {
        QUAD_LFO_EXT_WIRE_U16_ELEMS + 4 * d + 8 + 8 * d + 4 + 4 * d + 4 + dyn_rows * 12
    } else if dyn_rows > 0 || full_dyn {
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
    if w.dyn_gate.log_inertia_active || w.dyn_gate.quad_lfo_active {
        flags |= GRA_PROFILE_FLAG_LOG_INERTIA;
    }
    if w.dyn_gate.quad_lfo_active {
        flags |= GRA_PROFILE_FLAG_QUAD_LFO;
    }
    let use_log_inertia = (flags & GRA_PROFILE_FLAG_LOG_INERTIA) != 0;
    let alpha_up_q8 = if use_log_inertia {
        quantize_log_inertia_q8(if w.dyn_gate.quad_lfo_active {
            w.dyn_gate.lfo_alpha_up_3k[0]
        } else {
            w.dyn_gate.alpha_up
        })
    } else {
        (w.dyn_gate.alpha_up.clamp(1.0 / 255.0, 1.0) * 255.0 + 0.5) as u8
    };
    let alpha_dn_q8 = if use_log_inertia {
        quantize_log_inertia_q8(if w.dyn_gate.quad_lfo_active {
            w.dyn_gate.lfo_alpha_dn_3k[0]
        } else {
            w.dyn_gate.alpha_dn
        })
    } else {
        (w.dyn_gate.alpha_dn.clamp(1.0 / 255.0, 1.0) * 255.0 + 0.5) as u8
    };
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
        alpha_up_q8,
        alpha_dn_q8,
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
    let payload = &mut dst[size_of::<GraProfileWireHeader>()..needed];
    let mut idx = 0_usize;
    let write_fp16 = |buf: &mut [u8], cursor: &mut usize, v: f32| {
        let start = *cursor * 2;
        let _ = U16::new(f32_to_fp16(v)).write_to_prefix(&mut buf[start..]);
        *cursor += 1;
    };
    for r in 0..d {
        for c in 0..xi_dim {
            write_fp16(payload, &mut idx, w.w_in[r][c]);
        }
    }
    for r in 0..h {
        for c in 0..d {
            write_fp16(payload, &mut idx, w.w_g[r][c]);
        }
    }
    for r in 0..h {
        for c in 0..d {
            write_fp16(payload, &mut idx, w.w_v[r][c]);
        }
    }
    for r in 0..d {
        for c in 0..h {
            write_fp16(payload, &mut idx, w.w_o[r][c]);
        }
    }
    for r in 0..r_pade {
        for c in 0..d {
            write_fp16(payload, &mut idx, w.w_den[r][c]);
        }
    }
    for k in 0..m {
        for c in 0..d {
            write_fp16(payload, &mut idx, w.w_num[k][c]);
        }
    }
    for k in 1..active_protos {
        for o in 0..out_rows {
            write_fp16(payload, &mut idx, w.v_proto[k][o]);
        }
    }
    if w.dyn_gate.quad_lfo_active {
        let mut up_q8 = [0_u8; 4];
        let mut dn_q8 = [0_u8; 4];
        for j in 0..4 {
            up_q8[j] = quantize_log_inertia_q8(w.dyn_gate.lfo_alpha_up_3k[j]);
            dn_q8[j] = quantize_log_inertia_q8(w.dyn_gate.lfo_alpha_dn_3k[j]);
        }
        let mut fm_fp16 = [U16::new(0); 6];
        for (dst_fm, &val) in fm_fp16.iter_mut().zip(w.dyn_gate.lfo_fm_lt.iter()) {
            *dst_fm = U16::new(f32_to_fp16(val));
        }
        let ext = QuadLfoExtWire {
            lfo_dphi_train_ext: [
                F32::new(w.dyn_gate.lfo_dphi_train_ext[0]),
                F32::new(w.dyn_gate.lfo_dphi_train_ext[1]),
            ],
            lfo_skew_ext_fp16: [
                U16::new(f32_to_fp16(w.dyn_gate.lfo_skew_ext[0].clamp(-1.0, 1.0))),
                U16::new(f32_to_fp16(w.dyn_gate.lfo_skew_ext[1].clamp(-1.0, 1.0))),
            ],
            lfo_alpha_up_q8: up_q8,
            lfo_alpha_dn_q8: dn_q8,
            lfo_active_mask: w.dyn_gate.lfo_active_mask & 0x0F,
            lfo_rate_oct_mask: w.dyn_gate.lfo_rate_oct_mask & 0x0F,
            lfo_fm_lt_fp16: fm_fp16,
            _pad: [0, 0],
        };
        let ext_start = idx * 2;
        ext.write_to_prefix(&mut payload[ext_start..ext_start + QUAD_LFO_EXT_WIRE_BYTES])
            .map_err(|_| VmError::InsufficientBackingCapacity)?;
        idx += QUAD_LFO_EXT_WIRE_U16_ELEMS;
        for c in 0..d {
            write_fp16(payload, &mut idx, w.dyn_gate.lfo_rate_knob[c]);
        }
        for j in 0..3 {
            for c in 0..d {
                write_fp16(payload, &mut idx, w.dyn_gate.lfo_rate_knobs_ext[j][c]);
            }
        }
        for &v in &w.dyn_gate.w_lfo_base {
            write_fp16(payload, &mut idx, v);
        }
        for &v in &w.dyn_gate.w_lfo_base_ext {
            write_fp16(payload, &mut idx, v);
        }
        for i in 0..4 {
            for c in 0..d {
                write_fp16(payload, &mut idx, w.dyn_gate.w_knob_lfo[i][c]);
            }
        }
        for i in 0..4 {
            for c in 0..d {
                write_fp16(payload, &mut idx, w.dyn_gate.w_knob_lfo_ext[i][c]);
            }
        }
        for &v in &w.dyn_gate.w_env_base {
            write_fp16(payload, &mut idx, v);
        }
        for i in 0..4 {
            for c in 0..d {
                write_fp16(payload, &mut idx, w.dyn_gate.w_knob_env[i][c]);
            }
        }
        for &v in &w.dyn_gate.env_pade_den {
            write_fp16(payload, &mut idx, v);
        }
        for o in 0..dyn_rows {
            for j in 0..4 {
                write_fp16(payload, &mut idx, w.dyn_gate.dyn_to_out[o][j]);
            }
            for j in 0..4 {
                write_fp16(payload, &mut idx, w.dyn_gate.dyn_to_out_lfo_ext[o][j]);
            }
            for j in 0..4 {
                write_fp16(payload, &mut idx, w.dyn_gate.dyn_to_out[o][4 + j]);
            }
        }
    } else if dyn_rows > 0 || full_dyn {
        for &v in &w.dyn_gate.w_lfo_base {
            write_fp16(payload, &mut idx, v);
        }
        for i in 0..4 {
            for c in 0..d {
                write_fp16(payload, &mut idx, w.dyn_gate.w_knob_lfo[i][c]);
            }
        }
        for c in 0..d {
            write_fp16(payload, &mut idx, w.dyn_gate.lfo_rate_knob[c]);
        }
        for &v in &w.dyn_gate.w_env_base {
            write_fp16(payload, &mut idx, v);
        }
        for i in 0..4 {
            for c in 0..d {
                write_fp16(payload, &mut idx, w.dyn_gate.w_knob_env[i][c]);
            }
        }
        for &v in &w.dyn_gate.env_pade_den {
            write_fp16(payload, &mut idx, v);
        }
        for o in 0..dyn_rows {
            for j in 0..8 {
                write_fp16(payload, &mut idx, w.dyn_gate.dyn_to_out[o][j]);
            }
        }
    }
    if w.has_rat_direct {
        for o in 0..out_rows {
            for k in 0..m {
                write_fp16(payload, &mut idx, w.w_rat_direct[o][k]);
            }
        }
    }
    let _ = idx;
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
    use crate::control::gra::GraTierProfile;

    #[test]
    fn test_encode_profile_block_rejects_short_buffer() {
        let mut base = GraBaseWeights::zeros(GraTierProfile::Lite);
        base.active = true;
        base.xi_dim = 2;
        let needed = encoded_profile_block_len(&base, 67, false);
        assert!(needed > 16);
        let mut small = [0_u8; 8];
        assert_eq!(
            encode_profile_block_into(&base, 67, false, &mut small),
            Err(VmError::InsufficientBackingCapacity)
        );
    }
}
