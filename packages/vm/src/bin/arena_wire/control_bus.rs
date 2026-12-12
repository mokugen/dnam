//! Declarative `zerocopy 0.8` unified all-tier Arena 0 `ControlBusV5Wire` (`D=16, H=16, M=16,
//! R=8`, `GRA_MAX_XI=64`, `81` output targets, `4 x Q0.192` continuous-time LFOs, `Log-u8` inertia,
//! `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`, `ref[container.dnam.cp1-profile]`).

#![forbid(unsafe_code)]

use core::mem::{align_of, offset_of, size_of};

use zerocopy::byteorder::little_endian::{F32, U16};
use zerocopy::{FromBytes, FromZeros, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::control::gra::entmax::GRA_MAX_M;
use crate::control::gra::{
    ANCHOR_MARGIN_MAX, ANCHOR_MARGIN_MIN, GRA_MAX_D, GRA_MAX_H, GRA_MAX_R_PADE, GRA_MAX_XI,
    GRA_OUT_DELTA_DIM, GraTierProfile, GraWeights, TRUST_RAD_MAX, TRUST_RAD_MIN,
};
use crate::math::{LOG_INERTIA_ALPHA_3K_LUT, clamp_finite_f32, f32_to_fp16, fp16_to_f32};
use crate::types::VmError;

/// Canonical `ControlBusV5Wire` active magic bytes (`"GRV5"`).
pub const CONTROL_BUS_V5_MAGIC: [u8; 4] = *b"GRV5";

/// `ControlBusV5Wire::flags` bit 0: `GRA` static/dynamic network active (`0` => resting zero).
pub const CTRL_BUS_V5_FLAG_ACTIVE: u8 = 1 << 0;
/// `ControlBusV5Wire::flags` bit 1: direct Padé-[1/1] readout `w_rat_direct_fp16` active.
pub const CTRL_BUS_V5_FLAG_RAT_DIRECT: u8 = 1 << 1;
/// `ControlBusV5Wire::flags` bit 2: `4`-oscillator `12`-channel Quad-LFO bank active.
pub const CTRL_BUS_V5_FLAG_QUAD_LFO: u8 = 1 << 2;
/// `ControlBusV5Wire::flags` bit 3: `LOG_INERTIA_ALPHA_3K_LUT` Log-`u8` inertia decoding active.
pub const CTRL_BUS_V5_FLAG_LOG_INERTIA: u8 = 1 << 3;
/// Combined supported `ControlBusV5Wire::flags` mask.
pub const CTRL_BUS_V5_ALL_FLAGS: u8 = CTRL_BUS_V5_FLAG_ACTIVE
    | CTRL_BUS_V5_FLAG_RAT_DIRECT
    | CTRL_BUS_V5_FLAG_QUAD_LFO
    | CTRL_BUS_V5_FLAG_LOG_INERTIA;

/// Number of non-anchor prototype rows stored (`m = 1..16`, since `V_proto[0] === 0.0`).
pub const GRA_V5_NON_ANCHOR_PROTOS: usize = GRA_MAX_M - 1;
/// Number of dynamic channels (`4` LFO0/1 + `4` LFO2/3 + `4` Padé-gated envelopes).
pub const GRA_V5_DYN_CHANNELS: usize = 12;

/// Fixed `11,968 B` (`187 x 64 B`) unified all-tier Arena 0 `ControlBus` `GRA` wire block
/// (`D = 16, H = 16, M = 16, R = 8, XI <= 64, OUT = 81`, zero overflow streams).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct ControlBusV5Wire {
    // --- CL 0: 64 B header & continuous-time Quad-LFO metadata ---
    /// Exact `"GRV5"` when active, or `[0; 4]` when inactive identity.
    pub magic: [u8; 4],
    /// Feature flags (`CTRL_BUS_V5_FLAG_*`); upper bits `4..=7` strictly `0`.
    pub flags: u8,
    /// Unrotated cubic Lobatto + switch basis width (`0..=64`; fail-closed if `> 64`).
    pub xi_dim: u8,
    /// Active prototype count (`1..=16` when active, `0` when inactive).
    pub active_protos: u8,
    /// Active oscillator bitmask (`bits 0..4`; upper nibble strictly `0`).
    pub lfo_active_mask: u8,
    /// Per-oscillator rate modulation mode (`0 = linear-Hz/Brake`, `1 = octave`; upper nibble `0`).
    pub lfo_rate_oct_mask: u8,
    /// Reserved header alignment bytes (`3 B`, strictly `0`).
    pub reserved_hdr: [u8; 3],
    /// Per-LFO Log-`u8` attack inertia indices (`0..=255` -> `[2^-16, 1.0]` @ `3 kHz`).
    pub lfo_alpha_up_q8: [u8; 4],
    /// Per-LFO Log-`u8` release inertia indices (`0..=255` -> `[2^-16, 1.0]` @ `3 kHz`).
    pub lfo_alpha_dn_q8: [u8; 4],
    /// Continuous-time Quad-LFO base oscillator rates in Hz (`[0.0, 16.0]`, SR-invariant).
    pub lfo_base_hz: [F32; 4],
    /// Chebyshev-2 waveform skew per oscillator (`[-1.0, 1.0]`, `fp16`).
    pub lfo_skew_fp16: [U16; 4],
    /// Strictly lower-triangular causal LFO-FM weights `[w10, w20, w21, w30, w31, w32]` (`fp16`).
    pub lfo_fm_lt_fp16: [U16; 6],
    /// Base `Op-T` tank dry mix (`[-2.0, 2.0]`, `fp16`).
    pub tank_dry_mix_fp16: U16,
    /// Outward 4-D trust-region radius (`[0.01, 16.0]`, `fp16`).
    pub trust_radius_fp16: U16,
    /// Anchored `1.5-Entmax` StarCenter margin (`[1.0, 16.0]`, `fp16`).
    pub anchor_margin_fp16: U16,
    /// Reserved metadata bytes (`2 B`, strictly `0`).
    pub reserved_meta: [u8; 2],

    // --- Static GRA Stages 1..3 weights (all `fp16`, fixed compile-time offsets) ---
    /// Input projection `W_in[16][64]` (`2,048 B`).
    pub w_in_fp16: [[U16; GRA_MAX_XI]; GRA_MAX_D],
    /// SwiGLU gate projection `W_g[16][16]` (`512 B`).
    pub w_g_fp16: [[U16; GRA_MAX_D]; GRA_MAX_H],
    /// SwiGLU value projection `W_v[16][16]` (`512 B`).
    pub w_v_fp16: [[U16; GRA_MAX_D]; GRA_MAX_H],
    /// SwiGLU output projection `W_o[16][16]` (`512 B`).
    pub w_o_fp16: [[U16; GRA_MAX_H]; GRA_MAX_D],
    /// Padé-[1/1] denominator weights `W_den[8][16]` (`256 B`).
    pub w_den_fp16: [[U16; GRA_MAX_D]; GRA_MAX_R_PADE],
    /// Padé-[1/1] numerator weights `W_num[16][16]` (`512 B`).
    pub w_num_fp16: [[U16; GRA_MAX_D]; GRA_MAX_M],
    /// Non-anchor prototype outputs `V_proto[1..16][81]` (`2,430 B`, `V_proto[0] === 0.0`).
    pub v_proto_fp16: [[U16; GRA_OUT_DELTA_DIM]; GRA_V5_NON_ANCHOR_PROTOS],
    /// Direct Padé-[1/1] readout `W_rat_direct[81][16]` (`2,592 B`).
    pub w_rat_direct_fp16: [[U16; GRA_MAX_M]; GRA_OUT_DELTA_DIM],

    // --- Dynamic Stage 4 `12`-channel Quad-LFO + envelope gate weights ---
    /// Knob-to-rate modulation weights for LFO `0..3` (`[4][16]`, `128 B`).
    pub lfo_rate_knob_fp16: [[U16; GRA_MAX_D]; 4],
    /// Static bias gain for `[LFO0_c, LFO0_s, LFO1_c, LFO1_s, LFO2_c, LFO2_s, LFO3_c, LFO3_s]` (`16 B`).
    pub w_lfo_base_fp16: [U16; 8],
    /// Knob-to-LFO depth weights `[8][16]` (`256 B`).
    pub w_knob_lfo_fp16: [[U16; GRA_MAX_D]; 8],
    /// Static bias gain for 4-band envelope channels `Env[0..4]` (`8 B`).
    pub w_env_base_fp16: [U16; 4],
    /// Knob-to-envelope depth weights `[4][16]` (`128 B`).
    pub w_knob_env_fp16: [[U16; GRA_MAX_D]; 4],
    /// Non-negative envelope Padé-[1/1] saturation denominators (`8 B`).
    pub env_pade_den_fp16: [U16; 4],
    /// `81 x 12` dynamic output projection (`[LFO0..3(8), Env0..3(4)]`, `1,944 B`).
    pub dyn_to_out_fp16: [[U16; GRA_V5_DYN_CHANNELS]; GRA_OUT_DELTA_DIM],

    /// Explicit zero padding aligning `ControlBusV5Wire` to `11,968 B` (`187 x 64 B`).
    pub _pad_64: [u8; 42],
}

pub const CONTROL_BUS_V5_WIRE_BYTES: usize = 11_968;

const _: () = assert!(size_of::<ControlBusV5Wire>() == CONTROL_BUS_V5_WIRE_BYTES);
const _: () = assert!(align_of::<ControlBusV5Wire>() == 1);
const _: () = assert!(CONTROL_BUS_V5_WIRE_BYTES.is_multiple_of(64));
const _: () = assert!(offset_of!(ControlBusV5Wire, w_in_fp16) == 64);
const _: () = assert!(offset_of!(ControlBusV5Wire, w_g_fp16) == 64 + 2_048);
const _: () = assert!(offset_of!(ControlBusV5Wire, v_proto_fp16) == 64 + 2_048 + 512 * 4 + 256);
const _: () = assert!(
    offset_of!(ControlBusV5Wire, w_rat_direct_fp16)
        == offset_of!(ControlBusV5Wire, v_proto_fp16) + 2_430
);
const _: () = assert!(offset_of!(ControlBusV5Wire, _pad_64) == CONTROL_BUS_V5_WIRE_BYTES - 42);

/// Decoded continuous-time LFO & tank metadata alongside [`GraWeights<16, 16, 16, 8>`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecodedControlBusV5Meta {
    pub lfo_base_hz: [f32; 4],
    pub lfo_skew: [f32; 4],
    pub base_tank_dry_mix: f32,
    pub trust_radius_mh: f32,
}

#[inline]
fn decode_fp16_finite(bits: U16) -> Result<f32, VmError> {
    let val = fp16_to_f32(bits.get());
    if val.is_finite() {
        Ok(val)
    } else {
        Err(VmError::InvalidArenaHeader)
    }
}

#[inline]
fn encode_fp16_finite(val: f32) -> Result<U16, VmError> {
    if !val.is_finite() {
        return Err(VmError::InvalidArenaHeader);
    }
    let h = f32_to_fp16(val);
    if !fp16_to_f32(h).is_finite() {
        return Err(VmError::InvalidArenaHeader);
    }
    Ok(U16::new(h))
}

/// Quantizes a `3 kHz` inertia coefficient `alpha_3k` to the nearest `LOG_INERTIA_ALPHA_3K_LUT` index.
#[must_use]
pub fn quantize_log_inertia_v5_q8(alpha_3k: f32) -> u8 {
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

impl ControlBusV5Wire {
    /// Returns a clean inactive identity `ControlBusV5Wire` (`tank_dry_mix = 1.0`, `trust = 2.0`).
    #[must_use]
    pub fn inactive_default() -> Self {
        let mut wire = Self::new_zeroed();
        wire.tank_dry_mix_fp16 = U16::new(f32_to_fp16(1.0));
        wire.trust_radius_fp16 = U16::new(f32_to_fp16(2.0));
        wire.anchor_margin_fp16 = U16::new(f32_to_fp16(1.0));
        wire.lfo_alpha_up_q8 = [239; 4];
        wire.lfo_alpha_dn_q8 = [223; 4];
        wire
    }

    /// Validates all header invariants, reserved zero fields, `xi_dim <= 64`, and finite weights.
    pub fn validate(&self) -> Result<(), VmError> {
        if self.reserved_hdr != [0; 3]
            || self.reserved_meta != [0; 2]
            || self._pad_64.iter().any(|&b| b != 0)
            || (self.flags & !CTRL_BUS_V5_ALL_FLAGS) != 0
            || (self.lfo_active_mask & !0x0F) != 0
            || (self.lfo_rate_oct_mask & !0x0F) != 0
        {
            return Err(VmError::InvalidArenaHeader);
        }
        if usize::from(self.xi_dim) > GRA_MAX_XI {
            return Err(VmError::InvalidControlDescriptor);
        }
        for &hz in &self.lfo_base_hz {
            let v = hz.get();
            if !v.is_finite() || v < 0.0 || v > 16.0 {
                return Err(VmError::InvalidArenaHeader);
            }
        }
        for &sk in &self.lfo_skew_fp16 {
            let _ = decode_fp16_finite(sk)?;
        }
        for &fm in &self.lfo_fm_lt_fp16 {
            let _ = decode_fp16_finite(fm)?;
        }
        let is_active = (self.flags & CTRL_BUS_V5_FLAG_ACTIVE) != 0;
        if !is_active {
            if self.magic != [0; 4] && self.magic != CONTROL_BUS_V5_MAGIC {
                return Err(VmError::InvalidArenaHeader);
            }
            return Ok(());
        }
        if self.magic != CONTROL_BUS_V5_MAGIC
            || self.active_protos == 0
            || usize::from(self.active_protos) > GRA_MAX_M
        {
            return Err(VmError::InvalidArenaHeader);
        }
        let trust = decode_fp16_finite(self.trust_radius_fp16)?;
        let anchor = decode_fp16_finite(self.anchor_margin_fp16)?;
        if !(TRUST_RAD_MIN..=TRUST_RAD_MAX).contains(&trust)
            || !(ANCHOR_MARGIN_MIN..=ANCHOR_MARGIN_MAX).contains(&anchor)
        {
            return Err(VmError::InvalidArenaHeader);
        }
        for row in &self.w_in_fp16 {
            for &v in row {
                let _ = decode_fp16_finite(v)?;
            }
        }
        for mat in [
            &self.w_g_fp16,
            &self.w_v_fp16,
            &self.w_o_fp16,
            &self.w_num_fp16,
        ] {
            for row in mat {
                for &v in row {
                    let _ = decode_fp16_finite(v)?;
                }
            }
        }
        for row in &self.w_den_fp16 {
            for &v in row {
                let _ = decode_fp16_finite(v)?;
            }
        }
        for row in &self.v_proto_fp16 {
            for &v in row {
                let _ = decode_fp16_finite(v)?;
            }
        }
        for row in &self.w_rat_direct_fp16 {
            for &v in row {
                let _ = decode_fp16_finite(v)?;
            }
        }
        for row in &self.lfo_rate_knob_fp16 {
            for &v in row {
                let _ = decode_fp16_finite(v)?;
            }
        }
        for &v in &self.w_lfo_base_fp16 {
            let _ = decode_fp16_finite(v)?;
        }
        for row in &self.w_knob_lfo_fp16 {
            for &v in row {
                let _ = decode_fp16_finite(v)?;
            }
        }
        for &v in &self.w_env_base_fp16 {
            let _ = decode_fp16_finite(v)?;
        }
        for row in &self.w_knob_env_fp16 {
            for &v in row {
                let _ = decode_fp16_finite(v)?;
            }
        }
        for &v in &self.env_pade_den_fp16 {
            let _ = decode_fp16_finite(v)?;
        }
        for row in &self.dyn_to_out_fp16 {
            for &v in row {
                let _ = decode_fp16_finite(v)?;
            }
        }
        Ok(())
    }

    /// Encodes unified `D = 16` `GRA` weights and continuous-time Quad-LFO settings into wire form.
    pub fn from_gra_weights(
        gra: &GraWeights<GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE>,
        lfo_base_hz: [f32; 4],
        lfo_skew: [f32; 4],
        tank_dry_mix: f32,
    ) -> Result<Self, VmError> {
        if usize::from(gra.xi_dim) > GRA_MAX_XI {
            return Err(VmError::InvalidControlDescriptor);
        }
        let mut wire = Self::inactive_default();
        wire.tank_dry_mix_fp16 = encode_fp16_finite(tank_dry_mix)?;
        for j in 0..4 {
            wire.lfo_base_hz[j] = F32::new(clamp_finite_f32(lfo_base_hz[j], 0.0, 16.0, 0.0));
            wire.lfo_skew_fp16[j] =
                encode_fp16_finite(clamp_finite_f32(lfo_skew[j], -1.0, 1.0, 0.0))?;
            wire.lfo_alpha_up_q8[j] = quantize_log_inertia_v5_q8(gra.dyn_gate.lfo_alpha_up_3k[j]);
            wire.lfo_alpha_dn_q8[j] = quantize_log_inertia_v5_q8(gra.dyn_gate.lfo_alpha_dn_3k[j]);
        }
        for (dst, &src) in wire
            .lfo_fm_lt_fp16
            .iter_mut()
            .zip(gra.dyn_gate.lfo_fm_lt.iter())
        {
            *dst = encode_fp16_finite(src)?;
        }
        wire.lfo_active_mask = gra.dyn_gate.lfo_active_mask & 0x0F;
        wire.lfo_rate_oct_mask = gra.dyn_gate.lfo_rate_oct_mask & 0x0F;
        wire.trust_radius_fp16 = encode_fp16_finite(clamp_finite_f32(
            gra.trust_radius,
            TRUST_RAD_MIN,
            TRUST_RAD_MAX,
            2.0,
        ))?;
        wire.anchor_margin_fp16 = encode_fp16_finite(clamp_finite_f32(
            gra.anchor_margin,
            ANCHOR_MARGIN_MIN,
            ANCHOR_MARGIN_MAX,
            1.0,
        ))?;

        if !gra.active {
            return Ok(wire);
        }

        wire.magic = CONTROL_BUS_V5_MAGIC;
        let mut flags = CTRL_BUS_V5_FLAG_ACTIVE | CTRL_BUS_V5_FLAG_LOG_INERTIA;
        if gra.has_rat_direct {
            flags |= CTRL_BUS_V5_FLAG_RAT_DIRECT;
        }
        if gra.dyn_gate.quad_lfo_active {
            flags |= CTRL_BUS_V5_FLAG_QUAD_LFO;
        }
        wire.flags = flags;
        wire.xi_dim = gra.xi_dim;
        wire.active_protos = GRA_MAX_M as u8;

        for r in 0..GRA_MAX_D {
            for c in 0..GRA_MAX_XI {
                wire.w_in_fp16[r][c] = encode_fp16_finite(gra.w_in[r][c])?;
            }
            for c in 0..GRA_MAX_H {
                wire.w_o_fp16[r][c] = encode_fp16_finite(gra.w_o[r][c])?;
            }
        }
        for r in 0..GRA_MAX_H {
            for c in 0..GRA_MAX_D {
                wire.w_g_fp16[r][c] = encode_fp16_finite(gra.w_g[r][c])?;
                wire.w_v_fp16[r][c] = encode_fp16_finite(gra.w_v[r][c])?;
            }
        }
        for r in 0..GRA_MAX_R_PADE {
            for c in 0..GRA_MAX_D {
                wire.w_den_fp16[r][c] = encode_fp16_finite(gra.w_den[r][c])?;
            }
        }
        for k in 0..GRA_MAX_M {
            for c in 0..GRA_MAX_D {
                wire.w_num_fp16[k][c] = encode_fp16_finite(gra.w_num[k][c])?;
            }
        }
        for k in 1..GRA_MAX_M {
            for o in 0..GRA_OUT_DELTA_DIM {
                wire.v_proto_fp16[k - 1][o] = encode_fp16_finite(gra.v_proto[k][o])?;
            }
        }
        for o in 0..GRA_OUT_DELTA_DIM {
            for k in 0..GRA_MAX_M {
                wire.w_rat_direct_fp16[o][k] = encode_fp16_finite(gra.w_rat_direct[o][k])?;
            }
        }

        for c in 0..GRA_MAX_D {
            wire.lfo_rate_knob_fp16[0][c] = encode_fp16_finite(gra.dyn_gate.lfo_rate_knob[c])?;
            for j in 0..3 {
                wire.lfo_rate_knob_fp16[1 + j][c] =
                    encode_fp16_finite(gra.dyn_gate.lfo_rate_knobs_ext[j][c])?;
            }
        }
        for i in 0..4 {
            wire.w_lfo_base_fp16[i] = encode_fp16_finite(gra.dyn_gate.w_lfo_base[i])?;
            wire.w_lfo_base_fp16[4 + i] = encode_fp16_finite(gra.dyn_gate.w_lfo_base_ext[i])?;
            wire.w_env_base_fp16[i] = encode_fp16_finite(gra.dyn_gate.w_env_base[i])?;
            wire.env_pade_den_fp16[i] = encode_fp16_finite(gra.dyn_gate.env_pade_den[i].max(0.0))?;
            for c in 0..GRA_MAX_D {
                wire.w_knob_lfo_fp16[i][c] = encode_fp16_finite(gra.dyn_gate.w_knob_lfo[i][c])?;
                wire.w_knob_lfo_fp16[4 + i][c] =
                    encode_fp16_finite(gra.dyn_gate.w_knob_lfo_ext[i][c])?;
                wire.w_knob_env_fp16[i][c] = encode_fp16_finite(gra.dyn_gate.w_knob_env[i][c])?;
            }
        }
        for o in 0..GRA_OUT_DELTA_DIM {
            for j in 0..4 {
                wire.dyn_to_out_fp16[o][j] = encode_fp16_finite(gra.dyn_gate.dyn_to_out[o][j])?;
                wire.dyn_to_out_fp16[o][4 + j] =
                    encode_fp16_finite(gra.dyn_gate.dyn_to_out_lfo_ext[o][j])?;
                wire.dyn_to_out_fp16[o][8 + j] =
                    encode_fp16_finite(gra.dyn_gate.dyn_to_out[o][4 + j])?;
            }
        }
        wire.validate()?;
        Ok(wire)
    }

    /// Decodes unified Arena 0 `ControlBusV5Wire` directly into `out` and continuous-time metadata.
    pub fn decode_into(
        &self,
        out: &mut GraWeights<GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE>,
    ) -> Result<DecodedControlBusV5Meta, VmError> {
        self.validate()?;
        out.clear(GraTierProfile::Ultra);

        let lfo_base_hz = [
            self.lfo_base_hz[0].get(),
            self.lfo_base_hz[1].get(),
            self.lfo_base_hz[2].get(),
            self.lfo_base_hz[3].get(),
        ];
        let lfo_skew = [0, 1, 2, 3]
            .map(|j| clamp_finite_f32(fp16_to_f32(self.lfo_skew_fp16[j].get()), -1.0, 1.0, 0.0));
        let raw_dry = self.tank_dry_mix_fp16.get();
        let base_tank_dry_mix = if raw_dry == 0 {
            0.0
        } else {
            clamp_finite_f32(fp16_to_f32(raw_dry), -2.0, 2.0, 1.0)
        };
        let trust_radius_mh = clamp_finite_f32(
            fp16_to_f32(self.trust_radius_fp16.get()),
            TRUST_RAD_MIN,
            TRUST_RAD_MAX,
            2.0,
        );

        let is_active = (self.flags & CTRL_BUS_V5_FLAG_ACTIVE) != 0;
        if !is_active {
            return Ok(DecodedControlBusV5Meta {
                lfo_base_hz,
                lfo_skew,
                base_tank_dry_mix,
                trust_radius_mh,
            });
        }

        out.active = true;
        out.xi_dim = self.xi_dim;
        out.trust_radius = trust_radius_mh;
        out.anchor_margin = clamp_finite_f32(
            fp16_to_f32(self.anchor_margin_fp16.get()),
            ANCHOR_MARGIN_MIN,
            ANCHOR_MARGIN_MAX,
            1.0,
        );
        out.has_rat_direct = (self.flags & CTRL_BUS_V5_FLAG_RAT_DIRECT) != 0;
        out.dyn_gate.quad_lfo_active = (self.flags & CTRL_BUS_V5_FLAG_QUAD_LFO) != 0;
        out.dyn_gate.log_inertia_active = true;
        out.dyn_gate.lfo_active_mask = self.lfo_active_mask & 0x0F;
        out.dyn_gate.lfo_rate_oct_mask = self.lfo_rate_oct_mask & 0x0F;
        out.dyn_gate.lfo_alpha_up_q8 = self.lfo_alpha_up_q8;
        out.dyn_gate.lfo_alpha_dn_q8 = self.lfo_alpha_dn_q8;
        for j in 0..4 {
            out.dyn_gate.lfo_alpha_up_3k[j] =
                LOG_INERTIA_ALPHA_3K_LUT[usize::from(self.lfo_alpha_up_q8[j])];
            out.dyn_gate.lfo_alpha_dn_3k[j] =
                LOG_INERTIA_ALPHA_3K_LUT[usize::from(self.lfo_alpha_dn_q8[j])];
        }
        out.dyn_gate.alpha_up = out.dyn_gate.lfo_alpha_up_3k[0];
        out.dyn_gate.alpha_dn = out.dyn_gate.lfo_alpha_dn_3k[0];
        out.dyn_gate.lfo_skew_ext = [lfo_skew[2], lfo_skew[3]];
        for (dst, &src) in out
            .dyn_gate
            .lfo_fm_lt
            .iter_mut()
            .zip(self.lfo_fm_lt_fp16.iter())
        {
            *dst = fp16_to_f32(src.get());
        }

        let xi_dim = usize::from(self.xi_dim);
        for r in 0..GRA_MAX_D {
            for c in 0..xi_dim {
                out.w_in[r][c] = fp16_to_f32(self.w_in_fp16[r][c].get());
            }
            for c in 0..GRA_MAX_H {
                out.w_o[r][c] = fp16_to_f32(self.w_o_fp16[r][c].get());
            }
        }
        for r in 0..GRA_MAX_H {
            for c in 0..GRA_MAX_D {
                out.w_g[r][c] = fp16_to_f32(self.w_g_fp16[r][c].get());
                out.w_v[r][c] = fp16_to_f32(self.w_v_fp16[r][c].get());
            }
        }
        for r in 0..GRA_MAX_R_PADE {
            for c in 0..GRA_MAX_D {
                out.w_den[r][c] = fp16_to_f32(self.w_den_fp16[r][c].get());
            }
        }
        for k in 0..GRA_MAX_M {
            for c in 0..GRA_MAX_D {
                out.w_num[k][c] = fp16_to_f32(self.w_num_fp16[k][c].get());
            }
        }
        let active_protos = usize::from(self.active_protos).min(GRA_MAX_M);
        for k in 1..active_protos {
            for o in 0..GRA_OUT_DELTA_DIM {
                out.v_proto[k][o] = fp16_to_f32(self.v_proto_fp16[k - 1][o].get());
            }
        }
        if out.has_rat_direct {
            for o in 0..GRA_OUT_DELTA_DIM {
                for k in 0..GRA_MAX_M {
                    out.w_rat_direct[o][k] = fp16_to_f32(self.w_rat_direct_fp16[o][k].get());
                }
            }
        }

        for c in 0..GRA_MAX_D {
            out.dyn_gate.lfo_rate_knob[c] = fp16_to_f32(self.lfo_rate_knob_fp16[0][c].get());
            for j in 0..3 {
                out.dyn_gate.lfo_rate_knobs_ext[j][c] =
                    fp16_to_f32(self.lfo_rate_knob_fp16[1 + j][c].get());
            }
        }
        for i in 0..4 {
            out.dyn_gate.w_lfo_base[i] = fp16_to_f32(self.w_lfo_base_fp16[i].get());
            out.dyn_gate.w_lfo_base_ext[i] = fp16_to_f32(self.w_lfo_base_fp16[4 + i].get());
            out.dyn_gate.w_env_base[i] = fp16_to_f32(self.w_env_base_fp16[i].get());
            out.dyn_gate.env_pade_den[i] = fp16_to_f32(self.env_pade_den_fp16[i].get()).max(0.0);
            for c in 0..GRA_MAX_D {
                out.dyn_gate.w_knob_lfo[i][c] = fp16_to_f32(self.w_knob_lfo_fp16[i][c].get());
                out.dyn_gate.w_knob_lfo_ext[i][c] =
                    fp16_to_f32(self.w_knob_lfo_fp16[4 + i][c].get());
                out.dyn_gate.w_knob_env[i][c] = fp16_to_f32(self.w_knob_env_fp16[i][c].get());
            }
        }
        for o in 0..GRA_OUT_DELTA_DIM {
            for j in 0..4 {
                out.dyn_gate.dyn_to_out[o][j] = fp16_to_f32(self.dyn_to_out_fp16[o][j].get());
                out.dyn_gate.dyn_to_out_lfo_ext[o][j] =
                    fp16_to_f32(self.dyn_to_out_fp16[o][4 + j].get());
                out.dyn_gate.dyn_to_out[o][4 + j] =
                    fp16_to_f32(self.dyn_to_out_fp16[o][8 + j].get());
            }
        }

        out.enforce_anchor_invariant();
        out.dyn_gate.rebuild_active_dyn_rows();

        Ok(DecodedControlBusV5Meta {
            lfo_base_hz,
            lfo_skew,
            base_tank_dry_mix,
            trust_radius_mh,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::gra::{GRA_OFF_G_STRIP, GRA_OFF_OP_T_Q, GRA_OFF_Z_HEAD, GRA_OFF_Z_STAGE};

    #[test]
    fn test_control_bus_v5_wire_roundtrip_and_fail_closed_validation() {
        let mut gra = GraWeights::<16, 16, 16, 8>::zeros(GraTierProfile::Ultra);
        gra.active = true;
        gra.xi_dim = 48;
        gra.has_rat_direct = true;
        gra.trust_radius = 2.5;
        gra.anchor_margin = 1.5;
        gra.w_in[15][47] = 0.5;
        gra.w_g[15][15] = 0.25;
        gra.w_v[15][15] = -0.25;
        gra.w_o[15][15] = 0.125;
        gra.w_den[7][15] = 0.5;
        gra.w_num[15][15] = 0.75;
        gra.v_proto[1][0] = 0.5;
        gra.v_proto[15][GRA_OFF_Z_STAGE + 15] = -0.25;
        gra.v_proto[15][GRA_OFF_Z_HEAD + 7] = 0.5;
        gra.v_proto[15][GRA_OFF_G_STRIP + 7] = -0.5;
        gra.v_proto[15][GRA_OFF_OP_T_Q + 15] = 0.75;
        gra.w_rat_direct[80][15] = -0.25;
        gra.dyn_gate.quad_lfo_active = true;
        gra.dyn_gate.lfo_active_mask = 0x0F;
        gra.dyn_gate.lfo_rate_oct_mask = 0b1010;
        gra.dyn_gate.lfo_fm_lt = [0.25, -0.5, 0.125, 0.0, 0.5, -0.25];
        gra.dyn_gate.lfo_alpha_up_3k = [
            LOG_INERTIA_ALPHA_3K_LUT[0],
            LOG_INERTIA_ALPHA_3K_LUT[64],
            LOG_INERTIA_ALPHA_3K_LUT[128],
            LOG_INERTIA_ALPHA_3K_LUT[255],
        ];
        gra.dyn_gate.dyn_to_out[GRA_OFF_G_STRIP][0] = 0.5;
        gra.dyn_gate.dyn_to_out_lfo_ext[GRA_OFF_OP_T_Q + 15][3] = -0.25;
        gra.dyn_gate.dyn_to_out[0][7] = 0.75;
        gra.enforce_anchor_invariant();

        let wire = ControlBusV5Wire::from_gra_weights(
            &gra,
            [0.5, 2.0, 4.5, 8.0],
            [0.25, -0.25, 0.5, -0.5],
            0.75,
        )
        .unwrap();
        let bytes = wire.as_bytes();
        assert_eq!(bytes.len(), CONTROL_BUS_V5_WIRE_BYTES);
        let view = ControlBusV5Wire::ref_from_bytes(bytes).unwrap();
        let mut decoded = GraWeights::<16, 16, 16, 8>::zeros(GraTierProfile::Ultra);
        let meta = view.decode_into(&mut decoded).unwrap();
        assert_eq!(meta.lfo_base_hz, [0.5, 2.0, 4.5, 8.0]);
        assert_eq!(meta.lfo_skew, [0.25, -0.25, 0.5, -0.5]);
        assert_eq!(meta.base_tank_dry_mix, 0.75);
        assert_eq!(decoded.xi_dim, 48);
        assert_eq!(decoded.w_in[15][47], 0.5);
        assert_eq!(decoded.v_proto[15][GRA_OFF_OP_T_Q + 15], 0.75);
        assert_eq!(decoded.w_rat_direct[80][15], -0.25);
        assert_eq!(decoded.dyn_gate.dyn_to_out[GRA_OFF_G_STRIP][0], 0.5);
        assert_eq!(
            decoded.dyn_gate.dyn_to_out_lfo_ext[GRA_OFF_OP_T_Q + 15][3],
            -0.25
        );
        assert_eq!(decoded.dyn_gate.dyn_to_out[0][7], 0.75);
        assert_eq!(decoded.dyn_gate.active_dyn_len, 3);

        // Fail-closed checks: xi_dim > 64, non-zero pad, invalid mask nibble, NaN weight.
        let mut bad_xi = wire;
        bad_xi.xi_dim = 65;
        assert_eq!(bad_xi.validate(), Err(VmError::InvalidControlDescriptor));

        let mut bad_pad = wire;
        bad_pad._pad_64[0] = 1;
        assert_eq!(bad_pad.validate(), Err(VmError::InvalidArenaHeader));

        let mut bad_mask = wire;
        bad_mask.lfo_active_mask = 0x1F;
        assert_eq!(bad_mask.validate(), Err(VmError::InvalidArenaHeader));

        let mut bad_nan = wire;
        bad_nan.w_in_fp16[0][0] = U16::new(0x7E00);
        assert_eq!(bad_nan.validate(), Err(VmError::InvalidArenaHeader));
    }
}
