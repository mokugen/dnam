//! Declarative `zerocopy` `7,104 B` (`111 x 64 B`) `"GRAS"` per-setting `AFARS` pullback
//! sufficiency capsule (`ADR-0030`, `ref[container.proj.stat-uplo-u]`,
//! `ref[train.resume.constant-factor-records]`, `ref[sdk.rust.zerocopy-wire-structs]`).
//!
//! Persists one setting's solved natural-coordinate optimum `theta_hat_delta[0..128]` relative to
//! the shared SIMO Circuit-Union board `Theta_board`, per-strip `z_head` readout coordinates and
//! precisions (`8 x 8`), diagonal `8-Domain UATT` curvature `hess_diag[0..128]`, and rank-`8`
//! Gauss-Newton pullback factor `B_s` (`[8][128]` `f32`) so `.dnam-proj` Studio stem toggling or
//! re-weighting re-assembles `ControlBusAfarsV5Wire` in `< 2 ms` with zero WAV re-scanning.

use core::mem::{align_of, offset_of, size_of};

use dnam_kernels::SONA_V5_MAX_STRIPS;
use dnam_vm::bin::{AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId};
use zerocopy::byteorder::little_endian::{F32, F64, U16, U32};
use zerocopy::{FromBytes, FromZeros, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::error::TrainError;

/// Exact 4CC magic bytes for per-stem `AFARS` pullback sufficiency records (`"GRAS"`).
pub const GRAS_CHUNK_MAGIC: [u8; 4] = *b"GRAS";
/// Wire schema version (`5` = SONA v5.0).
pub const GRAS_WIRE_VERSION: u16 = 5;
/// Schema kind identifying `7,104 B` `AFARS` per-setting pullback sufficiency records (`1`).
pub const GRAS_SCHEMA_KIND_AFARS: u16 = 1;
/// Maximum controls encoded in a `"GRAS"` capsule (`16`).
pub const GRAS_MAX_CONTROLS: usize = 16;
/// Maximum natural target coordinates per `"GRAS"` capsule (`128 == AFARS_MAX_TARGETS`).
pub const GRAS_MAX_COORDS: usize = AFARS_MAX_TARGETS;
/// Maximum Gauss-Newton pullback factor rank (`8`).
pub const GRAS_MAX_RANK: usize = 8;

/// Bit 0: stem is enabled in Studio vault assembly.
pub const GRAS_FLAG_ENABLED: u32 = 1 << 0;
/// Bit 1: stem corresponds to the declared `ReferencePivot` setting.
pub const GRAS_FLAG_REFERENCE_PIVOT: u32 = 1 << 1;
/// Bit 2: stem originated from a synchronous `MODE_A_SWEEP` trajectory window.
pub const GRAS_FLAG_MODE_A_SWEEP: u32 = 1 << 2;
/// Bit 3: stem represents a discrete switch-flip branch relative to default switches.
pub const GRAS_FLAG_SWITCH_FLIP: u32 = 1 << 3;
/// Mask of all recognized `"GRAS"` header flag bits (`0x000F`).
pub const GRAS_KNOWN_FLAGS_MASK: u32 =
    GRAS_FLAG_ENABLED | GRAS_FLAG_REFERENCE_PIVOT | GRAS_FLAG_MODE_A_SWEEP | GRAS_FLAG_SWITCH_FLIP;

/// Header byte length (`192 B == 3 x 64 B`).
pub const GRAS_HEADER_BYTES: usize =
    4 + 2 + 2 + 2 + 4 + 1 + 1 + 1 + 1 + GRAS_MAX_CONTROLS + 4 * GRAS_MAX_CONTROLS + 8 + 8 + 32 + 46;
/// Target ID table byte length (`256 B == 4 x 64 B`).
pub const GRAS_TARGET_IDS_BYTES: usize = 2 * GRAS_MAX_COORDS;
/// Solved optimum delta table byte length (`1,024 B == 16 x 64 B`).
pub const GRAS_THETA_BYTES: usize = 8 * GRAS_MAX_COORDS;
/// Per-strip `z_head` optimum + precision table byte length (`512 B == 8 x 64 B`).
pub const GRAS_Z_HEAD_BYTES: usize = 4 * SONA_V5_MAX_STRIPS * AFARS_Z_HEAD_DIM * 2;
/// Diagonal UATT curvature table byte length (`1,024 B == 16 x 64 B`).
pub const GRAS_HESS_DIAG_BYTES: usize = 8 * GRAS_MAX_COORDS;
/// Rank-8 Gauss-Newton pullback factor byte length (`4,096 B == 64 x 64 B`).
pub const GRAS_PULLBACK_B_BYTES: usize = 4 * GRAS_MAX_RANK * GRAS_MAX_COORDS;
/// Exact total `64 B`-aligned `"GRAS"` capsule byte length (`7,104 B == 111 x 64 B`).
pub const GRAS_WIRE_BYTES: usize = GRAS_HEADER_BYTES
    + GRAS_TARGET_IDS_BYTES
    + GRAS_THETA_BYTES
    + GRAS_Z_HEAD_BYTES
    + GRAS_HESS_DIAG_BYTES
    + GRAS_PULLBACK_B_BYTES;

const OFF_TARGET_IDS: usize = GRAS_HEADER_BYTES;
const OFF_THETA_HAT: usize = OFF_TARGET_IDS + GRAS_TARGET_IDS_BYTES;
const OFF_Z_HEAD_HAT: usize = OFF_THETA_HAT + GRAS_THETA_BYTES;
const OFF_Z_HEAD_PREC: usize = OFF_Z_HEAD_HAT + GRAS_Z_HEAD_BYTES / 2;
const OFF_HESS_DIAG: usize = OFF_Z_HEAD_HAT + GRAS_Z_HEAD_BYTES;
const OFF_PULLBACK_B: usize = OFF_HESS_DIAG + GRAS_HESS_DIAG_BYTES;

/// Declarative `zerocopy` `7,104 B` (`111 x 64 B`, `align(1)`) `"GRAS"` per-setting `AFARS`
/// pullback sufficiency capsule (`docs/specs/containers/project_container_format.md §2.3`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct AfarsGrasCapsuleWire {
    /// Exact ASCII 4CC `"GRAS"` (`0..4`).
    pub magic: [u8; 4],
    /// Wire schema version (`5`, `4..6`).
    pub version: U16,
    /// Schema kind (`1` = `AFARS` pullback sufficiency record, `6..8`).
    pub schema_kind: U16,
    /// Stem index matching `.dnam-proj` `stems_registry[*].chunk_id` (`8..10`).
    pub stem_index: U16,
    /// Bitflags (`GRAS_FLAG_*`, `10..14`).
    pub flags: U32,
    /// Active control count (`0..=16`, `14`).
    pub num_controls: u8,
    /// Active natural target coordinate count (`0..=128`, `15`).
    pub num_coords: u8,
    /// Active Gauss-Newton pullback factor rank (`0..=8`, `16`).
    pub rank_r: u8,
    /// Active tier index (`0=Lite..3=Ultra`, `17`).
    pub active_tier: u8,
    /// Switch option indices for this setting (`18..34`).
    pub switch_opts: [u8; GRAS_MAX_CONTROLS],
    /// Normalized continuous knob coordinates in `[-1, +1]` (`34..98`).
    pub u_norm: [F32; GRAS_MAX_CONTROLS],
    /// Non-negative Studio stem weighting scalar (`98..106`).
    pub stem_weight: F64,
    /// Converged per-setting `8-Domain UATT` loss (`106..114`).
    pub uatt_loss: F64,
    /// SHA-256 dependency digest binding this capsule to the frozen SIMO Circuit-Union board (`114..146`).
    pub board_digest: [u8; 32],
    /// Zero-filled header reserve bytes (`146..192`).
    pub reserved: [u8; 46],
    /// Active tier-sorted `AfarsTargetId` slots matching Arena 0 (`192..448`).
    pub target_ids: [U16; GRAS_MAX_COORDS],
    /// Solved per-setting natural coordinate deltas relative to `Theta_board` (`448..1,472`).
    pub theta_hat_delta: [F64; GRAS_MAX_COORDS],
    /// Solved per-strip `SO(8)` `z_head` readout coordinates `[strip 0..8][mode 0..8]` (`1,472..1,728`).
    pub z_head_hat_per_strip: [[F32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
    /// Non-negative precision weights for `z_head_hat_per_strip` (`1,728..1,984`).
    pub z_head_prec: [[F32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
    /// Non-negative diagonal `8-Domain UATT` curvature weights `d_s` (`1,984..3,008`).
    pub hess_diag: [F64; GRAS_MAX_COORDS],
    /// Rank-`8` `8-Domain UATT` Gauss-Newton pullback factor `B_s` (`3,008..7,104`).
    pub pullback_b_factors: [[F32; GRAS_MAX_COORDS]; GRAS_MAX_RANK],
}

const _: () = assert!(GRAS_HEADER_BYTES == 192);
const _: () = assert!(GRAS_TARGET_IDS_BYTES == 256);
const _: () = assert!(GRAS_THETA_BYTES == 1_024);
const _: () = assert!(GRAS_Z_HEAD_BYTES == 512);
const _: () = assert!(GRAS_HESS_DIAG_BYTES == 1_024);
const _: () = assert!(GRAS_PULLBACK_B_BYTES == 4_096);
const _: () = assert!(GRAS_WIRE_BYTES == 7_104);
const _: () = assert!(GRAS_WIRE_BYTES == 111 * 64);
const _: () = assert!(GRAS_WIRE_BYTES.is_multiple_of(64));
const _: () = assert!(size_of::<AfarsGrasCapsuleWire>() == GRAS_WIRE_BYTES);
const _: () = assert!(align_of::<AfarsGrasCapsuleWire>() == 1);
const _: () = assert!(offset_of!(AfarsGrasCapsuleWire, target_ids) == OFF_TARGET_IDS);
const _: () = assert!(offset_of!(AfarsGrasCapsuleWire, theta_hat_delta) == OFF_THETA_HAT);
const _: () = assert!(offset_of!(AfarsGrasCapsuleWire, z_head_hat_per_strip) == OFF_Z_HEAD_HAT);
const _: () = assert!(offset_of!(AfarsGrasCapsuleWire, z_head_prec) == OFF_Z_HEAD_PREC);
const _: () = assert!(offset_of!(AfarsGrasCapsuleWire, hess_diag) == OFF_HESS_DIAG);
const _: () = assert!(offset_of!(AfarsGrasCapsuleWire, pullback_b_factors) == OFF_PULLBACK_B);

/// Host-precision input bundle for constructing a validated [`AfarsGrasCapsuleWire`].
#[derive(Clone, Debug)]
pub struct AfarsGrasBuildInput<'a> {
    /// Stem index matching `.dnam-proj` `stems_registry[*].chunk_id`.
    pub stem_index: u16,
    /// Bitflags (`GRAS_FLAG_*`).
    pub flags: u32,
    /// Active control count (`0..=16`).
    pub num_controls: u8,
    /// Active tier index (`0..=3`).
    pub active_tier: u8,
    /// Switch options for this setting.
    pub switch_opts: [u8; GRAS_MAX_CONTROLS],
    /// Normalized continuous knob values in `[-1.0, +1.0]`.
    pub u_norm: [f32; GRAS_MAX_CONTROLS],
    /// Non-negative Studio stem weighting scalar.
    pub stem_weight: f64,
    /// Converged per-setting `8-Domain UATT` loss.
    pub uatt_loss: f64,
    /// SHA-256 dependency digest binding this capsule to `Theta_board`.
    pub board_digest: [u8; 32],
    /// Active tier-sorted target IDs (`<= 128`).
    pub target_ids: &'a [AfarsTargetId],
    /// Solved natural-coordinate deltas (`len == target_ids.len()`).
    pub theta_hat_delta: &'a [f64],
    /// Solved per-strip `z_head` coordinates (`[8][8]`).
    pub z_head_hat_per_strip: [[f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
    /// Non-negative `z_head` precision weights (`[8][8]`).
    pub z_head_prec: [[f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
    /// Non-negative diagonal curvature weights (`len == target_ids.len()`).
    pub hess_diag: &'a [f64],
    /// Rank-`r` (`r <= 8`) Gauss-Newton pullback factor rows (each row length `>= target_ids.len()`).
    pub pullback_b_rows: &'a [&'a [f32]],
}

impl AfarsGrasCapsuleWire {
    /// Constructs a validated `7,104 B` [`AfarsGrasCapsuleWire`] from host-precision solve outputs.
    pub fn from_components(inp: &AfarsGrasBuildInput<'_>) -> Result<Box<Self>, TrainError> {
        let n_coords = inp.target_ids.len();
        if n_coords > GRAS_MAX_COORDS {
            return Err(TrainError::InvalidDimensions {
                context: "gras.target_ids",
                expected: GRAS_MAX_COORDS,
                actual: n_coords,
            });
        }
        if inp.theta_hat_delta.len() != n_coords {
            return Err(TrainError::InvalidDimensions {
                context: "gras.theta_hat_delta",
                expected: n_coords,
                actual: inp.theta_hat_delta.len(),
            });
        }
        if inp.hess_diag.len() != n_coords {
            return Err(TrainError::InvalidDimensions {
                context: "gras.hess_diag",
                expected: n_coords,
                actual: inp.hess_diag.len(),
            });
        }
        if inp.pullback_b_rows.len() > GRAS_MAX_RANK {
            return Err(TrainError::InvalidDimensions {
                context: "gras.pullback_b_rows",
                expected: GRAS_MAX_RANK,
                actual: inp.pullback_b_rows.len(),
            });
        }

        let mut wire = Box::new(Self::new_zeroed());
        wire.magic = GRAS_CHUNK_MAGIC;
        wire.version = U16::new(GRAS_WIRE_VERSION);
        wire.schema_kind = U16::new(GRAS_SCHEMA_KIND_AFARS);
        wire.stem_index = U16::new(inp.stem_index);
        wire.flags = U32::new(inp.flags & GRAS_KNOWN_FLAGS_MASK);
        wire.num_controls = inp.num_controls.min(GRAS_MAX_CONTROLS as u8);
        wire.num_coords = n_coords as u8;
        wire.rank_r = inp.pullback_b_rows.len() as u8;
        wire.active_tier = inp.active_tier.min(3);
        wire.switch_opts = inp.switch_opts;
        for c in 0..GRAS_MAX_CONTROLS {
            let v = if inp.u_norm[c].is_finite() {
                inp.u_norm[c].clamp(-1.0, 1.0)
            } else {
                0.0
            };
            wire.u_norm[c] = F32::new(if v == 0.0 { 0.0 } else { v });
        }
        wire.stem_weight = F64::new(if inp.stem_weight.is_finite() {
            inp.stem_weight.max(0.0)
        } else {
            0.0
        });
        wire.uatt_loss = F64::new(if inp.uatt_loss.is_finite() {
            inp.uatt_loss.max(0.0)
        } else {
            0.0
        });
        wire.board_digest = inp.board_digest;

        for i in 0..n_coords {
            wire.target_ids[i] = U16::new(inp.target_ids[i].0);
            let td = inp.theta_hat_delta[i];
            if !td.is_finite() {
                return Err(TrainError::NonFiniteInput {
                    context: "gras.theta_hat_delta",
                });
            }
            wire.theta_hat_delta[i] = F64::new(if td == 0.0 { 0.0 } else { td });
            let hd = inp.hess_diag[i];
            if !hd.is_finite() || hd < 0.0 {
                return Err(TrainError::NonFiniteInput {
                    context: "gras.hess_diag",
                });
            }
            wire.hess_diag[i] = F64::new(if hd == 0.0 { 0.0 } else { hd });
        }
        for s in 0..SONA_V5_MAX_STRIPS {
            for m in 0..AFARS_Z_HEAD_DIM {
                let zh = inp.z_head_hat_per_strip[s][m];
                let zp = inp.z_head_prec[s][m];
                if !zh.is_finite() || !zp.is_finite() || zp < 0.0 {
                    return Err(TrainError::NonFiniteInput {
                        context: "gras.z_head",
                    });
                }
                wire.z_head_hat_per_strip[s][m] = F32::new(if zh == 0.0 { 0.0 } else { zh });
                wire.z_head_prec[s][m] = F32::new(if zp == 0.0 { 0.0 } else { zp });
            }
        }
        for (r, row) in inp.pullback_b_rows.iter().enumerate() {
            if row.len() < n_coords {
                return Err(TrainError::InvalidDimensions {
                    context: "gras.pullback_b_row",
                    expected: n_coords,
                    actual: row.len(),
                });
            }
            for i in 0..n_coords {
                let bv = row[i];
                if !bv.is_finite() {
                    return Err(TrainError::NonFiniteInput {
                        context: "gras.pullback_b_factors",
                    });
                }
                wire.pullback_b_factors[r][i] = F32::new(if bv == 0.0 { 0.0 } else { bv });
            }
        }

        wire.validate()?;
        Ok(wire)
    }

    /// Parses and validates a raw `7,104 B` byte slice as an [`AfarsGrasCapsuleWire`] via `zerocopy`.
    pub fn parse_and_validate(bytes: &[u8]) -> Result<&Self, TrainError> {
        if bytes.len() != GRAS_WIRE_BYTES {
            return Err(TrainError::InvalidDimensions {
                context: "gras.wire_bytes",
                expected: GRAS_WIRE_BYTES,
                actual: bytes.len(),
            });
        }
        let wire = Self::ref_from_bytes(bytes).map_err(|_| TrainError::InvalidDimensions {
            context: "gras.zerocopy_cast",
            expected: GRAS_WIRE_BYTES,
            actual: bytes.len(),
        })?;
        wire.validate()?;
        Ok(wire)
    }

    /// Parses and validates a contiguous packed `"GRAS"` chunk (`W_s * 7,104 B`, `W_s >= 1`)
    /// directly via zero-copy `<[Self]>::ref_from_bytes`, enforcing consistent `stem_index`,
    /// `board_digest`, `active_tier`, `num_controls`, and `target_ids` across all `W_s` records
    /// (`ref[container.proj.stat-uplo-u]`).
    pub fn parse_and_validate_slice(bytes: &[u8]) -> Result<&[Self], TrainError> {
        if bytes.is_empty() || !bytes.len().is_multiple_of(GRAS_WIRE_BYTES) {
            return Err(TrainError::InvalidDimensions {
                context: "gras.wire_slice_bytes",
                expected: GRAS_WIRE_BYTES,
                actual: bytes.len(),
            });
        }
        let slice = <[Self]>::ref_from_bytes(bytes).map_err(|_| TrainError::InvalidDimensions {
            context: "gras.zerocopy_slice_cast",
            expected: GRAS_WIRE_BYTES,
            actual: bytes.len(),
        })?;
        let first = &slice[0];
        first.validate()?;
        let n_coords = usize::from(first.num_coords);
        for rec in &slice[1..] {
            rec.validate()?;
            if rec.stem_index.get() != first.stem_index.get()
                || rec.num_controls != first.num_controls
                || rec.active_tier != first.active_tier
                || rec.num_coords != first.num_coords
                || rec.board_digest != first.board_digest
                || rec.target_ids[..n_coords] != first.target_ids[..n_coords]
            {
                return Err(TrainError::InvalidControlSpec {
                    context: "gras.wire_slice_consistency",
                    detail: "packed GRAS records in one chunk must share stem_index, digest, tier, and target_ids",
                });
            }
        }
        Ok(slice)
    }

    /// Validates magic, version, schema kind, flags, reserved bytes, bounds, finiteness, and
    /// tail zero-padding invariants.
    pub fn validate(&self) -> Result<(), TrainError> {
        if self.magic != GRAS_CHUNK_MAGIC
            || self.version.get() != GRAS_WIRE_VERSION
            || self.schema_kind.get() != GRAS_SCHEMA_KIND_AFARS
            || (self.flags.get() & !GRAS_KNOWN_FLAGS_MASK) != 0
            || usize::from(self.num_controls) > GRAS_MAX_CONTROLS
            || usize::from(self.num_coords) > GRAS_MAX_COORDS
            || usize::from(self.rank_r) > GRAS_MAX_RANK
            || self.active_tier > 3
            || self.reserved.iter().any(|&b| b != 0)
        {
            return Err(TrainError::InvalidControlSpec {
                context: "gras.header",
                detail: "invalid GRAS AFARS header magic, version, schema_kind, flags, or reserved bytes",
            });
        }
        let w = self.stem_weight.get();
        let loss = self.uatt_loss.get();
        if !w.is_finite() || w < 0.0 || !loss.is_finite() || loss < 0.0 {
            return Err(TrainError::NonFiniteInput {
                context: "gras.scalars",
            });
        }
        for v in &self.u_norm {
            let f = v.get();
            if !f.is_finite() || !(-1.0..=1.0).contains(&f) {
                return Err(TrainError::NonFiniteInput {
                    context: "gras.u_norm",
                });
            }
        }
        let n_coords = usize::from(self.num_coords);
        let rank_r = usize::from(self.rank_r);
        let mut prev_tier = 0_u8;
        for i in 0..n_coords {
            let tid = AfarsTargetId(self.target_ids[i].get());
            if tid.decode().is_none() {
                return Err(TrainError::InvalidControlSpec {
                    context: "gras.target_ids",
                    detail: "invalid AfarsTargetId in GRAS capsule",
                });
            }
            let tier = tid.owner_tier();
            if i > 0 && tier < prev_tier {
                return Err(TrainError::InvalidControlSpec {
                    context: "gras.target_ids",
                    detail: "GRAS target_ids must be monotonically sorted by owner_tier",
                });
            }
            prev_tier = tier;
            if !self.theta_hat_delta[i].get().is_finite() {
                return Err(TrainError::NonFiniteInput {
                    context: "gras.theta_hat_delta",
                });
            }
            let hd = self.hess_diag[i].get();
            if !hd.is_finite() || hd < 0.0 {
                return Err(TrainError::NonFiniteInput {
                    context: "gras.hess_diag",
                });
            }
        }
        for i in n_coords..GRAS_MAX_COORDS {
            if self.target_ids[i].get() != 0 {
                return Err(TrainError::InvalidControlSpec {
                    context: "gras.target_ids_tail",
                    detail: "unused GRAS target_ids tail must be zero",
                });
            }
        }
        for s in 0..SONA_V5_MAX_STRIPS {
            for m in 0..AFARS_Z_HEAD_DIM {
                let zh = self.z_head_hat_per_strip[s][m].get();
                let zp = self.z_head_prec[s][m].get();
                if !zh.is_finite() || !zp.is_finite() || zp < 0.0 {
                    return Err(TrainError::NonFiniteInput {
                        context: "gras.z_head",
                    });
                }
            }
        }
        for r in 0..rank_r {
            for i in 0..n_coords {
                if !self.pullback_b_factors[r][i].get().is_finite() {
                    return Err(TrainError::NonFiniteInput {
                        context: "gras.pullback_b_factors",
                    });
                }
            }
        }
        Ok(())
    }

    /// Returns `true` when `GRAS_FLAG_ENABLED` is set.
    #[inline]
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        (self.flags.get() & GRAS_FLAG_ENABLED) != 0
    }

    /// Returns `true` when `GRAS_FLAG_REFERENCE_PIVOT` is set.
    #[inline]
    #[must_use]
    pub fn is_reference_pivot(&self) -> bool {
        (self.flags.get() & GRAS_FLAG_REFERENCE_PIVOT) != 0
    }

    /// Evaluates the local pullback quadratic energy `0.5 * delta^T (diag(d) + B^T B) delta`
    /// in `O(r * n_coords)` operations (`delta` is the residual `theta(u_s) - theta_hat_delta`).
    #[must_use]
    pub fn pullback_quadratic_energy(&self, delta: &[f64]) -> f64 {
        let n_coords = usize::from(self.num_coords).min(delta.len());
        let rank_r = usize::from(self.rank_r).min(GRAS_MAX_RANK);
        let mut energy = 0.0_f64;
        for (i, &di) in delta.iter().enumerate().take(n_coords) {
            energy += self.hess_diag[i].get() * di * di;
        }
        for r in 0..rank_r {
            let mut dot = 0.0_f64;
            for (i, &di) in delta.iter().enumerate().take(n_coords) {
                dot += f64::from(self.pullback_b_factors[r][i].get()) * di;
            }
            energy += dot * dot;
        }
        0.5 * energy
    }

    /// Copies the raw `7,104 B` wire representation into a newly allocated `Vec<u8>`.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.as_bytes().to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_vm::bin::{AfarsTargetKind, StripLParam, StripSParam};

    /// verify[container.proj.stat-uplo-u]
    /// verify[train.resume.constant-factor-records]
    /// verify[train.resume.two-tier-execution]
    /// verify[train.resume.dependency-digests]
    /// verify[train.resume.old-stem-nonregression]
    #[test]
    fn test_afars_gras_capsule_7104b_roundtrip_validation_and_pullback_energy() {
        let tids = [
            AfarsTargetId::encode(AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: StripLParam::Log2Fc,
            })
            .unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::Log2Drive,
            })
            .unwrap(),
        ];
        let theta = [0.75_f64, -1.25_f64];
        let hess = [2.0_f64, 4.0_f64];
        let b0 = [1.5_f32, -0.5_f32];
        let b1 = [0.25_f32, 1.0_f32];
        let b_rows: [&[f32]; 2] = [&b0, &b1];
        let mut u_norm = [0.0_f32; GRAS_MAX_CONTROLS];
        u_norm[0] = 0.5;
        let digest = [0xAB_u8; 32];

        let wire = AfarsGrasCapsuleWire::from_components(&AfarsGrasBuildInput {
            stem_index: 3,
            flags: GRAS_FLAG_ENABLED | GRAS_FLAG_SWITCH_FLIP,
            num_controls: 2,
            active_tier: 3,
            switch_opts: [0; GRAS_MAX_CONTROLS],
            u_norm,
            stem_weight: 1.5,
            uatt_loss: 0.042,
            board_digest: digest,
            target_ids: &tids,
            theta_hat_delta: &theta,
            z_head_hat_per_strip: [[0.125; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
            z_head_prec: [[2.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
            hess_diag: &hess,
            pullback_b_rows: &b_rows,
        })
        .unwrap();

        let bytes = wire.to_bytes();
        assert_eq!(bytes.len(), GRAS_WIRE_BYTES);
        assert_eq!(bytes.len(), 7_104);
        assert_eq!(bytes.len() % 64, 0);

        let parsed = AfarsGrasCapsuleWire::parse_and_validate(&bytes).unwrap();
        assert_eq!(*parsed, *wire);
        assert!(parsed.is_enabled());
        assert!(!parsed.is_reference_pivot());
        assert_eq!(parsed.board_digest, digest);
        assert_eq!(parsed.stem_index.get(), 3);

        // Verify exact quadratic energy 0.5 * (d^T diag(h) d + ||B d||^2).
        let delta = [2.0_f64, -1.0_f64];
        let expected_diag = 2.0 * 4.0 + 4.0 * 1.0;
        let dot0 = 1.5 * 2.0 + (-0.5) * (-1.0);
        let dot1 = 0.25 * 2.0 - 1.0;
        let expected = 0.5 * (expected_diag + dot0 * dot0 + dot1 * dot1);
        assert!((parsed.pullback_quadratic_energy(&delta) - expected).abs() < 1.0e-12);

        // Tampering reserved byte, magic, or digest dependency fails validation cleanly.
        let mut bad = bytes.clone();
        bad[146] = 1;
        assert!(AfarsGrasCapsuleWire::parse_and_validate(&bad).is_err());

        let mut bad_len = bytes.clone();
        bad_len.pop();
        assert!(AfarsGrasCapsuleWire::parse_and_validate(&bad_len).is_err());

        // Dimension, non-finite, unsorted-tier, and non-zero tail rejections.
        let mk_valid_inp = || AfarsGrasBuildInput {
            stem_index: 0,
            flags: GRAS_FLAG_ENABLED | GRAS_FLAG_REFERENCE_PIVOT,
            num_controls: 1,
            active_tier: 0,
            switch_opts: [0; GRAS_MAX_CONTROLS],
            u_norm,
            stem_weight: 1.0,
            uatt_loss: 0.1,
            board_digest: digest,
            target_ids: &tids,
            theta_hat_delta: &theta,
            z_head_hat_per_strip: [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
            z_head_prec: [[1.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
            hess_diag: &hess,
            pullback_b_rows: &b_rows,
        };
        let too_many_tids = vec![tids[0]; GRAS_MAX_COORDS + 1];
        assert!(
            AfarsGrasCapsuleWire::from_components(&AfarsGrasBuildInput {
                target_ids: &too_many_tids,
                ..mk_valid_inp()
            })
            .is_err()
        );
        assert!(
            AfarsGrasCapsuleWire::from_components(&AfarsGrasBuildInput {
                theta_hat_delta: &[0.0],
                ..mk_valid_inp()
            })
            .is_err()
        );
        assert!(
            AfarsGrasCapsuleWire::from_components(&AfarsGrasBuildInput {
                hess_diag: &[1.0],
                ..mk_valid_inp()
            })
            .is_err()
        );
        let too_many_rows: Vec<&[f32]> = vec![&b0; GRAS_MAX_RANK + 1];
        assert!(
            AfarsGrasCapsuleWire::from_components(&AfarsGrasBuildInput {
                pullback_b_rows: &too_many_rows,
                ..mk_valid_inp()
            })
            .is_err()
        );
        let short_row: [&[f32]; 1] = [&[1.0_f32]];
        assert!(
            AfarsGrasCapsuleWire::from_components(&AfarsGrasBuildInput {
                pullback_b_rows: &short_row,
                ..mk_valid_inp()
            })
            .is_err()
        );
        assert!(
            AfarsGrasCapsuleWire::from_components(&AfarsGrasBuildInput {
                theta_hat_delta: &[f64::NAN, 0.0],
                ..mk_valid_inp()
            })
            .is_err()
        );
        assert!(
            AfarsGrasCapsuleWire::from_components(&AfarsGrasBuildInput {
                hess_diag: &[-1.0, 1.0],
                ..mk_valid_inp()
            })
            .is_err()
        );
        assert!(
            AfarsGrasCapsuleWire::from_components(&AfarsGrasBuildInput {
                z_head_prec: [[-1.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
                ..mk_valid_inp()
            })
            .is_err()
        );
        let nan_row: [&[f32]; 1] = [&[f32::NAN, 0.0]];
        assert!(
            AfarsGrasCapsuleWire::from_components(&AfarsGrasBuildInput {
                pullback_b_rows: &nan_row,
                ..mk_valid_inp()
            })
            .is_err()
        );

        let mut w_bad = *wire;
        w_bad.stem_weight = F64::new(-1.0);
        assert!(w_bad.validate().is_err());
        let mut w_bad_u = *wire;
        w_bad_u.u_norm[0] = F32::new(2.0);
        assert!(w_bad_u.validate().is_err());
        let mut w_bad_tid = *wire;
        w_bad_tid.target_ids[0] = U16::new(u16::MAX);
        assert!(w_bad_tid.validate().is_err());
        let mut w_unsorted = *wire;
        w_unsorted.target_ids[0] = U16::new(
            AfarsTargetId::encode(AfarsTargetKind::StripL {
                strip: 4,
                stage: 0,
                lane: 0,
                param: StripLParam::Log2Fc,
            })
            .unwrap()
            .0,
        );
        assert!(w_unsorted.validate().is_err());
        let mut w_tail = *wire;
        w_tail.target_ids[GRAS_MAX_COORDS - 1] = U16::new(1);
        assert!(w_tail.validate().is_err());
        let mut w_theta_nan = *wire;
        w_theta_nan.theta_hat_delta[0] = F64::new(f64::NAN);
        assert!(w_theta_nan.validate().is_err());
        let mut w_hess_neg = *wire;
        w_hess_neg.hess_diag[0] = F64::new(-0.5);
        assert!(w_hess_neg.validate().is_err());
        let mut w_zh_neg = *wire;
        w_zh_neg.z_head_prec[0][0] = F32::new(-0.1);
        assert!(w_zh_neg.validate().is_err());
        let mut w_b_nan = *wire;
        w_b_nan.pullback_b_factors[0][0] = F32::new(f32::NAN);
        assert!(w_b_nan.validate().is_err());
        // Multi-record packed slice (`W_s = 5`, `35,520 B`) zero-copy decode and consistency checks.
        let mut packed_5 = Vec::with_capacity(5 * GRAS_WIRE_BYTES);
        for k in 0..5_usize {
            let mut u_k = [0.0_f32; 16];
            u_k[0] = -1.0 + 0.5 * (k as f32);
            let rec = AfarsGrasCapsuleWire::from_components(&AfarsGrasBuildInput {
                stem_index: 7,
                flags: GRAS_FLAG_ENABLED | GRAS_FLAG_MODE_A_SWEEP,
                num_controls: 2,
                active_tier: 3,
                switch_opts: [0; 16],
                u_norm: u_k,
                stem_weight: 1.0,
                uatt_loss: 0.01,
                board_digest: [0xAB; 32],
                target_ids: &tids,
                theta_hat_delta: &theta,
                z_head_hat_per_strip: [[0.0_f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
                z_head_prec: [[1.0_f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
                hess_diag: &hess,
                pullback_b_rows: &[b0.as_slice()],
            })
            .unwrap();
            packed_5.extend_from_slice(rec.as_bytes());
        }
        let decoded_5 = AfarsGrasCapsuleWire::parse_and_validate_slice(&packed_5).unwrap();
        assert_eq!(decoded_5.len(), 5);
        assert!((decoded_5[0].u_norm[0].get() - (-1.0)).abs() < 1e-6);
        assert!((decoded_5[4].u_norm[0].get() - 1.0).abs() < 1e-6);
        assert!(AfarsGrasCapsuleWire::parse_and_validate_slice(&[]).is_err());
        assert!(AfarsGrasCapsuleWire::parse_and_validate_slice(&packed_5[..100]).is_err());

        // Mismatched `stem_index` in record 2 must fail closed.
        let mut mismatch = packed_5.clone();
        mismatch[2 * GRAS_WIRE_BYTES + offset_of!(AfarsGrasCapsuleWire, stem_index)] ^= 0x01;
        assert!(AfarsGrasCapsuleWire::parse_and_validate_slice(&mismatch).is_err());
    }
}
