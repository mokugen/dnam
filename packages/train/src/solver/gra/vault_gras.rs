//! Declarative `64 B`-aligned `zerocopy 0.8` per-stem `81-D` Gauss-Newton `"GRAS"` Capture
//! Vault summaries (`J_m^T H_m J_m` + `81-D` gradient over all `ControlBus` targets) and
//! `< 10 ms` zero-WAV Path-1 stem-toggle / re-weighting re-solver (`ADR-0023`, `ADR-0030`,
//! `REQ-5.3`, `ref[container.proj.stat-uplo-u]`, `ref[train.resume.two-tier-execution]`,
//! `ref[sdk.rust.zerocopy-wire-structs]`).

mod capture;
mod resolve;

use core::mem::{align_of, offset_of, size_of};

use dnam_vm::control::gra::{GRA_MAX_M, GRA_MAX_XI, GRA_OUT_DELTA_DIM};
use zerocopy::byteorder::little_endian::{F32, F64, U16, U32};
use zerocopy::{FromBytes, FromZeros, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::error::TrainError;
use crate::wide_gram::uplo_u_index;

pub use capture::{
    GrasStemCaptureRequest, GrasTrajectoryCaptureRequest, capture_gras_vault_summary,
    capture_gras_vault_summary_for_stem, capture_gras_vault_summary_for_trajectory,
};
pub use resolve::{GrasResolveConfig, GrasResolveResult, resolve_gra_from_vault_gras_zero_wav};

const READOUT_DIM: usize = (GRA_MAX_M - 1) + GRA_MAX_M;
const _: () = assert!(READOUT_DIM == 31);

/// Exact `4`-byte chunk magic for per-stem `81-D` Gauss-Newton `GRA` summaries (`"GRAS"`).
pub const GRAS_CHUNK_MAGIC: [u8; 4] = *b"GRAS";
/// Canonical `SONA v5.0` `"GRAS"` wire schema version (`5`).
pub const GRAS_WIRE_VERSION: u16 = 5;
/// `"GRAS"` flag bit `0`: stem enabled in Capture Vault.
pub const GRAS_FLAG_ENABLED: u32 = 1 << 0;
/// `"GRAS"` flag bit `1`: `StarCenter` reference stem (`xi === 0`).
pub const GRAS_FLAG_STAR_CENTER: u32 = 1 << 1;
/// `"GRAS"` flag bit `2`: continuous `MODE_A_SWEEP` trajectory stem.
pub const GRAS_FLAG_MODE_A_SWEEP: u32 = 1 << 2;
/// Mask of all supported `"GRAS"` flag bits.
pub const GRAS_KNOWN_FLAGS_MASK: u32 =
    GRAS_FLAG_ENABLED | GRAS_FLAG_STAR_CENTER | GRAS_FLAG_MODE_A_SWEEP;

/// Packed `uplo='U'` element count for the symmetric `81 x 81` Gauss-Newton curvature matrix
/// (`81 * 82 / 2 = 3,321`).
pub const GRAS_UPLO_U_81_LEN: usize = (GRA_OUT_DELTA_DIM * (GRA_OUT_DELTA_DIM + 1)) / 2;

/// Exact byte offsets derived symbolically at compile time (`ref[repo.code.constant-eval-and-derivations]`).
pub const GRAS_HEADER_BYTES: usize = 64;
/// Byte footprint of `xi_64` (`64 x f64le = 512 B`).
pub const GRAS_XI_BYTES: usize = GRA_MAX_XI * 8;
/// Byte footprint of each `81 x f64le` vector (`648 B`).
pub const GRAS_VEC81_F64_BYTES: usize = GRA_OUT_DELTA_DIM * 8;
/// Byte footprint of `hess_uplo_u` (`3,321 x f32le = 13,284 B`).
pub const GRAS_HESS_UPLO_BYTES: usize = GRAS_UPLO_U_81_LEN * 4;
const GRAS_UNPADDED_BYTES: usize =
    GRAS_HEADER_BYTES + GRAS_XI_BYTES + 3 * GRAS_VEC81_F64_BYTES + GRAS_HESS_UPLO_BYTES;
/// Explicit trailing zero padding aligning `GrasVaultSummaryWire` to `64 B`.
pub const GRAS_PAD64_BYTES: usize = (64 - (GRAS_UNPADDED_BYTES % 64)) % 64;
/// Exact `64 B`-aligned wire size of [`GrasVaultSummaryWire`] (`15,808 B = 247 x 64 B`).
pub const GRAS_WIRE_BYTES: usize = GRAS_UNPADDED_BYTES + GRAS_PAD64_BYTES;

/// Cohesive inputs for constructing a validated [`GrasVaultSummaryWire`] via
/// [`GrasVaultSummaryWire::from_spec`].
#[derive(Clone, Copy, Debug)]
pub struct GrasSummaryComponents<'a> {
    /// Zero-based `STMC` `stem_index` matching `stems_registry[*].chunk_id`.
    pub stem_index: u16,
    /// Bitflags (`GRAS_FLAG_*`).
    pub flags: u32,
    /// Active basis width `xi_dim` (`0..=64`).
    pub xi_dim: usize,
    /// Nominal non-negative stem weight recorded at capture/solve time.
    pub stem_weight: f64,
    /// `8-Domain UATT` objective value evaluated at `y_ref_81`.
    pub base_loss: f64,
    /// `32 B` SHA-256 dependency digest binding `StarCenter` core state.
    pub dependency_digest: [u8; 32],
    /// Unrotated cubic Lobatto + switch basis vector `xi(u_m)` (`<= 64`).
    pub xi_64: &'a [f64; GRA_MAX_XI],
    /// Linearization point `y_m = GRA(xi_m)` (`81`-D).
    pub y_ref_81: &'a [f64; GRA_OUT_DELTA_DIM],
    /// Exact `81-D` `8-Domain UATT` gradient `g_m = dL_m / dy` at `y_ref_81`.
    pub grad_81: &'a [f64; GRA_OUT_DELTA_DIM],
    /// Symmetric PSD `81 x 81` `uplo='U'` Gauss-Newton curvature (`3,321` elements).
    pub hess_uplo_u: &'a [f64; GRAS_UPLO_U_81_LEN],
    /// Number of curvature rank components folded into `hess_uplo_u`.
    pub curvature_rank: u8,
}

/// Declarative `64 B`-aligned `zerocopy 0.8` per-stem `"GRAS"` Capture Vault summary record
/// (`15,808 B = 247 CL`) storing `xi_64`, linearization `y_ref_81`, exact `81-D` gradient
/// `grad_81`, diagonal curvature `hess_diag_81`, and full `81 x 81` `uplo='U'` positive
/// semi-definite Gauss-Newton curvature `J_m^T H_m J_m`.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct GrasVaultSummaryWire {
    // --- CL 0: 64 B header ---
    /// Exact `"GRAS"` fourcc magic.
    pub magic: [u8; 4],
    /// Wire schema version (`GRAS_WIRE_VERSION == 5`).
    pub version: U16,
    /// Zero-based `STMC` `stem_index` matching `stems_registry[*].chunk_id`.
    pub stem_index: U16,
    /// Bitflags (`GRAS_FLAG_*`).
    pub flags: U32,
    /// Active basis width `xi_dim` (`0..=64`).
    pub xi_dim: u8,
    /// Number of curvature rank components folded into `hess_uplo_u`.
    pub curvature_rank: u8,
    /// Reserved header bytes (strictly `[0; 2]`).
    pub reserved_hdr: [u8; 2],
    /// Nominal non-negative stem weight recorded at capture/solve time.
    pub stem_weight: F64,
    /// `8-Domain UATT` objective value evaluated at `y_ref_81`.
    pub base_loss: F64,
    /// `32 B` SHA-256 dependency digest binding `DNAM-GRAM-INPUT-V3` + `StarCenter` core state.
    pub dependency_digest: [u8; 32],

    // --- Body: exact compile-time derived offsets ---
    /// Unrotated cubic Lobatto + switch basis vector `xi(u_m)` (`<= 64`, `0.0` at `StarCenter`).
    pub xi_64: [F64; GRA_MAX_XI],
    /// Linearization point `y_m = GRA(xi_m)` (`81`-D).
    pub y_ref_81: [F64; GRA_OUT_DELTA_DIM],
    /// Exact `81-D` `8-Domain UATT` gradient `g_m = dL_m / dy` at `y_ref_81`.
    pub grad_81: [F64; GRA_OUT_DELTA_DIM],
    /// Non-negative `81-D` diagonal Gauss-Newton curvature `diag(J_m^T H_m J_m)`.
    pub hess_diag_81: [F64; GRA_OUT_DELTA_DIM],
    /// Full symmetric positive semi-definite `81 x 81` `uplo='U'` Gauss-Newton curvature
    /// (`idx(i, j) = i + j*(j+1)/2`, `0 <= i <= j < 81`).
    pub hess_uplo_u: [F32; GRAS_UPLO_U_81_LEN],
    /// Explicit zero padding aligning the record to `64 B` (`4 B`).
    pub _pad_64: [u8; GRAS_PAD64_BYTES],
}

const _: () = assert!(GRAS_UPLO_U_81_LEN == 3_321);
const _: () = assert!(GRAS_PAD64_BYTES == 4);
const _: () = assert!(GRAS_WIRE_BYTES == 15_808);
const _: () = assert!(GRAS_WIRE_BYTES.is_multiple_of(64));
const _: () = assert!(size_of::<GrasVaultSummaryWire>() == GRAS_WIRE_BYTES);
const _: () = assert!(align_of::<GrasVaultSummaryWire>() == 1);
const _: () = assert!(offset_of!(GrasVaultSummaryWire, xi_64) == GRAS_HEADER_BYTES);
const _: () =
    assert!(offset_of!(GrasVaultSummaryWire, y_ref_81) == GRAS_HEADER_BYTES + GRAS_XI_BYTES);
const _: () = assert!(
    offset_of!(GrasVaultSummaryWire, grad_81)
        == GRAS_HEADER_BYTES + GRAS_XI_BYTES + GRAS_VEC81_F64_BYTES
);
const _: () = assert!(
    offset_of!(GrasVaultSummaryWire, hess_diag_81)
        == GRAS_HEADER_BYTES + GRAS_XI_BYTES + 2 * GRAS_VEC81_F64_BYTES
);
const _: () = assert!(
    offset_of!(GrasVaultSummaryWire, hess_uplo_u)
        == GRAS_HEADER_BYTES + GRAS_XI_BYTES + 3 * GRAS_VEC81_F64_BYTES
);
const _: () =
    assert!(offset_of!(GrasVaultSummaryWire, _pad_64) == GRAS_WIRE_BYTES - GRAS_PAD64_BYTES);

impl GrasVaultSummaryWire {
    /// Zero-copies and validates a `&GrasVaultSummaryWire` directly from a `15,808 B` slice.
    pub fn parse_and_validate(bytes: &[u8]) -> Result<&Self, TrainError> {
        if bytes.len() != GRAS_WIRE_BYTES {
            return Err(TrainError::InvalidDimensions {
                context: "GrasVaultSummaryWire::parse_and_validate",
                expected: GRAS_WIRE_BYTES,
                actual: bytes.len(),
            });
        }
        let wire = Self::ref_from_bytes(bytes).map_err(|_| TrainError::InvalidDimensions {
            context: "GrasVaultSummaryWire::ref_from_bytes",
            expected: GRAS_WIRE_BYTES,
            actual: bytes.len(),
        })?;
        wire.validate()?;
        Ok(wire)
    }

    /// Validates magic, version, reserved zero bytes, `xi_dim <= 64`, finite entries, and
    /// non-negative diagonal curvature (`H_ii >= 0`).
    pub fn validate(&self) -> Result<(), TrainError> {
        if self.magic != GRAS_CHUNK_MAGIC
            || self.version.get() != GRAS_WIRE_VERSION
            || (self.flags.get() & !GRAS_KNOWN_FLAGS_MASK) != 0
            || self.reserved_hdr != [0; 2]
            || self._pad_64 != [0; GRAS_PAD64_BYTES]
            || usize::from(self.xi_dim) > GRA_MAX_XI
        {
            return Err(TrainError::NonFiniteInput {
                context: "GrasVaultSummaryWire::validate(header)",
            });
        }
        let w = self.stem_weight.get();
        let bl = self.base_loss.get();
        if !w.is_finite() || w < 0.0 || !bl.is_finite() || bl < 0.0 {
            return Err(TrainError::NonFiniteInput {
                context: "GrasVaultSummaryWire::validate(scalars)",
            });
        }
        for v in &self.xi_64 {
            if !v.get().is_finite() {
                return Err(TrainError::NonFiniteInput {
                    context: "GrasVaultSummaryWire::validate(xi_64)",
                });
            }
        }
        for i in 0..GRA_OUT_DELTA_DIM {
            let yr = self.y_ref_81[i].get();
            let gr = self.grad_81[i].get();
            let hd = self.hess_diag_81[i].get();
            let h_ii = self.hess_uplo_u[uplo_u_index(i, i)].get();
            if !yr.is_finite()
                || !gr.is_finite()
                || !hd.is_finite()
                || hd < 0.0
                || !h_ii.is_finite()
                || h_ii < 0.0
            {
                return Err(TrainError::NonFiniteInput {
                    context: "GrasVaultSummaryWire::validate(vec81)",
                });
            }
        }
        for v in &self.hess_uplo_u {
            if !v.get().is_finite() {
                return Err(TrainError::NonFiniteInput {
                    context: "GrasVaultSummaryWire::validate(hess_uplo_u)",
                });
            }
        }
        Ok(())
    }

    /// Builds a validated [`GrasVaultSummaryWire`] from a cohesive [`GrasSummaryComponents`]
    /// specification (zero manual byte serialization).
    pub fn from_spec(spec: &GrasSummaryComponents<'_>) -> Result<Box<Self>, TrainError> {
        let mut wire = Box::new(Self::new_zeroed());
        wire.magic = GRAS_CHUNK_MAGIC;
        wire.version = U16::new(GRAS_WIRE_VERSION);
        wire.stem_index = U16::new(spec.stem_index);
        wire.flags = U32::new(spec.flags & GRAS_KNOWN_FLAGS_MASK);
        wire.xi_dim = spec.xi_dim.min(GRA_MAX_XI) as u8;
        wire.curvature_rank = spec.curvature_rank;
        wire.stem_weight = F64::new(spec.stem_weight.max(0.0));
        wire.base_loss = F64::new(spec.base_loss.max(0.0));
        wire.dependency_digest = spec.dependency_digest;
        for i in 0..GRA_MAX_XI {
            wire.xi_64[i] = F64::new(if spec.xi_64[i] == 0.0 {
                0.0
            } else {
                spec.xi_64[i]
            });
        }
        for i in 0..GRA_OUT_DELTA_DIM {
            wire.y_ref_81[i] = F64::new(if spec.y_ref_81[i] == 0.0 {
                0.0
            } else {
                spec.y_ref_81[i]
            });
            wire.grad_81[i] = F64::new(if spec.grad_81[i] == 0.0 {
                0.0
            } else {
                spec.grad_81[i]
            });
            let diag = spec.hess_uplo_u[uplo_u_index(i, i)].max(0.0);
            wire.hess_diag_81[i] = F64::new(diag);
        }
        for (idx, &val) in spec.hess_uplo_u.iter().enumerate() {
            let v32 = val as f32;
            wire.hess_uplo_u[idx] = F32::new(if v32 == 0.0 { 0.0 } else { v32 });
        }
        for i in 0..GRA_OUT_DELTA_DIM {
            let idx = uplo_u_index(i, i);
            let d = wire.hess_uplo_u[idx].get().max(0.0);
            wire.hess_uplo_u[idx] = F32::new(d);
        }
        wire.validate()?;
        Ok(wire)
    }

    /// Positional wrapper around [`Self::from_spec`] preserved for existing callers.
    #[allow(clippy::too_many_arguments)]
    pub fn from_components(
        stem_index: u16,
        flags: u32,
        xi_dim: usize,
        stem_weight: f64,
        base_loss: f64,
        dependency_digest: [u8; 32],
        xi_64: &[f64; GRA_MAX_XI],
        y_ref_81: &[f64; GRA_OUT_DELTA_DIM],
        grad_81: &[f64; GRA_OUT_DELTA_DIM],
        hess_uplo_u: &[f64; GRAS_UPLO_U_81_LEN],
        curvature_rank: u8,
    ) -> Result<Box<Self>, TrainError> {
        Self::from_spec(&GrasSummaryComponents {
            stem_index,
            flags,
            xi_dim,
            stem_weight,
            base_loss,
            dependency_digest,
            xi_64,
            y_ref_81,
            grad_81,
            hess_uplo_u,
            curvature_rank,
        })
    }

    /// Evaluates the exact quadratic Gauss-Newton surrogate loss and `81`-D gradient at `y_hat`
    /// (`g^T d + 0.5 d^T H d`, `g + H d`, where `d = y_hat - y_ref`).
    #[must_use]
    pub fn eval_quadratic_surrogate(
        &self,
        y_hat: &[f64; GRA_OUT_DELTA_DIM],
        ridge_diag: f64,
    ) -> (f64, [f64; GRA_OUT_DELTA_DIM]) {
        let mut d = [0.0_f64; GRA_OUT_DELTA_DIM];
        for i in 0..GRA_OUT_DELTA_DIM {
            d[i] = y_hat[i] - self.y_ref_81[i].get();
        }
        let mut hd = [0.0_f64; GRA_OUT_DELTA_DIM];
        for j in 0..GRA_OUT_DELTA_DIM {
            let dj = d[j];
            let col_base = (j * (j + 1)) / 2;
            for i in 0..j {
                let hij = f64::from(self.hess_uplo_u[col_base + i].get());
                hd[i] += hij * dj;
                hd[j] += hij * d[i];
            }
            let hjj = f64::from(self.hess_uplo_u[col_base + j].get()).max(0.0) + ridge_diag;
            hd[j] += hjj * dj;
        }
        let mut quad = 0.0_f64;
        let mut grad = [0.0_f64; GRA_OUT_DELTA_DIM];
        for i in 0..GRA_OUT_DELTA_DIM {
            let gi = self.grad_81[i].get();
            grad[i] = gi + hd[i];
            quad += gi * d[i] + 0.5 * d[i] * hd[i];
        }
        (self.base_loss.get() + quad, grad)
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;
    use dnam_vm::bin::ControlClampDescriptorWire;
    use dnam_vm::control::descriptor::compute_scale_offset_norm;

    use crate::control::gra_bibo::GraBiboProjectionBounds;
    use crate::solver::eval::SonaV5EvalConfig;
    use crate::solver::gra::GraParamsF64;
    use crate::solver::gra::forward_bwd::eval_gra_static_forward_f64;
    use crate::solver::model::SonaV5ModelF64;

    use super::*;

    fn make_range_desc(min: f32, max: f32, def: f32) -> ControlClampDescriptorWire {
        let (scale, offset) = compute_scale_offset_norm(min, max);
        let mut w = ControlClampDescriptorWire::new_zeroed();
        w.ctrl_kind = 0;
        w.lobatto_degree = 3;
        w.default_val = F32::new(def);
        w.safe_min_base = F32::new(min);
        w.safe_max_base = F32::new(max);
        w.scale_norm = F32::new(scale);
        w.offset_norm = F32::new(offset);
        w.anchor_nodes_norm = [F32::new(0.0), F32::new(-1.0), F32::new(1.0)];
        w
    }

    /// verify[container.proj.stat-uplo-u]
    /// verify[train.resume.two-tier-execution]
    #[test]
    fn test_gras_zerocopy_64b_roundtrip_validation_and_zero_wav_stem_toggle_resolve() {
        assert_eq!(size_of::<GrasVaultSummaryWire>(), 15_808);
        assert_eq!(size_of::<GrasVaultSummaryWire>() % 64, 0);

        let sr = 48_000.0;
        let n = 1_024;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.35 * (TAU * 220.0 * t).sin() + 0.25 * (TAU * 880.0 * t).cos()
            })
            .collect();

        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 1;
        model.controls = vec![
            make_range_desc(0.0, 1.0, 0.5),
            make_range_desc(0.0, 1.0, 0.5),
        ];
        model.strips[0].w_in_mid = [0.6, 0.5, 0.4, 0.3];
        for c in 0..4 {
            model.strips[0].stages_s[c].drive = [1.2; 4];
            model.strips[0].stages_s[c].lin_mix = [0.35; 4];
        }
        model.strips[0].w_ro_lr[0][12] = 0.7;
        model.strips[0].w_ro_lr[1][12] = 0.7;

        let gra = GraParamsF64::identity_conditioned(6);
        let init_wire = gra.to_wire().unwrap();
        let cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            allow_mono_4lane: true,
            ..SonaV5EvalConfig::default()
        };

        let tgt_lo: Vec<f64> = dry.iter().map(|&x| (1.0 * x).tanh() * 0.45).collect();
        let tgt_hi: Vec<f64> = dry.iter().map(|&x| (2.4 * x).tanh() * 0.85).collect();
        let digest = [0x5A_u8; 32];

        let s1 = capture_gras_vault_summary(&GrasStemCaptureRequest {
            stem_index: 1,
            is_star_center: false,
            stem_weight: 1.0,
            dependency_digest: digest,
            base_model: &model,
            gra: &gra,
            phys_controls: &[0.1, 0.2],
            in_l: &dry,
            in_r: &dry,
            target_l: &tgt_lo,
            target_r: &tgt_lo,
            base_cfg: &cfg,
            is_stereo: false,
        })
        .unwrap();
        let s2 = capture_gras_vault_summary_for_stem(
            2,
            false,
            1.0,
            digest,
            &model,
            &gra,
            &[0.9, 0.85],
            &dry,
            &dry,
            &tgt_hi,
            &tgt_hi,
            &cfg,
            false,
        )
        .unwrap();

        let bytes1 = s1.as_bytes();
        assert_eq!(bytes1.len(), GRAS_WIRE_BYTES);
        let parsed1 = GrasVaultSummaryWire::parse_and_validate(bytes1).unwrap();
        assert_eq!(*parsed1, *s1);

        assert!(GrasVaultSummaryWire::parse_and_validate(&bytes1[..64]).is_err());
        let mut corrupt = *s1;
        corrupt.magic = *b"XXXX";
        assert!(corrupt.validate().is_err());

        let bounds = GraBiboProjectionBounds::from_v5_model(&model);
        let r_both = resolve_gra_from_vault_gras_zero_wav(
            &init_wire,
            &[&*s1, &*s2],
            Some(&[1.0, 1.0]),
            &bounds,
            Some(&model.controls),
            &GrasResolveConfig::default(),
        )
        .unwrap();
        assert!(r_both.bibo_report.vm_audit_safe);
        assert_eq!(r_both.active_stem_count, 2);
        assert!(r_both.final_surrogate < r_both.initial_surrogate);

        let r_only_s1 = resolve_gra_from_vault_gras_zero_wav(
            &init_wire,
            &[&*s1, &*s2],
            Some(&[1.0, 0.0]),
            &bounds,
            Some(&model.controls),
            &GrasResolveConfig::default(),
        )
        .unwrap();
        assert!(r_only_s1.bibo_report.vm_audit_safe);
        assert_eq!(r_only_s1.active_stem_count, 1);
        assert_ne!(
            r_both.control_bus_wire, r_only_s1.control_bus_wire,
            "toggling stem 2 off must produce a distinct zero-WAV ControlBusV5Wire solution"
        );
        let (_, star_out) = eval_gra_static_forward_f64(&r_both.gra, &[0.0; GRA_MAX_XI]);
        assert!(star_out.iter().all(|&v| v.to_bits() == 0));
    }
}
